import type {
    AffineTransform,
    Chapter,
    ChapterData,
    KillEvent,
    ModelTimelinePoint,
    PlayerEvent,
    QueenKill,
    TimelinePoint,
    UserInfo,
    VideoSource,
} from '../types';
import { KQAnnotator } from './annotator';
import { GameRepoClient, KQE2Game, MAP_NAMES, WIN_COND_NAMES, decodeKQE2Block, gunzipBytes } from './kqpClient';

// Known calibrated screen transforms by YouTube video_id
const CALIBRATED_TRANSFORMS: Record<string, AffineTransform> = {
    KKfe2ltOkzk: { a_x: 9.437, b_x: 0.04225, a_y: -1.152, b_y: 0.07512 }, // KQ50 Finals
};

const ETYPE_NAMES: Record<number, string> = {
    2: 'carryFood',
    3: 'berryDeposit',
    4: 'berryKickIn',
    5: 'blessMaiden',
    6: 'useMaiden',
    7: 'playerKill',
    8: 'getOnSnail',
    9: 'getOffSnail',
    10: 'snailEat',
    11: 'snailEscape',
    13: 'victory',
};

export interface WasmChapterMeta {
    game: KQE2Game;
    hydratedSkill: boolean | null; // null = timeline-only; boolean = fully hydrated with skillEnabled=?
    wasmMs: number;
}

export interface WasmChapter extends Chapter {
    _wasm?: WasmChapterMeta;
    skill?: [number, number] | null;
}

function roundN(x: number, d: number): number {
    const f = Math.pow(10, d);
    return Math.round(x * f) / f;
}

function eventPositions(etype: number, a0: number, a1: number, a2: number, a3: number, lastSnailRider: number): number[] {
    switch (etype) {
        case 2: return a0 > 0 ? [a0] : [];                     // carryFood(pid)
        case 3: return a2 > 0 ? [a2] : [];                     // berryDeposit(hx, hy, pid)
        case 4: return a2 > 0 ? [a2] : [];                     // berryKickIn(hx, hy, pid, own)
        case 5: return [a2 ? 2 : 1];                           // blessMaiden(mx, my, is_blue) -> queen
        case 6: return a1 > 0 ? [a1] : [];                     // useMaiden(is_speed, pid)
        case 7: {                                              // playerKill(victim, is_queen, kill_x, killer)
            const out: number[] = [];
            if (a3 > 0) out.push(a3);
            if (a0 > 0 && a0 !== a3) out.push(a0);
            return out;
        }
        case 8: return a1 > 0 ? [a1] : [];                     // getOnSnail(sx, rider_pid)
        case 9: return lastSnailRider > 0 ? [lastSnailRider] : [];
        case 10: return a1 > 0 ? [a1] : [];                    // snailEat(sx, rider_pid)
        default: return [];
    }
}

function buildLightweightChapter(
    game: KQE2Game,
    repo: GameRepoClient,
    annotator: KQAnnotator,
    skillEnabled: boolean,
    setNumber: number,
    isSetStart: boolean,
    videoSourceKey: string,
    includeTournInTitle: boolean,
): WasmChapter {
    const startTime = game.video ? game.video[1] : 0;
    const endTime = roundN(startTime + game.duration_s, 2);

    // Run fast WASM timeline replay (~0.04 ms)
    if (skillEnabled && game.skill) {
        annotator.setSkill(game.skill[0], game.skill[1]);
    } else {
        annotator.clearSkill();
    }
    const { t, p, nPts } = annotator.replayKQE2(game);

    const winTimeline: TimelinePoint[] = new Array(nPts);
    const modelTimeline: ModelTimelinePoint[] = new Array(nPts);
    for (let i = 0; i < nPts; i++) {
        const absT = roundN(startTime + t[i], 2);
        const prob = roundN(p[i], 4);
        winTimeline[i] = { t: absT, p: prob };
        modelTimeline[i] = { t: absT, p: prob };
    }

    // Also compute no-skill reference curve when skill is active on a rated game
    const modelTimelines: Record<string, ModelTimelinePoint[]> = { cb56: modelTimeline };
    if (skillEnabled && game.skill && annotator.hasSkill) {
        annotator.clearSkill();
        const ns = annotator.replayKQE2(game);
        const nsPts: ModelTimelinePoint[] = new Array(ns.nPts);
        for (let i = 0; i < ns.nPts; i++) {
            nsPts[i] = { t: roundN(startTime + ns.t[i], 2), p: roundN(ns.p[i], 4) };
        }
        modelTimelines.cb56_noskill = nsPts;
    }

    // Extract queen_kills, kill_events, and player_events aligned to timeline snapshots
    const queenKills: QueenKill[] = [];
    const killEvents: KillEvent[] = [];
    const playerEvents: PlayerEvent[] = [];
    const { ts_ms, etype, a0, a1, a2, a3 } = game.cols;
    const n = Math.min(game.n_events, 4096);
    let ptIdx = 0;
    let lastSnailRider = 0;

    for (let i = 0; i < n; i++) {
        const relSec = ts_ms[i] / 1000.0;
        const absTime = roundN(startTime + relSec, 2);
        const et = etype[i];

        // Match emit_annotator_wasm.py snapshot condition: rel_ts > 5.0
        let snapIdx = -1;
        if (relSec > 5.0 && ptIdx < nPts) {
            snapIdx = ptIdx;
            ptIdx++;
        }

        if (et === 7) {
            killEvents.push({ killer: a3[i], victim: a0[i], time: absTime });
            if (a1[i] === 1) {
                queenKills.push({ time: absTime, victim: a0[i] });
            }
        }

        if (snapIdx >= 0 && et in ETYPE_NAMES) {
            const pBefore = p[snapIdx];
            const pAfter = snapIdx + 1 < nPts ? p[snapIdx + 1] : (game.blue_won ? 1.0 : 0.0);
            const delta = roundN(pAfter - pBefore, 4);
            const positions = eventPositions(et, a0[i], a1[i], a2[i], a3[i], lastSnailRider);
            if (Math.abs(delta) >= 0.015 || et === 7) {
                playerEvents.push({
                    time: absTime,
                    delta,
                    type: ETYPE_NAMES[et],
                    positions: positions.length > 0 ? positions : undefined,
                });
            }
        }

        if (et === 8 || et === 10) lastSnailRider = a1[i];
        else if (et === 9 || et === 11) lastSnailRider = 0;
    }

    const tourn = repo.index.tournaments[game.tIdx];
    const blueTeam = tourn?.teams[game.blue_team_idx]?.name || 'Blue';
    const goldTeam = tourn?.teams[game.gold_team_idx]?.name || 'Gold';
    const mapName = MAP_NAMES[game.map_idx] || 'Day';
    const winCond = WIN_COND_NAMES[game.win_cond] || 'Other';

    const chapterUsers: Record<string, string> = {};
    for (const seat of game.players) {
        const pl = repo.index.players[seat.player_idx];
        if (pl) chapterUsers[String(seat.pos)] = `p${seat.player_idx}`;
    }

    const tournPrefix = includeTournInTitle && tourn ? `${tourn.name} · ` : '';
    const title = `${tournPrefix}${mapName} #${game.game_id}`;

    return {
        title,
        start_time: roundN(startTime, 2),
        end_time: endTime,
        duration: roundN(game.duration_s, 2),
        map: mapName,
        winner: game.blue_won ? 'blue' : 'gold',
        win_condition: winCond,
        game_id: game.game_id,
        set_number: setNumber,
        is_set_start: isSetStart,
        match_info: { blue: blueTeam, gold: goldTeam },
        queen_kills: queenKills,
        player_events: playerEvents,
        kill_events: killEvents,
        win_timeline: winTimeline,
        model_timelines: modelTimelines,
        users: chapterUsers,
        gold_on_left: game.gold_on_left,
        hivemind_url: `https://kqhivemind.com/game/${game.game_id}/`,
        video_source: videoSourceKey,
        skill: game.skill,
        _wasm: {
            game,
            hydratedSkill: null,
            wasmMs: 0,
        },
    };
}

/**
 * Convert an array of KQE2 games with YouTube video timestamps into full `ChapterData`
 * using client-side WASM `cb56` timeline scoring (~0.04 ms/game).
 */
export function buildChapterDataFromKQE2(
    rawGames: KQE2Game[],
    repo: GameRepoClient,
    annotator: KQAnnotator,
    options: {
        skillEnabled: boolean;
        preserveOrder?: boolean;
        includeTournInTitle?: boolean;
    },
): { data: ChapterData; wasmMs: number; totalGamesInSource: number } {
    const t0 = performance.now();
    const withVideo = rawGames.filter((g) => g.video && g.video[0]);

    // Group games by video_id while preserving order of videos; within each video_id sort by start_time
    // so findChapterAtTime (which scans backward on currentVideoSource) always matches accurately.
    let ordered: KQE2Game[];
    if (options.preserveOrder) {
        // Keep video-group order from featured list, sort games within each video by start_time
        const byVid = new Map<string, KQE2Game[]>();
        for (const g of withVideo) {
            const vid = g.video![0];
            let arr = byVid.get(vid);
            if (!arr) { arr = []; byVid.set(vid, arr); }
            arr.push(g);
        }
        ordered = [];
        for (const arr of byVid.values()) {
            arr.sort((a, b) => (a.video![1] - b.video![1]) || (a.game_id - b.game_id));
            ordered.push(...arr);
        }
    } else {
        ordered = [...withVideo].sort((a, b) => {
            const va = a.video![0], vb = b.video![0];
            if (va !== vb) return va < vb ? -1 : 1;
            return (a.video![1] - b.video![1]) || (a.game_id - b.game_id);
        });
    }

    // Build video source table
    const videos: Record<string, VideoSource> = {};
    const vidKeyByVideoId = new Map<string, string>();
    for (const g of ordered) {
        const [vidId, , rawLabel] = g.video!;
        if (!vidKeyByVideoId.has(vidId)) {
            const tourn = repo.index.tournaments[g.tIdx];
            const cleanLabel = rawLabel && rawLabel !== vidId
                ? rawLabel
                : (tourn ? tourn.name.slice(0, 26) : vidId);
            vidKeyByVideoId.set(vidId, vidId);
            videos[vidId] = { video_id: vidId, label: cleanLabel };
        }
    }

    // Collect users map
    const users: Record<string, UserInfo> = {};
    for (const g of ordered) {
        for (const seat of g.players) {
            const pl = repo.index.players[seat.player_idx];
            if (pl) {
                const key = `p${seat.player_idx}`;
                if (!users[key]) users[key] = { name: pl.name };
            }
        }
    }

    // Group into sets & build lightweight chapters
    const chapters: WasmChapter[] = [];
    let setNumber = 0;
    let prevMatchKey = '';
    let prevVid = '';
    let prevEnd = -1e9;

    for (const g of ordered) {
        const vidKey = vidKeyByVideoId.get(g.video![0])!;
        const tourn = repo.index.tournaments[g.tIdx];
        const bName = tourn?.teams[g.blue_team_idx]?.name || `b${g.blue_team_idx}`;
        const gName = tourn?.teams[g.gold_team_idx]?.name || `g${g.gold_team_idx}`;
        const pairKey = [bName, gName].sort().join('|');
        const startT = g.video![1];
        const isNewSet = (vidKey !== prevVid) || (pairKey !== prevMatchKey) || (startT - prevEnd > 900);
        if (isNewSet) setNumber++;
        prevMatchKey = pairKey;
        prevVid = vidKey;
        prevEnd = startT + g.duration_s;

        chapters.push(buildLightweightChapter(
            g, repo, annotator, options.skillEnabled,
            setNumber, isNewSet, vidKey, Boolean(options.includeTournInTitle),
        ));
    }

    const firstVidId = ordered.length > 0 ? ordered[0].video![0] : null;
    const transform = firstVidId ? CALIBRATED_TRANSFORMS[firstVidId] : undefined;

    return {
        data: {
            video_id: firstVidId,
            chapters,
            users,
            videos,
            game_transform: transform,
        },
        wasmMs: performance.now() - t0,
        totalGamesInSource: rawGames.length,
    };
}

/**
 * Pre-baked chapter files can carry a KQE2 block of their games' events (`data.kqe2`). Replay those games in the
 * cb56 WASM so they get the full live display (team-prior toggle, Why panel, counterfactual grids), keeping the
 * file's own titles, teams, sets and video sources. Chapters without a game in the block keep their baked data.
 * Returns how many chapters were attached; on any failure the file is left as baked.
 */
export async function attachKQE2ToChapters(
    data: ChapterData,
    annotator: KQAnnotator,
    skillEnabled: boolean,
): Promise<number> {
    if (!data.kqe2) return 0;
    const resp = await fetch(data.kqe2);
    if (!resp.ok) throw new Error(`KQE2 fetch ${data.kqe2}: HTTP ${resp.status}`);
    // Some servers send .gz with Content-Encoding: gzip and the browser has already inflated it.
    const raw = new Uint8Array(await resp.arrayBuffer());
    const games = decodeKQE2Block(raw[0] === 0x1f && raw[1] === 0x8b ? await gunzipBytes(raw) : raw);
    const byId = new Map(games.map((g) => [g.game_id, g]));
    // These games aren't in the index: no tournament, team or player tables to look names up in.
    const noIndex = { index: { tournaments: [], players: [] } } as unknown as GameRepoClient;
    let n = 0;
    data.chapters = data.chapters.map((ch) => {
        const game = byId.get(ch.game_id);
        if (!game) return ch;
        // Baked start_time is 1 s before gamestart (run_kquity.py); the WASM path keys time 0 to gamestart.
        const gameStart = roundN(ch.start_time + 1, 2);
        const label = (ch.video_source && data.videos?.[ch.video_source]?.label) || '';
        game.video = [ch.video_source || data.video_id || '', gameStart, label] as KQE2Game['video'];
        game.skill = ((ch as WasmChapter).skill ?? null) as KQE2Game['skill'];
        const live = buildLightweightChapter(game, noIndex, annotator, skillEnabled,
            ch.set_number, ch.is_set_start, ch.video_source || '', false);
        n++;
        return {
            ...ch,
            start_time: live.start_time,
            end_time: live.end_time,
            duration: live.duration,
            queen_kills: live.queen_kills,
            player_events: live.player_events,
            kill_events: live.kill_events,
            win_timeline: live.win_timeline,
            model_timelines: live.model_timelines,
            gold_on_left: live.gold_on_left,
            skill: live.skill,
            _wasm: live._wasm,
        } as WasmChapter;
    });
    return n;
}

/**
 * Fully hydrate the active chapter in WASM (~10 ms once per game, cached by skillEnabled):
 * computes full per-frame counterfactuals (`c`, `eg`, `ee`, `sp`, `sc`, `st`, `sx`, `sv`, `sr`, `pw`, `pf`)
 * AND 6-concept symmetric Shapley `WhyPanel` logit contributions (`eggs`, `snail`, `berries`, `pieces`, `gates`, `skill`)
 * for EVERY timeline point of the active chapter.
 */
export function hydrateActiveChapter(
    ch: Chapter | null,
    annotator: KQAnnotator | null,
    skillEnabled: boolean,
): boolean {
    if (!ch || !annotator) return false;
    const wch = ch as WasmChapter;
    const meta = wch._wasm;
    if (!meta) return false;
    if (meta.hydratedSkill === skillEnabled) return false;

    const t0 = performance.now();
    const game = meta.game;
    const startTime = ch.start_time;

    if (skillEnabled && game.skill) {
        annotator.setSkill(game.skill[0], game.skill[1]);
    } else {
        annotator.clearSkill();
    }
    const { nPts } = annotator.replayKQE2(game);
    if (nPts <= 0) {
        meta.hydratedSkill = skillEnabled;
        return false;
    }

    const whyList = annotator.computeWhyContributions(nPts);
    const fullPts: ModelTimelinePoint[] = new Array(nPts);
    for (let i = 0; i < nPts; i++) {
        const pt = annotator.annotateFrame(i, startTime)!;
        pt.x = whyList[i];
        fullPts[i] = pt;
    }

    if (!ch.model_timelines) ch.model_timelines = {};
    ch.model_timelines.cb56 = fullPts;
    ch.win_timeline = fullPts.map((pt) => ({ t: pt.t, p: pt.p }));
    ch._timelineFields = {};
    meta.hydratedSkill = skillEnabled;
    meta.wasmMs = performance.now() - t0;
    return true;
}

/**
 * Re-score all chapters in-place when toggling `Skill (cb56): ON/OFF` (~3 ms total).
 */
export function rescoreChaptersForSkillToggle(
    chapterList: Chapter[],
    repo: GameRepoClient,
    annotator: KQAnnotator,
    skillEnabled: boolean,
    activeIndex: number,
): number {
    const t0 = performance.now();
    for (let i = 0; i < chapterList.length; i++) {
        const wch = chapterList[i] as WasmChapter;
        if (!wch._wasm) continue;
        const game = wch._wasm.game;
        const startTime = wch.start_time;

        if (skillEnabled && game.skill) {
            annotator.setSkill(game.skill[0], game.skill[1]);
        } else {
            annotator.clearSkill();
        }
        const { t, p, nPts } = annotator.replayKQE2(game);
        const winTimeline: TimelinePoint[] = new Array(nPts);
        const modelTimeline: ModelTimelinePoint[] = new Array(nPts);
        for (let k = 0; k < nPts; k++) {
            const absT = roundN(startTime + t[k], 2);
            const prob = roundN(p[k], 4);
            winTimeline[k] = { t: absT, p: prob };
            modelTimeline[k] = { t: absT, p: prob };
        }
        const mts: Record<string, ModelTimelinePoint[]> = { cb56: modelTimeline };
        if (skillEnabled && game.skill && annotator.hasSkill) {
            annotator.clearSkill();
            const ns = annotator.replayKQE2(game);
            const nsPts: ModelTimelinePoint[] = new Array(ns.nPts);
            for (let k = 0; k < ns.nPts; k++) {
                nsPts[k] = { t: roundN(startTime + ns.t[k], 2), p: roundN(ns.p[k], 4) };
            }
            mts.cb56_noskill = nsPts;
        }
        wch.win_timeline = winTimeline;
        wch.model_timelines = mts;
        wch._timelineFields = {};
        wch._wasm.hydratedSkill = null;
        // Silence unused repo warning if not needed
        void repo;
    }

    if (activeIndex >= 0 && activeIndex < chapterList.length) {
        hydrateActiveChapter(chapterList[activeIndex], annotator, skillEnabled);
    }
    return performance.now() - t0;
}
