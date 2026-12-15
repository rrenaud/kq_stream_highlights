import type { MapName } from '../types';

export const DEFAULT_REPO_URL = 'https://rrenaud.github.io/kq-game-index/repo/';
export const MAP_NAMES: readonly MapName[] = ['Day', 'Night', 'Dusk', 'Twilight'];
export const WIN_COND_NAMES = ['Military', 'Economic', 'Snail', 'Other'] as const;

export interface RepoTeamEntry {
    name: string;
    off: number;
    len: number;
    n_games: number;
    wins?: number;
    roster?: number[];
}

export interface RepoTournamentEntry {
    id: string;
    name: string;
    pack: string;
    pack_bytes?: number;
    n_games: number;
    n_videos?: number;
    n_rated?: number;
    date?: string;
    named?: boolean;
    teams: RepoTeamEntry[];
}

export interface RepoPlayerEntry {
    name: string;
    teams: [number, number][]; // [tIdx, teamIdx]
    n_games?: number;
    n_videos?: number;
    pack?: string;
    pack_bytes?: number;
}

export interface RepoIndex {
    format?: string;
    n_games: number;
    tournaments: RepoTournamentEntry[];
    players: RepoPlayerEntry[];
}

export type VideoOverlayEntry = [videoId: string, startSec: number, label: string];
export type SkillOverlayEntry = [skillLogitBlue: number, knownSeats: number];

export interface FeaturedVideoEntry {
    game_id: number;
    tourn: string;
    blue: string;
    gold: string;
    map: string;
    winner: string;
    win_cond: string;
    video: VideoOverlayEntry;
    skill?: SkillOverlayEntry | null;
    calibrated?: boolean;
}

export interface FeaturedOverlay {
    videos: FeaturedVideoEntry[];
}

export interface KQE2PlayerSeat {
    pos: number;        // 1..10
    player_idx: number; // index into repo.index.players
}

export interface KQE2Columns {
    ts_ms: Int32Array;
    etype: Uint8Array;
    a0: Int16Array;
    a1: Int16Array;
    a2: Int16Array;
    a3: Uint8Array;
}

export interface KQE2Game {
    game_id: number;
    map_idx: number;
    gold_on_left: boolean;
    blue_won: boolean;
    win_cond: number;
    n_events: number;
    blue_team_idx: number;
    gold_team_idx: number;
    tIdx: number;
    players: KQE2PlayerSeat[];
    duration_s: number;
    cols: KQE2Columns;
    video: VideoOverlayEntry | null;
    skill: SkillOverlayEntry | null;
}

export interface FetchStats {
    mode: string;
    httpRequests: number;
    bytesFetched: number;
    fetchMs: number;
}

export async function gunzipBytes(u8: Uint8Array): Promise<Uint8Array> {
    const ds = new DecompressionStream('gzip');
    const writer = ds.writable.getWriter();
    writer.write(u8 as BufferSource);
    writer.close();
    const out = await new Response(ds.readable).arrayBuffer();
    return new Uint8Array(out);
}

async function fetchJsonGz<T>(url: string): Promise<T> {
    const resp = await fetch(url);
    if (!resp.ok) throw new Error(`HTTP ${resp.status} fetching ${url}`);
    if (resp.headers.get('Content-Encoding') === 'gzip') return resp.json();
    const raw = await gunzipBytes(new Uint8Array(await resp.arrayBuffer()));
    return JSON.parse(new TextDecoder().decode(raw)) as T;
}

interface KQE2Layout {
    u8: Uint8Array;
    dv: DataView;
    nGames: number;
    totalEvents: number;
    dirStart: number;
    playersStart: number;
    dtStart: number;
    etStart: number;
    a3Start: number;
    a0Start: number;
    a1Start: number;
    a2Start: number;
}

function parseKQE2Layout(u8: Uint8Array): KQE2Layout {
    const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
    const magic = String.fromCharCode(u8[0], u8[1], u8[2], u8[3]);
    if (magic !== 'KQE2') throw new Error(`Expected KQE2 magic, got ${magic}`);
    const nGames = dv.getUint32(4, true);
    const totalEvents = dv.getUint32(8, true);
    const dtBytesLen = dv.getUint32(12, true);
    const dirStart = 16;
    const playersLenOff = dirStart + nGames * 28;
    const playersLen = dv.getUint32(playersLenOff, true);
    const playersStart = playersLenOff + 4;
    const dtStart = playersStart + playersLen;
    const etStart = dtStart + dtBytesLen;
    const a3Start = etStart + totalEvents;
    const a0Start = a3Start + totalEvents;
    const a1Start = a0Start + totalEvents * 2;
    const a2Start = a1Start + totalEvents * 2;
    return { u8, dv, nGames, totalEvents, dirStart, playersStart, dtStart, etStart, a3Start, a0Start, a1Start, a2Start };
}

function extractGameAtDirIndex(lay: KQE2Layout, gi: number): KQE2Game {
    const { u8, dv, dirStart, playersStart, dtStart, etStart, a3Start, a0Start, a1Start, a2Start } = lay;
    const dOff = dirStart + gi * 28;
    const game_id = dv.getUint32(dOff, true);
    const map_idx = dv.getUint8(dOff + 4);
    const flags = dv.getUint8(dOff + 5);
    const gold_on_left = Boolean(flags & 1);
    const blue_won = Boolean(flags & 2);
    const win_cond = (flags >> 2) & 3;
    const n_events = dv.getUint16(dOff + 6, true);
    const blue_team_idx = dv.getUint16(dOff + 8, true);
    const gold_team_idx = dv.getUint16(dOff + 10, true);
    const ev_offset = dv.getUint32(dOff + 12, true);
    const dt_byte_offset = dv.getUint32(dOff + 16, true);
    const players_offset = dv.getUint32(dOff + 20, true);
    const tourn_idx = dv.getUint16(dOff + 24, true);
    const n_players = dv.getUint8(dOff + 26);

    const players: KQE2PlayerSeat[] = new Array(n_players);
    let pOff = playersStart + players_offset;
    for (let pi = 0; pi < n_players; pi++) {
        players[pi] = { pos: dv.getUint8(pOff), player_idx: dv.getUint16(pOff + 1, true) };
        pOff += 3;
    }

    const ts_ms = new Int32Array(n_events);
    let curMs = 0;
    let pos = dtStart + dt_byte_offset;
    for (let i = 0; i < n_events; i++) {
        let shift = 0, u = 0, b = 0;
        do {
            b = u8[pos++];
            u |= (b & 0x7f) << shift;
            shift += 7;
        } while (b & 0x80);
        const dt = (u >>> 1) ^ -(u & 1);
        curMs += dt;
        ts_ms[i] = curMs;
    }

    const etype = u8.subarray(etStart + ev_offset, etStart + ev_offset + n_events);
    const a3 = u8.subarray(a3Start + ev_offset, a3Start + ev_offset + n_events);
    const a0 = new Int16Array(n_events);
    const a1 = new Int16Array(n_events);
    const a2 = new Int16Array(n_events);
    for (let i = 0; i < n_events; i++) {
        const o2 = (ev_offset + i) * 2;
        a0[i] = dv.getInt16(a0Start + o2, true);
        a1[i] = dv.getInt16(a1Start + o2, true);
        a2[i] = dv.getInt16(a2Start + o2, true);
    }

    return {
        game_id,
        map_idx,
        gold_on_left,
        blue_won,
        win_cond,
        n_events,
        blue_team_idx,
        gold_team_idx,
        tIdx: tourn_idx,
        players,
        duration_s: n_events > 0 ? ts_ms[n_events - 1] / 1000.0 : 0,
        cols: { ts_ms, etype, a0, a1, a2, a3 },
        video: null,
        skill: null,
    };
}

export function decodeKQE2Block(u8: Uint8Array): KQE2Game[] {
    const lay = parseKQE2Layout(u8);
    const games: KQE2Game[] = new Array(lay.nGames);
    for (let gi = 0; gi < lay.nGames; gi++) {
        games[gi] = extractGameAtDirIndex(lay, gi);
    }
    return games;
}

export function decodeKQE2SingleGame(u8: Uint8Array, targetGameId: number): KQE2Game | null {
    const lay = parseKQE2Layout(u8);
    let lo = 0, hi = lay.nGames - 1;
    while (lo <= hi) {
        const mid = (lo + hi) >>> 1;
        const gid = lay.dv.getUint32(lay.dirStart + mid * 28, true);
        if (gid === targetGameId) return extractGameAtDirIndex(lay, mid);
        if (gid < targetGameId) lo = mid + 1; else hi = mid - 1;
    }
    return null;
}

export class GameRepoClient {
    readonly baseUrl: string;
    readonly index: RepoIndex;
    readonly gamesById: Uint8Array;
    readonly gamesByIdView: DataView;
    readonly nGamesById: number;
    readonly videos: Record<string, VideoOverlayEntry>;
    readonly skill: Record<string, SkillOverlayEntry>;
    readonly featured: FeaturedOverlay;
    readonly _blockCache = new Map<string, Uint8Array>();
    readonly _packCache = new Map<string, Uint8Array>();

    constructor(
        baseUrl: string,
        index: RepoIndex,
        gamesByIdBytes: Uint8Array,
        videos: Record<string, VideoOverlayEntry>,
        skill: Record<string, SkillOverlayEntry>,
        featured: FeaturedOverlay,
    ) {
        this.baseUrl = baseUrl.endsWith('/') ? baseUrl : baseUrl + '/';
        this.index = index;
        this.gamesById = gamesByIdBytes;
        this.gamesByIdView = new DataView(gamesByIdBytes.buffer, gamesByIdBytes.byteOffset, gamesByIdBytes.byteLength);
        this.nGamesById = Math.floor(gamesByIdBytes.byteLength / 8);
        this.videos = videos || {};
        this.skill = skill || {};
        this.featured = featured || { videos: [] };
    }

    static async open(baseUrl = DEFAULT_REPO_URL): Promise<GameRepoClient> {
        const base = baseUrl.endsWith('/') ? baseUrl : baseUrl + '/';
        const [index, gbiResp, videos, skill, featured] = await Promise.all([
            fetchJsonGz<RepoIndex>(base + 'index/repo_index.json.gz'),
            fetch(base + 'index/games_by_id.bin'),
            fetchJsonGz<Record<string, VideoOverlayEntry>>(base + 'index/videos.json.gz').catch(() => ({})),
            fetchJsonGz<Record<string, SkillOverlayEntry>>(base + 'index/skill.json.gz').catch(() => ({})),
            fetchJsonGz<FeaturedOverlay>(base + 'index/featured.json.gz').catch(() => ({ videos: [] })),
        ]);
        if (!gbiResp.ok) throw new Error(`HTTP ${gbiResp.status} fetching games_by_id.bin`);
        const gbi = new Uint8Array(await gbiResp.arrayBuffer());
        return new GameRepoClient(base, index, gbi, videos, skill, featured);
    }

    _hydrateGame(g: KQE2Game): KQE2Game {
        const key = String(g.game_id);
        g.video = this.videos[key] || null;
        g.skill = this.skill[key] || null;
        return g;
    }

    findGameLocation(gameId: number): { game_id: number; tIdx: number; blueTeamIdx: number; goldTeamIdx: number } | null {
        const dv = this.gamesByIdView;
        let lo = 0, hi = this.nGamesById - 1;
        while (lo <= hi) {
            const mid = (lo + hi) >>> 1;
            const gid = dv.getUint32(mid * 8, true);
            if (gid === gameId) {
                return {
                    game_id: gid,
                    tIdx: dv.getUint16(mid * 8 + 4, true),
                    blueTeamIdx: dv.getUint8(mid * 8 + 6),
                    goldTeamIdx: dv.getUint8(mid * 8 + 7),
                };
            }
            if (gid < gameId) lo = mid + 1; else hi = mid - 1;
        }
        return null;
    }

    private async _fetchRange(packRel: string, off: number, len: number): Promise<{ raw: Uint8Array; bytesFetched: number; httpRequests: number }> {
        const cacheKey = `${packRel}:${off}:${len}`;
        const cached = this._blockCache.get(cacheKey);
        if (cached) return { raw: cached, bytesFetched: 0, httpRequests: 0 };

        // If full pack already cached, slice directly with 0 HTTP requests
        const fullPack = this._packCache.get(packRel);
        if (fullPack) {
            const raw = await gunzipBytes(fullPack.subarray(off, off + len));
            this._blockCache.set(cacheKey, raw);
            return { raw, bytesFetched: 0, httpRequests: 0 };
        }

        const resp = await fetch(this.baseUrl + packRel, {
            headers: { Range: `bytes=${off}-${off + len - 1}` },
        });
        if (!resp.ok && resp.status !== 206) throw new Error(`HTTP ${resp.status} Range ${packRel}`);
        const buf = new Uint8Array(await resp.arrayBuffer());
        const gzSlice = resp.status === 206 ? buf : buf.subarray(off, off + len);
        const raw = await gunzipBytes(gzSlice);
        this._blockCache.set(cacheKey, raw);
        return { raw, bytesFetched: gzSlice.byteLength, httpRequests: 1 };
    }

    async lookupGameById(gameId: number): Promise<{ game: KQE2Game; stats: FetchStats } | null> {
        const t0 = performance.now();
        const loc = this.findGameLocation(gameId);
        if (!loc) return null;
        const tourn = this.index.tournaments[loc.tIdx];
        const team = tourn.teams[loc.blueTeamIdx];
        const { raw, bytesFetched, httpRequests } = await this._fetchRange(tourn.pack, team.off, team.len);
        const game = decodeKQE2SingleGame(raw, gameId);
        if (!game) return null;
        this._hydrateGame(game);
        return {
            game,
            stats: { mode: 'game_id_range', httpRequests, bytesFetched, fetchMs: performance.now() - t0 },
        };
    }

    /**
     * Fetch ALL games for a tournament in ONE single HTTP GET of `packs/t_<tid>.kqp`,
     * decompressing all team blocks in parallel and deduplicating by game_id.
     */
    async fetchTournamentGames(tIdx: number): Promise<{ games: KQE2Game[]; stats: FetchStats }> {
        const t0 = performance.now();
        const tourn = this.index.tournaments[tIdx];
        let packBuf = this._packCache.get(tourn.pack);
        let bytesFetched = 0;
        let httpRequests = 0;
        if (!packBuf) {
            const resp = await fetch(this.baseUrl + tourn.pack);
            if (!resp.ok) throw new Error(`HTTP ${resp.status} fetching ${tourn.pack}`);
            packBuf = new Uint8Array(await resp.arrayBuffer());
            this._packCache.set(tourn.pack, packBuf);
            bytesFetched = packBuf.byteLength;
            httpRequests = 1;
        }

        const rawBlocks = await Promise.all(
            tourn.teams.map(async (team) => {
                const ck = `${tourn.pack}:${team.off}:${team.len}`;
                let raw = this._blockCache.get(ck);
                if (!raw) {
                    raw = await gunzipBytes(packBuf!.subarray(team.off, team.off + team.len));
                    this._blockCache.set(ck, raw);
                }
                return raw;
            }),
        );

        const byId = new Map<number, KQE2Game>();
        for (const raw of rawBlocks) {
            for (const g of decodeKQE2Block(raw)) {
                if (!byId.has(g.game_id)) byId.set(g.game_id, this._hydrateGame(g));
            }
        }
        const games = Array.from(byId.values()).sort((a, b) => a.game_id - b.game_id);
        return {
            games,
            stats: { mode: 'tournament_pack', httpRequests, bytesFetched, fetchMs: performance.now() - t0 },
        };
    }

    /**
     * Fetch all spotlight video games from `featured.json.gz` (using parallel Range GETs
     * grouped by team partition, preserving spotlight order: calibrated KQ50 finals first).
     */
    async fetchFeaturedVideoGames(options: { calibratedOnly?: boolean; limit?: number } = {}): Promise<{ games: KQE2Game[]; stats: FetchStats }> {
        const t0 = performance.now();
        let items = this.featured.videos || [];
        if (options.calibratedOnly) items = items.filter((v) => v.calibrated);
        if (options.limit) items = items.slice(0, options.limit);
        // Group needed game_ids by (tIdx, blueTeamIdx) to minimize Range requests
        const blockMap = new Map<string, { tIdx: number; teamIdx: number; gids: number[] }>();
        for (const it of items) {
            const loc = this.findGameLocation(it.game_id);
            if (!loc) continue;
            const key = `${loc.tIdx}:${loc.blueTeamIdx}`;
            let entry = blockMap.get(key);
            if (!entry) {
                entry = { tIdx: loc.tIdx, teamIdx: loc.blueTeamIdx, gids: [] };
                blockMap.set(key, entry);
            }
            entry.gids.push(it.game_id);
        }

        let bytesFetched = 0;
        let httpRequests = 0;
        const found = new Map<number, KQE2Game>();
        await Promise.all(
            Array.from(blockMap.values()).map(async ({ tIdx, teamIdx, gids }) => {
                const tourn = this.index.tournaments[tIdx];
                const team = tourn.teams[teamIdx];
                const res = await this._fetchRange(tourn.pack, team.off, team.len);
                bytesFetched += res.bytesFetched;
                httpRequests += res.httpRequests;
                for (const gid of gids) {
                    const g = decodeKQE2SingleGame(res.raw, gid);
                    if (g) found.set(gid, this._hydrateGame(g));
                }
            }),
        );

        const games: KQE2Game[] = [];
        for (const it of items) {
            const g = found.get(it.game_id);
            if (g) games.push(g);
        }
        return {
            games,
            stats: { mode: options.calibratedOnly ? 'kq50_finals_range' : 'featured_range', httpRequests, bytesFetched, fetchMs: performance.now() - t0 },
        };
    }

    /**
     * Fetch all games for a player (uses single-GET veteran rollup if available,
     * otherwise parallel HTTP 206 Range requests over their team blocks).
     */
    async scanPlayer(playerIdx: number): Promise<{ games: KQE2Game[]; stats: FetchStats }> {
        const t0 = performance.now();
        const player = this.index.players[playerIdx];
        if (!player) throw new Error(`Invalid player index ${playerIdx}`);

        if (player.pack) {
            const ck = `rollup:${player.pack}`;
            let raw = this._blockCache.get(ck);
            let bytesFetched = 0;
            let httpRequests = 0;
            if (!raw) {
                const resp = await fetch(this.baseUrl + player.pack);
                if (!resp.ok) throw new Error(`HTTP ${resp.status} fetching ${player.pack}`);
                const buf = new Uint8Array(await resp.arrayBuffer());
                bytesFetched = buf.byteLength;
                httpRequests = 1;
                raw = await gunzipBytes(buf);
                this._blockCache.set(ck, raw);
            }
            const games = decodeKQE2Block(raw).map((g) => this._hydrateGame(g));
            games.sort((a, b) => a.game_id - b.game_id);
            return {
                games,
                stats: { mode: 'user_rollup', httpRequests, bytesFetched, fetchMs: performance.now() - t0 },
            };
        }

        let bytesFetched = 0;
        let httpRequests = 0;
        const byId = new Map<number, KQE2Game>();
        await Promise.all(
            player.teams.map(async ([tIdx, teamIdx]) => {
                const tourn = this.index.tournaments[tIdx];
                const team = tourn.teams[teamIdx];
                const res = await this._fetchRange(tourn.pack, team.off, team.len);
                bytesFetched += res.bytesFetched;
                httpRequests += res.httpRequests;
                for (const g of decodeKQE2Block(res.raw)) {
                    if (!byId.has(g.game_id) && g.players.some((pl) => pl.player_idx === playerIdx)) {
                        byId.set(g.game_id, this._hydrateGame(g));
                    }
                }
            }),
        );
        const games = Array.from(byId.values()).sort((a, b) => a.game_id - b.game_id);
        return {
            games,
            stats: { mode: 'team_range_agg', httpRequests, bytesFetched, fetchMs: performance.now() - t0 },
        };
    }
}
