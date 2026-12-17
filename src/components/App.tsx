import { useEffect, useRef, useState, useCallback, useMemo } from 'preact/hooks';
import type { ChapterData } from '../types';
import { fetchJSON } from '../fetch';
import { HIGHLIGHT_SEEK_BUFFER } from '../constants';
import { formatTime, getUserPositionInChapter, perspectiveDelta } from '../utils';
import { findChapterAtTime, jumpToChapter, prevChapter, nextChapter, prevSet, nextSet, nextQueenKill, prevQueenKill } from '../navigation';
import { computePlayerHighlights, nextHighlight, prevHighlight, checkHighlightAutoAdvance } from '../highlights';
import { setupYouTubeAPI, initializePlayer } from '../youtube';
import { getCurrentTime, seekTo, togglePlayPause, startPlayback, displayTime, onPlaybackStarted, playbackBlocked, autoMuted } from '../state';
import { createCalibrationState, getSpeedGates, handleCalibrationClick } from '../calibration';
import {
    ytPlayer, chapters, queenKills, currentChapterIndex, currentTime,
    favoriteTeam, selectedPosition, selectedUserId,
    playerHighlights, playerHighlightCount, playerLowlightCount, lastHighlightIndex, highlightModeEnabled,
    users, videoId, chapterData, currentChapter, flipForGold,
    videos as videosSignal, currentVideoSource, cabFilter, dataLastModified,
    wasmAnnotator, gameRepo, skillEnabled, teamPriorAllowed, wasmVersion, wasmStatus, activeSourceKey,
} from '../state';
import { KQAnnotator } from '../wasm/annotator';
import { DEFAULT_REPO_URL, GameRepoClient } from '../wasm/kqpClient';
import { attachKQE2ToChapters, buildChapterDataFromKQE2, hydrateActiveChapter, rescoreChaptersForSkillToggle } from '../wasm/chapterHydrator';
import type { WasmChapter } from '../wasm/chapterHydrator';
import { useKeyboardShortcuts } from '../hooks/useKeyboardShortcuts';

import { MapOverlay } from './MapOverlay';
import { ChapterList } from './ChapterList';
import { HighlightDebug } from './HighlightDebug';
import { KeyboardHints } from './KeyboardHints';
import { SnailBar } from './SnailBar';
import { PiecePanel } from './PiecePanel';
import { WhyPanel } from './WhyPanel';

// Resolves once the cb56 WASM is loaded, whether or not the game index loads (pre-baked files with a
// KQE2 block need only the annotator).
let annotatorReady: Promise<KQAnnotator> | null = null;

function formatRelativeTime(dateStr: string): string {
    const diff = Date.now() - new Date(dateStr).getTime();
    const mins = Math.floor(diff / 60000);
    if (mins < 1) return 'just now';
    if (mins < 60) return `${mins}m ago`;
    const hours = Math.floor(mins / 60);
    if (hours < 24) return `${hours}h ago`;
    const days = Math.floor(hours / 24);
    return `${days}d ago`;
}

function formatDataAge(dateStr: string | null): string | null {
    if (!dateStr) return null;
    const d = new Date(dateStr);
    // sv-SE locale gives YYYY-MM-DD HH:MM format
    const local = d.toLocaleString('sv-SE', { year: 'numeric', month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit' }).replace(',', '');
    // Relative time updates as a side effect of currentTime signal polling (500ms),
    // which is frequent enough for a debug display.
    return `${local} (${formatRelativeTime(dateStr)})`;
}

export function App() {
    const calState = useMemo(() => createCalibrationState(), []);

    const [filter, setFilter] = useState('');
    const [mobileControlsVisible, setMobileControlsVisible] = useState(true);
    const [playPauseText, setPlayPauseText] = useState('\u25B6 Play');
    const [calibrateText, setCalibrateText] = useState('Calibrate');
    const [calibrateBg, setCalibrateBg] = useState('');
    const [calibrating, setCalibrating] = useState(false);
    const [hideOverlay, setHideOverlay] = useState(true);

    // Force re-render when signals change (read signal values to subscribe)
    const _ct = currentTime.value;
    const _ci = currentChapterIndex.value;
    const _ch = currentChapter.value;
    const _ffg = flipForGold.value;
    const _cd = chapterData.value;
    const _chs = chapters.value;
    const _sp = selectedPosition.value;
    const _su = selectedUserId.value;
    const _ft = favoriteTeam.value;
    const _ph = playerHighlights.value;
    const _phc = playerHighlightCount.value;
    const _plc = playerLowlightCount.value;
    const _lhi = lastHighlightIndex.value;
    const _hme = highlightModeEnabled.value;
    const _us = users.value;
    const _vs = videosSignal.value;
    const _cabFilter = cabFilter.value;
    const _dlm = dataLastModified.value;
    const _ann = wasmAnnotator.value;
    const _repo = gameRepo.value;
    const _skill = skillEnabled.value;
    const _wv = wasmVersion.value;
    const _wstat = wasmStatus.value;
    const _srcKey = activeSourceKey.value;
    void _wv; // subscribe to WASM re-hydration updates

    const [loadingSource, setLoadingSource] = useState(false);

    // Derived values (replace useState that was manually synced)
    const teamToggleText = _ft === null ? 'Team: Auto' : _ft === 'blue' ? 'Team: Blue' : 'Team: Gold';
    const highlightBtnText = _hme ? 'Stop' : 'Auto HL';
    const mHighlightBtnText = _hme ? 'Stop' : 'Auto';
    const isWasmMode = _chs.some((ch) => Boolean((ch as WasmChapter)._wasm));

    const overlayRef = useRef<HTMLDivElement>(null);
    const initialized = useRef(false);

    // --- Load chapters from JSON data ---
    const loadChaptersFromJSON = useCallback((
        data: ChapterData,
        opts: { initialGameId?: number; autoSelectPlayerId?: string; cueVideo?: boolean } = {},
    ) => {
        // Pre-baked files may carry the team prior (cb56 + cb56_noskill, see bake_cb56_team_prior.py).
        // Without ?team_prior=1, show the no-prior curve as the model and drop the prior entirely.
        if (!skillEnabled.value) {
            for (const ch of (data.chapters || []) as WasmChapter[]) {
                const ns = ch.model_timelines?.cb56_noskill;
                if (ns) {
                    ch.model_timelines!.cb56 = ns;
                    delete ch.model_timelines!.cb56_noskill;
                }
                delete ch.skill;
            }
        }
        chapterData.value = data;
        chapters.value = data.chapters || [];
        users.value = data.users || {};
        videoId.value = data.video_id || null;
        cabFilter.value = null;

        // Multi-video support
        videosSignal.value = data.videos || {};
        const vKeys = Object.keys(data.videos || {});
        if (vKeys.length > 0) {
            const firstKey = vKeys[0];
            currentVideoSource.value = firstKey;
            if (!data.video_id && data.videos![firstKey].video_id) {
                videoId.value = data.videos![firstKey].video_id;
            }
        } else {
            currentVideoSource.value = null;
        }

        const flatKills: typeof queenKills.value = [];
        for (const ch of (data.chapters || [])) {
            if (ch.queen_kills) {
                for (const qk of ch.queen_kills) {
                    flatKills.push({ time: qk.time, victim: qk.victim, game_id: ch.game_id, video_source: ch.video_source });
                }
            }
        }
        flatKills.sort((a, b) => a.time - b.time);
        queenKills.value = flatKills;

        // Pick initial chapter index (prefer ?game= target or chapter 0)
        let initIdx = (data.chapters || []).length > 0 ? 0 : -1;
        if (opts.initialGameId) {
            const foundIdx = (data.chapters || []).findIndex(ch => ch.game_id === opts.initialGameId);
            if (foundIdx >= 0) initIdx = foundIdx;
        }
        currentChapterIndex.value = initIdx;
        lastHighlightIndex.value = -1;

        // Hydrate initial chapter immediately in WASM so panels are populated on first paint
        if (initIdx >= 0 && wasmAnnotator.value) {
            const ch0 = data.chapters[initIdx];
            hydrateActiveChapter(ch0, wasmAnnotator.value, skillEnabled.value);
            currentTime.value = ch0.start_time;
            if (ch0.video_source && data.videos?.[ch0.video_source]) {
                currentVideoSource.value = ch0.video_source;
                videoId.value = data.videos[ch0.video_source].video_id;
            }
            wasmVersion.value++;
        }

        // Handle player selection (?player= or player source)
        const urlParams = new URLSearchParams(window.location.search);
        const playerParam = opts.autoSelectPlayerId || urlParams.get('player');
        if (playerParam && data.users && data.users[playerParam]) {
            selectedUserId.value = playerParam;
            favoriteTeam.value = null;
            selectedPosition.value = null;
            if (initIdx >= 0) {
                const pos = getUserPositionInChapter(playerParam, data.chapters[initIdx]);
                selectedPosition.value = pos ? String(pos) : null;
            }
        } else {
            selectedUserId.value = null;
            selectedPosition.value = null;
        }

        // Compute highlights
        recomputeHighlights();

        console.log(`Loaded ${(data.chapters || []).length} chapters with ${flatKills.length} queen kills and ${Object.keys(data.users || {}).length} users`);

        // Switch YouTube video if player is already initialized, otherwise initialize it
        const p = ytPlayer.value;
        if (p && opts.cueVideo && videoId.value) {
            const targetStart = initIdx >= 0 ? data.chapters[initIdx].start_time : 0;
            if (p.cueVideoById) {
                p.cueVideoById(videoId.value, targetStart);
            } else {
                p.loadVideoById(videoId.value, targetStart);
            }
            currentTime.value = targetStart;
        } else {
            initializePlayer({
                onReady: onPlayerReady,
                onStateChange: onPlayerStateChange,
            });
        }
    }, []);

    // --- Load a WASM or pre-baked source by key ---
    const loadSourceByKey = useCallback(async (
        key: string,
        opts: { repo?: GameRepoClient; ann?: KQAnnotator; initialGameId?: number; cueVideo?: boolean } = {},
    ) => {
        setLoadingSource(true);
        activeSourceKey.value = key;
        try {
            if (key.startsWith('json:')) {
                const url = key.slice(5);
                wasmStatus.value = null;
                const result = await fetchJSON<ChapterData>(url);
                dataLastModified.value = result.lastModified;
                if (result.data.kqe2) {
                    // Replay the file's games in the cb56 WASM when it ships their events.
                    try {
                        result.data.kqe2 = new URL(result.data.kqe2, new URL(url, window.location.href)).href;
                        const ann = opts.ann || wasmAnnotator.value || (annotatorReady ? await annotatorReady : null);
                        if (ann) {
                            const t0 = performance.now();
                            const n = await attachKQE2ToChapters(result.data, ann, skillEnabled.value);
                            wasmStatus.value = `WASM cb56 · ${n} of ${result.data.chapters.length} games replayed in ${(performance.now() - t0).toFixed(1)} ms`;
                        }
                    } catch (err) {
                        console.warn('KQE2 replay skipped, showing baked curves:', err);
                    }
                }
                loadChaptersFromJSON(result.data, { initialGameId: opts.initialGameId, cueVideo: opts.cueVideo });
                return;
            }

            const repo = opts.repo || gameRepo.value;
            const ann = opts.ann || wasmAnnotator.value;
            if (!repo || !ann) return;

            let rawGames;
            let stats;
            let preserveOrder = false;
            let includeTournInTitle = false;
            let autoSelectPlayerId: string | undefined;

            if (key === 'kq50-finals') {
                const res = await repo.fetchFeaturedVideoGames({ calibratedOnly: true });
                rawGames = res.games;
                stats = res.stats;
                preserveOrder = true;
            } else if (key === 'featured') {
                const res = await repo.fetchFeaturedVideoGames();
                rawGames = res.games;
                stats = res.stats;
                preserveOrder = true;
                includeTournInTitle = true;
            } else if (key.startsWith('t:')) {
                const tIdx = parseInt(key.slice(2), 10);
                const res = await repo.fetchTournamentGames(tIdx);
                rawGames = res.games;
                stats = res.stats;
            } else if (key.startsWith('p:')) {
                const pIdx = parseInt(key.slice(2), 10);
                const res = await repo.scanPlayer(pIdx);
                rawGames = res.games;
                stats = res.stats;
                includeTournInTitle = true;
                autoSelectPlayerId = `p${pIdx}`;
            } else {
                return;
            }

            const built = buildChapterDataFromKQE2(rawGames, repo, ann, {
                skillEnabled: skillEnabled.value,
                preserveOrder,
                includeTournInTitle,
            });
            dataLastModified.value = null;
            const kb = (stats.bytesFetched / 1024).toFixed(stats.bytesFetched >= 100000 ? 0 : 1);
            wasmStatus.value = `WASM cb56 · ${built.data.chapters.length} vid games · ${kb} KB (${stats.httpRequests} GET) · ${built.wasmMs.toFixed(1)} ms`;
            loadChaptersFromJSON(built.data, {
                initialGameId: opts.initialGameId,
                autoSelectPlayerId,
                cueVideo: opts.cueVideo,
            });
        } catch (err) {
            console.error(`Failed to load source ${key}:`, err);
            wasmStatus.value = `Load failed: ${(err as Error).message}`;
        } finally {
            setLoadingSource(false);
        }
    }, [loadChaptersFromJSON]);

    // --- YouTube callbacks ---
    function onPlayerReady(_event: YT.PlayerEvent) {
        console.log('YouTube player ready');

        const params = new URLSearchParams(window.location.search);
        const gameParam = params.get('game');
        const tParam = params.get('t');
        if (gameParam) {
            const gid = parseInt(gameParam);
            const idx = chapters.value.findIndex(ch => ch.game_id === gid);
            if (idx >= 0) {
                jumpToChapter(idx);
                if (tParam) {
                    seekTo(chapters.value[idx].start_time + parseFloat(tParam));
                }
                console.log(`URL nav: game ${gid} (chapter ${idx})`);
                return;
            }
        } else if (tParam) {
            seekTo(parseFloat(tParam));
            return;
        }

        // If the first chapter starts far into a long VOD (e.g. KQ50 Finals at 5:29:49), cue there automatically
        const chs = chapters.value;
        const initIdx = currentChapterIndex.value >= 0 ? currentChapterIndex.value : 0;
        if (chs[initIdx] && chs[initIdx].start_time > 60) {
            seekTo(chs[initIdx].start_time);
        }
    }

    function onPlayerStateChange(event: YT.OnStateChangeEvent) {
        if (event.data === YT.PlayerState.PLAYING) {
            onPlaybackStarted();
            setPlayPauseText('\u23F8 Pause');
        } else {
            setPlayPauseText('\u25B6 Play');
        }
    }

    // --- YouTube setup + data loading (once on mount) ---
    useEffect(() => {
        if (initialized.current) return;
        initialized.current = true;

        setupYouTubeAPI({ onReady: onPlayerReady, onStateChange: onPlayerStateChange });

        const urlParams = new URLSearchParams(window.location.search);
        const chaptersUrl = urlParams.get('chapters');
        const repoUrl = urlParams.get('repo') || DEFAULT_REPO_URL;

        // Always boot WASM engine + game index in background so source picker works even from ?chapters=
        const annBoot = KQAnnotator.fromUrl('kq_annotator_cb56_i16.wasm');
        annotatorReady = annBoot;
        annBoot.then((ann) => { if (!wasmAnnotator.value) wasmAnnotator.value = ann; }).catch(() => {});
        const wasmBoot = Promise.all([
            annBoot,
            GameRepoClient.open(repoUrl),
        ]).then(([ann, repo]) => {
            wasmAnnotator.value = ann;
            gameRepo.value = repo;
            return { ann, repo };
        });

        if (chaptersUrl) {
            loadSourceByKey(`json:${chaptersUrl}`);
            wasmBoot.catch(err => console.warn('Background WASM init skipped:', err));
            return;
        }

        wasmStatus.value = 'Loading WASM cb56 & 2026 game index...';
        wasmBoot.then(async ({ ann, repo }) => {
            const gameParam = urlParams.get('game');
            const tidParam = urlParams.get('tid');
            const playerIdxParam = urlParams.get('player_idx');
            const sourceParam = urlParams.get('source');

            if (gameParam) {
                const gid = parseInt(gameParam, 10);
                const loc = repo.findGameLocation(gid);
                if (loc) {
                    const isCalibrated = repo.featured.videos.some(v => v.game_id === gid && v.calibrated);
                    await loadSourceByKey(isCalibrated ? 'kq50-finals' : `t:${loc.tIdx}`, {
                        repo, ann, initialGameId: gid,
                    });
                    return;
                }
            }
            if (tidParam) {
                const tIdx = repo.index.tournaments.findIndex(t => String(t.id) === tidParam);
                if (tIdx >= 0) {
                    await loadSourceByKey(`t:${tIdx}`, { repo, ann });
                    return;
                }
            }
            if (playerIdxParam) {
                const pIdx = parseInt(playerIdxParam, 10);
                if (pIdx >= 0 && pIdx < repo.index.players.length) {
                    await loadSourceByKey(`p:${pIdx}`, { repo, ann });
                    return;
                }
            }
            if (sourceParam === 'featured') {
                await loadSourceByKey('featured', { repo, ann });
                return;
            }
            // Default: KQ50 Finals (15 calibrated video games, ~55 KB, live browser WASM cb56)
            await loadSourceByKey('kq50-finals', { repo, ann });
        }).catch(err => {
            console.warn('WASM/repo init failed, falling back to bundled kq50-finals JSON:', err);
            loadSourceByKey('json:chapters/tournaments/kq50-finals.json.gz');
        });
    }, [loadSourceByKey]);

    // --- Hydrate active chapter on-demand in WASM (~10 ms once per game) ---
    useEffect(() => {
        if (_ci < 0 || !_ann) return;
        const ch = chapters.value[_ci];
        if (!ch) return;
        const didHydrate = hydrateActiveChapter(ch, _ann, _skill);
        if (didHydrate) {
            const wch = ch as WasmChapter;
            if (wch._wasm) {
                console.log(`WASM hydrated game #${ch.game_id} (${ch.model_timelines?.cb56?.length || 0} frames + Why + CF) in ${wch._wasm.wasmMs.toFixed(1)} ms`);
            }
            wasmVersion.value++;
        }
    }, [_ci, _ann, _skill]);

    // --- 500ms polling interval for time + chapter tracking ---
    useEffect(() => {
        const interval = setInterval(() => {
            const player = ytPlayer.value;
            if (!player || !player.getCurrentTime) return;

            const t = displayTime(player);
            currentTime.value = t;
            if (autoMuted.value && player.isMuted && !player.isMuted()) autoMuted.value = false;

            // Update chapter index
            const newIndex = findChapterAtTime(chapters.value, t);
            if (newIndex !== currentChapterIndex.value) {
                currentChapterIndex.value = newIndex;

                if (selectedUserId.value && newIndex >= 0) {
                    const pos = getUserPositionInChapter(selectedUserId.value, chapters.value[newIndex]);
                    selectedPosition.value = pos ? String(pos) : null;
                }
            }

            // Check highlight auto-advance
            checkHighlightAutoAdvance(toggleHighlightMode);
        }, 500);

        return () => clearInterval(interval);
    }, []);

    // --- Auto-scroll active chapter ---
    useEffect(() => {
        const activeEl = document.querySelector('.chapter-item.active');
        if (activeEl) {
            activeEl.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
        }
    }, [_ci]);

    // --- Highlight computation ---
    function recomputeHighlights() {
        const highlights = computePlayerHighlights();
        playerHighlights.value = highlights;
        lastHighlightIndex.value = -1;

        let hCount = 0, lCount = 0;
        for (const h of highlights) {
            if (perspectiveDelta(h.delta, h.position) >= 0) hCount++;
            else lCount++;
        }
        playerHighlightCount.value = hCount;
        playerLowlightCount.value = lCount;
    }

    // Recompute highlights when selection changes
    useEffect(() => {
        if (chapters.value.length > 0) {
            recomputeHighlights();
        }
    }, [_su, _sp, _chs]);

    // --- Highlight mode toggle ---
    function toggleHighlightMode() {
        const newEnabled = !highlightModeEnabled.value;
        highlightModeEnabled.value = newEnabled;

        if (newEnabled) {
            if (playerHighlights.value.length === 0) {
                highlightModeEnabled.value = false;
                return;
            }

            const ct = getCurrentTime();
            let startIdx = 0;
            for (let i = 0; i < playerHighlights.value.length; i++) {
                if (playerHighlights.value[i].time > ct) {
                    startIdx = i;
                    break;
                }
            }

            lastHighlightIndex.value = startIdx;
            seekTo(playerHighlights.value[startIdx].time - HIGHLIGHT_SEEK_BUFFER);
            startPlayback();
        }
    }

    // --- Team toggle ---
    function cycleTeamToggle() {
        if (favoriteTeam.value === null) favoriteTeam.value = 'blue';
        else if (favoriteTeam.value === 'blue') favoriteTeam.value = 'gold';
        else favoriteTeam.value = null;
    }

    // --- Skill (cb56) live WASM toggle ---
    function toggleSkill() {
        const next = !skillEnabled.value;
        skillEnabled.value = next;
        const repo = gameRepo.value;
        const ann = wasmAnnotator.value;
        if (repo && ann && isWasmMode) {
            const ms = rescoreChaptersForSkillToggle(
                chapters.value, repo, ann, next, currentChapterIndex.value,
            );
            recomputeHighlights();
            wasmVersion.value++;
            wasmStatus.value = `WASM cb56 (${next ? 'team prior ON' : 'team prior OFF'}) · ${chapters.value.length} games rescored in ${ms.toFixed(1)} ms`;
        }
    }

    // --- Player/Position selection ---
    function handlePlayerSelect(userId: string, updateUrl: boolean = true) {
        selectedUserId.value = userId || null;
        favoriteTeam.value = null;
        selectedPosition.value = null;

        if (userId && currentChapterIndex.value >= 0) {
            const pos = getUserPositionInChapter(userId, chapters.value[currentChapterIndex.value]);
            selectedPosition.value = pos ? String(pos) : null;
        }

        if (updateUrl) {
            const url = new URL(window.location.href);
            if (userId) url.searchParams.set('player', userId);
            else url.searchParams.delete('player');
            window.history.replaceState({}, '', url);
        }
    }

    function handlePositionSelect(position: string) {
        selectedPosition.value = position || null;
        selectedUserId.value = null;
        favoriteTeam.value = null;
    }

    // --- Navigation callbacks ---
    function handleJumpToChapter(index: number) {
        jumpToChapter(index);
    }

    function seekWithVideoSwitch(time: number, videoSource?: string) {
        if (videoSource) {
            const vs = videosSignal.value;
            if (vs[videoSource]) {
                currentVideoSource.value = videoSource;
                const targetId = vs[videoSource].video_id;
                const p = ytPlayer.value;
                if (p && targetId !== videoId.value) {
                    videoId.value = targetId;
                    p.loadVideoById(targetId, time);
                    return;
                }
            }
        }
        seekTo(time);
        startPlayback();
    }

    function handleSeek(time: number, videoSource?: string) {
        seekWithVideoSwitch(time, videoSource);
    }

    function handleHighlightClick(index: number) {
        const hl = playerHighlights.value[index];
        lastHighlightIndex.value = index;
        seekWithVideoSwitch(hl.time - HIGHLIGHT_SEEK_BUFFER, hl.video_source);
    }

    // --- Calibration ---
    function handleCalibrateClick() {
        const nowCalibrating = !calibrating;
        calState.clicks = [];
        calState.gates = null;
        const overlay = overlayRef.current;

        if (nowCalibrating) {
            const ch = currentChapterIndex.value >= 0 ? chapters.value[currentChapterIndex.value] : null;
            calState.gates = getSpeedGates(ch);

            if (!calState.gates) {
                setCalibrateText('No speed gates found for current map');
                setCalibrateBg('#f44336');
                setCalibrating(false);
                setTimeout(() => { setCalibrateText('Calibrate'); setCalibrateBg(''); }, 2000);
                return;
            }

            setCalibrateText('Click on LEFT speed gate');
            setCalibrateBg('#e94560');
            setCalibrating(true);
            if (overlay) {
                overlay.style.pointerEvents = 'auto';
                overlay.style.cursor = 'crosshair';
                overlay.style.background = 'rgba(0,0,0,0.15)';
                overlay.innerHTML = '';
            }
        } else {
            setCalibrateText('Calibrate');
            setCalibrateBg('');
            setCalibrating(false);
            if (overlay) {
                overlay.style.pointerEvents = 'none';
                overlay.style.cursor = '';
                overlay.style.background = '';
            }
        }
    }

    function handleOverlayClick(e: MouseEvent) {
        if (!calibrating) return;
        e.stopPropagation();
        const overlay = overlayRef.current;
        if (!overlay) return;
        const rect = overlay.getBoundingClientRect();
        const xPct = (e.clientX - rect.left) / rect.width * 100;
        const yPct = (e.clientY - rect.top) / rect.height * 100;

        // We need a fake btn element for the calibration callback
        const btnProxy = {
            get textContent() { return calibrateText; },
            set textContent(v: string) { setCalibrateText(v); },
            style: { get background() { return calibrateBg; }, set background(v: string) { setCalibrateBg(v); } },
        } as unknown as HTMLElement;

        handleCalibrationClick(calState, xPct, yPct, btnProxy, overlay, () => {
            setCalibrating(false);
        });
    }

    // --- Keyboard shortcuts ---
    useKeyboardShortcuts({ toggleHighlightMode, cycleTeamToggle, toggleOverlay: () => setHideOverlay(!hideOverlay), handlePositionSelect });

    // --- Derived values for rendering ---
    const timeDisplayText = `${formatTime(_ct)} / ${formatTime(ytPlayer.value?.getDuration?.() || 0)}`;

    const sortedUsers = useMemo(() => {
        return Object.entries(_us)
            .sort((a, b) => a[1].name.toLowerCase().localeCompare(b[1].name.toLowerCase()));
    }, [_us]);

    const videoTournaments = useMemo(() => {
        if (!_repo) return [];
        return _repo.index.tournaments
            .map((t, idx) => ({ t, idx }))
            .filter(({ t }) => (t.n_videos || 0) > 0)
            .sort((a, b) => (b.t.n_videos || 0) - (a.t.n_videos || 0));
    }, [_repo]);

    const videoPlayers = useMemo(() => {
        if (!_repo) return [];
        return _repo.index.players
            .map((p, idx) => ({ p, idx }))
            .filter(({ p }) => (p.n_videos || 0) > 0)
            .sort((a, b) => (b.p.n_videos || 0) - (a.p.n_videos || 0))
            .slice(0, 35);
    }, [_repo]);

    return (
        <>
            <div class="container">
                <div class="video-section">
                    <div class="video-with-controls">
                        <div class="controls">
                            <button onClick={() => togglePlayPause()}>{playPauseText}</button>
                            <span class="time-display">{timeDisplayText}</span>
                            <span class="nav-group">
                                <button onClick={() => prevSet()} title="Previous set (Shift+S)">{'\u25C0'}Set</button>
                                <button onClick={() => nextSet()} title="Next set (S)">Set{'\u25B6'}</button>
                            </span>
                            <span class="nav-group">
                                <button onClick={() => prevChapter()} title="Previous game (Shift+G)">{'\u25C0'}Game</button>
                                <button onClick={() => nextChapter()} title="Next game (G)">Game{'\u25B6'}</button>
                            </span>
                            <span class="nav-group">
                                <button onClick={() => prevQueenKill()} title="Previous queen kill (Shift+E)">{'\u25C0'}Egg</button>
                                <button onClick={() => nextQueenKill()} title="Next queen kill (E)">Egg{'\u25B6'}</button>
                            </span>
                            <span class="nav-group">
                                <button onClick={() => prevHighlight()} title="Previous highlight (Shift+H)">{'\u25C0'}HL</button>
                                <button onClick={() => nextHighlight()} title="Next highlight (H)">HL{'\u25B6'}</button>
                            </span>
                            <button
                                class={_hme ? 'highlight-mode-active' : ''}
                                onClick={toggleHighlightMode}
                                title="Auto-play highlights (A)"
                            >{highlightBtnText}</button>
                            <button onClick={cycleTeamToggle} title="Toggle team perspective (T)">{teamToggleText}</button>
                            {isWasmMode && teamPriorAllowed && (
                                <button
                                    class={`skill-toggle-btn${_skill ? ' active' : ''}`}
                                    onClick={toggleSkill}
                                    title="Team prior: pregame win odds from the players' skill ratings (KQTrueSkill), folded into the cb56 model. Off = in-game state only."
                                >{_skill ? '\u2605 Team prior: ON' : '\u2606 Team prior: OFF'}</button>
                            )}
                            <button onClick={() => setHideOverlay(!hideOverlay)} title="Toggle map overlay (O)">{hideOverlay ? 'Overlay: Off' : 'Overlay: On'}</button>
                            <button
                                onClick={handleCalibrateClick}
                                title="Click to calibrate game rectangle"
                                style={calibrateBg ? `background:${calibrateBg}` : ''}
                            >{calibrateText}</button>
                        </div>
                        <div class="video-and-snail">
                            <div class="video-wrapper">
                                <div id="player"></div>
                                {playbackBlocked.value && (
                                    <div class="play-hint">Your browser blocked autoplay. Click the video once to start it; after that the timeline and buttons will play it.</div>
                                )}
                                {autoMuted.value && !playbackBlocked.value && (
                                    <button class="play-hint muted" onClick={() => { const p = ytPlayer.value; if (p) { p.unMute(); autoMuted.value = false; } }}
                                        title="The video was muted so the browser would let it start">{'\u{1F507}'} Muted to autoplay. Click to unmute</button>
                                )}
                                {calibrating ? (
                                    <div
                                        ref={overlayRef}
                                        id="cfOverlay"
                                        class="cf-overlay"
                                        style="pointer-events:auto;cursor:crosshair;background:rgba(0,0,0,0.15);"
                                        onClick={handleOverlayClick}
                                    ></div>
                                ) : !hideOverlay ? (
                                    <MapOverlay
                                        ch={_ch}
                                        currentTime={_ct}
                                        flipForGold={_ffg}
                                        chapterData={_cd}
                                    />
                                ) : null}
                            </div>
                            <SnailBar ch={_ch} currentTime={_ct} flipForGold={_ffg} chapterData={_cd} />
                            <PiecePanel ch={_ch} currentTime={_ct} />
                        </div>
                    </div>

                    <WhyPanel ch={_ch} currentTime={_ct} flipForGold={_ffg} chapterData={_cd} onSeek={handleSeek} />

                    <KeyboardHints />

                    <HighlightDebug
                        highlights={_ph}
                        highlightCount={_phc}
                        lowlightCount={_plc}
                        lastHighlightIndex={_lhi}
                        selectedUserId={_su}
                        selectedPosition={_sp}
                        users={_us}
                        currentChapterIndex={_ci}
                        chapters={_chs}
                        onHighlightClick={handleHighlightClick}
                    />
                </div>

                <div class="chapter-sidebar">
                    <div class="sidebar-header">
                        <div class="sidebar-title-row">
                            <h2>Chapters</h2>
                            {isWasmMode && <span class="wasm-pill" title="All win probabilities, counterfactuals & Why attributions computed live in browser WASM">WASM cb56</span>}
                        </div>
                        <div class="source-picker">
                            <select
                                value={_srcKey}
                                disabled={loadingSource}
                                onChange={(e) => {
                                    const val = (e.target as HTMLSelectElement).value;
                                    loadSourceByKey(val, { cueVideo: true });
                                }}
                                title="Choose a tournament, spotlight playlist, frequent player (computed in browser WASM), or pre-baked JSON"
                            >
                                <option value="kq50-finals">{'\uD83C\uDFC6'} KQ50 Finals (15 calibrated · WASM)</option>
                                <option value="featured">{'\u2728'} Spotlight Video Games ({_repo?.featured.videos.length || 69} games · 19 tourns)</option>
                                {videoTournaments.length > 0 && (
                                    <optgroup label={`2026 Tournaments with Video (${videoTournaments.length})`}>
                                        {videoTournaments.map(({ t, idx }) => (
                                            <option key={`t:${idx}`} value={`t:${idx}`}>
                                                {t.name} ({t.n_videos} vids{t.n_rated ? ` · ${t.n_rated}\u2605` : ''})
                                            </option>
                                        ))}
                                    </optgroup>
                                )}
                                {videoPlayers.length > 0 && (
                                    <optgroup label="Frequent Players with Video (Top 35)">
                                        {videoPlayers.map(({ p, idx }) => (
                                            <option key={`p:${idx}`} value={`p:${idx}`}>
                                                {p.name} ({p.n_videos} vids)
                                            </option>
                                        ))}
                                    </optgroup>
                                )}
                                <optgroup label="Pre-baked JSON (Python)">
                                    <option value="json:chapters/tournaments/kq50-finals.json.gz">KQ50 Finals (pre-baked EBM · 1.59 MB)</option>
                                    <option value="json:chapters/league_nights/sf-2026-02-24.json.gz">SF League Night 2026-02-24 (2.85 MB)</option>
                                    <option value="json:chapters/tournaments/842.json.gz">Tournament 842 (pre-baked)</option>
                                    <option value="json:chapters/favorites/master-joe.json.gz">Master Joe's favorites (BB5 + Spring Queening '24)</option>
                                </optgroup>
                            </select>
                        </div>
                        {_wstat && (
                            <div class="wasm-status-line">{loadingSource ? 'Loading...' : _wstat}</div>
                        )}
                        {_dlm && !_wstat && (
                            <div style="font-size:0.75em;color:#888;margin-bottom:4px;">
                                Data: {formatDataAge(_dlm)}
                            </div>
                        )}
                        <input
                            type="text"
                            placeholder="Filter by map, winner..."
                            value={filter}
                            onInput={(e) => setFilter((e.target as HTMLInputElement).value)}
                        />
                        {Object.keys(_vs).length > 1 && (
                            <div class="cab-filter">
                                <button
                                    class={`cab-filter-btn${!_cabFilter ? ' active' : ''}`}
                                    onClick={() => { cabFilter.value = null; currentVideoSource.value = null; }}
                                >All</button>
                                {Object.entries(_vs).map(([key, v]) => (
                                    <button
                                        key={key}
                                        class={`cab-filter-btn${_cabFilter === key ? ' active' : ''}`}
                                        onClick={() => {
                                            const newFilter = _cabFilter === key ? null : key;
                                            cabFilter.value = newFilter;
                                            currentVideoSource.value = newFilter;
                                            if (newFilter && _vs[newFilter]) {
                                                const targetId = _vs[newFilter].video_id;
                                                const p = ytPlayer.value;
                                                if (p && targetId !== videoId.value) {
                                                    videoId.value = targetId;
                                                    p.loadVideoById(targetId, getCurrentTime());
                                                }
                                            }
                                        }}
                                    >{v.label}</button>
                                ))}
                            </div>
                        )}
                        <div class="position-selector">
                            <label>Player:</label>
                            {sortedUsers.length === 0 ? (
                                <span style="color:#888;font-style:italic;">No logged in users</span>
                            ) : (
                                <select
                                    value={_su || ''}
                                    onChange={(e) => {
                                        handlePlayerSelect((e.target as HTMLSelectElement).value);
                                    }}
                                >
                                    <option value="">Select player...</option>
                                    {sortedUsers.map(([uid, info]) => (
                                        <option key={uid} value={uid}>{info.name}</option>
                                    ))}
                                </select>
                            )}
                        </div>
                        <div class="position-selector">
                            <label>Position:</label>
                            <select
                                value={_sp || ''}
                                onChange={(e) => handlePositionSelect((e.target as HTMLSelectElement).value)}
                            >
                                <option value="">Or by position...</option>
                                <option value="10">1 - {'\u25A6'} Blue Checkers</option>
                                <option value="8">2 - {'\uD83D\uDC80'} Blue Skull</option>
                                <option value="2">3 - {'\uD83D\uDC51'} Blue Queen</option>
                                <option value="9">4 - {'\uD83D\uDCAA'} Blue Abs</option>
                                <option value="7">5 - {'\u2630'} Blue Stripes</option>
                                <option value="6">6 - {'\u25A6'} Gold Checkers</option>
                                <option value="4">7 - {'\uD83D\uDC80'} Gold Skull</option>
                                <option value="1">8 - {'\uD83D\uDC51'} Gold Queen</option>
                                <option value="5">9 - {'\uD83D\uDCAA'} Gold Abs</option>
                                <option value="3">0 - {'\u2630'} Gold Stripes</option>
                            </select>
                            {(_su || _sp) && (
                                <span>
                                    <span class="good-prob">{_phc}</span> / <span class="bad-prob">{_plc}</span>
                                </span>
                            )}
                        </div>
                    </div>
                    <ChapterList
                        chapters={_chs}
                        currentChapterIndex={_ci}
                        selectedPosition={_sp}
                        selectedUserId={_su}
                        favoriteTeam={_ft}
                        filter={filter}
                        videos={_vs}
                        cabFilter={_cabFilter}
                        onJumpToChapter={handleJumpToChapter}
                        onSeek={handleSeek}
                    />
                </div>
            </div>

            {/* Mobile toggle button */}
            <button
                class="mobile-toggle"
                onClick={() => {
                    setMobileControlsVisible(!mobileControlsVisible);
                }}
            >{mobileControlsVisible ? '\u2715' : '\u2630'}</button>

            {/* Mobile control bar */}
            <div class={`mobile-controls${mobileControlsVisible ? ' visible' : ''}`}>
                <div class="mobile-nav-row">
                    <div class="nav-group-left">
                        <button onClick={() => prevSet()}>{'\u25C0\u25C0'} S</button>
                        <button onClick={() => prevChapter()}>{'\u25C0'} G</button>
                        <button onClick={() => prevHighlight()}>{'\u25C0'} H</button>
                        {sortedUsers.length > 0 && (
                            <select
                                class="mobile-select"
                                value={_su || ''}
                                onChange={(e) => handlePlayerSelect((e.target as HTMLSelectElement).value)}
                            >
                                <option value="">Player...</option>
                                {sortedUsers.map(([uid, info]) => (
                                    <option key={uid} value={uid}>{info.name}</option>
                                ))}
                            </select>
                        )}
                    </div>
                    <div class="nav-group-right">
                        <button onClick={() => nextSet()}>S {'\u25B6\u25B6'}</button>
                        <button onClick={() => nextChapter()}>G {'\u25B6'}</button>
                        <button onClick={() => nextHighlight()}>H {'\u25B6'}</button>
                        <button
                            class={_hme ? 'highlight-mode-active' : ''}
                            onClick={toggleHighlightMode}
                        >{mHighlightBtnText}</button>
                        <select
                            class="mobile-select"
                            value={_sp || ''}
                            onChange={(e) => handlePositionSelect((e.target as HTMLSelectElement).value)}
                        >
                            <option value="">Position...</option>
                            <option value="10">1 {'\u25A6'} Blue Chk</option>
                            <option value="8">2 {'\uD83D\uDC80'} Blue Skl</option>
                            <option value="2">3 {'\uD83D\uDC51'} Blue Qn</option>
                            <option value="9">4 {'\uD83D\uDCAA'} Blue Abs</option>
                            <option value="7">5 {'\u2630'} Blue Str</option>
                            <option value="6">6 {'\u25A6'} Gold Chk</option>
                            <option value="4">7 {'\uD83D\uDC80'} Gold Skl</option>
                            <option value="1">8 {'\uD83D\uDC51'} Gold Qn</option>
                            <option value="5">9 {'\uD83D\uDCAA'} Gold Abs</option>
                            <option value="3">0 {'\u2630'} Gold Str</option>
                        </select>
                    </div>
                </div>
            </div>

        </>
    );
}
