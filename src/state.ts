import { signal, computed } from '@preact/signals';
import type { Chapter, ChapterData, FlatQueenKill, PlayerHighlight, PositionId, UserInfo, VideoSource } from './types';
import type { KQAnnotator } from './wasm/annotator';
import type { GameRepoClient } from './wasm/kqpClient';
import { shouldFlipForGold } from './utils';

// Core player state
export const ytPlayer = signal<YT.Player | null>(null);
export const chapters = signal<Chapter[]>([]);
export const queenKills = signal<FlatQueenKill[]>([]);
export const currentChapterIndex = signal(-1);
export const lastQueenKillIndex = signal(-1);
export const currentTime = signal(0);

// Team & perspective
export const favoriteTeam = signal<'blue' | 'gold' | null>(null);

// Player/position selection
export const selectedPosition = signal<PositionId | null>(null);
export const selectedUserId = signal<string | null>(null);

// Highlights
export const playerHighlights = signal<PlayerHighlight[]>([]);
export const playerHighlightCount = signal(0);
export const playerLowlightCount = signal(0);
export const lastHighlightIndex = signal(-1);
export const highlightModeEnabled = signal(false);

// Data
export const users = signal<Record<string, UserInfo>>({});
export const videoId = signal<string | null>(null);
export const chapterData = signal<ChapterData | null>(null);
export const youtubeApiReady = signal(false);
export const dataLastModified = signal<string | null>(null);

// Multi-video support
export const videos = signal<Record<string, VideoSource>>({});
export const currentVideoSource = signal<string | null>(null);
export const cabFilter = signal<string | null>(null);

// In-browser WASM engine & KQP game-index state
export const wasmAnnotator = signal<KQAnnotator | null>(null);
export const gameRepo = signal<GameRepoClient | null>(null);
// Team prior (pregame player-skill ratings fed to cb56) is opt-in: off and hidden from the UI
// unless the page is opened with ?team_prior=1, which turns it on and shows its toggle.
export const teamPriorAllowed = typeof window !== 'undefined'
    && new URLSearchParams(window.location.search).get('team_prior') === '1';
export const skillEnabled = signal(teamPriorAllowed);
export const wasmVersion = signal(0);
export const wasmStatus = signal<string | null>(null);
export const activeSourceKey = signal<string>('featured');

// Computed values
export const currentChapter = computed(() => {
    const idx = currentChapterIndex.value;
    const chs = chapters.value;
    return idx >= 0 && idx < chs.length ? chs[idx] : null;
});

export const flipForGold = computed(() => {
    const ch = currentChapter.value;
    if (!ch) return false;
    return shouldFlipForGold(ch, selectedPosition.value, selectedUserId.value, favoriteTeam.value);
});

// Player helpers (operate on ytPlayer signal directly)
export function getCurrentTime(): number {
    const p = ytPlayer.value;
    return p && p.getCurrentTime ? p.getCurrentTime() : 0;
}

export function getDuration(): number {
    const p = ytPlayer.value;
    return p && p.getDuration ? p.getDuration() : 0;
}

// Browsers block a YouTube embed from starting until the page (or the video) has been
// interacted with. Until it starts, getCurrentTime() can sit at the old position, so we
// remember the last seek and show it, retry muted (muted autoplay is always allowed),
// and if that also fails, ask the user to click the video once.
export const playbackBlocked = signal(false);   // show "click the video" hint
export const autoMuted = signal(false);          // we muted it so it could start
let pendingSeek: number | null = null;

const notStarted = (p: YT.Player) => {
    const st = p.getPlayerState();
    return st === -1 || st === 5;  // unstarted / cued
};

/** Time to show: the pending seek target while the player hasn't started yet. */
export function displayTime(p: YT.Player): number {
    if (pendingSeek !== null && notStarted(p)) return pendingSeek;
    return p.getCurrentTime();
}

export function onPlaybackStarted(): void {
    pendingSeek = null;
    playbackBlocked.value = false;
}

export function seekTo(seconds: number): void {
    const p = ytPlayer.value;
    if (!p || !p.seekTo) return;
    p.seekTo(seconds, true);
    if (notStarted(p)) {
        pendingSeek = seconds;
        currentTime.value = seconds;
    }
}

/** playVideo(), retrying muted if the browser blocks it, then hinting a click. */
export function startPlayback(p: YT.Player | null = ytPlayer.value): void {
    if (!p) return;
    p.playVideo();
    setTimeout(() => {
        if (!notStarted(p)) return;
        p.mute();
        autoMuted.value = true;
        p.playVideo();
        setTimeout(() => { if (notStarted(p)) playbackBlocked.value = true; }, 1500);
    }, 1200);
}

export function togglePlayPause(): void {
    const p = ytPlayer.value;
    if (!p) return;
    const playerState = p.getPlayerState();
    if (playerState === YT.PlayerState.PLAYING) {
        p.pauseVideo();
    } else {
        startPlayback(p);
    }
}
