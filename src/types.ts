export type MapName = 'Day' | 'Dusk' | 'Night' | 'Twilight';
export type Team = 'gold' | 'blue';
export type PositionId = string;

export interface AffineTransform {
    a_x: number;
    b_x: number;
    a_y: number;
    b_y: number;
}

export interface QueenKill {
    time: number;
    victim: number;
}

export interface PlayerEvent {
    time: number;
    delta: number;
    type: string;
    positions?: number[];
    id?: number;
    values?: string[];
    ml_score?: number;
}

export interface KillEvent {
    killer: number;
    victim: number;
    time: number;
}

export interface TimelinePoint {
    t: number;
    p: number;
}

export interface ModelTimelinePoint extends TimelinePoint {
    c?: Record<string, number>;
    eg?: number[];
    ee?: [number, number];
    bg?: (number | null)[];
    bc?: [number, number];
    bd?: [number[], number[]];  // per-team berry deltas [blue, gold]
    sx?: number;      // snail pixel x (screen frame) at this event
    sv?: number;      // snail velocity px/s (screen frame), absent when idle
    sr?: number;      // pid riding the snail, absent when none
    sp?: number[];    // 12 probabilities at each discrete snail position
    sc?: number;      // current snail position index (0-11)
    st?: number;      // takeover probability (opponent takes snail)
    fp?: number[];        // 70 formation probs (35 blue sweep + 35 gold sweep)
    fi?: [number, number]; // current formation index [blue, gold]
    pw?: number[][];      // per-worker form code [team][stripes,abs,skulls,checks]: speed|wings<<1|berry<<2
    pf?: (number | null)[][][]; // per-worker P(blue) as [drone, drone+berry, speed drone, warrior, speed warrior, speed drone+berry]
    x?: Record<string, number>; // EBM logit contributions by group (Blue-positive)
}

export interface VideoSource {
    video_id: string;
    label: string;
}

export interface MatchInfo {
    blue: string;
    gold: string;
}

export interface Chapter {
    title: string;
    start_time: number;
    end_time: number;
    duration: number;
    map: MapName;
    winner: Team;
    win_condition: string;
    game_id: number;
    set_number: number;
    is_set_start: boolean;
    match_info?: MatchInfo;
    queen_kills?: QueenKill[];
    player_events?: PlayerEvent[];
    kill_events?: KillEvent[];
    win_timeline?: TimelinePoint[];
    model_timelines?: Record<string, ModelTimelinePoint[]>;
    users?: Record<string, string | number>;
    gold_on_left?: boolean;
    hivemind_url: string;
    video_source?: string;
    _timelineFields?: Record<string, boolean>;
}

export interface UserInfo {
    name: string;
    scene?: string;
}

export interface ChapterData {
    video_id: string | null;
    chapters: Chapter[];
    users: Record<string, UserInfo>;
    game_transform?: AffineTransform;
    videos?: Record<string, VideoSource>;
    /** Pre-baked files only: URL (relative to this file) of a gzipped KQE2 block with these games' events (bake_cb56_team_prior.py),
     *  so the viewer can replay them in the cb56 WASM like games from the index. */
    kqe2?: string;
}

export interface FlatQueenKill {
    time: number;
    victim: number;
    game_id: number;
    video_source?: string;
}

export interface PlayerHighlight {
    time: number;
    delta: number;
    type: string;
    game_id: number;
    set_number: number;
    event_id?: number;
    values?: string[];
    position: number | null;
    ml_score?: number;
    score?: number;
    id?: number;
    video_source?: string;
}

export interface HighImpactRange {
    start: number;
    end: number;
    delta: number;
}

export interface KDStats {
    kills: number;
    deaths: number;
}

export interface MapStructureInfo {
    maiden_info: [string, number, number][];
    left_berries_centroid: [number, number];
    right_berries_centroid: [number, number];
    snail_center: [number, number];
    blue_hive: [number, number];
    gold_hive: [number, number];
    gold_eggs_centroid: [number, number];
    snail_left: number;
    snail_right: number;
}

export interface SpeedGates {
    left: { gx: number; gy: number };
    right: { gx: number; gy: number };
}

export interface CalibrationClick {
    x: number;
    y: number;
}

export interface OverlayEntry {
    key: string;
    delta: number;
    rawDelta: number;
    x: number;
    y: number;
}
