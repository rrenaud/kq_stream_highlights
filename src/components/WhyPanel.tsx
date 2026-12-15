import { useState } from 'preact/hooks';
import type { Chapter, ChapterData, ModelTimelinePoint } from '../types';
import { findClosestPoint } from '../timeline';
import { formatTime, probToColor } from '../utils';
import { ContributionBars } from './ContributionBars';

// "Why" view for EBM models: each point's `x` holds additive logit
// contributions (Blue-positive) per game concept, summing to logit P(blue).
// Contributions are relative to an even game (50%), because the model is
// exactly Blue/Gold symmetric.

const FULL_PTS = 30;      // bar/lane scale in points from 50%, fixed so bars never rescale
// Same blue/gold gradient as the snail bar: color says what win chance that much push alone gives.
const BLUE = probToColor(1);
const GOLD = probToColor(0);
const C_MID = probToColor(0.5);
const C_BLUE_FULL = probToColor(0.5 + FULL_PTS / 100);
const C_GOLD_FULL = probToColor(0.5 - FULL_PTS / 100);
const GHOST_SECONDS = 5;  // tick showing the value this many seconds ago

interface Concept {
    key: string;
    label: string;
    hint: string;
    groups: string[];
}

// Fixed order: rows never re-sort, so each concept stays where you saw it.
// Ranked by share of logit variance explained (cov(row, total) / var(total),
// time-weighted over the KQ50 finals): eggs 30%, snail 23%, berries 20%,
// pieces 20%, gates 7%. Map & berries left (1%) is not shown, so the rows
// sum to the Total row only up to that small remainder.
const BASE_CONCEPTS: Concept[] = [
    { key: 'eggs', label: 'Queen lives', hint: 'Eggs left on each side',
      groups: ['blue_eggs', 'gold_eggs'] },
    { key: 'snail', label: 'Snail', hint: 'Snail position and who is riding it',
      groups: ['snail'] },
    { key: 'berries', label: 'Berries in', hint: 'Berries deposited (economic win race)',
      groups: ['blue_berries', 'gold_berries'] },
    { key: 'pieces', label: 'Pieces', hint: 'Workers: speed, wings, berries in hand',
      groups: ['blue_warriors', 'gold_warriors', 'blue_workers', 'gold_workers'] },
    { key: 'gates', label: 'Gates', hint: 'Speed and warrior gate control',
      groups: ['maidens'] },
];

const SKILL_CONCEPT: Concept = {
    key: 'skill', label: 'Team prior', hint: 'Pregame edge from the players\' skill ratings (KQTrueSkill)',
    groups: ['skill'],
};

const sigmoid = (z: number) => 1 / (1 + Math.exp(-z));
/** Percentage points this logit push alone would move an even (50%) game. */
const ptsFromEven = (z: number) => Math.round(Math.abs(sigmoid(z) - 0.5) * 100);
/** Signed bar/lane extent in [-1, 1]: points from an even game, so length matches the label. */
const signedFrac = (z: number) => Math.max(-1, Math.min(1, (sigmoid(z) - 0.5) * 100 / FULL_PTS));
const clampFrac = (z: number) => Math.abs(signedFrac(z));

function conceptsForTimeline(timeline: ModelTimelinePoint[]): Concept[] {
    const hasSkill = timeline.some(pt => pt.x && Math.abs(pt.x.skill || 0) > 1e-4);
    return hasSkill ? [...BASE_CONCEPTS, SKILL_CONCEPT] : BASE_CONCEPTS;
}

function conceptValues(pt: ModelTimelinePoint, concepts: Concept[]): number[] {
    const x = pt.x || {};
    return concepts.map(c => c.groups.reduce((s, g) => s + (x[g] || 0), 0));
}

function ebmTimeline(ch: Chapter): ModelTimelinePoint[] | null {
    for (const tl of Object.values(ch.model_timelines || {})) {
        if (tl && tl.length > 1 && tl[0].x) return tl;
    }
    return null;
}

interface WhyPanelProps {
    ch: Chapter | null;
    currentTime: number;
    flipForGold: boolean;
    chapterData: ChapterData | null;
    onSeek: (time: number, videoSource?: string) => void;
}

type Tab = 'why' | 'whatif';

export function WhyPanel(props: WhyPanelProps) {
    const { ch, currentTime, flipForGold, onSeek } = props;
    const [tab, setTabState] = useState<Tab>(
        (localStorage.getItem('cfPanelTab') as Tab) || 'why');
    const [hover, setHover] = useState<{ t: number, x: number } | null>(null);
    const setTab = (t: Tab) => { localStorage.setItem('cfPanelTab', t); setTabState(t); };

    const timeline = ch ? ebmTimeline(ch) : null;
    const tabs = timeline ? (
        <div class="why-tabs" role="tablist">
            <button role="tab" aria-selected={tab === 'why'} class={tab === 'why' ? 'active' : ''}
                onClick={() => setTab('why')}>Why</button>
            <button role="tab" aria-selected={tab === 'whatif'} class={tab === 'whatif' ? 'active' : ''}
                onClick={() => setTab('whatif')}>What-if</button>
        </div>
    ) : null;

    if (!ch || !timeline || tab === 'whatif') {
        return <div>{tabs}<ContributionBars {...props} /></div>;
    }

    const t0 = timeline[0].t;
    const t1 = timeline[timeline.length - 1].t;
    if (currentTime < ch.start_time - 2 || currentTime > ch.end_time + 2) {
        return <div>{tabs}<div class="why-panel why-idle">Why panel: play a game to see what's driving its win probability.</div></div>;
    }
    const concepts = conceptsForTimeline(timeline);
    const now = findClosestPoint(timeline, Math.max(t0, Math.min(currentTime, t1)))!;
    const ghost = findClosestPoint(timeline, Math.max(t0, Math.min(currentTime, t1) - GHOST_SECONDS))!;
    const vals = conceptValues(now, concepts);
    const ghostVals = conceptValues(ghost, concepts);
    const safeLogit = (p: number) => {
        const cp = Math.max(1e-4, Math.min(1 - 1e-4, p));
        return Math.log(cp / (1 - cp));
    };
    const totalLogit = safeLogit(now.p);
    const ghostLogit = safeLogit(ghost.p);

    const persp = flipForGold ? 'gold' : 'blue';
    const pPersp = flipForGold ? 1 - now.p : now.p;
    const leader = now.p >= 0.5 ? 'Blue' : 'Gold';

    // Precompute lane series once per timeline (cached on the chapter object).
    const cache = ch as unknown as { _whySeries?: { tl: ModelTimelinePoint[], v: number[][] } };
    if (!cache._whySeries || cache._whySeries.tl !== timeline) {
        cache._whySeries = { tl: timeline, v: timeline.map(pt => conceptValues(pt, concepts)) };
    }
    const series = cache._whySeries.v;

    const hoverPt = hover ? findClosestPoint(timeline, hover.t) : null;
    const hoverIdx = hoverPt ? timeline.indexOf(hoverPt) : -1;

    const timeToFrac = (t: number) => (t - t0) / Math.max(1e-6, t1 - t0);
    const onLaneMove = (e: MouseEvent) => {
        const r = (e.currentTarget as HTMLElement).getBoundingClientRect();
        const f = Math.max(0, Math.min(1, (e.clientX - r.left) / r.width));
        const panel = (e.currentTarget as HTMLElement).closest('.why-panel')!.getBoundingClientRect();
        setHover({ t: t0 + f * (t1 - t0), x: e.clientX - panel.left });
    };
    const onLaneClick = (e: MouseEvent) => {
        const r = (e.currentTarget as HTMLElement).getBoundingClientRect();
        const f = Math.max(0, Math.min(1, (e.clientX - r.left) / r.width));
        onSeek(t0 + f * (t1 - t0), ch.video_source);
    };

    const rows = [
        ...concepts.map((c, i) => ({
            key: c.key, label: c.label, hint: c.hint, v: vals[i], g: ghostVals[i],
            lane: series.map(s => s[i]), total: false,
        })),
    ];
    const totalLane = timeline.map(pt => safeLogit(pt.p));

    return (
        <div>
            {tabs}
            <div class="why-panel">
                <div class="why-head">
                    <div class="why-headline">
                        <span class="why-hero">{Math.round(pPersp * 100)}%</span>
                        <span class="why-hero-label">
                            {persp === 'blue' ? 'Blue' : 'Gold'} win probability
                        </span>
                    </div>
                    <div class="why-sub">
                        Each row: how many points that part of the game alone would move an even (50%) game.
                        Rows combine (in log-odds) into the total. {leader} leads.
                    </div>
                </div>

                <div class="why-grid">
                    <div class="why-colhead why-col-label"></div>
                    <div class="why-colhead why-col-bar">
                        <span style={`color:${BLUE}`}>{'◀'} helps Blue</span>
                        <span style={`color:${GOLD}`}>helps Gold {'▶'}</span>
                    </div>
                    <div class="why-colhead why-col-val">pts</div>
                    <div class="why-colhead why-col-lane">
                        <span>whole game {'·'} blue up, gold down {'·'} click to seek</span>
                    </div>

                    {rows.map(r => (
                        <WhyRow key={r.key} label={r.label} hint={r.hint} v={r.v} g={r.g}
                            lane={r.lane} timeline={timeline} timeToFrac={timeToFrac}
                            nowFrac={timeToFrac(Math.max(t0, Math.min(currentTime, t1)))}
                            hoverIdx={hoverIdx} onMove={onLaneMove} onLeave={() => setHover(null)}
                            onClick={onLaneClick} />
                    ))}
                    <WhyRow label="Total" hint="Sum of all rows = model's win probability (log-odds)"
                        v={totalLogit} g={ghostLogit} lane={totalLane} timeline={timeline}
                        timeToFrac={timeToFrac} nowFrac={timeToFrac(Math.max(t0, Math.min(currentTime, t1)))}
                        hoverIdx={hoverIdx} onMove={onLaneMove} onLeave={() => setHover(null)}
                        onClick={onLaneClick} total />
                </div>

                {hoverPt && hoverIdx >= 0 && (
                    <div class={`why-tooltip${hover!.x > 420 ? ' why-tooltip-left' : ''}`} style={`left:${hover!.x}px`}>
                        <div class="why-tt-time">{formatTime(hoverPt.t - ch.start_time)} into game {'·'} Blue {Math.round(hoverPt.p * 100)}%</div>
                        {concepts.map((c, i) => {
                            const v = series[hoverIdx][i];
                            if (ptsFromEven(v) < 1) return null;
                            return (
                                <div class="why-tt-row" key={c.key}>
                                    <span class="why-tt-swatch" style={`background:${v > 0 ? BLUE : GOLD}`}></span>
                                    <span class="why-tt-label">{c.label}</span>
                                    <span class="why-tt-val">{ptsFromEven(v)} {v > 0 ? 'Blue' : 'Gold'}</span>
                                </div>
                            );
                        })}
                    </div>
                )}
            </div>
        </div>
    );
}

interface WhyRowProps {
    label: string;
    hint: string;
    v: number;
    g: number;
    lane: number[];
    timeline: ModelTimelinePoint[];
    timeToFrac: (t: number) => number;
    nowFrac: number;
    hoverIdx: number;
    onMove: (e: MouseEvent) => void;
    onLeave: () => void;
    onClick: (e: MouseEvent) => void;
    total?: boolean;
}

const LANE_W = 400;
const LANE_H = 26;

function WhyRow({ label, hint, v, g, lane, timeline, timeToFrac, nowFrac, hoverIdx,
                  onMove, onLeave, onClick, total }: WhyRowProps) {
    const frac = clampFrac(v);
    const pts = ptsFromEven(v);
    const side = v >= 0 ? 'blue' : 'gold';
    const ghostFrac = clampFrac(g) * (g >= 0 ? -1 : 1);  // -1..1, negative = blue (left)
    const moved = Math.abs(v - g) > 0.08;

    // Step-area paths split at zero: blue above the midline, gold below.
    const mid = LANE_H / 2;
    const yOf = (z: number) => mid - signedFrac(z) * (mid - 1);
    let pathBlue = `M0,${mid}`;
    let pathGold = `M0,${mid}`;
    for (let i = 0; i < lane.length; i++) {
        const x = timeToFrac(timeline[i].t) * LANE_W;
        const xNext = i + 1 < lane.length ? timeToFrac(timeline[i + 1].t) * LANE_W : LANE_W;
        const yb = yOf(Math.max(0, lane[i]));
        const yg = yOf(Math.min(0, lane[i]));
        pathBlue += `L${x.toFixed(1)},${yb.toFixed(1)}L${xNext.toFixed(1)},${yb.toFixed(1)}`;
        pathGold += `L${x.toFixed(1)},${yg.toFixed(1)}L${xNext.toFixed(1)},${yg.toFixed(1)}`;
    }
    pathBlue += `L${LANE_W},${mid}Z`;
    pathGold += `L${LANE_W},${mid}Z`;
    const gradId = `why-grad-${label.replace(/\W+/g, '-')}`;
    const hoverX = hoverIdx >= 0 ? timeToFrac(timeline[hoverIdx].t) * LANE_W : null;

    return (
        <>
            <div class={`why-label${total ? ' why-total' : ''}`} title={hint}>{label}</div>
            <div class="why-bar" title={`${label}: ${pts} pts toward ${side === 'blue' ? 'Blue' : 'Gold'}`}>
                <div class="why-bar-half why-bar-left">
                    {v > 0 && <div class="why-fill" style={`width:${frac * 100}%;background:linear-gradient(to left, ${C_MID}, ${C_BLUE_FULL}) right / ${100 / Math.max(frac, 0.01)}% 100% no-repeat`}></div>}
                </div>
                <div class="why-bar-half why-bar-right">
                    {v < 0 && <div class="why-fill" style={`width:${frac * 100}%;background:linear-gradient(to right, ${C_MID}, ${C_GOLD_FULL}) left / ${100 / Math.max(frac, 0.01)}% 100% no-repeat`}></div>}
                </div>
                {moved && <div class="why-ghost" style={`left:${50 + ghostFrac * 50}%`}
                    title={`${GHOST_SECONDS}s ago`}></div>}
                <div class="why-spine"></div>
            </div>
            <div class={`why-val${total ? ' why-total' : ''}`}>
                {pts >= 1 ? <>{pts}<span class="why-val-team"> {side === 'blue' ? 'B' : 'G'}</span></> : <span class="why-val-zero">{'–'}</span>}
            </div>
            <div class="why-lane" onMouseMove={onMove} onMouseLeave={onLeave} onClick={onClick}>
                <svg viewBox={`0 0 ${LANE_W} ${LANE_H}`} preserveAspectRatio="none">
                    <defs>
                        <linearGradient id={gradId} gradientUnits="userSpaceOnUse" x1="0" y1={yOf(Infinity)} x2="0" y2={yOf(-Infinity)}>
                            <stop offset="0" stop-color={C_BLUE_FULL} />
                            <stop offset="0.5" stop-color={C_MID} />
                            <stop offset="1" stop-color={C_GOLD_FULL} />
                        </linearGradient>
                    </defs>
                    <path d={pathBlue} fill={`url(#${gradId})`} fill-opacity={total ? 1 : 0.85} />
                    <path d={pathGold} fill={`url(#${gradId})`} fill-opacity={total ? 1 : 0.85} />
                    <line x1="0" y1={mid} x2={LANE_W} y2={mid} stroke="#3a3a3a" stroke-width="1" vector-effect="non-scaling-stroke" />
                    {hoverX !== null && <line x1={hoverX} y1="0" x2={hoverX} y2={LANE_H} stroke="#aaa" stroke-width="1" vector-effect="non-scaling-stroke" />}
                    <line x1={nowFrac * LANE_W} y1="0" x2={nowFrac * LANE_W} y2={LANE_H} stroke="#fff" stroke-width="2" vector-effect="non-scaling-stroke" />
                </svg>
            </div>
        </>
    );
}
