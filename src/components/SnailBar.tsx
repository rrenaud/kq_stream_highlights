import type { Chapter, ChapterData, ModelTimelinePoint } from '../types';
import { MAP_STRUCTURE, SNAIL_CHUNKS } from '../constants';
import { probToColor } from '../utils';
import { findTimelinePoint } from '../timeline';

interface SnailBarProps {
    ch: Chapter | null;
    currentTime: number;
    flipForGold: boolean;
    chapterData: ChapterData | null;
}

// Exporter's snail grid frame (export_predictions.py SNAIL_LEFT_PX / RIGHT): sp[i]
// is the win chance with the snail at the centre of cell i, measured from gold's goal.
const GRID_LEFT_PX = 60, GRID_RIGHT_PX = 1860;
const RIDER_CHARS = ['stripes', 'abs', 'skulls', 'checks'];

/** Last point at or before `time` (the snail state in force), the next point's time, and the
 *  last nonzero snail velocity up to then (the snail keeps facing the way it last moved). */
function floorPoint(ch: Chapter, time: number): [ModelTimelinePoint, number, number] | null {
    if (!ch.model_timelines) return null;
    const tl = Object.values(ch.model_timelines).find(t => t && t.length && t[0].sx !== undefined);
    if (!tl) return null;
    let lo = 0, hi = tl.length - 1;
    if (time < tl[0].t) return [tl[0], tl[0].t, 0];
    while (lo < hi) {
        const mid = (lo + hi + 1) >> 1;
        if (tl[mid].t <= time) lo = mid; else hi = mid - 1;
    }
    let lastV = 0;
    for (let i = lo; i >= 0; i--) { if (tl[i].sv) { lastV = tl[i].sv!; break; } }
    return [tl[lo], lo + 1 < tl.length ? tl[lo + 1].t : tl[lo].t + 2, lastV];
}

/** In-game snail sprites (56x45, facing right): riderless, or carrying that team's character. */
function SnailIcon({ rider }: { rider: string | null }) {
    return <img class="snail-icon" src={`sprites/${rider ? `snail-${rider}` : 'snail'}.png`} alt="" />;
}

export function SnailBar({ ch, currentTime, flipForGold, chapterData }: SnailBarProps) {
    if (!ch || !chapterData || !ch.model_timelines || !ch.map || ch.gold_on_left === undefined) {
        return null;
    }

    const mapInfo = MAP_STRUCTURE[ch.map];
    if (!mapInfo) return null;

    const point = findTimelinePoint(ch, currentTime, 'sp');
    if (!point || !point.sp) return null;

    const sp = point.sp;
    const sc = point.sc;
    const st = point.st;

    const transform = chapterData.game_transform;
    const needsFlip = !ch.gold_on_left;

    // Compute left/right percentage positions for the bar
    // snail_left/snail_right are in game coordinates (gold_on_left reference frame)
    let leftPx = mapInfo.snail_left;
    let rightPx = mapInfo.snail_right;

    // When needsFlip (gold is on the right), mirror the x coordinates
    if (needsFlip) {
        leftPx = 1920 - mapInfo.snail_right;
        rightPx = 1920 - mapInfo.snail_left;
    }

    let leftPct: number, rightPct: number;
    if (transform) {
        leftPct = transform.a_x + transform.b_x * leftPx;
        rightPct = transform.a_x + transform.b_x * rightPx;
    } else {
        // No calibration — approximate using raw game coords over 1920px width
        leftPct = leftPx / 1920 * 100;
        rightPct = rightPx / 1920 * 100;
    }

    // Ensure left < right
    if (leftPct > rightPct) {
        [leftPct, rightPct] = [rightPct, leftPct];
    }

    // The sp array is in normalized order: index 0 = toward gold net (-0.5),
    // index 11 = toward blue net (+0.5). This is from gold_on_left perspective.
    // When flipForGold is true, we reverse so gold net is on left visually.
    // When flipForGold is false, blue perspective: index 0 (gold side) is left.
    // The normalized positions go from gold net to blue net.
    // On screen with gold_on_left: left = gold net, right = blue net (natural order).
    // When needsFlip (gold on right): left = blue net, right = gold net (reversed).
    // flipForGold reverses the display for gold's perspective.

    // Determine the display order of cells
    // sp[0] = gold net side, sp[11] = blue net side (normalized -0.5 to +0.5 * gold_sym)
    // In gold_on_left mode: screen left = gold net = sp[0], no reversal needed
    // In gold_on_right mode (!gold_on_left): screen left = blue net = sp[11], need reversal
    // flipForGold swaps perspective: if true, gold net should appear on left
    let displayProbs = [...sp];
    let displaySc = sc;

    // needsFlip means gold is on the right in the video
    // flipForGold means we want gold's perspective (gold on left)
    // If needsFlip XOR flipForGold, we need to reverse the array
    if (needsFlip !== flipForGold) {
        displayProbs.reverse();
        if (displaySc !== undefined) {
            displaySc = SNAIL_CHUNKS - 1 - displaySc;
        }
    }

    // For gold perspective, show 1-p (probability for gold instead of blue)
    if (flipForGold) {
        displayProbs = displayProbs.map(p => 1 - p);
    }

    const marginLeft = `${leftPct}%`;
    const marginRight = `${100 - rightPct}%`;

    // Compute takeover display probability
    let takeoverProb: number | undefined;
    if (st !== undefined) {
        takeoverProb = flipForGold ? 1 - st : st;
    }

    // Snail marker: exact pixel position, advanced by its velocity since the last event.
    let marker = null;
    const fp = floorPoint(ch, currentTime);
    if (fp && fp[0].sx !== undefined) {
        const [pt, nextT] = fp;
        const dt = Math.max(0, Math.min(currentTime, nextT) - pt.t);
        const px = pt.sx! + (pt.sv || 0) * dt;
        let lpx = mapInfo.snail_left, rpx = mapInfo.snail_right;
        if (needsFlip) [lpx, rpx] = [1920 - rpx, 1920 - lpx];
        let frac = Math.max(0, Math.min(1, (px - lpx) / (rpx - lpx)));
        let movingRight = fp[2] >= 0;  // faces the way it last moved; right before it has ever moved
        if (flipForGold) { frac = 1 - frac; movingRight = !movingRight; }
        // Local approximation of the win chance at this exact spot: linear between grid cells.
        const gpx = ch.gold_on_left ? px : 1920 - px;
        const fi = Math.max(0, Math.min(SNAIL_CHUNKS - 1,
            (gpx - GRID_LEFT_PX) / (GRID_RIGHT_PX - GRID_LEFT_PX) * SNAIL_CHUNKS - 0.5));
        const i0 = Math.floor(fi), i1 = Math.min(SNAIL_CHUNKS - 1, i0 + 1);
        const pBlue = sp[i0] + (sp[i1] - sp[i0]) * (fi - i0);
        const pShow = flipForGold ? 1 - pBlue : pBlue;
        const rider = pt.sr;
        const team = rider ? (rider % 2 === 0 ? 'blue' : 'gold') : null;
        const speed = rider && pt.pw ? (pt.pw[rider % 2][(rider - 3) >> 1] & 1) === 1 : false;
        marker = (
            <div class={`snail-marker${movingRight ? '' : ' facing-left'}`} style={`left:${(frac * 100).toFixed(2)}%`}
                title={`Snail ${team ? `ridden by ${team} ${RIDER_CHARS[((rider ?? 3) - 3) >> 1]}${speed ? ' (speed)' : ''}` : 'idle'}: about ${(pShow * 100).toFixed(0)}% here (interpolated between cells)`}>
                <span class="snail-marker-pct">{(pShow * 100).toFixed(0)}%</span>
                <span class="snail-marker-art"><SnailIcon rider={team ? `${team}-${RIDER_CHARS[((rider ?? 3) - 3) >> 1]}` : null} /></span>
                {speed ? <span class="snail-rider-speed">{'\u26a1'}</span> : null}
            </div>
        );
    }

    return (
        <div class="snail-bar" style={`margin-left:${marginLeft};margin-right:${marginRight};`}>
            <div class="snail-bar-row">
                {marker}
                {displayProbs.map((p, i) => {
                    const isCurrent = i === displaySc;
                    const pct = (p * 100).toFixed(0);
                    return (
                        <div
                            key={i}
                            class={`snail-bar-cell${isCurrent ? ' current' : ''}`}
                            style={`background:${probToColor(p)};`}
                        >
                            {pct}
                            {isCurrent && takeoverProb !== undefined && (
                                <span class="snail-takeover">{'\u21C5'}{(takeoverProb * 100).toFixed(0)}</span>
                            )}
                        </div>
                    );
                })}
            </div>
        </div>
    );
}
