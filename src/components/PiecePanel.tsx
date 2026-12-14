import type { Chapter, ModelTimelinePoint } from '../types';
import { findTimelinePoint } from '../timeline';

// Per-piece ladder: one row per worker, five slots in power order (drone,
// drone with berry, speed drone, warrior, speed warrior). The piece's current
// form is lit up in its slot; slots it can reach in one event (berry pickup,
// gate, death) show how its team's win chance would change; others are blank.
// Data: point.pw[team][worker] = speed | wings << 1 | berry << 2,
//       point.pf[team][worker][slot] = P(blue wins) with the piece in that slot,
// team 0 = blue, 1 = gold; worker 0..3 = stripes, abs, skulls, checks.

interface PiecePanelProps {
    ch: Chapter | null;
    currentTime: number;
}

const CHARS = ['stripes', 'abs', 'skulls', 'checks'] as const;
const CHAR_LABEL = ['Stripes', 'Abs', 'Skulls', 'Checks'];
// slot -> [speed, wings, berry]
const SLOTS: [boolean, boolean, boolean][] = [
    [false, false, false], [false, false, true], [true, false, false],
    [false, true, false], [true, true, false],
];
const SLOT_LABEL = ['drone', 'drone with berry', 'speed drone', 'warrior', 'speed warrior'];
const ZOOM = 1.45; // sprite art occupies ~2/3 of its icon box

// Slots reachable in one event: pick up a berry, use a gate (spends the
// berry), or die (back to plain drone).
function reachable(cur: number, berry: boolean): number[] {
    switch (cur) {
        case 0: return [1];             // drone picks up a berry
        case 1: return [0, 2, 3];       // dies, speed gate, wings gate
        case 2: return berry ? [0, 4] : [0, 1];  // dies; wings gate needs a berry, else picks one up
        default: return [0];            // warriors can only die
    }
}

function currentSlot(code: number): number {
    const speed = code & 1, wings = code & 2, berry = code & 4;
    if (wings) return speed ? 4 : 3;
    if (speed) return 2;
    return berry ? 1 : 0;
}

function Sprite({ team, char, speed, wings, berry, size = 32 }:
    { team: 'blue' | 'gold'; char: string; speed: boolean; wings: boolean; berry: boolean; size?: number }) {
    return (
        <span class="piece-sprite" style={`width:${size}px;height:${size}px`}>
            {/* The sprite art fills only the middle of its 48-unit viewBox: draw it larger, centred, unclipped. */}
            <img src={`sprites/${team}-${wings ? 'warrior' : 'drone'}-${char}.svg`} width={size * ZOOM} height={size * ZOOM}
                style={`margin:${-size * (ZOOM - 1) / 2}px`} />
            {speed ? <span class="piece-badge piece-speed">{'⚡'}</span> : null}
            {berry ? <span class="piece-badge piece-berry" /> : null}
        </span>
    );
}

function fmt(d: number): string {
    const v = d * 100;
    if (Math.abs(v) < 0.05) return '0.0';
    return (v > 0 ? '+' : '−') + Math.abs(v).toFixed(1);
}

/** Queen eggs strip: each remaining egg with the change if the queen dies that many more times
 *  (eg[blueEggs*3 + goldEggs] = P(blue) at that egg count); lost eggs shown dim. */
function queenEggs(point: ModelTimelinePoint, ti: number, own: number, teamName: string) {
    if (!point.eg || !point.ee) return null;
    const [be, ge] = point.ee;
    const n = ti === 0 ? be : ge;
    const items = [];
    for (let k = 1; k <= 2; k++) {
        if (k > n) {
            items.push(<span key={k} class="egg-item lost" title={`${teamName} egg already lost`}><img class="piece-egg" src="sprites/egg.png" /></span>);
            continue;
        }
        const pB = point.eg[ti === 0 ? (be - k) * 3 + ge : be * 3 + (ge - k)];
        if (pB === null || pB === undefined) continue;
        const after = ti === 0 ? pB : 1 - pB;
        const d = after - own;
        const cls = Math.abs(d) < 0.0005 ? 'flat' : d > 0 ? 'up' : 'down';
        items.push(
            <span key={k} class={`egg-item ${cls}`}
                title={`If ${teamName} queen ${k === 1 ? 'dies' : 'dies twice'}: ${(own * 100).toFixed(0)}% → ${(after * 100).toFixed(0)}% (${fmt(d)} pts)`}>
                <img class="piece-egg" src="sprites/egg.png" />
                <span class="piece-delta">{fmt(d)}</span>
            </span>);
    }
    return <div class="egg-strip">{items}</div>;
}

export function PiecePanel({ ch, currentTime }: PiecePanelProps) {
    if (!ch) return null;
    const point = findTimelinePoint(ch, currentTime, 'pf');
    if (!point || !point.pw || !point.pf) return null;
    const pBlue = point.p;

    const teams = (['blue', 'gold'] as const).map((team, ti) => {
        const own = ti === 0 ? pBlue : 1 - pBlue;
        const teamName = team === 'blue' ? 'Blue' : 'Gold';
        const rows = CHARS.map((char, wi) => {
            const code = point.pw![ti][wi];
            const cur = currentSlot(code);
            const cells = SLOTS.map(([speed, wings, berry], si) => {
                if (si === cur) {
                    const hasBerry = (code & 4) !== 0;
                    return (
                        <div key={si} class="piece-slot current"
                            title={`${teamName} ${CHAR_LABEL[wi]} is a ${SLOT_LABEL[si]}${hasBerry && si !== 1 ? ' carrying a berry' : ''}: ${(own * 100).toFixed(0)}%`}>
                            <Sprite team={team} char={char} speed={speed} wings={wings} berry={hasBerry} />
                        </div>
                    );
                }
                // A speed drone's berry slot means "speed drone picks up a berry" (pf[5]).
                const sdBerry = si === 1 && cur === 2;
                const pAfter = point.pf![ti][wi][sdBerry ? 5 : si];
                if (!reachable(cur, (code & 4) !== 0).includes(si)) return <div key={si} class="piece-slot empty" />;
                if (pAfter === null || pAfter === undefined) return <div key={si} class="piece-slot" />;
                const after = ti === 0 ? pAfter : 1 - pAfter;
                const d = after - own;
                const cls = Math.abs(d) < 0.0005 ? 'flat' : d > 0 ? 'up' : 'down';
                return (
                    <div key={si} class={`piece-slot ${cls}`}
                        title={`If ${teamName} ${CHAR_LABEL[wi]} were a ${sdBerry ? 'speed drone with berry' : SLOT_LABEL[si]}: ${(own * 100).toFixed(0)}% → ${(after * 100).toFixed(0)}% (${fmt(d)} pts)`}>
                        <span class="piece-ghost"><Sprite team={team} char={char} speed={speed || sdBerry} wings={wings} berry={berry} size={24} /></span>
                        <span class="piece-delta">{fmt(d)}</span>
                    </div>
                );
            });
            return <div key={char} class="piece-row">{cells}</div>;
        });
        const queenRow = queenEggs(point, ti, own, teamName);
        return (
            <div key={team} class={`piece-team piece-${team}`}>
                {queenRow}
                {rows}
            </div>
        );
    });

    return <div class="piece-panel">{teams}</div>;
}
