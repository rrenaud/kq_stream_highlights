import type { ModelTimelinePoint } from '../types';
import type { KQE2Game } from './kqpClient';

export const CF_KEYS = [
    'mb0', 'mb1', 'mb2', 'mb3', 'mb4',
    'mg0', 'mg1', 'mg2', 'mg3', 'mg4',
    'bb', 'gb',
    'sb', 'sg',
    'bqk', 'gqk',
    'bvwd', 'bswd', 'gvwd', 'gswd',
    'bdw', 'bsdw', 'gdw', 'gsdw',
    'bws', 'gws',
] as const;

interface AnnotatorExports {
    memory: WebAssembly.Memory;
    get_event_buf_ptr(): number;
    get_timeline_p_ptr(): number;
    get_timeline_t_ptr(): number;
    get_timeline_x_ptr(): number;
    get_frame_d_ptr(): number;
    get_frame_i_ptr(): number;
    get_custom_x_ptr(): number;
    get_num_features?(): number;
    set_skill?(skillLogit: number, knownSeats: number): void;
    clear_skill?(): void;
    replay_game(nEvents: number, mapIdx: number, goldOnLeft: number): number;
    annotate_frame(ptIdx: number): number;
    predict_one(xPtr: number): number;
}

function roundN(x: number, d: number): number {
    const f = Math.pow(10, d);
    return Math.round(x * f) / f;
}

function clampProb(p: number): number {
    return Math.max(1e-5, Math.min(1 - 1e-5, p));
}

function logit(p: number): number {
    const c = clampProb(p);
    return Math.log(c / (1 - c));
}

// Concept index masks in the 56-feature CatBoost cb56 vector:
//   0..19  Blue team: [0]=eggs, [1]=food_count, [2..19]=warriors+workers
//  20..39  Gold team: [20]=eggs, [21]=food_count, [22..39]=warriors+workers
//  40..44  Maidens (5)
//  45..48  Map one-hot (4)
//  49..50  Snail pos, snail vel
//  51      Berries available / 70
//  52..53  Blue/Gold berry difficulty counts
//  54..55  Pregame skill_logit_blue, known_seats
const CONCEPT_MASKS: { key: string; indices: number[] }[] = [
    { key: 'blue_eggs', indices: [0, 20] },
    { key: 'snail', indices: [49, 50] },
    { key: 'blue_berries', indices: [1, 21, 52, 53] },
    {
        key: 'blue_workers',
        indices: [
            2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19,
            22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39,
        ],
    },
    { key: 'maidens', indices: [40, 41, 42, 43, 44] },
    { key: 'skill', indices: [54, 55] },
];

export class KQAnnotator {
    readonly inst: WebAssembly.Instance;
    readonly ex: AnnotatorExports;
    readonly mem: WebAssembly.Memory;
    readonly eventBufPtr: number;
    readonly timelinePPtr: number;
    readonly timelineTPtr: number;
    readonly timelineXPtr: number;
    readonly frameDPtr: number;
    readonly frameIPtr: number;
    readonly customXPtr: number;
    readonly numFeatures: number;
    readonly hasSkill: boolean;

    constructor(instance: WebAssembly.Instance) {
        this.inst = instance;
        this.ex = instance.exports as unknown as AnnotatorExports;
        this.mem = this.ex.memory;
        this.eventBufPtr = this.ex.get_event_buf_ptr();
        this.timelinePPtr = this.ex.get_timeline_p_ptr();
        this.timelineTPtr = this.ex.get_timeline_t_ptr();
        this.timelineXPtr = this.ex.get_timeline_x_ptr();
        this.frameDPtr = this.ex.get_frame_d_ptr();
        this.frameIPtr = this.ex.get_frame_i_ptr();
        this.customXPtr = this.ex.get_custom_x_ptr();
        this.numFeatures = this.ex.get_num_features ? this.ex.get_num_features() : 54;
        this.hasSkill = this.numFeatures >= 56 && typeof this.ex.set_skill === 'function';
    }

    static async fromBytes(wasmBytes: ArrayBuffer | Uint8Array): Promise<KQAnnotator> {
        const buf = wasmBytes instanceof Uint8Array
            ? (wasmBytes.buffer.slice(wasmBytes.byteOffset, wasmBytes.byteOffset + wasmBytes.byteLength) as ArrayBuffer)
            : wasmBytes;
        const { instance } = await WebAssembly.instantiate(buf);
        return new KQAnnotator(instance);
    }

    static async fromUrl(url: string): Promise<KQAnnotator> {
        const resp = await fetch(url);
        if (!resp.ok) throw new Error(`Failed to fetch WASM (${resp.status}): ${url}`);
        if (WebAssembly.instantiateStreaming && resp.headers.get('content-type')?.includes('wasm')) {
            const { instance } = await WebAssembly.instantiateStreaming(resp);
            return new KQAnnotator(instance);
        }
        return KQAnnotator.fromBytes(await resp.arrayBuffer());
    }

    setSkill(skillLogit: number | null | undefined, knownSeats?: number | null): void {
        if (!this.ex.set_skill || !this.ex.clear_skill) return;
        if (skillLogit === null || skillLogit === undefined || Number.isNaN(skillLogit)) {
            this.ex.clear_skill();
        } else {
            this.ex.set_skill(skillLogit, knownSeats ?? 10);
        }
    }

    clearSkill(): void {
        if (this.ex.clear_skill) this.ex.clear_skill();
    }

    /**
     * Copy a decoded KQE2 game's columnar arrays straight into WASM memory and score its timeline.
     * Returned timestamps are relative to game start (seconds).
     */
    replayKQE2(game: KQE2Game): { t: Float64Array; p: Float64Array; nPts: number } {
        const n = Math.min(game.n_events, 4096);
        const { ts_ms, etype, a0, a1, a2, a3 } = game.cols;
        const dst = new DataView(this.mem.buffer, this.eventBufPtr, n * 32);
        for (let i = 0; i < n; i++) {
            const dOff = i * 32;
            dst.setFloat64(dOff, ts_ms[i] / 1000.0, true);
            dst.setInt32(dOff + 8, etype[i], true);
            dst.setInt32(dOff + 12, a0[i], true);
            dst.setInt32(dOff + 16, a1[i], true);
            dst.setInt32(dOff + 20, a2[i], true);
            dst.setInt32(dOff + 24, a3[i], true);
            dst.setInt32(dOff + 28, 0, true);
        }
        const nPts = this.ex.replay_game(n, game.map_idx, game.gold_on_left ? 1 : 0);
        if (nPts <= 0) {
            return { t: new Float64Array(0), p: new Float64Array(0), nPts: 0 };
        }
        // Copy out views so subsequent WASM calls don't clobber returned buffers
        const t = new Float64Array(new Float64Array(this.mem.buffer, this.timelineTPtr, nPts));
        const p = new Float64Array(new Float64Array(this.mem.buffer, this.timelinePPtr, nPts));
        return { t, p, nPts };
    }

    /**
     * Evaluate full ModelTimelinePoint counterfactuals for a single timeline index `ptIdx`
     * of the most recently replayed game.
     */
    annotateFrame(ptIdx: number, timeOffset = 0): ModelTimelinePoint | null {
        const nb = this.ex.annotate_frame(ptIdx);
        if (nb < 0) return null;
        const d = new Float64Array(this.mem.buffer, this.frameDPtr, 110);
        const iv = new Int32Array(this.mem.buffer, this.frameIPtr, 50);

        const c: Record<string, number> = {};
        const cfCount = iv[6];
        for (let k = 0; k < cfCount; k++) {
            const delta = d[4 + k];
            if (Math.abs(delta) >= 0.001) {
                c[CF_KEYS[iv[18 + k]]] = roundN(delta, 4);
            }
        }

        const eg: number[] = new Array(9);
        for (let k = 0; k < 9; k++) eg[k] = roundN(d[40 + k], 4);
        const sp: number[] = new Array(12);
        for (let k = 0; k < 12; k++) sp[k] = roundN(d[49 + k], 4);

        const pw: number[][] = [
            [iv[10], iv[11], iv[12], iv[13]],
            [iv[14], iv[15], iv[16], iv[17]],
        ];
        const pf: (number | null)[][][] = [[], []];
        for (let team = 0; team < 2; team++) {
            for (let wi = 0; wi < 4; wi++) {
                const forms: number[] = new Array(6);
                for (let fi = 0; fi < 6; fi++) {
                    forms[fi] = roundN(d[62 + (team * 4 + wi) * 6 + fi], 4);
                }
                pf[team].push(forms);
            }
        }

        const pt: ModelTimelinePoint = {
            t: roundN(timeOffset + d[1], 2),
            p: roundN(d[0], 4),
            sx: roundN(d[2], 1),
            ee: [iv[2], iv[3]],
            bc: [iv[4], iv[5]],
            sc: iv[1],
            eg,
            sp,
            pw,
            pf,
        };
        if (d[3] !== 0) pt.sv = roundN(d[3], 2);
        if (iv[0] !== 0) pt.sr = iv[0];
        if (Object.keys(c).length > 0) pt.c = c;
        if (iv[9]) pt.st = roundN(d[61], 4);
        return pt;
    }

    predictFeatures(features: Float32Array): number {
        new Float32Array(this.mem.buffer, this.customXPtr, this.numFeatures).set(features);
        return this.ex.predict_one(this.customXPtr);
    }

    /**
     * Compute 2-point symmetric Shapley logit contributions (`WhyPanel` `x` dict)
     * across all `nPts` timeline points of the most recently replayed game.
     * Runs in ~2-3 ms per game in WASM.
     */
    computeWhyContributions(nPts: number): Record<string, number>[] {
        if (nPts <= 0) return [];
        const nf = this.numFeatures;
        const allX = new Float32Array(this.mem.buffer, this.timelineXPtr, nPts * nf);
        const allP = new Float64Array(this.mem.buffer, this.timelinePPtr, nPts);

        // Build exact neutral start state for this map (eggs=2, berries=0, neutral maidens/snail/workers, skill=NaN).
        // Copy map one-hot (45..48) and initial berry difficulty/avail from point 0, zero out everything else.
        const xEven = new Float32Array(nf);
        xEven[0] = 2;  // blue eggs
        xEven[20] = 2; // gold eggs
        for (let i = 45; i <= 48; i++) xEven[i] = allX[i];
        xEven[51] = allX[51]; // berries_avail
        // Symmetric neutral berry difficulty = min(bd0, bd1) at t=0 (or ~0 at start before deposits)
        const bdNeutral = Math.min(allX[52], allX[53]);
        xEven[52] = bdNeutral;
        xEven[53] = bdNeutral;
        if (nf >= 56) {
            xEven[54] = NaN;
            xEven[55] = NaN;
        }

        const zEven = logit(this.predictFeatures(xEven));
        const scratch = new Float32Array(nf);
        const customView = new Float32Array(this.mem.buffer, this.customXPtr, nf);
        const evalScratch = (): number => {
            customView.set(scratch);
            return logit(this.ex.predict_one(this.customXPtr));
        };

        const activeConcepts = this.hasSkill ? CONCEPT_MASKS : CONCEPT_MASKS.slice(0, 5);
        const out: Record<string, number>[] = new Array(nPts);

        for (let pi = 0; pi < nPts; pi++) {
            const baseOff = pi * nf;
            const zFull = logit(allP[pi]);
            const rec: Record<string, number> = {};

            for (const c of activeConcepts) {
                // Check if this concept differs from xEven at point pi
                let differs = false;
                for (let k = 0; k < c.indices.length; k++) {
                    const idx = c.indices[k];
                    const v = allX[baseOff + idx];
                    const ev = xEven[idx];
                    if (Number.isNaN(v) && Number.isNaN(ev)) continue;
                    if (v !== ev) { differs = true; break; }
                }
                if (!differs) {
                    rec[c.key] = 0;
                    continue;
                }

                // 1. zWithout = logit(f(x with concept c neutralized))
                for (let j = 0; j < nf; j++) scratch[j] = allX[baseOff + j];
                for (let k = 0; k < c.indices.length; k++) {
                    const idx = c.indices[k];
                    scratch[idx] = xEven[idx];
                }
                const zWithout = evalScratch();

                // 2. zOnly = logit(f(xEven with concept c restored from x))
                scratch.set(xEven);
                for (let k = 0; k < c.indices.length; k++) {
                    const idx = c.indices[k];
                    scratch[idx] = allX[baseOff + idx];
                }
                const zOnly = evalScratch();

                rec[c.key] = roundN(0.5 * ((zFull - zWithout) + (zOnly - zEven)), 4);
            }
            out[pi] = rec;
        }
        return out;
    }
}
