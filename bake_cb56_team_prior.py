#!/usr/bin/env python3
"""Bake cb56 win-probability curves, with and without the team prior, into a pre-baked chapter file.

For chapter files whose games are not in the 2026 kq-game-index (so the in-browser WASM cb56 can't
score them). Game events come from KQ_hivemind_data's encoded .kqg files, falling back to
cache/game_events/<id>.jsonl (fill it with hivemind_api.fetch_game_events). Pregame ratings come from
KQuity's skill_catboost data bundle (pregame_ratings.parquet, strictly pregame).

Per chapter it writes:
  model_timelines.cb56          cb56 with the team prior (rated games) or without (unrated games)
  model_timelines.cb56_noskill  cb56 with skill features NaN (rated games only; the dashed reference)
  skill                         [skill_logit_blue, known_seats] (rated games only)
  gold_on_left

The viewer shows the team prior only with ?team_prior=1; otherwise it swaps cb56_noskill in as cb56.

    python bake_cb56_team_prior.py public/chapters/favorites/master-joe.json.gz \\
        --kquity ~/KQuity --kqg ~/KQ_hivemind_data/logged_in_games/encoded/all_games.kqg \\
        --kqg ~/KQ_hivemind_data/quality_filtered/encoded/all_games.kqg
"""
from __future__ import annotations

import argparse, datetime, gzip, json, os, shutil, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('chapters', help='chapter file (.json or .json.gz); rewritten in place')
    ap.add_argument('--kquity', default=str(Path.home() / 'KQuity'))
    ap.add_argument('--model', help='cb56 .cbm (default: <kquity>/model_experiments/skill_catboost/cb56_seed1.cbm)')
    ap.add_argument('--ratings', help='pregame_ratings.parquet (default: <kquity>/data/skill_catboost/)')
    ap.add_argument('--kqg', action='append', default=[], help='encoded game file(s) to read events from')
    ap.add_argument('--cache', default=str(HERE / 'cache' / 'game_events'))
    a = ap.parse_args()

    kq = Path(a.kquity).expanduser().resolve()
    path = Path(a.chapters).resolve()
    a.kqg = [str(Path(f).expanduser().resolve()) for f in a.kqg]
    a.cache = str(Path(a.cache).expanduser().resolve())
    if a.model: a.model = str(Path(a.model).expanduser().resolve())
    if a.ratings: a.ratings = str(Path(a.ratings).expanduser().resolve())
    sys.path.insert(0, str(kq))
    os.chdir(kq)  # KQuity loads map_structure_info.json relative to the working directory
    import fast_materialize
    from event_codec import encode_game, materialize_entries
    from packed_games import read_packed_games
    from catboost import CatBoostClassifier
    import pandas as pd
    # cb56 was trained on catboost_599's frozen berry weights, not the repo default.
    fast_materialize.BERRY_DIFFICULTY_WEIGHTS[:] = fast_materialize._load_berry_difficulty(
        str(kq / 'models/catboost_599/berry_weights.json'))

    data = json.load(gzip.open(path, 'rt') if path.suffix == '.gz' else open(path))
    ids = {int(ch['game_id']) for ch in data['chapters']}

    enc: dict[int, bytes] = {}
    for f in a.kqg:
        for gid, b in read_packed_games(str(Path(f).expanduser())):
            if gid in ids and gid not in enc:
                enc[gid] = b
    for gid in sorted(ids - set(enc)):
        p = Path(a.cache) / f'{gid}.jsonl'
        if not p.exists():
            continue
        raw = []
        for line in p.open():
            it = json.loads(line)
            raw.append((datetime.datetime.fromisoformat(it['timestamp']), it['event_type'],
                        '{' + ','.join(str(v) for v in it.get('values', [])) + '}'))
        if not any(e[1] == 'mapstart' for e in raw):
            # Older (2022) HiveMind games have no mapstart: gamestart carries the same map and
            # gold_on_left values, so synthesize one at the same moment.
            for dt, et, vals in list(raw):
                if et == 'gamestart':
                    raw.append((dt, 'mapstart', vals))
                    print(f'  {gid}: no mapstart event; using gamestart map {vals}')
                    break
        b = encode_game(raw)
        if b is not None:
            enc[gid] = b
    missing = sorted(ids - set(enc))
    print(f'events for {len(enc)}/{len(ids)} games' + (f'; missing {missing}' if missing else ''))

    rt = pd.read_parquet(Path(a.ratings).expanduser() if a.ratings else kq / 'data/skill_catboost/pregame_ratings.parquet')
    rt = rt.set_index('game_id')
    anon = rt[[c for c in rt.columns if c.endswith('_anon')]].to_numpy(bool)
    rt['known_seats'] = anon.shape[1] - anon.sum(1)
    model = CatBoostClassifier().load_model(str(Path(a.model).expanduser() if a.model
                                                else kq / 'model_experiments/skill_catboost/cb56_seed1.cbm'))

    rated = 0
    for ch in data['chapters']:
        gid = int(ch['game_id'])
        if gid not in enc:
            continue
        X, _, _, ts = materialize_entries([(gid, enc[gid])], berry_difficulty=True)
        if len(X) < 2:
            continue
        nan = np.full((len(X), 2), np.nan, np.float32)
        p_none = model.predict_proba(np.hstack([X, nan]))[:, 1]
        off = ch['start_time'] + 1  # same video offset as run_kquity.py
        tl = lambda p: [{'t': round(float(t) + off, 2), 'p': round(float(q), 4)} for t, q in zip(ts, p)]
        timelines = {'cb56': tl(p_none)}
        ch.pop('skill', None)
        if gid in rt.index and rt.at[gid, 'known_seats'] > 0 and np.isfinite(rt.at[gid, 'skill_logit_blue']):
            s = np.array([[rt.at[gid, 'skill_logit_blue'], rt.at[gid, 'known_seats']]], np.float32).repeat(len(X), 0)
            p_prior = model.predict_proba(np.hstack([X, s]))[:, 1]
            timelines = {'cb56': tl(p_prior), 'cb56_noskill': timelines['cb56']}
            ch['skill'] = [round(float(s[0, 0]), 4), int(s[0, 1])]
            rated += 1
        ch['model_timelines'] = timelines
        ch['gold_on_left'] = bool(enc[gid][0] & 1)
        print(f"  {gid}: {len(X)} points" + (f", team prior blue {1 / (1 + np.exp(-ch['skill'][0])):.0%} ({ch['skill'][1]}/10 rated)" if 'skill' in ch else ', no ratings'))

    print(f'{rated} games with a team prior')
    with (gzip.open(path, 'wt') if path.suffix == '.gz' else open(path, 'w')) as f:
        json.dump(data, f)
    chapters_dir, public_dir = HERE / 'chapters', HERE / 'public' / 'chapters'
    if path.resolve().is_relative_to(chapters_dir.resolve()):
        dst = public_dir / path.resolve().relative_to(chapters_dir.resolve())
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dst)
        print(f'copied to {dst}')
    print(f'saved {path}')


if __name__ == '__main__':
    main()
