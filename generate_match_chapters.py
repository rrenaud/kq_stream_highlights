#!/usr/bin/env python3
"""Generate chapter data for selected tournament matches (e.g. finals).

Unlike generate_tournament_chapters.py (one video for the whole
tournament), each game is placed on the video HiveMind aligned it to
(game detail `video_id` + `video_start_sec`), so games streamed from
different cabinets/days work. Chapters carry a `video_source` key into
the output's `videos` dict.

Usage:
    python generate_match_chapters.py 1000 --matches 18951 18952 18953 \
        -o chapters/tournaments/kq50-finals.json
    python run_kquity.py chapters/tournaments/kq50-finals.json --model ...
"""

import argparse
import json
from datetime import timedelta

from dateutil import parser as date_parser

from chapter_utils import (
    build_output_data,
    collect_users_for_games,
    extract_kill_events,
    extract_player_events,
    extract_queen_kills,
    extract_win_prob_timeline,
)
from hivemind_api import fetch_game_events
from tournament_api import fetch_all_tournament_games, fetch_tournament_info


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('tournament_id', type=int)
    ap.add_argument('--matches', type=int, nargs='+', required=True)
    ap.add_argument('-o', '--output', required=True)
    args = ap.parse_args()

    info = fetch_tournament_info(args.tournament_id)
    games = [g for g in fetch_all_tournament_games(args.tournament_id)
             if g['match_id'] in args.matches]
    games.sort(key=lambda g: g['start_time'])
    print(f'{len(games)} games in matches {args.matches}')

    users, game_users_map, details = collect_users_for_games([g['id'] for g in games])

    videos: dict[str, dict] = {}
    chapters = []
    for i, game in enumerate(games):
        gid = game['id']
        d = details[gid]
        if not d.get('video_id') or d.get('video_start_sec') is None:
            print(f'  skip {gid}: no aligned video')
            continue
        vid = d['video_id']
        key = vid
        videos.setdefault(key, {'video_id': vid, 'label': f'Video {len(videos) + 1}'})
        start_utc = date_parser.isoparse(d['start_time'])
        end_utc = date_parser.isoparse(d['end_time'])
        video_start = float(d['video_start_sec'])
        # Reference time = UTC instant of video t=0.
        ref = start_utc - timedelta(seconds=video_start)
        events = fetch_game_events(gid, verbose=False)
        print(f'  {i + 1}/{len(games)} {gid} {game["map_name"]} '
              f'{game["winning_team"]} {game["win_condition"]} ({len(events)} events)')
        chapters.append({
            'game_id': gid,
            'title': f'Game {gid}: {game["map_name"]}',
            'map': game['map_name'],
            'winner': game['winning_team'],
            'win_condition': game['win_condition'],
            # Convention (run_kquity.py): start_time = game start - 1s.
            'start_time': max(0.0, video_start - 1),
            'end_time': video_start + (end_utc - start_utc).total_seconds(),
            'duration': video_start + (end_utc - start_utc).total_seconds()
                        - max(0.0, video_start - 1),
            'is_set_start': i == 0 or games[i - 1]['match_id'] != game['match_id'],
            'set_number': game['match_id'],
            'users': game_users_map.get(gid, {}),
            'match_info': {'blue': game.get('blue_team', ''),
                           'gold': game.get('gold_team', '')},
            'queen_kills': extract_queen_kills(events, ref),
            'kill_events': extract_kill_events(events, ref),
            'win_timeline': extract_win_prob_timeline(events, ref),
            'player_events': extract_player_events(events, ref),
            'hivemind_url': f'https://kqhivemind.com/game/{gid}',
            'video_source': key,
        })

    first = next(iter(videos.values()))
    out = build_output_data(
        video_id=first['video_id'],
        video_start_utc=None,
        chapters=chapters,
        users=users,
        videos=videos,
        tournament_id=args.tournament_id,
        tournament_name=info.get('name', ''),
    )
    with open(args.output, 'w') as f:
        json.dump(out, f, indent=2)
    print(f'Saved {len(chapters)} chapters to {args.output}')


if __name__ == '__main__':
    main()
