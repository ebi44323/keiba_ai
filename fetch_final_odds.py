"""終わったレースの確定オッズ（単勝・複勝・馬連・ワイド・三連複…全組み合わせ）を netkeiba から取る（検証用）。

使い方:
  python fetch_final_odds.py --shard 0 --nshard 20 --out odds_0.jsonl
    レースは jra_events.csv のレースID（学習データと同じ 2022〜の全レース）を並べて nshard 等分した k 番目。
  python fetch_final_odds.py --rids 202612190101 202612190102 --out x.jsonl
  --types 1 4 5 7 8   取る券種（既定 1 4 5 7。8=三連単は1レース最大3,360通りで重い）

出力は 1レース1行の JSON（src/odds_log.py の fetch_final_odds の形）。途中で止まっても続きから取る。
毎日の分は auto_review.py が HF Hub の odds_final/ に書く。これは過去分を一括で取るためのもの。
"""
import argparse
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.odds_log import fetch_final_odds  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--nshard', type=int, default=1)
    ap.add_argument('--rids', nargs='*', default=None)
    ap.add_argument('--types', nargs='*', type=int, default=[1, 4, 5, 7])
    ap.add_argument('--since', default='', help='この年以降だけ（例 2024）')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    if a.rids:
        rids = a.rids
    else:
        rids = sorted(set(pd.read_csv('jra_events.csv', dtype=str)['レースID']))
        rids = [r for r in rids if r[:4] >= (a.since or '0')][a.shard::a.nshard]
    done = set()
    if os.path.exists(a.out):
        for line in open(a.out, encoding='utf-8'):
            try:
                done.add(json.loads(line)['rid'])
            except (ValueError, KeyError):
                pass
    todo = [r for r in rids if r not in done]
    print(f'対象 {len(rids)}R / 取得済み {len(done)}R / 残り {len(todo)}R', flush=True)
    n_ok = n_ng = 0
    with open(a.out, 'a', encoding='utf-8') as f:
        for i, rid in enumerate(todo):
            t = fetch_final_odds(rid, types=a.types)
            if t and '1' in t:
                f.write(json.dumps({'rid': rid, 't': t}, ensure_ascii=False) + '\n')
                f.flush()
                n_ok += 1
            else:
                n_ng += 1
                if n_ng >= 30 and n_ok == 0:
                    print('30レース続けて取れない（接続を弾かれた可能性）。終了')
                    return 1
            if (i + 1) % 100 == 0:
                print(f'{i + 1}/{len(todo)} 取得 {n_ok} 失敗 {n_ng}', flush=True)
    print(f'完了: 取得 {n_ok}R / 失敗 {n_ng}R')
    return 0


if __name__ == '__main__':
    sys.exit(main())
