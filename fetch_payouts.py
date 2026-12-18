"""単勝・複勝の払戻を payouts.csv にためる（学習データにあるレースのうち、まだ無いものだけ取る）。

学習データ（learning_data_perfect_tier.zip）には単勝オッズしか無く、複勝の払戻が無い。
条件やレース選びの「複勝回収率」を測るにはこれが要る（2026-12-18 に 2022〜2026 の全17,162R を取得）。

使い方:
  python fetch_payouts.py               # 足りない分を取る（weekly_update.yml がデータ更新の後に実行）
  python fetch_payouts.py --max 500     # 1回に取る上限（既定 3000）

列: レースID, 券種（単勝/複勝）, 馬番, 払戻（100円あたり）。同着は複数行。
取得元: race.netkeiba の結果ページ → だめなら db.netkeiba（Actions からは 403 のことが多い）。
"""
import argparse
import io
import os
import random
import re
import sys
import time
import zipfile

import pandas as pd
from bs4 import BeautifulSoup

from src.config import get_headers, http_get

OUT = 'payouts.csv'
COLS = ['レースID', '券種', '馬番', '払戻']


def _lines(td):
    h = str(td).replace('<br>', '\n').replace('<br/>', '\n').replace('<br />', '\n')
    h = re.sub(r'</?(div|li|ul|p|span)[^>]*>', '\n', h)
    return [x.strip() for x in BeautifulSoup(h, 'html.parser').get_text().split('\n') if x.strip()]


def parse_payouts(html):
    """結果ページから {'単勝': [(馬番, 払戻)], '複勝': [...]} を返す。"""
    soup = BeautifulSoup(html, 'html.parser')
    out = {}
    tables = (soup.find_all('table', class_=re.compile(r'pay_table_01|Pay_Table_01|Payout_Detail_Table', re.I))
              or soup.find_all('table', summary='払い戻し'))
    for tbl in tables:
        for tr in tbl.find_all('tr'):
            th = tr.find('th')
            if not th:
                continue
            kind = re.sub(r'\s+', '', th.get_text())
            if kind not in ('単勝', '複勝'):
                continue
            tds = tr.find_all('td')
            if len(tds) < 2:
                continue
            nums = [int(x) for x in _lines(tds[0]) if re.fullmatch(r'\d+', x)]
            pays = [int(x.replace(',', '').replace('円', '')) for x in _lines(tds[1]) if re.fullmatch(r'[\d,]+円?', x)]
            if nums and len(nums) == len(pays):
                out[kind] = list(zip(nums, pays))
    return out


def fetch_one(race_id):
    for url in (f'https://race.netkeiba.com/race/result.html?race_id={race_id}',
                f'https://db.netkeiba.com/race/{race_id}/'):
        try:
            r = http_get(url, headers=get_headers(), timeout=15, retries=1)
        except Exception:
            continue
        if r.status_code != 200:
            continue
        b = r.content
        try:
            html = b.decode('utf-8')
        except UnicodeDecodeError:
            html = b.decode('euc-jp', errors='replace')
        p = parse_payouts(html)
        if p.get('複勝'):
            return p
    return None


def learning_race_ids():
    with zipfile.ZipFile('learning_data_perfect_tier.zip') as z:
        name = [n for n in z.namelist() if n.endswith('.csv')][0]
        df = pd.read_csv(io.BytesIO(z.read(name)), usecols=['レースID', '着順'], dtype=str)
    df = df[pd.to_numeric(df['着順'], errors='coerce').notna()]
    return sorted(set(df['レースID'].str.replace(r'\.0$', '', regex=True)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--max', type=int, default=3000)
    ap.add_argument('--sleep', type=float, default=1.0)
    a = ap.parse_args()

    have = pd.read_csv(OUT, dtype={'レースID': str}) if os.path.exists(OUT) else pd.DataFrame(columns=COLS)
    done = set(have['レースID'])
    todo = [r for r in learning_race_ids() if r not in done]
    todo = sorted(todo, reverse=True)[:a.max]   # 新しいレースから
    print(f'払戻: 既存 {len(done)}R / 未取得 {len(todo)}R を取得', flush=True)

    rows, fails = [], 0
    for i, rid in enumerate(todo):
        p = fetch_one(rid)
        if p is None:
            fails += 1
        else:
            for kind in ('単勝', '複勝'):
                for no, pay in p.get(kind, []):
                    rows.append((rid, kind, no, pay))
        if (i + 1) % 200 == 0:
            print(f'  {i + 1}/{len(todo)} 失敗 {fails}', flush=True)
        time.sleep(a.sleep + random.random() * a.sleep * 0.5)

    if rows:
        new = pd.DataFrame(rows, columns=COLS)
        out = pd.concat([have, new]).drop_duplicates().sort_values(['レースID', '券種', '馬番'])
        out.to_csv(OUT, index=False)
    print(f'払戻: 追加 {len(set(r[0] for r in rows))}R / 失敗 {fails}R', flush=True)
    # 失敗は次回また取りに行くので、ここでは止めない
    return 0


if __name__ == '__main__':
    sys.exit(main())
