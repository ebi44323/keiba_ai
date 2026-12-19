"""JRA公式の「競走中の出来事等」から、馬ごとの不利・出遅れなどを jra_events.csv にためる。

なぜ JRA か（2026-12-19）:
  netkeiba の備考・厩舎コメントは有料で空、race.netkeiba の結果ページにも不利の記述は無い。
  JRA の成績ページには審議の結果が載っていて、斜行の「被害馬」を馬番で名指ししている。
  これが一番確かな「前走で不利を受けた」の記録になる。
  ただし JRA が載せるのは審議になった斜行と、大きな出遅れ（発進不良）だけ。
  軽い出遅れや前が壁になった程度のものは載らない。

出力 jra_events.csv（1レース1行以上）:
  レースID(netkeiba形式12桁), 馬番, フラグ, 内容
  フラグ: 被害 / 加害 / 出遅れ / ゲート / 中止 / 疾病 を '|' でつないだもの
  取得済みだがフラグの無いレースは 馬番=0・フラグ空 の1行だけを書く（取り直さないための目印）

使い方:
  python fetch_jra_events.py                 # 直近21日
  python fetch_jra_events.py --from 20220101 --to 20261231
  python fetch_jra_events.py --from 20220101 --to 20220630 --raw jra_raw.jsonl
      # 検証用: 1レース1行の JSON（馬番・出来事・ハロンタイム・コーナー通過順位）を書くだけ。CSV は触らない。
      # 4年分の取り直しは jra_backfill.yml（手動・半年ごとに並行）で行い、成果物として受け取る。
"""
import argparse
import datetime as dt
import json
import os
import random
import re
import sys
import time

import pandas as pd
import requests
from bs4 import BeautifulSoup

URL = 'https://www.jra.go.jp/JRADB/accessS.html'
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'jra_events.csv')
COLS = ['レースID', '馬番', 'フラグ', '内容']
_Z = str.maketrans('０１２３４５６７８９，', '0123456789,')
_S = requests.Session()


def _post(cname: str) -> str:
    for k in range(3):
        try:
            r = _S.post(URL, data={'cname': cname}, timeout=30,
                        headers={'User-Agent': 'Mozilla/5.0'})
            h = r.content.decode('shift_jis', 'replace')
            if r.status_code == 200 and len(h) > 5000 and 'パラメータエラー' not in h:
                return h
        except requests.RequestException:
            pass
        time.sleep(3 + k * 5)
    return ''


def _parse_race(h: str):
    s = BeautifulSoup(h, 'html.parser')
    umap = {}
    for tr in s.select('table.basic tbody tr'):
        n, nm = tr.find('td', class_='num'), tr.find('td', class_='horse')
        if n and nm and n.get_text(strip=True).isdigit():
            umap[nm.get_text(strip=True)] = int(n.get_text(strip=True))
    ev = []
    for pnl in s.find_all('div', class_='panel'):
        hd = pnl.find('h3')
        if hd and '競走中の出来事' in hd.get_text():
            ev = [li.get_text(' ', strip=True).lstrip('・ ').strip() for li in pnl.find_all('li')]
    return umap, ev


def _laps_corners(h: str):
    """ハロンタイム（[12.3, 11.0, ...]）とコーナー通過順位（{'1コーナー': '(*3,5)13,16-...'}）。"""
    s = BeautifulSoup(h, 'html.parser')
    laps, cor = [], {}
    for cap in s.find_all('caption'):
        ct = cap.get_text(strip=True)
        t = cap.find_parent('table')
        if not t:
            continue
        if ct == 'タイム':
            for tr in t.find_all('tr'):
                th, td = tr.find('th'), tr.find('td')
                if th and td and 'ハロン' in th.get_text():
                    laps = [float(x) for x in re.findall(r'\d{1,2}\.\d', td.get_text())]
        if 'コーナー通過順位' in ct:
            for tr in t.find_all('tr'):
                th, td = tr.find('th'), tr.find('td')
                if th and td:
                    cor[th.get_text(strip=True)] = td.get_text('', strip=True)
    return laps, cor


def flags_from_events(umap: dict, events: list) -> dict:
    """{馬番: (set(フラグ), [内容])}。馬名→馬番は同じページの成績表で引く。"""
    out = {}

    def add(n, f, txt):
        if not n:
            return
        fs, ts = out.setdefault(n, (set(), []))
        fs.add(f)
        if txt not in ts:
            ts.append(txt)

    for e in events:
        e2 = e.translate(_Z)
        head = e2.split('は')[0]
        hs = [umap[n] for n in re.findall(r'([^\s、。,・（）「」〔〕]+?)号', head) if n in umap]
        short = re.sub(r'について.*', '', e2)
        m = re.search(r'被害馬[：:](.*?)）', e2)
        if m:
            for n in re.findall(r'\d+', m.group(1)):
                add(int(n), '被害', short)
            for h in hs[:1]:
                add(h, '加害', short)
        if '発進不良' in e2 or '出遅れ' in e2:
            for h in hs:
                add(h, '出遅れ', '発進不良（出遅れ）')
        if '枠内駐立不良' in e2 or '枠入り不良' in e2:
            for h in hs:
                add(h, 'ゲート', re.sub(r'^.*?号は[,、]?', '', short)[:30])
        if '競走中止' in e2:
            for h in hs[:1]:
                add(h, '中止', '競走中止')
        if '疾病' in e2 and '出走取消' not in e2:
            m2 = re.search(r'疾病〔(.*?)〕', e2)
            for h in hs[:1]:
                add(h, '疾病', f"疾病（{m2.group(1) if m2 else ''}）")
    return out


def _nk_id(cn: str):
    m = re.match(r'pw01sde10(\d\d)(\d{4})(\d\d)(\d\d)(\d\d)(\d{8})/', cn)
    return (m.group(2) + m.group(1) + m.group(3) + m.group(4) + m.group(5), m.group(6)) if m else (None, None)


def _month_page(ym: str, obj: dict) -> str:
    # 過去の月は skl10、当月（と未来）は skl00。どちらか取れた方を使う。
    for pre in ('pw01skl10', 'pw01skl00'):
        h = _post(f'{pre}{ym}/{obj.get(ym[2:], "")}')
        if 'pw01srl10' in h:
            return h
    return ''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--from', dest='dfrom', default=None)
    ap.add_argument('--to', dest='dto', default=None)
    ap.add_argument('--raw', default=None, help='JSONL に生データを書く（CSV は触らない）')
    a = ap.parse_args()
    today = dt.datetime.utcnow() + dt.timedelta(hours=9)
    d_to = a.dto or today.strftime('%Y%m%d')
    d_from = a.dfrom or (today - dt.timedelta(days=21)).strftime('%Y%m%d')

    old = pd.read_csv(OUT, dtype=str) if os.path.exists(OUT) else pd.DataFrame(columns=COLS)
    done = set(old['レースID'])
    raw = None
    if a.raw:
        done = set()
        if os.path.exists(a.raw):
            for line in open(a.raw, encoding='utf-8'):
                try:
                    done.add(json.loads(line)['rid'])
                except (ValueError, KeyError):
                    pass
        raw = open(a.raw, 'a', encoding='utf-8')
    top = _post('pw01skl00999999/B3')
    obj = dict(re.findall(r'objParam\["(\d{4})"\]="(\w+)"', top))
    if not obj:
        print('JRA のトップが読めない（接続を弾かれた可能性）。何もせず終了')
        return 0
    months = sorted({d.strftime('%Y%m') for d in pd.date_range(d_from, d_to)})
    new, n_race = [], 0
    for ym in months:
        mh = _month_page(ym, obj)
        days = sorted(set(re.findall(r'pw01srl10\w+/\w\w', mh)))
        days = [c for c in days if d_from <= c[-11:-3] <= d_to]
        for dc in days:
            dh = _post(dc)
            time.sleep(0.8)
            for rc in sorted(set(re.findall(r'pw01sde10\w+/\w\w', dh))):
                rid, ymd = _nk_id(rc)
                if not rid or rid in done:
                    continue
                h = _post(rc)
                um, ev = _parse_race(h)
                if not um:
                    continue  # 読めなかったレースは目印を書かず次回取り直す
                if raw:
                    laps, cor = _laps_corners(h)
                    raw.write(json.dumps({'rid': rid, 'date': ymd, 'umap': um, 'events': ev,
                                          'laps': laps, 'cor': cor}, ensure_ascii=False) + '\n')
                    raw.flush()
                    done.add(rid)
                    n_race += 1
                    time.sleep(0.8 + random.random() * 0.4)
                    continue
                fl = flags_from_events(um, ev)
                if fl:
                    for n, (fs, ts) in sorted(fl.items()):
                        new.append([rid, str(n), '|'.join(sorted(fs)), ' / '.join(ts)])
                else:
                    new.append([rid, '0', '', ''])
                done.add(rid)
                n_race += 1
                time.sleep(0.8 + random.random() * 0.4)
        print(f'{ym}: 累計 {n_race}R', flush=True)
        if new and not raw:  # 月ごとに書き出す（途中で止まっても進んだ分は残る）
            old = pd.concat([old, pd.DataFrame(new, columns=COLS)], ignore_index=True)
            old.sort_values(['レースID', '馬番'], key=lambda s: s.astype(str).str.zfill(12)).to_csv(OUT, index=False)
            new = []
    print(f'完了: 新規 {n_race}R / 全 {old["レースID"].nunique()}R')
    return 0


if __name__ == '__main__':
    sys.exit(main())
