"""
update_data.py - keiba-ebye 週次データ自動更新スクリプト v2.0
================================================================
【hokan.py から修正した主な点】
  1. 血統取得URL: /horse/{id} → /horse/ped/{id}/ (fix2.pyの正解実装を採用)
  2. 血統セレクタ: rowspan='4'→'16', rowspan='2'→'8'
  3. 全派生特徴量を計算
     (乗り替わり/馬場替わり/フラグ類/上り偏差/補正タイム偏差/穴馬フラグ 等)
  4. 即sys.exit() → リトライ付き寛容なエラーハンドリングに変更
  5. レース名・前半3F・後半3F の取得追加

【使い方】
  python update_data.py          # 先週1週間分を更新
  python update_data.py 2        # 先々週まで遡る
  python update_data.py --all    # 全未取得日を取得 (初回構築時)
================================================================
"""

import pandas as pd
import numpy as np
import requests
from bs4 import BeautifulSoup
import re
import datetime
import time
import zipfile
import os
import sys
import sqlite3

# src パッケージを import できるようにプロジェクトルートを path に追加
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.config import PLACE_DICT, VENUE_MAWARI, VENUE_CHIKEI, get_headers, safe_sleep, http_get, parse_baba_tenki

# ================================================================
# 設定
# ================================================================
CSV_FILE  = 'learning_data_perfect_tier.csv'
ZIP_FILE  = 'learning_data_perfect_tier.zip'
PED_CSV   = 'pedigree_master_all.csv'

# PLACE_DICT, VENUE_MAWARI, VENUE_CHIKEI, get_headers, safe_sleep は src/config.py から import 済み


# ================================================================
# 血統取得 (fix2.py の正解実装を採用)
# ================================================================
def _decode(r):
    """netkeiba は 2026年に EUC-JP → UTF-8 に移行した。どちらでも読めるようにする。
    （旧: r.encoding='euc-jp' 決め打ち → UTF-8 のページで日本語の見出しが化けて列が取れなかった）"""
    b = r.content
    try:
        return b.decode('utf-8')
    except UnicodeDecodeError:
        return b.decode('euc-jp', errors='replace')


# db.netkeiba.com は GitHub Actions の接続元を 403 で弾く（2026-11-18〜 実測）。
# 1回 403 を受けたらその実行中は db を叩かない（1件ごとにリトライ待ちで時間を浪費しないため）。
_DB_BLOCKED = False

# 取得間隔の倍率（既定1.0）。過去分をまとめて取り直すときだけ NETKEIBA_SLEEP_SCALE=0.5 などで縮める。
_SLEEP_SCALE = float(os.environ.get('NETKEIBA_SLEEP_SCALE', '1.0'))


def get_pedigree(horse_id, retry=3):
    global _DB_BLOCKED
    empty = {'馬ID':horse_id,'父':'不明','父系':'不明','母':'不明','母系':'不明','母父':'不明','母父系':'不明'}
    if _DB_BLOCKED:
        return empty
    for attempt in range(retry):
        try:
            # ★修正: /horse/ped/{id}/ が正解 (hokan.pyは /horse/{id} で間違っていた)
            r = requests.get(f"https://db.netkeiba.com/horse/ped/{horse_id}/",
                             headers=get_headers(), timeout=12)
            if r.status_code == 403:
                print("    ⚠️ 血統: db.netkeiba が 403（接続元ブロック）。この実行では血統取得を打ち切ります")
                _DB_BLOCKED = True
                return empty
            if r.status_code == 503:
                print(f"    ⚠️ HTTP {r.status_code} (attempt {attempt+1}/{retry}) 待機中...")
                time.sleep(12 * (attempt + 1))
                continue
            soup = BeautifulSoup(_decode(r), 'html.parser')
            table = soup.find('table', class_='blood_table')
            if not table:
                return empty  # 未登録馬
            # ★修正: rowspan='16'(父・母) / rowspan='8'(祖父母層) が正解
            tds_16 = [td for td in table.find_all('td') if td.get('rowspan') == '16']
            tds_8  = [td for td in table.find_all('td') if td.get('rowspan') == '8']

            def extract(td):
                if not td: return '不明', '不明'
                a = td.find('a')
                name = re.sub(r'\s+', '', a.text) if a else re.sub(r'\s+', '', td.text)
                m = re.search(r'([A-Za-z0-9.\-]+系|[\u30A0-\u30FF]+系)', re.sub(r'\s+','',td.text))
                return name, (m.group(1) if m else '不明')

            sire, sire_sys = extract(tds_16[0]) if len(tds_16) >= 1 else ('不明','不明')
            dam,  _        = extract(tds_16[1]) if len(tds_16) >= 2 else ('不明','不明')
            bms,  bms_sys  = extract(tds_8[2])  if len(tds_8)  >= 3 else ('不明','不明')
            fno_m  = re.search(r'F-?No\.?\s*\[?([a-zA-Z0-9\-]+)\]?', table.text)
            dam_sys = f"FNo.[{fno_m.group(1)}]" if fno_m else '不明'

            return {'馬ID':horse_id,'父':sire,'父系':sire_sys,'母':dam,
                    '母系':dam_sys,'母父':bms,'母父系':bms_sys}
        except Exception as e:
            print(f"    ⚠️ 血統取得エラー {horse_id} (attempt {attempt+1}/{retry}): {e}")
            time.sleep(5)
    return empty


# ================================================================
# 血統 sqlite キャッシュ（一度取得した血統はDBに保存し再取得をスキップ）
# ================================================================
_PED_CACHE_DB = 'ped_cache.db'


def _init_ped_cache():
    conn = sqlite3.connect(_PED_CACHE_DB)
    conn.execute('''CREATE TABLE IF NOT EXISTS pedigree (
        horse_id TEXT PRIMARY KEY,
        sire TEXT, sire_sys TEXT, dam TEXT, dam_sys TEXT,
        bms TEXT, bms_sys TEXT, fetched_at TEXT
    )''')
    conn.commit()
    conn.close()


def _get_pedigree_cached(horse_id, retry=3):
    """sqlite キャッシュ付き血統取得。キャッシュヒット時は Web 取得をスキップ。"""
    conn = sqlite3.connect(_PED_CACHE_DB)
    row = conn.execute(
        'SELECT sire, sire_sys, dam, dam_sys, bms, bms_sys FROM pedigree WHERE horse_id=?',
        (horse_id,)
    ).fetchone()
    conn.close()
    if row:
        return {'馬ID': horse_id, '父': row[0], '父系': row[1], '母': row[2],
                '母系': row[3], '母父': row[4], '母父系': row[5]}
    result = get_pedigree(horse_id, retry)
    if result.get('父', '不明') == '不明':
        return result   # 失敗（不明）はキャッシュしない。次回また取りにいく
    conn = sqlite3.connect(_PED_CACHE_DB)
    conn.execute(
        'INSERT OR REPLACE INTO pedigree VALUES (?,?,?,?,?,?,?,?)',
        (horse_id, result['父'], result['父系'], result['母'],
         result['母系'], result['母父'], result['母父系'],
         datetime.datetime.now().isoformat())
    )
    conn.commit()
    conn.close()
    return result


# ================================================================
# レースID 一覧取得
# ================================================================
def get_race_ids_for_date(date_str):
    race_ids = []
    for url in [
        f'https://race.netkeiba.com/top/race_list_sub.html?kaisai_date={date_str}',
        f'https://race.netkeiba.com/top/race_list.html?kaisai_date={date_str}',
    ]:
        try:
            r = http_get(url, headers=get_headers(), timeout=10); r.encoding='euc-jp'
            print(f"    [net] {url.split('?')[0].split('/')[-1]} → HTTP {r.status_code}")
            for a in BeautifulSoup(r.text,'html.parser').find_all('a', href=re.compile(r'race_id=(\d{12})')):
                rid = re.search(r'race_id=(\d{12})',a['href']).group(1)
                if 1 <= int(rid[4:6]) <= 10: race_ids.append(rid)
            if race_ids:
                print(f"    [net] → {len(race_ids)}件取得")
                break
            print(f"    [net] → レースID 0件（レスポンス先頭: {r.text[:80].strip()!r}）")
        except Exception as e:
            print(f"    [net] → エラー: {e}")
        safe_sleep(1.0, 0.5)
    if not race_ids:
        try:
            url_db = f'https://db.netkeiba.com/race/list/{date_str}/'
            r = http_get(url_db, headers=get_headers(), timeout=10)
            r.encoding = 'euc-jp'
            print(f"    [net] db.netkeiba fallback → HTTP {r.status_code}")
            for m in re.findall(r'/race/(\d{12})', r.text):
                if 1 <= int(m[4:6]) <= 10: race_ids.append(m)
            if not race_ids:
                print(f"    [net] → fallbackも0件（先頭: {r.text[:80].strip()!r}）")
        except Exception as e:
            print(f"    [net] → fallbackエラー: {e}")
    return sorted(list(set(race_ids)))


# ================================================================
# レース結果スクレイプ（1レース分）
# ================================================================
# スクレイプ失敗の理由を数える（「0件でした」だけでは原因が分からなかったため 2026-11-19 追加）
SCRAPE_FAILS = {}


def _note_fail(reason):
    SCRAPE_FAILS[reason] = SCRAPE_FAILS.get(reason, 0) + 1


def _fail_summary():
    """失敗理由の内訳を1行にする。例: 'HTTP503 ×72'"""
    return ' / '.join(f"{k} ×{v}" for k, v in sorted(SCRAPE_FAILS.items(), key=lambda x: -x[1]))


# netkeiba のレース格アイコン番号 → 格（src/scraper.py の _GRADE_ICON と同じ対応表。
# scraper.py は streamlit を import するので update_data からは読めない）
_GRADE_ICON = {1: 'G1', 2: 'G2', 3: 'G3', 5: 'OP', 15: 'L',
               16: '3勝クラス', 17: '2勝クラス', 18: '1勝クラス'}
_ROMAN_GRADE = [('GIII', 'G3'), ('GII', 'G2'), ('GI', 'G1'), ('JpnIII', 'G3'), ('JpnII', 'G2'), ('JpnI', 'G1')]
_BABA_FULL = {'良': '良', '稍': '稍重', '稍重': '稍重', '重': '重', '不': '不良', '不良': '不良'}
_CLASS_RE = re.compile(r'(新馬|未勝利|[1１]勝クラス|[2２]勝クラス|[3３]勝クラス|オープン|\d+万下)')

# 結果ページ(race.netkeiba)の短縮名を正式名に戻すための表（main で既存データから作る）
NAME_MAPS = {'jockey': {}, 'trainer': {}, 'trainer_names': []}


def _course(text):
    """'ダ右1200m' '芝右 外1600m' '障芝 ダート3570m' から (芝/ダート/障害, 距離)。
    旧実装は `(芝|ダ|障).*?(\\d+)m` で、レース名の「ダービー卿CT」の『ダ』を拾ってダート扱いにしていた。"""
    # '障芝 外-内2890m'（障害の外-内）'芝右 内2周3600m'（ステイヤーズS）'芝直線1000m' も読む
    m = re.search(r'(芝|ダ|障)(?:[右左直線外内\-\sダート芝・]|\d周)*?(\d{3,4})m', text)
    if not m:
        # 旧実装は読めないと黙って「障害1600m」を返していた。読めないものは空欄にして
        # データ点検（check_learning_data.py）で検知する。
        return None, None
    t = {'芝': '芝', 'ダ': 'ダート', '障': '障害'}[m.group(1)]
    return t, int(m.group(2))


def _race_meta(soup, rid, ttype_hint=None):
    """レース条件（芝ダ・距離・馬場・天候・レース名）を db / race 両形式から読む。

    db.netkeiba (2026年〜): 'ダ右1200m / 天候 : 曇 / ダート : 稍重 / 発走 : 15:20'
    db.netkeiba (〜2026/02): '馬場:稍重' '天候:曇'（旧形式。互換のため残す）
    race.netkeiba 結果ページ: RaceData01 に天候アイコン(title) と馬場の略記（'稍'）
    ★旧実装は旧形式の正規表現しか持たず、2026/03 以降の全レースが「良・晴」になっていた。
    """
    intro = (soup.find('div', class_='data_intro') or soup.find('dl', class_='racedata'))
    rd01 = soup.find('div', class_='RaceData01')
    box = intro or rd01
    rt = re.sub(r'\s+', ' ', box.get_text(' ')) if box else ''
    ttype, dist = _course(rt)

    tenki = baba = None
    m = re.search(r'天候\s*[:：]\s*(小雨|小雪|晴|曇|雨|雪)', rt)
    if m:
        tenki = m.group(1)
    elif rd01 is not None:
        ic = rd01.find('span', class_=re.compile(r'Icon_Weather'))
        if ic is not None and ic.get('title'):
            tenki = ic['title'].strip()
    # 馬場: そのレースの芝/ダートのものを優先（障害は芝）
    key = 'ダート' if ttype == 'ダート' else '芝'
    for pat in (rf'{key}\s*[:：]\s*(良|稍重|重|不良)', r'(?:芝|ダート|馬場)\s*[:：]\s*(良|稍重|重|不良)'):
        m = re.search(pat, rt)
        if m:
            baba = m.group(1)
            break
    if baba is None and rd01 is not None:
        # 芝は Item03・ダートは Item04（2026-12-20: Item04 しか見ておらず芝が読めていなかった）
        baba = parse_baba_tenki(rd01, ttype)[0]

    # レース名: 中身のある h1（db は先頭に空の h1 がある）
    h1 = None
    for cand in ([intro.find('h1')] if intro else []) + soup.find_all('h1', class_='RaceName') + soup.find_all('h1'):
        if cand is not None and cand.get_text(strip=True):
            h1 = cand
            break
    name = re.sub(r'\s+', '', h1.get_text()) if h1 is not None else ''
    for a, b in _ROMAN_GRADE:
        name = name.replace(f'({a})', f'({b})')
    tag = ''
    if h1 is not None:
        for sp in h1.find_all('span', class_=re.compile(r'Icon_GradeType\d+')):
            for c in sp.get('class', []):
                mm = re.fullmatch(r'Icon_GradeType(\d+)', c)
                if mm and int(mm.group(1)) in _GRADE_ICON:
                    tag = tag or _GRADE_ICON[int(mm.group(1))]
    has_class = re.search(r'\((G[123]|L|OP)\)', name) or _CLASS_RE.search(name) or re.search(r'\d勝', name)
    if has_class and tag in ('1勝クラス', '2勝クラス', '3勝クラス'):
        tag = ''
    if not has_class and not tag:
        rd02 = soup.find('div', class_='RaceData02')
        ctext = (intro.get_text(' ') if intro else '') + ' ' + (rd02.get_text(' ') if rd02 else '')
        mc = _CLASS_RE.search(ctext.translate(str.maketrans('１２３', '123')))
        if mc:
            tag = 'OP' if mc.group(1) == 'オープン' else mc.group(1)
    if tag and tag not in name:
        name = f"{name}({tag})"
    if not name:
        name = f"{PLACE_DICT.get(str(rid)[4:6], '不明')}{int(rid[10:12])}R"
    return ttype, dist, baba or '良', tenki or '晴', name


def _laps(soup):
    """1F(200m)ごとのラップ。db・race とも summary='ラップタイム' の表がある。
    ラップの行は全要素が 1F のタイム（端数距離の先頭だけ 100m 分の 6〜8秒）。累計行は除外される。"""
    for tbl in soup.find_all('table', summary=re.compile('ラップ')):
        for tr in tbl.find_all('tr'):
            nums = [float(x) for x in re.findall(r'(?<![\d:])\d{1,2}\.\d', tr.get_text(' '))]
            if len(nums) >= 4 and all(9.0 <= x <= 16.0 for x in nums[1:]) and 5.5 <= nums[0] <= 16.0:
                return nums
    # 旧形式: ハイフン区切りの連続するラップ
    txt = soup.get_text(' ')
    m = re.search(r'(\d{1,2}\.\d)(?:\s*[-－]\s*\d{1,2}\.\d){3,}', txt)
    if m:
        laps = [float(x) for x in re.findall(r'\d{1,2}\.\d', m.group(0))]
        if all(5.5 <= x <= 16.0 for x in laps):
            return laps
    return []


def _fetch_result_soup(rid):
    """結果ページを取る。db.netkeiba（正式名・上り・通過が揃う）→ だめなら race.netkeiba の結果ページ。
    戻り値: (soup, 'db'|'race') または (None, None)"""
    global _DB_BLOCKED
    if not _DB_BLOCKED:
        try:
            r = http_get(f"https://db.netkeiba.com/race/{rid}/", headers=get_headers(), timeout=15, retries=1)
            if r.status_code == 200:
                s = BeautifulSoup(_decode(r), 'html.parser')
                if s.find('table', class_='race_table_01'):
                    return s, 'db'
                _note_fail("db: 結果テーブルなし")
            elif r.status_code == 403:
                print("    ⚠️ db.netkeiba が 403（接続元ブロック）→ 以降は race.netkeiba の結果ページを使います")
                _DB_BLOCKED = True
                _note_fail("db: HTTP403")
            else:
                _note_fail(f"db: HTTP{r.status_code}")
        except Exception as e:
            _note_fail(f"db: 例外 {type(e).__name__}")
    try:
        r = http_get(f"https://race.netkeiba.com/race/result.html?race_id={rid}",
                     headers=get_headers(), timeout=15, retries=2)
        if r.status_code != 200:
            _note_fail(f"race: HTTP{r.status_code}")
            return None, None
        s = BeautifulSoup(_decode(r), 'html.parser')
        if s.select_one('#All_Result_Table'):
            return s, 'race'
        _note_fail("race: 結果テーブルなし（未確定/構造変更）")
    except Exception as e:
        _note_fail(f"race: 例外 {type(e).__name__}")
    return None, None


def scrape_one_race(rid, date_str, page=None):
    """page: 取得済みの (soup, 'db'|'race')。省略すると取りに行く。"""
    rows = []
    try:
        soup, src = page or _fetch_result_soup(rid)
        if soup is None:
            return []
        table = (soup.find('table', class_='race_table_01') or soup.select_one('#All_Result_Table'))
        ttype, dist, baba, tenki, race_name = _race_meta(soup, rid)
        place = PLACE_DICT.get(str(rid)[4:6], '不明')

        # ── ペース・ラップ（前半3F = 最初の1F / 後半3F = ラスト2F 合計 / 後半ペース値 = 後半最初の3F 合計）
        zenhan = kohan = zenhan_pace = kohan_pace_val = np.nan
        laps = _laps(soup)
        if len(laps) >= 4:
            half = len(laps) // 2
            zenhan = zenhan_pace = laps[0]
            kohan_pace_val = sum(laps[half:half + 3])
            kohan = sum(laps[-2:])

        ths = [re.sub(r'\s+', '', th.get_text()) for th in table.find_all('th')]

        def gi(kws, exclude=('指数', 'コメント')):
            # 完全一致を優先（db には「上がり指数」「厩舎コメント」など紛らわしい列がある）
            for k in kws:
                if k in ths:
                    return ths.index(k)
            for i, h in enumerate(ths):
                if any(k in h for k in kws) and not any(x in h for x in exclude):
                    return i
            return -1

        rank_i = gi(['着順']); waku_i = gi(['枠番', '枠']); uma_i = gi(['馬番']); name_i = gi(['馬名'])
        sex_i = gi(['性齢']); kin_i = gi(['斤量']); jock_i = gi(['騎手'])
        time_i = gi(['タイム']); diff_i = gi(['着差']); odds_i = gi(['単勝', '単勝オッズ'])
        pop_i = gi(['人気']); wgt_i = gi(['馬体重', '馬体重(増減)']); trnr_i = gi(['調教師', '厩舎'])
        tsuka_i = gi(['通過', 'コーナー通過順']); agari_i = gi(['上り', '後3F', '上がり'])

        for tr in table.find_all('tr'):
            tds = tr.find_all('td')
            if len(tds) < 5:
                continue
            try:
                def g(i): return re.sub(r'\s+', ' ', tds[i].get_text(' ')).strip() if i != -1 and i < len(tds) else ''
                chaku_s = g(rank_i)
                if not re.match(r'^\d+$', chaku_s):
                    continue
                horse_a = tds[name_i].find('a', href=re.compile(r'/horse/\d+')) if name_i != -1 else None
                if not horse_a:
                    continue
                jock_a = tds[jock_i].find('a', href=re.compile(r'/jockey/')) if jock_i != -1 else None
                trnr_a = tds[trnr_i].find('a', href=re.compile(r'/trainer/')) if trnr_i != -1 else None
                horse_id = re.search(r'/horse/(\d+)', horse_a['href']).group(1).zfill(10)
                jm = re.search(r'/jockey/(?:result/recent/)?(\d+)', jock_a['href']) if jock_a else None
                tm = re.search(r'/trainer/(?:result/recent/)?(\d+)', trnr_a['href']) if trnr_a else None
                jock_id = jm.group(1) if jm else '0'
                trnr_id = tm.group(1) if tm else ''
                jock_nm = re.sub(r'\s+', '', jock_a.get_text()) if jock_a else g(jock_i)
                trnr_nm = re.sub(r'\s+', '', trnr_a.get_text()) if trnr_a else g(trnr_i)
                if src == 'race':
                    # 結果ページは短縮名（「古川吉」「小林」）。ID から既存データの正式名に戻す
                    jock_nm = NAME_MAPS['jockey'].get(jock_id, jock_nm)
                    full = NAME_MAPS['trainer'].get(trnr_id)
                    if full is None and NAME_MAPS['trainer_names']:
                        # ID が分かっているのに表に無い人は新しい調教師。似た名前の別人（父など）にしない
                        from src.utils import resolve_name
                        full = trnr_nm if trnr_id and NAME_MAPS['trainer'] else resolve_name(trnr_nm, NAME_MAPS['trainer_names'])
                    trnr_nm = full or trnr_nm
                kin_m = re.search(r'\d+(\.\d+)?', g(kin_i))
                wgt_text = g(wgt_i).replace(' ', '')
                wgt_m = re.search(r'(\d{3})\(([+\-]?\d+)\)', wgt_text)
                tsuka = g(tsuka_i).replace(' ', '')
                agari = g(agari_i)
                rows.append({
                    '着順': chaku_s, '枠番': g(waku_i), '馬番': g(uma_i),
                    '馬名': re.sub(r'\s+', '', horse_a.get_text()), '性齢': g(sex_i),
                    '斤量': float(kin_m.group(0)) if kin_m else 55.0,
                    '騎手': jock_nm,
                    'タイム': g(time_i), '着差': g(diff_i), '単勝': g(odds_i), '人気': g(pop_i),
                    '馬体重': wgt_text,
                    '当日馬体重': int(wgt_m.group(1)) if wgt_m else 0,
                    '馬体重増減': int(wgt_m.group(2)) if wgt_m else 0,
                    '調教師': trnr_nm, '調教師ID': trnr_id,
                    '馬ID': horse_id, '騎手ID': jock_id, 'レースID': str(rid),
                    '日付': f"{date_str[:4]}/{int(date_str[4:6]):02d}/{int(date_str[6:8]):02d}",
                    '競馬場': place, '芝/ダート': ttype, '距離': dist,
                    '天候': tenki, '馬場': baba, 'レース名': race_name,
                    '通過': tsuka, '上り': agari if re.match(r'^\d{2}\.\d$', agari) else '',
                    '前半3F': zenhan, '後半3F': kohan,
                    '前半ペース値': zenhan_pace, '後半ペース値': kohan_pace_val,
                    '回り': VENUE_MAWARI.get(place, '不明'),
                    'コース地形': VENUE_CHIKEI.get(place, '不明'),
                })
            except Exception:
                continue
        if not rows:
            _note_fail(f"{src}: 行が0件（表の列が読めない）")
    except Exception as e:
        _note_fail(f"例外 {type(e).__name__}")
        print(f"  スクレイプエラー {rid}: {e}")
    return rows


# ================================================================
# 全派生特徴量の計算
# ================================================================
def compute_features(df):
    df = df.copy()

    # 数値変換（全列を明示的に変換 — df_existingがstr読み込みの場合も安全に処理）
    for c in ['着順','単勝','人気','斤量','距離','上り','枠番','馬番',
              '当日馬体重','馬体重増減','前半3F','後半3F','前半ペース値','後半ペース値']:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors='coerce')
    df['日付'] = pd.to_datetime(df['日付'], format='mixed', errors='coerce')

    def t2s(t):
        try:
            m = re.match(r'(\d+):(\d+\.\d+)', str(t))
            return float(m.group(1))*60+float(m.group(2)) if m else float(t)
        except: return np.nan
    df['走破タイム秒'] = df['タイム'].apply(t2s)

    # 基本集計
    df['出走頭数']      = df.groupby('レースID')['馬ID'].transform('count')
    df['着順パーセント'] = (df['着順']-1)/(df['出走頭数']-1).replace(0,1)
    df['rank_label']    = (df['着順']<=3).astype(int)

    # コース統計・スピード指数
    # ★修正: マージキーの型を統一してからマージ（型不一致で列が欠落するバグを防ぐ）
    for _c in ['競馬場', '芝/ダート', '距離']:
        df[_c] = df[_c].astype(str).str.strip()
    df['距離'] = pd.to_numeric(df['距離'], errors='coerce')  # 数値に戻す（後続処理用）
    # マージキー用に文字列版を作成
    df['_距離str'] = df['距離'].astype(str)

    cs = (df.groupby(['競馬場', '芝/ダート', '_距離str'])['走破タイム秒']
          .agg(['mean', 'std']).reset_index()
          .rename(columns={'mean': 'コース平均', 'std': 'コース標準偏差'}))
    # 既存列があれば先に除去（二重マージ防止）
    for _c in ['コース平均', 'コース標準偏差']:
        if _c in df.columns:
            df = df.drop(columns=[_c])
    df = pd.merge(df, cs, on=['競馬場', '芝/ダート', '_距離str'], how='left')
    df = df.drop(columns=['_距離str'])

    # ★修正: マージ後に列が存在しない場合の安全フォールバック
    if 'コース標準偏差' not in df.columns:
        df['コース平均'] = df['走破タイム秒'].mean()
        df['コース標準偏差'] = df['走破タイム秒'].std()
    # std が NaN（グループ1件のみ）の場合は全体平均stdで補完
    overall_std = df['走破タイム秒'].std()
    df['コース標準偏差'] = df['コース標準偏差'].fillna(overall_std)
    df['コース平均'] = df['コース平均'].fillna(df['走破タイム秒'].mean())

    df['スピード指数'] = np.where(
        df['コース標準偏差'] > 0,
        50 - ((df['走破タイム秒'] - df['コース平均']) / df['コース標準偏差']) * 10,
        50
    )

    # タイム関連
    first_t = df[df['着順']==1].groupby('レースID')['走破タイム秒'].min().to_dict()
    df['1着タイム']         = df['レースID'].map(first_t)
    df['タイム差']          = df['走破タイム秒'] - df['1着タイム']
    df['距離補正タイム差']  = df['タイム差'] * (1000/df['距離'].replace(0,1))
    df['レース平均タイム']  = df.groupby('レースID')['走破タイム秒'].transform('mean')
    df['補正タイム偏差']    = df['走破タイム秒'] - df['レース平均タイム']
    df['レース平均斤量']    = df.groupby('レースID')['斤量'].transform('mean')
    df['斤量差']            = df['斤量'] - df['レース平均斤量']
    df['レース平均上り']    = df.groupby('レースID')['上り'].transform('mean')
    df['上り偏差']          = df['上り'] - df['レース平均上り']

    # コーナー
    def first_corner(x):
        s = str(x)
        parts = [p for p in s.split('-') if p.strip().isdigit()]
        return int(parts[0]) if parts else np.nan
    df['最初のコーナー順位'] = df['通過'].apply(first_corner)
    df['失速フラグ']          = (df['上り偏差'] > 1.5).astype(int)

    # レース内先行馬数
    df['レース内先行馬数'] = df.groupby('レースID')['最初のコーナー順位'].transform(lambda x: (pd.to_numeric(x, errors='coerce') <= 5).sum())

    # 馬ごと時系列
    df = df.sort_values(['馬ID','日付']).reset_index(drop=True)
    df['前走着順']          = df.groupby('馬ID')['着順'].shift(1)
    df['前走日付']          = df.groupby('馬ID')['日付'].shift(1)
    df['出走間隔']          = (df['日付']-df['前走日付']).dt.days
    df['前走コーナー順位']  = df.groupby('馬ID')['最初のコーナー順位'].shift(1)
    df['前走上り偏差']      = df.groupby('馬ID')['上り偏差'].shift(1)
    df['前走失速フラグ']    = df.groupby('馬ID')['失速フラグ'].shift(1)
    df['前走着順パーセント']= df.groupby('馬ID')['着順パーセント'].shift(1)
    df['前走距離補正タイム差'] = df.groupby('馬ID')['距離補正タイム差'].shift(1)
    df['前走芝ダート']      = df.groupby('馬ID')['芝/ダート'].shift(1)
    df['前走距離']          = df.groupby('馬ID')['距離'].shift(1)
    df['前走騎手ID']        = df.groupby('馬ID')['騎手ID'].shift(1)

    # フラグ
    df['乗り替わりフラグ']  = (df['騎手ID'].astype(str)!=df['前走騎手ID'].astype(str)).fillna(False).astype(int)
    df['馬場替わりフラグ']  = (df['芝/ダート']!=df['前走芝ダート']).fillna(False).astype(int)
    df['距離変更フラグ']    = (df['距離']!=df['前走距離']).fillna(False).astype(int)
    n = df['出走頭数'].replace(0,1)
    df['前走大敗フラグ']    = (df['前走着順']/n > 0.7).fillna(False).astype(int)

    # 直近3走
    df['直近3走平均着順']       = df.groupby('馬ID')['着順'].transform(lambda x: x.shift(1).rolling(3,min_periods=1).mean())
    df['直近3走着順パーセント'] = df.groupby('馬ID')['着順パーセント'].transform(lambda x: x.shift(1).rolling(3,min_periods=1).mean())

    # 穴馬フラグ
    df['穴馬_距離変更一変']     = ((df['距離変更フラグ']==1)&(df['直近3走着順パーセント']<0.4)).astype(int)
    df['穴馬_馬場替わり一変']   = ((df['馬場替わりフラグ']==1)&(df['直近3走着順パーセント']<0.4)).astype(int)
    df['穴馬_勝負の乗り替わり'] = ((df['乗り替わりフラグ']==1)&(df['直近3走着順パーセント'].fillna(0.5)<0.5)).astype(int)
    df['穴馬_実力馬の巻き返し'] = ((df['前走大敗フラグ']==1)&(df['直近3走着順パーセント']<0.4)).astype(int)

    # 複合キー
    df['調教師_騎手'] = df['調教師'].astype(str)+'_'+df['騎手ID'].astype(str)
    df['騎手_競馬場'] = df['騎手ID'].astype(str)+'_'+df['競馬場'].astype(str)
    df['騎手_距離']   = df['騎手ID'].astype(str)+'_'+df['距離'].astype(str)

    # 日付を文字列に戻す
    df['日付'] = df['日付'].dt.strftime('%Y/%m/%d')
    return df


# ================================================================
# 失敗アラート（データ取得0件の「気づけない停止」対策・2026-07-25）
# ================================================================
def _alert_discord(message: str) -> None:
    """データ取得0件など異常時に Discord へ通知する。Webhook未設定・失敗は無視。"""
    url = os.environ.get("DISCORD_WEBHOOK_URL", "").strip()
    if not url:
        print("⚠️ DISCORD_WEBHOOK_URL 未設定のためアラート送信スキップ")
        return
    try:
        import requests
        requests.post(url, json={"content": message[:1900],
                                 "username": "keiba-ebye ⚠️データ取得"}, timeout=15)
    except Exception as _e:
        print(f"⚠️ アラート送信失敗: {_e}")


# ================================================================
# メイン処理
# ================================================================
def _fix_jump_labels(df) -> int:
    """旧パーサーで「芝」「ダート」と入った障害レースを「障害」に戻す（2026-12-19）。直した行数を返す。"""
    from src.config import is_jump_race
    m = [(t != '障害') and is_jump_race(t, n, d) for t, n, d in zip(df['芝/ダート'], df['レース名'], df['距離'])]
    m = pd.Series(m, index=df.index)
    if m.any():
        print(f"🔧 障害の芝ダ表記を修正: {m.sum():,}行 / {df.loc[m, 'レースID'].nunique()}R")
        df.loc[m, '芝/ダート'] = '障害'
    return int(m.sum())


def fix_jump_only():
    """--fix-jump: 取得はせず、学習データの障害の表記だけ直して特徴量を計算し直す。"""
    df = pd.read_csv(ZIP_FILE, dtype=str, compression='zip')
    df['レースID'] = df['レースID'].astype(str).str.replace(r'\.0$', '', regex=True)
    df['馬ID'] = df['馬ID'].astype(str).str.replace(r'\.0$', '', regex=True).str.zfill(10)
    if _fix_jump_labels(df) == 0:
        print('直すものは無い')
        return
    for _num_col in ['着順','単勝','人気','斤量','距離','上り','枠番','馬番',
                     '当日馬体重','馬体重増減','前半3F','後半3F','前半ペース値','後半ペース値']:
        if _num_col in df.columns:
            df[_num_col] = pd.to_numeric(df[_num_col], errors='coerce')
    df_final = compute_features(df)
    df_final = df_final.sort_values(['日付','レースID','馬番'], na_position='last').reset_index(drop=True)
    print(f"💾 保存中: {len(df_final):,}行")
    df_final.to_csv(CSV_FILE, index=False, encoding='utf-8-sig')
    with zipfile.ZipFile(ZIP_FILE, 'w', zipfile.ZIP_DEFLATED) as zf:
        zf.write(CSV_FILE)
    print(f"✅ {CSV_FILE} + {ZIP_FILE} 保存完了")


def main():
    if len(sys.argv) > 1 and sys.argv[1] == '--fix-jump':
        return fix_jump_only()
    print("="*60)
    print("keiba-ebye 週次データ更新スクリプト v2.0")
    print("="*60)
    _init_ped_cache()

    weeks_back = 2   # 1週の取りこぼしを次回に自動で拾う（既存IDはスキップされる）
    fetch_all  = False
    from_date  = None   # --from YYYYMMDD で指定
    refetch_from = refetch_to = None   # --refetch で指定
    repair = False                     # --repair で指定
    repair_list = None                 # --repair <ファイル>: 追加で取り直す「レースID 日付(YYYYMMDD)」の一覧
    if len(sys.argv) > 1:
        if sys.argv[1] == '--repair':
            if len(sys.argv) > 2:
                repair_list = sys.argv[2]
            # --repair: コース（芝ダ・距離）が読めていない既存レースだけを取り直す
            #   旧実装は「芝右 外1800m」（外回り）や障害を読めず、2022〜2026/02 に約1,800R
            #   芝ダ・距離が空欄のレースがあった（2026-12-18 発覚）。
            repair = True
            print("🔧 修復モード: コース情報が欠けた既存レースを取り直す")
        elif sys.argv[1] == '--all':
            fetch_all = True
            print("🔍 全未取得日付モード（ギャップ検出）")
        elif sys.argv[1] == '--refetch' and len(sys.argv) > 3:
            # --refetch YYYYMMDD YYYYMMDD: 期間内の既存レースも取り直して置き換える
            #   （2026/03〜 の馬場・天候・レース名・上りが壊れていたのを直すため 2026-12-18 追加）
            refetch_from = datetime.datetime.strptime(sys.argv[2], '%Y%m%d').date()
            refetch_to = datetime.datetime.strptime(sys.argv[3], '%Y%m%d').date()
            from_date = refetch_from
        elif sys.argv[1] == '--from' and len(sys.argv) > 2:
            try:
                from_date = datetime.datetime.strptime(sys.argv[2], '%Y%m%d').date()
                print(f"🔍 指定日付モード: {from_date} 以降")
            except ValueError:
                print(f"⚠️ --from の日付形式が不正です: {sys.argv[2]} (YYYYMMDD で指定)")
                sys.exit(1)
        else:
            try: weeks_back = int(sys.argv[1])
            except: pass

    # 既存データ読み込み
    df_existing, existing_ids = None, set()
    for path in [ZIP_FILE, CSV_FILE]:
        if os.path.exists(path):
            kw = {'compression':'zip'} if path.endswith('.zip') else {}
            print(f"📊 既存データ読み込み: {path}")
            df_existing = pd.read_csv(path, dtype=str, **kw)
            # 指数表記バグ修正
            df_existing['レースID'] = df_existing['レースID'].apply(
                lambda x: str(int(float(x))).zfill(12) if re.match(r'[\d.]+[Ee][+\-]?\d+', str(x)) else str(x))
            df_existing['馬ID'] = df_existing['馬ID'].astype(str).str.replace(r'\.0$','',regex=True).str.zfill(10)
            # JRAのみ
            def is_jra(rid):
                s=str(rid).strip()
                return len(s)==12 and s[4:6].isdigit() and 1<=int(s[4:6])<=10
            df_existing = df_existing[df_existing['レースID'].apply(is_jra)].copy()
            _fix_jump_labels(df_existing)
            existing_ids = set(df_existing['レースID'].tolist())
            # 結果ページ(race.netkeiba)の短縮名を正式名に戻す表: 騎手ID/調教師ID → 直近の正式名
            _recent = df_existing.sort_values('日付')
            # ID は '5684.0' と '05684' の2つの書き方が混ざっている。名前はその ID でいちばん多い書き方（たまに入る短い名前を引き継がない）
            _j = _recent.dropna(subset=['騎手ID', '騎手'])
            _jid = _j['騎手ID'].astype(str).str.replace(r'\.0$', '', regex=True).str.zfill(5)
            NAME_MAPS['jockey'] = (_j['騎手'].astype(str).str.replace(r'[☆▲△◇★\s]', '', regex=True).groupby(_jid)
                                   .agg(lambda v: v.value_counts().index[0]).to_dict())
            if '調教師ID' in _recent.columns:
                _t = _recent.dropna(subset=['調教師ID', '調教師'])
                _t = _t[_t['調教師ID'].astype(str).str.len() > 0]
                NAME_MAPS['trainer'] = _t.drop_duplicates('調教師ID', keep='last').set_index('調教師ID')['調教師'].to_dict()
            NAME_MAPS['trainer_names'] = (_recent['調教師'].dropna()
                                          .loc[lambda x: x.str.len() >= 3].unique().tolist())
            print(f"  → {len(df_existing):,}行 / {len(existing_ids):,}レース")
            break

    # 血統マスター読み込み
    ped_dict = {}
    if os.path.exists(PED_CSV):
        df_ped = pd.read_csv(PED_CSV, dtype=str).fillna('不明')
        df_ped['馬ID'] = df_ped['馬ID'].astype(str).str.replace(r'\.0$','',regex=True).str.zfill(10)
        unkn = (df_ped['父']=='不明').mean()
        if unkn > 0.2:
            print(f"⚠️ 血統マスターに「不明」が{unkn*100:.0f}%あります。fix2.py での修復を推奨します。")
        ped_dict = df_ped.set_index('馬ID').to_dict('index')
        print(f"📜 血統マスター: {len(ped_dict):,}頭")
    else:
        print(f"⚠️ {PED_CSV} が見つかりません。血統はWeb取得のみになります。")

    # 取得対象日付の決定
    # ★2026-09-25: 従来は「土日だけ」を対象にしていたため、祝日の月曜開催・火曜開催
    #   （例: 2026-09-21 敬老の日 / 09-22）のレースが学習データに永久に入らなかった。
    #   通常モードと --from は全曜日を対象にする（無開催日は get_race_ids_for_date が
    #   0件を返すだけなので実害はなく、コストは1日あたり1リクエスト程度）。
    #   ギャップ検出モード(--all)だけは走査範囲が数年に及ぶため、開催がありうる
    #   土日＋月火に絞る（水〜金の開催は極めて稀・必要なら --from で個別に取得する）。
    today = datetime.date.today()
    if from_date is not None:
        # --from YYYYMMDD モード: 指定日以降の全日（既存IDはスクレイプ時にスキップ）
        target_dates = [d.date() for d in pd.date_range(start=from_date, end=today)]
    elif fetch_all and df_existing is not None:
        # ギャップ検出モード: 既存データの最古日から今日まで、未収録の開催候補日を全部対象にする
        RACE_CANDIDATE_WD = (5, 6, 0, 1)   # 土日＋祝日開催の月火
        existing_dates = set(
            pd.to_datetime(df_existing['日付'], errors='coerce').dt.date.dropna().unique()
        )
        data_start = min(existing_dates)
        all_candidates = [
            d.date() for d in pd.date_range(start=data_start, end=today)
            if d.weekday() in RACE_CANDIDATE_WD
        ]
        target_dates = [d for d in all_candidates if d not in existing_dates]
        if not target_dates:
            # ギャップなし → 最新日以降を探す（新規データ取得）
            last_dt = pd.to_datetime(df_existing['日付'], errors='coerce').max()
            start_d = (last_dt + pd.Timedelta(days=1)).date()
            target_dates = [d.date() for d in pd.date_range(start=start_d, end=today)]
        else:
            print(f"⚠️  {len(target_dates)} 日分のギャップを検出: {[str(d) for d in target_dates]}")
    else:
        # 通常モード: 直近 weeks_back 週間の「全日」（土日だけでなく祝日開催も拾う）
        start_d = today - datetime.timedelta(weeks=weeks_back)
        target_dates = [d.date() for d in pd.date_range(start=start_d, end=today)]

    repair_jobs = []
    if repair and df_existing is not None:
        _t = df_existing['芝/ダート'].astype(str).str.strip()
        _d = pd.to_numeric(df_existing['距離'], errors='coerce')
        _bad = (~_t.isin(['芝', 'ダート', '障害'])) | _d.isna() | ((_t == '障害') & (_d < 2500))
        _rr = df_existing.loc[_bad, ['レースID', '日付']].drop_duplicates('レースID')
        repair_jobs = [(rid, pd.to_datetime(dt).strftime('%Y%m%d')) for rid, dt in _rr.values]
        target_dates = []
    if repair and repair_list:
        # 抜けていたレース（netkeiba の一覧にあるのに学習データに無い）や、日単位の取り直しを足す
        _seen = {r for r, _ in repair_jobs}
        with open(repair_list, encoding='utf-8') as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 2 and parts[0] not in _seen:
                    repair_jobs.append((parts[0], parts[1]))
                    _seen.add(parts[0])
        target_dates = []
    if repair:
        print(f"🔧 修復対象: {len(repair_jobs)}R")

    if not target_dates and not repair_jobs:
        print("✅ 取得対象日なし（データは最新です）")
    else:
        print(f"\n📅 取得対象: {[d.strftime('%Y/%m/%d') for d in target_dates]}")

    # スクレイプ
    all_new_rows = []
    n_found_ids = 0        # 対象日で見つかったレースID総数
    n_unscraped = 0        # 未取得（＝今回スクレイプすべき）レース数
    n_scrape_ok = 0        # 実際に行を取れたレース数
    weekend_targets = [d for d in target_dates if d.weekday() in (5, 6)]
    for i, (rid, date_str) in enumerate(repair_jobs):
        n_found_ids += 1
        n_unscraped += 1
        print(f"  修復 {i+1}/{len(repair_jobs)}: {rid}")
        rows = scrape_one_race(rid, date_str)
        if rows:
            all_new_rows.extend(rows)
            n_scrape_ok += 1
        safe_sleep(2.0 * _SLEEP_SCALE, 1.5 * _SLEEP_SCALE)
    for d in target_dates:
        date_str = d.strftime('%Y%m%d')
        print(f"\n--- {d.strftime('%Y/%m/%d')} ---")
        race_ids = get_race_ids_for_date(date_str)
        print(f"  レース数: {len(race_ids)}")
        n_found_ids += len(race_ids)
        for rid in race_ids:
            if rid in existing_ids and not (refetch_from and refetch_from <= d <= refetch_to):
                print(f"  スキップ（既存）: {rid}")
                continue
            n_unscraped += 1
            print(f"  取得中: {rid}")
            rows = scrape_one_race(rid, date_str)
            if rows:
                all_new_rows.extend(rows)
                n_scrape_ok += 1
                print(f"    → {len(rows)}頭")
            safe_sleep(2.0 * _SLEEP_SCALE, 1.5 * _SLEEP_SCALE)

    print(f"\n新規データ: {len(all_new_rows)}行"
          f"（発見 {n_found_ids}R / 未取得 {n_unscraped}R / 取得成功 {n_scrape_ok}R）")
    if not all_new_rows:
        # ★2026-09-25: 従来は「対象日があって0件ならアラート」だったが、全曜日を対象に
        #   するようにしたことで『既に全部取得済み＝正常』でも毎回アラートが飛ぶようになる。
        #   異常と言えるのは次の2つだけなので、条件を絞り込む。
        #     (a) 土日を対象にしたのにレースIDが1件も見つからない → ブロック/構造変更の疑い
        #     (b) 未取得レースがあったのに1件もスクレイプできなかった → 結果ページ取得の失敗
        if weekend_targets and n_found_ids == 0:
            _dates_str = "・".join(str(d) for d in weekend_targets[:6])
            _alert_discord(
                "🛑 **週次データ取得: レースIDが0件**\n"
                f"土日を含む {len(target_dates)}日（{_dates_str}...）を見にいきましたが、"
                "レースIDを1件も取得できませんでした。\n"
                "netkeibaのブロックやページ構造変更の可能性があります。"
                "`python update_data.py --test` で確認してください。"
            )
            print("⚠️ 土日対象なのにレースID 0件。アラート送信。")
        elif n_unscraped > 0:
            _why = _fail_summary() or "不明"
            _hint = ("netkeibaがメンテナンス中・一時停止の可能性があります。復旧後に"
                     "Actions「週次データ更新」を from_date 付きで手動実行してください。"
                     if "HTTP5" in _why else
                     "ブロックやページ構造変更の可能性があります。"
                     "`python update_data.py --test` で確認してください。")
            _alert_discord(
                "🛑 **週次データ取得が0件でした**\n"
                f"未取得のレースが {n_unscraped}R あったのに、1件もスクレイプできませんでした。\n"
                f"失敗の内訳: {_why}\n" + _hint
            )
            print("⚠️ 未取得レースがあるのに0件。異常の可能性ありアラート送信。")
        else:
            print("新しいデータはありませんでした（すべて取得済み・正常）。")
        return

    df_new_raw = pd.DataFrame(all_new_rows)

    # 血統付与
    print("\n🧬 血統データを照合中...")
    # 血統が「不明」のままの馬も取り直す（旧: 一度失敗すると不明のまま固定されていた）
    unique_hids = [h for h in df_new_raw['馬ID'].unique()
                   if ped_dict.get(h, {}).get('父', '不明') in ('不明', '', None) and h != '0000000000']
    new_peds = []
    # まず馬柱ページ（race.netkeiba・1レースで全頭）から父・母・母父を読む。db.netkeiba は Actions から 403（2026-12-22）
    from src import pedigree
    fill, need = pedigree.Filler(ped_dict), set(unique_hids)
    for _ in range(2):      # 2周目は1周目で読めなかったレースだけ
        for rid in df_new_raw.loc[df_new_raw['馬ID'].isin(need), 'レースID'].astype(str).unique():
            for hid, raw in pedigree.fetch(rid).items():
                if hid in need and raw.get('父'):
                    ped_dict[hid] = {'馬ID': hid, **fill.full(raw)}
                    new_peds.append(ped_dict[hid])
                    need.discard(hid)
            safe_sleep(1.0 * _SLEEP_SCALE, 0.3 * _SLEEP_SCALE)
    print(f"  馬柱から血統: {len(unique_hids) - len(need)}/{len(unique_hids)}頭")
    unique_hids = sorted(need)
    for i, hid in enumerate(unique_hids):
        print(f"  血統取得 {i+1}/{len(unique_hids)}: {hid}")
        ped = _get_pedigree_cached(hid)
        ped_dict[hid] = ped
        new_peds.append(ped)
        safe_sleep(1.5 * _SLEEP_SCALE, 0.5 * _SLEEP_SCALE)

    for col in ['父','父系','母','母系','母父','母父系']:
        df_new_raw[col] = df_new_raw['馬ID'].map(lambda hid: ped_dict.get(hid, {}).get(col, '不明'))

    # 全体結合してから特徴量計算（前走系は全期間の時系列が必要）
    if df_existing is not None:
        df_combined = pd.concat([df_existing, df_new_raw.astype(str)], ignore_index=True)
        df_combined = df_combined.drop_duplicates(subset=['レースID','馬ID'], keep='last')
    else:
        df_combined = df_new_raw.astype(str)

    # ★修正: compute_features に渡す前に数値列を正しく変換する
    # （df_existing が dtype=str で読まれているため全列が文字列になっている）
    for _num_col in ['着順','単勝','人気','斤量','距離','上り','枠番','馬番',
                     '当日馬体重','馬体重増減','前半3F','後半3F','前半ペース値','後半ペース値']:
        if _num_col in df_combined.columns:
            df_combined[_num_col] = pd.to_numeric(df_combined[_num_col], errors='coerce')
    # 指数表記バグ修正（レースID/馬IDが "1.23e+11" 形式になるケース）
    df_combined['レースID'] = df_combined['レースID'].apply(
        lambda x: str(int(float(x))).zfill(12)
        if re.match(r'[\d.]+[Ee][+\-]?\d+', str(x)) else str(x)
    )
    df_combined['馬ID'] = df_combined['馬ID'].astype(str).str.replace(r'\.0$','',regex=True).str.zfill(10)

    print("\n⚙️  特徴量計算中...")
    df_final = compute_features(df_combined)
    df_final = df_final.sort_values(['日付','レースID','馬番'], na_position='last').reset_index(drop=True)

    # 保存
    print(f"\n💾 保存中: {len(df_final):,}行")
    df_final.to_csv(CSV_FILE, index=False, encoding='utf-8-sig')
    with zipfile.ZipFile(ZIP_FILE, 'w', zipfile.ZIP_DEFLATED) as zf:
        zf.write(CSV_FILE)
    print(f"✅ {CSV_FILE} + {ZIP_FILE} 保存完了")

    # 血統マスター更新
    if new_peds:
        print(f"\n💾 血統マスター更新: {len(new_peds)}頭追記")
        if os.path.exists(PED_CSV):
            df_ped_old = pd.read_csv(PED_CSV, dtype=str)
            df_ped_new = pd.concat([df_ped_old, pd.DataFrame(new_peds)], ignore_index=True)
            df_ped_new = df_ped_new.drop_duplicates(subset=['馬ID'], keep='last')
        else:
            df_ped_new = pd.DataFrame(new_peds)
        df_ped_new.to_csv(PED_CSV, index=False, encoding='utf-8-sig')
        print(f"✅ {PED_CSV} 更新完了")

    print("\n"+"="*60)
    print("🎉 更新完了！")
    print("="*60)


# ================================================================
# テスト用: ドライラン（実際には保存しない）
# ================================================================
def dry_run_test(date_str=None):
    """
    update_data.py --test で呼び出し。
    指定日（デフォルト: 先週の土曜日）のレースIDとレース結果を1レース分だけ取得して
    スクレイピングが正常に動くか確認する。保存は一切行わない。
    """
    if date_str is None:
        today = datetime.date.today()
        # 直近の土曜日
        sat = today - datetime.timedelta(days=(today.weekday() - 5) % 7 + 7)
        date_str = sat.strftime('%Y%m%d')

    print(f"\n{'='*60}")
    print(f"🧪 ドライランテスト: {date_str[:4]}/{date_str[4:6]}/{date_str[6:]}")
    print(f"{'='*60}")

    # Step1: レースID取得
    print("\n📋 Step1: レースID取得")
    race_ids = get_race_ids_for_date(date_str)
    if not race_ids:
        print("❌ レースIDが見つかりません（開催なし or ネットワークエラー）")
        return False
    print(f"✅ {len(race_ids)}件のレースIDを取得: {race_ids[:3]}...")

    # Step2: 1レース分の結果スクレイプ
    test_rid = race_ids[0]
    print(f"\n🐎 Step2: レース結果スクレイプ (先頭1件: {test_rid})")
    rows = scrape_one_race(test_rid, date_str)
    if not rows:
        print("❌ レース結果が取得できませんでした")
        return False
    print(f"✅ {len(rows)}頭分のデータを取得")
    print(f"   サンプル: {rows[0]['馬名']} / {rows[0]['着順']}着 / {rows[0]['タイム']}")
    print(f"   取得列数: {len(rows[0])}列")

    # Step3: 血統取得テスト（1頭だけ）
    test_hid = rows[0]['馬ID']
    print(f"\n🧬 Step3: 血統取得テスト (馬ID: {test_hid})")
    ped = get_pedigree(test_hid, retry=1)
    if ped['父'] == '不明':
        print(f"⚠️  血統取得失敗（未登録馬 or ネットワーク問題）")
    else:
        print(f"✅ 血統取得成功: 父={ped['父']} ({ped['父系']}) / 母父={ped['母父']}")

    # Step4: 特徴量計算テスト
    print(f"\n⚙️  Step4: 特徴量計算テスト")
    df_test = pd.DataFrame(rows)
    df_test['父'] = ped['父']; df_test['父系'] = ped['父系']
    df_test['母'] = ped['母']; df_test['母系'] = ped['母系']
    df_test['母父'] = ped['母父']; df_test['母父系'] = ped['母父系']
    try:
        df_feat = compute_features(df_test)
        print(f"✅ 特徴量計算成功: {len(df_feat.columns)}列")
        key_cols = ['走破タイム秒','スピード指数','着順パーセント','rank_label']
        for c in key_cols:
            val = df_feat[c].iloc[0] if c in df_feat.columns else 'なし'
            print(f"   {c}: {val}")
    except Exception as e:
        print(f"❌ 特徴量計算エラー: {e}")
        return False

    print(f"\n{'='*60}")
    print("✅ ドライランテスト完了！スクレイピング・特徴量計算とも正常です。")
    print("   本番実行: python update_data.py")
    print(f"{'='*60}\n")
    return True


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == '--test':
        date_arg = sys.argv[2] if len(sys.argv) > 2 else None
        dry_run_test(date_arg)
    else:
        main()
