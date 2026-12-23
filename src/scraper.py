import requests
from bs4 import BeautifulSoup
import re
import datetime
import pytz
import logging
import pandas as pd
import numpy as np
import streamlit as st
from src.config import PLACE_DICT, get_headers, http_get

logger = logging.getLogger('keiba_ebye')

# netkeiba レース一覧の格アイコン番号 → 格（2026-10-10 の一覧で実物確認:
# サウジRC=3 / 御陵S=16 / 紫菊賞=18 / 3歳以上障害OP=5）。不明な番号は付記しない。
_GRADE_ICON = {1: 'G1', 2: 'G2', 3: 'G3', 5: 'OP', 15: 'L',
               16: '3勝クラス', 17: '2勝クラス', 18: '1勝クラス',
               10: 'JG1', 11: 'JG2', 12: 'JG3'}


def grade_from_icons(tag) -> str:
    """レース名の要素（やその中）にある格アイコンの文字。無ければ ''。"""
    try:
        for c in re.findall(r'Icon_GradeType(\d+)', str(tag or '')):
            if int(c) in _GRADE_ICON:
                return _GRADE_ICON[int(c)]
    except Exception:
        pass
    return ''


def _grade_from_icon(parent):
    """レース一覧の1行から、レース名横の格アイコンを読んで格の文字を返す（無ければ ''）。"""
    try:
        box = parent.find(class_='RaceList_ItemTitle') if parent else None
        if box is None:
            return ''
        for sp in box.find_all('span', class_=re.compile(r'Icon_GradeType\d+')):
            for c in sp.get('class', []):
                m = re.fullmatch(r'Icon_GradeType(\d+)', c)
                if m and int(m.group(1)) in _GRADE_ICON:
                    return _GRADE_ICON[int(m.group(1))]
    except Exception:
        pass
    return ''


RACE_LIST = {'ok': True}     # 直前の get_todays_races で一覧ページを読めたか。False なら0件は「開催なし」ではなく「読めなかった」


def get_todays_races(date_str=None, waits=(4, 15)):
    """その日の JRA のレース一覧。ページが読めなかった（空の400など）ときは少し待って読み直す（v2026-12-23c）。
    2026-12-23 に、開催日なのに空が返って「本日の開催なし」で朝刊が終わったことがある。"""
    import time
    for w in (*waits, None):
        races, ok = _races_once(date_str)
        RACE_LIST['ok'] = bool(races) or ok
        if RACE_LIST['ok'] or w is None:
            return races
        time.sleep(w)


def _races_once(date_str=None):
    """(レースの一覧, 一覧ページを読めたか)"""
    races, ok = [], False
    tokyo_tz = pytz.timezone('Asia/Tokyo')
    now = datetime.datetime.now(tokyo_tz)
    target_date_str = date_str if date_str else now.strftime('%Y%m%d')
    added_ids = set()
    
    urls_to_try = [
        f'https://race.netkeiba.com/top/race_list_sub.html?kaisai_date={target_date_str}',
        f'https://race.netkeiba.com/top/race_list.html?kaisai_date={target_date_str}'
    ]
    for url in urls_to_try:
        try:
            res = http_get(url, headers=get_headers(), timeout=10)
            if res.status_code == 200 and b'<' in res.content:
                ok = ok or 'race_list_sub' in url       # もう1つのページは一覧を後から読み込む作りなので、開催なしの判断に使わない
            else:
                logger.warning(f'レース一覧が読めない: HTTP {res.status_code}・{len(res.content)}バイト {url}')
            try:
                _content = res.content.decode('utf-8')
            except UnicodeDecodeError:
                _content = res.content.decode('euc-jp', errors='replace')
            soup = BeautifulSoup(_content, 'html.parser')
            
            for a_tag in soup.find_all('a', href=re.compile(r'race_id=(\d{12})')):
                r_id = re.search(r'race_id=(\d{12})', a_tag.get('href')).group(1)
                if not (1 <= int(r_id[4:6]) <= 10): continue
                if r_id in added_ids: continue
                added_ids.add(r_id)
                
                place = PLACE_DICT.get(r_id[4:6], '不明')
                r_num = int(r_id[10:12])
                
                parent = a_tag.find_parent('li') or a_tag.find_parent('dl') or a_tag.find_parent('div')
                time_span = parent.find(class_=re.compile(r'time', re.I)) if parent else None
                title_span = parent.find(class_=re.compile(r'Title', re.I)) if parent else None
                
                if time_span and title_span and time_span.text.strip():
                    try: 
                        time_str = re.search(r'\d{2}:\d{2}', time_span.text).group(0)
                        start_dt = tokyo_tz.localize(datetime.datetime.strptime(f"{target_date_str} {time_str}", "%Y%m%d %H:%M"))
                    except: start_dt = tokyo_tz.localize(datetime.datetime.strptime(f"{target_date_str} 12:00", "%Y%m%d %H:%M"))
                    title = title_span.text.strip()
                    # 一覧のレース名は「サウジRC」のような略称で格が入らない。格はレース名横の
                    # アイコン(Icon_GradeTypeN)にしか無いので、文字にしてレース名へ付記する。
                    # → 朝刊のレース格バッジ・classify_race_class のフォールバックで効く（2026-10-10）
                    _gl = _grade_from_icon(parent)
                    if _gl and _gl not in title:
                        title = f"{title}({_gl})"
                else:
                    start_dt = tokyo_tz.localize(datetime.datetime.strptime(f"{target_date_str} 12:00", "%Y%m%d %H:%M"))
                    title = f"{place} {r_num}R"
                races.append({'id': r_id, 'place': place, 'num': r_num, 'title': title, 'time': start_dt, 'sort_key': f"{r_id[4:6]}{r_num:02d}"})
        except Exception as _e:
            logger.warning(f'get_todays_races スクレイプ失敗 url={url}: {_e}')
        if races: break

    if not races:
        url = f'https://db.netkeiba.com/race/list/{target_date_str}/'
        try:
            res = http_get(url, headers=get_headers(), timeout=10)
            try:
                html_text = res.content.decode('utf-8')
            except UnicodeDecodeError:
                html_text = res.content.decode('euc-jp', errors='replace')
            soup = BeautifulSoup(html_text, 'html.parser')
            ids = set(re.findall(r'/race/(\d{12})', html_text))
            for r_id in ids:
                if not (1 <= int(r_id[4:6]) <= 10): continue
                place = PLACE_DICT.get(r_id[4:6], '不明')
                r_num = int(r_id[10:12])
                dummy_time = tokyo_tz.localize(datetime.datetime.strptime(f"{target_date_str} 12:00", "%Y%m%d %H:%M"))
                races.append({'id': r_id, 'place': place, 'num': r_num, 'title': f"{place} {r_num}R", 'time': dummy_time, 'sort_key': f"{r_id[4:6]}{r_num:02d}"})
        except Exception as _e:
            logger.warning(f'get_todays_races db.netkeiba スクレイプ失敗: {_e}')
    return sorted(races, key=lambda x: x['sort_key']), ok

def get_weekend_dates():
    """今週末（月〜日曜視点で直近の土・日）の日付を返す。
    月〜土: 当週の土日
    日曜:   当日(日)と翌週の土 ではなく → 当日(日)を「今週日曜」として当週の土日を返す
    """
    tokyo_tz = pytz.timezone('Asia/Tokyo')
    now = datetime.datetime.now(tokyo_tz)
    wd = now.weekday()  # 月=0 ... 土=5, 日=6

    if wd == 6:
        # 日曜日: 今日が日曜なので「今週の土曜(昨日)」と「今週の日曜(今日)」
        saturday = now - datetime.timedelta(days=1)
        sunday   = now
    else:
        # 月〜土: 今週の土曜・日曜
        days_to_sat = 5 - wd          # 土曜まであと何日（月なら5, 土なら0）
        saturday = now + datetime.timedelta(days=days_to_sat)
        sunday   = saturday + datetime.timedelta(days=1)

    return saturday.strftime('%Y%m%d'), sunday.strftime('%Y%m%d')

def get_payouts(race_id):
    tansho_dict, fukusho_dict = {}, {}
    urls = [f"https://race.netkeiba.com/race/result.html?race_id={race_id}", f"https://db.netkeiba.com/race/{race_id}/"]
    for url in urls:
        try:
            res = http_get(url, headers=get_headers(), timeout=10)
            try:
                _html = res.content.decode('utf-8')
            except UnicodeDecodeError:
                _html = res.content.decode('euc-jp', errors='replace')
            soup = BeautifulSoup(_html, 'html.parser')
            tables = soup.find_all('table', class_=re.compile(r'Pay_Table_01|pay_table_01'))
            if not tables: tables = soup.find_all('table', summary='払い戻し')
            for tbl in tables:
                for tr in tbl.find_all('tr'):
                    th = tr.find('th')
                    if not th: continue
                    if th.text.strip() in ['単勝', '複勝']:
                        res_td = tr.find('td', class_=re.compile(r'Result'))
                        if not res_td: res_td = tr.find_all('td')[0] if len(tr.find_all('td')) > 0 else None
                        pay_td = tr.find('td', class_=re.compile(r'Payout'))
                        if not pay_td: pay_td = tr.find_all('td')[1] if len(tr.find_all('td')) > 1 else None
                        if res_td and pay_td:
                            umbans = [re.sub(r'\D', '', s) for s in res_td.stripped_strings if re.sub(r'\D', '', s)]
                            pays = [re.sub(r'\D', '', s) for s in pay_td.stripped_strings if re.sub(r'\D', '', s)]
                            for u, p in zip(umbans, pays):
                                if u and p:
                                    if th.text.strip() == '単勝': tansho_dict[int(u)] = int(p)
                                    else: fukusho_dict[int(u)] = int(p)
            if tansho_dict: break
        except Exception as _e:
            logger.warning(f'get_payouts 失敗 url={url}: {_e}')
    return tansho_dict, fukusho_dict

def get_all_payouts(race_id):
    payouts = {'tansho': {}, 'fukusho': {}, 'umaren': {}, 'wide': {}, 'sanrenpuku': {}}
    headers = {"User-Agent": "Mozilla/5.0"}
    
    # 🌟 どんなHTMLタグも確実に「改行」に粉砕してリスト化する最強の関数
    def parse_td(td_element):
        if not td_element: return []
        html = str(td_element).replace('<br>', '\n').replace('<br/>', '\n').replace('<br />', '\n')
        html = re.sub(r'</?(div|li|ul|p|span|strong)[^>]*>', '\n', html, flags=re.I)
        lines = BeautifulSoup(html, 'html.parser').get_text().split('\n')
        return [line.strip() for line in lines if line.strip()]

    # 1. netkeiba (出馬表ページ ＆ 過去データベース 両対応)
    for url in [f"https://race.netkeiba.com/race/result.html?race_id={race_id}", f"https://db.netkeiba.com/race/{race_id}/"]:
        try:
            res = http_get(url, headers=get_headers(), timeout=10)
            html_bytes = res.content
            try:
                html_text = html_bytes.decode('utf-8')
            except UnicodeDecodeError:
                html_text = html_bytes.decode('euc-jp', errors='replace')
            soup = BeautifulSoup(html_text, 'html.parser')
            
            tables = soup.find_all('table', class_=re.compile(r'Pay_Table_01|pay_table_01', re.I))
            if not tables: tables = soup.find_all('table', summary='払い戻し')
            
            for tbl in tables:
                current_kind = None # 🌟 前の行の「券種」を記憶する変数
                
                for tr in tbl.find_all('tr'):
                    th = tr.find('th')
                    if th:
                        # 見出しがあれば券種を上書き
                        th_text = re.sub(r'\s+', '', th.text)
                        th_class = " ".join(th.get('class', [])).lower()
                        if 'tansho' in th_class or '単勝' in th_text: current_kind = '単勝'
                        elif 'fukusho' in th_class or '複勝' in th_text: current_kind = '複勝'
                        elif 'umaren' in th_class or '馬連' in th_text: current_kind = '馬連'
                        elif 'wide' in th_class or 'ワイド' in th_text: current_kind = 'ワイド'
                        elif 'sanrenpuku' in th_class or '三連複' in th_text: current_kind = '三連複'
                        else: current_kind = None

                    if not current_kind: continue
                    
                    tds = tr.find_all('td')
                    if not tds: continue
                    
                    res_td = tr.find('td', class_=re.compile(r'Result', re.I))
                    pay_td = tr.find('td', class_=re.compile(r'Payout', re.I))
                    
                    # 🌟 クラス名が無い「過去データベース版」への対応
                    if not res_td and len(tds) >= 2:
                        res_td = tds[0]
                        pay_td = tds[1]
                        
                    if not res_td or not pay_td: continue
                    
                    r_lines = parse_td(res_td)
                    p_lines = parse_td(pay_td)
                    
                    r_clean, p_clean = [], []
                    for r in r_lines:
                        nums = [int(x) for x in re.findall(r'\d+', r)]
                        if nums: r_clean.append(nums)
                        
                    for p in p_lines:
                        if '人気' in p: continue
                        val = re.sub(r'\D', '', p.replace(',', ''))
                        if val: p_clean.append(int(val))
                        
                    if not r_clean or not p_clean: continue
                    
                    if len(p_clean) > len(r_clean) and len(p_clean) % len(r_clean) == 0:
                        step = len(p_clean) // len(r_clean)
                        p_clean = p_clean[0::step]
                        
                    for nums, pay in zip(r_clean, p_clean):
                        if current_kind == '単勝' and len(nums) >= 1: payouts['tansho'][nums[0]] = pay
                        elif current_kind == '複勝' and len(nums) >= 1: payouts['fukusho'][nums[0]] = pay
                        elif current_kind == '馬連' and len(nums) >= 2: payouts['umaren'][tuple(sorted(nums[:2]))] = pay
                        elif current_kind == 'ワイド' and len(nums) >= 2: payouts['wide'][tuple(sorted(nums[:2]))] = pay
                        elif current_kind == '三連複' and len(nums) >= 3: payouts['sanrenpuku'][tuple(sorted(nums[:3]))] = pay

            if payouts['tansho'] and payouts['wide']: return payouts
        except Exception as _e:
            logger.warning(f'get_all_payouts netkeiba失敗: {_e}')

    # 2. Yahoo!競馬 (裏ルート保険版)
    try:
        yahoo_id = str(race_id)[2:]
        url_yh = f"https://sports.yahoo.co.jp/keiba/race/result/{yahoo_id}/"
        res_y = http_get(url_yh, headers=get_headers(), timeout=10)
        soup_y = BeautifulSoup(res_y.text, 'html.parser')
        
        current_kind = None # 🌟 ここでも券種を記憶
        for tr in soup_y.find_all('tr'):
            th = tr.find('th')
            if th:
                th_text = th.text.strip()
                if th_text in ['単勝', '複勝', '馬連', 'ワイド', '三連複']: current_kind = th_text
                else: current_kind = None
            
            if not current_kind: continue
            
            tds = tr.find_all('td')
            if len(tds) < 2: continue
            
            r_lines = parse_td(tds[0])
            p_lines = parse_td(tds[1])
            
            r_clean, p_clean = [], []
            for r in r_lines:
                nums = [int(x) for x in re.findall(r'\d+', r)]
                if nums: r_clean.append(nums)
                
            for p in p_lines:
                if '人気' in p: continue
                val = re.sub(r'\D', '', p.replace(',', ''))
                if val: p_clean.append(int(val))
                
            if not r_clean or not p_clean: continue
            
            if len(p_clean) > len(r_clean) and len(p_clean) % len(r_clean) == 0:
                step = len(p_clean) // len(r_clean)
                p_clean = p_clean[0::step]
                
            for nums, pay in zip(r_clean, p_clean):
                if current_kind == '単勝' and len(nums) >= 1: payouts['tansho'][nums[0]] = pay
                elif current_kind == '複勝' and len(nums) >= 1: payouts['fukusho'][nums[0]] = pay
                elif current_kind == '馬連' and len(nums) >= 2: payouts['umaren'][tuple(sorted(nums[:2]))] = pay
                elif current_kind == 'ワイド' and len(nums) >= 2: payouts['wide'][tuple(sorted(nums[:2]))] = pay
                elif current_kind == '三連複' and len(nums) >= 3: payouts['sanrenpuku'][tuple(sorted(nums[:3]))] = pay
    except Exception as _e:
        logger.warning(f'get_all_payouts Yahoo解析失敗: {_e}')

    return payouts

def get_odds_from_soup(s_soup):
    o_dict = {}
    tgt_table = s_soup.select_one('.Shutuba_Table') or s_soup.select_one('.RaceTable01') or s_soup.select_one('.race_table_01') or s_soup.select_one('#All_Result_Table')
    if not tgt_table: return o_dict
    u_idx, o_idx = -1, -1
    for i, th in enumerate(tgt_table.find_all('th')):
        c_txt = re.sub(r'\s+', '', th.text)
        if '馬番' in c_txt: u_idx = i
        if '単勝' in c_txt or 'オッズ' in c_txt or '予想' in c_txt or '人気' in c_txt: o_idx = i
        
    try:
        for tr in tgt_table.find_all('tr')[1:]:
            tds = tr.find_all('td')
            umaban = -1
            if u_idx != -1 and len(tds) > u_idx:
                u_m = re.search(r'\d+', tds[u_idx].text)
                if u_m: umaban = int(u_m.group(0))
            if umaban == -1: continue
            
            odds_val = 0.0
            if o_idx != -1 and len(tds) > o_idx:
                o_m = re.search(r'\d{1,4}\.\d+', tds[o_idx].text)
                if o_m: odds_val = float(o_m.group(0))
                        
            # 斤量誤爆を防ぐため、怪しいクラスから強引に数字を拾う処理を削除
            if odds_val > 0.0: o_dict[umaban] = odds_val
    except Exception as _e:
        logger.warning(f'get_odds_from_soup 解析エラー: {_e}')
    return o_dict

def fetch_odds_realtime(race_id: str) -> tuple[dict, dict]:
    """
    単勝オッズのみを素早く取得する軽量関数。全推論は実行しない。
    Returns:
        odds_dict:      {馬番(int): オッズ(float)}
        name_odds_dict: {馬名(str): オッズ(float)}  ※APIに馬名が含まれる場合のみ
    """
    import json as _json
    odds_dict: dict = {}
    name_odds_dict: dict = {}

    # ── netkeiba オッズAPI（プライマリ）──────────────────────────
    try:
        import time as _time
        _ts = int(_time.time())  # キャッシュバスター（CDNキャッシュ回避）
        api_url = (
            f'https://race.netkeiba.com/api/api_get_jra_odds.html'
            f'?type=1&action=init&race_id={race_id}&_={_ts}'
        )
        api_headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            "Referer": f"https://race.netkeiba.com/odds/index.html?type=b1&race_id={race_id}",
            "X-Requested-With": "XMLHttpRequest",
            "Cache-Control": "no-cache, no-store",
            "Pragma": "no-cache",
        }
        r = http_get(api_url, headers=api_headers, timeout=5, retries=1)
        api_data = _json.loads(r.text)
        if 'data' in api_data and 'odds' in api_data['data'] and '1' in api_data['data']['odds']:
            odds_raw = api_data['data']['odds']['1']
            if 'horses' in api_data.get('data', {}):
                for h in api_data['data']['horses']:
                    hname = h.get('name', '').strip()
                    hnum  = h.get('num', '')
                    if hname and hnum and str(hnum) in odds_raw:
                        name_odds_dict[hname] = float(odds_raw[str(hnum)][0])
                        odds_dict[int(hnum)]  = float(odds_raw[str(hnum)][0])
            if not odds_dict:
                for uma_num, odds_list in odds_raw.items():
                    if str(uma_num).isdigit():
                        odds_dict[int(uma_num)] = float(odds_list[0])
    except Exception as e:
        logger.warning(f'fetch_odds_realtime netkeiba失敗: {e}')

    # ── Yahoo競馬（フォールバック）──────────────────────────────
    if not odds_dict:
        try:
            r_y = http_get(
                f"https://sports.yahoo.co.jp/keiba/race/odds/tfw/{str(race_id)[2:]}/",
                headers=get_headers(), timeout=5, retries=1
            )
            soup_y = BeautifulSoup(r_y.text, 'html.parser')
            for tr in soup_y.find_all('tr'):
                tds = tr.find_all('td')
                if len(tds) >= 4:
                    u_m = re.search(r'^\s*(\d+)\s*$', tds[1].text)
                    odds_span = tr.find('span', class_='fB')
                    o_m = re.search(r'\d{1,4}\.\d+', odds_span.text) if odds_span else None
                    if u_m and o_m:
                        odds_dict[int(u_m.group(1))] = float(o_m.group(0))
        except Exception as e:
            logger.warning(f'fetch_odds_realtime Yahoo失敗: {e}')

    return odds_dict, name_odds_dict


# 騎手名の既知の表記ゆれ辞書（出馬表の短縮表記 → 正式名）
_JOCKEY_ABBR = {
    # 出馬表での短縮表記 → 正式名
    # ※ 危険な短縮（別騎手名の一部にもマッチする可能性があるもの）は入れない
    '角田和':   '角田大和',
    '石神深道':  '石神深道',   # フルネームのまま
    '石神深一':  '石神深一',
    '石川裕紀':  '石川裕紀人',  # 石川倭との混同防止（裕紀 → 裕紀人）
    '小林凌':   '小林凌大',
    '菱田裕':   '菱田裕二',
    '富田暁':   '富田暁斗',
    '木幡初':   '木幡初也',
    '木幡巧':   '木幡巧也',
    '水口優':   '水口優也',
    '亀田温':   '亀田温心',
    '団野大':   '団野大成',
    '西村淳':   '西村淳也',
    '大江':     '大江原圭',   # 大江→大江原圭
    '永島まな': '永島まなみ',
    '古川奈':   '古川奈穂',
}

# resolve_name()とは別に、出馬表の騎手名から正式名を推定するマッピング
# fetch_horse_last_race()の結果と比較するために使用
_JOCKEY_NORMALIZE_EXTRA = {
    # 短縮名 → 正式名（4文字以上の部分一致で誤爆しやすいケースを明示）
    '石川裕紀人': '石川裕紀人',
    '石川倭':    '石川倭',
}

# 国内競馬場名（海外レース判定用）
_JAPAN_VENUES = {'札幌', '函館', '福島', '新潟', '東京', '中山', '中京', '京都', '阪神', '小倉'}

_ROMAN_GRADE = (('GIII', 'G3'), ('GII', 'G2'), ('GI', 'G1'))


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_past_races(race_id: str) -> dict:
    """出馬表の「馬柱」ページ（race.netkeiba.com/race/shutuba_past.html）から全頭の前走を取る。

    ★2026-12-18 追加。fetch_horse_last_race が読んでいた db.netkeiba の馬ページは
      成績表を JavaScript で後から読み込む形に変わり、HTML に表が無くなっていた（どこから叩いても空）。
      さらに db.netkeiba は GitHub Actions の接続元を 403 で弾く。馬柱は race.netkeiba にあり、
      1レース1リクエストで全頭の近5走が取れる。
    戻り値: {馬ID(10桁): fetch_horse_last_race と同じキー ＋ '前走クラス名'(例 'アイルラン(G2)')}
      取得失敗時は {}。
    """
    out = {}
    try:
        r = http_get(f"https://race.netkeiba.com/race/shutuba_past.html?race_id={race_id}",
                     headers=get_headers(), timeout=10, retries=1)
        if r.status_code != 200:
            logger.warning(f'fetch_past_races HTTP{r.status_code} race_id={race_id}')
            return out
        try:
            html = r.content.decode('utf-8')
        except UnicodeDecodeError:
            html = r.content.decode('euc-jp', errors='replace')
        soup = BeautifulSoup(html, 'html.parser')
        table = soup.select_one('table.Shutuba_Past5_Table')
        if table is None:
            logger.warning(f'fetch_past_races: 馬柱の表なし race_id={race_id}')
            return out

        def _parse(td):
            d = {}
            d01 = td.find(class_='Data01')
            if d01 is None:
                return None
            spans = d01.find_all('span')
            head = spans[0].get_text(' ', strip=True) if spans else ''
            m = re.match(r'(\d{4})\.(\d{1,2})\.(\d{1,2})\s*(\S*)', head)
            if not m:
                return None
            d['前走日付'] = f"{m.group(1)}/{int(m.group(2)):02d}/{int(m.group(3)):02d}"
            d['_venue'] = m.group(4)
            num = d01.find(class_='Num')
            if num is not None and re.fullmatch(r'\d+', num.get_text(strip=True)):
                d['前走着順'] = int(num.get_text(strip=True))
            d05 = td.find(class_='Data05')
            ctext = d05.get_text(' ', strip=True) if d05 else ''
            mc = re.match(r'(芝|ダ|障)\D*?(\d{3,4})', ctext)
            if mc:
                d['前走芝ダート'] = {'芝': '芝', 'ダ': 'ダート', '障': '障害'}[mc.group(1)]
                d['前走距離'] = float(mc.group(2))
            d03 = td.find(class_='Data03')
            toks = d03.get_text(' ', strip=True).split() if d03 else []
            # '16頭 12番 11人 大野拓弥 55.0'
            if len(toks) >= 4 and not re.search(r'\d', toks[3]):
                d['前走騎手'] = toks[3]
            mh = re.fullmatch(r'(\d+)頭', toks[0]) if toks else None
            if mh:
                d['前走頭数'] = int(mh.group(1))   # 表示専用（🔄巻き返し候補）
            mn = re.fullmatch(r'(\d+)人', toks[2]) if len(toks) >= 3 else None
            if mn:
                d['前走人気'] = int(mn.group(1))   # 表示専用（👎前走1番人気で負け）
            d02 = td.find(class_='Data02')
            if d02 is not None:
                g = d02.find('span', class_=re.compile(r'Icon_GradeType'))
                grade = g.get_text(strip=True) if g is not None else ''
                if g is not None:
                    g.extract()
                nm = re.sub(r'\s+', '', d02.get_text(' ', strip=True))
                grade = dict(_ROMAN_GRADE).get(grade, grade)   # GIII→G3 / L / OP はそのまま
                d['前走クラス名'] = f"{nm}({grade})" if grade else nm
            return d

        for tr in table.find_all('tr'):
            info = tr.find('td', class_='Horse_Info')
            if info is None:
                continue
            ha = info.find('a', href=re.compile(r'/horse/\d+'))
            if ha is None:
                continue
            hid = re.search(r'/horse/(\d+)', ha['href']).group(1).zfill(10)
            races = [x for x in (_parse(td) for td in tr.find_all('td', class_='Past')) if x]
            if not races:
                out[hid] = {}
                continue
            res = {k: v for k, v in races[0].items() if not k.startswith('_')}
            overseas = races[0]['_venue'] not in _JAPAN_VENUES
            res['海外帰りフラグ'] = overseas
            # 表示専用（きょうの物語・src/story.py）: 馬柱の近5走のうち JRA 以外（地方・海外）の走。学習データには無い
            res['外の走'] = [[x['前走日付'], x['_venue'], x.get('前走クラス名', ''), x.get('前走着順')] for x in races if x['_venue'] not in _JAPAN_VENUES]
            res['前走場'] = races[0]['_venue']   # 表示専用（🏨滞在の人気馬・src/race_flags.py）
            if overseas:
                # 従来の fetch_horse_last_race と同じ扱い: 日付は最終走のまま、
                # 着順・コース・騎手は直近の JRA のレースで上書き
                for rr in races[1:]:
                    if rr['_venue'] in _JAPAN_VENUES:
                        for k in ('前走着順', '前走芝ダート', '前走距離', '前走騎手', '前走クラス名'):
                            if k in rr:
                                res[k] = rr[k]
                        break
            out[hid] = res
    except Exception as _e:
        logger.warning(f'fetch_past_races 失敗 race_id={race_id}: {_e}')
    return out


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_horse_last_race(horse_id: str) -> dict:
    """
    netkeibaの馬ページから「最後のレース情報」をスクレイプして返す。
    戻り値: {
        '前走日付':     '2025/03/08',  ← 海外帰りの場合は海外レースの日付（gap計算用）
        '前走距離':     1600.0,         ← 海外帰りの場合は直近国内レースの値
        '前走芝ダート': '芝',           ← 同上
        '前走騎手':     '川田将雅',     ← 同上
        '前走着順':     2,              ← 同上
        '海外帰りフラグ': True/False,   ← 最終レースが海外ならTrue（案1）
    }
    取得失敗時は空dict{}を返す。
    """
    result = {}
    try:
        url = f"https://db.netkeiba.com/horse/{horse_id}/"
        r = http_get(url, headers=get_headers(), timeout=8)
        try:
            _html = r.content.decode('utf-8')
        except UnicodeDecodeError:
            _html = r.content.decode('euc-jp', errors='replace')
        soup = BeautifulSoup(_html, 'html.parser')

        # 競走成績テーブルを探す
        table = soup.find('table', class_='race_table_01') or soup.find('table', summary='新着情報')
        if not table:
            return result

        rows = table.find_all('tr')
        # 1行目はheader、2行目が最新レース
        if len(rows) < 2:
            return result

        # ヘッダー列名取得
        headers = [th.text.strip().replace('\n','') for th in rows[0].find_all(['th','td'])]
        def gi(kws):
            for i, h in enumerate(headers):
                if any(k in h for k in kws): return i
            return -1

        date_i  = gi(['日付','年月日'])
        dist_i  = gi(['距離'])
        jock_i  = gi(['騎手'])
        rank_i  = gi(['着順','着'])
        venue_i = gi(['開催'])  # 案1: 海外レース判定用

        def _is_overseas(row_tds):
            """行が海外レースかどうかを判定（開催列に国内競馬場名がなければ海外）"""
            if venue_i == -1 or venue_i >= len(row_tds):
                return False
            venue_text = row_tds[venue_i].text.strip()
            return bool(venue_text) and not any(v in venue_text for v in _JAPAN_VENUES)

        def _parse_row(row_tds):
            """行からレース情報をパースして辞書で返す"""
            d = {}
            def g(i):
                return row_tds[i].text.strip() if i != -1 and i < len(row_tds) else ''

            date_str = g(date_i)
            if re.match(r'\d{4}/\d{1,2}/\d{1,2}', date_str):
                d['前走日付'] = date_str

            dist_text = g(dist_i)
            dist_m = re.search(r'(\d{3,4})', dist_text)
            if dist_m:
                d['前走距離'] = float(dist_m.group(1))
            if dist_text.startswith('芝') or '芝' in dist_text:
                d['前走芝ダート'] = '芝'
            elif dist_text.startswith('ダ') or 'ダ' in dist_text or 'ダート' in dist_text:
                d['前走芝ダート'] = 'ダート'
            elif dist_text.startswith('障') or '障' in dist_text:
                d['前走芝ダート'] = '障害'

            jock_td = row_tds[jock_i] if jock_i != -1 and jock_i < len(row_tds) else None
            if jock_td:
                ja = jock_td.find('a')
                d['前走騎手'] = ja.text.strip() if ja else jock_td.text.strip()

            rank_str = g(rank_i)
            if re.search(r'^\d+$', rank_str):
                d['前走着順'] = int(rank_str)

            return d

        last_row_tds = rows[1].find_all('td')
        if len(last_row_tds) < 4:
            return result

        overseas = _is_overseas(last_row_tds)
        result = _parse_row(last_row_tds)
        result['海外帰りフラグ'] = overseas

        # 案1: 海外帰りの場合、直近国内レースの実績を探して着順等を上書き
        # 前走日付（＝海外レースの日付）は gap 計算のために保持する
        if overseas:
            for row in rows[2:]:
                row_tds = row.find_all('td')
                if len(row_tds) < 4:
                    continue
                if not _is_overseas(row_tds):
                    domestic = _parse_row(row_tds)
                    # 国内実績で着順・コース系情報を上書き（スピード指数の元データに相当）
                    for key in ('前走着順', '前走芝ダート', '前走距離', '前走騎手'):
                        if key in domestic:
                            result[key] = domestic[key]
                    logger.debug(f'海外帰り馬 horse_id={horse_id}: 直近国内レース {domestic.get("前走日付","?")} を前走実績として使用')
                    break

    except Exception as _e:
        logger.warning(f'fetch_horse_last_race 失敗 horse_id={horse_id}: {_e}')
    return result


# ──────────────────────────────────────────────────────────────
# 調教データ取得（netkeiba 調教ページ / 無料）
# ──────────────────────────────────────────────────────────────
_OIKIRI_GRADE_MAP = {'S': 4.0, 'A': 3.0, 'B': 2.0, 'C': 1.0, 'D': 0.0}

@st.cache_data(ttl=3600, show_spinner=False)
def fetch_oikiri_data(race_id: str) -> dict:
    """
    netkeiba の調教ページから調教評価グレード(S/A/B/C)とコメントを取得（無料・ログイン不要）。
    データは通常レース前日13時に公開される。未公開時は {} を返す。

    Returns:
        {馬番(int): {'評価': 'A', '評価スコア': 3.0, 'コメント': '坂路で好時計…'}}
        評価スコア: S=4, A=3, B=2, C=1, D=0
        コメントはAJAX不可時は空文字列
    """
    result = {}
    try:
        url = f"https://race.netkeiba.com/race/oikiri.html?race_id={race_id}"
        headers = get_headers()
        headers['Referer'] = f'https://race.netkeiba.com/race/shutuba.html?race_id={race_id}'
        r = http_get(url, headers=headers, timeout=10)
        try:
            content = r.content.decode('utf-8')
        except UnicodeDecodeError:
            content = r.content.decode('euc-jp', errors='replace')

        soup = BeautifulSoup(content, 'html.parser')

        # ── 評価セルが最も多いテーブルを選択 ───────────────────────────
        best_table, best_score = None, 0
        for tbl in soup.find_all('table'):
            cnt = sum(1 for td in tbl.find_all(['td', 'th'])
                      if td.get_text(strip=True) in _OIKIRI_GRADE_MAP)
            if cnt > best_score:
                best_score, best_table = cnt, tbl

        if best_table is None or best_score < 2:
            logger.debug(f'fetch_oikiri_data: 評価テーブル未検出（未公開？） race_id={race_id}')
            return result

        # ── ヘッダー行で列インデックスを確定 ────────────────────────────
        uban_col = comment_col = None
        header_row = best_table.find('tr')
        if header_row:
            for i, th in enumerate(header_row.find_all(['th', 'td'])):
                txt = th.get_text(strip=True)
                if '馬番' in txt:
                    uban_col = i
                if 'コメント' in txt or '調教師' in txt and 'コメント' in txt:
                    comment_col = i

        # ── 行ごとにパース ────────────────────────────────────────────
        for row in best_table.find_all('tr'):
            tds = row.find_all('td')
            if len(tds) < 2:
                continue

            # 評価セルを探す
            grade_letter = grade_score = None
            for td in tds:
                txt = td.get_text(strip=True)
                if txt in _OIKIRI_GRADE_MAP:
                    grade_letter = txt
                    grade_score  = _OIKIRI_GRADE_MAP[txt]
                    break
            if grade_letter is None:
                continue

            # 馬番を特定（ヘッダーで確定済みなら優先、なければ先頭3列の数値から推定）
            uban = None
            if uban_col is not None and uban_col < len(tds):
                t = tds[uban_col].get_text(strip=True)
                if re.match(r'^\d{1,2}$', t) and 1 <= int(t) <= 18:
                    uban = int(t)
            if uban is None:
                nums = [int(td.get_text(strip=True)) for td in tds[:3]
                        if re.match(r'^\d{1,2}$', td.get_text(strip=True))
                        and 1 <= int(td.get_text(strip=True)) <= 18]
                uban = nums[1] if len(nums) >= 2 else (nums[0] if nums else None)

            if uban is None or not (1 <= uban <= 18):
                continue

            # コメント取得（列インデックス確定時 or 長文テキストセルを探す）
            comment = ''
            if comment_col is not None and comment_col < len(tds):
                comment = tds[comment_col].get_text(strip=True)
            else:
                # 20文字超のテキストセルをコメントとみなす
                for td in tds:
                    t = td.get_text(strip=True)
                    if len(t) >= 20 and not re.search(r'\d{1,2}:\d{2}', t):
                        comment = t
                        break

            _cr = row.find('td', class_='Training_Critic')     # 4文字ほどの短評（『好気配』など）。新馬戦の勝率に使う
            result[uban] = {'評価': grade_letter, '評価スコア': grade_score, 'コメント': comment,
                            '短評': _cr.get_text(strip=True) if _cr is not None else ''}

        if result:
            comment_cnt = sum(1 for v in result.values() if v.get('コメント'))
            logger.info(f'fetch_oikiri_data: {len(result)}頭分 (コメント{comment_cnt}件) race_id={race_id}')
        else:
            logger.debug(f'fetch_oikiri_data: パース結果なし race_id={race_id}')

    except Exception as e:
        logger.warning(f'fetch_oikiri_data 失敗 race_id={race_id}: {e}')

    return result


# 後方互換性エイリアス
def fetch_oikiri_grades(race_id: str) -> dict:
    """fetch_oikiri_data の後方互換ラッパー（評価スコアのみ返す）"""
    data = fetch_oikiri_data(race_id)
    return {uban: v['評価スコア'] for uban, v in data.items()}
