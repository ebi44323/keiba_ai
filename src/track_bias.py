"""馬場の偏り（内外・前後）を勝率に反映する（2026-12-22〜・オッズは使わない）。検証は docs/track_bias_2026-12-22.md。

考え方
  同じ場・同じ芝ダの最近のレースで「力（src/jra_ai.py のレーティング）から見込まれるより走れた馬」が、
  外の馬番に多かったか・前の位置に多かったかを数え、これから走るレースの内外・前後の勝率を動かす。
  内外の偏りは約1週間、前後の偏りは約2日で忘れる（検証でいちばん当たった長さ）。
  学習外 8,146R で ◎勝率 30.4 → 31.0%。確定オッズに足しても情報が残った（内外 z=5.7・3年ともプラス）。
使う結果
  先週までの分は jra_ai の表（毎週作り直し）。それより新しい日は netkeiba の結果ページから読み、
  HF Hub の track_days.json にためて朝刊・直前予想・夕刊・アプリで使い回す。
"""
import datetime
import json
import logging
import os
import time

import numpy as np
import pandas as pd

logger = logging.getLogger('keiba_ebye')
CACHE_FILE = 'track_days.json'
COEF_F, COEF_G = 2.0, 3.9       # 学習外の予測に当てはめた重み（前後・内外）
LAM = 20.0                      # なまし（1レースの重みはおよそ1.4）
TAU_F, TAU_G = 2.0, 7.0         # 忘れる速さ（日）
KEEP_DAYS = 40
# ふだんの傾き（2022〜2023年）。ここからのずれだけを「偏り」とする
BASE_F = {0: -0.1889, 1: -0.3178}
BASE_G = {'中京0': -.1277, '中京1': .0203, '中山0': -.0783, '中山1': .024, '京都0': -.0428, '京都1': -.0707, '函館0': -.0465,
          '函館1': -.0116, '小倉0': .0791, '小倉1': -.1002, '新潟0': .0786, '新潟1': .1276, '札幌0': -.0482, '札幌1': .1595,
          '東京0': .0216, '東京1': .0709, '福島0': -.091, '福島1': .0036, '阪神0': -.1928, '阪神1': .0633}
# AI の見立てに残っていたコースの癖（前後・内外。マイナス = 前・内を上げる）。中山の芝だけ、前に行く馬と内の馬番を3年とも低く見ていた。
# 縮めた係数（ridge 30）。ほかの19コースは残した年で良くならないか、頭数が足りないので入れない。docs/nakayama_shiba_2026-12-26.md
FIXED = {'中山0': (-.26, -.22)}
SUMS = ['rid', '日付', '場', 'sf', 'R', 'a', 'b', 'c', 'e']


# ─────────────────────────── 結果 → 1レースごとの和 ───────────────────────────
def race_sums(h: pd.DataFrame) -> pd.DataFrame:
    """h: rid 日付 場 sf 馬番 頭数 c1（1角の位置 0〜1） RT（走る前の力） RTp（そのレースでの走り）。"""
    q = h[(h['sf'] < 2) & h['RT'].notna() & h['RTp'].notna()].copy()
    if q.empty:
        return pd.DataFrame(columns=SUMS)
    q['場'] = q['場'].astype(str)
    q['ry'] = (q['RTp'].astype(float) - q['RT'].astype(float)).clip(-1.5, 1.5)
    q['ry'] -= q.groupby('rid')['ry'].transform('mean')
    c0 = q['c1'].astype(float) - .5
    g0 = (q['馬番'].astype(float) - 1) / (q['頭数'].astype(float) - 1).clip(lower=1) - .5
    bg = (q['場'] + q['sf'].astype(int).astype(str)).map(BASE_G).fillna(0.0)
    q['b'], q['e'] = c0 ** 2, g0 ** 2
    q['a'] = c0 * q['ry'] - q['sf'].astype(int).map(BASE_F) * q['b']
    q['c'] = g0 * q['ry'] - bg * q['e']
    s = q.groupby(['rid', '日付', '場', 'sf'], observed=True)[['a', 'b', 'c', 'e']].sum().reset_index()
    s['R'] = s['rid'].astype(str).str[-2:].astype(int)
    return s[SUMS]


def rate_results(h: pd.DataFrame, state: dict) -> pd.DataFrame:
    """当日の結果（prep_history の形）に、走る前の力 RT とそのレースでの走り RTp を付ける（jra_ai.rate と同じ式）。"""
    from src import jra_ai as J
    h = h.copy()
    h['RT'] = h['RTp'] = np.nan
    H = state['rate']['horse']
    for _, g in h.groupby('rid'):
        s = int(g['sf'].iloc[0])
        hs = H.reindex(g['馬ID'])
        day = float((g['日付'].iloc[0] - pd.Timestamp('2022-01-01')).days)
        L = J.race_level(state['rate']['level'], s, g['ck'].iloc[0])
        r, v, _, _ = J._current(hs[['R0', 'R1', 'R2']].values.astype(float), hs[['V0', 'V1', 'V2']].values.astype(float),
                                hs['last'].values.astype(float), day, s, g['年齢'].fillna(4).values, state['rate']['dm'], L)
        m = (g['差'].clip(0, 6) / (g['距離'] / 1000)).values
        ok = np.isfinite(m)
        h.loc[g.index, 'RT'] = r
        if ok.sum() < 4:
            continue
        w = 1 / (v[ok] + J.NOISE)
        lev = (np.sum(w * (r[ok] + m[ok])) + J.ANCHOR * L) / (w.sum() + J.ANCHOR)
        h.loc[g.index, 'RTp'] = np.where(ok, lev - m, np.nan)
    return h


# ─────────────────────────── 当日の結果を読む ───────────────────────────
def _sec(t):
    try:
        p = [float(x) for x in str(t).split(':')]
        return p[0] * 60 + p[1] if len(p) == 2 else p[0]
    except (ValueError, IndexError):
        return np.nan


def _payout(soup, cls) -> dict:
    """結果ページの払戻の表から {馬番: 払戻}（単勝 Tansho・複勝 Fukusho）。"""
    import re
    tr = soup.find('tr', class_=cls)
    if tr is None:
        return {}
    r, p = tr.find('td', class_='Result'), tr.find('td', class_='Payout')
    if r is None or p is None:
        return {}
    no = re.findall(r'\d+', r.get_text(' '))
    yen = [int(x.replace(',', '')) for x in re.findall(r'([\d,]+)\s*円', p.get_text(' '))]
    return dict(zip(no, yen)) if len(no) == len(yen) else {}


def fetch_race(rid: str, date8: str, state: dict):
    """終わったレース1つを {和, 上位3頭, 払戻, 時計のずれ …} にする。結果がまだなら None。"""
    import update_data as U
    from src import jra_ai as J
    U._DB_BLOCKED = True              # 当日は race.netkeiba の結果ページだけを見る
    page = U._fetch_result_soup(rid)
    if page[0] is None:
        return None
    rows = U.scrape_one_race(rid, date8, page)
    if len(rows) < 4:
        return None
    d = pd.DataFrame(rows)
    d['走破タイム秒'] = d['タイム'].map(_sec)
    d['タイム差'] = d['走破タイム秒'] - d['走破タイム秒'].min()
    d['父'] = d['母父'] = ''
    h = J.prep_history(d.astype(object))
    if h.empty:
        return None
    h = rate_results(h, state)
    x = h.sort_values('着順')
    nm = dict(zip(d['馬ID'], d['馬名']))
    od = dict(zip(d['馬ID'], pd.to_numeric(d['単勝'], errors='coerce')))
    nk = dict(zip(d['馬ID'], pd.to_numeric(d['人気'], errors='coerce')))
    # 前日の勝ち星（src/story.py の節目）。結果ページの名前は短い形なので ID から引く
    from src.names import person
    jk, tr = ({h: person(k, str(i).split('.')[0].zfill(5), n, []) for h, i, n in zip(d['馬ID'], d[k + 'ID'], d[k])} for k in ('騎手', '調教師'))
    n = int(x['頭数'].iloc[0])
    s = race_sums(h)
    top5 = x[x['着順'] <= 5]
    k = float(x['距離'].iloc[0])
    par = (state.get('par') or {}).get((str(x['場'].iloc[0]), int(x['sf'].iloc[0]), int(k)))
    dt = None
    if par is not None and top5['秒'].notna().any():
        dt = round(float((top5['秒'] / (k / 1000)).mean() + top5['RT'].mean() - par), 2)     # 秒/1000m・マイナスが速い
    pos = lambda c: None if c != c else int(round(c * (n - 1))) + 1                           # noqa: E731
    return {'d': f'{date8[:4]}-{date8[4:6]}-{date8[6:8]}', 'v': str(x['場'].iloc[0]), 's': int(x['sf'].iloc[0]), 'R': int(str(rid)[-2:]),
            'k': int(k), 'b': str(d['馬場'].iloc[0]), 'nm': str(d['レース名'].iloc[0]), 'n': n, 'dt': dt,
            'sum': [round(float(v), 5) for v in s[['a', 'b', 'c', 'e']].iloc[0]] if len(s) else None,
            'top': [{'no': int(r['馬番']), 'w': int(r['枠番']) if r['枠番'] == r['枠番'] else 0, 'nm': str(nm.get(r['馬ID'], '')), 'f': int(r['着順']), 'j': str(jk.get(r['馬ID'], '')), 'tr': str(tr.get(r['馬ID'], '')),
                     'c1': pos(r['c1']), 'c4': pos(r['c4']), 'o': od.get(r['馬ID']), 'nk': int(nk[r['馬ID']]) if nk.get(r['馬ID']) == nk.get(r['馬ID']) else None}
                    for _, r in x.head(3).iterrows()],
            'tan': _payout(page[0], 'Tansho'), 'fuk': _payout(page[0], 'Fukusho')}


# ─────────────────────────── HF Hub のためておく場所 ───────────────────────────
_MEM = {'t': 0.0, 'races': {}, 'none': []}


def _hub():
    return os.environ.get('HF_REPO_ID', ''), os.environ.get('HF_TOKEN', '')


def load_cache(ttl: float = 600) -> dict:
    if time.time() - _MEM['t'] < ttl:
        return _MEM
    repo, tok = _hub()
    _MEM['t'] = time.time()
    try:
        from huggingface_hub import hf_hub_download
        with open(hf_hub_download(repo, CACHE_FILE, repo_type='dataset', token=tok), encoding='utf-8') as f:
            j = json.load(f)
        _MEM['races'] = {**j.get('races', {}), **_MEM['races']}
        _MEM['none'] = sorted(set(j.get('none', [])) | set(_MEM['none']))
    except Exception as e:
        logger.info(f'馬場の偏り: ためてある結果は読めない（無ければ取りに行く）: {type(e).__name__}')
    return _MEM


def save_cache() -> bool:
    repo, tok = _hub()
    if not (repo and tok):
        return False
    lim = f'{datetime.date.today() - datetime.timedelta(days=KEEP_DAYS)}'
    try:
        from huggingface_hub import HfApi
        blob = json.dumps({'races': {k: v for k, v in _MEM['races'].items() if v['d'] >= lim}, 'none': [d for d in _MEM['none'] if d >= lim]},
                          ensure_ascii=False).encode('utf-8')
        HfApi(token=tok).upload_file(path_or_fileobj=blob, path_in_repo=CACHE_FILE, repo_id=repo, repo_type='dataset',
                                     commit_message='track days')
        return True
    except Exception as e:
        logger.warning(f'馬場の偏り: 結果の保存に失敗（予想には影響なし）: {e}')
        return False


def ensure(date, state: dict, now=None, live: bool = True, max_fetch: int = 80, ttl: float = 600) -> dict:
    """表に入っていない最近の日の結果をそろえて {rid: 結果} を返す。live=False なら取りに行かない（振り返り用）。"""
    mem = load_cache(ttl)
    if not live or time.time() - mem.get('t_live', 0) < ttl:
        return mem['races']
    mem['t_live'] = time.time()
    import pytz
    from src.scraper import get_todays_races
    now = now or datetime.datetime.now(pytz.timezone('Asia/Tokyo'))
    end = min(pd.Timestamp(date), pd.Timestamp(now.date()))
    start = max(pd.Timestamp(state['data_max']) + pd.Timedelta(days=1), end - pd.Timedelta(days=9))
    got = 0
    for day in pd.date_range(start, end):
        ds = str(day.date())
        if ds in mem['none']:
            continue
        try:
            races = get_todays_races(ds.replace('-', ''))
        except Exception as e:
            logger.warning(f'馬場の偏り: {ds} の一覧を取れない: {e}')
            continue
        if not races:
            if day < end:
                mem['none'].append(ds)
            continue
        for r in races:
            # 発走から15分たっていないレースは結果が無いので見に行かない
            if r['id'] in mem['races'] or (r.get('time') and (now - r['time']).total_seconds() < 15 * 60):
                continue
            if got >= max_fetch:
                break
            got += 1
            try:
                x = fetch_race(r['id'], ds.replace('-', ''), state)
                if x:
                    mem['races'][r['id']] = x
            except Exception as e:
                logger.warning(f"馬場の偏り: {r['id']} の結果を読めない: {e}")
            time.sleep(.4)
    if got:
        logger.info(f'馬場の偏り: 結果 {got}R を取得')
        save_cache()
    return mem['races']


# ─────────────────────────── 偏りの大きさと勝率への反映 ───────────────────────────
def _table(state: dict, races: dict) -> pd.DataFrame:
    if '_bias' not in state:
        r = state['runs']
        state['_bias'] = race_sums(r[r['日付'] >= r['日付'].max() - pd.Timedelta(days=60)])
    t = state['_bias']
    known = set(t['rid'])
    add = [[k, pd.Timestamp(v['d']), v['v'], v['s'], v['R'], *v['sum']] for k, v in (races or {}).items() if v.get('sum') and k not in known]
    return pd.concat([t, pd.DataFrame(add, columns=SUMS)], ignore_index=True) if add else t


def bias_of(state: dict, races: dict, date, venue: str, sf: int, race_no: int) -> dict:
    """{F 前後（マイナス=前が有利）, G 内外（プラス=外が有利）, today 使った当日のレース数, recent 直近10日の前日までのレース数}。"""
    date = pd.Timestamp(date)
    t = _table(state, races)
    t = t[(t['場'] == venue) & (t['sf'] == sf) & (t['日付'] <= date) & (t['日付'] > date - pd.Timedelta(days=KEEP_DAYS))]
    dd = (date - t['日付']).dt.days.astype(float)
    ok = (dd > 0) | (t['R'] <= race_no - 2)
    t, dd = t[ok], dd[ok]
    wf, wg = np.exp(-dd / TAU_F), np.exp(-dd / TAU_G)
    return {'F': float((wf * t['a']).sum() / ((wf * t['b']).sum() + LAM)), 'G': float((wg * t['c']).sum() / ((wg * t['e']).sum() + LAM)),
            'today': int((dd == 0).sum()), 'recent': int(((dd > 0) & (dd <= 10)).sum())}


def shift(bias: dict, crm, uma) -> np.ndarray:
    """各馬の勝率（対数）をどれだけ動かすか。crm = 近3走の1角の位置の平均(0〜1)。"""
    pos = pd.Series(np.asarray(crm, float)).fillna(.5)
    pos = (pos - pos.mean()).values
    u = np.asarray(uma, float)
    g0 = (u - 1) / max(len(u) - 1, 1) - .5
    x = COEF_F * bias['F'] * pos + COEF_G * bias['G'] * np.nan_to_num(g0)
    return x - x.mean()


def fixed(venue: str, sf: int, crm, uma) -> np.ndarray:
    """AI がいつも低く見ているコースの癖の分（FIXED のコースだけ・それ以外は0）。勝率（対数）に足す。オッズ不使用。"""
    c = FIXED.get(f'{venue}{int(sf)}')
    u = np.asarray(uma, float)
    if c is None or len(u) < 2:
        return np.zeros(len(u))
    pos = pd.Series(np.asarray(crm, float)).fillna(.5).values
    x = c[0] * pos + c[1] * np.nan_to_num((u - 1) / (len(u) - 1) - .5)
    return x - x.mean()


def apply(p, bias: dict, crm, uma) -> np.ndarray:
    q = np.asarray(p, float) * np.exp(shift(bias, crm, uma))
    return q / q.sum()


def level(bias: dict) -> dict:
    """言葉にする。しきい値は 2024〜2026 の 9,875R の分布（約15%・5%の端）。"""
    g, f = COEF_G * bias['G'], COEF_F * bias['F']
    w = lambda x, a, b: 2 if abs(x) >= b else 1 if abs(x) >= a else 0                          # noqa: E731
    lg, lf = w(g, .25, .45), w(f, .11, .20)
    a = ['', 'やや', 'はっきり']
    return {'g': round(g, 3), 'f': round(f, 3), 'lg': lg, 'lf': lf,
            'gt': f"{a[lg]}{'外' if g > 0 else '内'}が有利" if lg else '内外は五分',
            'ft': f"{a[lf]}{'後ろ' if f > 0 else '前'}が有利" if lf else '前後はふだんどおり'}
