"""ばんえいの AI（2026-12-21）。

南関東の AI（src/nankan_ai.py）と同じ考え方。人気・単勝オッズ（今回・過去走とも）は入れない。
入力は「今回の条件＋前5走」。前5走は
  - 本番: 馬柱ページ（race/shutuba_past.html）から読む（parse_page）
  - 学習: 結果の表（2023〜2026 の全レース）から馬ごとに前5走を組み立てる（research/banei_ai_data.py）
どちらも同じ列（p1_日付 … p5_差）にそろえて features() を通す。
勝ち馬の「差」は2着との差（マイナス）＝馬柱の Data07 のかっこと同じ。
"""
import os
import re
import json
import warnings

import numpy as np
import pandas as pd

from src.nankan_ai import race_softmax

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(ROOT, 'banei_ai')
NPAST = 5
PAST_COLS = ('日付', '着', '頭数', '馬番', '騎手', '斤量', 'タイム', '体重', '差')
CAT_COLS = ['性', '騎手', '調教師']


def _txt(x):
    return re.sub(r'\s+', ' ', re.sub(r'<[^>]+>', ' ', str(x).replace('&nbsp;', ' '))).strip()


def tsec(s):
    """'1:52.1' / '01:52.1' / '112.1' → 秒。"""
    s = str(s).strip()
    m = re.match(r'^(\d+):(\d+(?:\.\d+)?)$', s)
    if m:
        return int(m.group(1)) * 60 + float(m.group(2))
    try:
        return float(s)
    except ValueError:
        return np.nan


def trainer_key(s):
    """'[地]大友栄人' / 'ばんえい・村上慎一' → '大友栄人' / '村上慎一'。"""
    s = re.sub(r'\[.*?\]', '', str(s or '')).strip()
    return s.split('・')[-1].strip()


def parse_page(html: str, rid: str, weights: dict = None) -> pd.DataFrame:
    """ばんえいの馬柱ページ → 1頭1行（今回の条件と p1〜p5）。weights={馬番: (体重, 増減)}（出馬表から・無くてよい）。"""
    weights = weights or {}
    m = re.search(r'class="RaceData01">(.*?)</div>', html, re.S)
    d1 = _txt(m.group(1)) if m else ''
    m = re.search(r'水分量\s*[:：]\s*([\d.]+)', d1)
    water = float(m.group(1)) if m else np.nan
    date = pd.Timestamp(f'{rid[:4]}-{rid[6:8]}-{rid[8:10]}')
    rows = []
    for row in re.findall(r'<tr class="HorseList.*?</tr>', html, re.S):
        tds = re.findall(r'<td class="([^"]*)"[^>]*>(.*?)</td>', row, re.S)
        um = None
        for c, v in tds:
            if c == 'Waku':
                t = re.sub(r'\D', '', _txt(v))
                um = int(t) if t else None
        if not um:
            continue
        r = dict(rid=rid, date=date, R=int(rid[10:12]), 水分=water, 馬番=um,
                 取消=bool(re.search(r'Cancel|取消|除外', row)))
        info = next((v for c, v in tds if c == 'Horse_Info'), '')
        m = re.search(r'class="Horse05">([^<]*)<', re.sub(r'<!--.*?-->', '', info, flags=re.S))
        r['調教師'] = trainer_key(_txt(m.group(1))) if m else ''
        jk = re.sub(r'<!--.*?-->', '', next((v for c, v in tds if c == 'Jockey'), ''), flags=re.S)
        m = re.search(r'class="Barei">\s*([^<\s]+)', jk)
        r['性齢'] = m.group(1) if m else ''
        m = re.search(r'</span>\s*([^<]+?)\s*<br', jk)
        r['騎手'] = m.group(1).strip() if m else ''
        m = re.search(r'<span>\s*([\d.]+)\s*</span>', jk)
        r['斤量'] = float(m.group(1)) if m else np.nan
        w = weights.get(um)
        r['体重'], r['増減'] = (w if w else (np.nan, np.nan))
        k = 0
        for c, v in tds:
            if not c.startswith('Past'):
                continue
            k += 1
            if k > NPAST:
                break
            p = f'p{k}_'
            m = re.search(r'class="Data01">\s*<span>([\d.]+)', v)
            if not m:
                continue
            r[p + '日付'] = m.group(1)
            m = re.search(r'<span class="Num">([^<]*)</span>', v)
            t = re.sub(r'\D', '', m.group(1)) if m else ''
            r[p + '着'] = float(t) if t else np.nan
            m = re.search(r'class="Data05">\s*\d+\s+([\d:.]+)', v)
            r[p + 'タイム'] = tsec(m.group(1)) if m else np.nan
            m = re.search(r'class="Data03">(.*?)</div>', v, re.S)
            d3 = _txt(m.group(1)) if m else ''
            m = re.search(r'(\d+)頭', d3)
            r[p + '頭数'] = float(m.group(1)) if m else np.nan
            m = re.search(r'(\d+)番', d3)
            r[p + '馬番'] = float(m.group(1)) if m else np.nan
            m = re.search(r'人\s+(\S+)\s+([\d.]+)\s*$', d3)
            r[p + '騎手'] = m.group(1) if m else ''
            r[p + '斤量'] = float(m.group(2)) if m else np.nan
            m = re.search(r'class="Data06">\s*(\d+)', v)
            r[p + '体重'] = float(m.group(1)) if m else np.nan
            m = re.search(r'class="Data07">.*?\(([+-]?[\d.]+)\)', v, re.S)
            r[p + '差'] = float(m.group(1)) if m else np.nan
            if np.isnan(r[p + '着']):     # 競走中止・除外は差もタイムも無しにそろえる（学習の表と同じ）
                r[p + '差'] = r[p + 'タイム'] = np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def features(df: pd.DataFrame) -> pd.DataFrame:
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', pd.errors.PerformanceWarning)
        return _features(df).copy()


def _features(df):
    d = df.copy()
    for k in range(1, NPAST + 1):
        for c in PAST_COLS:
            if f'p{k}_{c}' not in d:
                d[f'p{k}_{c}'] = np.nan
    X = pd.DataFrame(index=d.index)
    date = pd.to_datetime(d['date'])
    rid = d['rid']
    n = d.groupby('rid')['馬番'].transform('size').astype(float)
    X['n'] = n
    X['R'] = d['R'].astype(float)
    X['水分'] = d['水分'].astype(float)
    X['month'] = date.dt.month.astype(float)
    X['馬番'] = d['馬番'].astype(float)
    X['age'] = pd.to_numeric(d['性齢'].astype(str).str.extract(r'(\d+)')[0], errors='coerce')
    X['斤量'] = d['斤量'].astype(float)
    X['斤量平均'] = X.groupby(rid)['斤量'].transform('mean')
    X['斤量差'] = X['斤量'] - X['斤量平均']
    X['体重'] = d['体重'].astype(float)
    X['増減'] = d['増減'].astype(float)
    X['負担率'] = X['斤量'] / X['体重']
    pos = {}
    for k in range(1, NPAST + 1):
        p = f'p{k}_'
        pd_ = pd.to_datetime(d[p + '日付'], format='%Y.%m.%d', errors='coerce')
        rk = pd.to_numeric(d[p + '着'], errors='coerce')
        nn = pd.to_numeric(d[p + '頭数'], errors='coerce')
        X[p + '着'] = rk
        X[p + '着率'] = (rk - 1) / (nn - 1).clip(lower=1)
        X[p + '差'] = pd.to_numeric(d[p + '差'], errors='coerce').clip(-30, 90)
        X[p + 'タイム'] = pd.to_numeric(d[p + 'タイム'], errors='coerce')
        X[p + '斤量差'] = X['斤量'] - pd.to_numeric(d[p + '斤量'], errors='coerce')
        X[p + '体重'] = pd.to_numeric(d[p + '体重'], errors='coerce')
        prev = date if k == 1 else pos[k - 1]
        X[p + '間隔'] = (prev - pd_).dt.days.astype(float)
        pos[k] = pd_
    M = pd.concat([X[f'p{k}_差'] for k in range(1, NPAST + 1)], axis=1)
    X['差平均'] = M.mean(axis=1)
    X['差最小'] = M.min(axis=1)
    X['差中央'] = M.median(axis=1)
    X['着率平均'] = pd.concat([X[f'p{k}_着率'] for k in range(1, NPAST + 1)], axis=1).mean(axis=1)
    X['3着内数'] = sum((X[f'p{k}_着'] <= 3).astype(float) for k in range(1, NPAST + 1))
    X['1着数'] = sum((X[f'p{k}_着'] == 1).astype(float) for k in range(1, NPAST + 1))
    X['走数'] = sum(pos[k].notna().astype(float) for k in range(1, NPAST + 1))
    X['斤量最大差'] = X['斤量'] - pd.concat([pd.to_numeric(d[f'p{k}_斤量'], errors='coerce') for k in range(1, NPAST + 1)], axis=1).max(axis=1)
    X['体重前走差'] = X['体重'] - X['p1_体重']
    j0 = d['騎手'].astype(str).str[:3]
    j1 = d['p1_騎手'].astype(str).str[:3]
    X['乗替'] = (j0 != j1).astype(float).where(d['p1_騎手'].astype(str).str.len() > 0)
    for c in ('差平均', '差最小', '着率平均', 'p1_差', 'p1_着率', '斤量'):
        g = X.groupby(rid)[c]
        X[c + '_相対'] = X[c] - g.transform('mean')
        X[c + '_順'] = g.rank(pct=True)
    X['性'] = d['性齢'].astype(str).str[:1]
    X['騎手'] = d['騎手'].astype(str).str[:3]
    X['調教師'] = d['調教師'].map(trainer_key)
    return X


def to_cat(X, cats):
    X = X.copy()
    for c in CAT_COLS:
        X[c] = pd.Categorical(X[c].astype(str), categories=cats[c])
    return X


_M = {}


def load():
    if 'm' in _M:
        return _M['m']
    try:
        import lightgbm as lgb
        meta = json.load(open(os.path.join(MODEL_DIR, 'meta.json'), encoding='utf-8'))
        mw = lgb.Booster(model_file=os.path.join(MODEL_DIR, 'win.txt'))
        m3 = lgb.Booster(model_file=os.path.join(MODEL_DIR, 'top3.txt'))
        _M['m'] = (meta, mw, m3)
    except Exception:
        _M['m'] = None
    return _M['m']


def predict(html: str, rid: str, weights: dict = None) -> dict:
    """馬柱ページ → {馬番: (AI勝率, AI複勝率)}。モデルが無ければ {}。"""
    m = load()
    if m is None or not html:
        return {}
    meta, mw, m3 = m
    df = parse_page(html, rid, weights)
    if df.empty:
        return {}
    df = df[~df['取消']].reset_index(drop=True)
    if df.empty:
        return {}
    X = to_cat(features(df), meta['cats'])[meta['feats']]
    pw = race_softmax(mw.predict(X, raw_score=True), df['rid'], meta['a_win'])
    p3 = 1 / (1 + np.exp(-m3.predict(X, raw_score=True)))
    k = max(min(3, len(df)), 1)
    p3 = np.clip(p3 * k / max(p3.sum(), 1e-9), 0, 0.98)
    p3 = np.maximum(p3, pw)
    return {int(b): (float(w), float(t)) for b, w, t in zip(df['馬番'], pw, p3)}
