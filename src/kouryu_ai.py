"""交流重賞（Jpn・G）の AI（2026-12-21）。

南関東の AI を他場・交流重賞に流用すると市場にはっきり負けた（AUC 0.78・◎勝率28%）ので、交流重賞だけで作り直した。
335R（2019〜2026）は少ないので、木のモデルではなく 13 個の特徴量の条件付きロジット（レース内 softmax）。
人気・オッズは入れていない（中央の AI と同じ方針）。

特徴量（馬柱ページ1枚＋中央のスピード指数の表 jra_si.csv）:
  中央所属か / 前5走の「格（場・クラス）− 着差」の直近2走・最高（レース内で一番上との差）/ 着差・着順率の平均（レース内の差）/
  前走の格と着差 / 中央馬の直近6走のスピード指数の中央値（レース内の差）/ 前走芝（中央馬）/ 年齢・7歳以上 / 斤量（レース平均との差）/
  地方馬が前5走の交流重賞・中央OP以上で勝ち馬に何秒差まで迫ったか（v2026-12-24a。docs/kouryu_exp_2026-12-24.md）
3着内率は、1〜3着の順番を教えた別の係数（coef3）から出す（1着だけの係数から出すと地方馬の3着内を低く見すぎた）。
学習外（2021〜2026 を前の年までで学習・255R）: logloss 1.826→1.807（市場 1.558）・◎勝率 34%（1番人気 42%）。
コースの回り・小回り・輸送・厩舎・騎手・中央での実績も試したが、どれも学習外で当たりは良くならなかった（docs/kouryu_ai_2026-12-21.md）。
学習は research/kouryu_ai_train.py。モデルは kouryu_ai/model.json（係数と標準化の平均・標準偏差）。
"""
import os
import re
import json
import math

import numpy as np
import pandas as pd

from src import nankan_ai as na

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = os.path.join(ROOT, 'kouryu_ai', 'model.json')
JRA_SI = os.path.join(ROOT, 'jra_si.csv')
JRA_AFF = ('栗東', '美浦')
FEATS = ['jra', 'perf直近2_相対', 'perf最高_相対', '着差平均_相対', '着率平均_相対', 'p1_perf_相対',
         'jSI', 'jSInan', '芝前', 'age', '斤量差', 'age7', '交流差']


def grade(t, pl):
    """前走のレースの格（大きいほど強い相手）。場（中央・南関東・門別・その他）とレース名から。"""
    t = str(t or '')
    pl = pl if isinstance(pl, str) else ''
    area = 'JRA' if pl in na.JRA_PL else ('南関' if pl in na.NANKAN_PL else ('門別' if pl == '門別' else ('その他' if pl else '')))
    if re.search(r'Jpn\s*1|JpnI\b', t):
        return 9.5
    if re.search(r'Jpn\s*2|JpnII\b', t):
        return 9.0
    if re.search(r'Jpn\s*3|JpnIII\b', t):
        return 8.5
    if area == 'JRA':
        if re.search(r'G\s*1|GI\b', t):
            return 10.0
        if re.search(r'G\s*2|GII\b', t):
            return 9.5
        if re.search(r'G\s*3|GIII\b', t):
            return 9.0
        if re.search(r'OP|\(L\)|L\b|オープン', t):
            return 8.5
        if '3勝' in t or '1600万' in t:
            return 7.5
        if '2勝' in t or '1000万' in t:
            return 6.5
        if '1勝' in t or '500万' in t:
            return 5.5
        return 4.5
    base = {'南関': 0.5, '門別': 0.3, 'その他': 0.0}.get(area)
    if base is None:
        return np.nan
    if re.search(r'重賞|S[1-3]\b|[SG]I', t):
        return 6.5 + base
    if re.search(r'OP|オープン|A1', t):
        return 5.5 + base
    c = na.cls_code(t)
    if c == c:
        return 2 + c * 0.4 + base
    return 4.0 + base


def horse_ids(html: str) -> dict:
    """馬柱ページ → {馬番: 馬ID}。"""
    out = {}
    for r in re.findall(r'<tr class="HorseList.*?</tr>', html or '', re.S):
        m = re.search(r'<td class="Waku"[^>]*>(.*?)</td>', r, re.S)
        u = re.sub(r'\D', '', re.sub(r'<[^>]+>', '', m.group(1))) if m else ''
        i = re.search(r'/horse/(\w{10})', r)
        if u and i:
            out[int(u)] = i.group(1)
    return out


_SI = {}


def jra_si_table(path: str = JRA_SI) -> dict:
    """jra_si.csv（馬ID・日付・スピード指数・中央の直近の走）→ {馬ID: [(日付, SI), ...]}（古い順）。無ければ {}。"""
    if path in _SI:
        return _SI[path]
    out = {}
    try:
        t = pd.read_csv(path, dtype={'馬ID': str, '日付': str})
        t = t.sort_values('日付')
        for h, d, s in zip(t['馬ID'].str.zfill(10), pd.to_datetime(t['日付'], format='%Y%m%d'), t['スピード指数']):
            out.setdefault(h, []).append((d, float(s)))
    except Exception:
        out = {}
    _SI[path] = out
    return out


def jsi_median(hid, date, table) -> float:
    """その日より前の中央の直近6走のスピード指数の中央値（無ければ NaN）。"""
    runs = table.get(hid) if hid else None
    if not runs or date is None:
        return np.nan
    t = pd.Timestamp(date)
    v = [s for d, s in runs if d < t][-6:]
    return float(np.median(v)) if v else np.nan


def features(df: pd.DataFrame, jsi: pd.Series) -> pd.DataFrame:
    """parse_page の行（＋中央のスピード指数の中央値 jsi）→ FEATS。学習と本番で同じ関数を通す。"""
    X = na.features(df)
    df = df.reindex(columns=list(dict.fromkeys([*df.columns, *(f'p{k}_{c}' for k in range(1, 6) for c in ('名', '場'))])))      # 全馬のキャリアが浅いと列が無い
    F = pd.DataFrame(index=df.index)
    jra = df['所属'].isin(JRA_AFF).astype(float)
    F['jra'] = jra
    perf, big = [], []
    for k in range(1, 6):
        p = f'p{k}_'
        L = pd.Series([grade(a, b) for a, b in zip(df[p + '名'], df[p + '場'])], index=df.index, dtype=float)
        mg = X[p + '着差'].clip(lower=-1)
        big.append(X[p + '着差'].where(L >= 8.5))                      # 交流重賞（Jpn）・中央の OP 以上だけの着差
        perf.append(L - 0.6 * mg.clip(lower=0) + 0.3 * (-mg.clip(upper=0)))
    P = pd.concat(perf, axis=1)
    g = df['rid']
    rel = lambda s: s - s.groupby(g).transform('max')
    F['perf直近2_相対'] = rel(P.iloc[:, :2].mean(axis=1))
    F['perf最高_相対'] = rel(P.max(axis=1))
    F['着差平均_相対'] = X['着差平均_相対']
    F['着率平均_相対'] = X['着率平均_相対']
    F['p1_perf_相対'] = rel(P.iloc[:, 0])
    s = pd.Series(np.asarray(jsi, float), index=df.index)
    F['jSI'] = (s - s.groupby(g).transform('max')).fillna(0) * jra
    F['jSInan'] = (s.isna() & (jra == 1)).astype(float)
    F['芝前'] = df['p1_芝ダ'].astype(str).str.startswith('芝').astype(float).where(df['p1_日付'].notna()).fillna(0) * jra
    F['age'] = X['age'].clip(2, 9)
    F['斤量差'] = X['斤量差']
    F['age7'] = (X['age'] >= 7).astype(float)
    F['交流差'] = (3 - pd.concat(big, axis=1).min(axis=1).clip(0, 3).fillna(3)) * (1 - jra)      # 地方馬だけ。3秒以上・経験なしは 0
    return F[FEATS]


def harville_top3(p) -> np.ndarray:
    """勝率 → 3着内に入る確率（Harville）。"""
    p = np.asarray(p, float)
    n = len(p)
    out = p.copy()
    for i in range(n):
        for j in range(n):
            if j == i or p[j] >= 1:
                continue
            pij = p[j] * p[i] / (1 - p[j])                    # j が1着・i が2着
            out[i] += pij
            for k in range(n):
                if k in (i, j) or p[k] + p[j] >= 1:
                    continue
                out[i] += p[k] * p[j] / (1 - p[k]) * p[i] / (1 - p[k] - p[j])   # k 1着・j 2着・i 3着
    return np.clip(out, 0, 0.98)


_M = {}


def load(path: str = MODEL):
    if path not in _M:
        try:
            _M[path] = json.load(open(path, encoding='utf-8'))
        except Exception:
            _M[path] = None
    return _M[path]


def predict(html: str, rid: str, si_path: str = JRA_SI, model_path: str = MODEL) -> dict:
    """馬柱ページ → {馬番: (AI勝率, AI複勝率)}。取消の馬は除く。モデルが無ければ {}。"""
    m = load(model_path)
    if m is None or not html:
        return {}
    df = na.parse_page(html, rid)
    if df.empty:
        return {}
    df = df[~df['取消']].reset_index(drop=True)
    if df.empty:
        return {}
    ids = horse_ids(html)
    table = jra_si_table(si_path)
    jsi = [jsi_median(ids.get(int(b)), d, table) for b, d in zip(df['馬番'], df['date'])]
    F = features(df, jsi)
    mu, sd, b, b3 = (np.array([m[k][c] for c in FEATS], float) for k in ('mu', 'sd', 'coef', 'coef3'))
    F = (F.fillna(pd.Series(m['fill'])).values - mu) / sd
    soft = lambda z: np.exp(z - z.max()) / np.exp(z - z.max()).sum()                  # noqa: E731
    pw, q = soft(F @ b), soft(F @ b3)
    p3 = np.maximum(harville_top3(q) if len(q) <= 18 else np.minimum(q * 3, 0.98), pw)
    return {int(u): (float(w), float(t)) for u, w, t in zip(df['馬番'], pw, p3)}
