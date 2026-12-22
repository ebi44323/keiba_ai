"""地方全場の AI（2026-12-22〜）: 南関東の AI v2（src/nankan_power.py）と同じ材料を、ばんえいを除く地方14場を1つの物差しにそろえて作る。

場によって「C2」の強さが違うので、そのままでは他場から来た馬と比べられない。
  1. 場のまとまり（GROUP）ごとに、勝ち時計から区分（C3〜A1・重賞・2歳3歳は賞金の段階）の水準を出す
  2. まとまりどうしの差は、場を移った馬が「移る前の力から見た見込み」よりどれだけ走った／走らなかったかで決める
こうして1つにした力・時計・騎手や厩舎の近況を、馬柱の項目と合わせて学習する。単勝オッズ・人気は使わない（ユーザー方針）。

本番: 毎朝 build_local_state.py が前日までの結果を足して表（chihou_state.pkl）を作り直し、HF Hub に置く。
モデルは chihou_ai/（作り直しは research/chihou_train.py）。検証は docs/chihou_ai_2026-12-22.md。
"""
import os

import numpy as np
import pandas as pd

from src import nankan_ai as N
from src import nankan_power as NP

VERSION = 1
HIST_FILE = 'chihou_hist.csv.gz'      # HF Hub。南関東以外の結果の蓄積（南関東は nankan_hist.csv.gz）
STATE_FILE = 'chihou_state.pkl'
MODEL_DIR = os.path.join(N.ROOT, 'chihou_ai')
GROUP = {'42': 0, '43': 0, '44': 0, '45': 0, '30': 1, '36': 2, '35': 2, '46': 3, '47': 4, '48': 4, '50': 5, '51': 5, '54': 6, '55': 7}
GROUP_NAME = {0: '南関東', 1: '門別', 2: '岩手', 3: '金沢', 4: '東海', 5: '兵庫', 6: '高知', 7: '佐賀'}
SINCE = '20240701'                    # 南関東の蓄積はここから使う（全場は 2025-12-22 から）


def prep(hist: pd.DataFrame) -> pd.DataFrame:
    h = NP.prep(hist)
    h = h[h['場'].isin(GROUP)].reset_index(drop=True)
    h['g'] = h['場'].map(GROUP)
    h['ck'] = h['g'] * 1000 + h['ck']
    return h


def levels(h: pd.DataFrame) -> dict:
    """まとまりごとの区分の水準。まとまりの中の平均（出走数の重みつき）を 0 にそろえる。"""
    lv = {}
    for g, q in h.groupby('g'):
        q = q.assign(ck=q['ck'] % 1000)
        ks = q.loc[(q['着順'] == 1) & q['秒'].notna(), 'ck'].value_counts()
        if not len(ks):
            continue
        if 2 not in ks.index:                                  # 基準の C2 が無い場は、いちばん多い区分を仮の基準にする
            b = ks.index[0]
            x = NP.class_level(q.assign(ck=q['ck'].replace(b, 2)))
            x[b] = x.pop(2)
        else:
            x = NP.class_level(q)
        m = np.average([x[k] for k in ks.index], weights=ks.values)
        lv.update({g * 1000 + k: v - m for k, v in x.items()})
    return lv


def offsets(h: pd.DataFrame, lv: dict, jr: dict, iters: int = 6) -> np.ndarray:
    """まとまりどうしの差（南関東=0・秒/1000m）。120日以内に場を移った馬（移る前に3走以上）で解く。"""
    n = len(GROUP_NAME)
    o = np.zeros(n)
    for _ in range(iters):
        L = {k: v + o[k // 1000] for k, v in lv.items()}
        x = h[['馬ID', '日付', 'rid', 'g']].copy()
        x['RT'], _v, x['RTp'], _i, _j, _r = NP.rate(h, L, jr)
        x = x.sort_values(['馬ID', '日付', 'rid'], kind='stable')
        q = x.groupby('馬ID')
        pg, gap = q['g'].shift(), (x['日付'] - q['日付'].shift()).dt.days
        m = pg.notna() & (pg != x['g']) & (gap < 120) & x['RTp'].notna() & (q.cumcount() >= 3)
        r, a, b = (x['RTp'] - x['RT']).clip(-2, 2)[m].values, pg[m].astype(int).values, x.loc[m, 'g'].values
        A = np.zeros((len(r) + n, n + 1))
        A[np.arange(len(r)), b] = 1
        A[np.arange(len(r)), a] -= 1
        A[:len(r), n] = 1
        A[len(r):, :n] = np.eye(n) * 2
        o -= np.linalg.lstsq(A, np.r_[r, np.zeros(n)], rcond=None)[0][:n] * 1.3
        o -= o[0]
    return o


def scale(h: pd.DataFrame, jr: dict) -> tuple:
    """→ ({区分: 全場共通の水準}, まとまりどうしの差)"""
    lv = levels(h)
    o = offsets(h, lv, jr)
    return {int(k): float(v + o[int(k) // 1000]) for k, v in lv.items()}, o


def build(hist: pd.DataFrame, nankan: pd.DataFrame, jr: dict, level=None):
    """→ (学習用の表, 本番用の表)。level を渡さなければこの結果から作る。"""
    day = nankan['rid'].astype(str)
    h = prep(pd.concat([nankan[day.str[:4] + day.str[6:10] >= SINCE], hist], ignore_index=True))
    o = None
    if level is None:
        level, o = scale(h, jr)
    d, st = NP.build(pd.concat([nankan, hist], ignore_index=True)[['調教師', '調教師名']], jr, h=h, level=level)
    st.update(version=VERSION, groups=GROUP, offsets=None if o is None else {GROUP_NAME[i]: round(float(v), 2) for i, v in enumerate(o)})
    return d, st


_M = {}


def load_model():
    if 'm' not in _M:
        _M['m'] = NP.read_model(MODEL_DIR, VERSION)
    return _M['m']


def load_state():
    if 's' not in _M:
        _M['s'] = NP.read_state(STATE_FILE, VERSION, '地方全場')
    return _M['s']


def predict(horses: list, past_html: str, rid: str, state=None, model=None) -> dict:
    """src/nankan_power.predict と同じ形。使えなければ {}。"""
    model, state = model or load_model(), state or load_state()
    if not model or not state or rid[4:6] not in GROUP:
        return {}
    return NP.predict(horses, past_html, rid, state=state, model=model)
