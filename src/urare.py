"""売れすぎの人気馬（v2026-12-23b・表示専用）。docs/urare_2026-12-23.md

人気馬のうち「メンバー内の比較をまとめて見ると、オッズほどは来ない」馬を見つける。
- 1段目（オッズなし）: AI の材料（力・時計・厩舎・近走などのメンバー内比較）だけから、上げ下げの点 adj を出す。
- 2段目（表示の直前）: 市場の勝率と AI の勝率を混ぜたものに adj を足し、市場の勝率の何倍になるか（倍率）を見る。
1〜3番人気で倍率が TH 以下・◎以外・新馬戦以外なら「売れすぎ」。
勝率・◎・期待値・ラベルには一切使わない（単勝オッズを使うのは2段目の表示の判定だけ）。

学習外の3年（2024〜2026・1年ずつ抜いて学習）・同じオッズの馬との比べ:
  JRA 平地 2,797頭 勝率 12.7%（16.6%）・単回60（79）・複回74（82）／南関東 2,695頭 9.6%（14.3%）・51（78）・64（78）。3年とも同じ向き。
モデルは urare_ai/（毎週は作り直さない。作り直しは research/urare_train.py）。
"""
import functools
import json
import os

import numpy as np
import pandas as pd

DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'urare_ai')
NINKI = 3                       # 何番人気までを見るか


@functools.lru_cache(maxsize=2)
def _load(key: str):
    try:
        import lightgbm as lgb
        with open(os.path.join(DIR, f'{key}.json'), encoding='utf-8') as f:
            m = json.load(f)
        return m, [lgb.Booster(model_file=os.path.join(DIR, n)) for n in m['files']]
    except Exception:
        return None


def adjust(x: pd.DataFrame, key: str):
    """1段目。x は AI の材料の表（1レース分）。→ 上げ下げの点（行順のまま）。使えなければ None。key は 'jra' か 'nankan'。"""
    m = _load(key)
    if not m or any(c not in x.columns for c in m[0]['feats']):
        return None
    if x['cn'].fillna(0).max() == 0:            # 新馬戦は効き目がはっきりしない
        return None
    X = x[m[0]['feats']].astype('float32')
    return np.mean([b.predict(X, raw_score=True) for b in m[1]], axis=0)


def ratios(odds, win, adj, key: str) -> np.ndarray:
    """2段目。市場の勝率の何倍に見直すか。オッズか adj が1頭でも欠けていれば全部 NaN。"""
    o, w, a = (pd.to_numeric(pd.Series(list(v)), errors='coerce').to_numpy(float) for v in (odds, win, adj))
    m = _load(key)
    if not m or len(o) < 2 or not (np.isfinite(o).all() and np.isfinite(w).all() and np.isfinite(a).all()) or (o < 1).any():
        return np.full(len(o), np.nan)
    mk = 1 / o
    mk = mk / mk.sum()
    z = m[0]['wm'] * np.log(mk) + m[0]['wa'] * np.log(np.clip(w, 1e-6, 1))
    b = np.exp(z - z.max())
    b = np.clip(b / b.sum(), 1e-5, .99)
    q = 1 / (1 + np.exp(-(np.log(b / (1 - b)) + a)))
    return q / q.sum() / mk


def flags(odds, win, adj, key: str) -> list:
    """売れすぎなら倍率、そうでなければ None。並びは入力のまま。◎（win が一番高い馬）には付けない。"""
    r = ratios(odds, win, adj, key)
    if not np.isfinite(r).all():
        return [None] * len(r)
    o = pd.to_numeric(pd.Series(list(odds)), errors='coerce')
    nk = o.rank(method='min').to_numpy()
    top = int(np.argmax(pd.Series(list(win)).astype(float).to_numpy()))
    th = _load(key)[0]['th']
    return [round(float(v), 2) if nk[i] <= NINKI and v <= th and i != top else None for i, v in enumerate(r)]
