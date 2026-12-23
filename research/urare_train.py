"""売れすぎの人気馬（src/urare.py）の検証とモデル作り（2026-12-23）。

材料: data/sel/d_J.pkl・d_N.pkl（research/select/prep.py: 学習外の AI の勝率・市場・払戻）と、data/w3/tab3.pkl・data/nk4/tab.pkl（AI の材料の表）。
  python research/urare_train.py J 2026     # 2026年を抜いて学習し、当たり方を出す（J=JRA・N=南関東。年ごとに並べて走らせる）
  python research/urare_train.py J final    # 3年全部で学習して urare_ai/ に置く
"""
import json
import os
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize

S = os.environ.get('URARE_DATA', 'data/')
EXTRA = ['距離', '馬場', '年齢', '性', 'cls', '頭数', 'n365', 'cn', 'cw', 'ct3', 'dcls', 'stay', 'away', 'c1mean', 'pin', 'solo', 'nfront', 'month']
P = dict(objective='binary', learning_rate=.02, num_leaves=8, min_data_in_leaf=400, feature_fraction=.3, bagging_fraction=.7,
         bagging_freq=1, lambda_l2=50, verbose=-1, num_threads=1)
TH = {'J': .89, 'N': .83}
KEY = {'J': 'jra', 'N': 'nankan'}


def lg(p):
    p = np.clip(p, 1e-5, .99)
    return np.log(p / (1 - p))


def data(r):
    d = pd.read_pickle(f'{S}sel/d_{r}.pkl').drop(columns=['cls'], errors='ignore')
    d['n'] = d.groupby('rid')['馬番'].transform('size')
    b, k = pd.qcut(d['単勝'], 40, duplicates='drop').cat.codes, pd.cut(d['n'], [0, 10, 14, 18]).cat.codes
    d['w1'] = (d['着順'] == 1) * 1.0
    for c in ('tan', 'fk', 'w1'):
        d['e' + c] = d.groupby([b, k])[c].transform('mean')
    t = pd.read_pickle(S + ('w3/tab3.pkl' if r == 'J' else 'nk4/tab.pkl'))
    t['rid'], t['馬番'] = t['rid'].astype(str), t['馬番'].astype(int)
    F = [c for c in t if c.startswith(('z_', 'k_'))] + [c for c in EXTRA if c in t]
    F = [c for c in F if pd.api.types.is_numeric_dtype(t[c]) and not (r == 'N' and (c.endswith('_oik') or c == 'away'))]
    d = d.merge(t[['rid', '馬番'] + F], on=['rid', '馬番'], how='left').sort_values(['日付', 'rid', '馬番'], kind='stable').reset_index(drop=True)
    return d, F


def blend_weights(d):
    """市場と AI の混ぜ方（条件付きロジット）。"""
    g = d['rid'].ne(d['rid'].shift()).cumsum().values - 1
    A, B, y = np.log(d['mk'].values), np.log(d['ai'].clip(1e-6).values), d['着順'].values == 1

    def f(w):
        z = w[0] * A + w[1] * B
        m = np.full(g[-1] + 1, -np.inf)
        np.maximum.at(m, g, z)
        return -(z - m[g] - np.log(np.bincount(g, np.exp(z - m[g])))[g])[y].mean()
    return minimize(f, [1, .1], method='Nelder-Mead').x


def fit(tr, F, seeds):
    return [lgb.train(dict(P, seed=s), lgb.Dataset(tr[F].astype('float32'), tr['w1'], init_score=lg(tr['bl'])), 150) for s in range(seeds)]


if __name__ == '__main__':
    r, te = sys.argv[1], sys.argv[2]
    d, F = data(r)
    if te == 'final':
        out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'urare_ai')
        os.makedirs(out, exist_ok=True)
        wm, wa = blend_weights(d)
        files = []
        for i, m in enumerate(fit(d, F, 4)):
            files.append(f'{KEY[r]}_{i}.txt')
            m.save_model(os.path.join(out, files[-1]))
        json.dump({'feats': F, 'files': files, 'wm': round(float(wm), 4), 'wa': round(float(wa), 4), 'th': TH[r], 'races': int(d['rid'].nunique()),
                   'data': f"{d['日付'].min():%Y-%m-%d}〜{d['日付'].max():%Y-%m-%d}"}, open(os.path.join(out, f'{KEY[r]}.json'), 'w', encoding='utf-8'), ensure_ascii=False)
        print(r, wm, wa, len(F))
    else:
        ev = d[d['Y'] == int(te)].copy()
        a = np.mean([m.predict(ev[F].astype('float32'), raw_score=True) for m in fit(d[d['Y'] != int(te)], F, 4)], axis=0)
        p = 1 / (1 + np.exp(-(lg(ev['bl']) + a)))
        ev['r'] = p / p.groupby(ev['rid']).transform('sum') / ev['mk']
        x = ev[(ev.groupby('rid')['mk'].rank(ascending=False, method='min') <= 3) & (ev['r'] <= TH[r]) & (ev.groupby('rid')['cn'].transform('max') > 0)
               & (ev.groupby('rid')['ai'].rank(ascending=False, method='first') > 1)]
        print(r, te, f"{len(x)}頭 勝率 {100 * x['w1'].mean():.1f}（同じオッズ {100 * x['ew1'].mean():.1f}） 単回 {x['tan'].mean():.0f}（{x['etan'].mean():.0f}） 複回 {x['fk'].mean():.0f}（{x['efk'].mean():.0f}）")
