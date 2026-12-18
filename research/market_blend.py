"""AIの勝率は確定オッズに情報を足すか（条件付きロジット）＋ 印ごとの回収率。

使い方:  python research/market_blend.py [walkforward.py の出力フォルダ=wf_out]
  fold_*.pkl（AI予想）と feat.pkl（着順・単勝など）と payouts.csv（複勝払戻）を突き合わせる。
  前半A（〜2025-06）で当てはめ、後半B（2025-07〜）で確かめる。

読み方: 「オッズ＋AI」の AI の重みが 0 付近で、B の対数損失が「オッズだけ」と同じなら、
        AIは市場が知らないことを何も知らない（2026-12-19 の結果は −0.03）。
        朝のオッズ（src/odds_log.py の記録）が貯まったら、単勝を朝のオッズに置き換えて同じことをする。
"""
import os, sys, glob
import numpy as np, pandas as pd
from scipy.optimize import minimize

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = (sys.argv[1] if len(sys.argv) > 1 else 'wf_out').rstrip('/') + '/'
SPLIT = '2025-07-01'

wf = pd.concat([pd.read_pickle(f) for f in sorted(glob.glob(OUT + 'fold_*.pkl'))])
wf['馬番'] = wf['馬番'].astype(int)
f = pd.read_pickle(OUT + 'feat.pkl')
f['rid'] = f['レースID'].astype(str).str.replace(r'\.0$', '', regex=True)
f['馬番'] = pd.to_numeric(f['馬番'], errors='coerce')
f = f.dropna(subset=['馬番']); f['馬番'] = f['馬番'].astype(int)
d = wf.merge(f[['rid', '馬番', '着順', '単勝']], on=['rid', '馬番'], how='left')
d['着順'] = pd.to_numeric(d['着順'], errors='coerce'); d['単勝'] = pd.to_numeric(d['単勝'], errors='coerce')
d = d.dropna(subset=['着順', '単勝'])
d['win'] = (d['着順'] == 1).astype(int); d['top3'] = (d['着順'] <= 3).astype(int)

p = pd.read_csv(os.path.join(ROOT, 'payouts.csv'), dtype={'レースID': str})
fk = (p[p['券種'] == '複勝'].groupby(['レースID', '馬番'])['払戻'].max()
      .rename('複払').reset_index().rename(columns={'レースID': 'rid'}))
d = d[d['rid'].isin(set(p['レースID']))].merge(fk, on=['rid', '馬番'], how='left')
d['複払'] = d['複払'].fillna(0)
d['単払'] = np.where(d['win'] == 1, d['単勝'] * 100, 0)
d = d[d.groupby('rid')['win'].transform('sum') == 1].copy()
inv = 1 / d['単勝']
d['市場勝率'] = inv / inv.groupby(d['rid']).transform('sum')
d['lM'] = np.log(d['市場勝率'].clip(1e-4)); d['lA'] = np.log(d['AI勝率'].clip(1e-4))
d['period'] = np.where(d['日付'] < SPLIT, 'A', 'B')
d['人気'] = d.groupby('rid')['単勝'].rank(method='min')
print(f"{d['rid'].nunique()}R  A {d[d.period == 'A'].rid.nunique()}R / B {d[d.period == 'B'].rid.nunique()}R")


def nll(w, X, y, c):
    s = X @ w
    e = np.exp(s - pd.Series(s).groupby(c).transform('max').values)
    pr = e / pd.Series(e).groupby(c).transform('sum').values
    return -np.log(pr[y == 1]).mean()


A, B = d[d.period == 'A'], d[d.period == 'B']
cA = A['rid'].astype('category').cat.codes.values; cB = B['rid'].astype('category').cat.codes.values
print('\n■ 1着の条件付きロジット（Aで当てはめ、Bの1Rあたり対数損失）')
for cols in [['lM'], ['lA'], ['lM', 'lA']]:
    r = minimize(nll, np.full(len(cols), 0.5), args=(A[cols].values, A['win'].values, cA), method='Nelder-Mead')
    print(f"  {'+'.join({'lM': 'オッズ', 'lA': 'AI'}[c] for c in cols):10s} 重み {np.round(r.x, 3)}  "
          f"B {nll(r.x, B[cols].values, B['win'].values, cB):.4f}")

print('\n■ 印ごと（A / B）')
marks = {'1番人気': d['人気'] == 1, '◎': d['AI順位'] == 1, 'AI2位': d['AI順位'] == 2,
         '6番人気以下×AI上位5': (d['人気'] >= 6) & (d['AI順位'] <= 5), '6番人気以下 全馬': d['人気'] >= 6}
for k, m in marks.items():
    s = [f"{x['top3'].mean() * 100:5.1f}% 複回{x['複払'].mean():5.1f} 単回{x['単払'].mean():5.1f}"
         for x in (d[m & (d.period == 'A')], d[m & (d.period == 'B')])]
    print(f"  {k:14s} A: {s[0]}  /  B: {s[1]}")
