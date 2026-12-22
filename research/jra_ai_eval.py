"""JRA の予想AI（src/jra_ai.py）のウォークフォワード検証。

使い方: python research/jra_ai_eval.py build <作業フォルダ>
        python research/jra_ai_eval.py fold  <作業フォルダ> <型> <折り番号...>   （型: flat / jump）
"""
import os, sys, time, zipfile
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from src import jra_ai as J
CUTS = ['2024-01-01', '2024-07-01', '2025-01-01', '2025-07-01', '2026-01-01', '2026-07-01', '2027-01-01']


def load_oik():
    o = pd.read_csv(os.path.join(ROOT, 'oikiri_grades.csv'), dtype={'レースID': str}).rename(columns={'レースID': 'rid'})
    o['oik'] = o['調教評価'].map(J.OIK); o['馬番'] = pd.to_numeric(o['馬番'])
    return o


def load_zip():
    with zipfile.ZipFile(os.path.join(ROOT, 'learning_data_perfect_tier.zip')) as z:
        return pd.read_csv(z.open([n for n in z.namelist() if n.endswith('.csv')][0]), dtype=str)


if __name__ == '__main__':
    mode, W = sys.argv[1], sys.argv[2]
    if mode == 'build':
        t = time.time(); df = load_zip(); h = J.attach_events(J.prep_history(df), ROOT + '/jra_events.csv')
        h.to_pickle(W + '/hist.pkl'); print('prep', h.shape, round(time.time() - t))
        d, st = J.build(h, load_oik()); d = J.pos_history(d)
        k = df[['レースID', '馬番', '単勝']].rename(columns={'レースID': 'rid'}); k['馬番'] = pd.to_numeric(k['馬番']); k['単勝'] = pd.to_numeric(k['単勝'], errors='coerce')
        d = d.merge(k.drop_duplicates(['rid', '馬番']), on=['rid', '馬番'], how='left')
        p = pd.read_csv(ROOT + '/payouts.csv', dtype={'レースID': str}); p = p[p['券種'] == '複勝'].groupby(['レースID', '馬番'])['払戻'].max().rename('fp').reset_index().rename(columns={'レースID': 'rid'})
        d = d.merge(p, on=['rid', '馬番'], how='left'); d['fp'] = d['fp'].fillna(0)
        d.to_pickle(W + '/tab.pkl'); pd.to_pickle(st, W + '/state.pkl'); print('build', d.shape, round(time.time() - t), 's', os.path.getsize(W + '/state.pkl') / 1e6, 'MB')
    else:
        kind = sys.argv[3]; d = pd.read_pickle(W + '/tab.pkl'); d = d[d['sf'] == 2] if kind == 'jump' else d[d['sf'] < 2]
        for i in map(int, sys.argv[4:]):
            t = time.time(); a, b = pd.Timestamp(CUTS[i]), pd.Timestamp(CUTS[i + 1]); c0 = a - pd.Timedelta(days=60)
            tr, va, te = d[d['日付'] < c0], d[(d['日付'] >= c0) & (d['日付'] < a)], d[(d['日付'] >= a) & (d['日付'] < b)].copy()
            M = [J.fit_booster(tr, J.FEATS, 1500, va, seed=q, threads=int(os.environ.get('TH', 2))) for q in J.SEEDS]
            z = J.raw_score(M, va[J.FEATS].astype('float32')); k = J.fit_scale(z, va['rid'], va['着順'] == 1)
            s, n = J.groups(te['rid']); te['ai'] = J.race_softmax(k * J.raw_score(M, te[J.FEATS].astype('float32')), s, n)
            te[['rid', '馬番', '日付', '着順', '単勝', 'fp', '頭数', 'cls', 'ai']].to_pickle(f'{W}/oos_{kind}_{i}.pkl')
            y = te['着順'] == 1; print(kind, CUTS[i], 'LL %.4f' % -np.log(te.ai[y]).mean(), 'it', M[0].best_iteration, 'k %.2f' % k, round(time.time() - t), 's', flush=True)
