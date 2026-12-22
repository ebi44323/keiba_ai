"""南関東の AI v2（src/nankan_power.py）の学習と検証。
  python research/nankan2_train.py table <結果の蓄積 csv.gz> <馬柱の表 pkl（nankan_ai_data.py の出力）> <jra_ai3_state.pkl> <出力dir>
  python research/nankan2_train.py fold  <出力dir> <年> [シード 1,2,3] [new|page|all]     # その年より前だけで学習して測る
  python research/nankan2_train.py final <出力dir> [シード]                                # 全期間で学習して nankan_ai2/ へ
"""
import json, os, pickle, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import jra_ai as J, nankan_ai as N, nankan_power as NP
TH = int(os.environ.get('TH', 1))
HAS_POS = True          # 1角の位置の予想モデルも一緒に置くか（ばんえいは無し）


def add_pos_history(d):
    pp, X = pd.Series(np.nan, index=d.index), J.pos_design(d)
    cs = list(pd.date_range('2023-07-01', d['日付'].max() + pd.DateOffset(months=6), freq='6MS'))
    for a, b in zip(cs[:-1], cs[1:]):
        te = (d['日付'] >= a) & (d['日付'] < b)
        if te.any():
            pp[te] = J.fit_pos(d[d['日付'] < a], TH, 200).predict(X[te])
    return J.add_pos(d, pp)


def table(hist, page, jstate, out):
    os.makedirs(out, exist_ok=True)
    d, st = NP.build(pd.read_csv(hist, dtype={c: str for c in ('rid', '馬ID', '騎手', '調教師')}), NP.jra_power(pickle.load(open(jstate, 'rb'))))
    d = add_pos_history(d)
    p = pd.read_pickle(page)
    X = NP.page_features(p)
    X['rid'], X['馬番'] = p['rid'].astype(str).values, p['馬番'].astype(float).values
    d = d.merge(X, on=['rid', '馬番'], how='inner').sort_values(['日付', 'rid', '馬番']).reset_index(drop=True)
    print(d.shape, st['data_max'])
    d.to_pickle(os.path.join(out, 'tab.pkl'))
    pickle.dump(st, open(os.path.join(out, 'state.pkl'), 'wb'))


def feats(d, which='all'):
    pw, pg = [c for c in NP.POWER_FEATS if c in d.columns], [c for c in d.columns if c.startswith('P_')]
    return {'new': pw, 'page': pg, 'all': pw + pg, 'nopos': [c for c in pw if c not in J.POS] + pg}[which]


def fit(tr, F, seeds):
    """最後の90日で本数と尖り具合を決め、全部で学習し直す。"""
    cut = tr['日付'].max() - pd.Timedelta(days=90)
    a, b = tr[tr['日付'] <= cut], tr[tr['日付'] > cut]
    m = [J.fit_booster(a, F, 1500, b, seed=s, threads=TH) for s in seeds]
    k = J.fit_scale(J.raw_score(m, b[F]), b['rid'], b['着順'] == 1)
    return [J.fit_booster(tr, F, int(np.mean([x.best_iteration for x in m]) * 1.1), seed=s, threads=TH) for s in seeds], k


def fold(out, year, seeds, which):
    d = pd.read_pickle(os.path.join(out, 'tab.pkl'))
    F = feats(d, which)
    tr, te = d[d['日付'] < f'{year}-01-01'], d[d['日付'].dt.year == year]
    m, k = fit(tr, F, seeds)
    z = J.raw_score(m, te[F].astype('float32'))
    p = J.race_softmax(k * z, *J.groups(te['rid']))
    te[['rid', '馬番', '日付', '着順', '頭数']].assign(ai=p, z=z).to_pickle(os.path.join(out, f'oos_{which}_{year}_{len(seeds)}.pkl'))
    print(year, which, 'k %.2f LL %.4f' % (k, -np.log(p[(te['着順'] == 1).values]).mean()), flush=True)


def final(out, seeds):
    import glob
    d = pd.read_pickle(os.path.join(out, 'tab.pkl'))
    F = feats(d)
    m, k = fit(d, F, seeds)
    o = pd.concat([pd.read_pickle(f) for f in sorted(glob.glob(os.path.join(out, 'oos_all_20??_3.pkl')))])
    y = o['着順'] == 1
    c = J.fit_scale(np.log(o['ai'].values), o['rid'], y)          # 学習外では少し言いすぎるので、そのぶん（c<1）ならす
    q = J.race_softmax(c * np.log(o['ai'].values), *J.groups(o['rid']))
    from scipy.optimize import minimize
    L, n, t = np.log(q / (1 - q)), np.log(o['頭数'].values.astype(float)), (o['着順'] <= 3).values
    A = np.c_[np.ones(len(L)), L, n, L * L]
    r = minimize(lambda w: np.mean(np.logaddexp(0, A @ w) - t * (A @ w)), np.zeros(4), method='BFGS')
    os.makedirs(NP.MODEL_DIR, exist_ok=True)
    fs = []
    for i, b in enumerate(m, 1):
        fs.append(f'm{i}.txt')
        b.save_model(os.path.join(NP.MODEL_DIR, fs[-1]))
    if HAS_POS:
        J.fit_pos(d, TH, 200).save_model(os.path.join(NP.MODEL_DIR, 'pos.txt'))
    meta = dict(version=NP.VERSION, files=fs, pos='pos.txt', feats=F, k=float(k * c), place=[float(x) for x in r.x],
                trained=str(d['日付'].max().date()), races=int(d['rid'].nunique()))
    json.dump(meta, open(os.path.join(NP.MODEL_DIR, 'meta.json'), 'w', encoding='utf-8'), ensure_ascii=False)
    print('k %.3f c %.3f' % (k, c), meta['place'], meta['trained'], meta['races'], len(F))


if __name__ == '__main__':
    a = sys.argv
    if a[1] == 'table':
        table(*a[2:6])
    elif a[1] == 'fold':
        fold(a[2], int(a[3]), [int(x) for x in (a[4] if len(a) > 4 else '1,2,3').split(',')], a[5] if len(a) > 5 else 'all')
    else:
        final(a[2], [int(x) for x in (a[3] if len(a) > 3 else '1,2,3').split(',')])
