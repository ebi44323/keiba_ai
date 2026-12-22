"""地方全場の AI（src/chihou_power.py）の学習。
  python research/chihou_train.py table <全場の結果 csv.gz> <南関東の結果 csv.gz> <jra_ai3_state.pkl> <馬柱の特徴量 pkl> <出力dir>
      馬柱の特徴量 = nankan_ai.parse_page → nankan_power.page_features に rid・馬番 を付けたもの（全場＋南関東）
  python research/chihou_train.py final <出力dir> <学習外の予想 pkl> [シード 1,2,3] [期間ごとの k 1.01,1.08,…]   # chihou_ai/ へ
      学習外の予想（rid 馬番 日付 着順 頭数 ai）は、期間を区切ってそれより前だけで学習したもの。勝率のならしと3着内率の式に使う
      尖り具合 k は最後の30日だけだとぶれるので、学習外を作ったときの k と平均する
"""
import json, os, pickle, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import chihou_power as CP, jra_ai as J, nankan_power as NP
TH = int(os.environ.get('TH', 1))
STR = {c: str for c in ('rid', '馬ID', '騎手', '調教師')}


def table(hist, nankan, jstate, page, out):
    os.makedirs(out, exist_ok=True)
    jr = NP.jra_power(pickle.load(open(jstate, 'rb')))
    d, st = CP.build(pd.read_csv(hist, dtype=STR), pd.read_csv(nankan, dtype=STR), jr)
    print(st['offsets'], st['data_max'])
    d = d.merge(pd.read_pickle(page), on=['rid', '馬番'], how='inner').sort_values(['日付', 'rid', '馬番']).reset_index(drop=True)
    print(d.shape, d['rid'].nunique())
    d.to_pickle(os.path.join(out, 'tab.pkl'))
    pickle.dump(st, open(os.path.join(out, CP.STATE_FILE), 'wb'))


def feats(d):
    """1角の位置の予想は、全場だと1年分しか無くて学習外で確かめられていないので入れない（隊列図にだけ使う）。"""
    return [c for c in NP.POWER_FEATS if c in d.columns and c not in J.POS] + [c for c in d.columns if c.startswith('P_')]


def final(out, oos, seeds, ks=()):
    d = pd.read_pickle(os.path.join(out, 'tab.pkl'))
    F = feats(d)
    cut = d['日付'].max() - pd.Timedelta(days=30)
    a, b = d[d['日付'] <= cut], d[d['日付'] > cut]
    q = J.fit_booster(a, F, 1500, b, seed=seeds[0], threads=TH)
    k, n = J.fit_scale(J.raw_score([q], b[F]), b['rid'], b['着順'] == 1), int(q.best_iteration * 1.1) + 5
    k = float(np.mean([k, *ks]))
    print('k %.3f 本数 %d' % (k, n), flush=True)
    os.makedirs(CP.MODEL_DIR, exist_ok=True)
    fs = []
    for s in seeds:
        fs.append(f'm{s}.txt')
        J.fit_booster(d, F, n, seed=s, threads=TH).save_model(os.path.join(CP.MODEL_DIR, fs[-1]))
        print(fs[-1], flush=True)
    J.fit_pos(d, TH, 200).save_model(os.path.join(CP.MODEL_DIR, 'pos.txt'))
    o = pd.read_pickle(oos)
    y = o['着順'] == 1
    c = J.fit_scale(np.log(o['ai'].values), o['rid'], y)
    p = J.race_softmax(c * np.log(o['ai'].values), *J.groups(o['rid']))
    from scipy.optimize import minimize
    L, m, t = np.log(p / (1 - p)), np.log(o['頭数'].values.astype(float)), (o['着順'] <= 3).values
    A = np.c_[np.ones(len(L)), L, m, L * L]
    r = minimize(lambda w: np.mean(np.logaddexp(0, A @ w) - t * (A @ w)), np.zeros(4), method='BFGS')
    meta = dict(version=CP.VERSION, files=fs, pos='pos.txt', feats=F, k=float(k * c), place=[float(x) for x in r.x],
                trained=str(d['日付'].max().date()), races=int(d['rid'].nunique()))
    json.dump(meta, open(os.path.join(CP.MODEL_DIR, 'meta.json'), 'w', encoding='utf-8'), ensure_ascii=False)
    print('c %.3f' % c, meta['place'], meta['trained'], meta['races'], len(F))


if __name__ == '__main__':
    a = sys.argv
    if a[1] == 'table':
        table(*a[2:7])
    else:
        final(a[2], a[3], [int(x) for x in (a[4] if len(a) > 4 else '1,2,3').split(',')], [float(x) for x in a[5].split(',')] if len(a) > 5 else ())
