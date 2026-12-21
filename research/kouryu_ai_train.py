"""交流重賞 AI（src/kouryu_ai.py）の学習と検証。
使い方:
  python research/kouryu_ai_train.py <学習データpkl> eval    # 2021〜2026 を前の年までで学習して測る（市場と比べる）
  python research/kouryu_ai_train.py <学習データpkl> final   # 全期間で学習して kouryu_ai/model.json に書く
学習データ: 交流重賞の馬柱ページを src/nankan_ai.parse_page で読んだ行に 着・単勝・複払・hid（馬ID）を足したもの。
中央のスピード指数は learning_data_perfect_tier.csv から（本番は毎週作る jra_si.csv）。"""
import os, sys, json
import numpy as np
import pandas as pd
from scipy.optimize import minimize
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.kouryu_ai import features, FEATS, jsi_median, MODEL

L2 = 2.0


def si_table():
    J = pd.read_csv('learning_data_perfect_tier.csv', usecols=['馬ID', '日付', 'スピード指数'], dtype={'馬ID': str}, low_memory=False)
    J['馬ID'] = J['馬ID'].str.zfill(10)
    J['日付'] = pd.to_datetime(J['日付'], errors='coerce')
    J = J[J['スピード指数'].notna() & J['日付'].notna()].sort_values('日付')
    out = {}
    for h, d, s in zip(J['馬ID'], J['日付'], J['スピード指数']):
        out.setdefault(h, []).append((d, float(s)))
    return out


def fill_of(F):
    return {c: (0.0 if '差' in c else float(F[c].median())) for c in FEATS}


def nll(b, M, rid, w, l2):
    s = pd.Series(M @ b)
    m = s.groupby(rid).transform('max')
    e = np.exp(s - m)
    z = e.groupby(rid).transform('sum')
    return -(np.log(e / z)[w == 1]).sum() + l2 * (b ** 2).sum()


def fit(F, d):
    fill = fill_of(F)
    F = F.fillna(pd.Series(fill))
    mu, sd = F.mean(), F.std()
    sd = sd.where(sd > 1e-6, 1.0)
    M = ((F - mu) / sd).values
    b = minimize(nll, np.zeros(M.shape[1]), args=(M, d['rid'].values, d['win'].values, L2), method='L-BFGS-B').x
    return dict(coef=dict(zip(FEATS, b)), mu=mu.to_dict(), sd=sd.to_dict(), fill=fill)


def apply(m, F, rid):
    F = F.fillna(pd.Series(m['fill']))
    z = ((F - pd.Series(m['mu'])) / pd.Series(m['sd'])) @ pd.Series(m['coef'])
    z = pd.Series(np.asarray(z, float))
    e = np.exp(z - z.groupby(rid).transform('max'))
    return (e / e.groupby(rid).transform('sum')).values


if __name__ == '__main__':
    d = pd.read_pickle(sys.argv[1])
    d = d[d['着'].notna() & d['単勝'].notna() & (d['単勝'] > 0)].sort_values(['date', 'rid', '馬番']).reset_index(drop=True)
    d['win'] = (d['着'] == 1).astype(int)
    tab = si_table()
    jsi = [jsi_median(h, t, tab) for h, t in zip(d['hid'], d['date'])]
    F = features(d, jsi)
    yr = pd.to_datetime(d['date']).dt.year.values
    if sys.argv[2] == 'eval':
        from sklearn.metrics import roc_auc_score
        q = 1 / d['単勝']
        d['pm'] = q / q.groupby(d['rid']).transform('sum')
        out = []
        for Y in range(2021, 2027):
            tr, te = yr < Y, yr == Y
            m = fit(F[tr].reset_index(drop=True), d[tr].reset_index(drop=True))
            t = d[te].copy()
            t['ai'] = apply(m, F[te].reset_index(drop=True), t['rid'].values)
            t['Y'] = Y
            out.append(t)
        r = pd.concat(out)
        ll = lambda p, g: -np.log(np.clip(p[g.win == 1], 1e-9, 1)).mean()
        for k, g in [('全体', r)] + list(r.groupby('Y')):
            ta = g.loc[g.groupby('rid').ai.idxmax()]
            tm = g.loc[g.groupby('rid').pm.idxmax()]
            print(k, g.rid.nunique(), 'AUC', round(roc_auc_score(g.win, g.ai), 3), '市場', round(roc_auc_score(g.win, g.pm), 3),
                  'LL', round(ll(g.ai, g), 3), round(ll(g.pm, g), 3), '◎勝', round(ta.win.mean() * 100, 1), '予', round(ta.ai.mean() * 100, 1),
                  '1人気勝', round(tm.win.mean() * 100, 1), '◎複回', round(ta['複払'].mean(), 1), '1人気複回', round(tm['複払'].mean(), 1))
    else:
        m = fit(F, d)
        m.update(trained=str(pd.to_datetime(d['date']).max().date()), races=int(d['rid'].nunique()), feats=FEATS)
        os.makedirs(os.path.dirname(MODEL), exist_ok=True)
        json.dump(m, open(MODEL, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
        print({k: round(v, 3) for k, v in m['coef'].items()})
        print('saved', m['trained'], m['races'])
