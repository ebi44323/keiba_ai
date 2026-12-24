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
from src.kouryu_ai import features, FEATS, jsi_median, harville_top3, MODEL

L2 = 2.0


def si_table():
    f = 'learning_data_perfect_tier'
    J = pd.read_csv(f + ('.csv' if os.path.exists(f + '.csv') else '.zip'), usecols=['馬ID', '日付', 'スピード指数'], dtype={'馬ID': str}, low_memory=False)
    J['馬ID'] = J['馬ID'].str.zfill(10)
    J['日付'] = pd.to_datetime(J['日付'], errors='coerce')
    J = J[J['スピード指数'].notna() & J['日付'].notna()].sort_values('日付')
    out = {}
    for h, d, s in zip(J['馬ID'], J['日付'], J['スピード指数']):
        out.setdefault(h, []).append((d, float(s)))
    return out


def fill_of(F):
    return {c: (0.0 if '差' in c else float(F[c].median())) for c in FEATS}


def stages(rid, rk, top):
    """レースごとに 1着→2着→3着 の順で「残っている馬の中から選ばれた馬」を並べる。→ (候補の行番号, 使う印, 選ばれた行)"""
    left, won = [], []
    for ix in pd.Series(range(len(rid))).groupby(np.asarray(rid), sort=False):
        c = list(ix[1])
        for k in range(1, top + 1):
            w = [i for i in c if rk[i] == k][:1]
            if w:
                left.append(list(c))
                won.append(w[0])
                c.remove(w[0])
    n = max(map(len, left))
    idx = np.array([c + [0] * (n - len(c)) for c in left])
    return idx, np.array([[1] * len(c) + [0] * (n - len(c)) for c in left], bool), np.array(won)


def nll(b, M, st, l2):
    idx, ok, won = st
    s = M @ b
    z = np.where(ok, s[idx], -np.inf)
    m = z.max(1)
    e = np.where(ok, np.exp(z - m[:, None]), 0.0)
    p = e / e.sum(1, keepdims=True)
    g = np.einsum('ij,ijk->k', p, M[idx]) - M[won].sum(0)
    return -(s[won] - m - np.log(e.sum(1))).sum() + l2 * (b ** 2).sum(), g + 2 * l2 * b


def fit(F, d):
    """coef = 1着だけで学習（勝率用）・coef3 = 1〜3着の順番で学習（3着内率用）。"""
    fill = fill_of(F)
    F = F.fillna(pd.Series(fill))
    mu, sd = F.mean(), F.std()
    sd = sd.where(sd > 1e-6, 1.0)
    M = ((F - mu) / sd).values
    b = {k: minimize(nll, np.zeros(M.shape[1]), args=(M, stages(d['rid'].values, d['着'].values, n), L2), jac=True, method='L-BFGS-B').x
         for k, n in (('coef', 1), ('coef3', 3))}
    return dict(mu=mu.to_dict(), sd=sd.to_dict(), fill=fill, **{k: dict(zip(FEATS, v)) for k, v in b.items()})


def apply(m, F, rid, key='coef'):
    F = F.fillna(pd.Series(m['fill']))
    z = ((F - pd.Series(m['mu'])) / pd.Series(m['sd'])) @ pd.Series(m[key])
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
            t['q3'] = apply(m, F[te].reset_index(drop=True), t['rid'].values, 'coef3')
            t['t3'] = t.groupby('rid')['q3'].transform(lambda p: harville_top3(p.values))
            t['Y'] = Y
            out.append(t)
        r = pd.concat(out)
        ll = lambda p, g: -np.log(np.clip(p[g.win == 1], 1e-9, 1)).mean()
        for k, g in [('全体', r)] + list(r.groupby('Y')):
            ta = g.loc[g.groupby('rid').ai.idxmax()]
            tm = g.loc[g.groupby('rid').pm.idxmax()]
            print(k, g.rid.nunique(), 'AUC', round(roc_auc_score(g.win, g.ai), 3), '市場', round(roc_auc_score(g.win, g.pm), 3),
                  'LL', round(ll(g.ai, g), 3), round(ll(g.pm, g), 3), '◎勝', round(ta.win.mean() * 100, 1), '予', round(ta.ai.mean() * 100, 1),
                  '1人気勝', round(tm.win.mean() * 100, 1), '◎複回', round(ta['複払'].mean(), 1), '1人気複回', round(tm['複払'].mean(), 1),
                  '3着内 見込/実 地方', round(g.t3[~g['所属'].isin(['栗東', '美浦'])].sum(), 1), int((g['着'][~g['所属'].isin(['栗東', '美浦'])] <= 3).sum()))
    else:
        m = fit(F, d)
        m.update(trained=str(pd.to_datetime(d['date']).max().date()), races=int(d['rid'].nunique()), feats=FEATS)
        os.makedirs(os.path.dirname(MODEL), exist_ok=True)
        json.dump(m, open(MODEL, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
        print({k: round(v, 3) for k, v in m['coef'].items()})
        print('saved', m['trained'], m['races'])
