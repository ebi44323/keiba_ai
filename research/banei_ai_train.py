"""ばんえい AI の学習と検証（ウォークフォワード）。nankan_ai_train.py と同じ作り。
使い方:
  python research/banei_ai_train.py <学習データpkl> eval <出力pkl>   # 2024/2025/2026 を前の年までで学習して測る
  python research/banei_ai_train.py <学習データpkl> final            # 全期間で学習して banei_ai/ に書く
2023年の前半は前5走がそろわないので 2023-06 以降だけを使う。"""
import os, sys, json
import numpy as np
import pandas as pd
import lightgbm as lgb
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.banei_ai import features, CAT_COLS, to_cat, MODEL_DIR
from src.nankan_ai import race_softmax

P = dict(objective='binary', learning_rate=0.03, num_leaves=31, min_data_in_leaf=100, feature_fraction=0.7,
         bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0, cat_smooth=50, min_data_per_group=100,
         cat_l2=10, max_cat_to_onehot=8, verbose=-1, seed=1)
WEIGHT_DROP = 0.3
START = '2023-06-01'


def prep(d):
    d = d[pd.to_datetime(d['date']) >= START]
    d = d[d['着'].notna()].sort_values(['date', 'rid', '馬番']).reset_index(drop=True)
    d['win'] = (d['着'] == 1).astype(int)
    d['top3'] = (d['着'] <= 3).astype(int)
    X = features(d)
    rng = np.random.default_rng(0)
    drop = rng.random(len(X)) < WEIGHT_DROP
    X.loc[drop, ['体重', '増減', '負担率', '体重前走差']] = np.nan
    return d, X


def cats_of(X):
    out = {}
    for c in CAT_COLS:
        vc = X[c].astype(str).value_counts()
        out[c] = sorted(vc[vc >= 30].index.tolist())
    return out


def fit(Xtr, ytr, Xva, yva, rounds=3000):
    dtr = lgb.Dataset(Xtr, ytr, categorical_feature=CAT_COLS, free_raw_data=False)
    dva = lgb.Dataset(Xva, yva, categorical_feature=CAT_COLS, reference=dtr)
    return lgb.train(P, dtr, rounds, valid_sets=[dva], callbacks=[lgb.early_stopping(100, verbose=False)])


def fit_a(logit, rid, win):
    best = (1e9, 1.0)
    for a in np.arange(0.6, 1.61, 0.02):
        p = race_softmax(logit, rid, a)
        best = min(best, (-np.mean(np.log(np.clip(p[win == 1], 1e-9, 1))), a))
    return best[1]


def train_pair(d, X, tr, cats):
    last = d.loc[tr, 'date'].max()
    va = tr & (pd.to_datetime(d['date']) > pd.Timestamp(last) - pd.Timedelta(days=90))
    t0 = tr & ~va
    Xc = to_cat(X, cats)
    mw = fit(Xc[t0], d.loc[t0, 'win'], Xc[va], d.loc[va, 'win'])
    m3 = fit(Xc[t0], d.loc[t0, 'top3'], Xc[va], d.loc[va, 'top3'])
    a = fit_a(mw.predict(Xc[va], raw_score=True), d.loc[va, 'rid'].values, d.loc[va, 'win'].values)
    nw, n3 = max(mw.best_iteration, 50), max(m3.best_iteration, 50)
    mw = lgb.train(P, lgb.Dataset(Xc[tr], d.loc[tr, 'win'], categorical_feature=CAT_COLS), nw)
    m3 = lgb.train(P, lgb.Dataset(Xc[tr], d.loc[tr, 'top3'], categorical_feature=CAT_COLS), n3)
    return mw, m3, a, Xc


def evaluate(d, X):
    years = pd.to_datetime(d['date']).dt.year
    out = []
    for Y in (2024, 2025, 2026):
        tr = (years < Y).values
        te = (years == Y).values
        mw, m3, a, Xc = train_pair(d, X, tr, cats_of(X[tr]))
        t = d[te].copy()
        t['ai'] = race_softmax(mw.predict(Xc[te], raw_score=True), t['rid'].values, a)
        t['ai3'] = 1 / (1 + np.exp(-m3.predict(Xc[te], raw_score=True)))
        t['Y'] = Y
        out.append(t)
        print(Y, 'trees', mw.num_trees(), m3.num_trees(), 'a', round(a, 2), flush=True)
    return pd.concat(out, ignore_index=True)


def final(d, X):
    tr = np.ones(len(d), bool)
    cats = cats_of(X)
    mw, m3, a, Xc = train_pair(d, X, tr, cats)
    os.makedirs(MODEL_DIR, exist_ok=True)
    mw.save_model(os.path.join(MODEL_DIR, 'win.txt'))
    m3.save_model(os.path.join(MODEL_DIR, 'top3.txt'))
    feats = list(X.columns)
    meta = dict(feats=feats, cats=cats, a_win=float(a), trained=str(pd.to_datetime(d['date']).max().date()),
                races=int(d['rid'].nunique()))
    json.dump(meta, open(os.path.join(MODEL_DIR, 'meta.json'), 'w', encoding='utf-8'), ensure_ascii=False)
    imp = pd.Series(mw.feature_importance('gain'), index=feats).sort_values(ascending=False)
    print((imp / imp.sum()).head(25).round(3).to_string())
    print('saved', meta['a_win'], meta['trained'], meta['races'])


if __name__ == '__main__':
    d, X = prep(pd.read_pickle(sys.argv[1]))
    if sys.argv[2] == 'eval':
        evaluate(d, X).to_pickle(sys.argv[3])
    else:
        final(d, X)
