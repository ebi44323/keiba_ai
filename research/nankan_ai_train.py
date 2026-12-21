"""南関東 AI の学習と検証（ウォークフォワード）。
使い方:
  python research/nankan_ai_train.py <学習データpkl> eval      # 2024/2025/2026 を前の年までで学習して測る
  python research/nankan_ai_train.py <学習データpkl> final     # 全期間で学習して nankan_ai/ に書く
  python research/nankan_ai_train.py <高知の学習データpkl> final kochi_ai 0.75   # 高知ファイナル用（勝率を p^0.75 でならす）
人気・オッズは特徴量に入れない。検証だけで市場（単勝オッズ）と比べる。"""
import os, sys, json
import numpy as np
import pandas as pd
import lightgbm as lgb
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.nankan_ai import features, CAT_COLS, to_cat, race_softmax, MODEL_DIR

P = dict(objective='binary', learning_rate=0.03, num_leaves=31, min_data_in_leaf=100, feature_fraction=0.7,
         bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0, cat_smooth=50, min_data_per_group=100,
         cat_l2=10, max_cat_to_onehot=8, verbose=-1, seed=1)
WEIGHT_DROP = 0.3   # 本番では体重がまだ出ていないことがあるので、学習の3割は体重を消しておく


def prep(d):
    d = d.sort_values(['date', 'rid', '馬番']).reset_index(drop=True)
    X = features(d)
    rng = np.random.default_rng(0)
    drop = rng.random(len(X)) < WEIGHT_DROP
    X.loc[drop, ['体重', '増減']] = np.nan
    return d, X


def cats_of(X):
    out = {}
    for c in CAT_COLS:
        vc = X[c].astype(str).value_counts()
        out[c] = sorted(vc[vc >= 30].index.tolist())   # 30走未満は「その他」（NaN）
    return out


def fit(Xtr, ytr, Xva, yva, rounds=3000):
    dtr = lgb.Dataset(Xtr, ytr, categorical_feature=CAT_COLS, free_raw_data=False)
    dva = lgb.Dataset(Xva, yva, categorical_feature=CAT_COLS, reference=dtr)
    m = lgb.train(P, dtr, rounds, valid_sets=[dva], callbacks=[lgb.early_stopping(100, verbose=False)])
    return m


def fit_a(logit, rid, win):
    best = (1e9, 1.0)
    for a in np.arange(0.6, 1.61, 0.02):
        p = race_softmax(logit, rid, a)
        ll = -np.mean(np.log(np.clip(p[win == 1], 1e-9, 1)))
        best = min(best, (ll, a))
    return best[1]


def train_pair(d, X, tr, cats):
    """tr の最後の90日を早期終了と A の当てはめに使い、その本数で tr 全体を学習し直す。"""
    last = d.loc[tr, 'date'].max()
    va = tr & (pd.to_datetime(d['date']) > pd.Timestamp(last) - pd.Timedelta(days=90))
    t0 = tr & ~va
    Xc = to_cat(X, cats)
    mw = fit(Xc[t0], d.loc[t0, 'win'], Xc[va], d.loc[va, 'win'])
    m3 = fit(Xc[t0], d.loc[t0, 'top3'], Xc[va], d.loc[va, 'top3'])
    a = fit_a(mw.predict(Xc[va], raw_score=True), d.loc[va, 'rid'].values, d.loc[va, 'win'].values)
    nw, n3 = mw.best_iteration, m3.best_iteration
    dtr = lgb.Dataset(Xc[tr], d.loc[tr, 'win'], categorical_feature=CAT_COLS)
    mw = lgb.train(P, dtr, nw)
    dtr = lgb.Dataset(Xc[tr], d.loc[tr, 'top3'], categorical_feature=CAT_COLS)
    m3 = lgb.train(P, dtr, n3)
    return mw, m3, a, Xc


def evaluate(d, X):
    years = pd.to_datetime(d['date']).dt.year
    out = []
    for Y in (2024, 2025, 2026):
        tr = (years < Y).values
        te = (years == Y).values
        cats = cats_of(X[tr])
        mw, m3, a, Xc = train_pair(d, X, tr, cats)
        t = d[te].copy()
        t['ai'] = race_softmax(mw.predict(Xc[te], raw_score=True), t['rid'].values, a)
        t['ai3'] = 1 / (1 + np.exp(-m3.predict(Xc[te], raw_score=True)))
        t['Y'] = Y
        out.append(t)
        print(Y, 'trees', mw.num_trees(), m3.num_trees(), 'a', round(a, 2), flush=True)
    return pd.concat(out, ignore_index=True)


def final(d, X, out=MODEL_DIR, power=1.0):
    tr = np.ones(len(d), bool)
    cats = cats_of(X)
    mw, m3, a, Xc = train_pair(d, X, tr, cats)
    os.makedirs(out, exist_ok=True)
    mw.save_model(os.path.join(out, 'win.txt'))
    m3.save_model(os.path.join(out, 'top3.txt'))
    feats = list(X.columns)
    meta = dict(feats=feats, cats=cats, a_win=float(a), trained=str(pd.to_datetime(d['date']).max().date()),
                races=int(d['rid'].nunique()))
    if power != 1.0:
        meta['power'] = float(power)
    json.dump(meta, open(os.path.join(out, 'meta.json'), 'w', encoding='utf-8'), ensure_ascii=False)
    imp = pd.Series(mw.feature_importance('gain'), index=feats).sort_values(ascending=False)
    print((imp / imp.sum()).head(25).round(3).to_string())
    print('saved', meta['a_win'], meta['trained'], meta['races'])


if __name__ == '__main__':
    d = pd.read_pickle(sys.argv[1])
    d = d[d['着'].notna()].copy()
    d, X = prep(d)
    if sys.argv[2] == 'eval':
        r = evaluate(d, X)
        r.to_pickle(sys.argv[3] if len(sys.argv) > 3 else 'nai_eval.pkl')
    else:
        out = sys.argv[3] if len(sys.argv) > 3 else MODEL_DIR
        final(d, X, out if os.path.isabs(out) else os.path.join(os.path.dirname(MODEL_DIR), out),
              float(sys.argv[4]) if len(sys.argv) > 4 else 1.0)
