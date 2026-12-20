"""👁うちの目（2026-12-20・表示専用）。

市場の勝率（単勝オッズを正規化）を出発点にして、そこからのずれだけを学習した LightGBM で、
「市場の勝率を何倍に見直すか」を出す。勝率・◎・EV・ラベルには一切使わない（res_df に列を足すだけ）。

検証（docs/ume_model_2026-12-20.md・半年ごと6折りのウォークフォワード・確定オッズ）:
  市場より logloss が良い折り 5/6（平均 +0.0038）。見直し1.15倍以上 × 単勝1〜5倍は 1,125頭で
  単回95・複回94（同じオッズ帯の普通の馬は80台前半）。100 は超えない。入力・払戻とも確定オッズでの値。
⚠️ 単勝オッズを入力に使う（「予想に人気を入れない」方針の表示専用の例外・ユーザー判断 2026-12-20）。
   直前予想（発走8〜28分前）のオッズで使う。朝刊にも朝のオッズで出す（2026-12-20 ユーザー判断・朝のオッズでは未検証）。

モデルは build_ume_model.py が作り HF Hub の ume_model.pkl に置く（毎週 weekly_update.yml）。無ければ何もしない。
"""
import logging
import os

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

UME_FILE = 'ume_model.pkl'
DROP = ('母系', '母父系', '父系')   # 値の種類が多いカテゴリは過学習した（母系が重要度52%）
RATIO_TH = 1.15                     # 市場の勝率を何倍以上に見直したら 👁
ODDS_LO, ODDS_HI = 1.0, 5.0         # 単勝オッズの範囲（検証で効いたのは 1〜5倍）
_CACHE = {}


def feature_lists():
    from src.features_engine import NUM_FEATURES, CAT_FEATURES, TE_COLS
    cats = [c for c in CAT_FEATURES if c not in DROP]
    nums = list(dict.fromkeys(list(NUM_FEATURES) + [f'{c}_TE' for c in TE_COLS]))
    return cats, nums, list(TE_COLS)


def market_prob(odds: pd.Series) -> pd.Series:
    inv = 1.0 / pd.to_numeric(odds, errors='coerce')
    return inv / inv.sum()


def _prep(df: pd.DataFrame, art: dict) -> pd.DataFrame:
    """学習・推論で同じ形の特徴量表を作る（TE は ume 自身の表で付け直す）。"""
    X = pd.DataFrame(index=df.index)
    for c in art['te_cols']:
        raw = df[c].astype(str) if c in df.columns else pd.Series('', index=df.index)
        X[f'{c}_TE'] = raw.map(art['te'].get(c, {})).astype(float).fillna(art['gm'])
    for c in art['nums']:
        if c in X.columns:
            continue
        X[c] = pd.to_numeric(df[c], errors='coerce') if c in df.columns else np.nan
    for c in art['cats']:
        v = df[c].astype(str) if c in df.columns else pd.Series('不明', index=df.index)
        v = v.where(~v.isin(['nan', 'None', '']), '不明')
        X[c] = pd.Categorical(v, categories=art['categories'][c])
    return X[art['feats']]


def train(df: pd.DataFrame, valid_days: int = 180, max_rounds: int = 1500) -> dict:
    """df: create_features 済みの学習データ（着順・単勝・レースID・日付 を含む）。成果物の dict を返す。"""
    import lightgbm as lgb
    d = df.copy()
    d['日付'] = pd.to_datetime(d['日付'])
    for c in ['着順', '単勝']:
        d[c] = pd.to_numeric(d[c], errors='coerce')
    d = d.dropna(subset=['着順', '単勝'])
    d = d[d['単勝'] > 0]
    d['rid'] = d['レースID'].astype(str).str.replace(r'\.0$', '', regex=True)
    d = d[d.groupby('rid')['着順'].transform(lambda s: (s == 1).sum()) == 1].copy()
    d['win'] = (d['着順'] == 1).astype(int)
    d['馬券内'] = (d['着順'] <= 3).astype(int)
    pm = d.groupby('rid')['単勝'].transform(lambda s: 1 / s) / d.groupby('rid')['単勝'].transform(lambda s: (1 / s).sum())
    d['init'] = np.log(pm / (1 - pm))
    d = d.sort_values(['日付', 'rid']).reset_index(drop=True)

    cats, nums, te_cols = feature_lists()
    gm = float(d['馬券内'].mean())
    te = {c: d.groupby(d[c].astype(str))['馬券内'].mean().to_dict() for c in te_cols if c in d.columns}
    categories = {}
    for c in cats:
        v = d[c].astype(str) if c in d.columns else pd.Series('不明', index=d.index)
        v = v.where(~v.isin(['nan', 'None', '']), '不明')
        categories[c] = sorted(set(v) | {'不明'})
    art = dict(te_cols=te_cols, te=te, gm=gm, nums=nums, cats=cats, categories=categories,
               feats=cats + [c for c in nums if c not in cats])
    X = _prep(d, art)
    P = dict(objective='binary', learning_rate=0.02, num_leaves=15, min_data_in_leaf=400, feature_fraction=0.8,
             bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, cat_smooth=50, min_data_per_group=200,
             verbose=-1, seed=7)
    cut = d['日付'].max() - pd.Timedelta(days=valid_days)
    a, b = (d['日付'] < cut).values, (d['日付'] >= cut).values
    dtr = lgb.Dataset(X[a], d['win'][a], init_score=d['init'][a], categorical_feature=cats, free_raw_data=False)
    dva = lgb.Dataset(X[b], d['win'][b], init_score=d['init'][b], categorical_feature=cats, reference=dtr)
    m = lgb.train(P, dtr, max_rounds, valid_sets=[dva], callbacks=[lgb.early_stopping(100, verbose=False)])
    n_iter = max(int(m.best_iteration or 0), 20)
    m = lgb.train(P, lgb.Dataset(X, d['win'], init_score=d['init'], categorical_feature=cats), n_iter)
    art.update(booster=m.model_to_string(), n_iter=n_iter, data_max=str(d['日付'].max().date()),
               trained_at=pd.Timestamp.now().isoformat(timespec='seconds'), rows=int(len(d)))
    return art


def predict_ratio(df: pd.DataFrame, art: dict, odds: pd.Series) -> pd.Series:
    """1レース分。市場の勝率に対して、うちの目の勝率が何倍か（オッズが無い馬は NaN）。"""
    import lightgbm as lgb
    if 'model' not in art:
        art['model'] = lgb.Booster(model_str=art['booster'])
    o = pd.to_numeric(odds, errors='coerce')
    ok = o.notna() & (o > 0)
    out = pd.Series(np.nan, index=df.index)
    if ok.sum() < 2:
        return out
    pm = market_prob(o[ok])
    raw = np.log(pm / (1 - pm)) + art['model'].predict(_prep(df.loc[ok], art), raw_score=True)
    q = 1 / (1 + np.exp(-raw))
    out[ok] = (q / q.sum()) / pm
    return out


def load_from_hub():
    if 'art' in _CACHE:
        return _CACHE['art']
    art = None
    token, repo = os.environ.get('HF_TOKEN'), os.environ.get('HF_REPO_ID')
    if token and repo:
        try:
            import pickle
            from huggingface_hub import hf_hub_download
            p = hf_hub_download(repo_id=repo, filename=UME_FILE, repo_type='dataset', token=token,
                                cache_dir='/tmp/hf_cache')
            with open(p, 'rb') as f:
                art = pickle.load(f)
            logger.info(f"うちの目モデル: {art.get('data_max')} までで学習・{art.get('n_iter')}本")
        except Exception as e:
            logger.info(f'うちの目モデルなし/取得失敗 → 👁 は出さない: {e}')
    _CACHE['art'] = art
    return art


def attach_ume(df: pd.DataFrame, art=None, odds_stale: bool = False) -> pd.DataFrame:
    """df（1レース・特徴量と 単勝オッズ を持つ）に 'うちの目倍率' と 'うちの目'（'👁' か ''）を足す。"""
    df = df.copy()
    df['うちの目倍率'], df['うちの目'] = np.nan, ''
    art = art if art is not None else load_from_hub()
    if art is None or odds_stale or '単勝オッズ' not in df.columns:
        return df
    odds = pd.to_numeric(df['単勝オッズ'], errors='coerce')
    if 'オッズ取得' in df.columns:
        odds = odds.where(df['オッズ取得'].fillna(False).astype(bool))
    r = predict_ratio(df, art, odds)
    df['うちの目倍率'] = r.round(3)
    hit = (r >= RATIO_TH) & odds.between(ODDS_LO, ODDS_HI)
    df.loc[hit.fillna(False), 'うちの目'] = '👁'
    return df
