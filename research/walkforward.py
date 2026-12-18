"""本番と同じ作り方で過去の予想を作り直す（ウォークフォワード・未来のデータは使わない）。

各期間: [〜cutoff-30日] で学習 → [cutoff-30日〜cutoff) でキャリブレータ → [cutoff〜次のcutoff) を予想。
core_model.py の学習処理に合わせる（特徴量・TE・A/B/C パラメータ・重み・絶対スコア正規化・頭数温度・Isotonic・事後温度）。
調教加点・Gemini加点は入らない。⚠️ core_model.py の学習パラメータを変えたらここも合わせること。

使い方:  python research/walkforward.py [出力フォルダ=wf_out]
  学習zipを展開して create_features（数分）→ 6fold（各20〜35秒）。出力は fold_*.pkl。
  続けて python research/market_blend.py wf_out で「AIは確定オッズに情報を足すか」を検証する。
  2026-12-19 の結果は docs/race_selection_2026-12-19.md。
"""
import os, sys, time, zipfile
import numpy as np, pandas as pd, lightgbm as lgb
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.features_engine import NUM_FEATURES, CAT_FEATURES, TE_COLS, create_features
from src.config import field_softmax_temperature, smooth_isotonic_predict, apply_post_temperature
from sklearn.isotonic import IsotonicRegression

OUT = (sys.argv[1] if len(sys.argv) > 1 else 'wf_out').rstrip('/') + '/'
os.makedirs(OUT, exist_ok=True)
CUTS = ['2024-01-01', '2024-07-01', '2025-01-01', '2025-07-01', '2026-01-01', '2026-07-01', '2027-01-01']

feat_cache = OUT + 'feat.pkl'
if os.path.exists(feat_cache):
    df = pd.read_pickle(feat_cache)
else:
    with zipfile.ZipFile(os.path.join(ROOT, 'learning_data_perfect_tier.zip')) as z:
        name = [n for n in z.namelist() if n.endswith('.csv')][0]
        with z.open(name) as f:
            df = pd.read_csv(f, dtype=str)
    df['調教師'] = df['調教師'].str.replace(r'^\[.+?\]\s*', '', regex=True)
    df, _ = create_features(df)
    df.to_pickle(feat_cache)
df['日付'] = pd.to_datetime(df['日付'])
for c in ['着順', '単勝', '馬番']:
    df[c] = pd.to_numeric(df[c], errors='coerce')
df = df.dropna(subset=['着順', '単勝']).copy()
df['馬券内'] = (df['着順'] <= 3).astype(int)
df['win_label'] = (df['着順'] == 1).astype(int)
num = list(NUM_FEATURES)
for c in num:
    df[c] = pd.to_numeric(df[c], errors='coerce') if c in df.columns else np.nan
for c in CAT_FEATURES:
    if c not in df.columns: df[c] = '不明'
    df[c] = df[c].fillna('不明').astype('category')
df['rid'] = df['レースID'].astype(str).str.replace(r'\.0$', '', regex=True)
df = df.sort_values(['rid', '馬番']).reset_index(drop=True)


def softmax_by_race(d, score):
    n = d.groupby('rid')['rid'].transform('size')
    t = n.map(lambda k: field_softmax_temperature(1.0, k))
    e = np.exp((score - score.groupby(d['rid']).transform('max')) / t)
    return e / e.groupby(d['rid']).transform('sum')


for i in range(len(CUTS) - 1):
    cut, nxt = pd.Timestamp(CUTS[i]), pd.Timestamp(CUTS[i + 1])
    fn = OUT + f'fold_{CUTS[i]}.pkl'
    if os.path.exists(fn):
        print('skip', fn, flush=True); continue
    t0 = time.time()
    cal_start = cut - pd.Timedelta(days=30)
    tr = df[df['日付'] < cal_start].copy()
    ca = df[(df['日付'] >= cal_start) & (df['日付'] < cut)].copy()
    te = df[(df['日付'] >= cut) & (df['日付'] < nxt)].copy()
    if te.empty: continue
    feats_num = list(num)
    gm = tr['馬券内'].mean()
    for col in TE_COLS:
        m = tr.groupby(col)['馬券内'].mean().to_dict()
        for d in (tr, ca, te):
            d[f'{col}_TE'] = d[col].map(m).astype(float).fillna(gm)
        feats_num.append(f'{col}_TE')
    feats = [f for f in CAT_FEATURES + feats_num if f in tr.columns]
    catf = [f for f in CAT_FEATURES if f in feats]
    g_tr = tr.groupby('rid', sort=False).size().values
    A = lgb.LGBMRanker(n_estimators=500, learning_rate=0.01, num_leaves=63, max_bin=255, cat_smooth=10,
                       random_state=42, importance_type='gain', colsample_bytree=0.7, subsample=0.8, verbose=-1)
    A.fit(tr[feats], tr['馬券内'], group=g_tr, categorical_feature=catf)
    B = lgb.LGBMRanker(n_estimators=344, learning_rate=0.025325, num_leaves=37, max_bin=217, cat_smooth=46.1425,
                       colsample_bytree=0.8668, subsample=0.7016, min_child_samples=73, random_state=123,
                       importance_type='gain', verbose=-1)
    B.fit(tr[feats], tr['win_label'], group=g_tr, categorical_feature=catf)
    C = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=31, max_bin=255, random_state=777,
                          colsample_bytree=0.7, subsample=0.8, verbose=-1)
    C.fit(tr[feats], tr['着順パーセント'].astype(float).fillna(0.5), categorical_feature=catf)

    def norm_fit(s): return (np.percentile(s, 1), np.percentile(s, 99))
    def norm(s, lh): return np.clip((s - lh[0]) / (lh[1] - lh[0] + 1e-9), 0, 1)
    na = norm_fit(A.predict(tr[feats])); nb = norm_fit(B.predict(tr[feats])); nc = norm_fit(1 - C.predict(tr[feats]))

    def score(d):
        return pd.Series(norm(A.predict(d[feats]), na) * 0.0581 + norm(B.predict(d[feats]), nb) * 0.8159
                         + norm(1 - C.predict(d[feats]), nc) * 0.1261, index=d.index)
    ca['sm'] = softmax_by_race(ca, score(ca))
    cal_w = IsotonicRegression(out_of_bounds='clip').fit(ca['sm'], (ca['着順'] == 1).astype(int))
    cal_p = IsotonicRegression(out_of_bounds='clip').fit(ca['sm'], (ca['着順'] <= 3).astype(int))
    te['score'] = score(te)
    te['sm'] = softmax_by_race(te, te['score'])
    w = np.clip(smooth_isotonic_predict(cal_w, te['sm'].values), 1e-6, None)
    te['w_cal'] = w
    te['w_cal'] = te['w_cal'] / te.groupby('rid')['w_cal'].transform('sum')
    te['AI勝率'] = te.groupby('rid')['w_cal'].transform(lambda p: pd.Series(apply_post_temperature(p.values), index=p.index))
    pl = np.clip(smooth_isotonic_predict(cal_p, te['sm'].values), 0, 0.95)
    bt = 3 * te['AI勝率'] / (2 * te['AI勝率'] + 1)
    te['AI複勝率'] = np.minimum(np.maximum(pl, bt), 0.98)
    te['AI順位'] = te.groupby('rid')['AI勝率'].rank(ascending=False, method='first')
    keep = ['rid', '馬番', '日付', 'score', 'sm', 'AI勝率', 'AI複勝率', 'AI順位']
    te[keep].to_pickle(fn)
    from sklearn.metrics import roc_auc_score
    auc = roc_auc_score(te['win_label'], te['score'])
    top = te[te['AI順位'] == 1]
    print(f'{CUTS[i]}: train {len(tr)} test {te.rid.nunique()}R AUC1着 {auc:.4f} ◎勝率 {(top["着順"]==1).mean()*100:.1f}% '
          f'◎単回 {(np.where(top["着順"]==1, top["単勝"]*100, 0)).mean():.1f}  {time.time()-t0:.0f}s', flush=True)
print('ALL DONE', flush=True)
