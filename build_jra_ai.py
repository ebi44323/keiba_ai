"""JRA の予想AI（src/jra_ai.py）の表とモデルを作って HF Hub に置く。

  python build_jra_ai.py                 表（馬のレーティング・過去走・騎手などの上乗せ）だけ作り直す（毎週 weekly_update.yml）
  python build_jra_ai.py --train         モデルも学習し直す（手動: .github/workflows/jra_ai.yml）
  どちらでも 1角の位置の予想（src/jra_pos.py・表示専用）の表とモデルを作り直す
  --out DIR でファイルにも書く / --no-upload でアップロードしない
"""
import argparse, gzip, io, os, pickle, sys, time, zipfile

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from src import jra_ai as J  # noqa: E402
from src import jra_pos as P  # noqa: E402

CUTS = ['2024-07-01', '2025-01-01', '2025-07-01', '2026-01-01', '2026-07-01']


def fit_place(p, n, y):
    """勝率・頭数 → 3着内率（ロジスティック回帰）。学習に使っていない期間の予測に当てる。"""
    from scipy.optimize import minimize
    p = np.clip(p, 1e-6, 1 - 1e-6); L = np.log(p / (1 - p)); X = np.c_[np.ones(len(p)), L, np.log(n), L * L]

    def f(b):
        q = 1 / (1 + np.exp(-(X @ b)))
        return -np.where(y, np.log(np.clip(q, 1e-9, 1)), np.log(np.clip(1 - q, 1e-9, 1))).mean(), X.T @ (q - y) / len(y)
    return minimize(f, np.array([1.0, 1.0, 0.0, 0.0]), jac=True, method='BFGS').x


def train(d, log=print):
    d = J.pos_history(d)                    # 1角の位置の予想（学習外）を付ける
    pos, pace = J.fit_pos(d), J.fit_pace(d)
    d = d[d['日付'] >= '2022-03-01']
    fl, ju = d[d['sf'] < 2], d[d['sf'] == 2]
    end = d['日付'].max()
    c0 = end - pd.Timedelta(days=90)
    # 1) 直近90日を外して本数・尖り具合・3着内率の当てはめ、2) 全部のデータで学習し直す
    tr, va = fl[fl['日付'] < c0], fl[fl['日付'] >= c0]
    ms = [J.fit_booster(tr, J.FEATS, 1500, va, seed=s) for s in J.SEEDS]
    z = J.raw_score(ms, va[J.FEATS].astype('float32'))
    k = J.fit_scale(z, va['rid'], va['着順'] == 1)
    s, n = J.groups(va['rid'])
    p = J.race_softmax(k * z, s, n)
    y = (va['着順'] == 1).values
    ll = -np.log(p[y]).mean()
    cf = fit_place(p, va['頭数'].values.astype(float), (va['着順'] <= 3).values)
    log(f'平地: 直近90日 {len(s)}R logloss {ll:.4f} k {k:.3f} 本数 {[m.best_iteration for m in ms]} 3着内 {cf.round(3)}')
    full = [J.fit_booster(fl, J.FEATS, int(m.best_iteration * 1.05), seed=q) for m, q in zip(ms, J.SEEDS)]
    # 障害: 年ごとの学習外の予測で3着内率を当てはめる
    o = []
    for Y in sorted(ju['日付'].dt.year.unique())[2:]:
        b = J.fit_jump(ju[ju['日付'].dt.year < Y]); q = ju[ju['日付'].dt.year == Y]
        s, n = J.groups(q['rid']); o.append((J.race_softmax(J.jump_design(q).values @ b, s, n), q['頭数'].values, (q['着順'] <= 3).values))
    cj = fit_place(*[np.concatenate(v).astype(float if i < 2 else bool) for i, v in enumerate(zip(*o))])
    log(f'障害: {ju["rid"].nunique()}R 3着内 {cj.round(3)}')
    return {'flat': [m.model_to_string() for m in full], 'pos': pos.model_to_string(),
            'pace': {int(k): m.model_to_string() for k, m in pace.items()}, 'k': k, 'place_flat': cf, 'jump': J.fit_jump(ju), 'place_jump': cj,
            'feats': list(J.FEATS), 'trained_to': str(end.date()), 'val_logloss': float(ll), 'version': J.VERSION}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train', action='store_true'); ap.add_argument('--out', default=''); ap.add_argument('--no-upload', action='store_true')
    a = ap.parse_args()
    if a.out:
        os.makedirs(a.out, exist_ok=True)
    t = time.time()
    with zipfile.ZipFile(os.path.join(ROOT, 'learning_data_perfect_tier.zip')) as z:
        df = pd.read_csv(z.open([n for n in z.namelist() if n.endswith('.csv')][0]), dtype=str)
    oik = None
    if a.train:
        oik = pd.read_csv(os.path.join(ROOT, 'oikiri_grades.csv'), dtype={'レースID': str}).rename(columns={'レースID': 'rid'})
        oik['oik'] = oik['調教評価'].map(J.OIK); oik['馬番'] = pd.to_numeric(oik['馬番'])
    d, st = J.build(J.attach_events(J.prep_history(df), os.path.join(ROOT, 'jra_events.csv')), oik)
    print(f"表: {len(st['runs']):,}走・{st['data_max']} まで・{time.time() - t:.0f}秒")
    out = {J.STATE_FILE: gzip.compress(pickle.dumps(st, protocol=4), 6)}
    try:        # 1角の位置の予想（表示専用・隊列予想図と🏃）。表もモデルも毎週作る。失敗しても予想の表は置く
        out[P.FILE] = gzip.compress(pickle.dumps(P.make(d), protocol=4), 6)
    except Exception as e:
        print('⚠️ 1角の位置の表を作れなかった（前のまま）:', repr(e))
    if a.train:
        out[J.MODEL_FILE] = gzip.compress(pickle.dumps(train(d), protocol=4), 6)
    for k, v in out.items():
        print(k, f'{len(v) / 1e6:.1f}MB')
        if a.out:
            open(os.path.join(a.out, k), 'wb').write(v)
    if a.no_upload:
        return 0
    tok, repo = os.environ.get('HF_TOKEN'), os.environ.get('HF_REPO_ID')
    if not tok or not repo:
        print('HF_TOKEN/HF_REPO_ID が無いのでアップロードできない'); return 1
    from huggingface_hub import HfApi
    for k, v in out.items():
        HfApi(token=tok).upload_file(path_or_fileobj=io.BytesIO(v), path_in_repo=k, repo_id=repo, repo_type='dataset',
                                     commit_message=f"JRA AI {'モデル' if k == J.MODEL_FILE else '表'}（{st['data_max']} まで）")
        print('アップロード:', k)
    return 0


if __name__ == '__main__':
    sys.exit(main())
