"""👁うちの目のモデルを学習して HF Hub の ume_model.pkl に置く（表示専用・src/ume.py）。

使い方: python build_ume_model.py [--out ume_model.pkl] [--no-upload]
weekly_update.yml がデータ更新の後に実行する。失敗しても予想には影響しない（👁 が古いモデルのまま／出ないだけ）。
"""
import argparse
import io
import os
import pickle
import sys
import zipfile

import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from src.features_engine import create_features  # noqa: E402
from src.ume import UME_FILE, train  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='')
    ap.add_argument('--no-upload', action='store_true')
    a = ap.parse_args()
    with zipfile.ZipFile(os.path.join(ROOT, 'learning_data_perfect_tier.zip')) as z:
        name = [n for n in z.namelist() if n.endswith('.csv')][0]
        with z.open(name) as f:
            df = pd.read_csv(f, dtype=str)
    if '調教師' in df.columns:   # core_model.py と同じ正規化（[東]/[西] を外す）
        df['調教師'] = df['調教師'].str.replace(r'^\[.+?\]\s*', '', regex=True)
    df, _ = create_features(df)
    art = train(df)
    print(f"うちの目: {art['rows']}行・{art['data_max']} まで・{art['n_iter']}本・特徴量{len(art['feats'])}")
    buf = pickle.dumps(art)
    if a.out:
        open(a.out, 'wb').write(buf)
    if a.no_upload:
        return 0
    token, repo = os.environ.get('HF_TOKEN'), os.environ.get('HF_REPO_ID')
    if not token or not repo:
        print('HF_TOKEN/HF_REPO_ID が無いのでアップロードしない')
        return 0
    from huggingface_hub import HfApi
    HfApi(token=token).upload_file(path_or_fileobj=io.BytesIO(buf), path_in_repo=UME_FILE, repo_id=repo,
                                   repo_type='dataset', commit_message=f"うちの目モデル更新（{art['data_max']} まで）")
    print('HF Hub にアップロード:', UME_FILE)
    return 0


if __name__ == '__main__':
    sys.exit(main())
