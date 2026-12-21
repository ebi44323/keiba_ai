"""南関東 AI の学習データ: 馬柱ページ（gz）を src/nankan_ai.parse_page で読み、結果（着順・払戻・見込み）をつなぐ。
使い方: python research/nankan_ai_data.py <馬柱gzのdir> <結果pkl> <出力pkl>"""
import os, sys, glob, gzip
from multiprocessing import Pool
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.nankan_ai import parse_page


def one(f):
    rid = os.path.basename(f)[:12]
    try:
        return parse_page(gzip.open(f).read().decode('utf-8', 'replace'), rid)
    except Exception as e:
        print('ERR', rid, e, flush=True)
        return None


if __name__ == '__main__':
    src, res, out = sys.argv[1:4]
    fs = sorted(glob.glob(os.path.join(src, '*.html.gz')))
    with Pool(4) as p:
        parts = [x for x in p.map(one, fs, chunksize=50) if x is not None and len(x)]
    d = pd.concat(parts, ignore_index=True)
    r = pd.read_pickle(res)
    keep = ['rid', '馬番', '着', 'win', 'top3', '単勝', '人気', '複払', '単払', 'e3', 'ef', 'ew', 'et', 'yr', 'h']
    r = r[[c for c in keep if c in r]].copy()
    r['馬番'] = r['馬番'].astype(int)
    d = d.merge(r, on=['rid', '馬番'], how='inner')
    print(d.shape, d.rid.nunique())
    d.to_pickle(out)
