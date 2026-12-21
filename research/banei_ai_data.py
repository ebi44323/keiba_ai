"""ばんえい AI の学習データ: 結果の表（1頭1行・全レース）から、馬ごとに前5走を組み立てて src/banei_ai の列にそろえる。
本番の馬柱ページと同じ形（p1_日付 … p5_差・勝ち馬の差は2着とのマイナスの差）にする。
使い方: python research/banei_ai_data.py <結果pkl> <出力pkl>
結果pkl の列: rid date R 水分 n 着順 馬番 馬ID 性齢 斤量 騎手 調教師 タイム 馬体重 tdiff（＋検証用の win top3 tan fk et ef）"""
import os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.banei_ai import tsec, NPAST


def build(r):
    r = r.copy()
    r['date'] = pd.to_datetime(r['date'])
    r['着'] = pd.to_numeric(r['着順'], errors='coerce')
    r['ts'] = r['タイム'].map(tsec)
    r.loc[r['着'].isna() | (r['ts'] <= 0), 'ts'] = np.nan
    w = r['馬体重'].astype(str).str.extract(r'^(\d+)\s*\(([+-]?\d+)\)')
    r['体重'] = pd.to_numeric(w[0], errors='coerce')
    r['増減'] = pd.to_numeric(w[1], errors='coerce')
    # 勝ち馬からの秒差（勝ち馬は2着との差をマイナスで）
    t1 = r[r['着'] == 1].groupby('rid')['ts'].min()
    t2 = r[r['着'] == 2].groupby('rid')['ts'].min()
    r['差'] = r['ts'] - r['rid'].map(t1)
    win = r['着'] == 1
    r.loc[win, '差'] = (r.loc[win, 'rid'].map(t1) - r.loc[win, 'rid'].map(t2)).values
    r.loc[r['着'].isna(), '差'] = np.nan
    r['頭数'] = r['n'].astype(float)
    r['日付'] = r['date'].dt.strftime('%Y.%m.%d')
    r = r.sort_values(['馬ID', 'date', 'rid']).reset_index(drop=True)
    g = r.groupby('馬ID', sort=False)
    src = {'日付': '日付', '着': '着', '頭数': '頭数', '馬番': '馬番', '騎手': '騎手', '斤量': '斤量',
           'タイム': 'ts', '体重': '体重', '差': '差'}
    for k in range(1, NPAST + 1):
        for c, s in src.items():
            r[f'p{k}_{c}'] = g[s].shift(k)
    r['取消'] = False
    return r


if __name__ == '__main__':
    r = pd.read_pickle(sys.argv[1])
    d = build(r)
    print(d.shape, d['rid'].nunique())
    d.to_pickle(sys.argv[2])
