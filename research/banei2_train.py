"""ばんえいの AI v2（src/banei_power.py）の学習と検証。学習の手順は research/nankan2_train.py と同じ。
  python research/banei2_train.py table <結果の蓄積 csv.gz> <馬ごとの前5走の表 pkl（banei_ai_data.py の出力）> <出力dir>
  python research/banei2_train.py fold  <出力dir> <年> [シード 1,2,3]
  python research/banei2_train.py final <出力dir> [シード]
"""
import os, pickle, sys
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src import banei_power as BP
import nankan2_train as T

START = '2023-06-01'          # それより前は前5走と力がそろっていない


def table(hist, page, out):
    os.makedirs(out, exist_ok=True)
    d, st = BP.build(pd.read_csv(hist, dtype={c: str for c in ('rid', '馬ID', '騎手ID')}))
    p = pd.read_pickle(page)
    X = BP.page_features(p)
    X['rid'], X['馬番'] = p['rid'].astype(str).values, p['馬番'].astype(float).values
    d = d.merge(X, on=['rid', '馬番'], how='inner').sort_values(['日付', 'rid', '馬番']).reset_index(drop=True)
    d = d[d['日付'] >= START].reset_index(drop=True)
    print(d.shape, st['data_max'])
    d.to_pickle(os.path.join(out, 'tab.pkl'))
    pickle.dump(st, open(os.path.join(out, 'state.pkl'), 'wb'))


def feats(d, which='all'):
    return [c for c in BP.POWER_FEATS if c in d.columns] + [c for c in d.columns if c.startswith('P_')]


if __name__ == '__main__':
    a = sys.argv
    T.feats, T.NP, T.HAS_POS = feats, BP, False
    if a[1] == 'table':
        table(*a[2:5])
    elif a[1] == 'fold':
        T.fold(a[2], int(a[3]), [int(x) for x in (a[4] if len(a) > 4 else '1,2,3').split(',')], 'all')
    else:
        T.final(a[2], [int(x) for x in (a[3] if len(a) > 3 else '1,2,3').split(',')])
