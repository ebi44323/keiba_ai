"""特別競走のクラスの読み違いを直した一回きりの修復（2026-12-22）。

2022〜2025 の特別競走（「駒ケ岳特別」など）はレース名にクラスが付いておらず、全部オープン扱いになっていた（約3,100R）。
netkeiba のレース一覧（race_list_sub.html?kaisai_date=）を全開催日ぶん保存したフォルダを渡すと、
レース名横の格アイコンから (1勝)(2勝)(3勝)(OP)(L)(G1) などをレース名に付けて学習zipを書き直す。ほかの列は変えない。

  python research/fix_class.py <一覧のフォルダ>
"""
import glob, os, re, sys, zipfile
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IC = {1: 'G1', 2: 'G2', 3: 'G3', 5: 'OP', 15: 'L', 16: '3勝', 17: '2勝', 18: '1勝', 10: 'JG1', 11: 'JG2', 12: 'JG3'}
HAS = r'\((?:J?G[1-3]|L|OP|[1-3]勝(?:クラス)?)\)|勝クラス|未勝利|新馬|障害'


def tags(folder):
    out = {}
    for f in glob.glob(os.path.join(folder, 'l_*.html')):
        b = open(f, 'rb').read()
        try:
            s = b.decode('utf-8')
        except UnicodeDecodeError:
            s = b.decode('euc-jp', 'ignore')
        for li in re.split(r'<li class="RaceList_DataItem', s)[1:]:
            i, t = re.search(r'race_id=(\d{12})', li), re.search(r'ItemTitle">(.*?)</div>', li, re.S)
            if i and t:
                g = [int(x) for x in re.findall(r'Icon_GradeType(\d+)', li.split('RaceList_ItemContent')[0] + t.group(0)) if int(x) in IC]
                out[i.group(1)] = IC[g[0]] if g else ''
    return out


if __name__ == '__main__':
    T = tags(sys.argv[1])
    Z = os.path.join(ROOT, 'learning_data_perfect_tier.zip')
    with zipfile.ZipFile(Z) as z:
        n = z.namelist()[0]
        df = pd.read_csv(z.open(n), dtype=str)
    tag = df['レースID'].str.replace(r'\.0$', '', regex=True).map(T).fillna('')
    m = ~df['レース名'].astype(str).str.contains(HAS) & tag.ne('')
    df.loc[m, 'レース名'] = df.loc[m, 'レース名'].astype(str) + '(' + tag[m] + ')'
    print('付けた行', int(m.sum()))
    with zipfile.ZipFile(Z, 'w', zipfile.ZIP_DEFLATED) as z:
        z.writestr(n, df.to_csv(index=False).encode('utf-8-sig'))
