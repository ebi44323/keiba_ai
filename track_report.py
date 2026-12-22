"""本番で出した予想とタグが、オッズどおりより走っているかを測る（手動・track_report.yml）。画面や Discord には出さない。

材料（どれも HF Hub・2026-12-22〜）
  JRA : odds_snap/<日付>_morning.csv（朝刊の時点のタグと勝率。無ければ _pre.csv）× ai_race_history.csv（結果と払戻）
  地方: local_log/<年月>.csv（投稿した時点のタグ・勝率と、翌朝に付けた結果）

見込み = 同じ確定オッズ帯の馬ぜんぶの平均。タグの馬がそれより戻っているかを見る（100を超えるかだけでは決めない）。
見込み超 = レース単位で引き直して見込みを上回った割合。頭数が少ないうちは大きく揺れるので、100頭未満は数字だけ出して判断しない。

  python track_report.py [--since 2026-12-22]
"""
import argparse
import os

import numpy as np
import pandas as pd

BANDS = [0, 1.5, 2, 3, 4, 5, 7, 10, 15, 20, 30, 50, 100, 1e9]
MIN_N = 100


def add_expected(d: pd.DataFrame) -> pd.DataFrame:
    """d: rid 日付 単勝(確定) 単 複（払戻・外れ0） p（その時点のAI勝率） タグ 印。見込みの列を足す。"""
    d = d[(d['単勝'] > 0) & d['単'].notna()].copy()
    d['帯'] = np.digitize(d['単勝'], BANDS)
    d['内'] = (d['複'] > 0) * 100.0
    for c in ('単', '複', '内'):
        d['x' + c] = d.groupby('帯')[c].transform('mean')
    q = 1 / d['単勝']
    d['市場'] = q / q.groupby(d['rid']).transform('sum')
    return d


def line(d: pd.DataFrame, name: str, seed=0) -> dict:
    g = d.assign(a=d['複'] - d['x複']).groupby('rid')['a'].agg(['sum', 'count']).values
    rng = np.random.default_rng(seed)
    ix = rng.integers(0, len(g), (2000, len(g)))
    up = (g[ix, 0].sum(1) > 0).mean() * 100
    m = d.groupby(d['日付'].astype(str).str[:7]).apply(lambda x: x['複'].mean() - x['x複'].mean(), include_groups=False)
    return {'型': name, '頭数': len(d), '3着内': d['内'].mean(), '見込み': d['x内'].mean(), '単回': d['単'].mean(), '単見込み': d['x単'].mean(),
            '複回': d['複'].mean(), '複見込み': d['x複'].mean(), '見込み超%': up, 'プラスの月': f'{int((m > 0).sum())}/{len(m)}', '判断': '' if len(d) >= MIN_N else 'まだ少ない'}


def report(d: pd.DataFrame, title: str) -> str:
    if not len(d):
        return f'## {title}\nまだ記録がない\n'
    d = add_expected(d)
    rows = [line(d[d['印'] == '◎'], '◎'), line(d[d['人気順'] == 1], '1番人気')]
    tags = d['タグ'].fillna('').astype(str).str.split('|').explode()
    tags = tags[tags != ''].str.replace(r'[（(].*?[)）]|[+−\-]?\d+kg', '', regex=True).str.strip()
    t = [line(d.loc[tags.index[tags == k].unique()], k) for k in tags.value_counts().index]
    w = d[d['単'] > 0]
    ok = w['p'].notna() & (w['p'] > 0)
    o = [f'## {title}', f"{d['日付'].min()} 〜 {d['日付'].max()}・{d['rid'].nunique()}R",
         f"logloss: AI {-np.log(w.loc[ok, 'p']).mean():.3f} / 確定オッズ {-np.log(w.loc[ok, '市場']).mean():.3f}", '', table(rows), '', '### タグ', table(t) if t else 'タグの付いた馬がいない', '']
    return '\n'.join(o)


def table(rows: list) -> str:
    f = lambda v: f'{v:.1f}' if isinstance(v, float) else str(v)                            # noqa: E731
    c = list(rows[0])
    return '\n'.join(['| ' + ' | '.join(c) + ' |', '|' + '---|' * len(c)] + ['| ' + ' | '.join(f(r[k]) for k in c) + ' |' for r in rows])


def _num(s):
    return pd.to_numeric(s, errors='coerce')


def shape_local(d: pd.DataFrame) -> pd.DataFrame:
    d = d[d['着順'].notna() & (d['着順'].astype(str) != '') & (d['着順'].astype(str) != '除外')]
    return pd.DataFrame({'rid': d['レースID'].astype(str), '日付': d['日付'], '種別': d['種別'], '単勝': _num(d['確定単勝']), '単': _num(d['単勝払戻']),
                         '複': _num(d['複勝払戻']), 'p': _num(d['勝率']), 'タグ': d['タグ'], '印': d['印'], '人気順': _num(d['確定単勝']).groupby(d['レースID']).rank(method='first')})


def shape_jra(snap: pd.DataFrame, hist: pd.DataFrame) -> pd.DataFrame:
    """snap: 朝刊（無ければ直前）の記録。結果は hist から。"""
    k = ['レースID', '馬番']
    a, b = snap.copy(), hist.copy()
    for x in (a, b):
        x['レースID'], x['馬番'] = x['レースID'].astype(str), _num(x['馬番'])
    m = a[k + ['AI勝率', 'タグ', '印']].merge(b[k + ['日付', '単勝オッズ', '単勝払戻', '複勝払戻']], on=k)
    return pd.DataFrame({'rid': m['レースID'], '日付': m['日付'].astype(str).str.replace('/', '-'), '単勝': _num(m['単勝オッズ']), '単': _num(m['単勝払戻']),
                         '複': _num(m['複勝払戻']), 'p': _num(m['AI勝率']), 'タグ': m['タグ'], '印': m['印'], '人気順': _num(m['単勝オッズ']).groupby(m['レースID']).rank(method='first')})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--since', default='2026-12-22')
    a = ap.parse_args()
    from huggingface_hub import HfApi, hf_hub_download
    repo, tok = os.environ['HF_REPO_ID'], os.environ['HF_TOKEN']
    files = HfApi(token=tok).list_repo_files(repo, repo_type='dataset')
    rd = lambda f: pd.read_csv(hf_hub_download(repo, f, repo_type='dataset', token=tok), dtype={'レースID': str, '馬ID': str}, encoding='utf-8-sig')   # noqa: E731
    out = []
    day = {}
    for f in sorted(x for x in files if x.startswith('odds_snap/') and x[10:20] >= a.since):
        if f.endswith('_morning.csv') or f[10:20] not in day:
            day[f[10:20]] = f
    snap = [s for s in map(rd, day.values()) if 'タグ' in s.columns]
    if snap:
        out.append(report(shape_jra(pd.concat(snap), rd('ai_race_history.csv')), 'JRA（投稿した時点のタグ）'))
    else:
        out.append(report(pd.DataFrame(), 'JRA（投稿した時点のタグ）'))
    loc = [rd(f) for f in files if f.startswith('local_log/')]
    d = shape_local(pd.concat(loc)) if loc else pd.DataFrame(columns=['日付', '種別'])
    d = d[d['日付'] >= a.since]
    for k in ('南関東', 'ばんえい', '交流重賞', '重賞', '高知ファイナル'):
        out.append(report(d[d['種別'] == k], k))
    txt = '\n'.join(out)
    print(txt)
    if os.environ.get('GITHUB_STEP_SUMMARY'):
        open(os.environ['GITHUB_STEP_SUMMARY'], 'a', encoding='utf-8').write(txt)


if __name__ == '__main__':
    main()
