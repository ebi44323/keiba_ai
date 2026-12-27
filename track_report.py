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


def moves(snap: pd.DataFrame, hist: pd.DataFrame) -> str:
    """朝・直前・確定で単勝がどう動いたか。動き = log(あとの市場の勝率 / 前の市場の勝率) から、同じオッズ帯の中央値を引いたもの。
    売れた馬・動かなかった馬・売れなかった馬が、あとの値段から見て走っているかを見る（2026-12-26・表示にも予想にも使っていない）。"""
    k = ['レースID', '馬番']
    a, b = snap.copy(), hist.copy()
    for x in (a, b):
        x['レースID'], x['馬番'] = x['レースID'].astype(str), _num(x['馬番'])
        x['単勝オッズ'] = _num(x['単勝オッズ'])
    a = a[a['単勝オッズ'] > 0]
    w = a.drop_duplicates(k + ['時点'], keep='last').pivot(index=k, columns='時点', values='単勝オッズ').reset_index()
    first = a.sort_values('時点').drop_duplicates(k)[k + ['AI勝率', 'AI順位', '馬名']]
    d = w.merge(first, on=k).merge(b[k + ['日付', '単勝オッズ', '単勝払戻', '複勝払戻']].drop_duplicates(k), on=k).rename(columns={'単勝オッズ': '確定'})
    d = d[d['確定'] > 0]
    o = ['## 単勝の動き', f"{d['日付'].min()} 〜 {d['日付'].max()}・{d['レースID'].nunique()}R"]
    pts = [c for c in ('morning', 'pre') if c in d.columns] + ['確定']
    for i, p in enumerate(pts):
        for q in pts[i + 1:]:
            x = d[d[p].notna() & d[q].notna()].copy()
            x = x[x.groupby('レースID')['馬番'].transform('size') >= 5]
            x = x[x.groupby('レースID')['単勝払戻'].transform(lambda s: (_num(s) > 0).any())]
            if x['レースID'].nunique() < 10:
                continue
            for c in (p, q):
                x['q' + c] = 1 / x[c] / (1 / x[c]).groupby(x['レースID']).transform('sum')
            v = np.log(x['q' + q] / x['q' + p])
            x['動き'] = v - v.groupby(pd.cut(x[p], [0, 3, 5, 8, 15, 30, 60, 1e9])).transform('median')
            x['勝'] = _num(x['単勝払戻']).gt(0) * 1.0
            x['単'], x['複'] = _num(x['単勝払戻']).fillna(0), _num(x['複勝払戻']).fillna(0)
            x['AI順位'], x['AI勝率'] = _num(x['AI順位']), _num(x['AI勝率'])
            win = x[x['勝'] == 1]
            o.append(f"\n### {p} → {q}（{x['レースID'].nunique()}R） logloss {p} {-np.log(win['q' + p]).mean():.3f} / {q} {-np.log(win['q' + q]).mean():.3f} / AI {-np.log(win['AI勝率'].clip(lower=1e-4)).mean():.3f}")
            rows = []
            for nm, g in (('全馬', x), ('AI 5位まで', x[x['AI順位'] <= 5]), ('◎', x[x['AI順位'] == 1]), ('◎で1番人気でない', x[(x['AI順位'] == 1) & (x['q' + q] < x.groupby('レースID')['q' + q].transform('max'))])):
                for lb, lo, hi in (('売れなかった', -9, -.15), ('動かない', -.15, .15), ('売れた', .15, 9)):
                    y = g[(g['動き'] > lo) & (g['動き'] <= hi)]
                    if len(y):
                        rows.append({'馬': nm, '動き': lb, '頭数': len(y), '勝ち': int(y['勝'].sum()), f'{p}の値段なら': y['q' + p].sum(), f'{q}の値段なら': y['q' + q].sum(),
                                     '3着内': int((y['複'] > 0).sum()), '単回': y['単'].mean(), '複回': y['複'].mean()})
            o.append(table(rows))
    return '\n'.join(o) + '\n'


def pair_moves(snap: pd.DataFrame, final: dict) -> tuple:
    """投稿した本線（ワイド・馬連）のオッズが締切までにどう動いたか。final: {レースID: {券種番号: {組: オッズ}}}（odds_final/）。→ (表の文字, 明細)"""
    kinds, rows = {'馬連': '4', 'ワイド': '5'}, []
    for _, r in snap[snap['本線'].fillna('').astype(str).str.count(' ') == 3].iterrows():
        k, c, o, h = str(r['本線']).split(' ')
        if k not in kinds or c.count('-') != 1 or not float(o):
            continue
        a, b = sorted(map(int, c.split('-')))
        f = (final.get(str(r['レースID']), {}).get(kinds[k]) or {}).get(f'{a:02d}{b:02d}')
        f = f[0] if isinstance(f, (list, tuple)) else f
        if f:
            rows.append({'レースID': str(r['レースID']), '時点': r['時点'], '券種': k, '組': c, 'その時': float(o), '締切': float(f), '見込み': float(h)})
    d = pd.DataFrame(rows)
    if not len(d):
        return '## 本線のオッズの動き\nまだ記録がない\n', d
    d['比'] = d['締切'] / d['その時']
    t = [{'時点': k[0], '券種': k[1], '組': len(g), '平均の比': f"{np.exp(np.log(g['比']).mean()):.2f}", '下がった%': (g['比'] < 1).mean() * 100, '1割以上下落%': (g['比'] < .9).mean() * 100}
         for k, g in d.groupby(['時点', '券種'])]
    return '## 本線のオッズの動き（投稿した時点 → 締切）\n' + table(t) + '\n', d


def cand_moves(snap: pd.DataFrame, final: dict) -> str:
    """本線候補（見送ったレースも・v2026-12-27a）の 想定の締切オッズ と 実際の締切。CLOSE_W・WIDE_C（src/tickets.py）を直すかの材料。"""
    rows = []
    for _, r in snap[snap['本線候補'].fillna('').astype(str).str.count(' ') == 4].iterrows():
        c, o, cl, h, ev = str(r['本線候補']).split(' ')
        a, b = sorted(map(int, c.split('-')))
        f = (final.get(str(r['レースID']), {}).get('5') or {}).get(f'{a:02d}{b:02d}')
        f = f[0] if isinstance(f, (list, tuple)) else f
        if f and float(o) and float(cl):
            rows.append({'時点': r['時点'], '買い': isinstance(r.get('本線'), str) and r['本線'] != '', '実/今': np.log(f / float(o)), '想/今': np.log(float(cl) / float(o)), '期待値': float(ev), '締切の期待値': float(h) * f})
    if not rows:
        return '## 本線候補の想定オッズ\nまだ記録がない\n'
    return '## 本線候補の想定オッズ（今のオッズとの比）\n' + table([{'時点': k[0], '本線': '買い' if k[1] else '見送り', 'R': len(g), '想定': f"{np.exp(g['想/今'].mean()):.2f}", '実際': f"{np.exp(g['実/今'].mean()):.2f}",
        '期待値の想定': f"{g['期待値'].mean():.2f}", '締切での期待値': f"{g['締切の期待値'].mean():.2f}"} for k, g in pd.DataFrame(rows).groupby(['時点', '買い'])]) + '\n'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--since', default='2026-12-22')
    ap.add_argument('--raw', action='store_true', help='朝・直前の単勝オッズを1頭1行でログに出す（手元での検証用）')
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
    try:
        out.append(moves(pd.concat([rd(f) for f in files if f.startswith('odds_snap/') and f[10:20] >= a.since]), rd('ai_race_history.csv')))
    except Exception as e:
        out.append(f'## 単勝の動き\n集計できない: {type(e).__name__}: {e}\n')
    try:
        import gzip
        import json
        al = pd.concat([rd(f) for f in files if f.startswith('odds_snap/') and f[10:20] >= a.since])
        final = {}
        for f in files:
            if f.startswith('odds_final/') and f[11:21] >= a.since:
                with gzip.open(hf_hub_download(repo, f, repo_type='dataset', token=tok), 'rt', encoding='utf-8') as fh:
                    for ln in fh:
                        j = json.loads(ln)
                        final[str(j['rid'])] = j['t']
        t, _ = pair_moves(al, final) if '本線' in al.columns else ('## 本線のオッズの動き\nまだ記録がない\n', None)
        out.append(t)
        if '本線候補' in al.columns:
            out.append(cand_moves(al, final))
        if a.raw:
            for r in al.itertuples(index=False):
                r = r._asdict() if hasattr(r, '_asdict') else r
                print('RAW', *[r.get(c, '') for c in ('時点', 'レースID', '馬番', '単勝オッズ', 'AI勝率', '記録時刻')], str(r.get('本線') or '').replace(' ', '_'), sep=',')
    except Exception as e:
        out.append(f'## 本線のオッズの動き\n集計できない: {type(e).__name__}: {e}\n')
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
