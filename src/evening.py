"""馬場診断と夕刊の材料（表示専用・2026-12-22〜）。文章は結果と勝率の数字からだけ作る。

  tracks(...)   … 場×芝ダごとの馬場診断（内外・前後・時計・勝ち馬の位置）。朝刊は先週までの分、夕刊は当日分も入る
  picks(...)    … 朝の印を残しておく小さな表（picks.json）。夕刊の答え合わせと「朝からの変化」に使う
  build(...)    … 夕刊: 馬場診断・朝の答え合わせ・朝からの変化
"""
import re
import statistics

import pandas as pd

SF = {0: '芝', 1: 'ダート'}
# 芝のクッション値（JRA公式・表示だけ。予想には使わない＝docs/cushion_2026-12-26.md）。場ごとの平均とばらつきは 2023/12〜2026/11
CUSH_URL = 'https://www.jra.go.jp/keiba/baba/_data_cushion.html'
CUSH = {'札幌': (7.6, .41), '函館': (7.3, .54), '福島': (9.3, .40), '新潟': (9.3, .42), '東京': (9.5, .36), '中山': (9.6, .78),
        '中京': (9.6, .63), '京都': (10.2, .82), '阪神': (9.0, .38), '小倉': (9.2, .67)}


def parse_cushion(html: str, date) -> dict:
    """JRA の馬場情報の部品ページ → {場: その日（無ければ前日）の一番新しいクッション値}。古い開催の値は返さない。"""
    day, out = pd.Timestamp(date).normalize(), {}
    for v, body in re.findall(r'<div id="rc\w+" title="([^"]+)">(.*?)(?=<div id="rc|\Z)', html, re.S):
        if v not in CUSH:
            continue
        for mo, d, h, mi, x in re.findall(r'(\d+)月(\d+)日[^<\d]*(\d+)時(\d+)分</div>\s*<div class="cushion">\s*([\d.]+)', body):
            t = pd.Timestamp(day.year - (int(mo) > day.month), int(mo), int(d))
            if not 0 <= (day - t).days <= 1:
                continue
            a, sd = CUSH[v]
            z = (float(x) - a) / sd
            w = 'ふつう' if abs(z) < .7 else ('' if abs(z) < 1.5 else 'かなり') + ('硬め' if z > 0 else '柔らかめ')
            k = (t, int(h), int(mi))
            if v not in out or k > out[v]['_']:
                out[v] = {'v': v, 'x': float(x), 'a': a, 'w': w, 't': f"{'前日' if t < day else '今日'}{int(h)}時{int(mi):02d}分", '_': k}
    return {v: {k: y for k, y in e.items() if k != '_'} for v, e in out.items()}


def cushion(date, venues) -> list:
    """今日芝を使う場のクッション値。読めなければ空（出さないだけ）。"""
    try:
        from src.config import http_get
        r = http_get(CUSH_URL, timeout=10, retries=1)
        got = parse_cushion(r.content.decode('cp932', 'ignore'), date) if r.status_code == 200 else {}
    except Exception:                                                                 # noqa: BLE001
        got = {}
    return [got[v] for v in venues if v in got]


def _i(v):
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return 0


def tracks(state, days: dict, date, venues_sf) -> list:
    """venues_sf: 今日まだ走る (場, 芝ダ) の組。"""
    from src import track_bias as T
    ds = str(pd.Timestamp(date).date())
    out = []
    for v, s in venues_sf:
        b = T.bias_of(state, days, date, v, s, 99)
        if b['today'] + b['recent'] < 3:
            continue
        L = T.level(b)
        td = sorted((x for x in (days or {}).values() if x['d'] == ds and x['v'] == v and x['s'] == s), key=lambda x: x['R'])
        dt = [x['dt'] for x in td if x.get('dt') is not None]
        e = {'v': v, 's': SF[s], 'g': L['g'], 'f': L['f'], 'lg': L['lg'], 'lf': L['lf'], 'gt': L['gt'], 'ft': L['ft'],
             'n': b['today'], 'm': b['recent'], 'b': td[-1]['b'] if td else '', 'w': []}
        if len(dt) >= 2:
            m = statistics.median(dt)
            e['tm'] = ('時計は' + ('かなり' if abs(m) >= 1 else '') + ('速い' if m < 0 else 'かかる') if abs(m) >= .3 else '時計はふつう')
            e['tv'] = round(m, 1)
        for x in td:
            w = x['top'][0]
            e['w'].append({'R': x['R'], 'no': w['no'], 'wk': w['w'], 'n': x['n'], 'c': w['c1'] or w['c4'], 'nm': w['nm'], 'nk': w['nk']})
        out.append(e)
    return out


def picks(results: list, date: str) -> dict:
    r_ = {}
    for r in results:
        df = r.get('df')
        if df is None or not len(df) or not r.get('rid'):
            continue
        r_[str(r['rid'])] = {'v': r['place'], 'R': _i(r['num']), 't': r.get('time', ''), 'title': r.get('title', ''), 'baba': str(df['馬場'].iloc[0]) if '馬場' in df.columns else '',
                             'h': [[_i(x['馬番']), str(x['馬名']), str(x.get('印', '') or ''), round(float(x['勝率(AI予測)']), 4), round(float(x['単勝オッズ']), 1)]
                                   for _, x in df.iterrows()]}
    return {'date': date, 'races': r_}


def score(pk: dict, days: dict) -> dict:
    """朝の◎の答え合わせ（終わったレースだけ・外れも全部）。"""
    rows, tan, fuk, fn = [], 0, 0, 0
    for rid, p in (pk or {}).get('races', {}).items():
        x = (days or {}).get(rid)
        if not x or not p['h']:
            continue
        a = p['h'][0]
        pos = {t['no']: t['f'] for t in x['top']}
        t, f = x['tan'].get(str(a[0]), 0), x['fuk'].get(str(a[0]), 0)
        tan += t
        fuk += f
        fn += pos.get(a[0]) is not None
        w = x['top'][0]
        rk = next((i + 1 for i, h in enumerate(p['h']) if h[0] == w['no']), None)
        rows.append({'v': p['v'], 'R': p['R'], 'no': a[0], 'nm': a[1], 'f': pos.get(a[0]) or 0, 't': t, 'fk': f, 'wn': w['no'], 'wm': w['nm'], 'wk': w['nk'], 'rk': rk})
    rows.sort(key=lambda q: (q['v'], q['R']))
    n = len(rows)
    return {'rows': rows, 'n': n, 'win': sum(q['f'] == 1 for q in rows), 'in3': fn,
            'tan': round(tan / n) if n else 0, 'fuk': round(fuk / n) if n else 0}


def moves(pk: dict, results: list) -> list:
    """朝の印と今の印の違い。◎が替わったレースと、勝率が1.5ポイント以上動いた馬。"""
    out = []
    for r in results:
        p = (pk or {}).get('races', {}).get(str(r.get('rid', '')))
        df = r.get('df')
        if not p or df is None or not len(df):
            continue
        old = {h[0]: h for h in p['h']}
        a = df.iloc[0]
        w0, no = p['h'][0], _i(a['馬番'])
        now = {_i(x['馬番']): float(x['勝率(AI予測)']) for _, x in df.iterrows()}
        mv = sorted(((n, now[n] - old[n][3]) for n in now if n in old), key=lambda q: -abs(q[1]))
        mv = [{'no': n, 'nm': old[n][1], 'a': round(old[n][3] * 100, 1), 'b': round(now[n] * 100, 1)} for n, d in mv if abs(d) >= .015][:2]
        chg = no != w0[0]
        gone = [h[1] for h in p['h'][:5] if h[0] not in now]
        baba = str(df['馬場'].iloc[0]) if '馬場' in df.columns else ''
        if not (chg or mv or gone):
            continue
        why = []
        if baba and p.get('baba') and baba != p['baba']:
            why.append(f"馬場が{p['baba']}から{baba}に")
        if gone:
            why.append('取消: ' + '・'.join(gone))
        b = a.get('馬場の偏り')
        if isinstance(b, dict):
            from src.track_bias import level
            L = level(b)
            why += [t for k, t in ((L['lg'], L['gt']), (L['lf'], L['ft'])) if k]
        out.append({'rc': f"{r['place']}{r['num']}R", 'chg': chg, 'o': f"{w0[0]}番{w0[1]}", 'op': round(w0[3] * 100),
                    'x': f"{no}番{a['馬名']}", 'xp': round(float(a['勝率(AI予測)']) * 100), 'mv': mv, 'why': '・'.join(why)})
    return sorted(out, key=lambda q: not q['chg'])


def build(state, days, date, results: list, pk: dict) -> dict:
    vs = sorted({(r['place'], 1 if 'ダ' in str(r.get('track', '')) else 0) for r in results if '障' not in str(r.get('track', ''))})
    return {'cush': cushion(date, [v for v, s in vs if s == 0]), 'tracks': tracks(state, days, date, vs), 'score': score(pk, days), 'moves': moves(pk, results)}
