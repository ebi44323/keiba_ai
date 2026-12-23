"""朝刊の読み物（表示専用・2026-12-22）。予想（◎・勝率）は作らない。渡された res_df にある数字だけから文章にする。

  front_page(results)     … 一面: 今日の主役・AIと世間が割れた馬・自信の◎・全レースの◎一覧
  rivals_lines(df)        … 因縁の対決（2年以内の直接対決）
  two_writers(df, r)      … 記者2人の見解（メインと重賞）。能力党「伊藤ホンメ」/ 展開党「単穴あけるズ」（どちらも架空）
  special_issue(df, r)    … G1 の特別号（全頭の力くらべ・対戦表・3つの筋書き）

「力の数字」は src/jra_ai.py のレーティング（古馬2勝クラスの勝ち馬 = 90・G1の勝ち馬 ≈ 100・未勝利の勝ち馬 ≈ 80）。
"""
import logging
import re

import pandas as pd

from src.names import full

logger = logging.getLogger('keiba_ebye')

GRADES = ('G1', 'G2', 'G3', 'JG1', 'JG2', 'JG3')


def _f(v):
    try:
        v = float(v)
        return None if v != v else v
    except (TypeError, ValueError):
        return None


def _s(v):
    v = str(v if v is not None else '')
    return '' if v in ('nan', 'None', '不明') else v


def grade_of(title: str) -> str:
    m = re.search(r'\((J?)G([123])\)', str(title or ''))
    if m:
        return f'{m.group(1)}G{m.group(2)}'
    from src.insights import race_grade_label
    return race_grade_label(title)[0]


def ninki(df) -> pd.Series:
    o = pd.to_numeric(df.get('単勝オッズ'), errors='coerce') if '単勝オッズ' in df.columns else pd.Series(float('nan'), df.index)
    if 'オッズ取得' in df.columns:
        o = o.where(df['オッズ取得'].fillna(False).astype(bool))
    return o.where(o > 0).rank(method='min')


def market(df):
    """単勝オッズから見た世間の勝率。オッズが8割以上取れていないときは None。"""
    o = pd.to_numeric(df.get('単勝オッズ'), errors='coerce') if '単勝オッズ' in df.columns else None
    if o is None:
        return None
    if 'オッズ取得' in df.columns:
        o = o.where(df['オッズ取得'].fillna(False).astype(bool))
    o = o.where(o > 0)
    if o.notna().mean() < .8:
        return None
    m = 1 / o
    return m / m.sum()


def _name(r) -> str:
    return f"{int(float(r['馬番']))}番{r['馬名']}"


def _is_new(df) -> bool:
    return 'AIの版' in df.columns and str(df['AIの版'].iloc[0]) == '新'


def runs_same(r) -> list:
    """近走のうち今日と同じ馬場（芝/ダート/障害）のものだけ。力の数字は馬場ごとに別の物差しなので混ぜない。"""
    from src.jra_ai import SURF
    v = r.get('力の推移')
    v = v if isinstance(v, list) else []
    s = SURF.get(str(r.get('芝/ダート', '')))
    return [q for q in v if s is None or q.get('s', s) == s]


_runs = runs_same


# ─────────────────────────── 一面 ───────────────────────────
def _hero_score(r) -> float:
    g = {'G1': 100, 'JG1': 95, 'G2': 80, 'JG2': 78, 'G3': 60, 'JG3': 58, 'L': 40, 'OP': 30}.get(grade_of(r.get('title', '')), 0)
    n = int(_f(r.get('num')) or 0)
    return g + (10 if n == 11 else 0) + n * .1 + float(r['df'].iloc[0].get('勝率(AI予測)', 0) or 0)


def front_page(results: list) -> dict:
    ok = [r for r in results if r.get('df') is not None and len(r['df'])]
    if not ok:
        return {}
    out = {}
    try:
        h = max(ok, key=_hero_score)
        a = h['df'].iloc[0]
        p = _f(a.get('勝率(AI予測)')) or 0
        pl = _f(a.get('複勝率(AI予測)')) or 0
        l = []
        runs = _runs(a)
        if runs:
            z = runs[-1]
            l.append(f"直近の{a.get('芝/ダート', '')}は{z['r'] or '条件戦'}{z['f']}着")
            best = max((q for q in runs if q['p'] is not None), key=lambda q: q['p'], default=None)
            if best is not None:
                l.append(f"近走でいちばん走ったのは{best['r'] or best['d']}（力の数字 {best['p']}）")
        rk = _f(a.get('力順'))
        if rk:
            l.append(f"力の比較はメンバー{int(rk)}位")
        elif _s(a.get('海外馬')) and _s(a.get('血統メモ')):
            l.append(_s(a.get('血統メモ')))
        z = _s(a.get('想定ゾーン'))
        if z:
            l.append(f"想定位置は{z}")
        b = h['df'].iloc[1] if len(h['df']) > 1 else None
        out['hero'] = {'rc': f"{h['place']}{h['num']}R", 'title': h.get('title', ''), 't': h.get('time', ''), 'nm': str(a['馬名']),
                       'no': int(float(a['馬番'])), 'j': full(_s(a.get('騎手'))), 'p': round(p * 100, 1), 'pl': round(pl * 100, 1), 'l': l,
                       'b': (f"相手筆頭は{_name(b)}（勝率{(_f(b.get('勝率(AI予測)')) or 0) * 100:.0f}%）" if b is not None else '')}
    except Exception:
        pass
    # AIと世間がいちばん割れた馬: ◎なのに1番人気でない馬のうち、AIの勝率と世間の勝率の差が最大
    try:
        c = []
        for r in ok:
            m = market(r['df'])
            if m is None:
                continue
            a = r['df'].iloc[0]
            nk = ninki(r['df'])
            if nk.iloc[0] > 1:
                f = int(nk.values.argmin())
                c.append(((_f(a['勝率(AI予測)']) or 0) - float(m.iloc[0]), r, a, float(m.iloc[0]), int(nk.iloc[0]), r['df'].iloc[f], f + 1, float(m.iloc[f])))
        if c:
            d, r, a, mk, nk, fv, fr, fm = max(c, key=lambda x: x[0])
            out['split'] = {'rc': f"{r['place']}{r['num']}R", 'nm': _name(a), 'ai': round(float(a['勝率(AI予測)']) * 100), 'mk': round(mk * 100), 'nk': nk,
                            'o': round(float(a['単勝オッズ']), 1), 'fv': _name(fv), 'fr': fr, 'fm': round(fm * 100),
                            'fa': round(float(fv['勝率(AI予測)']) * 100), 'n': len(c), 'all': len(ok)}
    except Exception:
        pass
    # 自信の◎
    t = sorted(ok, key=lambda r: -(_f(r['df'].iloc[0].get('勝率(AI予測)')) or 0))[:3]
    out['firm'] = [{'rc': f"{r['place']}{r['num']}R", 'nm': _name(r['df'].iloc[0]), 'p': round(float(r['df'].iloc[0]['勝率(AI予測)']) * 100),
                    'pl': round((_f(r['df'].iloc[0].get('複勝率(AI予測)')) or 0) * 100)} for r in t]
    try:
        out['jk'] = jockey_box(ok)
        out['tk'] = jockey_box(ok, col='調教師', key='厩舎の調子', least=20)
    except Exception:
        pass
    return out


def jockey_box(ok: list, n: int = 4, col: str = '騎手', key: str = '騎手の調子', least: int = 30) -> list:
    """騎手（col・key を替えれば厩舎）の調子: 直近60日で、いつもの腕と馬の力から見込まれるより多く3着以内に来ている騎手（今日乗る人だけ）。
    [{j 騎手, n 騎乗, t 3着内, x 見込み, w 勝ち, m 今日いちばん勝率の高い騎乗馬, rc, k 今日の騎乗数}]"""
    by = {}
    for r in ok:
        df = r['df']
        if key not in df.columns or col not in df.columns:
            continue
        for _, h in df.iterrows():
            f = h[key]
            if not isinstance(f, dict) or f['n'] < least:
                continue
            p = _f(h.get('勝率(AI予測)')) or 0
            nm = re.sub(r'^\[.*?\]|^(美浦|栗東)[・ ]?', '', str(h[col])).strip()
            b = by.setdefault(nm, {**f, 'j': full(nm), 'k': 0, 'p': -1})
            b['k'] += 1
            if p > b['p']:
                b.update(p=p, m=_name(h), rc=f"{r['place']}{r['num']}R")
    t = sorted(by.values(), key=lambda b: -(b['t'] - b['x']) / (b['n'] + 30))
    return [{**b, 'p': round(b['p'] * 100)} for b in t[:n] if b['t'] > b['x']]


# ─────────────────────────── 因縁の対決 ───────────────────────────
def rivals_lines(df, n: int = 3) -> list:
    """[{t 見出し, s 直近の対戦}]。AI上位5頭か上位人気5頭どうしの組を優先し、対戦数の多い順。"""
    rv = df.attrs.get('対戦') if hasattr(df, 'attrs') else None
    if not rv or '馬ID' not in df.columns:
        return []
    ids = df['馬ID'].astype(str).str.zfill(10)
    pos = {i: k for k, i in enumerate(ids)}
    nm = {i: str(v) for i, v in zip(ids, df['馬名'])}
    mk = {i: _s(v) for i, v in zip(ids, df['印'])} if '印' in df.columns else {}
    nk = dict(zip(ids, ninki(df)))
    key = lambda i: pos.get(i, 99) < 5 or (nk.get(i) or 99) <= 5                               # noqa: E731
    c = [e for e in rv if e['a'] in pos and e['b'] in pos and key(e['a']) and key(e['b'])]
    c.sort(key=lambda e: (-(e['w'] + e['l']), pos[e['a']] + pos[e['b']]))
    out = []
    for e in c[:n]:
        L = e['last']
        a, b = f"{mk.get(e['a'], '')}{nm[e['a']]}", f"{mk.get(e['b'], '')}{nm[e['b']]}"
        gap = f"・{L['gap']:.1f}秒差" if L.get('gap') is not None else ''
        out.append({'t': f"{a} {e['w']}勝{e['l']}敗 {b}", 's': f"直近 {L['d']} {L['r']}: {nm[e['a']]}{L['fa']}着・{nm[e['b']]}{L['fb']}着{gap}"})
    return out


# ─────────────────────────── 記者2人 ───────────────────────────
def _trend(r):
    p = [q['p'] for q in _runs(r) if q['p'] is not None]
    if len(p) < 3:
        return ''
    if p[-1] >= max(p[:-1]):
        return f'直近が近走でいちばんの走り（{p[-1]}）'
    if p[-1] <= max(p) - 12:
        return f'直近は{p[-1]}と崩れたが、{max(p)}で走った実績がある'
    return ''


def _pace_word(pace: str) -> str:
    return 'ハイ' if 'ハイ' in pace else 'スロー' if 'スロー' in pace else ''


# 記者が見る材料（src/jra_ai.py の計算の内訳 AI根拠 の束の名前）
ABILITY = ('力の比較', '相手のその後', '時計', '上がりの質', '近走の内容', '相手のクラス', '力', '国際レーティング')
FLOW = ('展開', 'コース・枠', '馬場の偏り', '前走の流れ')


def _points(df, names) -> list:
    """各馬の、指定した束だけの評価の合計（メンバー平均との差・対数の目盛り）。"""
    out = []
    for w in (df['AI根拠'] if 'AI根拠' in df.columns else [None] * len(df)):
        out.append(sum(float(v) for k, v in w if k in names) if isinstance(w, list) else 0.0)
    return out


def _bet(kind, pts, hit) -> str:
    from src.tickets import pts_text
    return f"{kind} {pts_text(kind, pts)}・当たる見込み{hit * 100:.0f}%"


def _honme(df, pick) -> dict:
    """伊藤ホンメ: 能力の絶対主義。力・時計・近走の中身だけで順番を付ける（枠・展開・騎手・馬場は見ない）。馬券も能力だけの勝率で組む。"""
    import numpy as np
    from src import tickets as K
    ab = np.asarray(_points(df, ABILITY))
    o = np.argsort(-ab, kind='stable')
    a, b, c = (df.iloc[int(i)] for i in o[:3])
    q = np.exp(ab - ab.max())
    q = q / q.sum()
    gap = ab[o[0]] - ab[o[1]]
    h = []
    if gap >= .5:
        h.append(pick(['能力が違う。それだけだ。', '脚力が一枚も二枚も上。ほかに言うことはない。', '強い馬が勝つ。今日はその見本だ。']))
    elif gap < .1:
        h.append(pick(['脚力は横並び。だが、差が無いことと順番が無いことは違う。', '紙一重だ。それでも力の順番は付く。', '僅差だろうと、上は上だ。']))
    else:
        h.append(pick(['展開だの枠だのは言い訳だ。走る馬が走る。', '競馬は能力検定だ。順番どおりに買えばいい。', '風向きは読まない。脚だけを見る。']))
    p = _pw(a.get('力'))
    rk = _f(a.get('力順'))
    m = re.search(r'国際レーティング(\d+)', _s(a.get('血統メモ')))
    if m and rk is None:
        h.append(f"{a['馬名']}は国際レーティング{m.group(1)}。海の向こうで示した数字がすべてだ。")
    elif p is not None:
        h.append(f"{a['馬名']}の力の数字は{p}" + ('でメンバー最上位。' if rk == 1 else f'、メンバー{int(rk)}位でも中身がいい。' if rk else '。'))
    t = _trend(a)
    if t:
        h.append(t + '。')
    else:
        r = [x for x in _runs(a) if x['p'] is not None]
        if r:
            z = max(r, key=lambda x: x['p'])
            h.append(f"{z['r'] or z['d']}で{z['p']}まで走っている。この裏づけが能力だ。")
    aft = dict(a['AI根拠']).get('相手のその後', 0) if isinstance(a.get('AI根拠'), list) else 0
    if aft >= .06:
        h.append('前に戦った相手が、その後も走っている。着順より中身を取る。')
    top = df.iloc[0]
    if top['馬番'] != a['馬番']:
        w = top.get('AI根拠')
        ot = next((k for k, v in w if k not in ABILITY and v >= .05), None) if isinstance(w, list) else None
        h.append(f"AIは{top['馬名']}を上に取った" + (f"が、{ot}の分の上積みだろう。" if ot else 'が、') + '俺は脚力だけで決める。')
    nos = [int(float(df.iloc[int(i)]['馬番'])) for i in o]
    t = K.build(q[o], nos)
    P = K.order_probs(q[o])
    if t and t['go'] and t['shape'] not in ('横並び', '低い本命'):
        kind, pts, hit = t['kind'], t['pts'], t['hit']
    else:                                                  # 見送りはしない。力の上位3頭で組む
        cs = [(0, 1), (0, 2), (1, 2)]
        kind, pts, hit = '馬連', [sorted((nos[x], nos[y])) for x, y in cs], K.any_prob(P, '馬連', cs)
    if gap >= .5:                       # 能力が抜けているなら単勝で勝負する
        kind, pts, hit = '単勝', [[nos[0]]], float(q[o[0]])
    say = {'単勝': '複勝でお茶は濁さない。頭で買う。', '複勝': '相手は知らん。この馬だけ買う。', '馬連': '力の上から順に組む。ほかは要らない。',
           'ワイド': '力の1位と2位。並べて買えばいい。', '三連複': '力の上位で決まる。余計な穴は拾わない。'}[kind]
    return {'k': _name(a), 'c': ''.join(h) + f"相手は{b['馬名']}、{c['馬名']}の順。", 'b': _bet(kind, pts, hit), 's': say}


def _tanana(df, r, pick, avoid=None) -> dict:
    """単穴あけるズ: 展開読みの専門。隊列とペースを先に読み、その流れで得をする伏兵を1頭選ぶ（AI 2〜8番手から）。"""
    import numpy as np
    from src import tickets as K
    from src.insights import _PACE_STYLE_FIT
    pw = _pace_word(r.get('pace', '') or '')
    fl = np.asarray(_points(df, FLOW))
    nk = ninki(df).values
    zone = [_s(z) for z in df['想定ゾーン']] if '想定ゾーン' in df.columns else [''] * len(df)
    order = pd.to_numeric(df['想定隊列順'], errors='coerce') if '想定隊列順' in df.columns else pd.Series(np.nan, df.index)
    fit = [(_PACE_STYLE_FIT.get((pw, z)) or ('', ''))[0] for z in zone]
    sc = fl + np.array([{'good': .10, 'warn': -.10}.get(f, 0) for f in fit])
    p = pd.to_numeric(df['勝率(AI予測)'], errors='coerce').fillna(0).values
    c = [i for i in range(1, min(8, len(df))) if p[i] >= .03]
    far = [i for i in c if nk[i] == nk[i] and nk[i] >= 4]              # 人気どころは選ばない（オッズがあるとき）
    c = far or c or [1]
    c = [i for i in c if fit[i] != 'warn'] or c                        # 自分で読んだ流れに逆らう脚質は推さない
    i = max(c, key=lambda k: (sc[k], p[k]))
    x = df.iloc[i]
    g = [pick(['レースは隊列で決まる！', '先に展開、馬はそのあと！', '1コーナーの形、もう見えてます！', '脚質の並びを見ればわかります！'], 1)]
    f = _s((r.get('pace') or '').split('｜')[0]).lstrip('🔥⚡➖🐢💤❓ ').replace('想定', '')
    lead = df.loc[order.sort_values().index[:3]] if order.notna().sum() >= 5 else None
    if lead is not None:
        L = [str(q['馬名']) for _, q in lead.iterrows()]
        g.append(f"ハナは{L[0]}、番手に{L[1]}と{L[2]}。")
        if pw == 'ハイ':
            g.append(f"前がやり合って{f}、直線で脚が上がります！")
        elif pw == 'スロー':
            g.append(f"競りかける馬がいなくて{f}、前が楽をします！")
        elif f:
            g.append(f"流れは{f}、位置取りの差がそのまま出ます！")
    b = x.get('馬場の偏り')
    if isinstance(b, dict):
        from src.track_bias import level
        v = level(b)
        t = '・'.join(q for k, q in ((v['lg'], v['gt']), (v['lf'], v['ft'])) if k)
        if t:
            g.append(f"しかも今の馬場は{t}！")
    z = zone[i]
    od = order.iloc[i]
    if z and od == od:
        ends = {('ハイ', '中団'): '前が止まったところを差し込む', ('ハイ', '後方'): '前が総崩れなら最後にまとめて飲み込む',
                ('スロー', '逃げ'): '誰にも競られずそのまま粘り込む', ('スロー', '先行'): '前のすぐ後ろで脚をためて抜け出す'}
        e = ends.get((pw, z)) or {'逃げ': '自分のペースで運んで粘り込む', '先行': '好位から早めに抜け出す', '中団': '馬群の真ん中で脚をためて伸びてくる',
                                  '後方': '仕掛けをぎりぎりまで待って外から来る'}[z]
        g.append(f"そこで{x['馬名']}！ {int(od)}番手あたりの{z}から、{e}絵です！")
    else:
        g.append(f"そこで{x['馬名']}！")
    if nk[i] == nk[i] and nk[i] >= 6:
        g.append(f"これで{int(nk[i])}番人気なら文句なし！")
    # 馬券: 同じ流れで一緒に来る馬（同じ側の脚質でいちばん勝率が高い馬）と、AIの◎へワイド
    front = z in ('逃げ', '先行')
    mate = [k for k in range(len(df)) if k != i and k != 0 and zone[k] and (zone[k] in ('逃げ', '先行')) == front]
    cs = [(0, i)] + ([(mate[0], i)] if mate else [])
    nos = [int(float(v)) for v in df['馬番']]
    P = K.order_probs(p)
    hit = K.any_prob(P, 'ワイド', cs)
    pts = [sorted((nos[u], nos[v])) for u, v in cs]
    say = (f"◎{df.iloc[0]['馬名']}と、同じ流れで一緒に来る{df.iloc[mate[0]]['馬名']}へ！" if mate else f"◎{df.iloc[0]['馬名']}へ1点！")
    return {'k': _name(x), 'c': ''.join(g), 'b': _bet('ワイド', pts, hit), 's': say, 'p': round(p[i] * 100)}


def two_writers(df, r) -> dict:
    """{'h': {k 推し, c 本文, b 馬券, s ひとこと}, 'a': {...}}。文章も馬券も df の数字から組み立てる。どちらも架空の記者。"""
    if df is None or len(df) < 5:
        return {}
    seed = sum(map(ord, str(r.get('rid', '') or r.get('place', '')))) + int(_f(r.get('num')) or 0)
    pick = lambda xs, k=0: xs[(seed + k) % len(xs)]                                          # noqa: E731
    return {'h': _honme(df, pick), 'a': _tanana(df, r, pick)}


# ─────────────────────────── 特別号 ───────────────────────────
def special_issue(df, r) -> dict:
    """G1 の日の特別号。全頭の力くらべ（近走の点）・対戦表・3つの筋書き。"""
    if df is None or len(df) < 5 or grade_of(r.get('title', '')) not in ('G1', 'JG1') or not _is_new(df):
        return {}
    rows = []
    for _, x in df.iterrows():
        p = [q for q in _runs(x) if q['p'] is not None]
        rows.append({'mk': _s(x.get('印')), 'no': int(float(x['馬番'])), 'nm': str(x['馬名']), 'j': full(_s(x.get('騎手'))),
                     'w': round((_f(x.get('勝率(AI予測)')) or 0) * 100, 1), 'now': _pw(x.get('力')),
                     'r': [[q['p'], f"{q['d']} {q['r']} {q['f']}着"] for q in p]})
    z = df.assign(_r=pd.to_numeric(df.get('想定隊列順'), errors='coerce')) if '想定隊列順' in df.columns else None
    sc = []
    if z is not None and '想定ゾーン' in df.columns:
        top = df.head(8)
        front = [_name(x) for _, x in top.iterrows() if _s(x.get('想定ゾーン')) in ('逃げ', '先行')][:3]
        back = [_name(x) for _, x in top.iterrows() if _s(x.get('想定ゾーン')) in ('中団', '後方')][:3]
        lead = z.sort_values('_r').head(2)
        if front:
            sc.append({'t': '流れが落ち着いた場合', 's': f"{'・'.join(_name(x) for _, x in lead.iterrows())}が引っ張る形。前に付けられる {'・'.join(front)} が粘り込む"})
        if back:
            sc.append({'t': '前が競り合った場合', 's': f"直線で差しが届く形。{'・'.join(back)} の出番"})
        a = df.iloc[0]
        sc.append({'t': '力どおりに決まった場合', 's': f"{_name(a)}（勝率{(_f(a.get('勝率(AI予測)')) or 0) * 100:.0f}%）。それでも{100 - (_f(a.get('勝率(AI予測)')) or 0) * 100:.0f}%は別の馬が勝つ"})
    st = []
    try:                                                    # 全頭ひとこと物語（src/story.py・馬番順）
        from src.story import field_lines
        fl = field_lines(df, r, r.get('date', ''))
        wk = df['枠番'].tolist() if '枠番' in df.columns else [None] * len(df)
        st = sorted(({'no': int(float(x['馬番'])), 'wk': int(_f(w) or 0), 'nm': str(x['馬名']), 'mk': _s(x.get('印')), 'j': full(_s(x.get('騎手'))), 'a': _s(x.get('性齢')),
                      **fl[int(float(x['馬番']))]} for w, (_, x) in zip(wk, df.iterrows()) if int(float(x['馬番'])) in fl), key=lambda q: q['no'])
    except Exception as e:
        logger.warning(f'全頭ひとこと物語をスキップ: {type(e).__name__}: {e}')
    return {'title': r.get('title', ''), 'rc': f"{r.get('place', '')}{r.get('num', '')}R", 't': r.get('time', ''), 'st': st,
            'rows': rows, 'riv': rivals_lines(df, 6), 'sc': sc, 'wr': two_writers(df, r)}


def _pw(rt):
    from src.jra_ai import power
    return power(_f(rt))


def main_race(r) -> bool:
    return int(_f(r.get('num')) or 0) == 11 or grade_of(r.get('title', '')) in GRADES
