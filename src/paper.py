"""朝刊の読み物（表示専用・2026-12-22）。予想（◎・勝率）は作らない。渡された res_df にある数字だけから文章にする。

  front_page(results)     … 一面: 今日の主役・AIと世間が割れた馬・自信の◎・全レースの◎一覧
  rivals_lines(df)        … 因縁の対決（2年以内の直接対決）
  two_writers(df, r)      … 記者2人の見解（メインと重賞）。本命党「伊藤ホンメ」/ 穴党「風穴あけるズ」（どちらも架空）
  special_issue(df, r)    … G1 の特別号（全頭の力くらべ・対戦表・3つの筋書き）

「力の数字」は src/jra_ai.py のレーティング（古馬2勝クラスの勝ち馬 = 90・G1の勝ち馬 ≈ 100・未勝利の勝ち馬 ≈ 80）。
"""
import re

import pandas as pd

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
        z = _s(a.get('想定ゾーン'))
        if z:
            l.append(f"想定位置は{z}")
        b = h['df'].iloc[1] if len(h['df']) > 1 else None
        out['hero'] = {'rc': f"{h['place']}{h['num']}R", 'title': h.get('title', ''), 't': h.get('time', ''), 'nm': str(a['馬名']),
                       'no': int(float(a['馬番'])), 'j': _s(a.get('騎手')), 'p': round(p * 100, 1), 'pl': round(pl * 100, 1), 'l': l,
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
    return out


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


def two_writers(df, r) -> dict:
    """{'h': {n, c, k}, 'a': {...}}。文章はすべて df の数字から組み立てる。"""
    from src.insights import _PACE_STYLE_FIT
    if df is None or len(df) < 5:
        return {}
    seed = sum(map(ord, str(r.get('rid', '') or r.get('place', '')))) + int(_f(r.get('num')) or 0)
    pick = lambda xs, k=0: xs[(seed + k) % len(xs)]                                          # noqa: E731
    pw = _pace_word(r.get('pace', '') or '')
    nk = ninki(df)
    a, b = df.iloc[0], df.iloc[1]
    pa, pb = _f(a.get('勝率(AI予測)')) or 0, _f(b.get('勝率(AI予測)')) or 0
    # ── 伊藤ホンメ: ◎について ──
    h = []
    if pa >= .35:
        h.append(pick(['ここは迷わない。', '数字より馬を見ろ、と言いたいところだが今日は数字も馬も同じ答えだ。', '軸は決まっている。']))
    elif pa < .20:
        h.append(pick(['正直、抜けた馬はいない。', '難しい一戦だ。', '頭を抱えるメンバー構成だな。']))
    else:
        h.append(pick(['順当に考えたい。', '奇をてらう場面じゃない。', '積み上げてきたものを信じる。']))
    rk = _f(a.get('力順'))
    if rk:
        h.append(f"{a['馬名']}は力の比較で" + (f'メンバー{int(rk)}位。' if rk > 1 else 'メンバー最上位。'))
    t = _trend(a)
    if t:
        h.append(t + '。')
    z = _s(a.get('想定ゾーン'))
    fit = _PACE_STYLE_FIT.get((pw, z))
    if fit:
        h.append(f"想定は{z}の位置取り。{fit[1]}" + ('、そこだけは覚えておきたい。' if fit[0] == 'warn' else '。'))
    if pa - pb < .04:
        h.append(f"{b['馬名']}との差は紙一重だが、")
    h.append(f"{_name(a)}から入ります。")
    # ── 風穴あけるズ: AI上位6頭のうち、いちばん人気が無い馬（💣があればそれ） ──
    top = df.iloc[1:7]
    bomb = top[top['穴馬'].astype(str) == '💣'] if '穴馬' in df.columns else top.iloc[:0]
    if len(bomb):
        x = bomb.iloc[0]
    elif nk.notna().mean() >= .8:
        x = df.loc[nk.loc[top.index].idxmax()]
    else:
        x = top.iloc[min(3, len(top) - 1)]
    i = df.index.get_loc(x.name)
    n = nk.loc[x.name]
    g = [pick(['穴を当てるのは芸術だ！', 'みんな同じ馬を見すぎです！', '来ました、ぼくの時間！', '人気なんて飾りです！'], 1)]
    if n == n and n > i + 1:
        g.append(f"{x['馬名']}、AIは{i + 1}番手に置いているのに{int(n)}番人気！")
    else:
        g.append(f"推すのは{x['馬名']}、AIの{i + 1}番手！")
    t = _trend(x)
    if t:
        g.append(t + '！')
    z = _s(x.get('想定ゾーン'))
    fit = _PACE_STYLE_FIT.get((pw, z))
    if fit and fit[0] == 'good':
        g.append(fit[1] + '、これです！')
    why = x.get('AI根拠')
    if isinstance(why, list) and why and why[0][1] > .05 and why[0][0] != '力の比較':
        g.append(f"買い材料は{why[0][0]}！")
    p = _f(x.get('勝率(AI予測)')) or 0
    pl = _f(x.get('複勝率(AI予測)')) or 0
    g.append(f"3着以内は{pl * 100:.0f}%、" + ('十分ロマンの範囲です！' if pl < .3 else '穴と呼ぶのが失礼なくらいです！'))
    return {'h': {'k': _name(a), 'c': ''.join(h)}, 'a': {'k': _name(x), 'c': ''.join(g)}, 'p': [round(pa * 100), round(p * 100)]}


# ─────────────────────────── 特別号 ───────────────────────────
def special_issue(df, r) -> dict:
    """G1 の日の特別号。全頭の力くらべ（近走の点）・対戦表・3つの筋書き。"""
    if df is None or len(df) < 5 or grade_of(r.get('title', '')) not in ('G1', 'JG1') or not _is_new(df):
        return {}
    rows = []
    for _, x in df.iterrows():
        p = [q for q in _runs(x) if q['p'] is not None]
        rows.append({'mk': _s(x.get('印')), 'no': int(float(x['馬番'])), 'nm': str(x['馬名']), 'j': _s(x.get('騎手')),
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
    return {'title': r.get('title', ''), 'rc': f"{r.get('place', '')}{r.get('num', '')}R", 't': r.get('time', ''),
            'rows': rows, 'riv': rivals_lines(df, 6), 'sc': sc, 'wr': two_writers(df, r)}


def _pw(rt):
    from src.jra_ai import power
    return power(_f(rt))


def main_race(r) -> bool:
    return int(_f(r.get('num')) or 0) == 11 or grade_of(r.get('title', '')) in GRADES
