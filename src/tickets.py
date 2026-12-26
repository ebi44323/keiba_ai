"""馬券の組み立て（v2026-12-22e〜・v2026-12-23c で「本線」と「一発」の2本立て・v2026-12-23e で「おまけの三連単」・JRA）。◎・勝率は変えない。

- 本線: 勝率の並び方（レースの形）から券種と点数を決め、当たる見込みを計算する。オッズは使わない（配当の目安の表示だけ）。
  v2026-12-23c で複勝◎をやめて馬連◎〇の1点に（学習外3年で 複勝87・馬連91。当たる回数は 62% → 15%）。
- 一発: AI の勝率×オッズがいちばん高い馬の単勝。◎とは限らない。買う馬を選ぶだけで、勝率・◎には影響しない。
  AI の勝率が高めに出ている馬を拾いやすいので、当たる見込みは市場と混ぜた勝率で控えめに出す。
検証: docs/tickets_2026-12-22.md・docs/value_2026-12-23.md
"""
import itertools

import numpy as np

G2, G3 = .83, .70                    # 2着・3着での勝率の効き方（1 なら勝率どおり、0 なら全馬同じ）
TAKE = {'馬連': .775, 'ワイド': .775, '三連複': .75}


def order_probs(p) -> np.ndarray:
    """P[i, j, k] = i が1着・j が2着・k が3着 の確率。"""
    p = np.clip(np.nan_to_num(np.asarray(p, float)), 1e-9, None)
    p = p / p.sum()
    n = len(p)
    a, b = p ** G2, p ** G3
    A = a[None, :] / (a.sum() - a)[:, None]                       # j | i
    np.fill_diagonal(A, 0)
    rest = b.sum() - b[:, None] - b[None, :]
    B = b[None, None, :] / np.where(rest > 1e-12, rest, np.inf)[:, :, None]
    ix = np.arange(n)
    B[ix, :, ix] = 0
    B[:, ix, ix] = 0
    return p[:, None, None] * A[:, :, None] * B


def combo_prob(P, kind, c) -> float:
    """券種 kind・組 c（行の番号の組）が当たる確率。"""
    if kind == '単勝':
        return float(P[c[0]].sum())
    if kind == '複勝':
        i = c[0]
        return float(P[i].sum() + P[:, i].sum() + P[:, :, i].sum())
    if kind == '馬連':
        i, j = c
        return float(P[i, j].sum() + P[j, i].sum())
    if kind == 'ワイド':
        i, j = c
        return float(sum(P[a, b].sum() + P[a, :, b].sum() + P[:, a, b].sum() for a, b in ((i, j), (j, i))))
    return float(sum(P[t] for t in itertools.permutations(c)))      # 三連複


def any_prob(P, kind, cs) -> float:
    """cs のどれか1つでも当たる確率（ワイドは同時に当たることがあるので足し算しない）。"""
    if kind != 'ワイド':
        return min(1.0, sum(combo_prob(P, kind, c) for c in cs))
    n = P.shape[0]
    hit = np.zeros((n, n, n), bool)
    for i, j in cs:
        for a, b in ((i, j), (j, i)):
            hit[a, b, :] = hit[a, :, b] = hit[:, a, b] = True
    return float(P[hit].sum())


def shape(p, unraced=False) -> str:
    """レースの形。p は勝率の高い順。"""
    q = list(p) + [1e-9] * 4
    p1, p2, p3, p4 = q[:4]
    if unraced:
        return '初出走'
    if p1 < .20:
        return '低い本命'
    if p1 >= .45:
        return '断然'
    if p1 >= .35:
        return '一枚上' if p1 >= 2 * p2 else '優勢'
    if p2 >= 1.5 * p3 and p1 < 1.5 * p2:
        return '二強'
    if p1 >= 1.5 * p2:
        return '頭ひとつ'
    if p3 >= 1.4 * p4 and p1 < 1.6 * p3:
        return '三強'
    return '横並び'


# 形 → (券種, 組（勝率順の番号）, 理由)。組が None なら見送り
PLAN = {
    '断然': ('馬連', [(0, 1), (0, 2)], '◎が飛ぶ場面は考えにくい。相手2頭に流す'),
    '一枚上': ('馬連', [(0, 1)], '◎は堅い。相手は横一線だが、手を広げず〇だけ'),
    '優勢': ('ワイド', [(0, 1)], '◎と〇がそろって3着以内に来る形がいちばん固い'),
    '二強': ('馬連', [(0, 1)], '上位2頭が後ろを離している。2頭で決まる1点'),
    '頭ひとつ': ('馬連', [(0, 1)], '◎が一歩前、2番手以下は団子。広げるほど損なので1点'),
    '三強': ('馬連', [(0, 1)], '上位3頭が抜けている。そのうち◎〇の1点'),
    '横並び': ('馬連', [(0, 1)], '勝率が横一線。点数がかさむので1点だけ'),
    '低い本命': ('馬連', [(0, 1)], '◎の勝率が2割に届かない荒れ模様。当たりにくいので1点だけ'),
    '初出走': (None, [(0,)], '初出走の馬がいて力が測れない'),
}


def fair_odds(m, kind, c) -> float:
    """単勝オッズから見た配当の目安（倍）。m は世間の勝率。"""
    q = combo_prob(order_probs(m), kind, c)
    return TAKE[kind] / q if q > 0 else 0.0


def build(p, nos, unraced=False, m=None) -> dict:
    """p: 勝率（高い順）・nos: 馬番（同じ順）・m: 単勝オッズから見た世間の勝率（同じ順・無ければ None）。

    戻り: {shape, go, kind, pts:[[馬番..]..], hit: 当たる見込み(0〜1), why, pay: [下, 上] or None, thin: 当たっても元が取れない組があるか}"""
    p = np.asarray(p, float)
    if len(p) < 5 or not np.isfinite(p).all() or p.sum() <= 0:
        return {}
    s = shape(p / p.sum(), unraced)
    kind, cs, why = PLAN[s]
    P = order_probs(p)
    out = {'shape': s, 'go': kind is not None, 'kind': kind or '見送り', 'why': why, 'pay': None, 'thin': False}
    k = kind or '複勝'
    out['pts'] = [sorted(int(nos[i]) for i in c) for c in cs]
    out['hit'] = any_prob(P, k, cs)
    if kind in TAKE and m is not None and np.isfinite(np.asarray(m, float)).all():
        o = [fair_odds(m, kind, c) for c in cs]
        out['pay'] = [round(min(o), 1), round(max(o), 1)]
        out['thin'] = min(o) < len(cs)
    return out


# ── 本線の相手をオッズで選ぶ（v2026-12-23d・docs/partner_2026-12-23.md）──────────────────
# ◎から買うワイド1点。当たる確率 ∝ ワイドのオッズの逆数^.752 × 単勝オッズから見た確率^.233 × AI から見た確率^.098、の期待値が最大の相手。
# 平地 9,419R（2024〜2026・競走中止などのあったレースを除く）で 的中27%・回収92（年 97/88/90）。ワイド◎〇固定 84・馬連◎〇固定 88。
# 前の年だけで当てはめても 92。オッズが締切までに1割動く想定だと 89。単勝オッズだけで作ると 83 なので、ワイドのオッズが取れないときは使わない。
# 形ごとに券種を過去の成績で選ぶやり方（馬連・三連複も使い分け）は、選んでいない年では 85 まで落ちたので採らない。
WIDE_W, WIDE_MIN = (.752, .233, .098), .06


def wide_pick(p, m, nos, odds) -> dict:
    """p: AI の勝率（高い順）・m: 単勝オッズから見た勝率（同じ順）・odds: {(馬番, 馬番): (下限, 上限)}。
    → {pts, hit, pay, j: 相手の順位(0始まり), alt: 〇のときの (下限, 当たる見込み)}。無ければ {}。"""
    p, m = np.asarray(p, float), np.asarray(m, float)
    n = len(p)
    if n < 5 or not (np.isfinite(p).all() and np.isfinite(m).all()):
        return {}
    ix = [(i, j) for i in range(n) for j in range(i + 1, n)]
    lo = np.array([(odds.get(tuple(sorted((int(nos[i]), int(nos[j]))))) or (np.nan,))[0] for i, j in ix], float)
    ok = np.isfinite(lo)
    if ok.mean() < .9:
        return {}

    def wide(q):
        T = order_probs(q)
        s = sum(T.transpose(a) for a in itertools.permutations(range(3))).sum(2)
        return np.array([s[i, j] for i, j in ix])
    L = lambda x: np.log(np.clip(x, 1e-7, 1))                                                # noqa: E731
    q = np.where(ok, 1 / np.where(ok, lo, 1), 0)
    z = WIDE_W[0] * L(q / q.sum() * 3) + WIDE_W[1] * L(wide(m)) + WIDE_W[2] * L(wide(p))
    r = np.where(ok, np.exp(z - z[ok].max()), 0)
    r = np.minimum(r / r.sum() * 3, 1)
    c = [k for k in range(n - 1) if ok[k] and r[k] >= WIDE_MIN]          # 先頭の n-1 個が ◎ との組
    if not c:
        return {}
    k = max(c, key=lambda x: r[x] * lo[x])
    pair = tuple(sorted((int(nos[0]), int(nos[k + 1]))))
    return {'pts': [list(pair)], 'hit': float(r[k]), 'pay': [float(x) for x in odds[pair]], 'j': k + 1, 'alt': (float(lo[0]), float(r[0])) if ok[0] else None}


# ── おまけの三連単（v2026-12-23e・docs/partner_2026-12-23.md）───────────────────────
# ◎〇を1・2着（どちらの順でも）、3着はほかの馬。当たる確率 ∝ 三連単のオッズの逆数^.973 × AI から見た確率^.072 の期待値が高い4点。
# 係数は 9,095R の最尤（回収は見ないで決めた）。的中 5.2%（見込みも 5.2%）。回収は 99 だが95%の幅が 71〜143 で、係数を少し動かすと 70〜124 に振れる
# （697,990円の1本に頼っている）。本線にはしない。「夢枠」。
TRI_W, TRI_N = (.973, .072), 4


def tri_pick(p, nos, odds) -> dict:
    """p: AI の勝率（高い順）・odds: {(1着, 2着, 3着): オッズ} → {pts, o: 各組のオッズ, hit}。オッズがそろっていなければ {}。"""
    p = np.asarray(p, float)
    n = len(p)
    if n < 5 or not np.isfinite(p).all():
        return {}
    T, O = order_probs(p), np.zeros((n, n, n))
    pos = {int(b): i for i, b in enumerate(nos)}
    for c, v in odds.items():
        if all(x in pos for x in c):
            O[tuple(pos[x] for x in c)] = v
    if (O > 0).sum() < .9 * n * (n - 1) * (n - 2):
        return {}
    ok = O > 0
    r = np.where(ok, np.where(ok, 1 / np.where(ok, O, 1), 1e-9) ** TRI_W[0] * np.clip(T, 1e-9, 1) ** TRI_W[1], 0)
    r = r / r.sum()
    c = sorted(((i, 1 - i, k) for i in (0, 1) for k in range(2, n) if ok[i, 1 - i, k]), key=lambda t: -r[t] * O[t])[:TRI_N]
    if len(c) < TRI_N:
        return {}
    c.sort(key=lambda t: O[t])
    return {'pts': [[int(nos[i]) for i in t] for t in c], 'o': [float(O[t]) for t in c], 'hit': float(sum(r[t] for t in c))}


def tri_note(x) -> str:
    return f"◎〇で1・2着、3着はオッズのわりに来そうな馬。当たるのは{max(2, int(round(1 / x['hit'])))}回に1回くらい"


RANK = '◎〇▲△☆'


def _partner_why(w, s) -> str:
    """相手をそう選んだ理由。"""
    nm = RANK[w['j']] if w['j'] < 5 else f"{w['j'] + 1}番手"
    if w['j'] == 1:
        t = '〇がオッズのわりにいちばん来る。素直に'
    else:
        t = f"相手は〇ではなく{nm}"
        if w['alt']:
            t += f"。〇なら{w['alt'][0]:.1f}倍で当たる見込み{w['alt'][1] * 100:.0f}%、オッズのわりに来るのは{nm}の方"
    return t + {'一枚上': '（◎が抜けて2番手以下は団子）', '頭ひとつ': '（◎が一歩前、2番手以下は団子）', '低い本命': '（荒れ模様なので控えめに）'}.get(s, '')


def pts_text(kind, pts) -> str:
    """[[3,5,7],[3,5,9],[3,7,9]] → 「3 → 5・7・9（3点）」のように短く書く。"""
    if len(pts) == 1:
        return '-'.join(map(str, pts[0]))
    common = set(pts[0]).intersection(*map(set, pts[1:]))
    others = sorted({x for q in pts for x in q} - common)
    n = f'（{len(pts)}点）'
    if len(common) == 1:
        a = next(iter(common))
        return f"{a}軸 相手{'・'.join(map(str, others))}{n}"
    return f"{'・'.join(map(str, others))} ボックス{n}" if not common else ' / '.join('-'.join(map(str, q)) for q in pts)


def text(t) -> str:
    """1行の買い目。"""
    if not t:
        return ''
    if not t['go']:
        return f"本線は見送り。{t['why']}" + _tail(t)
    s = f"本線: {t['kind']} {pts_text(t['kind'], t['pts'])}　当たる見込み{t['hit'] * 100:.0f}%。{t['why']}"
    if t.get('pay'):
        a, b = t['pay']
        s += f"。{'いまのオッズ' if t.get('real') else '配当の目安は'}{a:.1f}倍" + (f"〜{b:.1f}倍" if b > a + .05 else '')
        if t.get('thin'):
            s += '（いちばん人気の組だと元が取れない）'
    return s + _tail(t)


def _tail(t) -> str:
    v, x = t.get('val'), t.get('tri')
    s = f"\n{label(v)}: 単勝 {v['no']}番{v['nm']}（{v['o']:.1f}倍）。{value_note(v)}" if v else ''
    return s + (f"\n🎁おまけの三連単: {' / '.join('→'.join(map(str, q)) + f'（{o:.0f}倍）' for q, o in zip(x['pts'], x['o']))}。{tri_note(x)}" if x else '')


# ── 一発（v2026-12-23c・docs/value_2026-12-23.md）────────────────────────────────
# AI の勝率×オッズがいちばん高い馬の単勝。学習外 2024〜2026 の平地 9,875R（確定オッズ・払戻は全部）:
#   全レース 1頭ずつ 単回90（同じオッズの馬 80）・3年とも上。うち勝率8%以上で期待値2以上（狙い撃ち・1日4〜5頭）は 103（80）。
#   どちらも 100 を安定して超えるとは言えない。締切までにオッズが10〜30%動く想定だと 86・92〜96 まで下がる。
V_MIN, V_CAP = .05, 30.0             # AI の勝率の下限・単勝オッズの上限（これより人気の無い馬は勝率の誤差の方が大きい）
STAR_P, STAR_EV = .08, 2.0
WM, WA = .919, .133                  # 当たる見込み = 市場^WM × AI^WA（学習外3年で当てはめ。一発の馬で 見込み11.4%・実際11.8%）


def value_bet(p, nos, names, odds, skip=None) -> dict:
    """p: AI の勝率・odds: 単勝オッズ（取れていない馬は NaN）。並びは同じ順。→ {no, nm, i 行, o, p, mk 世間, hit, star, floor}。無ければ {}。
    skip: 選ばない馬（🧢ルメール騎手の人気薄。外すと一発 90.5→90.7・狙い撃ち 107→109・docs/lemaire_2026-12-26.md）。"""
    p, o = np.asarray(p, float), np.asarray(odds, float)
    ok = np.isfinite(o) & (o >= 1) & np.isfinite(p) & (p > 0)
    if len(p) < 5 or ok.mean() < .8:
        return {}
    c = np.where(ok & (p >= V_MIN) & (o <= V_CAP) & ~(np.zeros(len(p), bool) if skip is None else np.asarray(skip, bool)))[0]
    if not len(c):
        return {}
    i = int(c[np.argmax(p[c] * o[c])])
    m = np.where(ok, 1 / np.where(ok, o, 1), 0)
    m = m / m.sum()
    q = np.where(ok, np.clip(m, 1e-9, 1) ** WM * np.clip(p, 1e-6, 1) ** WA, 0)
    return {'i': i, 'no': int(nos[i]), 'nm': str(names[i]), 'o': float(o[i]), 'p': float(p[i]), 'mk': float(m[i]), 'hit': float(q[i] / q.sum()),
            'star': bool(p[i] >= STAR_P and p[i] * o[i] >= STAR_EV), 'floor': float(STAR_EV / p[i])}


def label(v) -> str:
    """5倍未満は一発と呼ばない。"""
    return '🎯狙い撃ち' if v['star'] else '💥一発' if v['o'] >= 5 else '👍素直に'


def value_note(v) -> str:
    n = max(2, int(round(1 / v['hit'])))
    s = f"AIの勝率は{v['p'] * 100:.0f}%、世間の見立ては{v['mk'] * 100:.0f}%。当たるのは{n}回に1回くらい"
    return s + (f"。{v['floor']:.1f}倍以上つくうちは買い" if v['star'] else '')


def from_df(df, unraced=False, debut=False, wide=None, tri=None) -> dict:
    """inference.py の res_df（勝率順）から。val に一発（平地・新馬戦以外・オッズがそろっているとき）。"""
    import pandas as pd
    from src.paper import market
    num = lambda c: pd.to_numeric(df[c], errors='coerce')                                    # noqa: E731
    p = num('勝率(AI予測)').values
    m = market(df)
    nos = [int(float(x)) for x in df['馬番']]
    t = build(p, nos, unraced, None if m is None or m.isna().any() else m.values)
    if not t:
        return t
    jump = '芝/ダート' in df.columns and '障' in str(df['芝/ダート'].iloc[0])
    debut = debut or '新馬フラグ' in df.columns and bool((num('新馬フラグ') == 1).all())
    if m is not None and not jump and not debut and '馬名' in df.columns:
        o = num('単勝オッズ')
        if 'オッズ取得' in df.columns:
            o = o.where(df['オッズ取得'].fillna(False).astype(bool))
        from src.race_flags import lemaire_long
        t['val'] = value_bet(p, nos, list(df['馬名']), o.values, lemaire_long(df['騎手'], o) if '騎手' in df.columns else None)
        w = wide_pick(p, m.values, nos, wide) if wide and not m.isna().any() else {}
        if w:                                                        # 初出走の馬がいても、新馬戦でなければ買う（学習外 1,452R で 100）
            s = shape(p / p.sum())
            t.update(shape=s, go=True, kind='ワイド', pts=w['pts'], hit=w['hit'], pay=w['pay'], thin=False, real=True, j=w['j'], why=_partner_why(w, s))
        t['tri'] = tri_pick(p, nos, tri) if tri else {}
    return t


# ── 上振れ狙い／見送り（v2026-12-22i・表示だけ。◎・勝率・期待値には使わない）───────────────
# 学習外 2024〜2026 で、◎の単勝の戻りは「◎が1番人気でないレース」の方が良かった（JRA 平地・ばんえい。南関東では差が無いので使わない）。
# docs/skip_upside_2026-12-22.md
CLOSE = 1.2      # ◎と1番人気のオッズの比がこれ未満なら「僅差」と書き添える（判定は変えない）


def upside(honmei, odds) -> dict:
    """honmei: ◎の馬番・odds: {馬番: 単勝オッズ（取れていない馬は None）} → {go, head, why, text}。オッズが足りなければ {}。"""
    o = {}
    for k, v in (odds or {}).items():
        try:
            if v is not None and float(v) >= 1.0:
                o[int(k)] = float(v)
        except (TypeError, ValueError):
            continue
    if honmei is None or int(honmei) not in o or len(o) < 5 or len(o) < .8 * len(odds):
        return {}
    a = o[int(honmei)]
    lo = min(o.values())
    if a <= lo:
        head, why = '⏸️見送り', f'◎が1番人気（{a:.1f}倍）。AIと世間の答えが同じで、値段に妙味が無い'
        return {'go': False, 'head': head, 'why': why, 'text': f'{head}　{why}'}
    nk = 1 + sum(v < a for v in o.values())
    head, why = '🎯上振れ狙い', f'◎は{nk}番人気の{a:.1f}倍（1番人気は{lo:.1f}倍）。当たる回数は少なめ'
    if a < CLOSE * lo:
        why += '。1番人気と僅差なので、締切前に入れ替わっていないか確認を'
    return {'go': True, 'head': head, 'why': why, 'text': f'{head}　{why}'}
