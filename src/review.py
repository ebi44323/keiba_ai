"""振り返り（Discord）の中身。朝刊に出した印とタグをそのまま採点する（v2026-12-26d・予想には使わない）。

以前は終わったあとに予想し直した印で採点していた。投稿した印と違うことがあるので、HF Hub の odds_snap/（朝刊・直前の時点の記録）を使う。
  fetch_result(rid)  … 結果ページ1枚（着順・確定オッズ・全券種の払戻）
  race(...)          … 投稿した印 × 結果 を1レース分に
  text(races, ...)   … 1日の振り返り / weekend=True で土日まとめ
  race_list(races)   … 全レースの◎と勝ち馬の一覧
保存: HF Hub の review/<日付>.json（土日まとめの材料）と review/total.json（通算）。
"""
import datetime
import itertools
import logging
import math
import re
import unicodedata

import numpy as np

logger = logging.getLogger(__name__)
URL = 'https://race.netkeiba.com/race/result.html?race_id={}'
KINDS = {'Tansho': ('単勝', 1), 'Fukusho': ('複勝', 1), 'Umaren': ('馬連', 2), 'Wide': ('ワイド', 2), 'Umatan': ('馬単', 2), 'Fuku3': ('三連複', 3), 'Tan3': ('三連単', 3)}
WD = '月火水木金土日'
ANA = 6                                    # 穴馬 = 6番人気以下
BIG = 7.0                                  # 💰おいしい◎（src/race_flags.py: HON_LO）と同じ線


def _f(v):
    try:
        x = float(str(v).replace(',', ''))
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


# ─────────────────────────── 結果ページ ───────────────────────────
def parse_result(html: str) -> dict:
    """→ {fin: {馬番: (着順 or None, 人気, 確定オッズ, 馬名)}, pay: {券種: {'3-7': 円}}, sf, b}。まだ確定していなければ {}。"""
    txt = lambda s: re.sub(r'\s+', ' ', re.sub(r'<[^>]+>', ' ', s).replace('&nbsp;', ' ')).strip()     # noqa: E731
    fin = {}
    for tr in re.findall(r'<tr[^>]*HorseList.*?</tr>', html, re.S):
        t = [txt(c) for c in re.findall(r'<td.*?</td>', tr, re.S)]
        if len(t) > 10 and t[2].isdigit() and _f(t[10]):           # 取消・除外はオッズが無い
            fin[int(t[2])] = (int(t[0]) if t[0].isdigit() else None, int(_f(t[9]) or 0), _f(t[10]), t[3].split(' ')[0])
    pay = {}
    for cls, body in re.findall(r'<tr class="(\w+)">(.*?)</tr>', html, re.S):
        if cls not in KINDS:
            continue
        nm, k = KINDS[cls]
        r, p = re.search(r'<td class="Result">(.*?)</td>', body, re.S), re.search(r'<td class="Payout">(.*?)</td>', body, re.S)
        if not r or not p:
            continue
        no = [int(x) for x in re.findall(r'\d+', txt(r[1]))]
        yen = [int(x.replace(',', '')) for x in re.findall(r'([\d,]+)\s*円', txt(p[1]))]
        if len(no) == k * len(yen):
            pay[nm] = {'-'.join(map(str, no[i * k:i * k + k] if cls in ('Umatan', 'Tan3') else sorted(no[i * k:i * k + k]))): y for i, y in enumerate(yen)}
    if not fin or not pay.get('単勝'):
        return {}
    run = _running(html, fin, txt)
    m = re.search(r'RaceData01">(.*?)</div>', html, re.S)
    d = txt(m[1]) if m else ''
    sf = '障' if '障' in d else '芝' if '芝' in d else 'ダ'
    b = re.search(r'/ (?:馬場\s*:\s*)?(良|稍重?|重|不良?)(?= |$|/)', d)
    return {'fin': fin, 'pay': pay, 'sf': sf, 'b': b[1] if b else '', 'run': run}


def _running(html, fin, txt) -> dict:
    """{馬番: {c1 最初のコーナーの位置 0=先頭〜1=最後方, c4 最後のコーナーの位置, q 最後のコーナーの順番, a 上がりの順位}}。無いものは入れない。"""
    out = {k: {} for k in fin}
    co = []
    for b in re.findall(r'<th>\s*(?:<strong>)?\d(?:</strong>)?\s*コーナー\s*</th>\s*<td>(.*?)</td>', html, re.S):
        o = [int(x) for x in re.findall(r'\d+', txt(b))]
        if len(o) >= 3:
            co.append({k: i for i, k in enumerate(o)})
    n = max(len(fin) - 1, 1)
    f3 = {}
    for tr in re.findall(r'<tr[^>]*HorseList.*?</tr>', html, re.S):
        t = [txt(c) for c in re.findall(r'<td.*?</td>', tr, re.S)]
        if len(t) > 11 and t[2].isdigit() and int(t[2]) in fin and _f(t[11]):
            f3[int(t[2])] = _f(t[11])
    for k, e in out.items():
        if co and k in co[0] and k in co[-1]:
            e.update(c1=round(min(co[0][k] / n, 1), 3), c4=round(min(co[-1][k] / n, 1), 3), q=co[-1][k] + 1)
        if k in f3:
            e['a'] = 1 + sum(v < f3[k] for v in f3.values())
    return out


def fetch_result(rid) -> dict:
    from src.config import get_headers, http_get
    try:
        r = http_get(URL.format(rid), headers=get_headers(), timeout=15)
        try:
            h = r.content.decode('utf-8')
        except UnicodeDecodeError:
            h = r.content.decode('euc-jp', errors='replace')
        return parse_result(h)
    except Exception as e:
        logger.warning(f'振り返り: {rid} の結果を読めない: {e}')
        return {}


# ─────────────────────────── 1レース分 ───────────────────────────
def _key(c, ordered=False):
    return '-'.join(map(str, c if ordered else sorted(c)))


def race(rid, info: dict, rows: list, res: dict, pre: list = None, now: list = None) -> dict:
    """rows: 投稿した時点の記録（odds_log.COLUMNS の列・AI順位の順）。pre: 直前予想の記録（◎が替わったかを見るだけ）。
    now: 振り返りで予想し直した行（朝の記録に 想定位置・穴材料 が無いときの代わり。印には使わない）。"""
    from src.tickets import order_probs
    fin, pay = res.get('fin') or {}, res.get('pay') or {}
    rows = sorted((r for r in rows if _f(r.get('馬番')) and int(_f(r['馬番'])) in fin), key=lambda r: _f(r.get('AI順位')) or 99)
    if len(rows) < 3:
        return {}
    s = sum(_f(r.get('AI勝率')) or 0 for r in rows) or 1
    q = np.array([1 / fin[int(_f(r['馬番']))][2] for r in rows])
    q = q / q.sum()
    P = order_probs(q)
    in3 = P.sum((1, 2)) + P.sum((0, 2)) + P.sum((0, 1))
    hs = []
    alt = {int(_f(r['馬番'])): r for r in now or [] if _f(r.get('馬番'))}
    st = lambda v: '' if v is None or str(v) == 'nan' else str(v)                                  # noqa: E731
    for i, r in enumerate(rows):
        n = int(_f(r['馬番']))
        f, nk, o, nm = fin[n]
        g = str(r.get('タグ') or '')
        hs.append({'no': n, 'nm': str(r.get('馬名') or nm), 'p': round((_f(r.get('AI勝率')) or 0) / s, 4), 'm': round(float(q[i]), 4), 'x3': round(float(in3[i]), 4),
                   'o': o, 'nk': nk, 'f': f, 'g': '' if g == 'nan' else g})
        if nk >= ANA:                                                 # 穴馬の激走理由（v2026-12-27a）
            pp = next((x for x in (_f(r.get('想定位置')), _f(alt.get(n, {}).get('想定位置'))) if x is not None), None)
            hs[-1].update({k: v for k, v in (('pp', pp), ('mt', st(r.get('穴材料')) or st(alt.get(n, {}).get('穴材料')))) if v not in (None, '')},
                          **((res.get('run') or {}).get(n) or {}))
    a = [h['no'] for h in hs]
    U, F3 = pay.get('馬連', {}), pay.get('三連複', {})
    tan, fuk = pay['単勝'], pay.get('複勝', {})
    bets = []

    def add(k, combos, table, ordered=False):
        hit = [(_key(c, ordered), table[_key(c, ordered)]) for c in combos if _key(c, ordered) in table]
        bets.append({'k': k, 'n': len(combos), 'y': sum(y for _, y in hit), 'c': [c for c, _ in hit]})
    add('◎の単勝', [(a[0],)], tan)
    add('◎の複勝', [(a[0],)], fuk)
    if len(a) >= 5:
        add('馬連 ◎→〇▲△☆', [(a[0], x) for x in a[1:5]], U)
        add('三連複 ◎→〇▲△☆', [(a[0],) + c for c in itertools.combinations(a[1:5], 2)], F3)
    h0 = next((r for r in rows if str(r.get('本線') or '') not in ('', 'nan') or str(r.get('一発') or '') not in ('', 'nan')), {})
    cell = lambda c: '' if str(h0.get(c) or '') == 'nan' else str(h0.get(c) or '')                  # noqa: E731
    m = re.match(r'(\S+) ([\d\-/]+) ', cell('本線'))
    if m and m[1] in pay:
        add('本線', [tuple(map(int, c.split('-'))) for c in m[2].split('/')], pay[m[1]])
        bets[-1]['v'] = m[1]
    m = re.match(r'(\d+) ', cell('一発'))
    if m:
        add('🎯狙い撃ち' if '★' in cell('一発') else '💥一発', [(int(m[1]),)], tan)
        bets[-1]['v'] = '単勝'
    c = [tuple(map(int, x)) for x in re.findall(r'(\d+)-(\d+)-(\d+):', cell('三連単'))]
    if c:
        add('🎁三連単', c, pay.get('三連単', {}), True)
    out = {'rid': str(rid), 'v': info.get('place', ''), 'R': int(info.get('num') or 0), 't': re.sub(r'\s+', '', str(info.get('title') or '')), 'sf': res['sf'], 'b': res['b'],
           'debut': '新馬' in str(info.get('title') or ''), 'h': hs, 'bets': bets}
    p = sorted((r for r in pre or [] if _f(r.get('馬番')) and int(_f(r['馬番'])) in fin), key=lambda r: _f(r.get('AI順位')) or 99)
    if p and int(_f(p[0]['馬番'])) != a[0]:
        out['pre'] = int(_f(p[0]['馬番']))
    return out


# ─────────────────────────── 文章 ───────────────────────────
def _pad(s, w):
    return s + ' ' * max(0, w - sum(2 if unicodedata.east_asian_width(c) in 'WFA' else 1 for c in s))


def _win(r):
    return next((i for i, h in enumerate(r['h']) if h['f'] == 1), None)


def _name(r, short=False):
    t = '' if re.match(r'^(\S\S)?\d+R$', r['t']) else r['t']
    return f"{r['v']}{r['R']}R" + (f" {t}" if t and not short else '')


def _g(rs):
    """◎の (戦, 勝, 3着内, 単回, 複回)。"""
    b = lambda k: sum(x['y'] for r in rs for x in r['bets'] if x['k'] == k)                          # noqa: E731
    n = len(rs)
    return n, sum(r['h'][0]['f'] == 1 for r in rs), sum((r['h'][0]['f'] or 99) <= 3 for r in rs), b('◎の単勝') / max(n, 1), b('◎の複勝') / max(n, 1)


def summary(rs) -> dict:
    n, w, i3, t, f = _g(rs)
    return {'n': n, 'w': w, 'i3': i3, 'tan': round(t * n), 'fuk': round(f * n), 'exp': round(sum(r['h'][0]['p'] for r in rs), 2),
            'fav': sum(any(h['f'] == 1 and h['nk'] == 1 for h in r['h']) for r in rs)}


def _verdict(s, rs):
    sd = math.sqrt(sum(r['h'][0]['p'] * (1 - r['h'][0]['p']) for r in rs)) or 1
    z = (s['w'] - s['exp']) / sd
    return ('見立てより悪い。はっきり負けの日' if z <= -1.3 else '見立てより少し悪い' if z <= -.5 else 'ほぼ見立てどおり' if z < .5
            else '見立てより良い' if z < 1.3 else '出来すぎの日')


def _hits(rs, top=3):
    """高い当たり。1レースにつき一番高い1本。"""
    o = []
    for r in rs:
        c = []
        for b in r['bets']:
            if not b['c'] or b['k'] == '◎の複勝':
                continue
            kind = {'本線': b.get('v'), '🎁三連単': '三連単', '馬連 ◎→〇▲△☆': '馬連', '三連複 ◎→〇▲△☆': '三連複'}.get(b['k'], '単勝')
            c.append((b['y'], kind, b['c'][0], b['k'].split(' ◎')[0]))
        if c:
            y, kind, k, lb = max(c)
            nm = {h['no']: (h['nm'], i) for i, h in enumerate(r['h'])}
            ns = [int(x) for x in k.split('-')]
            mk = lambda i: '◎〇▲△☆'[i] if i < 5 else ''                                            # noqa: E731
            who = '・'.join(f'{mk(nm[x][1])}{nm[x][0]}' for x in sorted(ns, key=lambda x: nm[x][1]) if x in nm)
            o.append((y, f"・**{_name(r)}** {kind} {k} **{y:,}円**（{who}）{lb if lb[0] in '🎯💥' or lb == '本線' else ''}"))
    return [t for _, t in sorted(o, key=lambda x: -x[0])[:top]]


def _tag_lines(rs):
    from src.race_flags import tags_of
    tb, came = {}, []
    side = {'g': [], 'w': []}
    for r in rs:
        for i, h in enumerate(r['h']):
            tg = [(re.sub(r'（.*?）', '', t), c) for t, c in tags_of(h['g'])]
            ok = (h['f'] or 99) <= 3
            for c in {c for _, c in tg}:
                side[c].append((ok, h['x3']))
            for t, c in tg:
                e = tb.setdefault((t, c), [0, 0, 0.0])
                e[0] += 1
                e[1] += ok
                e[2] += h['x3']
            good = [t for t, c in tg if c == 'g']
            if good and ok and h['nk'] >= 5:
                came.append((h['o'], f"{_name(r, True)} {h['nm']}（{h['nk']}番人気{h['f']}着・{'・'.join(good)}）"))
    L = []
    for c, lb in (('g', '買い材料'), ('w', '注意')):
        x = side[c]
        if len(x) < 3:
            continue
        a, e = sum(k for k, _ in x), sum(v for _, v in x)
        d = (a - e) * (1 if c == 'g' else -1) / (math.sqrt(sum(v * (1 - v) for _, v in x)) or 1)      # 偶然のぶれ何個ぶんか
        L.append(f"・{lb}: {len(x)}頭で3着内{a}頭（オッズどおりなら{e:.1f}頭）→ {'効いた' if d >= 1 else '外れた' if d <= -1 else 'オッズどおり'}")
        ts = sorted(((k[0], v) for k, v in tb.items() if k[1] == c and v[0] >= 3), key=lambda q: -abs(q[1][1] - q[1][2]))[:4]
        if ts:
            L.append('　' + '／'.join(f'{t} {v[1]}/{v[0]}（{v[2]:.1f}）' for t, v in ts))
    if came:
        L.append('・タグ付きで来た人気薄: ' + '、'.join(t for _, t in sorted(came, reverse=True)[:3]))
    return L


def _miss_lines(rs):
    """AI が6番手以下にした馬が勝ったレース。"""
    m = [(r, _win(r)) for r in rs if _win(r) is not None and _win(r) >= 5]
    if not m:
        return ['・AI6番手以下の馬が勝ったレースは無し']
    seen = [(r, i) for r, i in m if r['h'][i]['nk'] <= 3]
    un = [(r, i) for r, i in m if r['h'][i]['nk'] > 3]
    say = lambda r, i: f"{_name(r, True)} {r['h'][i]['nm']}（{r['h'][i]['nk']}番人気・AI{i + 1}番手）"      # noqa: E731
    L = [f'・AI6番手以下の馬が勝ったのは{len(m)}R']
    if seen:
        L.append('・**AIだけが低く見ていた**: ' + '、'.join(say(*x) for x in seen[:4]))
    if un:
        L.append('・人気も無かった荒れ: ' + '、'.join(say(*x) for x in un[:4]) + (f' ほか{len(un) - 4}R' if len(un) > 4 else ''))
    return L


# ── 穴馬の激走理由（v2026-12-27a・docs/ana_2026-12-27.md）──────────────────────────
#  6番人気以下 86,510頭（2024〜2026）の検証で分けた材料。数字はオッズどおりに来たときとの差。
GOOD_M = {'力上位': '力の数字が上位', 'この場○': 'この競馬場で走れている'}                    # 毎年オッズ以上に来る（この場○ は AI 8番手以内のとき）
SOLD_M = {'芝→ダ': '芝→ダート', '休み明け': '休み明け', '叩き2戦目': '叩き2戦目', '昇級': '昇級', '格上帰り': '格上帰り'}      # 毎年オッズほど来ない
ELSE_M = {'前走好走': '前走好走', '時計上位': '時計が上位', '渋馬場○': '渋った馬場の実績', 'ダ→芝': 'ダート→芝', '距離延長': '距離延長', '距離短縮': '距離短縮', '初出走': '初出走'}
FRONT_USUAL = 50                                                                                 # 来た穴馬のうち4角で前1/4にいた割合（%）


def _how(h) -> tuple:
    """(来方の種類, 1行の説明)。通過順と上がりから。"""
    c4, a, pp = h.get('c4'), h.get('a'), h.get('pp')
    t = '・'.join(([f"4角{h['q']}番手"] if h.get('q') else []) + ([f'上がり{a}位'] if a else []))
    t = f'（{t}）' if t else ''
    if c4 is not None and c4 <= .25:
        if pp is not None and (h['c1'] - pp <= -.2 or c4 - pp <= -.25):
            return '予想より前で運べた', '予想より前で運べた' + t
        return '前で運んだ', '前で運んだ' + t
    if a and a <= 3:
        return '末脚', ('後ろから差してきた' if c4 is None or c4 >= .5 else '中団から伸びた') + t
    return '流れ込み', ('好位から粘り込んだ' if (c4 if c4 is not None else 1) < .5 else 'じわじわ伸びて届いた') + t if t else '通過順の記録なし'


def _mats(h, i) -> list:
    """走る前にあった材料 [(種類 g=オッズ以上に来る s=売れすぎになりやすい n=どちらでもない, 言葉)]。i: AI の順位（0始まり）。"""
    from src.race_flags import tags_of
    m = [x for x in str(h.get('mt') or '').split('|') if x]
    o = [('g', GOOD_M['力上位'] + ('なのに前走で負けて人気落ち' if '前走負け' in m else ''))] if '力上位' in m else []
    if 'この場○' in m and i < 8:
        o.append(('g', GOOD_M['この場○']))
    o += [('n', re.sub(r'（.*?）', '', t)) for t, c in tags_of(h['g']) if c == 'g']
    return o + [('s', v) for k, v in SOLD_M.items() if k in m] + [('n', v) for k, v in ELSE_M.items() if k in m]


def _next(h, i) -> str:
    """来た穴馬の次走（120日以内）7,180頭の検証から。勝った馬と新馬は次に売れすぎ・AI5番手以内で2〜3着の馬はやや見直せる・ほかはオッズどおり。"""
    if '初出走' in str(h.get('mt') or ''):
        return '次は割引き'
    if h['f'] == 1:
        return '次は割引き'
    return '次も見直せる' if i < 5 else ''


def _longshots(rs):
    return [(r, i, h) for r in rs for i, h in enumerate(r['h']) if h['nk'] >= ANA]


def _ana_lines(rs) -> list:
    """穴馬の激走理由のまとめ。"""
    al = _longshots(rs)
    hit = [x for x in al if (x[2]['f'] or 99) <= 3]
    if not hit or not any('c4' in h or 'a' in h for _, _, h in hit):
        return []
    L = [f"・3着以内に来た6番人気以下は{len(hit)}頭（オッズどおりなら{sum(h['x3'] for _, _, h in al):.1f}頭）。うちAI5番手以内が{sum(i < 5 for _, i, _ in hit)}頭、6〜8番手が{sum(5 <= i < 8 for _, i, _ in hit)}頭"]
    how = {}
    for r, i, h in hit:
        how.setdefault(_how(h)[0], []).append(h['nm'])
    L.append('・来方: ' + '／'.join(f'{k} {len(how[k])}頭' for k in ('予想より前で運べた', '前で運んだ', '末脚', '流れ込み') if k in how))
    c = [h['c4'] <= .25 for _, _, h in hit if 'c4' in h]
    if len(c) >= 8:
        s = sum(c) / len(c) * 100
        L.append(f"　4角で前1/4にいたのは{s:.0f}%（ふだんの穴馬は{FRONT_USUAL}%）→ {'差しが届いた日' if s <= 35 else '前が残った日' if s >= 65 else 'ふだんどおり'}")
    for kd, lb in (('g', '毎年オッズ以上に来る材料'), ('s', '売れすぎになりやすい材料')):
        z = []
        for w in (GOOD_M if kd == 'g' else SOLD_M).values():
            v = [h for _, i, h in al if any(k == kd and t.startswith(w) for k, t in _mats(h, i))]
            if v:
                z.append(f"{w} {sum((h['f'] or 99) <= 3 for h in v)}/{len(v)}（{sum(h['x3'] for h in v):.1f}）")
        if z:
            L.append(f'・{lb}: ' + '／'.join(z))
    return L + ['-# 来た数/いた数（オッズどおりなら何頭か）']


def ana_list(rs: list) -> list:
    """来た穴馬を1頭ずつ: 来方・走る前にあった材料・次走。"""
    hit = [x for x in _longshots([r for r in rs if r]) if (x[2]['f'] or 99) <= 3]
    if not hit:
        return []
    L = ['**💣 来た穴馬、1頭ずつ**（6番人気以下で3着以内）']
    for r, i, h in sorted(hit, key=lambda x: (x[0]['rid'][:10], x[0]['R'], x[2]['f'])):
        m = _mats(h, i)
        g, o = [t for k, t in m if k == 'g'], [t for k, t in m if k != 'g']
        s = f"・{_name(r, True)} **{h['nm']}** {h['f']}着（{h['nk']}番人気 {h['o']:.1f}倍・AI{i + 1}番手） {_how(h)[1]}。"
        s += ('読めた材料: **' + '・'.join(g) + '**' + (f"、ほかに{'・'.join(o[:3])}" if o else '') if g else '材料: ' + '・'.join(o[:4]) if o else '走る前の材料は見当たらない') + '。'
        n = _next(h, i)
        L.append(s + (n + '。' if n else ''))
    return L + ['-# 次は割引き＝勝った穴馬と新馬で来た穴馬は、次走で売れすぎる（3年とも）／次も見直せる＝AI5番手以内で2〜3着だった穴馬（次走はややオッズ以上）／何も無ければオッズどおり', '']


def _bet_table(rs):
    ks = ['◎の単勝', '◎の複勝', '馬連 ◎→〇▲△☆', '三連複 ◎→〇▲△☆', '本線', '🎯狙い撃ち', '💥一発', '🎁三連単']
    L = ['```', _pad('', 20) + '的中    回収率']
    for k in ks:
        b = [x for r in rs for x in r['bets'] if x['k'] == k]
        if b:
            pts, hit = sum(x['n'] for x in b), sum(bool(x['c']) for x in b)
            L.append(f"{_pad(k, 20)}{f'{hit}/{len(b)}':<7}{sum(x['y'] for x in b) / pts:>5.0f}%")
    return L + ['```']


def text(rs: list, dates: list, tracks: list = None, total: dict = None, skipped: int = 0, weekend: bool = False) -> list:
    """rs: race() の結果・dates: ['2026-12-26'] → Discord に出す行のリスト。"""
    rs = [r for r in rs if r]
    s = summary(rs)
    ds = [datetime.date.fromisoformat(d) for d in dates]
    lb = '・'.join(f'{d.month}/{d.day}（{WD[d.weekday()]}）' for d in ds)
    vs = list(dict.fromkeys(r['v'] for r in rs))
    L = [f"📊 **{'土日のまとめ' if weekend else 'きょうの振り返り'}** {lb} {'・'.join(vs)} {s['n']}R", '-# 朝刊に出した印をそのまま採点。払戻は100円ずつ買った計算', '',
         f"**◎は{s['w']}勝・3着内{s['i3']}回（{s['n']}R）。{_verdict(s, rs)}。**", f"AIの見立ては{s['exp']:.1f}勝ぶん、1番人気は{s['fav']}勝。"]
    if skipped:
        L.append(f'⚠️ 結果か朝の印を読めなかった{skipped}Rは入っていない')
    if weekend and len(ds) > 1:
        for d in dates:
            x = [r for r in rs if r.get('d') == d]
            if x:
                n, w, i3, t, f = _g(x)
                L.append(f"・{WD[datetime.date.fromisoformat(d).weekday()]}曜 {n}R {w}勝・3着内{i3}回 単{t:.0f}% 複{f:.0f}%")
    h = _hits(rs, 5 if weekend else 3)
    if h:
        L += ['', '**🎉 いい当たり**'] + h
    L += ['', '**💴 買い方ごと**'] + _bet_table(rs)

    L.append('**◎の中身**')
    grp = [('1番人気の◎', [r for r in rs if r['h'][0]['nk'] == 1]), ('1番人気でない◎', [r for r in rs if r['h'][0]['nk'] != 1]),
           ('💰7倍以上の◎', [r for r in rs if r['h'][0]['o'] >= BIG and not r['debut'] and r['sf'] != '障'])]
    for nm, x in grp:
        if x:
            n, w, i3, t, f = _g(x)
            L.append(f'・{nm}: {n}戦{w}勝・3着内{i3}回　単{t:.0f}% 複{f:.0f}%')
    c = {}
    for r in rs:
        e = c.setdefault(r['v'] + r['sf'], [0, 0])
        e[0] += r['h'][0]['f'] == 1
        e[1] += 1
    L.append('・コース別: ' + '　'.join(f'{k} {a}/{b}' for k, (a, b) in c.items()))
    ch = [(r, r['pre']) for r in rs if r.get('pre')]
    if ch:
        fn = lambda r, n: next((f"{x['f']}着" if x['f'] else '中止' for x in r['h'] if x['no'] == n), '?')        # noqa: E731
        L.append('・直前に◎を替えた: ' + '、'.join(f"{_name(r, True)} {r['h'][0]['no']}番({fn(r, r['h'][0]['no'])})→{n}番({fn(r, n)})" for r, n in ch[:5]))
    t = _tag_lines(rs)
    if t:
        L += ['', '**🏷️ タグの答え合わせ**'] + t
    a = _ana_lines(rs)
    if a:
        L += ['', '**💣 穴馬の激走理由**'] + a
    L += ['', '**🔍 取りこぼし**'] + _miss_lines(rs)
    up = [(r['h'][i]['p'], r['h'][i]['m']) for r in rs for i in [_win(r)] if i is not None]
    a = sum(p > m for p, m in up)
    L.append(f'・勝ち馬により高い勝率を付けていたのは AI {a}R・オッズ {len(up) - a}R')
    if tracks:
        L += ['', '**🌱 馬場**（次の開催の予想に入る）'] + [f"・{x['v']}{x['s']}{'（' + x['b'] + '）' if x.get('b') else ''}: {x['gt']}・{x['ft']}" + (f"・{x['tm']}" if x.get('tm') else '') for x in tracks]
    if total and len(total) > 1:
        k = lambda q: sum(d[q] for d in total.values())                                              # noqa: E731
        n = k('n')
        L += ['', f"**📈 通算**（{min(total)[5:].replace('-', '/')}〜・{len(total)}日 {n}R） ◎ {k('w')}勝（見立て{k('exp'):.0f}勝・1番人気{k('fav')}勝）・3着内{k('i3') / n * 100:.0f}%　単{k('tan') / n:.0f}% 複{k('fuk') / n:.0f}%"]
    return L


def race_list(rs: list) -> list:
    """全レースの◎と勝ち馬。"""
    L, v = ['**📋 全レース**（◎の着順 → 勝ち馬）'], None
    for r in sorted((r for r in rs if r), key=lambda r: (r['rid'][:10], r['R'])):
        if r['v'] != v:
            v = r['v']
            L.append(f'**{v}**')
        h, i = r['h'][0], _win(r)
        if h['f'] == 1:
            L.append(f"{r['R']}R 🥇 ◎{h['nm']} {h['o']:.1f}倍")
        else:
            m = {2: '🥈', 3: '🥉'}.get(h['f'], f"{h['f']}着" if h['f'] else '中止')
            w = r['h'][i] if i is not None else None
            L.append(f"{r['R']}R {m} ◎{h['nm']}" + (f" → {w['nm']}（AI{i + 1}番手・{w['nk']}番人気 {w['o']:.1f}倍）" if w else ''))
    return L


# ─────────────────────────── HF Hub ───────────────────────────
def _hub(repo, tok, path, data=None):
    """data があれば書く、無ければ読む（無ければ None）。"""
    import json
    from huggingface_hub import HfApi, hf_hub_download
    if data is not None:
        HfApi(token=tok).upload_file(path_or_fileobj=json.dumps(data, ensure_ascii=False).encode('utf-8'), path_in_repo=path, repo_id=repo, repo_type='dataset', commit_message=f'振り返り {path}')
        return data
    try:
        with open(hf_hub_download(repo, path, repo_type='dataset', token=tok, force_download=True), encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        logger.info(f'{path} は読めない: {type(e).__name__}')
        return None


def load_snap(repo, tok, date, kind) -> dict:
    """odds_snap/<日付>_<時点>.csv → {レースID: [行…]}"""
    import pandas as pd
    from huggingface_hub import hf_hub_download
    try:
        d = pd.read_csv(hf_hub_download(repo, f'odds_snap/{date}_{kind}.csv', repo_type='dataset', token=tok, force_download=True), dtype={'レースID': str})
        return {k: g.to_dict('records') for k, g in d.groupby('レースID')}
    except Exception as e:
        logger.warning(f'振り返り: {kind} の記録を読めない: {type(e).__name__}')
        return {}
