"""読み物「きょうの物語」と、G1 の「全頭ひとこと物語」（表示専用・2026-12-23）。

予想（◎・勝率）には使わない。手元のレース結果（学習データの zip・2022年以降の JRA 全レース）と、馬柱の近5走（地方・海外の走）から
事実だけを拾って文章にする。書かないこと: 手元のデータでは言い切れないこと（2021年以前から走っている馬の通算など）、推測の心情。

  day_stories(results, date, edition) … {'lead': 話, 'sec': [{'t': 見出し, 'i': [話]}]}。話 = {h 見出し, s 本文, rc レース}
  field_lines(df, r, date)            … G1 の全頭 {馬番: {h, s}}

騎手・調教師の通算勝利数は career_base.csv（JRA 公式の通算から手元の勝ち数を引いた、2021年までの勝ち数。動かないので作り直さない）
＋手元の勝ち数。データが先週までなので、日曜の朝刊は土曜の勝ち分を track_days（src/track_bias.py）から足す。
"""
import csv
import logging
import os
import re
import zipfile

import pandas as pd

from src.names import clean, full
from src.utils import classify_race_class

logger = logging.getLogger('keiba_ebye')
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_ZIP = os.path.join(_ROOT, 'learning_data_perfect_tier.zip')
_BASE = os.path.join(_ROOT, 'career_base.csv')
_COLS = ['着順', '馬番', '馬名', '性齢', '騎手', '人気', '馬ID', 'レースID', '日付', '競馬場', '距離', '芝/ダート', 'レース名', '母', '調教師', '馬体重', '出走頭数']
_CLS = {0: '新馬', 1: '未勝利', 2: '1勝クラス', 3: '2勝クラス', 4: '3勝クラス', 5: 'オープン', 6: 'リステッド', 7: 'G3', 8: 'G2', 9: 'G1'}
_MEM = {}


# ─────────────────────────── 材料 ───────────────────────────
def load() -> pd.DataFrame:
    """手元の全レース（1頭1行）。zip が変わらない限り読み直さない。"""
    mt = os.path.getmtime(_ZIP)
    if _MEM.get('mt') != mt:
        with zipfile.ZipFile(_ZIP) as z:
            d = pd.read_csv(z.open(z.namelist()[0]), usecols=_COLS, dtype={'馬ID': str, 'レースID': str}, low_memory=False)
        _MEM.update(mt=mt, d=prep(d))
    return _MEM['d']


def prep(d: pd.DataFrame) -> pd.DataFrame:
    d = d.assign(D=pd.to_datetime(d['日付'], errors='coerce'), f=pd.to_numeric(d['着順'], errors='coerce'), id=d['馬ID'].astype(str).str.zfill(10),
                 J=d['騎手'].map(clean), T=d['調教師'].map(clean), R=d['レース名'].fillna('').astype(str), nk=pd.to_numeric(d['人気'], errors='coerce'))
    u = {n: classify_race_class(n) for n in d['R'].unique()}
    d['c'] = d['R'].map(u)
    d.loc[d['R'].str.contains('中山大障害|中山グランドジャンプ|中山グランドJ'), 'c'] = 9
    d['nn'] = pd.to_numeric(d['出走頭数'], errors='coerce')
    return d.sort_values(['D', 'レースID', '馬番'], kind='stable')


def short(name) -> str:
    """第67回宝塚記念(G1) → 宝塚記念 / 阪神ジュベナイルF(G1) → 阪神JF"""
    s = re.sub(r'^第\d+回\s*', '', re.sub(r'[(（][^()（）]*[)）]', lambda m: m.group(0) if re.search(r'[春秋]', m.group(0)) else '', str(name or ''))).strip()
    for a, b in (('東京優駿', '日本ダービー'), ('優駿牝馬', 'オークス'), ('朝日フューチュリティ', '朝日杯FS'), ('ジュベナイルフィリーズ', 'JF'), ('ジュベナイルF', 'JF'),
                 ('弥生賞ディープインパクト記念', '弥生賞'), ('報知弥生ディープ記念', '弥生賞'), ('ラジオN杯京都2歳S', '京都2歳S'), ('マイルチャンピオンS', 'マイルCS'), ('マイルチャンピオンシップ', 'マイルCS'), ('グランドジャンプ', 'グランドJ')):
        s = s.replace(a, b)
    return s


def ym(d, now) -> str:
    """日付を新聞の言い方に: 今年10月 / 去年12月 / 2023年6月"""
    k = now.year - d.year
    return f"{'今年' if k == 0 else '去年' if k == 1 else f'{d.year}年'}{d.month}月"


def ago(days) -> str:
    y = days / 365.25
    return f'{days:,}日ぶり' if y < 3 else f'{int(y + .1)}年ぶり'


def rname(q, now) -> str:
    """去年12月の有馬記念 / 今年10月の京都・未勝利"""
    c = int(q['c'])
    s = short(q['R'])
    plain = re.match(r'^[2-4２-４]歳|^障害[34]歳', s) or not s
    return f"{ym(q['D'], now)}の" + (f"{q['競馬場']}・{'障害' if '障害' in q['R'] else ''}{_CLS[c]}" if plain else s)


def course(q) -> str:
    s = {'芝': '芝', 'ダート': 'ダート'}.get(str(q['芝/ダート']), '障害')
    return f"{q['競馬場']}{s}{int(q['距離'])}m"


def _id(v) -> str:
    return str(v).split('.')[0].zfill(10)


def _p(r) -> float:
    try:
        v = float(r.get('勝率(AI予測)', 0))
        return v if v == v else 0.0
    except (TypeError, ValueError):
        return 0.0


def _mk(r) -> str:
    v = str(r.get('印', '') or '')
    return '' if v == 'nan' else v


class Horse:
    """1頭の戦績。g は今日より前の JRA の走（古い順）。"""

    def __init__(self, row, g, now, outside=()):
        self.row, self.now, self.nm = row, now, str(row['馬名'])
        self.g = g if g is not None else pd.DataFrame(columns=['D', 'f', 'c', 'J', 'R'])
        self.jk = clean(row.get('騎手'))
        m = re.match(r'([牡牝セ騸])\s*(\d+)', str(row.get('性齢', '')))
        self.sex, self.age = (m.group(1), int(m.group(2))) if m else ('', 0)
        self.out = [(pd.to_datetime(a, errors='coerce'), b, c, e) for a, b, c, e in (outside or [])]
        self.out = [x for x in self.out if x[0] == x[0] and x[0] < now]
        self.fin = self.g[self.g['f'].notna()]
        self.n = len(self.fin)
        # 2022年より前から走っている馬は通算を言えない: 手元で最初の走が新馬戦か、2022年以降に2歳を迎えた馬だけ「通算」と書く
        born = int(_id(row.get('馬ID'))[:4]) if _id(row.get('馬ID'))[:4].isdigit() else 0
        fg = _id(row.get('馬ID'))[4:6] == '19'
        self.whole = not fg and born >= 2020 or (len(self.g) > 0 and int(self.g['c'].iloc[0]) == 0)
        self.wins = self.fin[self.fin['f'] == 1]

    def streak(self, ok) -> int:
        k = 0
        for v in reversed(self.fin['f'].tolist()):
            if not ok(v):
                break
            k += 1
        return k


def _groups(d, ids) -> dict:
    return dict(tuple(d[d['id'].isin(ids)].groupby('id', sort=False)))


def _base() -> dict:
    with open(_BASE, encoding='utf-8') as f:
        return {(r['種別'], r['名前']): int(r['2021年まで']) for r in csv.DictReader(f)}


def _extra_wins(d, date, places) -> tuple:
    """データより後・今日より前の開催日の勝ち星 {(種別, 名前): 数}。そろっていなければ (None, 0)（節目の話は書かない）。"""
    last = d['D'].max()
    days = [x for x in pd.date_range(last + pd.Timedelta(days=1), date - pd.Timedelta(days=1)) if x.weekday() >= 5]
    out = {}
    from src import track_bias
    races = track_bias.load_cache()['races'] if days else {}
    for x in days:
        q = [r for r in races.values() if r['d'] == str(x.date())]
        if not q or any(sum(r['v'] == v for r in q) < 12 for v in {r['v'] for r in q} | set(places)):
            return None, 0
        for r in q:
            w = [t for t in r['top'] if t['f'] == 1]
            if not w or not all(t.get('j') for t in w):
                return None, 0
            for t in w:
                for k, v in (('騎手', t['j']), ('調教師', t['tr'])):
                    out[(k, clean(v))] = out.get((k, clean(v)), 0) + 1
    return out, len(days)


# ─────────────────────────── きょうの物語 ───────────────────────────
def day_stories(results: list, date, edition: str = 'morning', d: pd.DataFrame = None) -> dict:
    now = pd.Timestamp(date)
    ok = [r for r in results if r.get('df') is not None and len(r['df']) and '馬ID' in r['df'].columns]
    if not ok:
        return {}
    d = load() if d is None else d
    d = d[d['D'] < now]
    if d.empty or (now - d['D'].max()).days > 13:              # データが古いと連敗数などを間違える
        logger.warning('きょうの物語: 結果のデータが古いので作らない')
        return {}
    ids = {_id(i) for r in ok for i in r['df']['馬ID']}
    G = _groups(d, ids)
    H = []                                                        # (レース, 馬, AIの順位)
    for r in ok:
        o = r['df'].attrs.get('外の走') or {}
        for k, (_, row) in enumerate(r['df'].iterrows()):
            i = _id(row['馬ID'])
            H.append((r, Horse(row, G.get(i), now, o.get(i)), k))
    pool = {'再会': [], '記録室': [], '騎手と厩舎': [], '家族': []}
    for sec, fn in (('再会', _reunion), ('記録室', _records), ('家族', _family), ('騎手と厩舎', _partners)):
        try:
            pool[sec] += fn(H, d, now)
        except Exception as e:
            logger.warning(f'きょうの物語（{sec}）をスキップ: {type(e).__name__}: {e}')
    try:
        pool['騎手と厩舎'] += _milestones(H, d, now, edition)
    except Exception as e:
        logger.warning(f'きょうの物語（節目）をスキップ: {type(e).__name__}: {e}')
    return _layout(pool)


def _rc(r) -> str:
    return f"{r['place']}{r['num']}R"


def _cls(r) -> int:
    t = str(r.get('title', ''))
    return 9 if '中山大障害' in t or '中山グランド' in t else classify_race_class(t)


def _story(kind, score, h, s, r, who) -> dict:
    return {'kind': kind, 'score': score, 'h': h, 's': s, 'rc': _rc(r) if isinstance(r, dict) else str(r or ''), 'who': set(who)}


def _ai(h, k) -> str:
    """AI の印を一言（上位だけ）。"""
    m = _mk(h.row)
    return f'AIの印は{m}。' if m in ('◎', '〇', '▲') else ''


def _rec(h) -> str:
    w = len(h.wins)
    return f'{w}勝' if w else '未勝利'


def _reunion(H, d, now) -> list:
    """同窓会: 同じ新馬戦で一緒にデビューした馬が、今日また同じレースに出る。"""
    out = []
    by = {}
    for r, h, k in H:
        if len(h.g) and int(h.g['c'].iloc[0]) == 0 and pd.notna(h.g['f'].iloc[0]):
            by.setdefault((_rc(r), h.g['レースID'].iloc[0]), []).append((r, h, k))
    for (rc, deb), L in by.items():
        if len(L) < 2:
            continue
        r = L[0][0]
        q = L[0][1].g.iloc[0]
        days = (now - q['D']).days
        if days < 300:
            continue
        L.sort(key=lambda x: x[1].g['f'].iloc[0])
        hs = [x[1] for x in L]
        met = set.intersection(*[set(h.g['レースID'].iloc[1:]) for h in hs])
        nm = [h.nm for h in hs]
        a, b = hs[0], hs[-1]
        up = len(b.wins) >= max(2, len(a.wins) + 1)
        s = f"{q['D'].year}年{q['D'].month}月{q['D'].day}日、{course(q)}の新馬戦。" + '、'.join(f"{h.nm}は{int(h.g['f'].iloc[0])}着" for h in hs) + 'だった。'
        s += f"デビュー戦のあとも{len(met)}度顔を合わせている。" if met else f"それ以来{'、全員そろうのは' if len(hs) > 2 else '、'}{days:,}日ぶりに同じゲートへ。"
        if all(h.whole for h in hs):
            s += 'ここまで' + '、'.join(f"{h.nm}が{_rec(h)}" for h in hs) + '。'
            if up and len(hs) == 2:
                s += '出世したのは、あの日負けたほうだ。'
        head = f"{nm[0]}と{nm[1]}、{days // 365}年越しの再会" if len(nm) == 2 and days >= 365 else f"{'・'.join(nm)}、同じ新馬戦の{len(nm)}頭がそろう" if len(nm) > 2 else f"{nm[0]}と{nm[1]}、新馬戦以来の再会"
        if met and len(nm) == 2:
            head = f"{nm[0]}と{nm[1]}、デビュー戦からの縁"
        out.append(_story('同窓会', 3 + days / 365 + 1.5 * (len(nm) - 2) + .35 * _cls(r) + (1.2 if up else 0) - (.8 if met else 0), head, s, r, nm))
    return out


def _records(H, d, now) -> list:
    out = []
    for r, h, k in H:
        if h.n < 2:
            continue
        lose, last = h.streak(lambda v: v != 1), h.fin.iloc[-1]
        ow = any(x[3] == 1 for x in h.out)                          # 近5走に地方・海外の勝ちがある馬は連敗と言わない
        recent = [x for x in h.out if x[0] > last['D']]
        prev = f"前走は{recent[0][1]}で{recent[0][3]}着。" if recent and recent[0][3] else f"前走は{int(last['f'])}着。" if not recent else ''
        w = h.wins.iloc[-1] if len(h.wins) else None
        if not ow and w is not None:
            days = (now - w['D']).days
            if lose >= 15 or days >= 600:
                hot = _mk(h.row) in ('◎', '〇')
                hd = f"{h.nm}、{ago(days)}のJRA勝利へ" if hot or days >= 900 and lose < 30 else f'{h.nm}、{lose}連敗中でも走り続ける'
                s = f"JRAで最後に勝ったのは{rname(w, now)}。そこから{lose}連敗中の{h.age}歳。{prev}" + (_ai(h, k) or '')
                out.append(_story('連敗', 1 + min(lose, 30) / 10 + min(days, 1500) / 500 + (2.2 if hot else 0), hd, s, r, [h.nm]))
        n2 = int((h.fin['f'] == 2).sum())
        s2 = h.streak(lambda v: v == 2)
        if s2 >= 3 or (n2 >= 6 and n2 > 2 * len(h.wins)):
            hd = f'{h.nm}、{s2}戦続けて2着' if s2 >= 3 else f'2着が{n2}回、{h.nm}の銀メダル人生'
            s = (f"ここ{s2}走はすべて2着。" if s2 >= 3 else '') + (f'JRA通算{h.n}戦で' if h.whole else '2022年以降のJRAで') + f"勝ちは{len(h.wins)}つ、2着は{n2}回。{prev if s2 < 3 else ''}{_ai(h, k)}"
            out.append(_story('2着', 2 + .35 * n2 + 1.3 * max(0, s2 - 1), hd, s, r, [h.nm]))
        w1 = h.streak(lambda v: v == 1)
        if w1 >= 3 and not any(x[0] > h.fin['D'].iloc[-w1] and x[3] != 1 for x in h.out):
            nb = h.whole and w1 == len(h.g) and not h.out
            s = f"{'デビューから' if nb else ''}{w1}連勝中。{rname(h.fin.iloc[-w1], now)}から負けていない。{_ai(h, k)}"
            out.append(_story('連勝', 2.5 + .9 * w1 + (1.5 if nb else 0) + .2 * _cls(r), f"{h.nm}、{'無敗の' if nb else ''}{w1 + 1}連勝なるか", s, r, [h.nm]))
        yr = h.fin[(h.fin['D'] <= now - pd.Timedelta(days=330)) & (h.fin['D'] >= now - pd.Timedelta(days=460))]
        if len(yr) and _cls(r) >= 7 and int(yr['c'].iloc[-1]) <= 3 and h.age >= 4 and '障' not in str(h.row.get('芝/ダート')):
            z = yr.loc[(yr['D'] - (now - pd.Timedelta(days=365))).abs().idxmin()]
            s = f"1年前の今ごろは{_CLS[int(z['c'])]}にいた（{rname(z, now)}で{int(z['f'])}着）。そこから{len(h.wins[h.wins['D'] > z['D']])}勝を積み上げて{short(r.get('title'))}へ。{_ai(h, k)}"
            if len(h.wins[h.wins['D'] > z['D']]) >= 1:
                out.append(_story('出世', 3 + .6 * (_cls(r) - int(z['c'])), f"{h.nm}、1年で{_CLS[int(z['c'])]}から{_CLS[_cls(r)]}へ", s, r, [h.nm]))
    # 最年長・いちばん大きい馬と小さい馬
    old = sorted(H, key=lambda x: (-x[1].age, -x[1].n))
    if old and old[0][1].age >= 8:
        r, h, k = old[0]
        same = [x[1].nm for x in old[1:] if x[1].age == h.age]
        s = f"きょう走る馬でいちばん年上の{h.age}歳" + (f"（ほかに{'・'.join(same[:2])}{'など' if len(same) > 2 else ''}）" if same else '') + f"。{'これがJRA' if h.whole else '2022年以降だけでJRA'}{h.n + (1 if h.whole else 0)}戦{'目' if h.whole else 'を走ってきた'}。"
        if len(h.wins):
            s += f"最後の勝利は{rname(h.wins.iloc[-1], now)}。"
        out.append(_story('最年長', 2.4 + .5 * (h.age - 8), f'きょうの最年長は{h.nm}、{h.age}歳', s, r, [h.nm]))
    kg = []
    for r, h, k in H:
        m = re.match(r'(\d{3})', str(h.g['馬体重'].iloc[-1])) if len(h.g) else None
        if m:
            kg.append((int(m.group(1)), r, h))
    if len(kg) >= 40:
        a, b = max(kg, key=lambda x: x[0]), min(kg, key=lambda x: x[0])
        s = f"{a[2].nm}の前走の体重は{a[0]}kgで、きょう走る馬でいちばん重い。いちばん軽いのは{_rc(b[1])}の{b[2].nm}で{b[0]}kg。その差は{a[0] - b[0]}kg。"
        out.append(_story('体重', 1.6 + (a[0] - b[0] - 150) / 60, f'巨漢{a[2].nm}と小兵{b[2].nm}', s, a[1], [a[2].nm, b[2].nm]))
    return out


def _family(H, d, now) -> list:
    """きょうだい: 同じ母の子が同じ日に走る。"""
    by, out = {}, []
    for r, h, k in H:
        m = str(h.row.get('母', '') or '').strip()
        m = m if m not in ('', 'nan', '不明', 'None') else str(h.g['母'].iloc[-1]) if len(h.g) else ''
        if m and m not in ('nan', '不明'):
            by.setdefault(m, []).append((r, h, k))
    for m, L in by.items():
        if len({x[1].nm for x in L}) < 2:
            continue
        ages = [x[1].age for x in L]
        same = len({_rc(x[0]) for x in L}) == 1
        if len(set(ages)) < len(ages) or max(ages) - min(ages) > 12:       # 同い年＝母が同じ名前の別の馬
            continue
        L.sort(key=lambda x: -x[1].age)
        a, b = L[0], L[-1]
        rel = {'牝': '姉'}.get(a[1].sex, '兄') + {'牝': '妹'}.get(b[1].sex, '弟')
        s = f"母は{m}。" + '、'.join(f"{'' if same else _rc(x[0]) + 'に'}{x[1].nm}（{x[1].age}歳{f'・父{sr}' if (sr := re.sub(r'(?<=[ァ-ヶー])[A-Za-z].*$', '', str(x[1].row.get('父', '')))) not in ('nan', '不明', '') else ''}{f'・{len(x[1].wins)}勝' if len(x[1].wins) and x[1].whole else ''}）" for x in L)
        s += 'が同じレースでぶつかる。' if same else 'が登場する。'
        best = max(L, key=lambda x: (_cls(x[0]), _p(x[1].row)))
        hd = f"{a[1].nm}と{b[1].nm}、{rel}対決" if same else f"{a[1].nm}と{b[1].nm}、同じ日に走る{rel}" if len(L) == 2 else f'{m}の子が{len(L)}頭、同じ日に走る'
        out.append(_story('きょうだい', (6 if same else 1.5) + .25 * sum(_cls(x[0]) for x in L) + 1.5 * (len(L) - 2) + 2 * max(_p(x[1].row) for x in L), hd, s, best[0], [x[1].nm for x in L]))
    return out


def _partners(H, d, now) -> list:
    """騎手と馬の縁: 元相棒との対決・久しぶりのコンビ・ずっと同じ騎手。"""
    out = []
    ride = {(_rc(r), h.jk): h for r, h, k in H}
    for r, h, k in H:
        if h.n < 3 or not h.jk:
            continue
        g = h.fin
        pj = g['J'].iloc[-1]
        on = g[g['J'] == h.jk]
        if h.out and h.out[0][0] > g['D'].iloc[-1]:                # 前走が地方・海外なら、前走の騎手は手元に無い
            continue
        if pj != h.jk:
            x, own = ride.get((_rc(r), pj)), g[g['J'] == pj]
            w = int((own['f'] == 1).sum())
            if x is not None and w >= 1:
                lw = own[own['f'] == 1].iloc[-1]
                s = f"{h.nm}の前走まで手綱を取り、{rname(lw, now)}など{w}勝を挙げた{full(pj)}が、きょうは{x.nm}に乗る。" if w > 1 else f"{h.nm}で{rname(lw, now)}を勝ち、前走も乗っていた{full(pj)}が、きょうは{x.nm}に乗る。"
                s += f"{h.nm}の鞍上は{full(h.jk)}{'（初コンビ）' if not len(on) and h.whole else ''}。"
                pair = sum(1 for z in (h, x) if _mk(z.row) in ('◎', '〇', '▲'))
                out.append(_story('元相棒', 2.2 + .5 * w + .3 * _cls(r) + .8 * pair, f"{full(pj)}、勝たせた{h.nm}と敵同士", s, r, [h.nm, x.nm, pj]))
            if len(on):
                gap = len(g) - 1 - g['J'].tolist()[::-1].index(h.jk)
                back = len(g) - 1 - gap
                won = on[on['f'] == 1]
                best = len(won) == len(h.wins) and len(g) - len(on) >= 4
                if back >= 4 and len(won) and (best or len(won) >= 2):
                    z = on.iloc[-1]
                    s = f"{full(h.jk)}が{back + 1}戦ぶりに{h.nm}に乗る。前に組んだのは{rname(z, now)}で{int(z['f'])}着。このコンビは{'' if h.whole else '2022年以降'}{len(on)}戦{len(won)}勝、ほかの騎手では{len(g) - len(on)}戦{len(h.wins) - len(won)}勝。{_ai(h, k)}"
                    out.append(_story('再コンビ', 2.2 + .5 * len(won) + .12 * back + .25 * _cls(r) + (1.5 if best else 0), f"{h.nm}の背中に{full(h.jk)}が帰ってくる", s, r, [h.nm, h.jk]))
        elif h.whole and len(on) == h.n and h.n >= 12:
            s = f"デビューから{h.n}戦、JRAではすべて{full(h.jk)}が乗ってきた。きょうが{h.n + 1}戦目。ここまで{_rec(h)}。{_ai(h, k)}"
            out.append(_story('一筋', 2.5 + .14 * h.n + .2 * _cls(r), f"{h.nm}と{full(h.jk)}、{h.n + 1}戦目も同じ二人", s, r, [h.nm, h.jk]))
    # 今年いちばん勝っている騎手と厩舎の組
    y = d[(d['D'].dt.year == now.year) & (d['f'] == 1)]
    c = y.groupby(['J', 'T']).size().sort_values(ascending=False)
    if now.month >= 4 and len(c) and c.iloc[0] >= 10:
        for (j, t), n in c.head(3).items():
            L = [(r, h, k) for r, h, k in H if h.jk == j and clean(h.row.get('調教師')) == t]
            if L:
                b = max(L, key=lambda x: _p(x[1].row))
                rk = 'いちばん' if n == c.iloc[0] else f'{int((c > n).sum()) + 1}番目に'
                s = f"騎手と厩舎の組み合わせで、今年JRAで{rk}多く勝っている（先週まで{n}勝）。きょうは{_rc(b[0])}の{b[1].nm}{f'など{len(L)}頭' if len(L) > 1 else ''}で組む。{_ai(b[1], b[2])}"
                out.append(_story('黄金コンビ', 2.6 + n / 12, f'{full(j)}と{full(t)}厩舎、今年{n}勝の名コンビ', s, b[0], [j, t]))
                break
    return out


def _milestones(H, d, now, edition) -> list:
    """騎手・調教師の節目とリーディング争い。勝ち数は公式と同じになるときだけ書く。"""
    add, late = _extra_wins(d, now, {r['place'] for r, _, _ in H})
    if add is None or edition != 'morning':
        return []
    out, base, w = [], _base(), d[d['f'] == 1]
    asof = 'きのうまで' if late else '先週まで'
    for kind, col in (('騎手', 'J'), ('調教師', 'T')):
        rides = {}
        for r, h, k in H:
            n = h.jk if kind == '騎手' else clean(h.row.get('調教師'))
            if n:
                rides.setdefault(n, []).append((r, h, k))
        tot, yr = w[col].value_counts(), w[w['D'].dt.year == now.year][col].value_counts()
        Y = {n: int(yr.get(n, 0)) + add.get((kind, n), 0) for n in set(yr.index) | {k[1] for k in add if k[0] == kind}}
        unit = '鞍に乗る' if kind == '騎手' else '頭を出す'
        for n, L in rides.items():
            b = max(L, key=lambda x: _p(x[1].row))
            p = _p(b[1].row)
            tail = f"きょうは{len(L)}{unit}。" + (f"勝率がいちばん高いのは{_rc(b[0])}の{b[1].nm}（{p * 100:.0f}%）。" if p >= .08 else '')
            who, disp = [n], full(n) + ('' if kind == '騎手' else '調教師')
            if (kind, n) in base:
                c = base[(kind, n)] + int(tot.get(n, 0)) + add.get((kind, n), 0)
                step = 100 if c >= 100 else 50
                goal = (c // step + 1) * step
                left = goal - c
                if c >= 30 and left <= min(3, len(L)):
                    out.append(_story('節目', 4.4 - .9 * left + 3 * p + (1.5 if goal % 500 == 0 else 0) + (.8 if kind == '騎手' else 0), f"{disp}、JRA通算{goal:,}勝にあと{left}つ", f"{asof}のJRA通算は{c:,}勝。{tail}", b[0], who))
            y = Y.get(n, 0)
            goal = 100 if 97 <= y < 100 else 50 if 47 <= y < 50 and kind == '騎手' else 200 if 197 <= y < 200 else 0
            if goal and goal - y <= len(L):
                out.append(_story('節目', 4.2 - .7 * (goal - y) + 3 * p + (1.2 if goal >= 100 else 0), f"{disp}、今年{goal}勝にあと{goal - y}つ", f"{asof}の今年のJRA勝利数は{y}勝。{tail}", b[0], who))
        # リーディング争い（どちらも今日乗る・3勝差以内）
        if now.month >= 6:
            top = sorted(Y.items(), key=lambda x: -x[1])[:10]
            for i in range(min(7, len(top) - 1)):
                (a, x), (b, z) = top[i], top[i + 1]
                if a in rides and b in rides and x - z <= 3:
                    rk = sum(1 for _, v in Y.items() if v > x) + 1
                    s = f"今年のJRAの勝利数は{asof}{full(a)}が{x}、{full(b)}が{z}。" + (f'並んで{rk}位。' if x == z else '')
                    s += f"きょうは{full(a)}が{len(rides[a])}{'鞍' if kind == '騎手' else '頭'}、{full(b)}が{len(rides[b])}{'鞍' if kind == '騎手' else '頭'}。"
                    best = max(rides[a] + rides[b], key=lambda q: _p(q[1].row))
                    s += f"両{'騎手' if kind == '騎手' else '厩舎'}でいちばん勝率が高いのは{_rc(best[0])}の{best[1].nm}（{_p(best[1].row) * 100:.0f}%）。"
                    out.append(_story('リーディング', 5.4 - .45 * i - .35 * (x - z) + (.6 if now.month == 12 else 0) - (0 if kind == '騎手' else .8),
                                      f"{'リーディング' if kind == '騎手' else '調教師リーディング'}{rk}位争い、{full(a)}と{full(b)}が{f'{x - z}勝差' if x > z else '同数'}", s, best[0], [a, b]))
    return out


_MAXK = {'同窓会': 3, '連敗': 2, '2着': 1, '連勝': 1, '出世': 1, '最年長': 1, '体重': 1, 'きょうだい': 2, '元相棒': 1, '再コンビ': 1, '一筋': 1, '黄金コンビ': 1, '節目': 2, 'リーディング': 1}
_MAXS = {'再会': 3, '記録室': 4, '騎手と厩舎': 5, '家族': 2}


def _layout(pool) -> dict:
    """話を選ぶ: 点の高い順に、同じ種類・同じレース・同じ主役が続かないように。いちばん点の高い話を一番上に。"""
    used, kinds, rcs, sec = set(), {}, {}, {}
    for score, s, x in sorted(((x['score'], s, x) for s, L in pool.items() for x in L), key=lambda q: (-q[0], q[2]['h'])):
        if x['who'] & used or kinds.get(x['kind'], 0) >= _MAXK[x['kind']] or len(sec.get(s, [])) >= _MAXS[s] or rcs.get(x['rc'], 0) >= 2:
            continue
        used |= x['who']
        kinds[x['kind']] = kinds.get(x['kind'], 0) + 1
        rcs[x['rc']] = rcs.get(x['rc'], 0) + 1
        sec.setdefault(s, []).append(x)
    al = [x for L in sec.values() for x in L]
    if not al:
        return {}
    lead = max(al, key=lambda x: x['score'])
    pub = lambda x: {k: x[k] for k in ('h', 's', 'rc')}                                       # noqa: E731
    order = ('騎手と厩舎', '再会', '記録室', '家族')
    return {'lead': pub(lead), 'sec': [{'t': s, 'i': [pub(x) for x in sec[s] if x is not lead]} for s in order if any(x is not lead for x in sec.get(s, []))]}


# ─────────────────────────── G1 の全頭ひとこと物語 ───────────────────────────
def _same_race(q, title, now) -> bool:
    a, b = short(q['R']), short(title)
    dm = abs((q['D'].month - now.month + 6) % 12 - 6)
    return a[:2] == b[:2] and ('大障害' in a) == ('大障害' in b) and dm <= 1 and int(q['c']) == 9


_LOCAL = ('門別', '盛岡', '水沢', '浦和', '船橋', '大井', '川崎', '金沢', '笠松', '名古屋', '園田', '姫路', '高知', '佐賀', '帯広')


def _kind(hd) -> str:
    """見出しの型（同じ型が並ばないように数える）。"""
    for k in ('の勝ち馬', 'と初コンビ', 'が戻ってきた', 'を勝利', 'ひとすじ', '帰り', '全敗', '全勝', '度目の対決'):
        if hd.endswith(k):
            return k
    return 'コンビ勝' if re.search(r'と\d+勝$', hd) else re.sub(r'^前走は.*', '前走は', re.sub(r'[\d,]+', '#', hd))


def _facts(h, r, now, mates) -> list:
    """1頭の話の種 [(束, 点, 見出し, 文, 触れたレースID, 必ず書くか)]。束: 'past' 来歴 / 'now' いま。"""
    F, g, fin, title = [], h.g, h.fin, short(r.get('title'))
    add = lambda b, p, hd, s, ref=(), must=False: F.append((b, p, hd, s, {str(x) for x in ref}, must))                                         # noqa: E731
    if not len(fin):
        return F
    last = fin.iloc[-1]
    jump = '障' in str(h.row.get('芝/ダート', ''))
    ww = h.wins
    G1w = ww[ww['c'] == 9]
    Gw = ww[ww['c'] >= 7]
    def lg(x):                                                      # 天皇賞(春)・小倉JS（2回）。新しい順
        v = [short(q) for q in x['R'].tolist()[::-1]]
        u = list(dict.fromkeys(v))
        return '・'.join(q + (f'（{v.count(q)}回）' if v.count(q) > 1 else '') for q in u[:4]) + ('など' if len(u) > 4 else '')
    rid = lambda x: x['レースID'].tolist() if isinstance(x, pd.DataFrame) else [x['レースID']]     # noqa: E731
    first = sum(1 for m in mates if not (m.fin['c'] == 9).any())     # G1 が初めての馬の数
    since = '' if h.whole or _id(h.row.get('馬ID'))[4:6] == '19' else '2022年以降で'
    seen = h.n + len(h.out) <= 5                                     # 馬柱の近5走で全部見えている（地方・海外の実績の見落としが無い）
    # このレースとの縁
    same = fin[[_same_race(q, r.get('title'), now) for _, q in fin.iterrows()]]
    if len(same):
        z = same.iloc[-1]
        yy = now.year - z['D'].year
        lab = {1: '去年', 2: 'おととし'}.get(yy, f"{z['D'].year}年")
        if (same['f'] == 1).any():
            q = same[same['f'] == 1].iloc[-1]
            y1 = {1: '去年', 2: 'おととし'}.get(now.year - q['D'].year, f"{q['D'].year}年")
            add('past', 10, '去年の覇者' if y1 == '去年' else f'{y1}の覇者', f"{y1}のこのレースを{int(q['nk'])}番人気で勝った。" if q['nk'] == q['nk'] else f'{y1}のこのレースの勝ち馬。', rid(q), True)
        else:
            add('past', 7 if int(z['f']) <= 3 else 5.5, f"{lab}は{int(z['f'])}着" if int(z['f']) > 3 else f"{lab}{int(z['f'])}着の忘れ物", f"{title}は{len(same) + 1}度目。" + '、'.join(f"{ {1: '去年', 2: 'おととし'}.get(now.year - q['D'].year, str(q['D'].year) + '年')}は{int(q['f'])}着" for _, q in same.iloc[::-1].iterrows()) + 'だった。', rid(same))
    # G1 の実績
    if len(G1w):
        n = len(G1w)
        add('past', 7.5 + min(n, 3) * .5, f'{short(G1w["R"].iloc[-1])}を{n}度勝った馬' if n > 1 and G1w['R'].map(short).nunique() == 1 else f'JRAのG1を{n}つ勝った馬' if n > 1 else f'{short(G1w["R"].iloc[-1])}の勝ち馬', f"{lg(G1w)}を勝っている。" if n > 1 else f"{rname(G1w.iloc[-1], now)}を制したG1馬。", rid(G1w), 2 if n > 1 else 1)
    g1 = fin[fin['c'] == 9]
    if not len(G1w) and len(g1):
        b = int(g1['f'].min())
        q = g1[g1['f'] == b].iloc[-1]
        n2 = int((g1['f'] == 2).sum())
        if n2 >= 2:
            add('past', 8, f'JRAのG1で2着が{n2}回', f"JRAのG1では{lg(g1[g1['f'] == 2])}で2着。", rid(g1[g1['f'] == 2]), True)
        else:
            add('past', 5.5 if b <= 3 else 3.6, f'{len(g1) + 1}度目のJRA・G1' if h.whole else 'G1の壁に挑む', f"{since}JRAのG1は{len(g1)}戦して最高が{rname(q, now)}の{b}着。" if len(g1) > 1 else f"JRAのG1は{rname(q, now)}（{b}着）に続いて2度目。", rid(q))
    elif not len(g1) and h.whole and h.n > 1 and not any(_g1(x[2]) for x in h.out):
        add('past', 5.2 if first * 2 <= len(mates) else 1.5, 'はじめてのG1' if seen else 'JRAのG1は初めて', f"{'' if seen else 'JRAの'}G1はこれが初めて。ここまでJRAで{h.n}戦{len(ww)}勝。")
    if h.whole and h.n == 1 and not h.out:
        q = last
        add('past', 5.6, 'キャリア1戦でG1へ', f"きょうが2戦目。{ym(q['D'], now)}の{course(q)}の新馬戦を{int(q['nk'])}番人気で{'勝ったばかり' if q['f'] == 1 else str(int(q['f'])) + '着'}。" if q['nk'] == q['nk'] else 'きょうが2戦目。', rid(q), True)
    if len(Gw) and not len(G1w):
        q = Gw.iloc[-1]
        add('past', 5 + .3 * len(Gw), f"JRA重賞{len(Gw)}勝" if len(Gw) > 1 else f"{short(q['R'])}の勝ち馬", f"JRAの重賞は{lg(Gw)}を勝っている。" if len(Gw) > 1 else f"{rname(q, now)}を{int(q['nk'])}番人気で勝っている。" if q['nk'] == q['nk'] else f"{rname(q, now)}を勝っている。", rid(Gw))
    elif not len(Gw) and h.whole and h.age >= 3 and not h.out:
        gg = fin[fin['c'] >= 7]
        if len(gg) >= 4:
            add('past', 4.8, '重賞未勝利で大舞台へ', f"JRAの重賞は{len(gg)}戦して未勝利、最高は{rname(gg[gg['f'] == gg['f'].min()].iloc[-1], now)}の{int(gg['f'].min())}着。")
    # 出世・連勝・連敗
    if h.age >= 3 and not jump:
        yr = fin[(fin['D'] <= now - pd.Timedelta(days=320)) & (fin['D'] >= now - pd.Timedelta(days=430))]
        if len(yr) and int(yr['c'].iloc[-1]) <= 4:
            z = yr.loc[(yr['D'] - (now - pd.Timedelta(days=365))).abs().idxmin()]
            add('past', 6.6 - .5 * int(z['c']) + (.8 if len(g1) <= 2 else 0), f"1年前は{_CLS[int(z['c'])]}", f"1年前はまだ{_CLS[int(z['c'])]}にいた（{rname(z, now)}で{int(z['f'])}着）。", rid(z))
    if h.whole and h.n > 1 and int(g['c'].iloc[0]) == 0 and pd.notna(g['f'].iloc[0]):
        q, f = g.iloc[0], int(g['f'].iloc[0])
        k = next((i for i, v in enumerate(fin['f'].tolist()) if v == 1), None)
        if f >= 6:
            add('past', 4.4 + .1 * f, f'デビュー戦は{f}着', f"{rname(q, now).replace('・新馬', 'の新馬戦')}は{f}着。" + (f'JRA初勝利は{k + 1}戦目。' if k else ''), rid(q))
        else:
            add('past', 3.0, 'デビュー戦を勝った馬' if f == 1 else f'{k + 1}戦目で初勝利' if k else f'新馬戦は{f}着', f"{ym(q['D'], now)}の{course(q)}でデビューして{f}着。" + (f'JRA初勝利は{k + 1}戦目。' if k else ''), rid(q))
    w1 = h.streak(lambda v: v == 1)
    if w1 >= 2 and not any(x[0] > fin['D'].iloc[-w1] and x[3] != 1 for x in h.out):
        nb = h.whole and w1 == len(g)
        add('now', 6 + .8 * w1 + (2 if nb else 0), f"{'無敗' if nb else ''}{w1}連勝中", f"{'デビューから' if nb else ''}{w1}連勝でここへ来た。", rid(last))
    lose = h.streak(lambda v: v != 1)
    if len(ww) and lose >= 5 and not any(x[3] == 1 for x in h.out):
        w = ww.iloc[-1]
        add('now', 4.6 + .12 * lose, f"JRAで{(now - w['D']).days:,}日勝っていない" if (now - w['D']).days >= 365 else f'JRAで{lose}戦勝ちなし', f"JRAで最後に勝ったのは{rname(w, now)}。", rid(w))
    s2 = h.streak(lambda v: v == 2)
    if s2 >= 2:
        add('now', 6.2 + s2, f'{s2}戦続けて2着', f'ここ{s2}走は続けて2着。')
    # 近走
    rec = [x for x in h.out if x[0] > last['D']]
    if rec:
        x = rec[0]
        add('now', 5.8 if x[3] else 4.5, f"{x[1] if x[1] in _LOCAL else short(x[2])}帰り", f"前走は{x[1]}の{short(x[2])}" + (f"で{x[3]}着。" if x[3] else '。'))
    else:
        gap = (now - last['D']).days
        lr = _CLS[int(last['c'])] if re.match(r'^[2-4２-４]歳|^障害', short(last['R'])) else short(last['R'])
        t, lf, ln = f"前走の{lr}は", int(last['f']), last['nk']
        if h.n == 1:
            pass
        elif lf == 1:
            add('now', 4.9, f'前走で{lr}を勝利' if int(last['c']) >= 5 else '勝って勢いに乗る', t + (f"{int(ln)}番人気で1着。" if ln == ln else '1着。'), rid(last))
        elif ln <= 2 and lf >= 5:
            add('now', 5, '人気を裏切った前走から', t + f"{int(ln)}番人気で{lf}着。", rid(last))
        elif ln >= 8 and lf <= 3:
            add('now', 5.1, f'前走は{int(ln)}番人気で{lf}着', t + f"{int(ln)}番人気で{lf}着に食い込んだ。", rid(last))
        else:
            add('now', 2.6, '前走はあと一歩' if lf == 2 else f'前走は{lr}{lf}着', t + f"{lf}着。", rid(last))
        if gap >= 150:
            add('now', 5.3, f'{round(gap / 30)}カ月ぶりの実戦', f"{rname(last, now)}以来、{gap}日ぶりの出走。", rid(last))
    # 騎手
    if h.jk and '○' not in h.jk and h.jk != '不明':
        on = fin[fin['J'] == h.jk]
        J = full(h.jk)
        if not len(on):
            if h.whole:
                pj = full(last['J'])
                add('now', 3.4, f'{J}と初コンビ', f"{J}が乗るのは初めて{f'（前走は{pj}）' if not rec else ''}。")
        elif h.whole and len(on) == h.n and h.n >= 5:
            add('now', 5.6 + .08 * h.n, f'{J}ひとすじ', f"JRAでの{h.n}戦すべてに{J}が乗ってきた。")
        elif last['J'] != h.jk and not rec:
            z = on.iloc[-1]
            w = int((on['f'] == 1).sum())
            add('now', 3.6 + .5 * min(w, 4), f'{J}が戻ってきた', f"{J}とは{rname(z, now)}（{int(z['f'])}着）以来" + (f"。コンビで{len(on)}戦{w}勝。" if w else 'のコンビ。'), rid(z))
        elif len(on) >= 4 and (on['f'] == 1).sum() >= 2:
            add('now', 4.1 + .25 * int((on['f'] == 1).sum()), f'{J}と{int((on["f"] == 1).sum())}勝', f"{J}とのコンビで{len(on)}戦{int((on['f'] == 1).sum())}勝。")
    # メンバーとの縁: 同じ新馬戦・きょうだい
    for m in mates:
        if m is h or not len(m.g):
            continue
        if h.whole and int(g['c'].iloc[0]) == 0 and g['レースID'].iloc[0] == m.g['レースID'].iloc[0] and pd.notna(g['f'].iloc[0]) and pd.notna(m.g['f'].iloc[0]):
            add('now', 8, f'{m.nm}と同じ新馬戦', f"{m.nm}とは{ym(g['D'].iloc[0], now)}の新馬戦（{course(g.iloc[0])}）が同じ。あの日は{int(g['f'].iloc[0])}着、相手は{int(m.g['f'].iloc[0])}着。", rid(g.iloc[0]))
    # 何度も戦ってきた相手（3戦以上）
    riv = []
    for m in mates:
        if m is not h and len(m.fin):
            q = fin[['レースID', 'f']].merge(m.fin[['レースID', 'f']], on='レースID')
            if len(q) >= 3:
                riv.append((len(q), int((q['f_x'] < q['f_y']).sum()), m.nm))
    if riv:
        n, w, m = max(riv, key=lambda x: (x[0], abs(x[1] * 2 - x[0]), x[2]))
        t = f'{m}に{n}戦全敗' if w == 0 else f'{m}に{n}戦全勝' if w == n else f'{m}と{n + 1}度目の対決'
        add('now', 5.1 + .3 * n + (.6 if w in (0, n) else 0), t, f"{m}とは{n}度戦って" + ('一度も先着していない。' if w == 0 else 'すべて先着している。' if w == n else f'先着したのは{w}度。'))
    sx = [m for m in mates if m.sex == '牝']
    if h.sex == '牝' and len(sx) == 1 and len(mates) >= 8:
        add('now', 7.5, '紅一点', '出走馬でただ1頭の牝馬。')
    ag = sorted((m.age for m in mates), reverse=True)
    if len(ag) > 1 and h.age == ag[0] > ag[1] and h.age >= 6:
        add('now', 6.5, f'最年長の{h.age}歳', f'出走馬でいちばん年上の{h.age}歳。')
    yg = [m for m in mates if m.age == 3]
    if h.age == 3 and len(yg) == 1 and ag[0] > 3:
        add('now', 6.8, 'ただ1頭の3歳', '古馬に交じってただ1頭の3歳馬。')
    w0, w9 = (re.match(r'(\d{3})', str(v)) for v in (g['馬体重'].iloc[0], g['馬体重'].iloc[-1]))
    if h.whole and w0 and w9 and int(w9.group(1)) - int(w0.group(1)) >= 40:
        add('past', 4.9, f'{int(w9.group(1)) - int(w0.group(1))}kg大きくなった', f"デビュー戦は{w0.group(1)}kg、前走は{w9.group(1)}kg。")
    v = fin['競馬場'].nunique()
    if v >= 8:
        add('past', 4.6, f'{v}場を回った旅人', f'JRAの10場のうち{v}場で走ってきた。')
    return F


def _g1(name) -> bool:
    return classify_race_class(name) == 9


def field_lines(df, r, date, d: pd.DataFrame = None) -> dict:
    """G1 の全頭に、見出し＋2つの文。見出しと話の種類はなるべく重ならないようにする。"""
    now = pd.Timestamp(date)
    d = load() if d is None else d
    d = d[d['D'] < now]
    if d.empty or (now - d['D'].max()).days > 13 or '馬ID' not in df.columns:
        return {}
    ids = [_id(i) for i in df['馬ID']]
    G, o = _groups(d, set(ids)), df.attrs.get('外の走') or {}
    hs = [Horse(row, G.get(i), now, o.get(i)) for i, (_, row) in zip(ids, df.iterrows())]
    out, usedh, kinds = {}, set(), {}
    for h in hs:
        try:
            F = _facts(h, r, now, hs)
        except Exception as e:
            logger.warning(f'ひとこと物語をスキップ {h.nm}: {type(e).__name__}: {e}')
            F = []
        key = lambda x: _kind(x[2])                                                            # noqa: E731
        sc = lambda x: x[1] - .9 * kinds.get(key(x), 0) - (3 if x[2] in usedh else 0)          # noqa: E731
        F.sort(key=lambda x: -sc(x))
        if not F:
            m = re.search(r'国際レーティング[^。]*', str(h.row.get('血統メモ', '') or ''))
            x = h.out[0] if h.out else None
            s = (f"前走は{x[1]}の{short(x[2])}" + (f'で{x[3]}着。' if x[3] else '。') if x else '') + (m.group(0) + '。' if m else '')
            no = int(float(h.row['馬番']))
            fg = _id(h.row['馬ID'])[4:6] == '19'
            loc = x and x[1] in _LOCAL
            out[no] = {'h': '海の向こうからの挑戦者' if fg else f'{x[1]}からの挑戦' if loc else 'JRAで初めて走る', 's': s or 'JRAで走るのは初めて。'}
            continue
        a = F[0]
        rest = [x for x in F[1:] if not (x[4] & a[4])]                # 同じレースの話を2度書かない
        must = next((x for x in F[1:] if x[5] and (not a[5] or x[5] == 2)), None)                 # G1勝ちなどは見出しにならなくても書く
        b = must or next((x for x in rest if x[0] != a[0] and x[1] >= 2.5), None) or next(iter(rest), None)
        usedh.add(a[2])
        for x in (a, b):
            if x:
                kinds[key(x)] = kinds.get(key(x), 0) + 1
        s = [a[3]] + ([b[3]] if b else [])
        m = re.search(r'国際レーティング[^。]*', str(h.row.get('血統メモ', '') or ''))
        if m and _id(h.row['馬ID'])[4:6] == '19':                       # 海外馬はレーティングを必ず書く
            s = [a[3], m.group(0) + '。']
        elif a[0] == 'now' and b and b[0] == 'past':
            s = s[::-1]
        out[int(float(h.row['馬番']))] = {'h': a[2], 's': ''.join(s)}
    return out
