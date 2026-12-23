"""重賞ガイド（朝刊の重賞カードだけに付ける解説・表示専用）。2026-12-19

勝率・◎・EV には一切使わない。書くことはすべて res_df の値と、学習データから作った2つの表
（grade_history.csv / course_style.csv・build_race_flags.py が毎週作る）から literal に組み立てる。
新しい推定はしないので、書いてあることは必ず数字で裏が取れる。

  build_grade_notes(df, ritem) -> dict | None
    {'pace': [行], 'horses': [{'h': 見出し, 'l': [行]}], 'trend': [行], 'look': [行]}
"""
import math
import os
import re
from datetime import datetime

from src.names import full

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GRADE_CSV = os.path.join(ROOT, 'grade_history.csv')
CSTYLE_CSV = os.path.join(ROOT, 'course_style.csv')
GRADES = ('G1', 'G2', 'G3')
N_HORSES = 5
_cache = {}


def _tables():
    if 'g' not in _cache:
        import pandas as pd
        try:
            _cache['g'] = pd.read_csv(GRADE_CSV, dtype={'レースID': str})
        except Exception:
            _cache['g'] = None
        try:
            _cache['c'] = pd.read_csv(CSTYLE_CSV)
        except Exception:
            _cache['c'] = None
    return _cache['g'], _cache['c']


def _f(v):
    try:
        v = float(v)
        return None if math.isnan(v) else v
    except (TypeError, ValueError):
        return None


def _norm(name: str) -> str:
    """'第77回朝日フューチュリティ(G1)' → '朝日フューチュリティ'。"""
    s = re.sub(r'^第\d+回', '', str(name or ''))
    s = re.sub(r'[(（][^)）]*[)）]', '', s)
    return re.sub(r'\s+', '', s)


def _common_prefix(a: str, b: str) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def past_editions(title: str, date: str, track: str, dist, years: int = 4) -> list:
    """同じレースの過去の回。名前の表記が揺れる（'朝日杯FS' と '朝日フューチュリティ'）ので、
    同じ芝ダ・距離・前後21日の中で名前の頭が一番長く一致するもの（2文字以上）を各年1つ選ぶ。
    戻り値: [{'year','venue','name','top': [(着順, 馬名, 人気, 脚質, 枠番), ...]}]（新しい順）"""
    g, _ = _tables()
    if g is None or not title:
        return []
    try:
        d0 = datetime.strptime(str(date)[:10].replace('/', '-'), '%Y-%m-%d')
    except Exception:
        return []
    key = _norm(title)
    x = g[(g['芝/ダート'] == track) & (g['距離'] == _f(dist))].copy()
    if x.empty:
        return []
    x['dt'] = x['日付'].map(lambda s: datetime.strptime(s, '%Y-%m-%d'))
    out = []
    for y in range(d0.year - 1, d0.year - 1 - years, -1):
        try:
            anchor = d0.replace(year=y)
        except ValueError:
            anchor = d0.replace(year=y, day=28)
        c = x[x['dt'].map(lambda t: abs((t - anchor).days) <= 21)]
        if c.empty:
            continue
        best, bid = 0, None
        for rid, nm in c.drop_duplicates('レースID')[['レースID', 'レース名']].itertuples(index=False):
            k = _common_prefix(key, _norm(nm))
            if k > best:
                best, bid = k, rid
        if best < 2:
            continue
        r = c[c['レースID'] == bid].sort_values('着順')
        out.append({'year': y, 'venue': r['競馬場'].iloc[0], 'name': r['レース名'].iloc[0],
                    'top': [(int(a), b, (int(n) if _f(n) else None), s if isinstance(s, str) else '', (int(w) if _f(w) else None))
                            for a, b, n, s, w in r[['着順', '馬名', '人気', '脚質', '枠番']].itertuples(index=False)]})
    return out


def course_style(venue: str, track: str, dist) -> dict:
    _, c = _tables()
    if c is None:
        return {}
    r = c[(c['競馬場'] == venue) & (c['芝/ダート'] == track) & (c['距離'] == _f(dist))]
    return r.iloc[0].to_dict() if len(r) else {}


def _pace_key(pace: str) -> str:
    p = str(pace or '')
    return 'ハイ' if 'ハイ' in p else 'スロー' if 'スロー' in p else 'ミドル' if '平均' in p or 'ミドル' in p else ''


def _rank_in(df, col, v, higher_better=True):
    import pandas as pd
    s = pd.to_numeric(df.get(col), errors='coerce')
    if v is None or s is None or s.notna().sum() < 3:
        return None
    return int((s > v).sum() + 1) if higher_better else int((s < v).sum() + 1)


def _ninki(df):
    import pandas as pd
    o = pd.to_numeric(df.get('単勝オッズ'), errors='coerce')
    if 'オッズ取得' in df.columns:
        o = o.where(df['オッズ取得'].fillna(False).astype(bool))
    return o.where(o > 0).rank(method='min')


def _horse_lines(df, i, row, nk, pace_key, danger):
    from src.insights import _PACE_STYLE_FIT
    L = []
    w = _f(row.get('勝率(AI予測)'))
    o = _f(row.get('単勝オッズ'))
    head = f"AI{i + 1}位・勝率{w * 100:.0f}%" if w is not None else f"AI{i + 1}位"
    if o and nk is not None and not math.isnan(nk):
        head += f"・{o:.1f}倍（{int(nk)}番人気）"
    ev = _f(row.get('期待値'))
    if ev is not None and ev >= 1.5:
        head += f"・期待値{ev:.2f}"
    L.append(('', head))
    # 能力
    rt = _f(row.get('力順')) if str(row.get('AIの版', '')) == '新' else None
    if rt:
        from src.jra_ai import power
        L.append(('good' if rt <= 3 else '', f"力の数字 {power(_f(row.get('力')))}（メンバー{int(rt)}位）"))
    best = _f(row.get('ベスト3走_中央値スピード指数'))
    rk = _rank_in(df, 'ベスト3走_中央値スピード指数', best)
    last = _f(row.get('前走_スピード指数'))
    rk2 = _rank_in(df, '前走_スピード指数', last)
    if rk and not rt:
        t = f"スピード指数（ベスト3走）はメンバー{rk}位"
        if rk2:
            t += f"・前走は{rk2}位"
        L.append(('good' if rk <= 3 else '', t))
    # 前走
    pr = _f(row.get('最新_着順'))
    pn = str(row.get('前走レース名', '') or '')
    if pr:
        t = f"前走 {pn + ' ' if pn and pn != 'nan' else ''}{int(pr)}着"
        rest = _f(row.get('休養日数'))
        if rest and rest >= 60:
            t += f"（{int(rest)}日ぶり）"
        L.append(('', t))
    elif str(row.get('海外馬', '') or '') in ('レート', '不明'):
        L.append(('' if row.get('海外馬') == 'レート' else 'warn', str(row.get('血統メモ', '') or '')))
    elif _f(row.get('新馬フラグ')) == 1:
        L.append(('warn', '初出走'))
    # 位置とペース
    zone = str(row.get('想定ゾーン', '') or '')
    pos = _f(row.get('想定隊列順'))
    if zone and zone != 'nan' and pos:
        fit = _PACE_STYLE_FIT.get((pace_key, zone))
        L.append((fit[0] if fit else '', f"想定{int(pos)}番手（{zone}）" + (f"。{fit[1]}" if fit else '')))
    # 騎手・コース
    j = full(str(row.get('騎手', '') or ''))
    sub = []
    if j and j != 'nan':
        if _f(row.get('乗り替わりフラグ')) == 1:
            pj = full(str(row.get('最新_騎手', '') or ''))
            sub.append(f"騎手 {j}（乗り替わり{'・前走 ' + pj if pj and pj != 'nan' else ''}）")
        else:
            sub.append(f"騎手 {j}（継続）")
    ca = _f(row.get('コース適性_着順パーセント'))
    import pandas as pd
    first = pd.to_numeric(df.get('コース初挑戦フラグ'), errors='coerce')
    if _f(row.get('コース初挑戦フラグ')) == 1:
        if first is not None and first.mean() < 0.5:   # 2歳戦などで全員が初めてなら書かない
            sub.append('このコースは初めて')
    elif ca is not None and abs(ca - 0.5) > 1e-9:
        if ca <= 0.3:
            sub.append('このコースで好走が多い')
        elif ca >= 0.65:
            sub.append('このコースは苦戦続き')
    if sub:
        L.append(('', '。'.join(sub)))
    # 不安
    warn = []
    if danger:
        warn.append(f"危険な人気馬の型（{danger}）")
    rest = _f(row.get('休養日数'))
    if rest and rest >= 180:
        warn.append(f"{int(rest)}日ぶりの長期休養明け")
    wz = _f(row.get('馬体重増減'))
    if wz is not None and abs(wz) >= 14:
        warn.append(f"馬体重{wz:+.0f}kg")
    if _f(row.get('レース格上挑戦フラグ')) == 1:
        warn.append('格上挑戦')
    if warn:
        L.append(('warn', '不安: ' + '・'.join(warn)))
    return L[:6]


def build_grade_notes(df, r) -> dict:
    """重賞（G1〜G3）のときだけ解説を返す。それ以外・材料不足は None。"""
    try:
        import pandas as pd
        from src.insights import race_grade_label, danger_reasons
        title = r.get('title', '') or ''
        if race_grade_label(title)[0] not in GRADES or df is None or len(df) == 0:
            return None
        venue = r.get('place', '') or (str(df['競馬場'].iloc[0]) if '競馬場' in df.columns else '')
        track = str(df['芝/ダート'].iloc[0]) if '芝/ダート' in df.columns else (r.get('track', '') or '')
        dist = _f(df['距離'].iloc[0]) if '距離' in df.columns else _f(r.get('dist'))
        pace_txt = (r.get('pace', '') or '').replace('**', '')
        pk = _pace_key(pace_txt)
        nk = _ninki(df)
        dg = danger_reasons(df)
        name = lambda row: f"{int(float(row['馬番']))}番{row['馬名']}"

        # ── 展開 ──
        pace = []
        m = re.search(r'想定([^｜\s]*ペース)', pace_txt)
        if m:
            pace.append(f"想定ペース: {m.group(1)}")
        if '想定ゾーン' in df.columns:
            z = df.assign(_r=pd.to_numeric(df.get('想定隊列順'), errors='coerce')).sort_values('_r')
            nige = [name(x) for _, x in z[z['想定ゾーン'] == '逃げ'].iterrows()]
            senko = [name(x) for _, x in z[z['想定ゾーン'] == '先行'].iterrows()]
            if nige:
                pace.append(f"逃げ候補: {'・'.join(nige)}" + (f"／先行: {'・'.join(senko[:5])}" if senko else ''))
            top5 = df.head(N_HORSES)
            back = [name(x) for _, x in top5.iterrows() if str(x.get('想定ゾーン', '')) in ('中団', '後方')]
            front = [name(x) for _, x in top5.iterrows() if str(x.get('想定ゾーン', '')) in ('逃げ', '先行')]
            if pk == 'ハイ' and back:
                pace.append(f"前が速くなれば、AI上位5頭で中団より後ろの {'・'.join(back)} に向く")
            elif pk == 'スロー' and front:
                pace.append(f"流れが落ち着けば、AI上位5頭で前に行ける {'・'.join(front)} に向く")
        cs = course_style(venue, track, dist)
        if cs:
            pace.append(f"{venue}{track}{int(dist)}mの勝ち馬（直近4年・{int(cs['レース数'])}R）: "
                        + ' '.join(f"{st}{cs['勝_' + st] * 100:.0f}%" for st in ('逃げ', '先行', '中団', '後方'))
                        + f"（出走は 逃げ{cs['出走_逃げ'] * 100:.0f}% 先行{cs['出走_先行'] * 100:.0f}%）")
        try:
            from src.pace_model import _draw_effect
            eff = _draw_effect(venue, track, dist)
            if abs(eff) >= 0.02:
                pace.append(f"このコースは{'外' if eff < 0 else '内'}枠の馬が前を取りやすい")
        except Exception:
            pass

        # ── 上位5頭 ──
        horses = []
        for i, (idx, row) in enumerate(df.head(N_HORSES).iterrows()):
            mk = str(row.get('印', '') or '')
            horses.append({'h': f"{mk} {name(row)}".strip(),
                           'l': [{'c': c, 't': t} for c, t in _horse_lines(df, i, row, nk.loc[idx], pk, dg[i] if i < len(dg) else '')]})

        # ── 過去の傾向 ──
        trend = []
        eds = past_editions(title, r.get('date', '') or '', track, dist)
        for e in eds:
            t = ' '.join(f"{a}着 {b}（{n}人気・{s}{'・' + str(w) + '枠' if w else ''}）" if a == 1 else f"{a}着 {n}人気"
                         for a, b, n, s, w in e['top'])
            trend.append(f"{e['year']} {e['venue']}: {t}")
        if eds:
            wn = [e['top'][0][2] for e in eds if e['top'] and e['top'][0][0] == 1 and e['top'][0][2]]
            fav = sum(1 for e in eds for a, b, n, s, w in e['top'] if n == 1 and a <= 3)
            if wn:
                trend.append(f"過去{len(eds)}回の勝ち馬の人気: {'・'.join(map(str, wn))}。1番人気の3着内は {fav}回")

        # ── 見どころ ──
        look = []
        if len(df) >= 2:
            a, b = df.iloc[0], df.iloc[1]
            wa, wb = _f(a.get('勝率(AI予測)')) or 0, _f(b.get('勝率(AI予測)')) or 0
            look.append(f"AIの1・2番手は {name(a)}（{wa * 100:.0f}%）と {name(b)}（{wb * 100:.0f}%）"
                        + ('。ほぼ互角' if wa - wb < 0.03 else f"。{(wa - wb) * 100:.0f}pt差"))
        fav = nk[nk == 1]
        if len(fav):
            fi = df.index.get_loc(fav.index[0])
            fr = df.loc[fav.index[0]]
            if fi > 0:
                look.append(f"1番人気の {name(fr)}（{_f(fr.get('単勝オッズ')) or 0:.1f}倍）はAI{fi + 1}位")
        bombs = [name(x) for _, x in df.iterrows() if str(x.get('穴馬', '') or '') == '💣']
        if bombs:
            look.append(f"💣穴馬: {'・'.join(bombs)}")
        dangers = [f"{name(x)}（{d}）" for (_, x), d in zip(df.iterrows(), dg) if d]
        if dangers:
            look.append(f"⚠️危険な人気馬: {'・'.join(dangers)}")
        return {'pace': pace, 'horses': horses, 'trend': trend, 'look': look}
    except Exception:
        return None
