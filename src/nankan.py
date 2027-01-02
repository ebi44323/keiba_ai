"""南関東（浦和・船橋・大井・川崎）の夕方投稿（場ごとの最後の3レース）。

JRA の朝刊とは別。AI は使わない（南関東の馬ごとの過去走を持っていないため）。
単勝オッズから出した勝率に、4年分の検証で効いた2つだけを掛けて「目安勝率」にする:
  - JRA所属の馬（栗東・美浦）×1.3  … 前半 1.15 / 後半 1.71（条件付きロジット・2,853R）
  - 7歳以上 ×0.8                    … 前半 0.70 / 後半 0.82
  - 父の型（JRA で産駒がダートを走る割合・sire_dirt_rate.csv）: 70%以上 ×1.08 / 50%未満 ×0.91
    … 前半 1.05・0.88 / 後半 1.12・0.94、2023〜2026 毎年同じ向き（docs/nankan_data_2026-12-21.md）
それ以外（場・枠・距離・馬場・騎手・馬体重など）は市場に入っている（docs/nankan_2026-12-19.md）。
100% を超える条件は無いので、あくまで楽しむための目安。

表示だけのタグ（目安勝率には入れない・馬柱ページから前走の場を読む。docs/nankan_transfer_2026-12-20.md）:
  - 🐎門別から転入初戦: 前走が門別。同じオッズ・頭数の馬より3着内 +3pt（前後半とも）・組み合わせの回収 +10pt
  - 🔻JRA転入で凡走: JRA→南関の1〜2戦目で前走4着以下。3着内 −5pt・複回 −20（毎年）・組み合わせ −12pt
表示だけのタグ（docs/nankan_data_2026-12-21.md・2023〜2026 毎年同じ向き）:
  - ⚖️体重+6〜11kg: 3着内 −1〜−2pt・複回 64
  - ⏱️連闘・中1週（前走から10日以内）: 3着内 +1〜+3pt・複回 80
  - 🔁叩き2戦目（前走が休み明け＝その前と63日以上空いた）: 3着内 −1〜−2pt・複回 66
  - 🐌前走逃げて1〜2着（南関で1角先頭）: 複回が同じオッズより −8〜−11
  - 💤前走大差負け（南関で勝ち馬から4秒以上、または3秒以上で2走前は1秒以内・前走から120日以内）:
    9,273頭で 複回50（見込み61・見込み超0%）・3着内 −1.8pt・2022〜2026 毎年マイナス。1〜5番人気でも 複回70（見込み77）。
    大差が大きいほど悪い（3〜4秒 −3・4〜6秒 −12・6秒以上 −19）。「巻き返し」は売れすぎ（docs/nankan_data_2026-12-21.md）

取得元は nar.netkeiba.com（レース一覧・出馬表・単勝オッズ API）。
"""
import os
import re
import datetime

from src.config import http_get

NANKAN = {'42': '浦和', '43': '船橋', '44': '大井', '45': '川崎'}
# 南関東以外の地方（重賞だけ扱う）。ばんえい(65)は別の競技なので入れない。
OTHER = {'30': '門別', '35': '盛岡', '36': '水沢', '46': '金沢', '47': '笠松', '48': '名古屋',
         '50': '園田', '51': '姫路', '54': '高知', '55': '佐賀'}
# 一覧の Icon_GradeTypeN: 1〜3=G1〜G3・19〜21=JpnI〜III・4=地方の重賞（5=OP は扱わない）
GRADE_ICON = {'1': 'GI', '2': 'GII', '3': 'GIII', '19': 'JpnI', '20': 'JpnII', '21': 'JpnIII', '4': '重賞'}
N_LAST = 3   # 場ごとに最後の3レース（12R の日は10〜12R・11R までの日は9〜11R。v2026-12-24b）
F_JRA = 1.3
F_OLD = 0.8
LIGHT_KG = 4.0       # 🪶軽ハンデの人気馬: 一番重い馬との差（牡換算）
LIGHT_ODDS = 5.0
F_DIRT_SIRE = 1.08   # 父の産駒が JRA でダートを70%以上
F_TURF_SIRE = 0.91   # 50%未満
_TRAINER_CSV = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'nankan_trainer.csv')
_SIRE_CSV = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'sire_dirt_rate.csv')
_SIRE = None
SIRE_OTHER = False   # 南関東以外の重賞にも父の型を掛けるか

_BASE = 'https://nar.netkeiba.com'
JRA_PLACES = {'札幌', '函館', '福島', '新潟', '東京', '中山', '中京', '京都', '阪神', '小倉'}
NANKAN_PLACES = set(NANKAN.values())
KNOWN_PLACES = NANKAN_PLACES | set(OTHER.values()) | set('札幌 函館 福島 新潟 東京 中山 中京 京都 阪神 小倉 帯広 帯広(ば)'.split())      # ここに無い前走の場は海外
ABROAD = '✈️海外帰り（AIは低めに出る）'      # 交流重賞の43頭（2021〜2026）: 実際 10勝・3着内27回／AIの見込み 6.0勝・20.3回／市場 9.7勝


def _get(url, retries=2):
    r = http_get(url, timeout=15, retries=retries)
    if r.status_code != 200:
        return ''
    r.encoding = r.apparent_encoding if not r.encoding or r.encoding.lower() == 'iso-8859-1' else r.encoding
    return r.text


def race_list(date8: str) -> list:
    """その日の地方の全レース → [{rid, name, time, grade}]（grade は GRADE_ICON の名前か ''）。"""
    s = _get(f'{_BASE}/top/race_list_sub.html?kaisai_date={date8}')
    out, seen = [], set()
    for m in re.finditer(r'<li class="RaceList_DataItem.*?</li>', s, re.S):
        li = m.group(0)
        r = re.search(r'race_id=(\d{12})', li)
        if not r or r.group(1) in seen:
            continue
        seen.add(r.group(1))
        nm = re.search(r'ItemTitle">(.*?)</span>', li, re.S)
        tm = re.search(r'(\d\d:\d\d)', li)
        ic = re.search(r'Icon_GradeType(\d+)', li)
        out.append({'rid': r.group(1), 'name': _txt(nm.group(1)) if nm else '',
                    'time': tm.group(1) if tm else '', 'grade': GRADE_ICON.get(ic.group(1), '') if ic else ''})
    return out


def race_ids(date8: str, lst=None) -> list:
    """その日の南関東 場ごとの最後の3レースの race_id（12桁: 年4 場2 月日4 R2）。"""
    lst = race_list(date8) if lst is None else lst
    out = []
    for pl in sorted({x['rid'][4:6] for x in lst} & set(NANKAN)):
        out += sorted(x['rid'] for x in lst if x['rid'][4:6] == pl)[-N_LAST:]
    return sorted(out)


EARLY_GRADE = '16:45'   # 南関東の重賞でもこれより前の発走なら、他場の重賞と同じ「発走40分前以内」の投稿にする


def grade_ids(date8: str, lst=None) -> list:
    """南関東の夕方投稿（最後の3レース）以外の重賞（地方全場・ばんえいは除く）→ [(rid, 発走時刻, グレード)]。
    最後の3レースでも EARLY_GRADE より前に発走する重賞は入れる（夕方の回では発走済みになる・v2026-12-31a）。"""
    lst = race_list(date8) if lst is None else lst
    out, late = [], set(race_ids(date8, lst))
    for x in lst:
        pl = x['rid'][4:6]
        if not x['grade'] or pl not in NANKAN and pl not in OTHER:
            continue
        if x['rid'] in late and not (x['time'] and x['time'] < EARLY_GRADE):
            continue  # 南関東の夕方投稿に入る
        out.append((x['rid'], x['time'], x['grade']))
    return out


def _txt(x):
    return re.sub(r'\s+', ' ', re.sub(r'<[^>]+>', ' ', x)).strip()


def parse_shutuba(html: str) -> dict:
    """出馬表ページ → レース情報と馬の一覧。"""
    info = {}
    m = re.search(r'class="RaceName">(.*?)</div>', html, re.S)
    raw = m.group(1) if m else ''
    info['name'] = _txt(raw)
    m = re.search(r'class="RaceData01">(.*?)</div>', html, re.S)
    d1 = _txt(m.group(1)) if m else ''
    m = re.search(r'(\d{1,2}):(\d{2})発走', d1)
    info['time'] = f'{int(m.group(1)):02d}:{m.group(2)}' if m else ''
    m = re.search(r'(ダ|芝)\s*(\d{3,4})m', d1)
    info['course'] = f'{m.group(1)}{m.group(2)}' if m else ''
    m = re.search(r'馬場:(\S+)', d1)
    info['baba'] = m.group(1) if m and m.group(1) not in ('−', '-') else ''
    m = re.search(r'class="RaceData02">(.*?)</div>', html, re.S)
    info['data2'] = _txt(m.group(1)) if m else ''
    info['grade'] = bool(re.search(r'Icon_GradeType|Jpn|\bS[1-3]\b', raw))
    # 交流重賞（Jpn・G）。南関東で JRA×1.3 を掛けない・前走芝のタグを出すのに使う
    info['jpn'] = bool(re.search(r'Icon_GradeType(?:1|2|3|19|20|21)\b|Jpn', raw))

    horses = []
    for row in re.findall(r'<tr class="HorseList[^"]*".*?</tr>', html, re.S):
        h = {}
        m = re.search(r'class="Umaban\d*[^"]*">\s*(\d+)', row)
        if not m:
            continue
        h['馬番'] = int(m.group(1))
        m = re.search(r'class="Waku(\d)"', row)
        h['枠番'] = int(m.group(1)) if m else 0
        m = re.search(r'class="HorseName">.*?/horse/(\d+)"[^>]*>([^<]+)<', row, re.S)
        h['馬ID'], h['馬名'] = (m.group(1), m.group(2).strip()) if m else ('', '')
        m = re.search(r'class="Age">\s*([^<\s]+)', row)
        h['性齢'] = m.group(1) if m else ''
        m = re.search(r'(\d+)', h['性齢'])
        h['年齢'] = int(m.group(1)) if m else 0
        m = re.search(r'<td class="Txt_C">\s*(\d{2}(?:\.\d)?)\s*</td>', row)
        h['斤量'] = float(m.group(1)) if m else None
        m = re.search(r'class="Jockey">.*?title="([^"]+)"', row, re.S)
        h['騎手'] = m.group(1) if m else ''
        m = re.search(r'class="Trainer">\s*<span class="Label[A-Za-z]*">([^<]*)<', row)
        h['所属'] = m.group(1).strip() if m else ''
        m = re.search(r'class="Trainer">.*?/trainer/(?:result/recent/)?([0-9a-z]+)', row, re.S)
        h['調教師ID'] = m.group(1) if m else ''
        m = re.search(r'class="Trainer">.*?title="([^"]*)"', row, re.S)
        h['厩舎'] = m.group(1).strip() if m else ''
        m = re.search(r'class="Popular Txt_R">\s*([\d.]+)', row)
        h['オッズ'] = float(m.group(1)) if m else None
        m = re.search(r'class="Popular Txt_C[^"]*">\s*<span>(\d+)', row)
        h['人気'] = int(m.group(1)) if m else None
        m = re.search(r'class="Weight">\s*(\d+)\s*<small>\(([+-]?\d+)\)', row)
        h['馬体重増減'] = int(m.group(2)) if m else None
        h['取消'] = bool(re.search(r'Cancel|取消|除外', row))
        horses.append(h)
    info['horses'] = horses
    return info


def parse_past(html: str) -> dict:
    """馬柱ページ（shutuba_past）→ {馬番: [(場, 着順, 日付, 1角の位置, 芝/ダ, 斤量, 着差, 頭数), ...]}（新しい順・最大5走）。
    着差は勝ち馬からの秒（Data07 のかっこ。勝った走は2着との差でマイナス）。
    父は parse_sires で別に取る。"""
    out = {}
    for row in re.findall(r'<tr class="HorseList.*?</tr>', html, re.S):
        um = None
        for c, v in re.findall(r'<td class="([^"]*)"[^>]*>(.*?)</td>', row, re.S):
            if c == 'Waku':
                t = re.sub(r'\D', '', _txt(v))
                um = int(t) if t else None
        if not um:
            continue
        runs = []
        for p in re.findall(r'<td class="Past[^"]*"[^>]*>(.*?)</td>', row, re.S)[:5]:
            m = re.search(r'class="Data01">\s*<span>([\d.]+)&nbsp;(\S+?)</span>\s*<span class="Num">([^<]*)</span>', p)
            if not m:
                continue
            t = re.sub(r'\D', '', m.group(3))
            try:
                dt = datetime.datetime.strptime(m.group(1), '%Y.%m.%d').date()
            except ValueError:
                dt = None
            c1 = re.search(r'class="Data06">\s*(\d+)', p)
            c5 = re.search(r'class="Data05">\s*(芝|ダ)', p)
            c3 = re.search(r'class="Data03">[^<]*?(\d{2}(?:\.\d)?)\s*</div>', p)
            c7 = re.search(r'class="Data07">.*?\(([-\d.]+)\)', p, re.S)
            hd = re.search(r'class="Data03">\s*(\d+)頭', p)
            try:
                mg = float(c7.group(1)) if c7 else None
            except ValueError:
                mg = None
            runs.append((m.group(2), int(t) if t else None, dt, int(c1.group(1)) if c1 else None,
                         c5.group(1) if c5 else None, float(c3.group(1)) if c3 else None, mg,
                         int(hd.group(1)) if hd else None))
        out[um] = runs
    return out


def parse_sires(html: str) -> dict:
    """馬柱ページ → {馬番: 父}。"""
    out = {}
    for row in re.findall(r'<tr class="HorseList.*?</tr>', html, re.S):
        um = None
        for c, v in re.findall(r'<td class="([^"]*)"[^>]*>(.*?)</td>', row, re.S):
            if c == 'Waku':
                t = re.sub(r'\D', '', _txt(v))
                um = int(t) if t else None
        m = re.search(r'<dt class="Horse01[^"]*">(.*?)</dt>', row, re.S)
        if um and m:
            out[um] = _txt(m.group(1))
    return out


def _sire_key(s: str) -> str:
    """'パイロPyro(米)' と 'パイロ' をそろえる。"""
    s = re.sub(r'[\(（].*?[\)）]', '', str(s)).strip()
    t = re.sub(r"[A-Za-z][A-Za-z\s'.\-]*$", '', s).strip()
    return t or s


def sire_dirt_rate(name: str):
    """父の産駒が JRA でダートを走る割合（JRA で200走以上の父だけ・無ければ None）。"""
    global _SIRE
    if _SIRE is None:
        _SIRE = {}
        try:
            import csv
            with open(_SIRE_CSV, encoding='utf-8') as f:
                rows = sorted(csv.DictReader(f), key=lambda r: int(r['JRA出走数']))
            for r in rows:  # 同じ名前は出走数の多い方
                _SIRE[_sire_key(r['父'])] = float(r['ダ率'])
        except Exception:
            _SIRE = {}
    return _SIRE.get(_sire_key(name)) if name else None


# 船橋ダ1000・1200 の外枠（馬番 / 頭数 > 0.75・2026-12-21・表示だけ）。全レース 4,950頭で 複回79（見込み72・見込み超100%）・
# 3着内 +2.9pt・前後半 +8/+7・5年すべてプラス・1〜3番人気でも +4。内の1〜2番は 68 vs 68（1〜3番人気は 76 vs 82）。
# ほかの距離（1500以上）と浦和・大井・川崎の枠は市場どおり（docs/more_2026-12-21.md）
# 南関東の牡馬・セン馬と一緒のレースで、3歳以上の牝馬の1〜5番人気（2026-12-21・表示だけ）。
# 21,345頭で 複回74（見込み79・見込み超0%）・単回72（見込み78）・前後半 −4/−5・5年すべてマイナス・4場とも。冬（12〜2月）は 72 vs 79。
# 牡馬の1〜5番人気は市場どおり（80 vs 80）。JRA の冬の牝馬と同じ向きで、南関東は1年中（docs/more_2026-12-21.md）
MARE_NINKI = 5
# 南関で前走1着の馬が今回2〜8番人気（2026-12-21・表示だけ）。7,521頭で 複回70（見込み77・見込み超0%）・単回68（見込み78）・
# 3着内 −2.3pt・前後半 −10/−6・5年すべてマイナス・10〜12R だけでも 71 vs 78。前走1着で今回1番人気は市場どおり（88 vs 89）。
# 南関東は前走の好走を追いかけすぎる（前走2〜3着で4〜8番人気も −6。ただ10〜12R では薄まるので付けない）
PREV_WIN_NINKI = (2, 8)
FUNA_OUT_COURSES = ('ダ1000', 'ダ1200')
FUNA_OUT_REL = 0.75
# 🏚️人気が先行する厩舎: 南関東の厩舎のうち、馬が単勝オッズほど3着に来ない下位20%（2026-12-21・表示だけ）。
# 前の年だけで選んで次の年で測る（2024〜2026 の3回）: 1〜6番人気 10,464頭で 複回72（見込み78・見込み超0%）・単回68（78）・
# 3年すべて・4場すべてマイナス。上位20%は 75 vs 72 と薄い（付けない）。表 nankan_trainer.csv は 2022-12〜2026-12 で選んだもの（docs/trainer_2026-12-21.md）
TRAINER_BAD_NINKI = 6
# 🚌浦和へ遠征: 浦和の開催に他の南関3場の厩舎の馬（2026-12-21・表示だけ）。5,849頭で 複回85（見込み72・見込み超100%）・
# 3着内 +2.8pt・5年すべてプラス・10〜12R も 82 vs 72。船橋・川崎の厩舎どちらも。ほかの場への遠征は割れる（大井へは −10）
KOCHI_GOOD_NINKI = (4, 8)  # 🪫高知ファイナル: 前走1〜3着で今回4〜8番人気
KOCHI_REST_DAYS = 36       # 🛌高知ファイナル: 前走から36日以上
BIG_LOSS = 4.0    # 💤前走大差負け: 勝ち馬から4秒以上
BIG_LOSS2 = 3.0   # または3秒以上で2走前は1秒以内


def form_tags(runs: list, race_date, weight_diff) -> list:
    """仕上がり・前走のタグ（表示専用）。runs は parse_past の1頭分。"""
    tags = []
    if weight_diff is not None and 6 <= weight_diff <= 11:
        tags.append(f'⚖️体重+{weight_diff}kg')
    d1 = runs[0][2] if runs else None
    if race_date and d1:
        gap = (race_date - d1).days
        if 0 < gap <= 10:
            tags.append('⏱️連闘・中1週')
        d2 = runs[1][2] if len(runs) >= 2 else None
        if gap < 63 and d2 and (d1 - d2).days >= 63:
            tags.append('🔁叩き2戦目')
    if runs and runs[0][0] in NANKAN_PLACES and runs[0][3] == 1 and runs[0][1] in (1, 2):
        tags.append(f'🐌前走逃げて{runs[0][1]}着')
    m1 = runs[0][6] if runs and len(runs[0]) > 6 else None
    m2 = runs[1][6] if len(runs) >= 2 and len(runs[1]) > 6 else None
    near = race_date is None or d1 is None or (race_date - d1).days <= 120
    if runs and runs[0][0] in NANKAN_PLACES and m1 is not None and near and \
            (m1 >= BIG_LOSS or (m1 >= BIG_LOSS2 and m2 is not None and m2 <= 1.0)):
        tags.append(f'💤前走{m1:.1f}秒負け')
    return tags


def transfer_tags(runs: list) -> list:
    """前走の場から転入のタグ（表示専用）。"""
    if not runs:
        return []
    p1 = runs[0][0]
    if p1 == '門別':
        return ['🐎門別から転入初戦']
    pl = [r[0] for r in runs]
    p1_rank = runs[0][1]
    if p1 in NANKAN_PLACES and p1_rank is not None and p1_rank >= 4:
        # 南関で1戦目（2走前がJRA）か2戦目（3走前がJRA）
        if (len(pl) >= 2 and pl[1] in JRA_PLACES) or \
           (len(pl) >= 3 and pl[1] in NANKAN_PLACES and pl[2] in JRA_PLACES):
            return ['🔻JRA転入で凡走']
    return []


def fetch_odds(race_id: str):
    """単勝オッズ API → ({馬番 or 馬ID: (オッズ, 人気)}, 状態)。状態 yoso=予想オッズ。"""
    try:
        r = http_get(f'{_BASE}/api/api_get_nar_odds.html?race_id={race_id}&type=1', timeout=15, retries=1)
        j = r.json()
    except Exception:
        return {}, ''
    ao = j.get('ary_odds') or {}
    src = ao.get('KettoNum', ao) if isinstance(ao, dict) else {}
    out = {}
    for k, v in src.items():
        try:
            out[str(k)] = (float(v['Odds']), int(v['Ninki']))
        except Exception:
            continue
    return out, j.get('odds_status', '')


def light_fav(hs: list) -> set:
    """🪶軽ハンデの人気馬（表示だけ）: 牡馬に換算した斤量（牝+2・古馬と走る3歳+1）が一番重い馬より
    LIGHT_KG 以上軽く、単勝 LIGHT_ODDS 倍以下。ハンデキャッパーは軽く見たのに市場は買っている馬。
    JRA のハンデ戦（減量を戻して 4.5kg 以上軽い・5倍以下・122頭）で 3着内が同じオッズより 前半+9/後半+7pt・5年中4年プラス、
    交流重賞（24頭）も +9。南関東の自場のハンデ戦（25頭）は逆向きなので交流重賞だけに付ける（docs/kinryo_2026-12-21.md）。"""
    amax = max((h.get('年齢') or 0) for h in hs)
    def eff(h):
        k = h.get('斤量')
        if not k:
            return None
        return k + (2 if str(h.get('性齢', '')).startswith('牝') else 0) + (1 if h.get('年齢') == 3 and amax > 3 else 0)
    ef = {id(h): eff(h) for h in hs}
    vals = [v for v in ef.values() if v is not None]
    if len(vals) < 5:
        return set()
    top = max(vals)
    return {id(h) for h in hs if ef[id(h)] is not None and top - ef[id(h)] >= LIGHT_KG and h['オッズ'] <= LIGHT_ODDS}


def kin_txt(h: dict) -> str:
    """'59kg(+1)' の形。前走の斤量が無ければ増減は出さない。"""
    k = h.get('斤量')
    if not k:
        return ''
    t = f'{k:g}kg'
    p = h.get('前走斤量')
    if p:
        dlt = k - p
        if abs(dlt) >= 0.5:
            t += f'({dlt:+g})'
    return t


_TR_CACHE = {}


def bad_trainers() -> set:
    """nankan_trainer.csv の調教師ID（人気が先行する厩舎）。無ければ空。"""
    mt = os.path.getmtime(_TRAINER_CSV) if os.path.exists(_TRAINER_CSV) else None
    if _TR_CACHE.get('mt') != mt:
        ids = set()
        if mt:
            with open(_TRAINER_CSV, encoding='utf-8') as f:
                next(f, None)
                ids = {line.split(',')[0].strip() for line in f if line.strip()}
        _TR_CACHE.update(mt=mt, ids=ids)
    return _TR_CACHE['ids']


def score(horses: list, nankan: bool = True, jpn: bool = False, kochi: bool = False, ai: bool = False) -> list:
    """目安勝率を付けて並べる。オッズの無い馬・取消は外す。
    kochi=True（高知ファイナル）: 掛け算はしない（533R で 7歳以上は市場どおり・JRA所属はほぼ出ない）。
    タグは ⚖️体重+6〜11kg / 📉体重−10kg以下 だけ（kochi_tags）。
    JRA所属 ×1.3 は、南関東の交流重賞（Jpn・G）だけ掛けない（docs/kouryu_2026-12-21.md）:
      南関東の ×1.3 は JRA交流の条件戦で出た数字。南関東の Jpn 重賞（183R）では ×0.88 で、掛けると前後半とも外れが増える。
      南関東以外の重賞（152R）は ×1.3〜1.5（学習の切れ目を3通り変えても学習外で市場より当たる）。
    nankan=False（南関東以外の重賞）は 7歳以上 ×0.8 も掛ける。父の型は SIRE_OTHER が True のときだけ。
    転入・仕上がりのタグは南関東で確かめたものなので、南関東の開催で南関東に所属する馬だけ。
    交流重賞のタグ（表示だけ）: 🌿前走芝（JRA所属で前走が芝）・🏠地方の1番人気（地方馬の中で一番売れている馬）。"""
    hs = [h for h in horses if h.get('オッズ') and h['オッズ'] > 0 and not h.get('取消')]
    if not hs:
        return []
    inv = sum(1 / h['オッズ'] for h in hs)
    jra = ('栗東', '美浦')
    local = [h for h in hs if h.get('所属') and h.get('所属') not in jra]
    top_local = min(local, key=lambda h: h['オッズ']) if (jpn and local) else None
    light = light_fav(hs) if jpn else set()
    mixed = any(not str(h.get('性齢', '')).startswith('牝') for h in hs)
    rank = {id(h): k + 1 for k, h in enumerate(sorted(hs, key=lambda h: h['オッズ']))}
    for h in hs:
        h['市場勝率'] = (1 / h['オッズ']) / inv
        h['tags'] = []
        if kochi:
            h['tags'] = kochi_tags(h, rank[id(h)])
            h['_w'] = h['市場勝率']
            continue
        if id(h) in light:
            h['tags'].append('🪶軽ハンデの人気馬')
        if h.get('船橋外'):
            h['tags'].append('🏁船橋短距離の外枠')
        if nankan and h.get('前走南関勝ち') and PREV_WIN_NINKI[0] <= rank[id(h)] <= PREV_WIN_NINKI[1]:
            h['tags'].append('🏆前走勝ち（1番人気でない）')
        if nankan and h.get('調教師ID') and h['調教師ID'] in bad_trainers() and rank[id(h)] <= TRAINER_BAD_NINKI:
            h['tags'].append('🏚️人気が先行する厩舎')
        if h.get('浦和遠征'):
            h['tags'].append('🚌浦和へ遠征')
        if nankan and mixed and str(h.get('性齢', '')).startswith('牝') and h.get('年齢', 0) >= 3 \
                and rank[id(h)] <= MARE_NINKI:
            h['tags'].append('🚺牝馬の人気馬')
        f = 1.0
        if h.get('所属') in jra:
            f *= 1.0 if (nankan and jpn) else F_JRA
            h['tags'].append(f'🐴JRA{h["所属"]}')
            if jpn and h.get('前走芝'):
                h['tags'].append('🌿前走芝')
        if jpn and ai and h.get('前走場') and h['前走場'] not in KNOWN_PLACES:
            h['tags'].append(ABROAD)
        if h is top_local:
            h['tags'].append('🏠地方の1番人気')
        if h.get('年齢', 0) >= 7:
            f *= F_OLD
            h['tags'].append('👴7歳以上')
        r = sire_dirt_rate(h.get('父')) if (nankan or SIRE_OTHER) else None
        if r is not None and r >= 0.7:
            f *= F_DIRT_SIRE
            h['tags'].append('🟫ダート血統')
        elif r is not None and r < 0.5:
            f *= F_TURF_SIRE
            h['tags'].append('🌱芝血統')
        if nankan and h.get('所属') in NANKAN_PLACES:
            # 南関東に所属する馬だけ（交流重賞の中央馬・門別からの遠征馬に「転入」は付けない）
            h['tags'] += h.get('転入', []) + h.get('仕上がり', [])
        h['_w'] = h['市場勝率'] * f
    if ai and any(h.get('AI') for h in hs):
        # 南関東の AI（src/nankan_ai.py）。勝率・印・期待値は AI だけで決める（人気・オッズは AI に入れていない）
        for h in hs:
            h['_w'] = h['AI'][0] if h.get('AI') else h['市場勝率'] * 0.5
    tot = sum(h['_w'] for h in hs)
    for h in hs:
        h['目安勝率'] = h['_w'] / tot
    hs.sort(key=lambda h: -h['目安勝率'])
    for i, h in enumerate(hs):
        h['印'] = '◎〇▲△△'[i] if i < 5 else ''
    if ai and any(h.get('AI') for h in hs):
        for i, h in enumerate(hs):
            h['AI複勝率'] = max(h['AI'][1], h['目安勝率']) if h.get('AI') else None
            h['期待値'] = h['目安勝率'] * h['オッズ']
            if i < 5 and rank[id(h)] >= 6:
                h['tags'].insert(0, '💣AI上位の人気薄')
            elif i >= 8 and rank[id(h)] <= 3:
                h['tags'].insert(0, '⚠️AIが低い人気馬')
    return hs


# AI の順位と組み合わせて測り直して決めた、出す範囲（2026-12-22・学習外3年・docs/tags_2026-12-22.md）
TIDY_TOP3 = ('⚖️体重', '🔁叩き2戦目', '🏆前走勝ち', '🚺牝馬', '👴7歳以上', '🌱芝血統')   # AI 3番手以内では効かない
TIDY_TOP5 = ('💤',)            # AI 5番手以内では効かない
HIDDEN_DAYS = 120    # 🌀見えない不利: 前走からの日数
TIDY_ALL = ('🟫ダート血統',)    # 4割の馬に付くだけで差が小さい（AI は父の近況を見ている）


URARE = '🫧売れすぎの人気馬'


def urare_tags(ranked: list) -> None:
    """南関東（交流重賞を除く）: 🫧 1〜3番人気（◎以外）で、メンバー内の比較をまとめるとオッズほどは来ない馬（src/urare.py・表示だけ）。
    学習外の3年 2,695頭で 勝率 9.6%（同じオッズ 14.3%）・単回 51（78）・複回 64（78）・3年とも同じ向き。"""
    from src.urare import flags
    for h, v in zip(ranked, flags([h['オッズ'] for h in ranked], [h['目安勝率'] for h in ranked], [h.get('売れすぎ材料') for h in ranked], 'nankan')):
        if v is not None:
            h['tags'] = [URARE] + [t for t in h['tags'] if t != '⚠️AIが低い人気馬']


def tidy_tags(ranked: list) -> None:
    """南関東の v2 の AI のレースだけ（交流重賞は除く）: 🔄巻き返し候補 を足し、AI の上位では効かない注意を外す。表示だけ。
    🔄 前走が南関で6着以下（後ろ半分）・AI 3番手以内: 4,888頭で 複回87（見込み79・見込み超100%・3年とも +8〜+9）・単回84（78）。
    同じ負け方でも AI 4番手以下は見込みどおり。旧「💪前走大敗でも人気」は AI 4番手以下だと見込み以下なので、これに置き換えた。
    🌀 見えない不利（src/nankan_power.py: hidden_trouble）: AI 4番手以下・前走から120日以内: 3,147頭で 複回77（見込み69・見込み超97%・
    3年とも +4〜+11）・単回85（69）。AI 3番手以内では差が無い（82 / 80）ので付けない。docs/hidden_nankan_2026-12-22.md"""
    from src.race_flags import comeback
    for i, h in enumerate(ranked):
        off = TIDY_ALL + (TIDY_TOP3 if i < 3 else ()) + (TIDY_TOP5 if i < 5 else ())
        h['tags'] = [t for t in h['tags'] if not t.startswith(off)]
        if i < 3 and comeback(h.get('前走南関着'), h.get('前走頭数')):
            h['tags'].insert(0, '🔄巻き返し候補')
        hid = h.get('見えない不利')
        if i >= 3 and hid and hid[0] == h.get('前走日') and (h.get('前走間隔') or 0) <= HIDDEN_DAYS:
            h['tags'].insert(0, f'🌀見えない不利（{hid[1]}）')
            h['前走メモ'] = hid[2]


def kochi_tags(h: dict, rank: int = None) -> list:
    """高知ファイナルのタグ（表示だけ・docs/kochi_final_2026-12-21.md）。
    ⚖️体重+6〜11kg: 532頭 複回64（見込み82・見込み超0.2%）・3着内 −3.5pt（南関東と同じ向き）。
    📉体重−10kg以下: 129頭 複回65（見込み82）・5年すべてマイナス。
    🪫前走好走で4〜8番人気: 高知で前走1〜3着・今回4〜8番人気。292頭 複回60（見込み78・見込み超0.8%）・3着内 −4.8pt・5年すべてマイナス。
    🛌休み明け: 前走から36日以上。186頭 複回53（見込み83・見込み超0%）・5年すべてマイナス（高知の全レースでも 69 vs 74）。
    🚚転入初戦: 前走が高知以外。高知の全レース 458頭で 複回73（見込み81・見込み超4%）・3着内 −4.9pt（ファイナルだけだと44頭 68 vs 89）。
    🐢前走出遅れ / 🔁叩いて良くなる型: 前走の「レース後コメント」（高知けいば公式）の型。src/kochi_comment.py・docs/column_2027-01-02.md。"""
    tags = []
    w = h.get('馬体重増減')
    if w is not None and 6 <= w <= 11:
        tags.append(f'⚖️体重+{w}kg')
    elif w is not None and w <= -10:
        tags.append(f'📉体重{w}kg')
    if h.get('前走高知着') in (1, 2, 3) and rank is not None and KOCHI_GOOD_NINKI[0] <= rank <= KOCHI_GOOD_NINKI[1]:
        tags.append('🪫前走好走で4〜8番人気')
    if h.get('前走間隔') is not None and h['前走間隔'] >= KOCHI_REST_DAYS:
        tags.append('🛌休み明け')
    if h.get('前走場') and h['前走場'] != '高知':
        tags.append(f'🚚転入初戦（前走{h["前走場"]}）')
    return tags + list(h.get('前走コメント型') or [])


def sanrentan(hs: list, k=6):
    """三連単の上位k組（Harville・目安勝率から）→ [(確率, a, b, c)]。"""
    out = []
    top = hs[:7]
    for a in top:
        for b in top:
            if b is a:
                continue
            for c in top:
                if c is a or c is b:
                    continue
                pa, pb, pc = a['目安勝率'], b['目安勝率'], c['目安勝率']
                p = pa * pb / (1 - pa) * pc / (1 - pa - pb)
                out.append((p, a['馬番'], b['馬番'], c['馬番']))
    out.sort(reverse=True)
    return out[:k]


def umatan(hs: list, k=3):
    """馬単の上位k組（Harville）。"""
    out = []
    for a in hs[:5]:
        for b in hs[:6]:
            if a is b:
                continue
            p = a['目安勝率'] * b['目安勝率'] / (1 - a['目安勝率'])
            out.append((p, a['馬番'], b['馬番']))
    out.sort(reverse=True)
    return out[:k]


def _power(info: dict, phtml: str, race_id: str, mod: str) -> dict:
    """v2 の AI（src/nankan_power.py・src/banei_power.py）→ {馬番: (勝率, 3着内率)}。馬に 力・力順・時計順・騎手と厩舎の調子 も付ける。使えなければ {}。"""
    import importlib
    try:
        pr = importlib.import_module('src.' + mod).predict([dict(h, レース名=info.get('name', '')) for h in info['horses']], phtml, race_id)
    except Exception as e:
        print(f'{race_id}: v2 の AI が使えません（{type(e).__name__}: {e}）')
        return {}
    for k, name in (('rt', '力順'), ('tf', '時計順')):
        s = sorted((v[k] for v in pr.values() if v.get(k) is not None), reverse=True)
        for h in info['horses']:
            v = (pr.get(h['馬番']) or {}).get(k)
            h[name] = s.index(v) + 1 if v is not None else None
    for h in info['horses']:
        v = pr.get(h['馬番']) or {}
        h['力'], h['騎手の調子'], h['厩舎の調子'], h['見えない不利'], h['売れすぎ材料'] = v.get('rt'), v.get('jf'), v.get('sf'), v.get('hid'), v.get('ure')
    info['v2'] = bool(pr)
    return {k: (v['w'], v['t']) for k, v in pr.items()}


def blend(a: dict, b: dict) -> dict:
    """2つの AI の (勝率, 3着内率) を幾何平均で半々に混ぜ、勝率は合計1・3着内率は合計3にそろえる。片方しか無ければそのまま。"""
    ks = [k for k in a if k in b]
    if len(ks) < 2:
        return a or b
    w = {k: (a[k][0] * b[k][0]) ** .5 for k in ks}
    t = {k: (a[k][1] * b[k][1]) ** .5 for k in ks}
    from src.jra_ai import to_top3
    sw, q = sum(w.values()), dict(zip(ks, to_top3([t[k] for k in ks], 3)))
    return {k: (w[k] / sw, max(float(q[k]), w[k] / sw)) for k in ks}


KOCHI_POWER = .75      # 高知ファイナルは着順がばらけるので勝率を平らにする（学習外 75R で logloss 2.290→2.272・前の AI の 317R でも同じ値）


def flatten(pr: dict, a: float) -> dict:
    """勝率と3着内率を a 乗で平らにして、合計1・3にそろえる。順番は変わらない。"""
    from src.jra_ai import to_top3
    ks = list(pr)
    w = [pr[k][0] ** a for k in ks]
    t = to_top3([pr[k][1] ** a for k in ks], min(3, len(ks)))
    return {k: (x / sum(w), max(float(y), x / sum(w))) for k, x, y in zip(ks, w, t)}


def form_box(races: list, n: int = 4) -> dict:
    """乗れてる騎手・厩舎（JRA の朝刊と同じ数え方）。{'jk': [...], 'tk': [...]}"""
    import pandas as pd
    from src.paper import jockey_box
    ok = [{'place': r['place'], 'num': r['R'], 'df': pd.DataFrame([{'馬番': h['馬番'], '馬名': h['馬名'], '騎手': h.get('騎手', ''), '厩舎': h.get('厩舎', ''),
           '勝率(AI予測)': h['目安勝率'], '騎手の調子': h.get('騎手の調子'), '厩舎の調子': h.get('厩舎の調子')} for h in r['ranked']])}
          for r in races if r.get('v2') and r.get('ranked')]
    if not ok:
        return {'jk': [], 'tk': []}
    return {'jk': jockey_box(ok, n), 'tk': jockey_box(ok, n, col='厩舎', key='厩舎の調子', least=20)}


def power_txt(h: dict) -> str:
    """'力1位・時計3位'。v2 の AI が使えなかったレースは空。"""
    return '・'.join(f'{a}{h[b]}位' for a, b in (('力', '力順'), ('時計', '時計順')) if h.get(b))


def build_race(race_id: str, grade: str = '') -> dict:
    """1レース分を取ってきて整える。失敗したら None。"""
    html = _get(f'{_BASE}/race/shutuba.html?race_id={race_id}')
    if not html:
        return None
    info = parse_shutuba(html)
    info['grade_name'] = grade
    if grade:
        info['grade'] = True
    odds, status = fetch_odds(race_id)
    for h in info['horses']:
        v = odds.get(f'{h["馬番"]:02d}') or odds.get(str(h['馬番'])) or odds.get(h['馬ID'])
        if v:
            h['オッズ'], h['人気'] = v
    phtml = _get(f'{_BASE}/race/shutuba_past.html?race_id={race_id}', retries=1)
    past, sires = parse_past(phtml), parse_sires(phtml)
    try:
        rdate = datetime.date(int(race_id[:4]), int(race_id[6:8]), int(race_id[8:10]))
    except ValueError:
        rdate = None
    for h in info['horses']:
        runs = past.get(h['馬番'], [])
        h['父'] = sires.get(h['馬番'], '')
        h['転入'] = transfer_tags(runs)
        h['仕上がり'] = form_tags(runs, rdate, h.get('馬体重増減'))
        h['近走'] = [(r[0], r[1], r[6]) for r in runs[:3]]      # スポーツ紙の馬柱用（場・着順・勝ち馬との秒差）
        h['前走芝'] = bool(runs) and len(runs[0]) > 4 and runs[0][4] == '芝'
        h['前走斤量'] = runs[0][5] if runs and len(runs[0]) > 5 else None
        h['前走南関勝ち'] = bool(runs) and runs[0][0] in NANKAN_PLACES and runs[0][1] == 1
        h['前走南関着'] = runs[0][1] if runs and runs[0][0] in NANKAN_PLACES else None
        h['前走日'] = runs[0][2] if runs else None
        h['前走頭数'] = runs[0][7] if runs and len(runs[0]) > 7 else None
        h['前走場'] = runs[0][0] if runs else None
        h['前走高知着'] = runs[0][1] if runs and runs[0][0] == '高知' else None
        h['前走間隔'] = (rdate - runs[0][2]).days if runs and rdate and runs[0][2] else None
    if race_id[4:6] == '43' and info.get('course') in FUNA_OUT_COURSES:
        nn = sum(1 for h in info['horses'] if not h.get('取消'))
        for h in info['horses']:
            h['船橋外'] = bool(nn) and h['馬番'] / nn > FUNA_OUT_REL
    if race_id[4:6] == '42':
        for h in info['horses']:
            h['浦和遠征'] = h.get('所属') in NANKAN_PLACES and h.get('所属') != '浦和'
    info['odds_status'] = status
    info['race_id'] = race_id
    info['place'] = NANKAN.get(race_id[4:6]) or OTHER.get(race_id[4:6], '')
    info['nankan'] = race_id[4:6] in NANKAN
    info['R'] = int(race_id[10:12])
    info['kochi'] = race_id[4:6] == '54' and 'ファイナル' in info.get('name', '') and not grade
    info['ai'] = False
    if info.get('jpn'):
        # 交流重賞（Jpn・G）はどの場でも交流重賞だけで学習した AI（src/kouryu_ai.py）。
        # 南関東の交流重賞 73R（2024〜2026・学習外）でも ◎勝率 33%（南関東の AI は 22%・1番人気 38%）。
        try:
            from src.kouryu_ai import predict as _k_predict
            pr = _k_predict(phtml, race_id)
        except Exception:
            pr = {}
        if info['nankan']:
            # 南関東の交流重賞は、力・時計を見る南関東 v2 と半々（幾何平均）。73R（2024〜2026・学習外）で
            # logloss 1.863→1.731・◎勝率 33→41%（docs/nankan_ai2_2026-12-22.md）
            pr = blend(pr, _power(info, phtml, race_id, 'nankan_power'))
        if pr:
            # GI・JpnI は主催者のプレレーティングで直す（src/nar_rating.py・64R で logloss 1.871→1.807）
            from src import nar_rating as nr
            rate = nr.fetch(race_id, [h['馬名'] for h in info['horses']])
            info['rated'] = len(rate)
            pr = nr.adjust(pr, info['horses'], rate)
            for h in info['horses']:
                h['レーティング'] = rate.get(h['馬名'])
        for h in info['horses']:
            h['AI'] = pr.get(h['馬番'])
        info['ai'] = bool(pr)
    elif info['nankan'] or info['kochi'] or race_id[4:6] in OTHER:
        # 南関東は力・時計・近況まで見る専用の AI（src/nankan_power.py）。高知ファイナルと他場の重賞は、同じ材料を全場1つの物差しで作った AI
        # （src/chihou_power.py・docs/chihou_ai_2026-12-22.md）。表が読めないときは 南関東と高知は馬柱だけの v1、他場の重賞は単勝からの目安
        pr = _power(info, phtml, race_id, 'nankan_power' if info['nankan'] else 'chihou_power')
        if pr and info['kochi']:
            pr = flatten(pr, KOCHI_POWER)
        if not pr and (info['nankan'] or info['kochi']):
            try:
                from src.nankan_ai import predict as _ai_predict
                pr = _ai_predict(phtml, race_id, model='kochi' if info['kochi'] else 'nankan')
            except Exception:
                pr = {}
        for h in info['horses']:
            h['AI'] = pr.get(h['馬番'])
        info['ai'] = bool(pr)
    if info['kochi']:
        try:
            from src import kochi_comment
            info['コメント頭数'] = kochi_comment.attach(info['horses'], phtml, race_id)
        except Exception:
            info['コメント頭数'] = 0
    info['ranked'] = score(info['horses'], nankan=info['nankan'], jpn=info.get('jpn', False), kochi=info['kochi'],
                           ai=info['ai'])
    if info['nankan'] and info.get('v2') and not info.get('jpn'):
        tidy_tags(info['ranked'])
        if info.get('odds_status') != 'yoso':
            urare_tags(info['ranked'])
    try:
        info['formation'], info['pace'] = formation(phtml, race_id, info)
    except Exception:
        info['formation'], info['pace'] = [], ''
    return info


def formation(phtml: str, race_id: str, info: dict):
    """隊列予想図の材料（表示だけ）。前3走の1角の位置（0=先頭〜1=最後方）の平均を JRA の想定隊列（src/pace_model.py）に通す。
    → ([{no, e, z, k}], '前に行く馬 N頭')。前3走の平均で1角が前から20%以内の馬を数える。"""
    from src.nankan_ai import parse_page
    from src.pace_model import predict_formation
    df = parse_page(phtml, race_id) if phtml else None
    if df is None or df.empty:
        return [], ''
    df = df[~df['取消']]
    runners = []
    for _, r in df.iterrows():
        rates = []
        for k in (1, 2, 3):
            try:
                pos = float(str(r.get(f'p{k}_通過', '')).split('-')[0])
                nn = float(r.get(f'p{k}_頭数'))
            except (TypeError, ValueError):
                continue
            if nn > 1 and 1 <= pos <= nn:
                rates.append((pos - 1) / (nn - 1))
        runners.append({'馬番': int(r['馬番']), '前走_前半コーナー率': sum(rates) / len(rates) if rates else None})
    fm = predict_formation(runners, '', 'ダート', info.get('course', '')[1:] or None)
    if not fm:
        return [], ''
    # ペースの段階（JRA の式）は地方の少頭数だと全部「超スロー」になるので出さない。前に行った馬の数だけ見せる
    known = [x['前走_前半コーナー率'] for x in runners if x['前走_前半コーナー率'] is not None]
    pace = f'前に行く馬 {sum(1 for x in known if x <= 0.2)}頭' if len(known) >= 5 else ''
    return [{'no': f['馬番'], 'e': f['mid'], 'z': f['zone'], 'k': f['known']} for f in fm], pace


def kochi_final(lst: list):
    """その日の高知の「ファイナルレース」→ (race_id, 発走時刻) か None。"""
    for x in lst or []:
        if x['rid'][4:6] == '54' and 'ファイナル' in x.get('name', ''):
            return x['rid'], x['time']
    return None


def format_race(info: dict) -> str:
    hs = info['ranked']
    gl = f"【{info['grade_name']}】" if info.get('grade_name') and info['grade_name'] not in info['name'] else ''
    head = f"**{info['place']}{info['R']}R {info['time']}　{gl}{info['name']}**　{info['course']}"
    if info.get('baba'):
        head += f"・{info['baba']}"
    head += f"　{len(hs)}頭"
    if info.get('odds_status') == 'yoso':
        head += '　（予想オッズ）'
    if not hs:
        return head + '\nオッズが取れませんでした'
    lines = [head]
    if info.get('ai'):
        lines[0] += '　🤖AI'
    shown = hs if info.get('kochi') else \
        hs[:5] + [h for h in hs[5:] if any('JRA' in t or '門別' in t or '地方の1番人気' in t or 'AIが低い' in t or '売れすぎ' in t
                                           for t in h['tags'])]
    for h in shown:
        mk = h['印'] or '　'
        nk = f"{h['人気']}人" if h.get('人気') else ''
        tg = ' ' + ' '.join(h['tags']) if h['tags'] else ''
        kt = kin_txt(h)
        kt = f' {kt}' if kt else ''
        if power_txt(h):
            tg = f' {power_txt(h)}' + tg
        if info.get('ai'):
            fk = f" 複{h['AI複勝率']*100:.0f}%" if h.get('AI複勝率') else ''
            ev = f" 期待値{h['期待値']:.2f}" if h.get('期待値') is not None else ''
            lines.append(f"{mk} {h['馬番']:>2} {h['馬名']}{kt}　{h['オッズ']:.1f}倍({nk})　AI{h['目安勝率']*100:.0f}%{fk}{ev}{tg}")
        else:
            lines.append(f"{mk} {h['馬番']:>2} {h['馬名']}{kt}　{h['オッズ']:.1f}倍({nk})　目安{h['目安勝率']*100:.0f}%{tg}")
    um = umatan(hs)
    if um:
        lines.append('馬単: ' + ' / '.join(f"{a}→{b}({p*100:.0f}%)" for p, a, b in um))
    if info.get('grade') and info.get('nankan', True):
        lines.append('※ 重賞は人気どおりでも複勝の払戻が低め（同じ人気帯より −7）')
    if info.get('kochi'):
        st = sanrentan(hs)
        if st:
            src = 'AI勝率から見た的中率' if info.get('ai') else 'オッズから見た的中率'
            lines.append(f'三連単（{src}）: ' + ' / '.join(f"{a}→{b}→{c}({p*100:.1f}%)" for p, a, b, c in st))
    return '\n'.join(lines)


FOOTER_KOCHI = ('🤖高知ファイナルは AI の勝率（AI%）・3着内率（複%）・期待値。AI は地方全場の結果を1つの物差しにそろえた「力」・馬場の速さを直した「時計」・騎手と厩舎の近況・馬柱を見る（人気とオッズは入れていない）。'
                '学習外のファイナル 75R で ◎の勝率 20%（1番人気は 29%）・3着内 53%（57%）。ファイナルは市場の方がまだ正確。'
                '⚖️体重+6〜11kg と 📉体重−10kg以下 は3着内が同じオッズより −3〜−4pt（表示だけ）。'
                '🪫前走好走で4〜8番人気・🛌休み明け36日以上・🚚転入初戦 は5年でほぼ毎年、人気ほど走らない（表示だけ）。'
                '🐢前走出遅れ（人気より走る）・🔁叩いて良くなる型（売れすぎ）は、前走後の騎手コメントから（表示だけ）。'
                '100%は超えない。')


FOOTER_AI = ('🤖南関東は AI の勝率（AI%）・3着内率（複%）・期待値（AI勝率×単勝）。印は AI の順。'
             'AI は南関東4場の全レースの結果（2022-12〜）から、相手関係で出した「力」・馬場の速さを直した「時計」・騎手と厩舎と父の近況・レースの流れを見る。人気とオッズは入れていない。'
             '学習外の年（2024〜2026・9,632R）で ◎の勝率 39%（前の版 35%・1番人気は 43%）・3着内 71%（65%・74%）。'
             '💣AI上位の人気薄＝AI上位5頭で6番人気以下。⚠️AIが低い人気馬＝1〜3番人気でAI9位以下。'
             '🫧売れすぎの人気馬＝1〜3番人気（◎以外）で、近走・厩舎・時計などをまとめて見るとオッズほどは勝っていない馬（判定にだけ投稿時のオッズを使う）。'
             '🔄巻き返し候補＝前走が6着以下の大敗なのに AI は3番手以内（人気は見ていない）。'
             '🌀見えない不利＝前走で速い流れや差し有利の馬場を先行して負けた、またはいつもの位置を取れずに負けた馬（AI 4番手以下に表示）。'
             '市場（単勝オッズ）の方がまだ正確で、100%は超えない。タグは表示だけ。')


FOOTER = ('目安勝率 = 単勝オッズの勝率 × JRA所属1.3（南関東の交流重賞は掛けない）× 7歳以上0.8 × 父の型（🟫ダート血統1.08・🌱芝血統0.91）。'
          'ほかのタグは表示だけ（組み合わせの相手選びの目安）。🏁船橋短距離の外枠＝ダ1000・1200で外から25%の馬番（3着内 +3pt・5年すべてプラス）。'
          '🚌浦和へ遠征＝他の南関3場の厩舎の馬（複勝回収85%・同じオッズなら72%・5年すべてプラス）。'
          '🏚️人気が先行する厩舎＝前の年まで馬がオッズほど来ていない厩舎の1〜6番人気（72%・78%・3年すべてマイナス）。'
          'AI は使っていない。南関東も市場は正確で、100%を超える条件は見つかっていない。')


FOOTER_OTHER = ('南関東以外の重賞（交流重賞を除く）は、地方全場を1つの物差しにそろえた AI。学習外 188R で ◎の勝率 46%（1番人気 47%）・3着内 78%（81%）。'
                'AI が使えないときだけ 単勝オッズの勝率 × JRA所属1.3 × 7歳以上0.8 の目安。')

FOOTER_JPN = ('GI・JpnI の AI は、主催者が出すプレレーティングで勝率を直している（牝馬は混合戦だけ+4・レーティングの無い馬はそのまま）。'
              '✈️海外帰り＝前走が海外の馬。AIは海外の走の中身を読めず低めに出る（43頭で実際10勝・AIの見込み6勝）。オッズはほぼ見込みどおり。'
              '交流重賞のタグ（表示だけ）: 🌿前走芝＝前走が芝の中央馬。3着内が同じオッズより −15pt・複回41（2019〜2026・335R）。'
              '🏠地方の1番人気＝地方馬で一番売れている馬。3着内 −5pt・複回53（8年中7年マイナス）。'
              '地方馬をまとめて買っても市場どおりで、穴は「地方が強い」より「中央の芝帰りが売れすぎ」から出る。'
              '🪶軽ハンデの人気馬＝牡に換算した斤量が一番重い馬より4kg以上軽く5倍以下。JRAのハンデ戦で3着内 +7〜9pt（前後半とも）・交流 +9（24頭）。'
              '斤量そのもの（重い・軽い・前走からの増減）は市場に入っている。')


def collect(date8: str, now=None, min_lead_min=3, lst=None):
    """その日の南関東 場ごとの最後の3レースを集める → (発走前のレース, 発走済みの race_id)。"""
    out, gone = [], []
    for rid in race_ids(date8, lst):
        info = build_race(rid)
        if info is None:
            continue
        if now is not None and info['time']:
            hh, mm = map(int, info['time'].split(':'))
            st = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
            if st - now < datetime.timedelta(minutes=min_lead_min):
                gone.append(f"{info['place']}{info['R']}R")
                continue
        out.append(info)
    out.sort(key=lambda x: (x['time'], x['place']))
    return out, gone
