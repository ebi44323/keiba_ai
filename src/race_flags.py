"""前走で何があったか（展開負け・不利・出遅れ…）を出走馬に付ける。表示専用。

★2026-12-19 追加。勝率・◎・EV には一切使わない（res_df に '前走フラグ' '前走メモ' 列を足すだけ）。
材料は build_race_flags.py が作る race_flags.csv（リポジトリ同梱・毎週更新）。
「本当の前走」とフラグの付いた走が一致したときだけ付ける（最新_日付 は inference で馬柱から上書き済み）。
"""
import logging
import os
import re

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)
_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'race_flags.csv')
_CACHE = {}

# 表示: フラグ → (短いタグ, 色クラス)。'g'=見直し候補 / 'w'=過大評価注意 / 'n'=中立
TAGS = {
    '展開負け強': ('🌀展開負け強', 'g'),
    '展開負け': ('🌀展開負け', 'g'),
    '馬場負け': ('🌀馬場負け', 'g'),
    # 前走10着以下・勝ち馬から1.0秒以内。今走が芝のときだけ付ける（ダートは効かない）。
    # 複回 87（見込み71・95%区間 79〜95・見込み超の確率100%）・5年すべてプラス・100は超えない（docs/remeasure_2026-12-21.md）
    '着順負け': ('📏着順ほど負けてない', 'g'),
    # いつも前なのに前走は1角で後ろ25%に下がって負けた（芝だけ・前走から120日以内）。複回115・見込み71・5年すべてプラス
    '位置負け': ('🔙位置取り負け', 'g'),
    # 不利・出遅れは「起きた事実」として中立色。次走で買い材料になる裏付けは無い
    # （払戻を全部使って 被害馬 複回75・見込み73、被害で負けた馬 68・見込み69＝市場どおり。docs/remeasure_2026-12-21.md）
    '被害': ('🚧前走不利', 'n'),
    '出遅れ': ('🐢前走出遅れ', 'n'),
    'ゲート': ('🚪ゲート難', 'n'),
    '楽逃げ好走': ('🐌前走楽逃げ', 'w'),
    '疾病': ('🩸前走疾病', 'w'),
    # 今走の材料（2026-12-19 追加・前走ではないが同じ列に載せる）。docs/jockey_weight_2026-12-19.md
    '騎手強化': ('🏇騎手強化', 'g'),   # 乗り替わりで大きく強い騎手に（複回80・見込み74・見込み超の確率99.6%・100未満）
    '軽量': ('⚖️軽量注意', 'w'),       # レース平均より2kg以上軽い（毎年 同じ人気帯より −2〜−12pt）
    'ルメ人気薄': ('🧢ルメールの人気薄', 'w'),  # 単勝8〜30倍のルメール騎手（454頭で単回38・見込み80・5年ともマイナス・v2026-12-26a）
    '腕人気薄': ('🏅腕で人気薄', 'g'),  # 上位10%の騎手が8番人気以下に乗る（複回73・見込み67・見込み超の確率92%・100未満）
    '西遠征': ('🚚関東馬の西遠征', 'w'),
    # 上位3頭の支持（単勝の勝率の上位3頭の合計）が45%以下の混戦で9番人気以下（2026-12-21・表示だけ）。
    # 確定オッズで 複回102（見込み71・95%区間84〜126・5年すべてプラス）・芝1400以下 119。3着内は値段どおりで複勝の配当が膨らむ形。
    # 朝のオッズで同じかは未確認（docs/remeasure_2026-12-21.md）
    '混戦人気薄': ('🌪️混戦の人気薄', 'g'),
    # 父の産駒がダートを走る割合が50%未満（芝の血統）で、芝しか走っていない馬が初めてダートに出る（2026-12-21・表示だけ）。
    # 2023〜2026 の 5,271頭で 複回57（見込み72・95%区間52〜63・見込み超の確率0%）・4年すべてマイナス・どの人気帯もマイナス。
    # 1〜5番人気で 3着内 −7.5pt・複回70（見込み81）。父の型を2022年だけで決めても同じ（docs/sire_2026-12-21.md）
    '芝血統初ダ': ('🌱芝血統の初ダート', 'w'),
    # 調教師が前走と違い、前走から90日以上あいた馬の9番人気以下（2026-12-21・表示だけ）。
    # 1,150頭で 複回34（見込み59・見込み超0.1%）・3着内 −1.8pt・5年すべてマイナス。人気馬（1〜8番人気）は市場どおり（docs/more_2026-12-21.md）
    '転厩休み明け': ('🔀転厩・休み明け', 'w'),
    # 12〜2月の牡馬・セン馬と一緒のレースに出る3歳以上の牝馬で1〜5番人気（2026-12-21・表示だけ）。
    # 2,877頭で 複回70（見込み81・95%区間 66〜75・見込み超0%）・3着内 −4.7pt・前後半 −14/−9・5年すべてマイナス。12・1・2月どれも。
    # 6〜8月は逆に少し走る（複回 81〜86）。牝馬限定戦は付けない（docs/more_2026-12-21.md）
    '冬の牝馬': ('❄️冬の牝馬', 'w'),
    # 札幌・函館・小倉で、前走も同じ場（60日以内）の1〜6番人気＝滞在組の人気馬（2026-12-21・表示だけ）。
    # 5,418頭で 複回75（見込み81・見込み超0%）・単回67（見込み80）・前後半 −6/−6・5年すべてマイナス。4〜6番人気は 70 vs 79。
    # よそから移ってきた人気馬は市場どおり（83 vs 81）。新潟・福島・中央4場の同じ場は −2 前後で付けない（docs/more_2026-12-21.md）
    '滞在人気': ('🏨滞在の人気馬', 'w'),
    # 前走1番人気で4着以下に負けた馬が今回2〜6番人気（2026-12-21・表示だけ）。
    # 3,526頭で 複回76（見込み81・見込み超0.5%）・単回 4〜6番人気で65（見込み80）・前後半 −3/−7・5年すべてマイナス。
    # ダート・前走から36日以上・昇級で強い（docs/more_2026-12-21.md）
    '前走1人気負け': ('👎前走1番人気で負け', 'w'),
    # AI の◎（1番手）なのに単勝7〜30倍（2026-12-26・新AIの平地・新馬戦以外・表示だけ・docs/nakayama_shiba_2026-12-26.md）。
    # 学習外3年 385頭で 単回136（95%区間 101〜173・見込み77）・複回98。AI 2番手以下の同じオッズは 75〜87。
    # 当たるのは8回に1回。年ごとに 153/164/84 と2026年は落ちている。確定オッズでの数字（オッズが2割動く想定だと下がる）。
    'おいしい◎': ('💰おいしい◎', 'g'),
    # 前走6着以下（着順が後ろ半分）の馬を AI が3番手以内にした（2026-12-22・新AIの平地だけ・人気/オッズは条件に使わない）。
    # 学習外3年 3,566頭で 複回87（見込み81・見込み超100%・3年とも +5〜+9）・単回86（79）。同じ負け方でも AI 4番手以下は見込みどおり（66 vs 65）。
    # 旧「💪前走大敗でも人気」（前走7着以下・2〜3番人気）はこれに置き換えた（docs/tags_2026-12-22.md）
    '巻き返し': ('🔄巻き返し候補', 'g'),
    # ふだんは後ろ（過去3走の1角の平均が後ろ55%）なのに、1角の位置の予想では前40%以内（2026-12-28・src/jra_pos.py・人気/オッズは使わない）。
    # 学習外3年 5,734頭で 複回82（見込み77・見込み超97%・3年とも +4〜+6）・単回86（76）。AI 4〜8番手は 87 vs 78。
    # 実際に前40%以内を取るのは 61%（ふだん後ろの残りの馬は 22%）。docs/position_2026-12-28.md
    '前へ': ('🏃今回は前に行けそう', 'g'),
    # 前走芝→今走ダートで、その乗せ替えの成績が良い／悪い調教師（2026-12-21・表示だけ・docs/trainer_2026-12-21.md）。
    # 調教師は過去の年だけで選び、次の年で確かめた（2023〜2026 の4回）。
    # 得意（上位20%）の1〜6番人気: 763頭で 複回89（見込み81・見込み超96%）・4年すべてプラス。
    # 苦手（下位20%）の4番人気以下: 1,867頭で 複回55（見込み70・見込み超0.4%）・3着内 −3.0pt・4年すべてマイナス。
    '芝ダ得意厩舎': ('🏡芝→ダが得意な厩舎', 'g'),
    '芝ダ苦手厩舎': ('🏚️芝→ダが苦手な厩舎', 'w'),
    # 前走から180日以上あいた1〜6番人気（平地・2026-12-21・表示だけ）。調教師で分けても差は続かない（どの厩舎でも売れすぎ）。
    # 2,263頭で 複回75（見込み81・見込み超1%）・単回69（見込み80）・3着内 −5.9pt・5年すべてマイナス。
    '半年休み人気': ('🗓️半年ぶりの人気馬', 'w'),
    # 同じ作り方（その条件の出走だけで調教師を選び、次の年で測る・2023〜2026 の4回。docs/trainer_2026-12-21.md）:
    # 2歳戦が得意（上位20%）の4番人気以下: 4,127頭で 複回79（見込み70）・4年すべてプラス（1〜3番人気は 85 vs 84）。
    # 乗り替わりが苦手（下位20%）の4番人気以下: 17,423頭で 複回63（見込み70・見込み超0%）・4年すべてマイナス。
    # ダートが苦手（下位20%）の4番人気以下: 12,089頭で 複回64（見込み70）・4年すべてマイナス。
    # 5歳以上が苦手（下位20%）: 7,378頭で 複回66（見込み73・見込み超0.7%）・1〜3番人気でも 74 vs 82（3着内 −4.6pt）・4年すべてマイナス。
    '2歳得意厩舎': ('🧒2歳戦が得意な厩舎', 'g'),
    '乗替苦手厩舎': ('🪢乗り替わりが苦手な厩舎', 'w'),
    'ダ苦手厩舎': ('🏜️ダートが苦手な厩舎', 'w'),
    '古馬苦手厩舎': ('🍂5歳以上が苦手な厩舎', 'w'),
    # 不良馬場（予想した時点の馬場）で、ベスト3走のスピード指数がメンバーの上位半分 かつ AI上位5頭（2026-12-21・表示だけ・人気/オッズは条件に使わない）。
    # 2024〜2026（AIは学習外）805頭で 複回88（見込み82・見込み超96%・3年すべてプラス）。AIを外しても 3,412頭で 85.8 vs 77.4・5年すべてプラス。
    # 渋った馬場ほど能力の差が値段に入りきらない（良 +0.9 → 不良 +8.4。下半分は逆に −7.7）。重はほとんど差がないので付けない。
    # 見込みは確定オッズ・馬場はレース時のもの。朝の馬場・朝のオッズでは未確認（docs/floor_2026-12-21.md）
    '不良能力': ('💧不良で能力上位', 'g'),
    # 障害レースだけ（2026-12-19・docs/shogai_2026-12-19.md）。同じ人気帯との複回差・前後半とも同じ向き
    # 2026-12-19 追記: コースで分かれる（docs/shogai_2026-12-19.md「コース別」）
    '障害2〜3戦目': ('🪜障害2〜3戦目', 'g'),  # 中山・京都・阪神・小倉だけ: 複回112%（見込み78・95%区間93〜135・100超の確率88%・5年すべてプラス）。他の4場は86（見込み77）で付けない
    '初障害': ('🔰初障害', 'w'),              # −20
    '平地2勝': ('🐎平地2勝以上', 'w'),          # −17
    '障害休み明け': ('🛌休み明け', 'w'),         # 90日以上 −14
    '障害7歳': ('👴7歳以上', 'w'),            # 中山・京都だけ −26（4/5年マイナス）。他の6場は −2 で付けない
}
_ORDER = list(TAGS)


def _load() -> pd.DataFrame:
    mt = os.path.getmtime(_PATH) if os.path.exists(_PATH) else None
    if _CACHE.get('mt') != mt:
        df = pd.read_csv(_PATH, dtype=str).fillna('') if mt else pd.DataFrame(
            columns=['馬ID', '日付', 'レースID', 'フラグ', '内容'])
        df['馬ID'] = df['馬ID'].str.zfill(10)
        _CACHE.update(mt=mt, df=df.set_index(['馬ID', '日付']))
    return _CACHE['df']


def attach_prev_flags(df: pd.DataFrame, race_date=None) -> pd.DataFrame:
    """df（馬ID・最新_日付 を持つ）に '前走フラグ'（'|'区切り）と '前走メモ' を足して返す。
    race_date があれば 🔙位置取り負け は前走から120日以内だけ（121日以上は効かない）。"""
    df = df.copy()
    df['前走フラグ'], df['前走メモ'] = '', ''
    if '馬ID' not in df.columns or '最新_日付' not in df.columns:
        return df
    tb = _load()
    if tb.empty:
        return df
    dates = pd.to_datetime(df['最新_日付'], errors='coerce').dt.strftime('%Y-%m-%d')
    for idx, hid, d in zip(df.index, df['馬ID'].astype(str).str.zfill(10), dates):
        if not isinstance(d, str) or (hid, d) not in tb.index:
            continue
        r = tb.loc[(hid, d)]
        if isinstance(r, pd.DataFrame):
            r = r.iloc[0]
        fl = [f for f in _ORDER if f in str(r['フラグ']).split('|')]
        if '展開負け強' in fl and '展開負け' in fl:
            fl.remove('展開負け')
        memo = str(r['内容'])
        turf = str(df.at[idx, '芝/ダート'] if '芝/ダート' in df.columns else '') == '芝'
        if '着順負け' in fl and not turf:
            fl.remove('着順負け')   # 芝だけ（ダートは同じ型でも効かない）
            memo = ' / '.join(m for m in memo.split(' / ') if '勝ち馬から' not in m)
        far = race_date is not None and (pd.Timestamp(race_date) - pd.Timestamp(d)).days > 120
        if '位置負け' in fl and (not turf or far):
            fl.remove('位置負け')   # 芝・120日以内だけ（ダートは逆向き 58/70）
            memo = ' / '.join(m for m in memo.split(' / ') if 'いつもは前なのに' not in m)
        df.at[idx, '前走フラグ'] = '|'.join(fl)
        df.at[idx, '前走メモ'] = memo
    return df


_JPATH = os.path.join(os.path.dirname(_PATH), 'jockey_power.csv')
JCHG_TH = 0.0125     # 新騎手の残差 − 前走騎手の残差 の上位10%点（2023〜2026・乗り替わりのみ）
LIGHT_TH = -2.0      # レース平均からの斤量差（kg）
JTOP_TH = 0.0097     # 騎手の残差の上位10%点（2023〜2026・騎乗100回以上・騎乗数で重み）
JTOP_NINKI = 8       # 何番人気以下で 🏅腕で人気薄 を付けるか
WEST3 = ('京都', '阪神', '中京')
KONSEN_TOP3 = 0.45   # 上位3頭の支持がこれ以下なら混戦
KONSEN_NINKI = 9     # 何番人気以下に 🌪️混戦の人気薄 を付けるか
KONSEN_COVER = 0.8   # オッズが取れた馬がこの割合未満なら判定しない


def konsen_share(odds, got=None):
    """上位3頭の支持（1/オッズを合計1にして上位3頭を足したもの）。オッズが足りなければ None。"""
    o = pd.to_numeric(pd.Series(list(odds)), errors='coerce')
    if got is not None:
        o = o.where(pd.Series(list(got)).fillna(False).astype(bool).values)
    o = o[(o > 0)]
    if len(o) < 5 or len(o) < KONSEN_COVER * len(list(odds)):
        return None
    q = (1 / o).sort_values(ascending=False)
    return float(q.iloc[:3].sum() / q.sum())


def _jkey(name) -> str:
    """騎手名を照合用に: 空白・見習い記号を除き先頭4文字（netkeiba は4文字に切り詰めて表示する）。"""
    import re
    n = re.sub(r'[\s\u3000\u2606\u25b2\u25b3\u25c7\u2605\[\]]', '', str(name or ''))
    return '' if n in ('', 'nan', 'None', '不明') else n[:4]


def _jockey_table() -> dict:
    mt = os.path.getmtime(_JPATH) if os.path.exists(_JPATH) else None
    if _CACHE.get('jmt') != mt:
        tb = {}
        if mt:
            j = pd.read_csv(_JPATH, dtype={'騎手ID': str})
            for nm, r, n in sorted(zip(j['騎手'], j['残差'], j['騎乗数']), key=lambda x: x[2]):
                tb[_jkey(nm)] = float(r)   # 同じ4文字は騎乗数の多い方が残る
        _CACHE.update(jmt=mt, jtb=tb)
    return _CACHE['jtb']


_JUMP_PATH = os.path.join(os.path.dirname(_PATH), 'jump_history.csv')
_TURF_PATH = os.path.join(os.path.dirname(_PATH), 'turf_only.csv')
_TR_PATH = os.path.join(os.path.dirname(_PATH), 'last_trainer.csv')
WINTER_MONTHS = (12, 1, 2)
STAY_VENUES = ('札幌', '函館', '小倉')
STAY_DAYS, STAY_NINKI = 60, 6
TENKYU_DAYS = 90
SD_GOOD_NINKI = 6      # 🏡 は1〜6番人気
SD_BAD_NINKI = 4       # 🏚️ は4番人気以下
REST_LONG_DAYS, REST_LONG_NINKI = 180, 6
_SD_PATH = os.path.join(os.path.dirname(_PATH), 'trainer_cond.csv')
TENKYU_NINKI = 9


def _trainer_table() -> dict:
    mt = os.path.getmtime(_TR_PATH) if os.path.exists(_TR_PATH) else None
    if _CACHE.get('trmt') != mt:
        tb = {}
        if mt:
            t = pd.read_csv(_TR_PATH, dtype=str).fillna('')
            tb = dict(zip(t['馬ID'].str.zfill(10), zip(t['調教師'], t['最終日付'])))
        _CACHE.update(trmt=mt, trtb=tb)
    return _CACHE['trtb']


def _sd_table() -> dict:
    mt = os.path.getmtime(_SD_PATH) if os.path.exists(_SD_PATH) else None
    if _CACHE.get('sdmt') != mt:
        tb = {}
        if mt:
            t = pd.read_csv(_SD_PATH, dtype=str).fillna('')
            tb = {}
            for c, n, k in zip(t['条件'], t['調教師'], t['区分']):
                tb.setdefault(c, {})[n] = k
        _CACHE.update(sdmt=mt, sdtb=tb)
    return _CACHE['sdtb']


def _sd_kind(trainer, cond='芝ダ') -> str:
    """条件・調教師名 → '得意' / '苦手' / ''。出馬表の名前が短いことがあるので、完全一致が無ければ頭が一致する1人だけ。"""
    tb = _sd_table().get(cond, {})
    name = _tr_norm(trainer)
    if not tb or not name or name == '不明':
        return ''
    if name in tb:
        return tb[name]
    hits = [k for k in tb if k.startswith(name) or name.startswith(k)]
    return tb[hits[0]] if len(hits) == 1 else ''


def _tr_norm(x) -> str:
    return re.sub(r'\[.\]|[\s　]|美浦|栗東', '', str(x or ''))


def tenkyu_flags(df: pd.DataFrame, ninki=None) -> list:
    """🔀転厩・休み明け（行ごとの True/False）。表の最後の出走が馬柱の前走と同じ日で、調教師が違い、
    前走から TENKYU_DAYS 日以上、TENKYU_NINKI 番人気以下。名前は短縮されることがあるので頭が一致すれば同じ人とみる。"""
    out = [False] * len(df)
    if '調教師' not in df.columns or '馬ID' not in df.columns or ninki is None:
        return out
    tb = _trainer_table()
    if not tb:
        return out
    rest = pd.to_numeric(df['休養日数'], errors='coerce') if '休養日数' in df.columns else None
    for i, idx in enumerate(df.index):
        if pd.isna(ninki.iloc[i]) or ninki.iloc[i] < TENKYU_NINKI:
            continue
        hit = tb.get(str(df.at[idx, '馬ID']).zfill(10))
        if not hit:
            continue
        prev_tr, last = hit
        if '最新_日付' in df.columns:
            pd_ = pd.to_datetime(str(df.at[idx, '最新_日付']), errors='coerce')
            if pd.notna(pd_) and pd_.strftime('%Y-%m-%d') != last:
                continue   # 表より後に走っている（その走の調教師は分からない）
        if rest is not None and pd.notna(rest.iloc[i]):
            days = rest.iloc[i]
        else:
            days = None
        if days is None or days < TENKYU_DAYS:
            continue
        now, prev = _tr_norm(df.at[idx, '調教師']), _tr_norm(prev_tr)
        if not now or now == '不明' or not prev or now.startswith(prev) or prev.startswith(now):
            continue
        out[i] = True
    return out
_SIRE_PATH = os.path.join(os.path.dirname(_PATH), 'sire_dirt_rate.csv')
SIRE_TURF_TH = 0.5   # 父の産駒のダ率がこれ未満なら芝の血統


def _turf_tables():
    """(芝しか走っていない馬 {馬ID: 最終日付}, 父 → ダ率)。ファイルが無ければ空。"""
    mt = tuple(os.path.getmtime(p) if os.path.exists(p) else None for p in (_TURF_PATH, _SIRE_PATH))
    if _CACHE.get('turfmt') != mt:
        turf, sire = {}, {}
        if mt[0]:
            t = pd.read_csv(_TURF_PATH, dtype=str)
            turf = dict(zip(t['馬ID'].str.zfill(10), t['最終日付']))
        if mt[1]:
            r = pd.read_csv(_SIRE_PATH)
            sire = dict(zip(r['父'].astype(str), r['ダ率']))
        _CACHE.update(turfmt=mt, turftb=(turf, sire))
    return _CACHE['turftb']


def turf_sire_first_dirt(df: pd.DataFrame) -> list:
    """🌱芝血統の初ダート（行ごとの True/False）。今走がダートで、芝しか走っていない馬（turf_only.csv）、
    父のダ率 < SIRE_TURF_TH。表より後にダートを走った馬（馬柱の前走がダートで表の最終日付より新しい）は外す。"""
    out = [False] * len(df)
    if '芝/ダート' not in df.columns or '馬ID' not in df.columns or '父' not in df.columns:
        return out
    turf, sire = _turf_tables()
    if not turf or not sire:
        return out
    for i, idx in enumerate(df.index):
        if str(df.at[idx, '芝/ダート']) != 'ダート':
            continue
        last = turf.get(str(df.at[idx, '馬ID']).zfill(10))
        dr = sire.get(str(df.at[idx, '父']))
        if last is None or dr is None or dr >= SIRE_TURF_TH:
            continue
        prev_t = str(df.at[idx, '最新_芝ダート']) if '最新_芝ダート' in df.columns else ''
        prev_d = pd.to_datetime(str(df.at[idx, '最新_日付']), errors='coerce') if '最新_日付' in df.columns else pd.NaT
        if prev_t == 'ダート' and pd.notna(prev_d) and prev_d > pd.to_datetime(last):
            continue
        out[i] = True
    return out


def _jump_table() -> dict:
    mt = os.path.getmtime(_JUMP_PATH) if os.path.exists(_JUMP_PATH) else None
    if _CACHE.get('jumpmt') != mt:
        tb = {}
        if mt:
            j = pd.read_csv(_JUMP_PATH, dtype={'馬ID': str})
            for h, n, w, d in zip(j['馬ID'].str.zfill(10), j['障害数'], j['平地勝数'], j['最終日付']):
                tb[h] = (int(n), int(w), str(d))
        _CACHE.update(jumpmt=mt, jumptb=tb)
    return _CACHE['jumptb']


# 障害のコース別（2026-12-19・615R）。7歳以上が走らないのは中山・京都だけ。
# 障害2〜3戦目が人気より走るのは中山・京都・阪神・小倉（新潟・福島・東京・中京はほぼ人気どおり）。
JUMP_OLD_PLACES = ('中山', '京都')
JUMP_GOOD_PLACES = ('中山', '京都', '阪神', '小倉')


def jump_flags(df: pd.DataFrame, ninki=None) -> list:
    """障害レースの各馬のタグ（行ごとのリスト）。障害でなければ全部空。
    障害数は jump_history.csv（毎週）。表より後に障害を走った馬は、馬柱の前走が障害なら1つ足す。
    注意のタグは 1〜5番人気 か AI上位5頭（df が勝率順）だけに付ける。"""
    out = [[] for _ in range(len(df))]
    if '芝/ダート' not in df.columns or not (df['芝/ダート'].astype(str) == '障害').any():
        return out
    tb = _jump_table()
    if not tb and not os.path.exists(_JUMP_PATH):
        return out
    age = pd.to_numeric(df.get('年齢'), errors='coerce') if '年齢' in df.columns else None
    rest = pd.to_numeric(df.get('休養日数'), errors='coerce') if '休養日数' in df.columns else None
    place = df['競馬場'].astype(str) if '競馬場' in df.columns else None
    for i, idx in enumerate(df.index):
        pl = place.iloc[i] if place is not None else ''
        hid = str(df.at[idx, '馬ID']).zfill(10) if '馬ID' in df.columns else ''
        n, w, last = tb.get(hid, (0, 0, ''))
        prev_d = str(df.at[idx, '最新_日付']) if '最新_日付' in df.columns else ''
        prev_t = str(df.at[idx, '最新_芝ダート']) if '最新_芝ダート' in df.columns else ''
        try:
            newer = pd.to_datetime(prev_d, errors='coerce') > pd.to_datetime(last or '1900-01-01')
        except Exception:
            newer = False
        if prev_t == '障害' and newer:
            n += 1
        bad = []
        if n == 0:
            bad.append('初障害')
        if w >= 2:
            bad.append('平地2勝')
        if rest is not None and pd.notna(rest.iloc[i]) and rest.iloc[i] >= 90:
            bad.append('障害休み明け')
        if age is not None and pd.notna(age.iloc[i]) and age.iloc[i] >= 7 and pl in JUMP_OLD_PLACES:
            bad.append('障害7歳')
        if not bad and n in (1, 2) and (place is None or pl in JUMP_GOOD_PLACES):
            out[i].append('障害2〜3戦目')
        cand = i < 5 or (ninki is not None and pd.notna(ninki.iloc[i]) and ninki.iloc[i] <= 5)
        if bad and cand:
            out[i].extend(bad)
    return out


def attach_today_flags(df: pd.DataFrame, race_date=None) -> pd.DataFrame:
    """今走の材料のタグを '前走フラグ' に足す。表示専用（docs/jockey_weight / trainer_jockey_2026-12-19.md）。
    騎手強化: 前走と騎手が違い、新騎手の残差 − 前走騎手の残差 ≥ JCHG_TH。
    軽量: 斤量がレース平均より 2kg 以上軽い。
    腕人気薄: 騎手の残差 ≥ JTOP_TH かつ 単勝オッズ順で JTOP_NINKI 番人気以下（オッズ未取得の馬は付けない）。
    西遠征: 所属が美浦 かつ 競馬場が京都・阪神・中京。1〜5番人気 か AI上位5頭（df が勝率順に並んでいる前提）だけ。
    ルメ人気薄: lemaire_long（オッズ未取得の馬は付けない）。
    混戦人気薄: 上位3頭の支持が KONSEN_TOP3 以下のレースで KONSEN_NINKI 番人気以下（オッズが8割以上取れたときだけ）。
    芝血統初ダ: turf_sire_first_dirt。1〜5番人気 か AI上位5頭だけ。
    転厩休み明け: tenkyu_flags（9番人気以下だけ）。
    滞在人気: 札幌・函館・小倉で 前走場 が同じ・休養日数 60日以内・1〜6番人気。
    おいしい◎: 新AIの平地・新馬戦以外で AI の1番手が単勝 HON_LO〜HON_HI 倍（オッズは表示の判定だけ。ルメ人気薄とは重ねない）。
    巻き返し: 新AIの平地で AI 3番手以内・comeback()（前走6着以下で着順が後ろ半分）。人気・オッズは使わない。
    前へ: 新AIの平地で inference が '前へ' を立てた馬（ふだんは後ろ・今回は前と予想）。人気・オッズは使わない。
    前走1人気負け: 前走人気 が1・最新_着順 が4以下・今回2〜6番人気。
    芝ダ得意厩舎 / 芝ダ苦手厩舎: 最新_芝ダート が芝で今走ダート・trainer_shiba_da.csv の区分（得意は1〜6番人気・苦手は4番人気以下）。
    半年休み人気: 平地で休養日数 180日以上・1〜6番人気。
    2歳得意厩舎（2歳・4番人気以下）/ 古馬苦手厩舎（5歳以上）/ 乗替苦手厩舎（騎手が前走と違う・4番人気以下）/
    ダ苦手厩舎（ダート・4番人気以下・芝ダ苦手厩舎と重ねない）: trainer_cond.csv の条件ごとの区分。
    不良能力: 馬場が不良・平地・ベスト3走のスピード指数がメンバー上位半分・AI上位5頭（人気・オッズは使わない）。
    冬の牝馬: race_date が12〜2月・牡馬かセン馬もいるレース・3歳以上の牝馬・1〜5番人気。"""
    df = df.copy()
    if '前走フラグ' not in df.columns:
        df['前走フラグ'], df['前走メモ'] = '', ''
    tb = _jockey_table()
    kin = pd.to_numeric(df.get('斤量'), errors='coerce') if '斤量' in df.columns else None
    kdiff = (kin - kin.mean()) if kin is not None else None
    ninki = None
    if '単勝オッズ' in df.columns:
        ninki = pd.to_numeric(df['単勝オッズ'], errors='coerce').rank(method='min')
        if 'オッズ取得' in df.columns:
            ninki = ninki.where(df['オッズ取得'].fillna(False).astype(bool))
    share = konsen_share(df['単勝オッズ'], df['オッズ取得'] if 'オッズ取得' in df.columns else None) \
        if '単勝オッズ' in df.columns else None
    try:
        jf = jump_flags(df, ninki)
    except Exception as e:
        logger.warning(f'障害のタグをスキップ: {e}')
        jf = [[] for _ in range(len(df))]
    try:
        tk = tenkyu_flags(df, ninki)
    except Exception as e:
        logger.warning(f'転厩・休み明けをスキップ: {e}')
        tk = [False] * len(df)
    try:
        fd = turf_sire_first_dirt(df)
    except Exception as e:
        logger.warning(f'芝血統の初ダートをスキップ: {e}')
        fd = [False] * len(df)
    lem = [False] * len(df)
    if ninki is not None and '騎手' in df.columns:
        lem = lemaire_long(df['騎手'], pd.to_numeric(df['単勝オッズ'], errors='coerce').where(ninki.notna()))
    debut = '新馬フラグ' in df.columns and bool((pd.to_numeric(df['新馬フラグ'], errors='coerce') == 1).all())
    new_ai = 'AIの版' in df.columns and len(df) > 0 and str(df['AIの版'].iloc[0]) == '新'
    winter_mare = [False] * len(df)
    if race_date is not None and ninki is not None and '性齢' in df.columns:
        try:
            if pd.Timestamp(race_date).month in WINTER_MONTHS:
                sa = df['性齢'].astype(str)
                sex = sa.str.extract(r'([牡牝セ])')[0]
                age = pd.to_numeric(sa.str.extract(r'(\d+)')[0], errors='coerce')
                if (sex.isin(['牡', 'セ'])).any():
                    winter_mare = list((sex == '牝') & (age >= 3) & (ninki <= 5).fillna(False))
        except Exception as e:
            logger.warning(f'冬の牝馬をスキップ: {e}')
    heavy_able = [False] * len(df)
    try:
        if '馬場' in df.columns and 'ベスト3走_中央値スピード指数' in df.columns and '芝/ダート' in df.columns:
            si = pd.to_numeric(df['ベスト3走_中央値スピード指数'], errors='coerce')
            rk = si.rank(ascending=False, method='min')
            half = (rk <= np.ceil(len(df) / 2)).fillna(False)
            heavy_able = list((df['馬場'].astype(str) == '不良') & df['芝/ダート'].isin(['芝', 'ダート']) & half)
    except Exception as e:
        logger.warning(f'不良で能力上位をスキップ: {e}')
    for i, idx in enumerate(df.index):
        add = list(jf[i])
        if heavy_able[i] and i < 5:   # 行は勝率順＝先頭5行が AI上位5頭
            add.append('不良能力')
        if tb and '騎手' in df.columns and '最新_騎手' in df.columns:
            now, prev = _jkey(df.at[idx, '騎手']), _jkey(df.at[idx, '最新_騎手'])
            if now and prev and now != prev and now in tb and prev in tb and tb[now] - tb[prev] >= JCHG_TH:
                add.append('騎手強化')
        if kdiff is not None and pd.notna(kdiff.iloc[i]) and kdiff.iloc[i] <= LIGHT_TH:
            add.append('軽量')
        if tb and ninki is not None and '騎手' in df.columns and pd.notna(ninki.iloc[i]) and ninki.iloc[i] >= JTOP_NINKI:
            if tb.get(_jkey(df.at[idx, '騎手']), -1) >= JTOP_TH:
                add.append('腕人気薄')
        if share is not None and share <= KONSEN_TOP3 and ninki is not None and pd.notna(ninki.iloc[i]) \
                and ninki.iloc[i] >= KONSEN_NINKI:
            add.append('混戦人気薄')
        if '所属' in df.columns and '競馬場' in df.columns:
            # 付けるのは買う候補になる馬だけ（1〜5番人気 か AI上位5頭＝行が勝率順の先頭5行）。全馬に付けると1日100頭近くなり読めない
            cand = i < 5 or (ninki is not None and pd.notna(ninki.iloc[i]) and ninki.iloc[i] <= 5)
            if cand and str(df.at[idx, '所属']) == '美浦' and str(df.at[idx, '競馬場']) in WEST3:
                add.append('西遠征')
        if tk[i]:
            add.append('転厩休み明け')
        if fd[i] and (i < 5 or (ninki is not None and pd.notna(ninki.iloc[i]) and ninki.iloc[i] <= 5)):
            add.append('芝血統初ダ')
        if winter_mare[i]:
            add.append('冬の牝馬')
        if ninki is not None and pd.notna(ninki.iloc[i]) and ninki.iloc[i] <= STAY_NINKI \
                and '前走場' in df.columns and '競馬場' in df.columns and '休養日数' in df.columns:
            ven, pv = str(df.at[idx, '競馬場']), str(df.at[idx, '前走場'])
            gap = pd.to_numeric(df.at[idx, '休養日数'], errors='coerce')
            if ven in STAY_VENUES and pv == ven and pd.notna(gap) and gap <= STAY_DAYS:
                add.append('滞在人気')
        if ninki is not None and pd.notna(ninki.iloc[i]) and 2 <= ninki.iloc[i] <= 6 \
                and '前走人気' in df.columns and '最新_着順' in df.columns:
            pn = pd.to_numeric(df.at[idx, '前走人気'], errors='coerce')
            pc = pd.to_numeric(df.at[idx, '最新_着順'], errors='coerce')
            if pn == 1 and pd.notna(pc) and pc >= 4:
                add.append('前走1人気負け')
        nk = ninki.iloc[i] if ninki is not None and pd.notna(ninki.iloc[i]) else None
        surf = str(df.at[idx, '芝/ダート']) if '芝/ダート' in df.columns else ''
        if nk is not None and surf == 'ダート' and '調教師' in df.columns \
                and str(df.at[idx, '最新_芝ダート'] if '最新_芝ダート' in df.columns else '') == '芝':
            kind = _sd_kind(df.at[idx, '調教師'])
            if kind == '得意' and nk <= SD_GOOD_NINKI:
                add.append('芝ダ得意厩舎')
            elif kind == '苦手' and nk >= SD_BAD_NINKI:
                add.append('芝ダ苦手厩舎')
        if nk is not None and '調教師' in df.columns:
            trn = df.at[idx, '調教師']
            sa = str(df.at[idx, '性齢']) if '性齢' in df.columns else ''
            m_age = re.search(r'(\d+)', sa)
            age = int(m_age.group(1)) if m_age else None
            if age == 2 and nk >= 4 and _sd_kind(trn, '2歳') == '得意':
                add.append('2歳得意厩舎')
            if age is not None and age >= 5 and _sd_kind(trn, '5歳+') == '苦手':
                add.append('古馬苦手厩舎')
            if nk >= 4 and '騎手' in df.columns and '最新_騎手' in df.columns:
                jn, jp = _jkey(df.at[idx, '騎手']), _jkey(df.at[idx, '最新_騎手'])
                if jn and jp and jn != jp and _sd_kind(trn, '乗り替わり') == '苦手':
                    add.append('乗替苦手厩舎')
            if nk >= 4 and surf == 'ダート' and 'ダ苦手厩舎' not in add and _sd_kind(trn, 'ダ') == '苦手' \
                    and '芝ダ苦手厩舎' not in add:
                add.append('ダ苦手厩舎')
        if nk is not None and nk <= REST_LONG_NINKI and surf in ('芝', 'ダート') and '休養日数' in df.columns:
            gap = pd.to_numeric(df.at[idx, '休養日数'], errors='coerce')
            if pd.notna(gap) and gap >= REST_LONG_DAYS:
                add.append('半年休み人気')
        if new_ai and i < TOP_AI and surf in ('芝', 'ダート') and '最新_着順' in df.columns:
            if comeback(df.at[idx, '最新_着順'], df.at[idx, '前走頭数'] if '前走頭数' in df.columns else None):
                add.append('巻き返し')
        if new_ai and surf in ('芝', 'ダート') and '前へ' in df.columns and str(df.at[idx, '前へ']) == 'True':
            add.append('前へ')
        if new_ai and i == 0 and nk is not None and surf in ('芝', 'ダート') and not lem[i] and not debut \
                and HON_LO <= float(df.at[idx, '単勝オッズ']) < HON_HI:
            add.append('おいしい◎')
        if lem[i]:
            add.append('ルメ人気薄')
        if add:
            cur = [f for f in str(df.at[idx, '前走フラグ'] or '').split('|') if f]
            df.at[idx, '前走フラグ'] = '|'.join(cur + add)
        if new_ai and i < TOP_AI:   # AI が3番手以内にした馬では効かない注意は出さない
            df.at[idx, '前走フラグ'] = '|'.join(f for f in str(df.at[idx, '前走フラグ'] or '').split('|') if f not in NO_TOP)
        if new_ai and i >= 5:       # 差が小さく数が多い厩舎のタグは、印の付く上位5頭だけ
            df.at[idx, '前走フラグ'] = '|'.join(f for f in str(df.at[idx, '前走フラグ'] or '').split('|') if f not in TOP5_ONLY)
    return df


# 表示のまとめ方（2026-12-22 整理・docs/tags_2026-12-22.md）。フラグ名は元のまま残し、見せるときだけまとめる。
# まとめ先の名前 → (色, {フラグ: かっこの中の理由})
GROUPS = [
    ('🌀見えない不利', 'g', {'展開負け強': '展開・強', '展開負け': '展開', '馬場負け': '馬場', '位置負け': '位置取り', '着順負け': '着差は小さい'}),
    ('🏇騎手に強み', 'g', {'騎手強化': '乗り替わりで強化', '腕人気薄': '腕のわりに人気薄'}),
    ('🏡厩舎の得意条件', 'g', {'芝ダ得意厩舎': '芝→ダート', '2歳得意厩舎': '2歳戦'}),
    ('🏚️厩舎の苦手条件', 'w', {'芝ダ苦手厩舎': '芝→ダート', '乗替苦手厩舎': '乗り替わり', 'ダ苦手厩舎': 'ダート', '古馬苦手厩舎': '5歳以上'}),
    ('🗓️長い休み明け', 'w', {'半年休み人気': '半年以上', '転厩休み明け': '転厩'}),
    ('🐎障害の不安', 'w', {'初障害': '初障害', '平地2勝': '平地2勝以上', '障害休み明け': '休み明け', '障害7歳': '7歳以上'}),
]
# 起きた事実だけのもの（次走は市場どおり）はタグにせず、「前走:」の行の文章で見せる
MEMO_ONLY = ('被害', '出遅れ', 'ゲート', '疾病')
TOP_AI = 3

# 🧢ルメール騎手の人気薄（2026-12-26・表示専用・docs/lemaire_2026-12-26.md）
LEM_LO, LEM_HI = 8.0, 30.0


# 💰おいしい◎: AI の1番手なのに単勝がこの範囲
HON_LO, HON_HI = 7.0, 30.0


def lemaire_long(jockeys, odds) -> list:
    """単勝8〜30倍のルメール騎手の馬。朝刊の注意と、🎯狙い撃ち／💥一発から外すのに使う。勝率・◎には使わない。"""
    return [bool('ルメール' in str(j) and pd.notna(o) and LEM_LO <= float(o) < LEM_HI) for j, o in zip(jockeys, pd.to_numeric(pd.Series(list(odds)), errors='coerce'))]

# AI 3番手以内の馬では効かない注意（学習外3年: 軽量 83 vs 83・前走1番人気で負け 80 vs 82・楽逃げ 82 vs 84）
NO_TOP = ('軽量', '前走1人気負け', '楽逃げ好走')

# AI 上位5頭だけに出す（厩舎は過去の年だけで選び直した 2024〜2026: 苦手3つは 65 vs 70 と差が小さく、8割は印の無い馬に付いていた）
TOP5_ONLY = ('乗替苦手厩舎', 'ダ苦手厩舎', '古馬苦手厩舎', '2歳得意厩舎')


def comeback(rank, heads=None) -> bool:
    """🔄巻き返しの「前走で大きく負けた」: 6着以下で、着順が後ろ半分（頭数が分からなければ6着以下だけ）。JRA・南関東・ばんえい共通。"""
    p, n = (pd.to_numeric(v, errors='coerce') for v in (rank, heads))
    return bool(pd.notna(p) and p >= 6 and (pd.isna(n) or p >= np.ceil(n / 2)))


def tags_of(flag_str: str) -> list:
    """'展開負け|騎手強化|軽量' → [('🌀見えない不利（展開）','g'), ('🏇騎手に強み（乗り替わりで強化）','g'), ('⚖️軽量注意','w')]。
    似たものはまとめ、買い材料 → 注意 の順に並べる。"""
    fl = [f for f in str(flag_str or '').split('|') if f in TAGS and f not in MEMO_ONLY]
    out, used = [], set()
    for f in fl:
        g = next((g for g in GROUPS if f in g[2]), None)
        if g is None:
            out.append(TAGS[f])
        elif g[0] not in used:
            used.add(g[0])
            out.append((f"{g[0]}（{'・'.join(g[2][x] for x in g[2] if x in fl)}）", g[1]))
    return sorted(out, key=lambda t: (t[1] != 'g', '💰' not in t[0], '巻き返し' not in t[0]))


# 朝刊の「タグの見方」（src/reports.py）。タグを変えたらここも直す
GUIDE = [
    ('g', '買い材料', [
        ('💰おいしい◎', 'AIの1番手なのに単勝7〜30倍。世間が見落としている形。ただし当たるのは8回に1回くらい。新馬戦と障害には付けない。'),
        ('🔄巻き返し候補', '前走で大きく負けた（6着以下）のに、AIは3番手以内。人気は見ていない。'),
        ('🏃今回は前に行けそう', 'ふだんは後ろからの馬が、相手・枠・騎手を見ると今回は前めを取れそう。実際に前を取れるのは10回に6回くらい。'),
        ('🌀見えない不利', '記録に残らない前走の負け方。速い流れを先行・馬場の偏りに逆らった・いつもの位置が取れなかった・着順ほど差がない。'),
        ('🏇騎手に強み', '乗り替わりで大きく上の騎手になった、または腕の立つ騎手が人気薄に乗る。'),
        ('🏡厩舎の得意条件', '芝→ダート替わり・2歳戦で、毎年人気以上に走らせている厩舎。'),
        ('💧不良で能力上位', '不良馬場で、近走の時計がメンバー上位。'),
        ('🌪️混戦の人気薄', '上位の支持が割れたレースの9番人気以下。複勝の配当がふくらみやすい。'),
        ('🪜障害2〜3戦目', '中山・京都・阪神・小倉の障害で、慣れてきたころ。')]),
    ('w', '注意', [
        ('❄️🏨🚚🌱', '冬の牝馬・滞在の人気馬・関東馬の西遠征・芝血統の初ダート。人気ほど走らない。'),
        ('🧢ルメールの人気薄', 'ルメール騎手の単勝8〜30倍。AIは騎手の腕で高く見るが、この形は勝ち切れない。🎯💥の対象からも外す。'),
        ('🏚️厩舎の苦手条件', 'かっこの中の条件で、毎年人気ほど走らない厩舎。'),
        ('🗓️長い休み明け', '半年ぶりの人気馬、または厩舎が変わった休み明け。'),
        ('⚖️👎🐌', '軽量・前走1番人気で負け・前走楽逃げ。AIが4番手以下にした馬だけに付く。'),
        ('🐎障害の不安', '初障害・平地2勝以上・休み明け・7歳以上。')]),
]
