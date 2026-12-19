"""前走で何があったか（展開負け・不利・出遅れ…）を出走馬に付ける。表示専用。

★2026-12-19 追加。勝率・◎・EV には一切使わない（res_df に '前走フラグ' '前走メモ' 列を足すだけ）。
材料は build_race_flags.py が作る race_flags.csv（リポジトリ同梱・毎週更新）。
「本当の前走」とフラグの付いた走が一致したときだけ付ける（最新_日付 は inference で馬柱から上書き済み）。
"""
import logging
import os

import pandas as pd

logger = logging.getLogger(__name__)
_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'race_flags.csv')
_CACHE = {}

# 表示: フラグ → (短いタグ, 色クラス)。'g'=見直し候補 / 'w'=過大評価注意 / 'n'=中立
TAGS = {
    '展開負け強': ('🌀展開負け強', 'g'),
    '展開負け': ('🌀展開負け', 'g'),
    '馬場負け': ('🌀馬場負け', 'g'),
    # 不利・出遅れは「起きた事実」として中立色。次走で買い材料になる裏付けは無い
    # （2026-12-19 途中集計: 被害馬の次走 複回61%・全体74%。市場はむしろ許しすぎ。docs/fuzai_2026-12-19.md）
    '被害': ('🚧前走不利', 'n'),
    '出遅れ': ('🐢前走出遅れ', 'n'),
    'ゲート': ('🚪ゲート難', 'n'),
    '楽逃げ好走': ('🐌前走楽逃げ', 'w'),
    '疾病': ('🩸前走疾病', 'w'),
    # 今走の材料（2026-12-19 追加・前走ではないが同じ列に載せる）。docs/jockey_weight_2026-12-19.md
    '騎手強化': ('🏇騎手強化', 'g'),   # 乗り替わりで大きく強い騎手に（同じ人気帯より複回 +4〜+14pt・100未満）
    '軽量': ('⚖️軽量注意', 'w'),       # レース平均より2kg以上軽い（毎年 同じ人気帯より −2〜−12pt）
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


def attach_prev_flags(df: pd.DataFrame) -> pd.DataFrame:
    """df（馬ID・最新_日付 を持つ）に '前走フラグ'（'|'区切り）と '前走メモ' を足して返す。"""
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
        df.at[idx, '前走フラグ'] = '|'.join(fl)
        df.at[idx, '前走メモ'] = str(r['内容'])
    return df


_JPATH = os.path.join(os.path.dirname(_PATH), 'jockey_power.csv')
JCHG_TH = 0.0125     # 新騎手の残差 − 前走騎手の残差 の上位10%点（2023〜2026・乗り替わりのみ）
LIGHT_TH = -2.0      # レース平均からの斤量差（kg）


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


def attach_today_flags(df: pd.DataFrame) -> pd.DataFrame:
    """今走の材料のタグ（🏇騎手強化・⚖️軽量注意）を '前走フラグ' に足す。表示専用。
    騎手強化: 前走と騎手が違い、新騎手の残差 − 前走騎手の残差 ≥ JCHG_TH。
    軽量: 斤量がレース平均より 2kg 以上軽い。"""
    df = df.copy()
    if '前走フラグ' not in df.columns:
        df['前走フラグ'], df['前走メモ'] = '', ''
    tb = _jockey_table()
    kin = pd.to_numeric(df.get('斤量'), errors='coerce') if '斤量' in df.columns else None
    kdiff = (kin - kin.mean()) if kin is not None else None
    for i, idx in enumerate(df.index):
        add = []
        if tb and '騎手' in df.columns and '最新_騎手' in df.columns:
            now, prev = _jkey(df.at[idx, '騎手']), _jkey(df.at[idx, '最新_騎手'])
            if now and prev and now != prev and now in tb and prev in tb and tb[now] - tb[prev] >= JCHG_TH:
                add.append('騎手強化')
        if kdiff is not None and pd.notna(kdiff.iloc[i]) and kdiff.iloc[i] <= LIGHT_TH:
            add.append('軽量')
        if add:
            cur = [f for f in str(df.at[idx, '前走フラグ'] or '').split('|') if f]
            df.at[idx, '前走フラグ'] = '|'.join(cur + add)
    return df


def tags_of(flag_str: str) -> list:
    """'展開負け|被害' → [('🌀展開負け','g'), ('🚧前走不利','g')]"""
    return [TAGS[f] for f in str(flag_str or '').split('|') if f in TAGS]
