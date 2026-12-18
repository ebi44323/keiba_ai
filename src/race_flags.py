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


def tags_of(flag_str: str) -> list:
    """'展開負け|被害' → [('🌀展開負け','g'), ('🚧前走不利','g')]"""
    return [TAGS[f] for f in str(flag_str or '').split('|') if f in TAGS]
