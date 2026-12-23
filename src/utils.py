import re
import unicodedata
import pandas as pd
import logging

logger = logging.getLogger('keiba_ebye')

# 共通定数・ユーティリティは config.py で一元管理。ここは re-export のみ。
from src.config import (
    VENUE_MAWARI, VENUE_CHIKEI, TRACK_CONDITION_MAP,
    get_headers, _UA_LIST,
)


def classify_race_class(race_name: str) -> int:
    """レース名（＋条件の文字列）からクラスコードを返す（G1=9 / G2=8 / G3=7 / L=6 / OP=5 / 3勝=4 … 新馬=0）

    2026-12-22: 全角の「２勝クラス」（出馬表の表記）・「(L)」・ローマ数字を読むようにした。
    それまで出馬表の特別競走は 1〜3勝クラスも重賞も全部 5（オープン）になっていた。
    """
    t = unicodedata.normalize('NFKC', str(race_name))
    m = re.search(r'(?:G|Jpn)\s*(III|II|I|1|2|3)(?![A-Za-z0-9])', t)
    if m:
        return {'I': 9, '1': 9, 'II': 8, '2': 8, 'III': 7, '3': 7}[m.group(1)]
    if 'リステッド' in t or 'Listed' in t or '(L)' in t: return 6
    if '新馬' in t:                              return 0
    if '未勝利' in t:                            return 1
    if '1勝' in t or '500万' in t:               return 2
    if '2勝' in t or '1000万' in t:              return 3
    if '3勝' in t or '1600万' in t:              return 4
    return 5  # オープン


def _one(names) -> bool:
    return len({re.sub(r'[☆▲△◇★\s　]|\[[東西地外]\]|栗東|美浦', '', str(n)) for n in names}) == 1


def resolve_name(short_name, known_names):
    """短い名前 → 学習データの名前（字からの推測）。ID が分かるときは src/names.py を使う。"""
    if pd.isna(short_name) or short_name == '不明': return '不明'
    clean_name = re.sub(r'[☆▲△◇★\n\s　]', '', str(short_name))
    clean_name = re.sub(r'\[[東西地外]\]', '', clean_name)
    clean_name = re.sub(r'(栗東|美浦)', '', clean_name)
    if not clean_name: return '不明'
    aliases = {"鮫島駿": "鮫島克駿", "鮫島良": "鮫島良太", "吉田隼": "吉田隼人",
               "武幸": "武幸四郎", "菅原明": "菅原明良"}
    if clean_name in aliases: clean_name = aliases[clean_name]
    normalized_dict = {}
    for kn in known_names:
        if pd.isna(kn): continue
        norm_kn = re.sub(r'[☆▲△◇★\n\s　]', '', str(kn))
        norm_kn = re.sub(r'\[[東西地外]\]', '', norm_kn)
        norm_kn = re.sub(r'(栗東|美浦)', '', norm_kn)
        if norm_kn not in normalized_dict: normalized_dict[norm_kn] = []
        normalized_dict[norm_kn].append(kn)
    if clean_name in normalized_dict: return sorted(normalized_dict[clean_name], key=len)[0]
    fwd = [n for nk, orig in normalized_dict.items() if nk.startswith(clean_name) for n in orig]
    if fwd: return sorted(fwd, key=len)[0] if _one(fwd) else clean_name   # 2人以上いるときは当てずっぽうで選ばない
    par = [n for nk, orig in normalized_dict.items() if clean_name in nk for n in orig]
    if par and _one(par): return sorted(par, key=len)[0]
    return clean_name
