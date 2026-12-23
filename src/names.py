"""騎手・調教師の名前を ID から引く（JRA・2026-12-23〜）。

出馬表は名前を短く出す（石川裕紀人→「石川」・吉村誠之助→「吉村」・安田翔伍→「安田」）。それを「同じ字で始まる
一番短い名前」と推測していたため、石川裕紀人が石川倭、吉村誠之助が吉村智洋になっていた（騎手の約9%・調教師の約4%）。
出馬表のリンクには ID があるので、表 name_ids.csv（build_race_flags.py が毎週作る）で引く。
名前 = 学習データ・AI の表と同じ書き方（4文字まで）。表示 = 画面に出す名前（JRA の記録にある正式名）。
"""
import csv
import os
import re

from src.utils import resolve_name

_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'name_ids.csv')
_C = {}


def clean(s) -> str:
    """見習いの記号・所属・空白を除く。"""
    s = re.sub(r'^(?:\[[^\]]*\]|美浦|栗東|地方|海外)\s*', '', re.sub(r'[☆▲△◇★\s\u3000]', '', str(s if s is not None else '')))
    return '' if s in ('nan', 'None') else s


def _table() -> dict:
    mt = os.path.getmtime(_PATH) if os.path.exists(_PATH) else None
    if _C.get('mt', 0) != mt:
        ids, disp = {}, {}
        if mt:
            with open(_PATH, encoding='utf-8') as f:
                for r in csv.DictReader(f):
                    ids[(r['種別'], r['ID'])] = r['名前']
                    if r['表示']:
                        disp[r['名前']] = r['表示']
        _C.update(mt=mt, ids=ids, disp=disp)
    return _C


def link_id(cell) -> str:
    """出馬表のセル（BeautifulSoup）のリンクから騎手・調教師の ID。無ければ ''。"""
    a = cell.find('a', href=re.compile(r'/(?:jockey|trainer)/')) if cell is not None else None
    m = re.search(r'/(?:jockey|trainer)/(?:result/recent/)?(\w+)/?(?:$|\?)', a['href']) if a else None
    return m.group(1).zfill(5) if m else ''


def person(kind: str, pid: str, text, known) -> str:
    """kind = '騎手' / '調教師'。ID が表にあればその人。ID が表に無い人（初めて乗る騎手など）は出馬表の字のまま（似た名前の別人にしない）。
    ID か表そのものが無いときだけ、これまでどおり字から推測する。known は学習データの名前の一覧（書き方をそれに合わせる）。"""
    ids = _table()['ids']
    if not pid or not ids:
        return resolve_name(text, known)
    n = ids.get((kind, pid)) or clean(text)
    if not n:
        return '不明'
    same = sorted((k for k in known if isinstance(k, str) and clean(k) == n), key=len)
    return same[0] if same else n


def full(name) -> str:
    """画面に出す名前（石川裕紀 → 石川裕紀人）。分からなければそのまま。"""
    s = '' if name is None or str(name) in ('nan', 'None') else str(name)
    return _table()['disp'].get(clean(s), s)
