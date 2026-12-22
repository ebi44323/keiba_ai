"""地方の投稿（南関東・ばんえい・重賞・高知ファイナル）の予想を1頭1行で残し、翌朝に結果と払戻を付ける（2026-12-22〜）。

なぜ要るか: 地方の AI とタグは過去データでしか確かめておらず、投稿した予想がどこにも残っていなかった。
投稿した時点のオッズ・タグ・勝率をそのまま残して、数か月後に「本番でも効いているか」を測る（track_report.py）。
画面・投稿には出さない。記録に失敗しても投稿には影響させない（例外は全部ここで握る）。

保存先: HF Hub local_log/YYYY-MM.csv（投稿のあと auto_nankan.py が足し、翌朝 build_local_state.py が結果を埋める）
"""
import datetime
import io
import logging
import os
import re

import pandas as pd

logger = logging.getLogger('nankan')
JST = datetime.timezone(datetime.timedelta(hours=9))
COLUMNS = ['日付', 'レースID', '場', 'R', '種別', 'レース名', '記録時刻', '発走', 'オッズ種別', '版', '狙い', '頭数', '馬番', '馬名', '馬ID', '印', 'AI順位',
           '勝率', '3着内率', '単勝オッズ', '人気', '力順', '時計順', 'タグ', '着順', '確定単勝', '単勝払戻', '複勝払戻']
RESULT = ['着順', '確定単勝', '単勝払戻', '複勝払戻']
STR = {'レースID': str, '馬ID': str}
FILL_DAYS = 14          # 結果を埋めに行く範囲（これより前の抜けはあきらめる）


def kind_of(info: dict) -> str:
    if info.get('banei'):
        return 'ばんえい'
    if info.get('kochi'):
        return '高知ファイナル'
    if info.get('jpn'):
        return '交流重賞'
    return '重賞' if info.get('grade') and not info.get('nankan') else '南関東'


def rows_of(info: dict, now=None) -> list:
    """build_race の結果 → 記録用の行（AI順）。オッズが無くて並べられなかったレースは空。"""
    now = now or datetime.datetime.now(JST)
    rid = str(info['race_id'])
    hs = info.get('ranked') or []
    r4 = lambda v, n=4: '' if v is None or v != v else round(float(v), n)                 # noqa: E731
    head = {'日付': f'{rid[:4]}-{rid[6:8]}-{rid[8:10]}', 'レースID': rid, '場': info.get('place', ''), 'R': info.get('R', ''), '種別': kind_of(info),
            'レース名': info.get('name', ''), '記録時刻': now.strftime('%Y-%m-%d %H:%M'), '発走': info.get('time', ''), 'オッズ種別': info.get('odds_status', ''),
            '版': 'v2' if info.get('v2') else 'AI' if info.get('ai') else '目安', '狙い': (info.get('upside') or {}).get('head', ''), '頭数': len(hs)}
    return [dict(head, 馬番=h['馬番'], 馬名=h.get('馬名', ''), 馬ID=h.get('馬ID', ''), 印=h.get('印', ''), AI順位=i + 1, 勝率=r4(h.get('目安勝率')),
                 **{'3着内率': r4(h.get('AI複勝率'))}, 単勝オッズ=r4(h.get('オッズ'), 1), 人気=h.get('人気') or '', 力順=h.get('力順') or '',
                 時計順=h.get('時計順') or '', タグ='|'.join(h.get('tags') or [])) for i, h in enumerate(hs)]


def merge(old, rows: list) -> pd.DataFrame:
    """同じレースを取り直したら新しい方だけ残す。"""
    new = pd.DataFrame(rows, columns=COLUMNS).astype({'レースID': str})
    if old is None or not len(old):
        return new
    return pd.concat([old[~old['レースID'].astype(str).isin(set(new['レースID']))], new], ignore_index=True).reindex(columns=COLUMNS)


def parse_payout(html: str) -> dict:
    """結果ページ → {'着順': {馬番: 着順か取消などの文字}, '確定単勝': {…}, '単勝払戻': {…}, '複勝払戻': {…}}。結果がまだなら {}。"""
    tb = re.search(r'id="All_Result_Table".*?</table>', html or '', re.S)
    pay = {}
    for cls, key in (('Tansho', '単勝払戻'), ('Fukusho', '複勝払戻')):
        m = re.search(rf'<tr class="{cls}">(.*?)</tr>', html or '', re.S)
        if not m:
            continue
        no = re.search(r'class="Result">(.*?)</td>', m.group(1), re.S)
        yen = re.search(r'class="Payout">(.*?)</td>', m.group(1), re.S)
        nos = [int(x) for x in re.findall(r'<span>\s*(\d+)\s*</span>', no.group(1))] if no else []
        yens = [int(x.replace(',', '')) for x in re.findall(r'([\d,]+)円', yen.group(1))] if yen else []
        if nos and len(nos) == len(yens):
            pay[key] = dict(zip(nos, yens))
    if not tb or '単勝払戻' not in pay:
        return {}
    rank, odds = {}, {}
    for r in re.findall(r'<tr[^>]*>(.*?)</tr>', tb.group(0), re.S)[1:]:
        no = re.findall(r'<td class="Num[^"]*">\s*<div>(\d+)</div>', r)
        rk = re.search(r'class="Rank">([^<]*)<', r)
        if len(no) < 2 or not rk:
            continue
        rank[int(no[1])] = rk.group(1).strip()
        m = re.search(r'class="Odds[^"]*">\s*(?:<span[^>]*>)?\s*(\d+\.\d+)', r)      # 人気の欄も class は Odds なので、小数だけ
        if m:
            odds[int(no[1])] = float(m.group(1))
    return {'着順': rank, '確定単勝': odds, '複勝払戻': {}, **pay}


def fill(df: pd.DataFrame, get, today: datetime.date) -> int:
    """結果の無いレース（昨日まで・FILL_DAYS 日以内）に結果と払戻を付ける。df を書き換えて、付けたレース数を返す。"""
    for c in RESULT:
        df[c] = df[c].astype(object)
    d = pd.to_datetime(df['日付']).dt.date
    todo = df[(df['着順'].isna() | (df['着順'].astype(str) == '')) & (d < today) & (d >= today - datetime.timedelta(days=FILL_DAYS))]
    n = 0
    for rid in todo['レースID'].astype(str).unique():
        p = parse_payout(get(f'https://nar.netkeiba.com/race/result.html?race_id={rid}'))
        if not p:
            continue                       # 中止か、まだ結果が無い。次の朝にまた見る
        m = df['レースID'].astype(str) == rid
        no = df.loc[m, '馬番'].astype(int)
        df.loc[m, '着順'] = [p['着順'].get(b, '') or '除外' for b in no]
        df.loc[m, '確定単勝'] = [p['確定単勝'].get(b, '') for b in no]
        for c in ('単勝払戻', '複勝払戻'):
            df.loc[m, c] = [p[c].get(b, 0) for b in no]
        n += 1
    return n


def _path(ym: str) -> str:
    return f'local_log/{ym}.csv'


def _read(ym: str):
    """HF Hub の1か月分。まだ無ければ None。通信などほかの失敗は例外のまま（前の記録を消さないため）。"""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import EntryNotFoundError
    try:
        p = hf_hub_download(repo_id=os.environ['HF_REPO_ID'], filename=_path(ym), repo_type='dataset', token=os.environ['HF_TOKEN'], force_download=True)
    except EntryNotFoundError:
        return None
    return pd.read_csv(p, dtype=STR, encoding='utf-8-sig')


def _write(df: pd.DataFrame, ym: str, msg: str):
    from huggingface_hub import HfApi
    HfApi(token=os.environ['HF_TOKEN']).upload_file(path_or_fileobj=io.BytesIO(df.to_csv(index=False).encode('utf-8-sig')), path_in_repo=_path(ym),
                                                    repo_id=os.environ['HF_REPO_ID'], repo_type='dataset', commit_message=msg)


def _ready() -> bool:
    return bool(os.environ.get('HF_TOKEN') and os.environ.get('HF_REPO_ID'))


def save(infos: list) -> bool:
    try:
        rows = [r for i in infos for r in rows_of(i)]
        if not rows or not _ready():
            return False
        ym = rows[0]['日付'][:7]
        _write(merge(_read(ym), rows), ym, f"地方の予想の記録 {rows[0]['日付']}")
        logger.info(f'地方の予想を記録した（{len(infos)}R・{len(rows)}頭）')
        return True
    except Exception as e:
        logger.warning(f'地方の予想の記録に失敗（投稿には影響なし）: {e}')
        return False


def fill_results(get, today: datetime.date) -> int:
    """今月と、月初めは先月の記録に結果を付ける。"""
    n = 0
    for ym in sorted({(today - datetime.timedelta(days=k)).strftime('%Y-%m') for k in (0, 1, FILL_DAYS)}):
        df = _read(ym)
        if df is None or not len(df):
            continue
        k = fill(df, get, today)
        if k:
            _write(df, ym, f'地方の結果 {k}R')
        n += k
    return n
