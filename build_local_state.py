"""地方の AI（南関東 src/nankan_power.py・ばんえい src/banei_power.py・地方全場 src/chihou_power.py）が本番で引く表を、前日までの結果で作り直して HF Hub に置く。

毎朝 auto_morning.yml の最後（投稿のあと）と local_state.yml（手動）で動く。再学習ではない。
  1. HF Hub の結果の蓄積（nankan_hist.csv.gz / banei_hist.csv.gz / chihou_hist.csv.gz）を読む
  2. 最後の日の3日前から昨日までの開催を nar.netkeiba.com から取り、足りないレースだけ足す
  3. 表（nankan_state.pkl / banei_state.pkl / chihou_state.pkl）を作り直して置く。取れなかった日は次の回がまた取りに行く
取得や作成に失敗したら前の表をそのまま残す（予想は前の表で動く。表が無ければ馬柱だけの v1 に戻る）。

  python build_local_state.py                      # ふだん
  python build_local_state.py --seed DIR           # 最初の1回: DIR にある蓄積ファイルを HF Hub へ置いてから作る（無いものは HF Hub から読む）
  python build_local_state.py --out DIR --no-upload --hist DIR     # 手元で確かめる
"""
import argparse
import datetime
import gzip
import os
import pickle
import sys
import time

import pandas as pd

from src import banei_power as BP
from src import chihou_power as CP
from src import nankan_power as NP
from src.nankan import _BASE, _get, race_list

JST = datetime.timezone(datetime.timedelta(hours=9))
JRA_STATE = 'jra_ai3_state.pkl'
STR = {c: str for c in ('rid', '馬ID', '騎手', '調教師', '騎手ID')}
MAX_DAYS = 40


def _hub(name):
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo_id=os.environ['HF_REPO_ID'], filename=name, repo_type='dataset', token=os.environ.get('HF_TOKEN'))


def _pickle(path):
    with open(path, 'rb') as f:
        gz = f.read(2) == b'\x1f\x8b'
    with (gzip.open if gz else open)(path, 'rb') as f:
        return pickle.load(f)


def _upload(path, name):
    from huggingface_hub import HfApi
    HfApi(token=os.environ['HF_TOKEN']).upload_file(path_or_fileobj=path, path_in_repo=name, repo_id=os.environ['HF_REPO_ID'], repo_type='dataset',
                                                    commit_message=f'地方の表 {name}')


def _days(hist, today, start):
    last = pd.to_datetime(hist['rid'].str[:4] + hist['rid'].str[6:10], format='%Y%m%d').max().date()
    d = start or max(last - datetime.timedelta(days=3), today - datetime.timedelta(days=MAX_DAYS))
    while d < today:
        yield d.strftime('%Y%m%d')
        d += datetime.timedelta(days=1)


def update(hists: dict, today, start=None, sleep=.5):
    """hists={'nankan': df, 'banei': df} に、まだ無いレースを足す。→ {名前: 足したレース数}"""
    have = {k: set(v['rid']) for k, v in hists.items()}
    new = {k: [] for k in hists}
    days = sorted(set(sum((list(_days(v, today, start)) for v in hists.values()), [])))
    miss = 0
    for day in days:
        for x in race_list(day) or []:
            rid = x['rid']
            k = 'nankan' if rid[4:6] in NP.PLACES else 'banei' if rid[4:6] == '65' else 'chihou' if rid[4:6] in CP.GROUP else ''
            if k not in have or rid in have[k]:
                continue
            html = _get(f'{_BASE}/race/result.html?race_id={rid}')
            time.sleep(sleep)
            if k != 'banei':
                past = _get(f'{_BASE}/race/shutuba_past.html?race_id={rid}')
                time.sleep(sleep)
                df = NP.parse_result(html, past, rid) if past else pd.DataFrame()
            else:
                df = BP.parse_result(html, rid)
            if len(df):
                new[k].append(df)
            else:
                miss += 1                      # 中止・芝・まだ結果が無い
    for k, v in new.items():
        if v:
            hists[k] = pd.concat([hists[k]] + v, ignore_index=True)
    print(f'対象 {len(days)}日 / 追加 ' + '・'.join(f'{k} {len(v)}R' for k, v in new.items()) + f' / 読めなかった {miss}R')
    return {k: len(v) for k, v in new.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', default='')
    ap.add_argument('--hist', default='')
    ap.add_argument('--jra', default='')
    ap.add_argument('--out', default='local_state_out')
    ap.add_argument('--start', default='', help='この日（YYYYMMDD）から取り直す')
    ap.add_argument('--no-upload', action='store_true')
    ap.add_argument('--no-fetch', action='store_true')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    files = {'nankan': NP.HIST_FILE, 'banei': BP.HIST_FILE, 'chihou': CP.HIST_FILE}
    src = a.seed or a.hist
    hists, seeded = {}, set()
    for k, f in list(files.items()):
        q = os.path.join(src, f) if src else ''
        try:
            hists[k] = pd.read_csv(q if q and os.path.exists(q) else _hub(f), dtype=STR)
        except Exception as e:
            if k != 'chihou':
                raise
            print(f'{k}: 結果の蓄積がまだ無いので飛ばす（{type(e).__name__}）')
            del files[k]
        if a.seed and os.path.exists(q):
            seeded.add(k)
    today = datetime.datetime.now(JST).date()
    start = datetime.datetime.strptime(a.start, '%Y%m%d').date() if a.start else None
    added = {k: 0 for k in files} if a.no_fetch else update(hists, today, start)
    bad, jr = [], None
    for k, f in files.items():
        try:
            t = time.time()
            if k != 'banei':
                jr = jr or NP.jra_power(_pickle(a.jra or _hub(JRA_STATE)))
                mod, st = (NP, NP.build(hists[k], jr)[1]) if k == 'nankan' else (CP, CP.build(hists[k], hists['nankan'], jr)[1])
            else:
                mod, st = BP, BP.build(hists[k])[1]
            hp, sp = os.path.join(a.out, f), os.path.join(a.out, mod.STATE_FILE)
            hists[k].to_csv(hp, index=False)
            pickle.dump(st, open(sp, 'wb'))
            if not a.no_upload:
                if added[k] or k in seeded:
                    _upload(hp, f)
                _upload(sp, mod.STATE_FILE)
            print(f"{k}: {len(st['runs']):,}走・{st['data_max']} まで・{os.path.getsize(sp) / 1e6:.0f}MB・{time.time() - t:.0f}秒")
        except Exception as e:
            bad.append(k)
            print(f'{k}: 表を作れませんでした（{type(e).__name__}: {e}）')
    if not a.no_upload and not a.no_fetch:
        try:                                   # 投稿した予想に結果と払戻を付ける（成績の追跡用・src/local_log.py）
            from src import local_log
            print(f'投稿した予想に結果を付けた: {local_log.fill_results(_get, today)}R')
        except Exception as e:
            print(f'投稿した予想の結果を付けられませんでした（次の朝にまた見る）: {e}')
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
