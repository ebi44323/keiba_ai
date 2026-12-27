"""予想した時点の単勝オッズを記録する（2026-12-19 追加）。

なぜ要るか:
  4年分のAI予想を作り直して確定オッズと比べたところ、AIの勝率は確定オッズに
  情報をほとんど足していなかった（docs/race_selection_2026-12-19.md）。
  残る仮説は「朝のオッズ（まだ締切前の売れ方が入っていない）に対してなら AI が勝つ」。
  これを確かめるには、予想した時点のオッズが要る。振り返りの ai_race_history.csv は
  確定オッズしか持っていないので、朝刊と直前予想の時点のオッズをここで残す。

保存先: HF Hub（データセット）の odds_snap/YYYY-MM-DD_<時点>.csv
  時点 = morning（朝刊）/ pre（直前予想）。ファイルを時点ごとに分けるのは、
  朝刊と直前予想が同時に動いても同じファイルを奪い合わないため。
  直前予想は auto_predict.yml の concurrency で直列になっている。

記録に失敗しても予想・投稿には影響させない（例外は全部ここで握る）。
"""
import io
import os
import datetime
import logging

import pandas as pd

logger = logging.getLogger('keiba_ebye')

COLUMNS = ["記録時刻", "時点", "レースID", "馬番", "馬名", "単勝オッズ", "オッズ取得",
           "人気", "AI勝率", "AI勝率(補正前)", "AI順位", "印", "穴馬",
           "複勝率", "AIの版", "力", "タグ", "うちの目", "売れすぎ", "本線", "一発", "三連単", "本線候補", "想定位置", "穴材料"]        # 2026-12-22: タグは投稿した時点のもの（人気を使うタグは確定オッズだと変わる）


def _bets(res_df) -> tuple:
    """投稿した本線・一発・おまけの三連単を記録用の文字に。"""
    try:
        t = res_df.attrs.get("馬券") or {}
        a = f"{t['kind']} {'/'.join('-'.join(map(str, q)) for q in t['pts'])} {(t.get('pay') or [0])[0]:.1f} {t['hit']:.3f}" if t.get("go") else ""
        v = t.get("val")
        b, x = f"{v['no']} {v['o']:.1f} {v['hit']:.3f}{' ★' if v['star'] else ''}" if v else "", t.get("tri")
        return a, b, f"{'/'.join('-'.join(map(str, q)) + ':' + format(o, '.1f') for q, o in zip(x['pts'], x['o']))} {x['hit']:.3f}" if x else ""
    except Exception:
        return "", "", ""


def snapshot_rows(res_df, race_id: str, kind: str, now: datetime.datetime) -> list:
    """res_df（run_real_prediction の結果・AI順に並んでいる）から記録用の行を作る。"""
    if res_df is None or len(res_df) == 0:
        return []
    df = res_df.reset_index(drop=True)
    odds = pd.to_numeric(df.get("単勝オッズ"), errors="coerce") if "単勝オッズ" in df else None
    ninki = odds.rank(method="min") if odds is not None else None
    rows = []
    ts = now.strftime("%Y-%m-%d %H:%M")
    bets = _bets(res_df)
    w = (res_df.attrs.get("馬券") or {}).get("cand")
    cand = f"{'-'.join(map(str, w['pts'][0]))} {w['pay'][0]:.1f} {w['close']:.1f} {w['hit']:.3f} {w['ev']:.2f}" if w else ""
    for i, r in df.iterrows():
        def _f(col, nd=4):
            v = pd.to_numeric(r.get(col), errors="coerce")
            return round(float(v), nd) if pd.notna(v) else ""
        rows.append({
            "記録時刻": ts,
            "時点": kind,
            "レースID": str(race_id),
            "馬番": r.get("馬番", ""),
            "馬名": r.get("馬名", ""),
            "単勝オッズ": _f("単勝オッズ", 1),
            "オッズ取得": bool(r.get("オッズ取得", True)) if "オッズ取得" in df else "",
            "人気": int(ninki.iloc[i]) if ninki is not None and pd.notna(ninki.iloc[i]) else "",
            "AI勝率": _f("勝率(AI予測)"),
            "AI勝率(補正前)": _f("勝率(補正前)"),
            "AI順位": i + 1,
            "印": r.get("印", ""),
            "穴馬": r.get("穴馬", ""),
            "複勝率": _f("複勝率(AI予測)"),
            "AIの版": r.get("AIの版", ""),
            "力": _f("力", 3),
            "タグ": r.get("前走フラグ", ""),
            "うちの目": r.get("うちの目", ""),
            "売れすぎ": _f("売れすぎ", 2),
            "本線": bets[0] if i == 0 else "",            # ◎の行にだけ。「ワイド 3-7 5.2 0.27」= 券種 組 オッズ 当たる見込み（v2026-12-23d・あとで本番の成績を測る）
            "一発": bets[1] if i == 0 else "",
            "三連単": bets[2] if i == 0 else "",
            "本線候補": cand if i == 0 else "",           # 見送ったレースも。「3-7 5.2 4.6 0.200 0.92」= 組 今のオッズ 想定の締切 当たる見込み 期待値（v2026-12-27a）
            "想定位置": _f("想定位置率", 3),               # 1角の位置の予想（0=先頭〜1=最後方）。振り返りの「穴馬の激走理由」で使う
            "穴材料": r.get("穴材料", ""),                 # 走る前に分かっていた材料（src/jra_ai.py: notes）
        })
    return rows


def save_snapshot(rows: list, date_hf: str, kind: str) -> bool:
    """rows を HF Hub の odds_snap/<date>_<kind>.csv に追記する。失敗しても False を返すだけ。"""
    token = os.environ.get("HF_TOKEN", "")
    repo = os.environ.get("HF_REPO_ID", "")
    if not rows or not token or not repo:
        return False
    path_in_repo = f"odds_snap/{date_hf}_{kind}.csv"
    try:
        from huggingface_hub import HfApi, hf_hub_download
        new = pd.DataFrame(rows, columns=COLUMNS)
        try:
            p = hf_hub_download(repo_id=repo, filename=path_in_repo, repo_type="dataset",
                                token=token, force_download=True)
            old = pd.read_csv(p, dtype={"レースID": str})
            # 同じレース・同じ時点を取り直したときは新しい方だけ残す
            old = old[~old["レースID"].astype(str).isin(set(new["レースID"].astype(str)))]
            new = pd.concat([old, new], ignore_index=True)
        except Exception:
            pass  # 初回はファイルが無い
        buf = io.BytesIO(new.to_csv(index=False).encode("utf-8-sig"))
        HfApi(token=token).upload_file(
            path_or_fileobj=buf, path_in_repo=path_in_repo, repo_id=repo,
            repo_type="dataset", commit_message=f"オッズ記録 {date_hf} {kind}",
        )
        logger.info(f"オッズ記録: {path_in_repo} ({len(rows)}行追加)")
        return True
    except Exception as e:
        logger.warning(f"オッズ記録に失敗（予想には影響なし）: {e}")
        return False


# ================================================================
# 確定オッズ（全券種・全組み合わせ）の記録（2026-12-19 追加）
#
# なぜ要るか:
#   単勝・複勝の売り場では AI は確定オッズに勝てなかった。残る筋は「馬連・ワイド・三連複・三連単の
#   オッズが、単勝オッズから計算した妥当な値段とずれていないか」（売り場どうしの食い違い）。
#   それを確かめるには、レースごとに全組み合わせの確定オッズが要る。払戻（payouts*.csv）は
#   当たった組だけなので足りない。
#   netkeiba のオッズ API は、終わったレースでも確定オッズを全組み合わせで返す（2023年でも取れる）。
#
# 保存形式: 1レース1行の JSON。{"rid", "t": {"1": {"01": 6.5, ...}, "2": {"01": [2.2, 3.1]}, "4": {"0102": 89.9}, ...}}
#   券種コード: 1=単勝 2=複勝(下限,上限) 4=馬連 5=ワイド(下限) 6=馬単 7=三連複 8=三連単
# ================================================================
ODDS_API = "https://race.netkeiba.com/api/api_get_jra_odds.html?type={t}&action=init&race_id={rid}"
DEFAULT_TYPES = (1, 4, 5, 7)


def _num(s):
    try:
        v = float(str(s).replace(",", ""))
        return v if v > 0 else None
    except (TypeError, ValueError):
        return None


def fetch_final_odds(race_id: str, types=DEFAULT_TYPES, sleep=0.6):
    """1レースの確定オッズを券種ごとに取る。取れた券種だけ入った dict を返す（何も取れなければ None）。"""
    import time
    import random
    from src.config import http_get
    rid = str(race_id)
    out = {}
    for t in types:
        url = ODDS_API.format(t=t, rid=rid)
        headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
                   "Referer": f"https://race.netkeiba.com/odds/index.html?type=b{t}&race_id={rid}",
                   "X-Requested-With": "XMLHttpRequest"}
        try:
            res = http_get(url, headers=headers, timeout=20, retries=2)
            d = res.json() if res.status_code == 200 else {}
        except Exception:
            d = {}
        odds = ((d or {}).get("data") or {}).get("odds") or {}
        if isinstance(odds, dict):
            for k, v in odds.items():
                if not isinstance(v, dict):
                    continue
                if k == "2":     # 複勝は下限・上限
                    m = {c: [_num(x[0]), _num(x[1])] for c, x in v.items()
                         if isinstance(x, list) and len(x) >= 2 and _num(x[0])}
                else:
                    m = {c: _num(x[0]) for c, x in v.items() if isinstance(x, list) and _num(x[0])}
                if m:
                    out[k] = m
        time.sleep(sleep + random.random() * 0.3)
    return out or None


def fetch_pairs(race_id: str, kind: int = 5) -> dict:
    """いま売られている組み合わせのオッズ。{(小さい馬番, 大きい馬番): (下限, 上限)}（馬連 kind=4 は下限=上限）。
    三連単 kind=8 は {(1着, 2着, 3着): オッズ}。取れなければ {}。"""
    from src.config import http_get
    rid = str(race_id)
    try:
        r = http_get(ODDS_API.format(t=kind, rid=rid), timeout=15, retries=2,
                     headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
                              "Referer": f"https://race.netkeiba.com/odds/index.html?type=b{kind}&race_id={rid}", "X-Requested-With": "XMLHttpRequest"})
        o = ((r.json().get("data") or {}).get("odds") or {}).get(str(kind)) or {}
        out = {}
        for k, x in o.items():
            lo = _num(x[0]) if isinstance(x, list) and x else None
            if kind == 8:
                if lo and len(k) == 6:
                    out[(int(k[:2]), int(k[2:4]), int(k[4:]))] = lo
            elif lo and len(k) == 4:
                hi = (_num(x[1]) if kind == 5 and len(x) > 1 else None) or lo
                out[(int(k[:2]), int(k[2:]))] = (lo, max(lo, hi))
        return out
    except Exception as e:
        logger.warning(f"組み合わせオッズの取得に失敗: {e}")
        return {}


def save_final_odds(records: list, date_hf: str) -> bool:
    """records（{'rid','t'} のリスト）を HF Hub の odds_final/<date>.jsonl.gz に書く。失敗しても False を返すだけ。"""
    import gzip
    import json
    token = os.environ.get("HF_TOKEN", "")
    repo = os.environ.get("HF_REPO_ID", "")
    if not records or not token or not repo:
        return False
    path_in_repo = f"odds_final/{date_hf}.jsonl.gz"
    try:
        from huggingface_hub import HfApi, hf_hub_download
        by = {}
        try:
            p = hf_hub_download(repo_id=repo, filename=path_in_repo, repo_type="dataset",
                                token=token, force_download=True)
            with gzip.open(p, "rt", encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    by[r["rid"]] = r
        except Exception:
            pass  # 初回はファイルが無い
        for r in records:
            by[r["rid"]] = r
        body = "".join(json.dumps(by[k], ensure_ascii=False) + "\n" for k in sorted(by))
        buf = io.BytesIO(gzip.compress(body.encode("utf-8")))
        HfApi(token=token).upload_file(
            path_or_fileobj=buf, path_in_repo=path_in_repo, repo_id=repo,
            repo_type="dataset", commit_message=f"確定オッズ {date_hf}",
        )
        logger.info(f"確定オッズ記録: {path_in_repo} ({len(records)}R)")
        return True
    except Exception as e:
        logger.warning(f"確定オッズの記録に失敗（振り返りには影響なし）: {e}")
        return False
