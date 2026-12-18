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
           "人気", "AI勝率", "AI勝率(補正前)", "AI順位", "印", "穴馬"]


def snapshot_rows(res_df, race_id: str, kind: str, now: datetime.datetime) -> list:
    """res_df（run_real_prediction の結果・AI順に並んでいる）から記録用の行を作る。"""
    if res_df is None or len(res_df) == 0:
        return []
    df = res_df.reset_index(drop=True)
    odds = pd.to_numeric(df.get("単勝オッズ"), errors="coerce") if "単勝オッズ" in df else None
    ninki = odds.rank(method="min") if odds is not None else None
    rows = []
    ts = now.strftime("%Y-%m-%d %H:%M")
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
