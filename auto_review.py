"""
自動振り返りスクリプト（GitHub Actions から呼び出し）
- 指定日（デフォルト: 本日）の全レースを振り返り
- 本命◎・期待値馬の成績を集計
- 朝刊に出した印とタグを採点して Discord に送信する（本文は src/review.py）
- 最終レースの前に起動したら、結果が出るまで待ってから始める

使い方:
  python auto_review.py [--date YYYYMMDD] [--no-post]

必要な環境変数:
  HF_TOKEN        - HuggingFace API トークン（read/write 権限）
  HF_REPO_ID      - モデル保存先 Dataset リポジトリ ID
"""

import os
import sys
import io
import json
import time
import argparse
import datetime
import logging
import unittest.mock as mock
import pytz
import requests
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("auto_review")


def _g_int(row, col):
    """res_df の 1 セルを安全に int 化（欠損/空文字は None）。機能A/Cで使用。"""
    try:
        v = row.get(col)
        if v is None or (isinstance(v, float) and pd.isna(v)) or str(v) == "":
            return None
        return int(float(v))
    except (TypeError, ValueError):
        return None

HF_TOKEN                = os.environ.get("HF_TOKEN", "")
HF_REPO_ID              = os.environ.get("HF_REPO_ID", "")
DISCORD_WEBHOOK_URL     = os.environ.get("DISCORD_WEBHOOK_URL", "").strip()
DISCORD_REVIEW_WEBHOOK_URL = (os.environ.get("DISCORD_REVIEW_WEBHOOK_URL", "").strip()) or DISCORD_WEBHOOK_URL

if not HF_TOKEN or not HF_REPO_ID:
    logger.error("HF_TOKEN / HF_REPO_ID が未設定です。GitHub Secrets を確認してください。")
    sys.exit(1)

# ── Streamlit デコレータをモックして src モジュールをインポート ──────────────
def _passthrough(func=None, **kw):
    if callable(func):
        return func
    return lambda f: f

with mock.patch("streamlit.cache_resource", _passthrough), \
     mock.patch("streamlit.cache_data",     _passthrough), \
     mock.patch("streamlit.spinner",        lambda *a, **kw: mock.MagicMock()):
    from src.core_model import prepare_model_and_data
    from src.scraper import get_todays_races, get_all_payouts, RACE_LIST
    from src.inference import run_real_prediction
    from src.utils import classify_race_class
from src.config import pending_review_dates, REVIEW_CUTOFF_HOUR, ana_mask
from src.odds_log import snapshot_rows

JST = pytz.timezone("Asia/Tokyo")
NO_POST = False                    # --no-post: Discord にも HF Hub にも書かず、本文だけ確かめる
RESULT_LAG_MIN = 12                # 最後のレースの発走から結果が出そろうまで（分）
MAX_WAIT_MIN = 135                 # 結果を待つ上限（分）。17:00 に起動しても夏の最終 18:30 に間に合う


class ListUnreadable(RuntimeError):
    """レース一覧のページを読めない（開催なしとは違う）。"""


def _races(date8: str, tries: int = 4, gap: int = 480) -> list:
    """その日のレース一覧。ページが読めなければ（403 など）8分おきに読み直し、だめなら例外（v2026-12-26d）。
    以前は「開催なし」と同じ扱いで終わり、その日の振り返りが抜けたまま緑になっていた。"""
    for i in range(tries):
        races = get_todays_races(date8)
        if races or RACE_LIST.get("ok"):
            return races
        if i < tries - 1:
            logger.warning(f"{date8} のレース一覧を読めない。{gap // 60}分待って読み直す（{i + 1}/{tries}）")
            time.sleep(gap)
    raise ListUnreadable(f"{date8} のレース一覧を netkeiba が返さない（403 など）。次の起動でやり直す")


def _chunk_lines(lines, limit: int = 1900):
    """行リストを Discord の2000字制限に収まるチャンクへ分割する。

    ``` コードブロックの途中で切れると Discord 側の整形が崩れるため、
    分割時に開いているフェンスを閉じ、次チャンク冒頭で開き直す。
    """
    chunks, buf, in_fence = [], "", False
    for ln in lines:
        # このチャンクを閉じるのに必要な追加分（フェンスを閉じる3文字＋改行）
        closing = 4 if in_fence else 0
        if buf and len(buf) + len(ln) + 1 + closing > limit:
            chunks.append(buf + "\n```" if in_fence else buf)
            buf = "```\n" + ln if in_fence else ln
        else:
            buf = f"{buf}\n{ln}" if buf else ln
        if ln.strip().startswith("```"):
            in_fence = not in_fence
    if buf:
        chunks.append(buf + "\n```" if in_fence else buf)
    return chunks


def _post_lines(lines) -> bool:
    """行のリストを Discord に送る（長ければ分けて送る）。no_post のときは送らず、Actions の Summary とログに出す。"""
    chunks = _chunk_lines(lines)
    if NO_POST:
        body = "\n\n---\n\n".join(chunks)
        logger.info(f"--no-post: Discord には送らない（{len(chunks)}通）\n{body}")
        if os.environ.get("GITHUB_STEP_SUMMARY"):
            with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
                f.write(body + "\n")
        return True
    if not DISCORD_REVIEW_WEBHOOK_URL:
        logger.error("DISCORD_WEBHOOK_URL / DISCORD_REVIEW_WEBHOOK_URL が未設定のため Discord 送信をスキップ")
        return False
    ok_all = True
    for i, c in enumerate(chunks):
        try:
            for _ in range(3):
                resp = requests.post(DISCORD_REVIEW_WEBHOOK_URL, json={"content": c, "username": "keiba-ebye 📊"}, timeout=15)
                if resp.status_code != 429:
                    break
                time.sleep(min(10, float(resp.json().get("retry_after", 2)) + .5))
            if resp.status_code not in (200, 204):
                ok_all = False
                logger.warning(f"Discord送信失敗 HTTP {resp.status_code} ({i+1}/{len(chunks)}): {resp.text[:200]}")
        except Exception as e:
            ok_all = False
            logger.error(f"Discord送信エラー: {e}")
    return ok_all


def _build_report(races, date_hf, now_rows):
    """朝刊に出した印とタグを採点した本文（src/review.py）。now_rows: {レースID: 振り返りで予想し直した行}（朝の記録が無いレースの代わり）。"""
    from src import review as V
    am = V.load_snap(HF_REPO_ID, HF_TOKEN, date_hf, "morning")
    pre = V.load_snap(HF_REPO_ID, HF_TOKEN, date_hf, "pre")
    rs = []
    for r in races:
        rid = str(r["id"])
        rows = am.get(rid) or pre.get(rid) or now_rows.get(rid)
        x = V.race(rid, r, rows, V.fetch_result(rid), pre.get(rid), now_rows.get(rid)) if rows else {}
        if x:
            rs.append({**x, "d": date_hf})
        time.sleep(.4)
    if not rs:
        return [], []
    logger.info(f"朝の記録 {sum(str(r['id']) in am for r in races)}R / 直前の記録 {len(pre)}R / 採点 {len(rs)}R")
    tracks = []
    try:
        from src import evening, jra_ai, track_bias
        state, _ = jra_ai.load()
        if state is not None:
            days = track_bias.ensure(date_hf, state)
            tracks = evening.tracks(state, days, date_hf, sorted({(x["v"], int(x["sf"] == "ダ")) for x in rs if x["sf"] != "障"}))
    except Exception as e:
        logger.warning(f"馬場診断をスキップ: {e}")
    total = V._hub(HF_REPO_ID, HF_TOKEN, "review/total.json") or {}
    total[date_hf] = V.summary(rs)
    if not NO_POST:
        try:
            V._hub(HF_REPO_ID, HF_TOKEN, f"review/{date_hf}.json", rs)
            V._hub(HF_REPO_ID, HF_TOKEN, "review/total.json", total)
        except Exception as e:
            logger.warning(f"振り返りの保存に失敗（投稿には影響なし）: {e}")
    return V.text(rs, [date_hf], tracks, {k: v for k, v in total.items() if k <= date_hf}, len(races) - len(rs)), V.ana_list(rs) + V.race_list(rs)


def _send_alert(text: str) -> bool:
    """振り返りが失敗/0件/クラッシュしたとき Discord に警告を送る。

    サイレント障害（緑ジョブなのに CSV も Discord も出ない）を人が検知できるようにする。
    2026-04〜09 の数ヶ月間、集計0件でも無言 return していたため成績が蓄積されなかった問題への対策。
    """
    webhook_url = DISCORD_REVIEW_WEBHOOK_URL
    if NO_POST or not webhook_url:
        logger.error(f"警告は送らない（no-post か Webhook 未設定）: {text}")
        return False
    try:
        resp = requests.post(
            webhook_url,
            json={"content": text[:1900], "username": "keiba-ebye ⚠️"},
            timeout=15,
        )
        if resp.status_code not in (200, 204):
            logger.warning(f"警告送信失敗 HTTP {resp.status_code}: {resp.text[:200]}")
            return False
        return True
    except Exception as e:
        logger.error(f"警告送信エラー: {e}")
        return False


def run(date_str: str = None) -> bool:
    """1日分を振り返る。集計して投稿まで進んだら True（開催なし・0件は False）。"""
    now = datetime.datetime.now(JST)
    if date_str:
        target_dt = datetime.datetime.strptime(date_str, "%Y%m%d").replace(tzinfo=JST)
    else:
        target_dt = now
    date_label = target_dt.strftime("%Y/%m/%d")
    date_str8  = target_dt.strftime("%Y%m%d")
    date_hf    = target_dt.strftime("%Y-%m-%d")

    logger.info(f"振り返り対象日: {date_label}")

    races = _races(date_str8)
    if not races:
        # 2026-09-25: 祝日の月曜・火曜開催に対応するため毎日実行に変更した。
        # 無開催の平日は「正常」なので黙って終了する（毎日アラートが飛ぶのを防ぐ）。
        # 土日はほぼ必ず開催があるため、0件ならスクレイプ異常の疑いとして警告を出す。
        if target_dt.weekday() in (5, 6):
            logger.warning("土日なのにレース0件。スクレイプ失敗の可能性。")
            _send_alert(
                f"⚠️ **振り返り異常** | {date_label}\n"
                f"開催レースを1件も取得できませんでした（`get_todays_races` が空）。\n"
                f"netkeibaのブロック/構造変更、または本当に無開催の可能性があります。"
                f"Actionsログを確認してください。"
            )
        else:
            logger.info("本日は開催なし（平日）。正常終了。")
        return False

    logger.info(f"{len(races)} レース取得。モデルロード中...")

    bundle = prepare_model_and_data(force_retrain=False)
    logger.info("モデルロード完了。推論・集計開始...")

    _ds_init = lambda: {"R数": 0, "的中": 0, "単勝回収": 0}
    stats = {
        # 本命◎
        "honmei_races": 0, "honmei_tan_hits": 0, "honmei_tan_return": 0,
        "honmei_fuku_hits": 0, "honmei_fuku_return": 0,
        # レース判定別（システムが買うべきと判断したレースに絞った成績）
        #  買い = 回避以外（🔥勝負 + 🟡通常） / 見送り = ⚠️回避（未出走混在 or 拮抗）
        "buy_races": 0, "buy_tan_hits": 0, "buy_tan_return": 0,
        "buy_fuku_hits": 0, "buy_fuku_return": 0,
        "kachi_races": 0, "kachi_tan_hits": 0, "kachi_tan_return": 0,   # 🔥勝負レースのみ
        "kachi_fuku_hits": 0, "kachi_fuku_return": 0,
        "miokuri_races": 0,   # ⚠️見送り(回避)数
        # 馬連
        "umaren_races": 0, "umaren_invest": 0, "umaren_hits": 0, "umaren_return": 0,
        # 超狙い馬: AI上位5頭(index<5) かつ EV>=1.5
        "choko_invest": 0, "choko_tan_hits": 0, "choko_tan_return": 0,
        "choko_fuku_hits": 0, "choko_fuku_return": 0,
        # 穴馬: 6番人気以下 かつ AI上位5頭（追込・連闘〜中1週を除く）= src/config.py: ana_mask
        "ana_invest": 0, "ana_tan_hits": 0, "ana_tan_return": 0,
        "ana_fuku_hits": 0, "ana_fuku_return": 0,
        # 穴馬ワイド流し
        "wide_ana_races": 0, "wide_ana_invest": 0, "wide_ana_hits": 0, "wide_ana_return": 0,
        # 三連複◎〇▲ボックス
        "sanrenpuku_invest": 0, "sanrenpuku_hits": 0, "sanrenpuku_return": 0,
        # 芝/ダート
        "shiba_races": 0, "shiba_return": 0, "dart_races": 0, "dart_return": 0,
        # Calibration用リスト
        "honmei_ai_probs": [],   # ◎のAI勝率
        "winner_ai_probs": [],   # 実際の勝者のAI勝率
        "honmei_pred_fuku": [],  # ◎の予測複勝率（機能1: 複勝キャリブレ監視用）
        # モデルD 🎯穴馬マーク成績（機能5）
        "d_ana_bets": 0, "d_ana_tan_hits": 0, "d_ana_tan_return": 0,
        "d_ana_fuku_hits": 0, "d_ana_fuku_return": 0,
        # 本命◎のオッズ帯別ROI（機能2: favorite-longshot bias監視）
        "honmei_oband": {b: {"R": 0, "tan_hit": 0, "tan_ret": 0, "fuku_hit": 0, "fuku_ret": 0}
                         for b in ['〜5', '5-15', '15+']},
        # 競馬場別 / 距離帯別 / クラス別（dict）
        "venue_stats": {},
        "dist_stats": {"短距離": _ds_init(), "マイル": _ds_init(),
                       "中距離": _ds_init(), "長距離": _ds_init()},
        "class_stats": {"低クラス": _ds_init(), "高クラス": _ds_init()},
        # ── 機能C: ◎の内訳別成績（脚質/枠/人気帯）。各 key→{R数,単的中,複的中,単回収,複回収} ──
        "honmei_style_stats": {},   # 脚質カテゴリ別
        "honmei_draw_stats":  {},   # 枠番別
        "honmei_pop_stats":   {},   # 人気帯別
    }

    # ── 機能A: レース×馬 明細（ai_race_history.csv に蓄積）─────────────────
    race_detail_rows = []
    now_rows = {}

    # 集計スキップの内訳カウンタ（サイレント障害検知用）
    skip = {"infer_fail": 0, "infer_none": 0, "payout_fail": 0, "no_result": 0}

    for r in races:
        try:
            res_df, _, _, _, conf_text, track_type, place, dist, err_log = run_real_prediction(
                r["id"], date_hf, bundle,
                skip_live_scrape=True,  # 振り返りは高速モード（前走データは取得しない）
                ev_first=True,
                ev_threshold=1.5,
                min_win_prob=0.18,
                use_oikiri=True,  # 当日振り返り: 直近レースの調教データは残っているため取得
            )
        except Exception as e:
            logger.warning(f"推論失敗 {r['id']}: {e}")
            skip["infer_fail"] += 1
            continue

        if res_df is None:
            logger.warning(f"推論結果なし {r['id']}")
            skip["infer_none"] += 1
            continue

        now_rows[str(r["id"])] = snapshot_rows(res_df, r["id"], "review", now)
        try:
            payouts = get_all_payouts(r["id"])
        except Exception as e:
            logger.warning(f"払戻取得失敗 {r['id']}: {e}")
            skip["payout_fail"] += 1
            continue

        if not payouts.get("tansho"):
            skip["no_result"] += 1
            continue  # レース結果未確定またはスクレイプ失敗

        honmei = res_df.iloc[0]["馬番"]
        honmei_ai_prob = float(res_df.iloc[0]["勝率(AI予測)"])
        stats["honmei_races"] += 1
        stats["honmei_ai_probs"].append(honmei_ai_prob)
        # ◎の予測複勝率を記録（機能1: 予測 vs 実複勝率の乖離監視）
        if "複勝率(AI予測)" in res_df.columns:
            stats["honmei_pred_fuku"].append(float(res_df.iloc[0]["複勝率(AI予測)"]))

        # 実際の勝者のAI勝率（Calibration）
        winner_nums = list(payouts["tansho"].keys())
        if winner_nums:
            winner_row = res_df[res_df["馬番"] == winner_nums[0]]
            if not winner_row.empty:
                stats["winner_ai_probs"].append(float(winner_row.iloc[0]["勝率(AI予測)"]))

        # 芝/ダート
        if track_type == "芝":
            stats["shiba_races"] += 1
        elif track_type == "ダート":
            stats["dart_races"] += 1

        # 競馬場別
        venue = place or r.get("place", "不明")
        vs = stats["venue_stats"].setdefault(venue, {"R数": 0, "的中": 0, "単勝回収": 0})
        vs["R数"] += 1

        # 距離帯別
        try:
            dist_val = int(dist) if dist else 0
        except (ValueError, TypeError):
            dist_val = 0
        if dist_val <= 1400:   dist_key = "短距離"
        elif dist_val <= 1800: dist_key = "マイル"
        elif dist_val <= 2200: dist_key = "中距離"
        else:                  dist_key = "長距離"
        ds = stats["dist_stats"][dist_key]
        ds["R数"] += 1

        # クラス別
        race_class_code = float(res_df.iloc[0].get("レースクラスコード", 5)) \
            if "レースクラスコード" in res_df.columns else float(classify_race_class(r.get("title", "")))
        class_key = "低クラス" if race_class_code <= 2 else "高クラス"
        cs = stats["class_stats"][class_key]
        cs["R数"] += 1

        # 本命◎ 結果
        if honmei in payouts["tansho"]:
            stats["honmei_tan_hits"] += 1
            pay = payouts["tansho"][honmei]
            stats["honmei_tan_return"] += pay
            if track_type == "芝":   stats["shiba_return"] += pay
            elif track_type == "ダート": stats["dart_return"] += pay
            vs["的中"] += 1; vs["単勝回収"] += pay
            ds["的中"] += 1; ds["単勝回収"] += pay
            cs["的中"] += 1; cs["単勝回収"] += pay

        if honmei in payouts["fukusho"]:
            stats["honmei_fuku_hits"] += 1
            stats["honmei_fuku_return"] += payouts["fukusho"][honmei]

        # 本命◎のオッズ帯別ROI（機能2: 高オッズ◎が実際に利益を出すか監視）
        _ho = float(res_df.iloc[0].get("単勝オッズ", 0) or 0)
        _ob = '〜5' if _ho < 5 else ('5-15' if _ho < 15 else '15+')
        _hb = stats["honmei_oband"][_ob]
        _hb["R"] += 1
        if honmei in payouts["tansho"]:
            _hb["tan_hit"] += 1; _hb["tan_ret"] += payouts["tansho"][honmei]
        if honmei in payouts["fukusho"]:
            _hb["fuku_hit"] += 1; _hb["fuku_ret"] += payouts["fukusho"][honmei]

        # ── レース判定別（買うべき/見送り）本命成績 ─────────────────────────
        # confidence_text 先頭のラベル(🔥勝負 / ⚠️回避 / 🟡通常)を単一の真実の源として利用
        grade_line = (conf_text or "").split("\n")[0]
        # 明細CSV用の短いラベル（Phase2のラベル別ROI集計に使う）
        _grade_label = ("勝負" if "勝負" in grade_line else
                        "回避" if "回避" in grade_line else
                        "鉄板" if "鉄板" in grade_line else "通常")
        _tan_pay  = payouts["tansho"].get(honmei, 0)
        _fuku_pay = payouts["fukusho"].get(honmei, 0)
        if "勝負" in grade_line:
            stats["kachi_races"] += 1
            if honmei in payouts["tansho"]:  stats["kachi_tan_hits"] += 1;  stats["kachi_tan_return"] += _tan_pay
            if honmei in payouts["fukusho"]: stats["kachi_fuku_hits"] += 1; stats["kachi_fuku_return"] += _fuku_pay
        if "回避" in grade_line:
            stats["miokuri_races"] += 1
        else:  # 買い = 回避以外（勝負 + 通常）
            stats["buy_races"] += 1
            if honmei in payouts["tansho"]:  stats["buy_tan_hits"] += 1;  stats["buy_tan_return"] += _tan_pay
            if honmei in payouts["fukusho"]: stats["buy_fuku_hits"] += 1; stats["buy_fuku_return"] += _fuku_pay

        # 馬連（◎ → 〇〜☆流し）
        if len(res_df) >= 5:
            himo_list = res_df.iloc[1:5]["馬番"].tolist()
            stats["umaren_races"] += 1
            stats["umaren_invest"] += len(himo_list) * 100
            for himo in himo_list:
                key = tuple(sorted([honmei, himo]))
                if key in payouts.get("umaren", {}):
                    stats["umaren_hits"] += 1
                    stats["umaren_return"] += payouts["umaren"][key]

        # 三連複 ◎ → 2〜5位ながし (◎軸1頭 × 相手4頭からC(4,2)=6点)
        if len(res_df) >= 5:
            honmei_num3 = res_df.iloc[0]["馬番"]
            himo4 = res_df.iloc[1:5]["馬番"].tolist()
            for _i in range(len(himo4)):
                for _j in range(_i + 1, len(himo4)):
                    key3 = tuple(sorted([honmei_num3, himo4[_i], himo4[_j]]))
                    stats["sanrenpuku_invest"] += 100
                    if key3 in payouts.get("sanrenpuku", {}):
                        stats["sanrenpuku_hits"] += 1
                        stats["sanrenpuku_return"] += payouts["sanrenpuku"][key3]

        # 穴馬ワイド流し: ◎ → 穴馬（◎自身が穴馬なら相手から外す）
        _ana_m = ana_mask(res_df)
        ana_list = res_df[_ana_m & (res_df.index != 0)]["馬番"].tolist()
        if ana_list:
            stats["wide_ana_races"] += 1
            stats["wide_ana_invest"] += len(ana_list) * 100
            for ana in ana_list:
                key = tuple(sorted([honmei, ana]))
                if key in payouts.get("wide", {}):
                    stats["wide_ana_hits"] += 1
                    stats["wide_ana_return"] += payouts["wide"][key]

        # 超狙い馬: AI上位5頭(index<5) かつ EV>=1.5
        for _, row in res_df[(res_df.index < 5) & (res_df["期待値"] >= 1.5)].iterrows():
            uban = row["馬番"]
            stats["choko_invest"] += 100
            if uban in payouts["tansho"]:
                stats["choko_tan_hits"] += 1
                stats["choko_tan_return"] += payouts["tansho"][uban]
            if uban in payouts["fukusho"]:
                stats["choko_fuku_hits"] += 1
                stats["choko_fuku_return"] += payouts["fukusho"][uban]

        # 穴馬ベタ買い: 6番人気以下 かつ AI上位5頭（追込・連闘〜中1週を除く）
        for _, row in res_df[_ana_m].iterrows():
            uban = row["馬番"]
            stats["ana_invest"] += 100
            if uban in payouts["tansho"]:
                stats["ana_tan_hits"] += 1
                stats["ana_tan_return"] += payouts["tansho"][uban]
            if uban in payouts["fukusho"]:
                stats["ana_fuku_hits"] += 1
                stats["ana_fuku_return"] += payouts["fukusho"][uban]

        # ── モデルD 🎯穴馬マークの成績（機能5）─────────────────────────────
        # 🎯マーク（モデルD高スコア×オッズ8倍+）が付いた馬の単勝・複勝の的中/回収を集計。
        # マーク基準（score>=0.05 & オッズ>=8倍）のチューニング材料にする。
        if "穴馬マーク" in res_df.columns:
            for _, drow in res_df[res_df["穴馬マーク"] == "🎯"].iterrows():
                d_uban = drow["馬番"]
                stats["d_ana_bets"] += 1
                if d_uban in payouts["tansho"]:
                    stats["d_ana_tan_hits"] += 1
                    stats["d_ana_tan_return"] += payouts["tansho"][d_uban]
                if d_uban in payouts["fukusho"]:
                    stats["d_ana_fuku_hits"] += 1
                    stats["d_ana_fuku_return"] += payouts["fukusho"][d_uban]

        # ── 機能A: レース×馬 明細の蓄積 ＋ 機能C: ◎内訳集計 ──────────────────
        _fs = len(res_df)
        _odds_rank = (res_df["単勝オッズ"].rank(method="min").astype(int)
                      if "単勝オッズ" in res_df.columns else None)
        # ── Phase1: 市場勝率（単勝オッズをオーバーラウンド補正して正規化）──────────
        # 市場勝率_i = (1/オッズ_i) / Σ(1/オッズ_j)。控除率を除いた市場の勝利確率。
        # エッジ = AI勝率 − 市場勝率（正＝AIが市場より強気＝妙味）。Phase2の勝負/回避
        # ラベル再設計（マジックナンバー廃止・市場エッジ基準）の土台として蓄積する。
        _mkt_ser = None
        if "単勝オッズ" in res_df.columns:
            _odds_ser = pd.to_numeric(res_df["単勝オッズ"], errors="coerce")
            _inv = (1.0 / _odds_ser).where(_odds_ser > 0)
            _inv_sum = float(_inv.sum(skipna=True))
            if _inv_sum > 0:
                _mkt_ser = _inv / _inv_sum
        for _pos, (_idx, _hr) in enumerate(res_df.iterrows()):
            _uban = _hr["馬番"]
            _ninki = int(_odds_rank.iloc[_pos]) if _odds_rank is not None else 0
            _ai_win = float(_hr.get("勝率(AI予測)", 0) or 0)
            _mkt = (float(_mkt_ser.iloc[_pos])
                    if _mkt_ser is not None and pd.notna(_mkt_ser.iloc[_pos]) else None)
            race_detail_rows.append({
                "日付": date_hf.replace("-", "/"),
                "競馬場": venue, "R": r.get("num", ""), "レースID": r["id"],
                "頭数": _fs, "AI順位": _pos + 1,
                "馬番": _uban, "馬名": _hr.get("馬名", ""),
                "印": _hr.get("印", ""), "穴馬マーク": _hr.get("穴馬マーク", ""), "穴馬": _hr.get("穴馬", ""),
                # 2026-12-20: 👁うちの目（振り返り時点のオッズ＝ほぼ確定オッズで判定し直した値。成績の追跡用）
                "うちの目": str(_hr.get("うちの目", "") or ""),
                "うちの目倍率": (round(float(_hr["うちの目倍率"]), 3)
                               if pd.notna(_hr.get("うちの目倍率", None)) else None),
                # 2026-12-18: netkeiba の調教評価（S/A/B/C/D）。AIへの加点が効いているか後で測るため
                "調教評価": str(_hr.get("調教評価", "") or ""),
                # 2026-12-22: 前走・今走のタグ（src/race_flags.py のフラグ名）。投稿した時点のタグは odds_snap/ の方
                "タグ": str(_hr.get("前走フラグ", "") or ""),
                "脚質": _hr.get("脚質カテゴリ", ""), "枠番": _g_int(_hr, "枠番"),
                "単勝オッズ": round(float(_hr.get("単勝オッズ", 0) or 0), 1), "人気": _ninki,
                "AI勝率": round(float(_hr.get("勝率(AI予測)", 0) or 0), 4),
                # Phase2a: 事後温度補正の前の勝率（ラベル/EV昇格の判定値・キャリブ診断の基準）
                "AI勝率(補正前)": round(float(_hr.get("勝率(補正前)", _hr.get("勝率(AI予測)", 0)) or 0), 4),
                # 較正前の softmax（Isotonic の段差で同値になる前の値。滑らかな較正の検証用）
                "AIスコア(較正前)": round(float(_hr.get("AIスコア(較正前)", 0) or 0), 6),
                # 2026-12-22: 新AI（src/jra_ai.py）で予想したか・力のレーティング
                "AIの版": str(_hr.get("AIの版", "") or ""),
                "力": (round(float(_hr["力"]), 3) if pd.notna(_hr.get("力", None)) else None),
                # 2026-12-22: 馬場の偏り（src/track_bias.py）を入れる前の勝率。効いているかを後で測るため
                "AI勝率(偏り前)": (round(float(_hr["勝率(偏り前)"]), 4) if pd.notna(_hr.get("勝率(偏り前)", None)) else None),
                "複勝率": round(float(_hr.get("複勝率(AI予測)", 0) or 0), 4),
                "EV": round(float(_hr.get("期待値", 0) or 0), 2),
                "複勝EV": round(float(_hr.get("複勝期待値", 0) or 0), 2),
                # Phase1: 市場エッジ（Phase2ラベル再設計の土台）
                "市場勝率": round(_mkt, 4) if _mkt is not None else None,
                "エッジ": round(_ai_win - _mkt, 4) if _mkt is not None else None,
                "1着": int(_uban in payouts["tansho"]),
                "複勝内": int(_uban in payouts["fukusho"]),
                "芝ダ": track_type, "距離": dist_val, "クラス": class_key,
                # Phase2: レース判定ラベル（🔥勝負/⚠️回避/🟡通常）。
                # 「ラベル別の実ROI」を後から集計して閾値を導出するために保存する。
                "判定": _grade_label,
                # 単勝払戻(円)。オッズから復元できるが、集計を単純にするため明示保存。
                "単勝払戻": int(payouts["tansho"].get(_uban, 0)),
                "複勝払戻": int(payouts["fukusho"].get(_uban, 0)),
            })

        _h_win  = honmei in payouts["tansho"]
        _h_fuku = honmei in payouts["fukusho"]
        _h_tan_pay  = payouts["tansho"].get(honmei, 0)
        _h_fuku_pay = payouts["fukusho"].get(honmei, 0)

        def _bump(dim_dict, key):
            d = dim_dict.setdefault(str(key),
                                    {"R数": 0, "単的中": 0, "複的中": 0, "単回収": 0, "複回収": 0})
            d["R数"] += 1
            if _h_win:  d["単的中"] += 1; d["単回収"] += _h_tan_pay
            if _h_fuku: d["複的中"] += 1; d["複回収"] += _h_fuku_pay

        _bump(stats["honmei_style_stats"], res_df.iloc[0].get("脚質カテゴリ", "不明") or "不明")
        _hwaku = _g_int(res_df.iloc[0], "枠番")
        if _hwaku:
            _bump(stats["honmei_draw_stats"], _hwaku)
        _hn = int(_odds_rank.iloc[0]) if _odds_rank is not None else 0
        _pop_band = ("1番人気" if _hn == 1 else "2-3番人気" if _hn <= 3
                     else "4-6番人気" if _hn <= 6 else "7番人気以下")
        _bump(stats["honmei_pop_stats"], _pop_band)

        logger.info(
            f"  {r['place']} {r['num']}R: ◎{honmei}番 "
            f"単{'◎' if honmei in payouts['tansho'] else '×'} "
            f"複{'◎' if honmei in payouts['fukusho'] else '×'}"
        )

    races_n = stats["honmei_races"]
    if races_n == 0:
        logger.warning("集計対象レースなし（結果未確定またはスクレイプ失敗）。")
        _send_alert(
            f"⚠️ **振り返り0件** | {date_label}\n"
            f"開催 {len(races)}R を取得しましたが、集計できたレースが0件でした。\n"
            f"内訳: 推論失敗 {skip['infer_fail']} / 結果None {skip['infer_none']} / "
            f"払戻取得失敗 {skip['payout_fail']} / 結果未確定 {skip['no_result']}\n"
            f"→ 全レース結果が未確定（実行が早すぎ）か、払戻/推論のスクレイプ失敗の可能性。"
            f"Actionsログを確認してください。"
        )
        return False

    def _rate(ret, inv):
        return round(ret / inv * 100, 1) if inv > 0 else 0.0

    def _dist_rate(key):
        ds = stats["dist_stats"][key]
        return _rate(ds["単勝回収"], max(ds["R数"] * 100, 1))
    def _class_rate(key):
        cs = stats["class_stats"][key]
        return _rate(cs["単勝回収"], max(cs["R数"] * 100, 1))

    rates = {
        "tan_rate":        _rate(stats["honmei_tan_return"],  races_n * 100),
        "fuku_rate":       _rate(stats["honmei_fuku_return"], races_n * 100),
        # 買い（回避以外）に絞った本命回収率
        "buy_tan_rate":    _rate(stats["buy_tan_return"],  max(stats["buy_races"] * 100, 1)),
        "buy_fuku_rate":   _rate(stats["buy_fuku_return"], max(stats["buy_races"] * 100, 1)),
        # 🔥勝負レースのみ
        "kachi_tan_rate":  _rate(stats["kachi_tan_return"],  max(stats["kachi_races"] * 100, 1)),
        "kachi_fuku_rate": _rate(stats["kachi_fuku_return"], max(stats["kachi_races"] * 100, 1)),
        "choko_tan_rate":  _rate(stats["choko_tan_return"], max(stats["choko_invest"], 1)),
        "choko_fuku_rate": _rate(stats["choko_fuku_return"], max(stats["choko_invest"], 1)),
        "ana_tan_rate":    _rate(stats["ana_tan_return"],  max(stats["ana_invest"], 1)),
        "ana_fuku_rate":   _rate(stats["ana_fuku_return"], max(stats["ana_invest"], 1)),
        "uma_rate":        _rate(stats["umaren_return"], max(stats["umaren_invest"], 1)),
        "wide_rate":       _rate(stats["wide_ana_return"], max(stats["wide_ana_invest"], 1)),
        "sanrenpuku_rate": _rate(stats["sanrenpuku_return"], max(stats["sanrenpuku_invest"], 1)),
        "shiba_rate":      _rate(stats["shiba_return"], max(stats["shiba_races"] * 100, 1)),
        "dart_rate":       _rate(stats["dart_return"],  max(stats["dart_races"] * 100, 1)),
        "tandist_rate":    {k: _dist_rate(k) for k in stats["dist_stats"]},
        "class_rate":      {k: _class_rate(k) for k in stats["class_stats"]},
        "honmei_avg_ai":   round(sum(stats["honmei_ai_probs"]) / len(stats["honmei_ai_probs"]) * 100, 1) if stats["honmei_ai_probs"] else 0.0,
        "winner_avg_ai":   round(sum(stats["winner_ai_probs"]) / len(stats["winner_ai_probs"]) * 100, 1) if stats["winner_ai_probs"] else 0.0,
        # 機能1: ◎の予測複勝率 vs 実複勝率（キャリブレーション監視）
        "honmei_pred_fuku_avg": round(sum(stats["honmei_pred_fuku"]) / len(stats["honmei_pred_fuku"]) * 100, 1) if stats["honmei_pred_fuku"] else 0.0,
        "honmei_actual_fuku":   round(stats["honmei_fuku_hits"] / races_n * 100, 1) if races_n else 0.0,
        # 機能5: モデルD 🎯穴馬マーク成績
        "d_ana_tan_rate":  _rate(stats["d_ana_tan_return"],  max(stats["d_ana_bets"] * 100, 1)),
        "d_ana_fuku_rate": _rate(stats["d_ana_fuku_return"], max(stats["d_ana_bets"] * 100, 1)),
        "d_ana_fuku_hit_rate": round(stats["d_ana_fuku_hits"] / stats["d_ana_bets"] * 100, 1) if stats["d_ana_bets"] else 0.0,
    }
    # 予測複勝率 − 実複勝率（正なら過信）。監視ログ・Discord警告に使用。
    rates["fuku_calib_gap"] = round(rates["honmei_pred_fuku_avg"] - rates["honmei_actual_fuku"], 1)
    # ── 機能B: 勝率キャリブレーション（◎の予測勝率 vs 実勝率）──────────────
    rates["honmei_actual_win"] = round(stats["honmei_tan_hits"] / races_n * 100, 1) if races_n else 0.0
    rates["win_calib_gap"]     = round(rates["honmei_avg_ai"] - rates["honmei_actual_win"], 1)
    # ── 機能D: 券種別 収支明細（投資・払戻・回収率）────────────────────────
    rates["ledger"] = {
        "単勝":   {"投資": races_n * 100, "払戻": int(stats["honmei_tan_return"]),  "回収率": rates["tan_rate"]},
        "複勝":   {"投資": races_n * 100, "払戻": int(stats["honmei_fuku_return"]), "回収率": rates["fuku_rate"]},
        "馬連":   {"投資": int(stats["umaren_invest"]),     "払戻": int(stats["umaren_return"]),     "回収率": rates["uma_rate"]},
        "穴ワイド": {"投資": int(stats["wide_ana_invest"]),  "払戻": int(stats["wide_ana_return"]),   "回収率": rates["wide_rate"]},
        "三連複": {"投資": int(stats["sanrenpuku_invest"]), "払戻": int(stats["sanrenpuku_return"]), "回収率": rates["sanrenpuku_rate"]},
    }
    # 本命◎ オッズ帯別ROI（機能2）
    rates["honmei_oband"] = {}
    for b, s in stats["honmei_oband"].items():
        rates["honmei_oband"][b] = {
            "R": s["R"],
            "tan_roi": _rate(s["tan_ret"], max(s["R"] * 100, 1)),
            "fuku_roi": _rate(s["fuku_ret"], max(s["R"] * 100, 1)),
        }

    logger.info(
        f"集計完了 {races_n}R: 本命単勝{rates['tan_rate']}% 複勝{rates['fuku_rate']}%"
    )

    # ── 一部欠落の警告（集計はできたが半数以上スキップ）──────────────────────
    _total_skip = sum(skip.values())
    if _total_skip >= max(3, len(races) * 0.5):
        _send_alert(
            f"⚠️ **振り返り一部欠落** | {date_label}\n"
            f"{len(races)}R中 {races_n}R のみ集計。スキップ {_total_skip}R "
            f"（推論失敗 {skip['infer_fail']} / 結果None {skip['infer_none']} / "
            f"払戻失敗 {skip['payout_fail']} / 未確定 {skip['no_result']}）。\n"
            f"実行が早すぎる、または一部レースのスクレイプ失敗の可能性があります。"
        )

    try:
        body, listing = _build_report(races, date_hf, now_rows)
    except Exception as e:
        logger.exception("振り返りの本文を作れなかった")
        body, listing = [], []
        err = f"{type(e).__name__}: {str(e)[:200]}"
    else:
        err = "朝の記録か結果ページを読めなかった"
    if not body:      # 中身を作れないときは数字だけでも出す
        body = [f"📊 **きょうの振り返り** | {date_label}", f"◎ {races_n}戦{stats['honmei_tan_hits']}勝・3着内{stats['honmei_fuku_hits']}回　"
                f"単{rates['tan_rate']:.0f}% 複{rates['fuku_rate']:.0f}%", f"-# くわしい採点は作れなかった（{err}）"]
    ok = _post_lines(body)
    if listing:
        ok = _post_lines(listing) and ok
    if ok:
        logger.info("Discord 送信成功")
    else:
        logger.error("Discord 送信失敗")

    if NO_POST:
        return True

    # ── HF Hub に ai_daily_history.csv を保存 ────────────────────────────
    try:
        # ⚠️ ここで `import pandas as pd` を書くと pd が run() のローカル変数になり、
        #    関数の前半（市場勝率の計算など）での pd 参照が UnboundLocalError になる。
        #    （2026-09-20 の振り返りクラッシュの原因。pandas/io/json はモジュール先頭で import 済み）
        from huggingface_hub import HfApi, hf_hub_download

        daily_row = {
            "日付":              date_hf.replace("-", "/"),
            # 本命◎
            "本命レース数":       races_n,
            "本命単勝的中数":     stats["honmei_tan_hits"],
            "本命単勝回収率":     rates["tan_rate"],
            "本命複勝的中数":     stats["honmei_fuku_hits"],
            "本命複勝回収率":     rates["fuku_rate"],
            # 買うべきレース判定（回避以外に絞った本命成績）
            "買いレース数":       stats["buy_races"],
            "見送りレース数":     stats["miokuri_races"],
            "買い本命単勝的中数": stats["buy_tan_hits"],
            "買い本命単勝回収率": rates["buy_tan_rate"],
            "買い本命複勝的中数": stats["buy_fuku_hits"],
            "買い本命複勝回収率": rates["buy_fuku_rate"],
            "勝負レース数":       stats["kachi_races"],
            "勝負本命単勝的中数": stats["kachi_tan_hits"],
            "勝負本命単勝回収率": rates["kachi_tan_rate"],
            "勝負本命複勝的中数": stats["kachi_fuku_hits"],
            "勝負本命複勝回収率": rates["kachi_fuku_rate"],
            # 馬連
            "馬連的中数":         stats["umaren_hits"],
            "馬連回収率":         rates["uma_rate"],
            # 三連複
            "三連複的中数":       stats["sanrenpuku_hits"],
            "三連複回収率":       rates["sanrenpuku_rate"],
            # 超狙い馬
            "超狙い馬数":         int(stats["choko_invest"] // 100),
            "超狙い馬単勝的中数": stats["choko_tan_hits"],
            "超狙い馬単勝回収率": rates["choko_tan_rate"],
            "超狙い馬複勝的中数": stats["choko_fuku_hits"],
            "超狙い馬複勝回収率": rates["choko_fuku_rate"],
            # 穴馬
            "穴馬数":             int(stats["ana_invest"] // 100),
            "穴馬単勝的中数":     stats["ana_tan_hits"],
            "穴馬単勝回収率":     rates["ana_tan_rate"],
            "穴馬複勝的中数":     stats["ana_fuku_hits"],
            "穴馬複勝回収率":     rates["ana_fuku_rate"],
            # 穴馬ワイド
            "穴馬ワイド対象R":    stats["wide_ana_races"],
            "穴馬ワイド的中数":   stats["wide_ana_hits"],
            "穴馬ワイド回収率":   rates["wide_rate"],
            # 芝/ダート
            "芝レース数":         stats["shiba_races"],
            "芝単勝回収率":       rates["shiba_rate"],
            "ダートレース数":     stats["dart_races"],
            "ダート単勝回収率":   rates["dart_rate"],
            # 距離帯別
            "短距離_R数":   stats["dist_stats"]["短距離"]["R数"],
            "短距離_的中":  stats["dist_stats"]["短距離"]["的中"],
            "短距離_単勝回収率": rates["tandist_rate"]["短距離"],
            "マイル_R数":   stats["dist_stats"]["マイル"]["R数"],
            "マイル_的中":  stats["dist_stats"]["マイル"]["的中"],
            "マイル_単勝回収率": rates["tandist_rate"]["マイル"],
            "中距離_R数":   stats["dist_stats"]["中距離"]["R数"],
            "中距離_的中":  stats["dist_stats"]["中距離"]["的中"],
            "中距離_単勝回収率": rates["tandist_rate"]["中距離"],
            "長距離_R数":   stats["dist_stats"]["長距離"]["R数"],
            "長距離_的中":  stats["dist_stats"]["長距離"]["的中"],
            "長距離_単勝回収率": rates["tandist_rate"]["長距離"],
            # クラス別
            "低クラス_R数":   stats["class_stats"]["低クラス"]["R数"],
            "低クラス_的中":  stats["class_stats"]["低クラス"]["的中"],
            "低クラス_単勝回収率": rates["class_rate"]["低クラス"],
            "高クラス_R数":   stats["class_stats"]["高クラス"]["R数"],
            "高クラス_的中":  stats["class_stats"]["高クラス"]["的中"],
            "高クラス_単勝回収率": rates["class_rate"]["高クラス"],
            # Calibration / AIスコア
            "本命平均AIスコア":     rates["honmei_avg_ai"],
            "実際勝者の平均AI勝率": rates["winner_avg_ai"],
            # 複勝率キャリブレーション監視（機能1）
            "本命予測複勝率":       rates["honmei_pred_fuku_avg"],
            "本命実複勝率":         rates["honmei_actual_fuku"],
            "複勝率乖離":           rates["fuku_calib_gap"],
            # モデルD 🎯穴馬マーク成績（機能5）
            "D穴馬数":             stats["d_ana_bets"],
            "D穴馬複勝的中数":     stats["d_ana_fuku_hits"],
            "D穴馬複勝的中率":     rates["d_ana_fuku_hit_rate"],
            "D穴馬単勝回収率":     rates["d_ana_tan_rate"],
            "D穴馬複勝回収率":     rates["d_ana_fuku_rate"],
            # 本命◎ オッズ帯別ROI（機能2: favorite-longshot bias監視）
            "本命_低オッズ_R":     rates["honmei_oband"]["〜5"]["R"],
            "本命_低オッズ_単ROI": rates["honmei_oband"]["〜5"]["tan_roi"],
            "本命_中オッズ_R":     rates["honmei_oband"]["5-15"]["R"],
            "本命_中オッズ_単ROI": rates["honmei_oband"]["5-15"]["tan_roi"],
            "本命_高オッズ_R":     rates["honmei_oband"]["15+"]["R"],
            "本命_高オッズ_単ROI": rates["honmei_oband"]["15+"]["tan_roi"],
            # 競馬場別（JSON）
            "競馬場別": json.dumps(stats["venue_stats"], ensure_ascii=False),
            # ── 機能B: 勝率キャリブレーション ──
            "本命実勝率":  rates["honmei_actual_win"],
            "勝率乖離":    rates["win_calib_gap"],
            # ── 機能C: ◎内訳別 成績（JSON）──
            "本命脚質別":   json.dumps(stats["honmei_style_stats"], ensure_ascii=False),
            "本命枠別":     json.dumps(stats["honmei_draw_stats"],  ensure_ascii=False),
            "本命人気帯別": json.dumps(stats["honmei_pop_stats"],   ensure_ascii=False),
            # ── 機能D: 券種別 収支明細（JSON）──
            "券種別収支":   json.dumps(rates["ledger"], ensure_ascii=False),
        }
        new_df = pd.DataFrame([daily_row])

        # 既存CSVを取得してマージ
        try:
            csv_path = hf_hub_download(HF_REPO_ID, "ai_daily_history.csv",
                                        repo_type="dataset", token=HF_TOKEN)
            existing_df = pd.read_csv(csv_path)
            existing_df = existing_df[existing_df["日付"] != daily_row["日付"]]
            merged_df = pd.concat([existing_df, new_df], ignore_index=True)
        except Exception:
            merged_df = new_df

        buf = io.BytesIO()
        merged_df.to_csv(buf, index=False)
        buf.seek(0)
        HfApi(token=HF_TOKEN).upload_file(
            path_or_fileobj=buf,
            path_in_repo="ai_daily_history.csv",
            repo_id=HF_REPO_ID,
            repo_type="dataset",
            commit_message=f"成績履歴更新 {date_hf}",
        )
        logger.info("ai_daily_history.csv を HF Hub に保存しました")
    except Exception as e:
        logger.warning(f"ai_daily_history.csv 保存失敗（スキップ）: {e}")

    # ── 機能A: レース×馬 明細を ai_race_history.csv に蓄積 ────────────────────
    if race_detail_rows:
        try:
            from huggingface_hub import HfApi, hf_hub_download
            new_detail = pd.DataFrame(race_detail_rows)
            try:
                _p = hf_hub_download(HF_REPO_ID, "ai_race_history.csv",
                                     repo_type="dataset", token=HF_TOKEN)
                _old = pd.read_csv(_p, dtype={"レースID": str, "馬番": str})
                # 同一 (日付, レースID, 馬番) は今回分で置き換え（再実行の冪等性）
                _key_new = set(zip(new_detail["日付"].astype(str),
                                   new_detail["レースID"].astype(str),
                                   new_detail["馬番"].astype(str)))
                _mask = ~_old.apply(lambda x: (str(x["日付"]), str(x["レースID"]),
                                               str(x["馬番"])) in _key_new, axis=1)
                merged_detail = pd.concat([_old[_mask], new_detail], ignore_index=True)
            except Exception:
                merged_detail = new_detail
            _buf = io.BytesIO()
            merged_detail.to_csv(_buf, index=False)
            _buf.seek(0)
            HfApi(token=HF_TOKEN).upload_file(
                path_or_fileobj=_buf,
                path_in_repo="ai_race_history.csv",
                repo_id=HF_REPO_ID,
                repo_type="dataset",
                commit_message=f"レース明細蓄積 {date_hf}（{len(new_detail)}行）",
            )
            logger.info(f"ai_race_history.csv を保存（今回 {len(new_detail)} 行）")
        except Exception as e:
            logger.warning(f"ai_race_history.csv 保存失敗（スキップ）: {e}")

    # ── 確定オッズ（全券種・全組み合わせ）を odds_final/ に記録（検証用・2026-12-19）──
    # 馬連・三連複などのオッズが単勝オッズから見た妥当な値段とずれていないかを調べるため。
    # 振り返り・投稿には影響させない（失敗しても警告だけ）。
    try:
        from src.odds_log import fetch_final_odds, save_final_odds
        _recs = []
        for r in races:
            _t = fetch_final_odds(r["id"], types=(1, 4, 5, 7, 8))
            if _t and "1" in _t:
                _recs.append({"rid": str(r["id"]), "t": _t})
        save_final_odds(_recs, date_hf)
    except Exception as e:
        logger.warning(f"確定オッズの記録に失敗（スキップ）: {e}")
    return True


def _reviewed_dates():
    """ai_daily_history.csv に記録済みの日付を返す。読めなければ None。"""
    try:
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(HF_REPO_ID, "ai_daily_history.csv", repo_type="dataset",
                               token=HF_TOKEN, force_download=True)
        dates = pd.to_datetime(pd.read_csv(path)["日付"], errors="coerce").dropna()
        return set(dates.dt.date)
    except Exception as e:
        logger.warning(f"ai_daily_history.csv を読めませんでした: {e}")
        return None


def wait_minutes(races, now):
    """今日のレースが全部終わって結果が出るまであと何分か（0 なら今すぐ振り返れる）。待つには長すぎるなら None。"""
    last = max((r["time"] for r in races if r.get("time")), default=None)
    if last is None:
        return 0 if now.hour >= REVIEW_CUTOFF_HOUR else None
    m = (last + datetime.timedelta(minutes=RESULT_LAG_MIN) - now).total_seconds() / 60
    return 0 if m <= 0 else (m if m <= MAX_WAIT_MIN else None)


def _wait_today(have) -> bool:
    """今日の振り返りを今回の実行でやるか。最終レースの前に起動したら、結果が出るまで待つ（v2026-12-26d）。
    以前は「18時より前は当日を対象にしない」と決め打ちだったので、17:00 の起動が毎回空振りして深夜の投稿になっていた。"""
    now = datetime.datetime.now(JST)
    if have and now.date() in have:
        return False
    races = _races(now.strftime("%Y%m%d"))
    if not races:
        return now.hour >= REVIEW_CUTOFF_HOUR
    m = wait_minutes(races, now)
    if m is None:
        return False
    if m:
        logger.info(f"最終レースの結果が出るまで {m:.0f}分 待つ")
        time.sleep(m * 60)
    last = max(races, key=lambda r: (r.get("time") or now, r["id"]))
    for _ in range(12):                                    # 審議などで遅れることがあるので、確定まで最大36分見に行く
        if get_all_payouts(last["id"]).get("tansho"):
            break
        logger.info(f"{last['place']}{last['num']}R がまだ確定していない。3分待つ")
        time.sleep(180)
    return True


def resolve_targets() -> list:
    """対象日（YYYYMMDD）を古い順に返す。履歴に無い開催日をさかのぼって拾う。"""
    have = _reviewed_dates()
    today = _wait_today(have)
    now = datetime.datetime.now(JST)
    if have is None:
        # 履歴が読めないときは二重投稿を避けるため直近の1日だけにする
        recent = now if today else now - datetime.timedelta(days=1)
        return [recent.strftime("%Y%m%d")]

    def has_races(d):
        return bool(_races(d.strftime("%Y%m%d")))

    return [d.strftime("%Y%m%d") for d in pending_review_dates(now, have, has_races, today=today)]


def _write_sundays_output(done: list):
    """振り返りを終えた日曜を次のステップ（土日合算まとめ）へ渡す。"""
    path = os.environ.get("GITHUB_OUTPUT")
    if not path:
        return
    sundays = [d for d in done
               if datetime.datetime.strptime(d, "%Y%m%d").weekday() == 6]
    with open(path, "a", encoding="utf-8") as f:
        f.write(f"sundays={' '.join(sundays)}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="振り返り自動集計 → Discord 通知")
    parser.add_argument("--date", type=str, default=None,
                        help="対象日 YYYYMMDD（省略時は履歴に無い直近の開催日）")
    parser.add_argument("--no-post", action="store_true", help="Discord にも HF Hub にも書かず、本文だけ作る（確認用）")
    args = parser.parse_args()
    NO_POST = args.no_post
    done = []
    try:
        targets = [args.date] if args.date else resolve_targets()
        logger.info(f"振り返り対象: {targets or 'なし'}")
        for target in targets:
            if run(target):
                done.append(target)
        _write_sundays_output(done)
    except Exception as e:
        _write_sundays_output(done)
        # モデルロード/依存関係/特徴量不整合などでの異常終了も検知して通知。
        # 通知後に exit 1 で終わるので Actions 上は🔴（赤）のまま = ログも残る。
        logger.exception("振り返り実行が異常終了しました")
        try:
            _dt = datetime.datetime.now(JST).strftime("%Y/%m/%d")
        except Exception:
            _dt = "?"
        _send_alert(
            f"🔴 **振り返りクラッシュ** | {_dt}\n"
            f"`auto_review.py` が例外で停止しました:\n"
            f"```{type(e).__name__}: {str(e)[:400]}```\n"
            + ("次の起動（深夜の保険）でやり直します。" if isinstance(e, ListUnreadable)
               else "モデルロード/依存関係/特徴量不整合などの可能性。Actionsログを確認してください。")
        )
        sys.exit(1)
