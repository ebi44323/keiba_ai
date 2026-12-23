"""
朝8時 全レース予想スクリプト（GitHub Actions から呼び出し）
- 当日の全開催レースを予想
- 結果を .txt と .html にフォーマットして Discord に直接投稿（ファイル添付）
- キュー経由でなく Webhook 直接送信（GitHub Actions は Discord への通信が可能）

使い方:
  python auto_morning.py [--date YYYYMMDD]

必要な環境変数:
  HF_TOKEN           - HuggingFace API トークン（モデルロード用）
  HF_REPO_ID         - モデル保存先 Dataset リポジトリ ID
  DISCORD_WEBHOOK_URL - 投稿先 Discord Webhook URL
  GEMINI_API_KEY     - (任意) Google Gemini API キー（11R コメント生成）
"""

import os
import sys
import time
import argparse
import datetime
import logging
import unittest.mock as mock
import json
import base64
import pytz
import requests

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("auto_morning")

HF_TOKEN            = os.environ.get("HF_TOKEN", "")
HF_REPO_ID          = os.environ.get("HF_REPO_ID", "")
DISCORD_WEBHOOK_URL = os.environ.get("DISCORD_WEBHOOK_URL", "").strip()
GEMINI_API_KEY      = os.environ.get("GEMINI_API_KEY", "")

if not HF_TOKEN or not HF_REPO_ID:
    logger.error("HF_TOKEN / HF_REPO_ID が未設定です。")
    sys.exit(1)
if not DISCORD_WEBHOOK_URL:
    logger.error("DISCORD_WEBHOOK_URL が未設定です。")
    sys.exit(1)

# ── Streamlit デコレータをモックして src モジュールをインポート ──
def _passthrough(func=None, **kw):
    if callable(func): return func
    return lambda f: f

with mock.patch("streamlit.cache_resource", _passthrough), \
     mock.patch("streamlit.cache_data",     _passthrough), \
     mock.patch("streamlit.spinner",        lambda *a, **kw: mock.MagicMock()):
    from src.core_model import prepare_model_and_data
    from src.scraper import get_todays_races
    from src.inference import run_real_prediction
    from src.reports import generate_pdf_report, generate_txt_report
    from src.discord_utils import posted_races_get, posted_races_mark
    from src.odds_log import snapshot_rows, save_snapshot
    if GEMINI_API_KEY:
        from src.gemini_utils import generate_two_analysts

JST = pytz.timezone("Asia/Tokyo")

# 朝刊の投稿済み記録（posted_races.json に直前予想のレースIDと同居させる目印）。
# 外部クロックの起動と cron の起動が重なっても、1日1回しか投稿しない。
MORNING_MARK = "morning"
MORNING_LATEST_HOUR = 15   # これ以降に動いても朝刊としての意味がないので投稿しない
MORNING_OUT_DIR = "morning_out"


# ─────────────────────────────────────────────────────────────
# 馬券メモ読み込み
# ─────────────────────────────────────────────────────────────

def load_horse_memos() -> dict:
    """horse_memos.json をローカル優先→GitHub APIの順で読み込む"""
    memo_file = "horse_memos.json"
    if os.path.exists(memo_file):
        try:
            with open(memo_file, encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logger.warning(f"horse_memos.json読み込み失敗: {e}")
    gh_token = os.environ.get("GITHUB_TOKEN", "")
    gh_repo  = os.environ.get("GITHUB_REPO", "")
    if gh_token and gh_repo:
        try:
            headers = {
                "Authorization": f"token {gh_token}",
                "Accept": "application/vnd.github.v3+json",
            }
            resp = requests.get(
                f"https://api.github.com/repos/{gh_repo}/contents/{memo_file}",
                headers=headers, timeout=10,
            )
            if resp.status_code == 200:
                content = base64.b64decode(resp.json()["content"]).decode("utf-8")
                logger.info("horse_memos.json をGitHubから取得")
                return json.loads(content)
        except Exception as e:
            logger.warning(f"GitHub horse_memos.json取得失敗: {e}")
    return {}


# ─────────────────────────────────────────────────────────────
# フォーマット関数
# ─────────────────────────────────────────────────────────────

def _emoji_ev(ev: float) -> str:
    if ev >= 2.0: return "🔥"
    if ev >= 1.5: return "⭐"
    if ev >= 1.0: return "✅"
    return ""


def format_race_txt(race: dict, res_df, reco: str, confidence_text: str,
                    pace_text: str, topics: list = None,
                    all_memos: dict = None) -> str:
    """1レース分のテキストブロックを生成（全頭表示）"""
    time_str = race["time"].strftime("%H:%M")
    lines = [
        f"{'━'*52}",
        f"【{race['place']} {race['num']}R】{race['title']}  {time_str}発走",
        f"{'━'*52}",
        f"{'印':<2} {'馬番':>3} {'馬名':<12} {'オッズ':>6} {'勝率':>5} {'複勝率':>6} {'EV':>5} {'脚質':<5}",
        f"{'─'*52}",
    ]
    memo_lines = []
    for idx, row in res_df.iterrows():
        mark   = str(row.get("印", "")).ljust(2)
        uban   = int(row.get("馬番", 0))
        name   = str(row.get("馬名", ""))
        odds   = float(row.get("単勝オッズ", 0))
        prob   = float(row.get("勝率(AI予測)", 0)) * 100
        fprob  = float(row.get("複勝率(AI予測)", 0)) * 100
        ev     = float(row.get("期待値", 0) or 0)
        ana    = str(row.get("穴馬マーク", ""))
        style  = str(row.get("脚質カテゴリ", "")).replace("nan", "")
        ev_em  = _emoji_ev(ev)
        memo_flag = "📝" if all_memos and name in all_memos else ""
        lines.append(
            f"{mark} {uban:3d}番 {name:<12} "
            f"{odds:5.1f}倍 {prob:4.1f}% {fprob:5.1f}% "
            f"EV{ev:4.2f}{ev_em}{ana} {style}{memo_flag}"
        )
        # メモ内容をまとめておく
        if all_memos and name in all_memos:
            latest = sorted(all_memos[name], key=lambda x: x["日付"], reverse=True)[0]
            memo_lines.append(
                f"  📝 {name}({mark.strip()}): {latest['タグ']} {latest['日付']}"
                + (f" — {latest['メモ']}" if latest.get("メモ") else "")
            )
    lines.append("")
    if memo_lines:
        lines.append("【メモあり馬】")
        lines.extend(memo_lines)
        lines.append("")
    if confidence_text:
        lines.append(f"【判定】{confidence_text.replace('**','')}")
    if pace_text:
        lines.append(f"【展開】{pace_text.replace('**','')}")
    if reco:
        lines.append(f"【馬券】{reco.replace('**','').replace(chr(10),' ')[:300]}")
    # SHAP推し理由
    if topics:
        for t in topics:
            if "AIの推し理由" in t:
                lines.append(f"【AI推し理由】{t.replace(chr(10),' ')}")
                break
    lines.append("")
    return "\n".join(lines)


def _gemini_html_section(gemini_data: dict) -> str:
    """GeminiアナリストコメントのHTML断片"""
    if not gemini_data:
        return ""
    h = gemini_data.get("honmei", {})
    a = gemini_data.get("ana", {})
    model = gemini_data.get("model", "")
    return f"""
<div style="margin-top:10px;padding:10px;background:#f0f4ff;border:1px solid #b0c4ff;border-radius:6px">
  <div style="font-size:12px;font-weight:bold;color:#3a5bc7;margin-bottom:8px">🤖 AI思考モード（{model}）</div>
  <div style="display:flex;gap:10px">
    <div style="flex:1;padding:8px;background:#e8f4e8;border-left:3px solid #4caf50;border-radius:4px;font-size:12px">
      <div style="font-weight:bold;margin-bottom:4px">💪 能力党「伊藤ホンメ」</div>
      <div>{h.get('comment','')}</div>
      <div style="margin-top:6px;font-size:11px;color:#555;font-weight:bold">💰 {h.get('bet','')}</div>
    </div>
    <div style="flex:1;padding:8px;background:#fff3e0;border-left:3px solid #ff9800;border-radius:4px;font-size:12px">
      <div style="font-weight:bold;margin-bottom:4px">🏇 展開党「単穴あけるズ」</div>
      <div>{a.get('comment','')}</div>
      <div style="margin-top:6px;font-size:11px;color:#555;font-weight:bold">🎰 {a.get('bet','')}</div>
    </div>
  </div>
</div>"""


def format_race_html_row(race: dict, res_df, confidence_text: str,
                         topics: list = None, gemini_data: dict = None,
                         all_memos: dict = None) -> str:
    """1レース分のHTML<section>を生成（全頭表示・詳細情報付き）"""
    time_str = race["time"].strftime("%H:%M")
    rows_html = ""
    memo_html_items = []
    for idx, row in res_df.iterrows():
        mark   = str(row.get("印", ""))
        uban   = int(row.get("馬番", 0))
        name   = str(row.get("馬名", ""))
        odds   = float(row.get("単勝オッズ", 0))
        prob   = float(row.get("勝率(AI予測)", 0)) * 100
        fprob  = float(row.get("複勝率(AI予測)", 0)) * 100
        ev     = float(row.get("期待値", 0) or 0)
        ana    = str(row.get("穴馬マーク", ""))
        style  = str(row.get("脚質カテゴリ", "")).replace("nan", "")
        prev   = row.get("前走_着順", "")
        prev_s = f"{int(prev)}着" if str(prev) not in ("nan", "", "None") else "-"
        ev_em  = _emoji_ev(ev)
        has_memo = all_memos and name in all_memos
        # 背景色: メモあり馬は紫優先、その後EVによる色
        if has_memo:
            bg = "rgba(155,89,182,0.08)"
            row_border = "border-left:3px solid #9B59B6;"
        elif ev >= 1.5:
            bg, row_border = "#fff3f3", ""
        elif ev >= 1.0:
            bg, row_border = "#fffce8", ""
        else:
            bg, row_border = "white", ""
        # 印なし馬は薄めの文字色
        name_style = row_border + ("" if mark.strip() else "color:#999")
        memo_badge = ' <span style="font-size:11px">📝</span>' if has_memo else ""
        rows_html += (
            f'<tr style="background:{bg}">'
            f'<td style="font-size:16px">{mark}</td>'
            f'<td>{uban}</td>'
            f'<td style="text-align:left;{name_style}">{name}{memo_badge}</td>'
            f'<td>{style}</td>'
            f'<td>{odds:.1f}</td>'
            f'<td>{prob:.1f}%</td>'
            f'<td>{fprob:.1f}%</td>'
            f'<td><b>{ev:.2f}</b>{ev_em}</td>'
            f'<td>{prev_s}</td>'
            f'<td>{ana}</td>'
            f'</tr>\n'
        )
        # メモ内容を収集
        if has_memo:
            latest = sorted(all_memos[name], key=lambda x: x["日付"], reverse=True)[0]
            count  = len(all_memos[name])
            tag    = latest.get("タグ", "")
            date_  = latest.get("日付", "")
            memo_t = latest.get("メモ", "")
            count_s = f"（全{count}件）" if count > 1 else ""
            memo_html_items.append(
                f'<div style="padding:3px 8px;font-size:12px">'
                f'<b>{name}</b>（{mark.strip() or "印なし"}）{count_s} '
                f'<span style="color:#9b59b6">{tag}</span> '
                f'<span style="color:#888">{date_}</span>'
                + (f' — {memo_t}' if memo_t else '')
                + '</div>'
            )

    color = "#c0392b" if "鉄板" in confidence_text else "#2471a3" if "波乱" in confidence_text else "#117a65"

    # SHAP推し理由
    shap_html = ""
    if topics:
        for t in topics:
            if "AIの推し理由" in t:
                shap_html = f'<div style="padding:4px 12px;font-size:12px;color:#2471a3">🔍 {t.replace(chr(10),"　")}</div>'
                break

    # 馬券メモセクション
    memo_section_html = ""
    if memo_html_items:
        memo_section_html = (
            '<div style="margin:0;padding:6px 12px;background:#f5f0ff;'
            'border-top:1px solid #ddd;font-size:12px">'
            '<span style="color:#9b59b6;font-weight:bold">📝 馬券メモ</span>'
            + "".join(memo_html_items)
            + "</div>"
        )

    # Geminiコメント（11Rのみ）
    gemini_html = _gemini_html_section(gemini_data) if gemini_data else ""

    return f"""
<section style="margin:16px 0;border:1px solid #ddd;border-radius:8px;overflow:hidden">
  <div style="background:{color};color:white;padding:8px 12px;font-weight:bold">
    {race['place']} {race['num']}R　{race['title']}　{time_str}発走
  </div>
  <table style="width:100%;border-collapse:collapse;font-size:13px">
    <tr style="background:#f5f5f5;font-weight:bold">
      <th>印</th><th>馬番</th><th style="text-align:left">馬名</th><th>脚質</th>
      <th>オッズ</th><th>勝率</th><th>複勝率</th><th>EV</th><th>前走</th><th></th>
    </tr>
    {rows_html}
  </table>
  <div style="padding:6px 12px;font-size:13px;color:#555">{confidence_text.replace('**','')}</div>
  {shap_html}
  {memo_section_html}
  <div style="padding:6px 12px 10px;font-size:12px;color:#333;white-space:pre-wrap">{gemini_html}</div>
</section>"""


def build_full_html(date_label: str, sections: list) -> str:
    body = "\n".join(sections)
    return f"""<!DOCTYPE html>
<html lang="ja"><head>
<meta charset="utf-8">
<title>keiba-ebye 予想 {date_label}</title>
<style>
  body {{ font-family: 'Hiragino Kaku Gothic Pro', Meiryo, sans-serif; max-width:960px; margin:auto; padding:16px; }}
  h1 {{ color:#2c3e50; border-bottom:3px solid #c0392b; padding-bottom:8px; }}
  td,th {{ padding:5px 8px; border-bottom:1px solid #eee; text-align:center; }}
</style>
</head><body>
<h1>🐴 keiba-ebye AI予想　{date_label}</h1>
<p style="color:#888;font-size:13px">⚠️ 馬券の購入は自己責任でお願いします。オッズは8時時点の参考値です。</p>
<p style="font-size:12px;color:#555">
  EV=AI勝率×オッズ（✅=1.0以上・⭐=1.5以上・🔥=2.0以上）　🎯=穴馬マーク<br>
  印なし馬も含む全頭表示。EV1.5以上の行はピンク背景、1.0以上は黄背景。
</p>
{body}
<hr><p style="color:#aaa;font-size:12px">keiba-ebye 自動生成 | EV=AI勝率×オッズ（1.0超が購入検討ライン）</p>
</body></html>"""


# ─────────────────────────────────────────────────────────────
# Discord への直接投稿（ファイル添付）
# ─────────────────────────────────────────────────────────────

def post_files_to_discord(webhook_url: str, summary_msg: str,
                           txt_content: str, html_content: str,
                           date_label: str) -> bool:
    """ファイルを Discord Webhook に直接 POST する（キュー経由ではない）"""
    try:
        files = {
            "files[0]": (
                f"keiba_{date_label.replace('/','')}.txt",
                txt_content.encode("utf-8"),
                "text/plain; charset=utf-8",
            ),
            "files[1]": (
                f"keiba_{date_label.replace('/','')}.html",
                html_content.encode("utf-8"),
                "text/html; charset=utf-8",
            ),
        }
        payload = {
            "payload_json": json.dumps({"content": summary_msg}, ensure_ascii=False)
        }
        resp = requests.post(webhook_url, data=payload, files=files, timeout=30)
        if resp.status_code in (200, 204):
            logger.info(f"Discord 投稿成功 HTTP {resp.status_code}")
            return True
        logger.warning(f"Discord 投稿失敗 HTTP {resp.status_code}: {resp.text[:200]}")
        return False
    except Exception as e:
        logger.error(f"Discord 投稿エラー: {e}")
        return False


def post_text_to_discord(webhook_url: str, content: str) -> bool:
    """テキストメッセージを Discord に直接送信"""
    try:
        resp = requests.post(webhook_url, json={"content": content[:1990]}, timeout=15)
        return resp.status_code in (200, 204)
    except Exception:
        return False


def _send_alert(text: str) -> bool:
    """朝刊が全滅/クラッシュしたとき Discord に警告を送る（サイレント障害の検知用）。"""
    if not DISCORD_WEBHOOK_URL:
        return False
    try:
        resp = requests.post(
            DISCORD_WEBHOOK_URL,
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


# ─────────────────────────────────────────────────────────────
# メイン処理
# ─────────────────────────────────────────────────────────────

def export_for_artifact(html: str, date_str8: str, races: int, edition: str = "morning", picks: dict = None, now=None):
    """朝刊・夕刊のHTMLを書き出す。ワークフローが公開ブランチへ置き、アーティファクト更新に使う。
    picks は朝の印（夕刊の答え合わせ用。ブランチは毎回まるごと置き換わるので夕刊でも書き直す）。"""
    os.makedirs(MORNING_OUT_DIR, exist_ok=True)
    with open(os.path.join(MORNING_OUT_DIR, "latest.html"), "w", encoding="utf-8") as f:
        f.write(html)
    meta = {"date": date_str8, "races": races, "edition": edition,
            "generated_at": (now or datetime.datetime.now(JST)).isoformat(timespec="seconds")}
    with open(os.path.join(MORNING_OUT_DIR, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False)
    with open(os.path.join(MORNING_OUT_DIR, "picks.json"), "w", encoding="utf-8") as f:
        json.dump(picks or {}, f, ensure_ascii=False)
    # 📝メモの自動集計用の結果の表（公開の結果だけ。build_race_flags.py が毎週作る・src/memo_ui.py）
    src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "memo_results.json")
    if os.path.exists(src):
        import shutil
        shutil.copyfile(src, os.path.join(MORNING_OUT_DIR, "results.json"))


def run(date_str: str = None, budget_min: float = 0, force: bool = False, no_post: bool = False):
    started = datetime.datetime.now(JST)
    now = started
    target_dt = datetime.datetime.strptime(date_str, "%Y%m%d").replace(tzinfo=JST) if date_str else now
    date_label = target_dt.strftime("%Y/%m/%d")
    date_str8  = target_dt.strftime("%Y%m%d")
    date_hf    = target_dt.strftime("%Y-%m-%d")

    logger.info(f"朝刊予想 対象日: {date_label}（時間予算 {budget_min or '無制限'} 分）")

    if not force:
        if MORNING_MARK in posted_races_get(date_hf):
            logger.info("本日の朝刊は投稿済み。終了。")
            return
        if now.date() == target_dt.date() and now.hour >= MORNING_LATEST_HOUR:
            logger.info(f"{MORNING_LATEST_HOUR}時を過ぎたため朝刊は投稿しません。")
            return

    from src.scraper import RACE_LIST
    races = get_todays_races(date_str8)
    for wait in (60, 120, 240):         # 一覧が読めないだけなら待って読み直す（朝刊が丸ごと抜けるのを防ぐ・v2026-12-23c）
        if races or RACE_LIST['ok']:
            break
        logger.warning(f"レース一覧が読めない。{wait}秒待って読み直します。")
        time.sleep(wait)
        races = get_todays_races(date_str8)
    if not races and not RACE_LIST['ok']:
        logger.error("レース一覧が読めないまま終了。")
        if not no_post:
            post_text_to_discord(DISCORD_WEBHOOK_URL, f"⚠️ **朝刊を作れませんでした** | {date_label}\nレース一覧が読めません（netkeiba の一時エラーの可能性）。もう一度 auto_morning を動かしてください。")
        raise SystemExit(1)
    if not races:
        # 2026-09-25: 祝日の月曜・火曜開催に対応するため毎日実行に変更した。
        # 無開催の平日に毎朝「開催がありません」を投稿すると通知がノイズになるので、
        # 土日（ほぼ必ず開催がある日）だけ一言出し、平日はログのみで静かに終了する。
        logger.info("本日の開催なし。終了。")
        if target_dt.weekday() in (5, 6) and not no_post:
            post_text_to_discord(
                DISCORD_WEBHOOK_URL,
                f"🐴 **keiba-ebye** {date_label} — 本日はJRAの開催がありません。"
            )
        return

    logger.info(f"{len(races)} レース取得。モデルロード中...")
    bundle = prepare_model_and_data(force_retrain=False)
    logger.info("モデルロード完了。推論開始...")

    # 馬券メモ読み込み（ローカルまたはGitHub）
    all_memos = load_horse_memos()
    logger.info(f"馬券メモ読み込み: {len(all_memos)}頭分")

    # 全レース推論
    results_list = []
    ok_count = 0
    venues = sorted(set(r["place"] for r in races))
    skipped_budget = 0
    _snap_rows = []  # 朝刊時点のオッズ記録（src/odds_log.py）

    for _ri, r in enumerate(races):
        # ── 時間予算チェック（Actionsのtimeoutで「無投稿」になるのを防ぐ）──────
        # 予算を超えたら残りの推論を諦め、ここまでの結果で朝刊を投稿する。
        if budget_min:
            elapsed = (datetime.datetime.now(JST) - started).total_seconds() / 60
            if elapsed >= budget_min:
                skipped_budget = len(races) - _ri
                logger.warning(
                    f"時間予算 {budget_min}分 を超過（経過 {elapsed:.1f}分）。"
                    f"残り {skipped_budget}R の推論を打ち切って投稿します。"
                )
                break
        logger.info(f"  推論: {r['place']} {r['num']}R ({r['id']})")
        try:
            res_df, topics_list, reco, pace_text, conf_text, track_type, _, distance, err = run_real_prediction(
                r["id"], date_hf, bundle,
                skip_live_scrape=False,
                ev_first=True, ev_threshold=1.5, min_win_prob=0.18,
            )
        except Exception as e:
            logger.warning(f"  推論失敗: {e}")
            continue
        if res_df is None:
            logger.warning(f"  推論結果なし: {r['id']}")
            continue

        # 11R のみ Gemini アナリストコメントを生成
        gemini_data = None
        if r["num"] == 11 and GEMINI_API_KEY:
            logger.info(f"  Gemini生成中: {r['place']} 11R")
            try:
                gemini_data = generate_two_analysts(
                    res_df, pace_text or "", conf_text or "",
                    topics_list or [], reco or "",
                )
            except Exception as ge:
                logger.warning(f"  Gemini生成失敗: {ge}")

        ritem = {
            "df":         res_df,
            "place":      r["place"],
            "num":        r["num"],
            "title":      r.get("title", ""),
            "time":       r["time"].strftime("%H:%M") if r.get("time") else "",
            "track":      track_type or "",
            "dist":       distance or "",
            "confidence": conf_text or "",
            "pace":       pace_text or "",
            "topics":     topics_list or [],
            "reco":       reco or "",
            "date":       date_hf,
            "rid":        str(r.get("id", "")),
        }
        if gemini_data:
            ritem["gemini_honmei"] = gemini_data.get("honmei", {})
            ritem["gemini_ana"]    = gemini_data.get("ana", {})
            ritem["gemini_model"]  = gemini_data.get("model", "")
        results_list.append(ritem)
        ok_count += 1
        try:
            _snap_rows.extend(snapshot_rows(res_df, r["id"], "morning", datetime.datetime.now(JST)))
        except Exception as _se:
            logger.warning(f"  オッズ記録用の行作成に失敗: {_se}")

    if ok_count == 0:
        logger.error("全レースで推論失敗。投稿スキップ。")
        _send_alert(
            f"⚠️ **朝刊0件** | {date_label}\n"
            f"開催 {len(races)}R を取得しましたが、全レースで推論に失敗しました。\n"
            f"モデルロード/スクレイプ/特徴量不整合の可能性。Actionsログを確認してください。"
        )
        return

    # src/reports.py のフォーマットで HTML / TXT 生成
    # WIN5 コーナー（表示専用・取れなければ無し）
    win5 = None
    try:
        from src.win5 import fetch_win5_info, build_win5, win5_txt
        win5 = build_win5(fetch_win5_info(date_str8), results_list)
        logger.info(f"WIN5: {'あり' if win5 else '無し/対象レース未取得'}")
    except Exception as _we:
        logger.warning(f"WIN5 コーナーの作成をスキップ: {_we}")
    # 馬場診断（先週までの偏り・表示用）と、夕刊の答え合わせに使う朝の印
    extra, _picks = {}, {}
    try:
        from src import evening, jra_ai, track_bias
        _picks = evening.picks(results_list, date_hf)
        _st, _ = jra_ai.load()
        if _st is not None:
            extra = evening.build(_st, track_bias.ensure(date_hf, _st, live=False), date_hf, results_list, {})
    except Exception as _ee:
        logger.warning(f"馬場診断の作成をスキップ: {_ee}")
    html_bytes = generate_pdf_report(results_list, ev_threshold=1.5, all_memos=all_memos, win5=win5, extra=extra)
    full_html  = html_bytes.decode("utf-8") if html_bytes else ""
    full_txt   = generate_txt_report(results_list, ev_threshold=1.5, all_memos=all_memos)
    if win5:
        full_txt = full_txt + "\n" + win5_txt(win5)

    # Discord サマリーメッセージ（ファイルと一緒に投稿）
    gemini_note = "🤖 11R Gemini AIコメント付き" if GEMINI_API_KEY else ""
    budget_note = (f"\n⏱️ 実行時間の上限に達したため {skipped_budget}R は未掲載です"
                   f"（発走前の直前予想でカバーされます）" if skipped_budget else "")
    summary = (
        f"🐴 **keiba-ebye AI朝刊予想** | {date_label}\n"
        f"開催: **{' / '.join(venues)}** 全**{ok_count}**レース{budget_note}\n"
        f"▼ 本日の全レース予想を .txt / .html で添付しました（全頭表示）\n"
        f"⭐=EV1.5以上  🔥=EV2.0以上  🎯=穴馬マーク  {gemini_note}\n"
        f"-# keiba-ebye 自動予想 / 馬券は自己責任でお願いします"
    )

    if no_post:
        # 朝刊を作り直してアーティファクト用のHTMLだけ置き直す（Discord には投稿しない・投稿済みの目印も触らない）
        if full_html:
            export_for_artifact(full_html, date_str8, ok_count, picks=_picks)
        logger.info(f"--no-post: Discord へは投稿せず HTML だけ作成 ({ok_count}レース分)")
        return
    ok = post_files_to_discord(DISCORD_WEBHOOK_URL, summary, full_txt, full_html, date_label)
    if full_html:
        export_for_artifact(full_html, date_str8, ok_count, picks=_picks)
    if ok:
        logger.info(f"Discord投稿完了 ({ok_count}レース分)")
        posted_races_mark(MORNING_MARK, date_hf)
        save_snapshot(_snap_rows, date_hf, "morning")
    else:
        # ファイル投稿失敗時はテキストのみ送信
        logger.warning("ファイル投稿失敗。テキストのみ送信します。")
        post_text_to_discord(DISCORD_WEBHOOK_URL, summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="朝刊 全レース予想 → Discord")
    parser.add_argument("--date", type=str, default=None, help="対象日 YYYYMMDD（省略時は本日）")
    parser.add_argument("--budget-min", type=float, default=0,
                        help="推論の時間予算（分）。超過したらそこまでの結果で投稿する。0=無制限")
    parser.add_argument("--force", action="store_true",
                        help="投稿済みでも実行する（日付を指定した手動実行用）")
    parser.add_argument("--no-post", action="store_true",
                        help="Discord に投稿せず朝刊HTMLだけ作り直す（morning-report ブランチ用）")
    args = parser.parse_args()
    try:
        run(args.date, args.budget_min, args.force, args.no_post)
    except Exception as e:
        # モデルロード/依存関係などでの異常終了も検知して通知（通知後 exit 1 でActionsは🔴）。
        logger.exception("朝刊実行が異常終了しました")
        try:
            _dt = datetime.datetime.now(JST).strftime("%Y/%m/%d")
        except Exception:
            _dt = "?"
        _send_alert(
            f"🔴 **朝刊クラッシュ** | {_dt}\n"
            f"`auto_morning.py` が例外で停止しました:\n"
            f"```{type(e).__name__}: {str(e)[:400]}```\n"
            f"Actionsログを確認してください。"
        )
        sys.exit(1)
