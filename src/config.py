"""
config.py - 共通定数・ユーティリティ関数の集約モジュール
============================================================
PLACE_DICT, VENUE_MAWARI, VENUE_CHIKEI, TRACK_CONDITION_MAP,
get_headers(), safe_sleep() を一元管理する。
各モジュールからはここを import すること（重複定義を防ぐ）。
"""

import datetime
import random
import time

PLACE_DICT = {
    '01': '札幌', '02': '函館', '03': '福島', '04': '新潟', '05': '東京',
    '06': '中山', '07': '中京', '08': '京都', '09': '阪神', '10': '小倉',
}

VENUE_MAWARI = {
    '札幌': '右回り', '函館': '右回り', '福島': '右回り', '新潟': '左回り', '東京': '左回り',
    '中山': '右回り', '中京': '左回り', '京都': '右回り', '阪神': '右回り', '小倉': '右回り',
}

VENUE_CHIKEI = {
    '札幌': '平坦', '函館': '平坦', '福島': '急坂', '新潟': '平坦', '東京': '急坂',
    '中山': '急坂', '中京': '急坂', '京都': '緩坂', '阪神': '急坂', '小倉': '平坦',
}

TRACK_CONDITION_MAP = {'良': 0, '稍重': 1, '重': 2, '不良': 3}
BABA_FULL = {'良': '良', '稍': '稍重', '稍重': '稍重', '重': '重', '不': '不良', '不良': '不良'}


def parse_baba_tenki(box, track_type: str = ''):
    """race.netkeiba の RaceData01（BeautifulSoup の要素）から (馬場, 天候) を読む。読めなければ None。

    2026-12-20: 出馬表・結果ページは「馬場:重」ではなく <span class="Item03"> 稍</span>（芝）/
    <span class="Item04"> 重</span>（ダート）と略記だけで書く。天候もアイコンの title（予報の「雨」など）だけ。
    旧書式（"馬場:重" "天候:晴" "芝 : 良"）も読む。"""
    import re
    if box is None:
        return None, None
    txt = re.sub(r'\s+', ' ', box.get_text(' '))
    baba = tenki = None
    key = 'ダート' if track_type == 'ダート' else '芝'
    for pat in (rf'{key}\s*[:：]\s*(良|稍重|重|不良)', r'馬場\s*[:：]\s*(良|稍重|重|不良|稍|不)'):
        m = re.search(pat, txt)
        if m:
            baba = BABA_FULL.get(m.group(1))
            break
    if baba is None:
        order = ('Item04', 'Item03') if track_type == 'ダート' else ('Item03', 'Item04')
        for cls in order:
            it = box.find('span', class_=cls)
            if it is not None:
                v = BABA_FULL.get(it.get_text(strip=True).replace('馬場:', '').replace('馬場', '').strip())
                if v:
                    baba = v
                    break
    m = re.search(r'天候\s*[:：]\s*(小雨|小雪|晴|曇|雨|雪)', txt)
    if m:
        tenki = m.group(1)
    else:
        ic = box.find('span', class_=re.compile(r'Icon_Weather'))
        if ic is not None:
            t = (ic.get('title') or ic.get('aria-label') or '').strip()
            if t in ('晴', '曇', '雨', '小雨', '雪', '小雪'):
                tenki = t
    return baba, tenki

_UA_LIST = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 Chrome/120.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 Version/17.2 Safari/605.1.15",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:121.0) Gecko/20100101 Firefox/121.0",
]


def get_headers():
    return {
        "User-Agent": random.choice(_UA_LIST),
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8",
        "Accept-Language": "ja,en-US;q=0.7,en;q=0.3",
        "Accept-Encoding": "gzip, deflate, br",
        "Connection": "keep-alive",
        "Referer": "https://www.netkeiba.com/",
        "Upgrade-Insecure-Requests": "1",
    }


def safe_sleep(base=1.5, jitter=1.0):
    time.sleep(base + random.uniform(0, jitter))


# ============================================================
# HTTP GET（リトライ＋指数バックオフ）
# ------------------------------------------------------------
# 2026-09-25 追加。netkeiba のスクレイプは一時的な 403/429/5xx や接続断で
# 簡単に失敗し、その結果「朝刊が0件」「振り返りが0件」といった全滅につながっていた
# （2026-04〜05 は実際に数週間データが止まった）。全スクレイプをこの関数に通して
# 短時間の失敗を吸収する。
#
# 挙動は requests.get のドロップイン置き換えになるようにしてある:
#   - 成功/リトライ不能なステータスは Response をそのまま返す
#   - 最後まで失敗したら最後の例外を送出する（＝従来どおり呼び出し側の except が拾う）
# 403 もリトライ対象にしているのは、get_headers() が毎回 UA を選び直すため
# 別の UA で通ることがあるから。
# ============================================================
# 400: netkeiba は同じページに 1割弱の割合で中身が空の 400 を返す（すぐ読み直すと通る・2026-12-23 実測）。
RETRY_STATUS = (400, 403, 429, 500, 502, 503, 504)


def http_get(url, headers=None, timeout=10, retries=2, backoff=1.6, **kwargs):
    """netkeiba 等への GET。一時エラーは指数バックオフで再試行する。

    retries: 追加の再試行回数（0なら1回だけ叩く）。
    """
    import requests  # 遅延 import（config を軽量に保つ）

    last_exc = None
    last_res = None
    for attempt in range(retries + 1):
        try:
            res = requests.get(url, headers=headers if headers is not None else get_headers(),
                               timeout=timeout, **kwargs)
            last_res = res
            if res.status_code not in RETRY_STATUS:
                return res
            last_exc = None
        except Exception as e:      # 接続断・タイムアウト・DNS など
            last_exc = e
        if attempt < retries:
            # 指数バックオフ＋ジッタ（同時実行のワークフローが同期しないように）
            time.sleep((backoff ** attempt) + random.uniform(0, 0.5))
    if last_res is not None:
        return last_res             # リトライ後も 403/5xx → 呼び出し側の判定に委ねる
    raise last_exc                  # 全試行が例外 → 従来どおり例外を投げる


def field_softmax_temperature(base_t, n_runners):
    """出走頭数に応じた softmax 温度（2026-08-16・小頭数の勝率膨張対策）。

    小頭数ほど softmax が一様化し、人気薄の勝率を実勢の10倍以上に膨らませていた
    （実データ: 本命勝率は ≤9頭で ~42% だが 15-18頭で ~31%。小頭数は分布が"尖る"べき）。
    そこで小頭数ほど温度を下げて softmax を尖らせ、本命を持ち上げ人気薄を圧縮する。
    ⚠️ 学習(core_model)と推論(inference)で必ず同一適用すること（キャリブレータ整合のため）。

    factor: N=6以下→0.75（25%シャープ化） / N=16以上→1.0（従来通り）の線形。
    """
    try:
        n = float(n_runners)
    except (TypeError, ValueError):
        return base_t
    factor = 0.75 + 0.25 * min(max((n - 6.0) / 10.0, 0.0), 1.0)
    return base_t * factor


# ── 事後温度補正（Phase 2a・2026-10-09）────────────────────────────────
# 本番OOS 324R（2026-08-30〜10-04）の診断で、◎の勝率が実勢の 0.58倍（市場比 0.69倍）と
# 過小評価だった。レース内で p^(1/T) 再正規化して分布を尖らせる。
# T* は 全データ/前半/後半 すべて 0.65 で一致（レースlogloss 1.5%改善・ECE 1.75→0.96pp）。
# 順位は変えない＝◎選定に影響しない・再学習不要（キャリブレータの後段に置く事後変換）。
# ⚠️ ◎のEV昇格と勝負/回避ラベルは「補正前の勝率」で判定する（inference.py の 勝率(補正前)）。
#    絶対閾値なので、補正後の勝率で判定すると勝負が 104→155R(48%) に急増するため。
#    ラベルの作り直しは Phase 2b で実ROIから行う。
# 1.0 にすると補正前と完全に同じ挙動に戻る（ロールバック用）。
POST_TEMPERATURE = 0.65


def apply_post_temperature(probs, t=None):
    """1レース分の勝率に p^(1/T) をかけて合計1に再正規化する（順位は不変）。"""
    import numpy as np
    t = POST_TEMPERATURE if t is None else float(t)
    p = np.clip(np.asarray(probs, dtype=float), 1e-9, None)
    if t == 1.0 or len(p) == 0:
        return p / p.sum() if len(p) else p
    q = p ** (1.0 / t)
    return q / q.sum()


# ── 勝率の付け方（2026-12-19・v2026-12-19e）─────────────────────────────
# 旧: softmax → 勝率キャリブレータ(Isotonic・段差を補間) → 事後温度0.65。
#     補正の曲線に平らな所と急な所があり、近いスコアの馬が同じ勝率に潰れた
#     （◎と2番手の差0.5pt未満が16.9%のレース・2026-12-19 中山8R は上位4頭が16.7%で並んだ）。
# 新: 補正前スコア(softmax)をそのまま温度で尖らせる。勝率 ∝ softmax^(1/0.18)。
#     4年分のウォークフォワード（10,237R・Tは前後半で別々に決めて反対側で評価: 0.174 / 0.187）:
#       1着の logloss 2.202 → 2.128（市場 1.905）／◎は全レース同じ／差0.5pt未満 16.9% → 5.3%／
#       ◎の予測と実際 今 14→21% … 29→36%（過小評価）→ 案 16→17% … 45→40%。
# 2段の形は残す: 補正前 = softmax^(POST_TEMPERATURE/WIN_SM_TEMPERATURE)、そこへ事後温度を掛けると ^(1/0.18)。
# None にすると旧方式（Isotonic）に戻る（ロールバック用・ラベルも旧規則に戻る）。
WIN_SM_TEMPERATURE = 0.18

# ラベル（補正前の勝率の尺度・4年分で引き直し 2026-12-19）。◎の 複勝回収 2024年まで / 2025年から:
#   💎鉄板 p1≥0.25 かつ p1/p2≥2.0 : 勝率 51/46% ・複回 89/87%
#   🔥勝負 p1≥0.25                : 勝率 43/39% ・複回 88/87%
#   🟡通常                         : 勝率 27/25% ・複回 83/82%
#   ⚠️回避 p1<0.13 か未出走混在    : 勝率 16/16% ・複回 75/77%
# 旧規則の「◎EV≥2.0 なら勝負」は外した（その◎は勝率 4/3%・複回 63/64%＝人気薄の◎を勝負にしていた）。
# 旧ラベルは 勝負 82% / 通常 83% / 回避 83% で分かれていなかった。
LABEL_KACHI_P1 = 0.25
LABEL_TEKKAN_RATIO = 2.0
LABEL_KAIHI_P1 = 0.13

# 新AI（src/jra_ai.py・2026-12-22〜）の勝率の尺度でのラベル。学習外 9,875R（2024〜2026）の◎:
#   💎鉄板 p1≥0.35 かつ p1/p2≥2.0 : 2,260R 勝率45% 3着内77% 複回 91/90%（前半/後半）
#   🔥勝負 p1≥0.35                :   958R 勝率36% 3着内73% 複回 90/87%
#   🟡通常                         : 5,431R 勝率26% 3着内58% 複回 85/85%
#   ⚠️回避 p1<0.20 か未出走混在    : 1,226R 勝率19% 3着内42% 複回 79/81%
LABEL_NEW_KACHI_P1 = 0.35
LABEL_NEW_KAIHI_P1 = 0.20


def sm_power_win(softmax_probs, t=None):
    """補正前の勝率: softmax^(POST_TEMPERATURE/t) を合計1に（順位は不変）。事後温度を掛けると softmax^(1/t)。"""
    import numpy as np
    t = WIN_SM_TEMPERATURE if t is None else float(t)
    p = np.clip(np.asarray(softmax_probs, dtype=float), 1e-12, None)
    lp = np.log(p) * (POST_TEMPERATURE / t)
    q = np.exp(lp - lp.max())
    return q / q.sum()


def race_label(p1, p2, top_ev=0.0, unraced=False, new_ai=False):
    """(ラベル, 鉄板, 勝負, 回避の混戦) を返す。p1/p2 は補正前の勝率の ◎ と2番手。

    inference.py と calibration_report.py の共通の規則。WIN_SM_TEMPERATURE が None なら旧規則。"""
    p1 = float(p1); p2 = float(p2)
    if new_ai:
        kachi = p1 >= LABEL_NEW_KACHI_P1
        tekkan = kachi and p1 >= LABEL_TEKKAN_RATIO * max(p2, 1e-9)
        haran = p1 < LABEL_NEW_KAIHI_P1
    elif WIN_SM_TEMPERATURE:
        tekkan = p1 >= LABEL_KACHI_P1 and p1 >= LABEL_TEKKAN_RATIO * max(p2, 1e-9)
        kachi = p1 >= LABEL_KACHI_P1
        haran = p1 < LABEL_KAIHI_P1
    else:   # 旧規則（2026-08-29）
        diff = p1 - p2
        tekkan = p1 >= 0.20 and diff >= 0.05
        kachi = (tekkan or (p1 >= 0.18 and diff >= 0.03)
                 or (p1 >= 0.15 and p1 >= 1.35 * p2) or float(top_ev) >= 2.0)
        haran = diff <= 0.02 and p1 < 0.14
    label = '勝負' if kachi else ('回避' if (unraced or haran) else '通常')
    return label, bool(tekkan), bool(kachi), bool(haran)


def smooth_isotonic_predict(calibrator, x):
    """IsotonicRegression の段差を補間して滑らかにした予測（2026-10-10）。

    Isotonic は階段関数なので、近いスコアの馬が同じ勝率に潰れる（◎と2番手が同値になり、
    ◎は 1e-9 のタイブレークで決まるだけ・勝率差=0 でラベルも拮抗に寄る）。
    各段の「中心のx」と「段の値y」を結んだ折れ線で補間する（段の平均はほぼ保たれる）。
      - 最下段より下: 原点へ比例で下げる（y0 × x/x0）
      - 最上段より上: 最後の区間の傾きで延長（傾きの上限は原点比例 y/x・値の上限なし）
    単調非減少を保つので順位は変わらない。fit 済み属性が無ければ従来の predict を返す。
    """
    import numpy as np
    x = np.asarray(x, dtype=float)
    try:
        xt = np.asarray(calibrator.X_thresholds_, dtype=float)
        yt = np.asarray(calibrator.y_thresholds_, dtype=float)
    except AttributeError:
        return calibrator.predict(x)
    if len(xt) < 2:
        return calibrator.predict(x)
    uy, inv = np.unique(yt, return_inverse=True)
    cx = np.array([xt[inv == k].mean() for k in range(len(uy))])
    if len(cx) < 2:
        return calibrator.predict(x)
    out = np.interp(x, cx, uy)
    lo = x < cx[0]
    if lo.any() and cx[0] > 0:
        out[lo] = uy[0] * np.clip(x[lo], 0, None) / cx[0]
    hi = x > cx[-1]
    if hi.any():
        # 最後の区間の傾きで延長。ただし最上段はサンプルが少なく急になりがちなので、
        # 原点比例の傾き(y/x)を上限にする。上限値(0.95等)で切ると強い馬同士が同値に戻るため切らない
        # （呼び出し側はレース内で合計1に正規化するので、ここは相対的な重みとして使われる）。
        slope = (uy[-1] - uy[-2]) / max(cx[-1] - cx[-2], 1e-12)
        slope = min(slope, uy[-1] / max(cx[-1], 1e-12))
        out[hi] = uy[-1] + slope * (x[hi] - cx[-1])
    return out


# ── 振り返りの対象日 ──────────────────────────────────────────────
# GitHub の cron は数時間遅れて動くことがあり、18:00 の予定が翌 0〜4 時に回ると
# 「実行時刻の当日」が翌日になって、本来の開催日の振り返りが丸ごと抜けていた
# （2026-11-01 / 11-07 で発生）。そこで「いつ動いたか」ではなく
# 「履歴にまだ無い開催日はどれか」で対象を決める。何度動いても同じ日は重複しない。
REVIEW_CUTOFF_HOUR = 18   # この時刻（JST）より前は当日を対象にしない（結果が未確定）
REVIEW_LOOKBACK_DAYS = 35
REVIEW_MAX_CATCHUP = 4    # 1回の実行で処理する上限（Discord の連投とジョブ時間を抑える）


def pending_review_dates(now, have, has_races,
                         days=REVIEW_LOOKBACK_DAYS, cap=REVIEW_MAX_CATCHUP, today=None):
    """振り返りが必要な日付（datetime.date）を古い順で返す。

    now: JST の現在時刻 / have: 履歴に記録済みの date 集合 /
    has_races: date を受け取り開催があれば True を返す関数。
    today: 今日を対象に入れるか（auto_review.py が最終レースの結果を見て決める。None なら時刻だけで決める）。
    件数が cap を超えるときは新しい日を優先する。
    """
    start = 0 if (now.hour >= REVIEW_CUTOFF_HOUR if today is None else today) else 1
    found = []
    for i in range(start, days):
        d = now.date() - datetime.timedelta(days=i)
        if d in have or not has_races(d):
            continue
        found.append(d)
        if len(found) >= cap:
            break
    return sorted(found)


# ── 穴馬の定義（2026-12-18 改定） ─────────────────────────────────────────
# 旧: AI6位以下 かつ EV1.5以上 → 本番984Rで複勝回収63%（人気薄を無差別に買う66%より悪い）。
#     選ばれた馬の45%が単勝100倍超（AI勝率1.5%でも100倍なら EV1.5 を超えるため）。
# 新: 6番人気以下 かつ AI上位5頭。過去分に当てはめると複勝回収 約92%（AI9位以下の人気薄は56%）。
#     追込（複勝回収46〜58%）と連闘〜中1週（同47〜50%）は外し、逃げ・先行を先に並べる。
#     根拠は anaba_report.py（Actions「穴馬の的中傾向レポート」）。
ANA_MIN_NINKI = 6      # この人気以下（数字が大きい＝人気薄）
ANA_AI_TOP = 5         # AI順位がこの頭数以内
ANA_MIN_REST_DAYS = 14 # 休養日数がこれ未満（連闘〜中1週・13日以内）は外す


def ana_mask(res_df):
    """res_df（AI順＝行の並びが勝率順）から新定義の穴馬を True にした bool Series を返す。

    人気は単勝オッズの順位。オッズが取れていない馬（`オッズ取得` が False）は穴馬にしない。
    脚質・休養日数が不明な馬は外さない（判定材料が無いだけなので）。
    """
    import numpy as np
    import pandas as pd
    n = len(res_df)
    if n == 0 or '単勝オッズ' not in res_df.columns:
        return pd.Series(False, index=res_df.index)
    odds = pd.to_numeric(res_df['単勝オッズ'], errors='coerce')
    ninki = odds.rank(method='min')
    m = (ninki >= ANA_MIN_NINKI) & pd.Series(np.arange(n) < ANA_AI_TOP, index=res_df.index)
    if 'オッズ取得' in res_df.columns:
        m &= res_df['オッズ取得'].fillna(False).astype(bool)
    if '脚質カテゴリ' in res_df.columns:
        m &= res_df['脚質カテゴリ'].astype(str) != '追込'
    if '休養日数' in res_df.columns:
        rest = pd.to_numeric(res_df['休養日数'], errors='coerce')
        m &= ~(rest < ANA_MIN_REST_DAYS)
    return m.fillna(False)


def ana_order(res_df, mask=None):
    """穴馬を「逃げ・先行 → それ以外」、同じ中では AI順 に並べた res_df の部分集合を返す。"""
    if mask is None:
        mask = ana_mask(res_df)
    sub = res_df[mask]
    if sub.empty or '脚質カテゴリ' not in sub.columns:
        return sub
    front = sub['脚質カテゴリ'].astype(str).isin(['逃げ', '先行'])
    import pandas as pd
    return pd.concat([sub[front], sub[~front]])


# ── 障害レースの判定（2026-12-19）───────────────────────────────────────
# 学習データの障害 615R のうち 255R が、旧パーサーで「芝」「ダート」と入っていた（2022〜2026/02）。
# 名前の印（障害・ジャンプ・JS・J・G・HJ・SJ・末尾の J）と距離 2700m 以上で拾う。
# 距離の条件が無いと WASJ（ワールドオールスタージョッキーズ）・ヤングJS（平地）を拾ってしまう。
# 障害の最短は 2750m、平地で 2700m 以上は菊花賞・天皇賞(春) などだが名前に印が無い。
JUMP_NAME_RE = r'障害|ジャンプ|ハードル|J・?G|ＪＧ|JS|ＪＳ|HJ|SJ|J$|Ｊ$|J\('


def is_jump_race(track, name, dist) -> bool:
    import re as _re
    if str(track) == '障害':
        return True
    try:
        d = float(dist)
    except (TypeError, ValueError):
        return False
    return d >= 2700 and bool(_re.search(JUMP_NAME_RE, str(name or '')))
