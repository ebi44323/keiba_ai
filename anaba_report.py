"""的中した穴馬の共通点を探す（測定専用・推論もモデルも変えない）。

HF Hub の ai_race_history.csv（本番の振り返り明細・1頭1行）を読み、
「穴馬」の定義ごとに 的中した馬 と 外れた馬 を比べて、どの条件で当たっているかを出す。
学習データ zip とレースID×馬番で突き合わせ、前走・間隔・乗り替わり等も見る
（zip にあるのはそのレースまでの行のみ。zip が古い期間は突き合わせ率が下がる）。

使い方: python anaba_report.py [--csv ローカルのCSV]   （無ければ HF Hub から取得）
"""
import os
import sys
import zipfile

import numpy as np
import pandas as pd

MIN_N = 15          # 表に出す最小件数（これ未満はノイズなので出さない）
OUT = []


def p(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    OUT.append(s)


def load_history():
    if "--csv" in sys.argv:
        return pd.read_csv(sys.argv[sys.argv.index("--csv") + 1])
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(os.environ["HF_REPO_ID"], "ai_race_history.csv",
                           repo_type="dataset", token=os.environ.get("HF_TOKEN"))
    return pd.read_csv(path)


def load_learning():
    z = zipfile.ZipFile("learning_data_perfect_tier.zip")
    cols = ["レースID", "馬番", "馬ID", "性齢", "斤量", "馬体重増減", "出走間隔", "前走着順",
            "前走距離", "距離", "乗り替わりフラグ", "前走芝ダート", "芝/ダート", "騎手", "父系",
            "前走着順パーセント", "前走大敗フラグ", "直近3走平均着順", "馬場"]
    df = pd.read_csv(z.open(z.namelist()[0]), usecols=lambda c: c in cols, low_memory=False)
    df["レースID"] = df["レースID"].astype(str)
    df["馬番"] = pd.to_numeric(df["馬番"], errors="coerce")
    return df


def summarize(g):
    n = len(g)
    if n == 0:
        return None
    return {
        "件数": n,
        "勝率": g["1着"].mean() * 100,
        "複勝率": g["複勝内"].mean() * 100,
        "単回収": g["単勝払戻"].sum() / n,      # 100円あたりの払戻 = 回収率%
        "複回収": g["複勝払戻"].sum() / n,
    }


def table(df, by, title):
    rows = []
    for k, g in df.groupby(by, observed=True, dropna=False):
        s = summarize(g)
        if s and s["件数"] >= MIN_N:
            rows.append({by: k, **s})
    if not rows:
        return
    t = pd.DataFrame(rows).sort_values("複回収", ascending=False)
    p(f"\n  ◇ {title}")
    for _, r in t.iterrows():
        p(f"    {str(r[by]):<14} {int(r['件数']):>5}頭  勝率{r['勝率']:5.1f}%  複勝率{r['複勝率']:5.1f}%"
          f"  単回収{r['単回収']:6.1f}%  複回収{r['複回収']:6.1f}%")


def compare_numeric(df, cols):
    """的中(複勝内) vs 不的中の平均差。差の大きい順。"""
    hit, miss = df[df["複勝内"] == 1], df[df["複勝内"] == 0]
    rows = []
    for c in cols:
        if c not in df.columns:
            continue
        a, b = pd.to_numeric(hit[c], errors="coerce"), pd.to_numeric(miss[c], errors="coerce")
        if a.notna().sum() < 10 or b.notna().sum() < 10:
            continue
        sd = pd.to_numeric(df[c], errors="coerce").std()
        if not sd or np.isnan(sd):
            continue
        rows.append((c, a.mean(), b.mean(), (a.mean() - b.mean()) / sd, a.notna().sum()))
    rows.sort(key=lambda x: -abs(x[3]))
    p("\n  ◇ 的中（3着内）と不的中の平均の差（効果量 = 差 ÷ 標準偏差。|0.2|以上が目安）")
    for c, ma, mb, d, n in rows:
        p(f"    {c:<16} 的中 {ma:8.3f}  不的中 {mb:8.3f}  効果量 {d:+.2f}  (的中n={n})")


def section(df, name):
    s = summarize(df)
    if not s:
        p(f"\n■ {name}: 0頭")
        return
    p(f"\n{'=' * 70}\n■ {name}: {s['件数']}頭  勝率{s['勝率']:.1f}%  複勝率{s['複勝率']:.1f}%"
      f"  単回収{s['単回収']:.1f}%  複回収{s['複回収']:.1f}%")
    hit = df[df["複勝内"] == 1]
    p(f"  的中（3着内）{len(hit)}頭 / うち1着 {int(df['1着'].sum())}頭")
    compare_numeric(df, ["AI順位", "AI勝率", "複勝率", "EV", "複勝EV", "エッジ", "市場勝率",
                         "単勝オッズ", "人気", "頭数", "距離", "AIスコア(較正前)",
                         "出走間隔", "前走着順", "前走着順パーセント", "直近3走平均着順",
                         "馬体重増減", "斤量", "年齢", "距離差", "乗り替わりフラグ"])
    for col, title in [("オッズ帯", "単勝オッズ帯"), ("AI順位帯", "AI順位"), ("脚質", "脚質"),
                       ("枠帯", "枠"), ("頭数帯", "頭数"), ("芝ダ", "芝ダ"), ("距離帯", "距離"),
                       ("クラス", "クラス"), ("競馬場", "競馬場"), ("判定", "レース判定"),
                       ("エッジ帯", "AI勝率−市場勝率"), ("間隔帯", "前走からの間隔"),
                       ("前走着順帯", "前走着順"), ("乗り替わり", "乗り替わり"),
                       ("距離変更", "距離変更"), ("芝ダ替わり", "芝ダ替わり"), ("父系", "父系"),
                       ("年齢", "年齢")]:
        if col in df.columns:
            table(df, col, title)


def main():
    h = load_history()
    p(f"ai_race_history.csv: {len(h)}行 / {h['レースID'].nunique()}R / "
      f"{h['日付'].min()} 〜 {h['日付'].max()}")
    h["レースID"] = h["レースID"].astype(str)
    h["馬番"] = pd.to_numeric(h["馬番"], errors="coerce")
    for c in ["単勝払戻", "複勝払戻", "1着", "複勝内", "AI順位", "人気", "EV", "単勝オッズ", "頭数",
              "枠番", "エッジ", "距離"]:
        if c in h.columns:
            h[c] = pd.to_numeric(h[c], errors="coerce").fillna(0)
    # 古い行には払戻が無い（09-25 以降のみ）。オッズから単勝払戻を復元できる。複勝は復元不能。
    has_pay = h.groupby("レースID")["複勝払戻"].transform("sum") > 0
    h.loc[(h["単勝払戻"] == 0) & (h["1着"] == 1), "単勝払戻"] = h["単勝オッズ"] * 100
    p(f"複勝払戻あり: {int(has_pay.sum())}行（それ以前の行は複回収の計算から除外）")
    h = h[has_pay].copy()

    try:
        L = load_learning()
        h = h.merge(L, on=["レースID", "馬番"], how="left", suffixes=("", "_L"))
        p(f"学習データと突き合わせ: {h['馬ID'].notna().mean() * 100:.1f}%"
          f"（zip の最終日より後のレースは突き合わせ不可）")
        h["年齢"] = pd.to_numeric(h["性齢"].astype(str).str.extract(r"(\d+)")[0], errors="coerce")
        h["距離差"] = pd.to_numeric(h["距離"], errors="coerce") - pd.to_numeric(h["前走距離"], errors="coerce")
        h["乗り替わり"] = h["乗り替わりフラグ"].map({1: "乗り替わり", 0: "継続", 1.0: "乗り替わり", 0.0: "継続"})
        h["距離変更"] = pd.cut(h["距離差"], [-9999, -201, -1, 0, 200, 9999],
                           labels=["短縮201m+", "短縮", "同距離", "延長", "延長201m+"])
        h["芝ダ替わり"] = np.where(h["前走芝ダート"].isna(), None,
                                np.where(h["前走芝ダート"] == h["芝/ダート"], "同じ", "替わり"))
        h["間隔帯"] = pd.cut(pd.to_numeric(h["出走間隔"], errors="coerce"),
                          [-1, 13, 27, 55, 111, 9999],
                          labels=["連闘〜中1週", "中2〜3週", "中4〜7週", "中8〜15週", "16週以上"])
        h["前走着順帯"] = pd.cut(pd.to_numeric(h["前走着順"], errors="coerce"),
                            [0, 1, 3, 5, 9, 99], labels=["1着", "2-3着", "4-5着", "6-9着", "10着以下"])
    except Exception as e:
        p(f"学習データとの突き合わせに失敗（スキップ）: {e}")

    h["オッズ帯"] = pd.cut(h["単勝オッズ"], [0, 9.9, 19.9, 49.9, 99.9, 9999],
                       labels=["〜9.9", "10〜19.9", "20〜49.9", "50〜99.9", "100〜"])
    h["AI順位帯"] = pd.cut(h["AI順位"], [0, 1, 3, 5, 8, 99], labels=["1位", "2-3位", "4-5位", "6-8位", "9位〜"])
    h["枠帯"] = pd.cut(h["枠番"], [0, 2, 4, 6, 8], labels=["1-2枠", "3-4枠", "5-6枠", "7-8枠"])
    h["頭数帯"] = pd.cut(h["頭数"], [0, 9, 13, 15, 18], labels=["〜9頭", "10-13頭", "14-15頭", "16頭〜"])
    h["距離帯"] = pd.cut(h["距離"], [0, 1400, 1800, 2200, 9999], labels=["〜1400", "1500-1800", "1900-2200", "2300〜"])
    if "エッジ" in h.columns:
        h["エッジ帯"] = pd.cut(h["エッジ"], [-9, -0.02, 0, 0.02, 0.05, 9],
                           labels=["〜-2pt", "-2〜0pt", "0〜+2pt", "+2〜5pt", "+5pt〜"])

    # ── 穴馬の定義（アプリと同じものを中心に） ──
    ana_app = h[(h["AI順位"] >= 6) & (h["EV"] >= 1.5)]                  # アプリの「穴馬」
    choko = h[(h["AI順位"] <= 5) & (h["EV"] >= 1.5) & (h["人気"] >= 5)]  # 超狙い馬のうち5番人気以下
    markD = h[h["穴馬マーク"].astype(str).str.contains("🎯", na=False)]   # モデルDの🎯
    pop6 = h[h["人気"] >= 6]                                               # 6番人気以下すべて
    # 2026-12-18 からのアプリの穴馬（src/config.py: ana_mask）。休養日数は履歴に無いので追込除外まで
    ana_new = h[(h["人気"] >= 6) & (h["AI順位"] <= 5) & (h["脚質"].astype(str) != "追込")]

    section(ana_new, "新しい穴馬（6番人気以下 かつ AI上位5頭・追込除く）※2026-12-18〜のアプリの定義")
    section(ana_app, "旧・アプリの穴馬（AI6位以下 かつ EV1.5以上）※2026-12-18 まで")
    section(choko, "超狙い馬のうち5番人気以下（AI上位5頭 かつ EV1.5以上）")
    section(markD, "モデルDの🎯穴馬マーク")
    section(pop6, "6番人気以下の全馬（AIの印に関係なく。穴が来る条件の基準線）")

    # ── 人気薄の中で AI の評価が効いているか（予想改善の材料） ──
    p(f"\n{'=' * 70}\n■ 6番人気以下で、AIの順位ごとの成績（AIが人気薄を正しく拾えているか）")
    table(pop6, "AI順位帯", "6番人気以下 × AI順位")

    if "--out" in sys.argv:
        with open(sys.argv[sys.argv.index("--out") + 1], "w") as f:
            f.write("\n".join(OUT))


if __name__ == "__main__":
    main()
