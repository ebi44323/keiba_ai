馬場の偏りの検証に使った計算（結果は docs/track_bias_2026-12-22.md・本番は src/track_bias.py）。
eve1→3→4→5→7 の順に前のファイルを読み込む。入力の `tab.pkl`（`src/jra_ai.py` の全特徴量の表）と `oos_all.pkl`（学習外の勝率）、`biasB.pkl` は置いていない。
eve5 が減らし方の比較（引数 pre / eve / am）、eve6 が過去走の偏りの補正（不採用）、eve7 が最終の係数と強さ別の集計。
