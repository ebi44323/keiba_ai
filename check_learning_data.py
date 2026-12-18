"""
学習データの点検（壊れたデータで学習・予想しないための見張り番）

2026-12-18 に、netkeiba のページ変更で次のものが「何か月も」黙って壊れていたのが分かった。
  - 2026/03〜 の全レースが 馬場=良・天候=晴（正規表現が新書式を読めずに既定値になっていた）
  - 2026/04〜 のレース名・上りが 100% 空
  - 2022〜2026/02 の外回り・障害 約1,800R の芝ダ・距離が空
  - 読めないコースが黙って「障害1600m」になっていた
どれもジョブは緑のまま。値の「中身」を誰も見ていなかったのが原因。
このスクリプトは月ごとに中身の分布を見て、ありえない形になっていたら赤で落とす。

使い方:
  python check_learning_data.py                 # 直近6か月を点検
  python check_learning_data.py --months 0      # 全期間
  python check_learning_data.py --fresh 14      # 最終日が14日より古ければ失敗（週次更新用）
  python check_learning_data.py --alert         # 失敗を Discord にも送る（DISCORD_WEBHOOK_URL）
終了コード: 問題なし 0 / 失敗あり 1
"""
import argparse
import datetime
import os
import sys
import zipfile

import pandas as pd

from src.utils import classify_race_class

ZIP_FILE = 'learning_data_perfect_tier.zip'
CSV_FILE = 'learning_data_perfect_tier.csv'
MIN_RACES = 40   # これより少ない月は分布の判定をしない（開催の少ない月の誤検知よけ）


def load():
    if os.path.exists(ZIP_FILE):
        z = zipfile.ZipFile(ZIP_FILE)
        name = [n for n in z.namelist() if n.endswith('.csv')][0]
        return pd.read_csv(z.open(name), dtype=str, low_memory=False)
    return pd.read_csv(CSV_FILE, dtype=str, low_memory=False)


def check(df, months=6, fresh=None):
    errors, warns, lines = [], [], []
    df = df.copy()
    df['_日付'] = pd.to_datetime(df['日付'], errors='coerce')
    df['_月'] = df['_日付'].dt.strftime('%Y/%m')
    num = lambda c: pd.to_numeric(df[c], errors='coerce')
    df['_距離'] = num('距離')
    df['_上り'] = num('上り')
    df['_着順'] = num('着順')
    df['_単勝'] = num('単勝')

    # ── 全体 ─────────────────────────────────────────
    dup = df.duplicated(['レースID', '馬ID']).sum()
    if dup:
        errors.append(f'(レースID, 馬ID) の重複 {dup}行')
    last = df['_日付'].max()
    lines.append(f'行数 {len(df):,} / レース {df["レースID"].nunique():,} / 最終日 {last:%Y/%m/%d}')
    if fresh is not None:
        age = (pd.Timestamp(datetime.date.today()) - last).days
        if age > fresh:
            errors.append(f'最終日が {age}日前（{last:%Y/%m/%d}）。データ更新が止まっている')

    # 1開催日・1場のレース数（通常12R）。少なければ取りこぼしの疑い（雪などの中止もある）
    _kai = df.drop_duplicates('レースID').assign(_k=lambda x: x['レースID'].astype(str).str[:10])
    _cnt = _kai.groupby('_k').agg(日付=('日付', 'first'), 場=('競馬場', 'first'), R=('レースID', 'count'))
    _short = _cnt[_cnt['R'] < 10]
    if months:
        _short = _short[pd.to_datetime(_short['日付'], errors='coerce')
                        >= df['_日付'].max() - pd.DateOffset(months=months)]
    for _, r in _short.iterrows():
        warns.append(f'{r["日付"]} {r["場"]}: {r["R"]}Rしかない（取りこぼし・中止の疑い）')

    mlist = sorted(df['_月'].dropna().unique())
    if months:
        mlist = mlist[-months:]

    lines.append('')
    lines.append(f'{"月":8s} {"R":>4s} {"良%":>5s} {"晴%":>5s} {"名空%":>5s} {"コ空%":>5s} {"上空%":>5s} '
                 f'{"上中央":>5s} {"OP扱%":>5s} {"ペ空%":>5s} {"父不明%":>6s} {"単空%":>5s}')
    for m in mlist:
        g = df[df['_月'] == m]
        races = g.drop_duplicates('レースID')
        nr = len(races)
        ttype = races['芝/ダート'].astype(str).str.strip()
        bad_course = ((~ttype.isin(['芝', 'ダート', '障害'])) | races['_距離'].isna()).mean()
        bad_jump = ((ttype == '障害') & (races['_距離'] < 2500)).sum()
        baba = races['馬場'].value_counts(normalize=True)
        tenki = races['天候'].value_counts(normalize=True)
        ryo = baba.get('良', 0.0)
        hare = tenki.get('晴', 0.0)
        name_na = races['レース名'].isna().mean() if 'レース名' in races else 1.0
        cls = races['レース名'].map(classify_race_class) if 'レース名' in races else pd.Series(dtype=int)
        op_share = (cls == 5).mean() if len(cls) else 1.0
        finished = g[g['_着順'].notna()]
        agari_na = finished['_上り'].isna().mean() if len(finished) else 0.0
        agari_med = finished['_上り'].median()
        pace_na = pd.to_numeric(races.get('前半ペース値'), errors='coerce').isna().mean()
        sire_unk = (g['父'].isin(['不明', '']) | g['父'].isna()).mean() if '父' in g else 1.0
        odds_na = g['_単勝'].isna().mean()
        lines.append(f'{m:8s} {nr:4d} {ryo*100:5.0f} {hare*100:5.0f} {name_na*100:5.1f} {bad_course*100:5.1f} '
                     f'{agari_na*100:5.1f} {agari_med:5.1f} {op_share*100:5.0f} {pace_na*100:5.1f} '
                     f'{sire_unk*100:6.1f} {odds_na*100:5.1f}')

        if bad_jump:
            errors.append(f'{m}: 障害なのに距離2500m未満が {bad_jump}R（コースの読み違い）')
        if bad_course > 0.005:
            errors.append(f'{m}: 芝ダ・距離が読めていないレース {bad_course*100:.1f}%')
        if nr < MIN_RACES:
            continue
        # 読み取りが壊れたとき（2026/03〜）は馬場=良・天候=晴 が両方100%になった。
        # 乾いた月は良が100%近くになりうる（2024/12 は実際に全レース良）ので、両方そろったときだけ失敗。
        baba_skew = baba.max() > 0.97 or len(baba) < 2
        tenki_skew = tenki.max() > 0.97 or len(tenki) < 2
        if baba_skew and tenki_skew:
            errors.append(f'{m}: 馬場「{baba.idxmax()}」{baba.max()*100:.0f}%・天候「{tenki.idxmax()}」'
                          f'{tenki.max()*100:.0f}% と両方偏っている（読み取り失敗の疑い）')
        elif baba_skew:
            warns.append(f'{m}: 馬場が「{baba.idxmax()}」に {baba.max()*100:.0f}%（乾いた月なら正常）')
        elif tenki_skew:
            warns.append(f'{m}: 天候が「{tenki.idxmax()}」に {tenki.max()*100:.0f}%')
        if name_na > 0.02:
            errors.append(f'{m}: レース名が {name_na*100:.0f}% 空')
        if op_share > 0.30:
            errors.append(f'{m}: クラス「オープン扱い(5)」が {op_share*100:.0f}%（レース名からクラスが読めていない）')
        if agari_na > 0.05:
            errors.append(f'{m}: 上りが {agari_na*100:.0f}% 空')
        elif not (33.0 <= agari_med <= 40.0):
            errors.append(f'{m}: 上りの中央値 {agari_med:.1f} がありえない値（別の列を読んでいる疑い）')
        if pace_na > 0.10:
            errors.append(f'{m}: ラップ（前半ペース値）が {pace_na*100:.0f}% 空')
        if odds_na > 0.03:
            errors.append(f'{m}: 単勝オッズが {odds_na*100:.0f}% 空')
        if sire_unk > 0.15:
            warns.append(f'{m}: 父が「不明」の馬が {sire_unk*100:.0f}%（血統取得が止まっている疑い）')
    return errors, warns, lines


def send_alert(text):
    url = os.environ.get('DISCORD_WEBHOOK_URL', '')
    if not url:
        return
    try:
        import requests
        requests.post(url, json={'content': text[:1990]}, timeout=15)
    except Exception as e:
        print(f'Discord 送信失敗: {e}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--months', type=int, default=6, help='直近何か月を点検するか（0=全期間）')
    ap.add_argument('--fresh', type=int, default=None, help='最終日が何日より古ければ失敗にするか')
    ap.add_argument('--alert', action='store_true', help='失敗を Discord にも送る')
    a = ap.parse_args()

    errors, warns, lines = check(load(), a.months, a.fresh)
    print('\n'.join(lines))
    print()
    for w in warns:
        print(f'⚠️  {w}')
    for e in errors:
        print(f'❌ {e}')
    if not errors:
        print('✅ 学習データの点検: 問題なし')
        return 0
    if a.alert:
        send_alert('🛑 **学習データの点検で異常**\n' + '\n'.join(f'・{e}' for e in errors[:15])
                   + '\nこのまま学習・予想すると壊れたデータを使います。`python check_learning_data.py` で確認してください。')
    return 1


if __name__ == '__main__':
    sys.exit(main())
