"""馬ごとの「前走で何があったか」を race_flags.csv にまとめる（表示専用・予想には使わない）。

2つの材料を1つの表にする:
  1. 展開（学習データの通過順・前半ペースから）
     - 展開負け: 1角で前から25%以内・前半が同じコース(場×芝ダ×距離)の平均より1σ以上速い・着順が後ろ半分
       → 4年分で次走の複勝回収 約89%（全体74%）。毎年上回った。確定オッズに足しても情報が残る。
       強（1角15%以内・2σに近い1.5σ以上）は 111%（見込み75・95%区間88〜138・100超の確率82%・5年すべてプラス。docs/remeasure_2026-12-21.md）。
     - 楽逃げ好走: 1角15%以内・前半が1.5σ以上遅い・着順が上位30%
       → 次走の複勝回収 67〜71%。毎年人気しすぎ。
  2. JRA公式の「競走中の出来事等」（jra_events.csv・fetch_jra_events.py が作る）
     被害（斜行の被害馬）/ 出遅れ（発進不良）/ ゲート（枠内駐立不良）/ 疾病（鼻出血など）
  詳細: docs/fuzai_2026-12-19.md

出力 race_flags.csv: 馬ID, 日付, レースID, フラグ, 内容（フラグのある走だけ・直近400日）
出力 jockey_power.csv: 騎手, 騎手ID, 残差, 騎乗数（2026-12-19 追加・🏇騎手強化タグ用）
  残差 = 騎手の (1着 − 確定オッズの勝率) の合計 / (騎乗数 + 100)。オッズより勝っているほど大きい。
  乗り替わりで「新騎手の残差 − 前走騎手の残差」が大きい馬は、同じ人気帯より複勝回収が高い
  （上位10%で +4〜+14pt・年々拡大・ただし複回 76〜88%）。docs/jockey_weight_2026-12-19.md
使い方: python build_race_flags.py   （weekly_update.yml がデータ更新の後に実行）
"""
import os
import re
import sys
import zipfile

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
ZIP = os.path.join(ROOT, 'learning_data_perfect_tier.zip')
JRA = os.path.join(ROOT, 'jra_events.csv')
OUT = os.path.join(ROOT, 'race_flags.csv')
OUT_JOCKEY = os.path.join(ROOT, 'jockey_power.csv')
OUT_NAMES = os.path.join(ROOT, 'name_ids.csv')
FULL_NAMES = {'和田正一': '和田正一郎'}   # 4文字で切れていて、JRA の記録からは分からない名前
OUT_GRADE = os.path.join(ROOT, 'grade_history.csv')     # 重賞ガイド: OP以上の過去の上位3頭（2026-12-19）
OUT_CSTYLE = os.path.join(ROOT, 'course_style.csv')     # 重賞ガイド: コースごとの勝ち馬・3着内の脚質の割合
OUT_JUMP = os.path.join(ROOT, 'jump_history.csv')       # 障害のタグ: 馬ごとの障害出走数・平地の勝ち数（2026-12-19）
OUT_SIRE = os.path.join(ROOT, 'sire_dirt_rate.csv')     # 南関東の父の型: JRA で産駒がダートを走る割合（2026-12-21）
OUT_SURF = os.path.join(ROOT, 'turf_only.csv')
OUT_TR_COND = os.path.join(ROOT, 'trainer_cond.csv')  # 調教師ごとの得意・苦手な条件（芝→ダ・2歳・乗り替わり・ダート・5歳以上。2026-12-21）
OUT_TRAINER = os.path.join(ROOT, 'last_trainer.csv')    # 🔀転厩・休み明け: 馬ごとの最後の調教師（2026-12-21）          # 🌱芝血統の初ダート: 芝しか走っていない馬（2026-12-21）
OUT_JRA_SI = os.path.join(ROOT, 'jra_si.csv')             # 交流重賞 AI: 中央馬の直近6走のスピード指数（2026-12-21）
OUT_MEMO = os.path.join(ROOT, 'memo_results.json')        # 📝メモの自動集計: 最近の全レースの結果（2026-12-23・src/memo_ui.py）
MEMO_FROM = '2026-12-19'
KEEP_DAYS = 400
USE = ['馬ID', 'レースID', '日付', '競馬場', '芝/ダート', '距離', '馬番', '着順', '出走頭数',
       '着順パーセント', '通過', '前半ペース値', 'タイム差']


def load_races() -> pd.DataFrame:
    with zipfile.ZipFile(ZIP) as z:
        name = [n for n in z.namelist() if n.endswith('.csv')][0]
        with z.open(name) as f:
            df = pd.read_csv(f, usecols=USE, dtype=str, encoding='utf-8-sig')
    df['馬ID'] = df['馬ID'].str.replace(r'\.0$', '', regex=True).str.zfill(10)
    df['レースID'] = df['レースID'].str.replace(r'\.0$', '', regex=True)
    df['日付'] = pd.to_datetime(df['日付'], errors='coerce')
    for c in ['距離', '馬番', '着順', '出走頭数', '着順パーセント', '前半ペース値', 'タイム差']:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    return df


def pace_flags(df: pd.DataFrame) -> pd.DataFrame:
    pos = df['通過'].astype(str).str.extract(r'(\d+)')[0].astype(float)
    df['ten'] = pos / df['出走頭数']
    g = df.groupby(['競馬場', '芝/ダート', '距離'])['前半ペース値']
    # 前半ペース値は秒数（大きいほど遅い）。z が負＝速い流れ
    df['pz'] = (df['前半ペース値'] - g.transform('mean')) / g.transform('std')
    ten, pz, pc = df['ten'], df['pz'], df['着順パーセント']
    lose = (ten <= 0.25) & (pz <= -1) & (pc >= 0.5)
    strong = lose & (ten <= 0.15) & (pz <= -1.5)
    easy = (ten <= 0.15) & (pz >= 1.5) & (pc < 0.3)
    df['flag_pace'] = np.select([strong, lose, easy], ['展開負け強', '展開負け', '楽逃げ好走'], '')

    def note(r):
        if not r['flag_pace']:
            return ''
        ch = int(r['着順']) if pd.notna(r['着順']) else '?'
        if r['flag_pace'] == '楽逃げ好走':
            return f'遅い流れを先行して{ch}着（実力以上に見えやすい）'
        return f'速い流れを先行して{ch}着（展開負け）'
    df['note_pace'] = df.apply(note, axis=1)
    return df


def bias_flags(df: pd.DataFrame) -> pd.DataFrame:
    """当日の馬場が差し有利だったのに先行して負けた馬（2026-12-19）。

    前残りの強さ = レース内で「4角位置率 → 着順率」の傾き。コース(場×芝ダ×距離)の平均との差を取り、
    そのレースのペース（前半ペースのz）で説明できる分を引く（前残りはほぼペースで決まるため）。
    当日・同じ場・同じ芝ダの **他の** レースの平均を、その日の馬場の偏りとする（本人のレースは入れない）。
    差し有利（-0.3〜-0.1）・4角で前から30%以内・着順が後ろ60%以内 → 次走 複回 83/84%
    （同じ形で普通の日は 72/69%。年別でも 2023 の同率を除き毎年上回る）。展開負けとは別に効く。
    """
    n = df['出走頭数']
    last = df['通過'].astype(str).str.findall(r'\d+').map(lambda x: float(x[-1]) if x else np.nan)
    df['c4'] = last / n
    df['fin'] = (df['着順'] - 1) / (n - 1).replace(0, 1)
    v = df.dropna(subset=['c4', 'fin'])
    g = v.groupby('レースID')
    mx, my = g['c4'].transform('mean'), g['fin'].transform('mean')
    cov = ((v['c4'] - mx) * (v['fin'] - my)).groupby(v['レースID']).sum()
    var = ((v['c4'] - mx) ** 2).groupby(v['レースID']).sum()
    r = pd.DataFrame({'fa': cov / var.replace(0, np.nan)})
    r = r.join(v.groupby('レースID').agg(場=('競馬場', 'first'), 芝ダ=('芝/ダート', 'first'),
                                           距離=('距離', 'first'), 日付=('日付', 'first'), pz=('pz', 'first')))
    r['res'] = r['fa'] - r.groupby(['場', '芝ダ', '距離'])['fa'].transform('mean')
    ok = r[['res', 'pz']].notna().all(axis=1)
    b = np.polyfit(r.loc[ok, 'pz'], r.loc[ok, 'res'], 1)
    r['res'] = r['res'] - np.polyval(b, r['pz'].fillna(0))
    gd = r.groupby(['日付', '場', '芝ダ'])['res']
    cnt = gd.transform('count') - 1
    r['day'] = (gd.transform('sum') - r['res']) / cnt.replace(0, np.nan)
    r.loc[cnt < 4, 'day'] = np.nan
    df['day_fa'] = df['レースID'].map(r['day'])
    hit = df['day_fa'].between(-0.3, -0.1) & (df['c4'] <= 0.3) & (df['fin'] >= 0.4) & (df['flag_pace'] == '')
    df['flag_bias'] = np.where(hit, '馬場負け', '')
    df['note_bias'] = [f'差し有利の馬場で先行して{int(c)}着' if h and pd.notna(c) else ''
                       for h, c in zip(hit, df['着順'])]
    return df


POS_HAB = 0.3        # 位置負け: 直前4走（2走以上）の1角の位置の平均がこれ以内（前から30%）
POS_TEN = 0.75       # その走で1角が後ろから25%以内
POS_FIN = 0.5        # 着順が後ろ半分


def position_flags(df: pd.DataFrame) -> pd.DataFrame:
    """いつもの位置を取れずに負けた馬（2026-12-21）。pace_flags・bias_flags の後に呼ぶ（ten・fin を使う）。

    ふだん1角で前30%以内の馬が、その走で1角が後ろ25%に下がり、着順が後ろ半分（8頭以上・障害を除く）。
    次走が**芝**で前走から120日以内なら 複回 115（見込み71・95%区間 85〜147・100超の確率82%・2022〜2026 毎年プラス）・
    単回 135〜146。近い閾値（普段25〜40%・1角60〜80%）でも見込み超の確率93〜100%。JRA の出遅れ記録が付いた馬はこのうち8頭だけで、
    記録に残らない「位置取り負け」。次走ダートは 58（見込み70）で逆向き → 付け外しは src/race_flags.py: attach_prev_flags。
    もとは 197通りの「前壁・軽い出遅れ」の探しで「上位5本を除くと消える」と片付けていた（docs/remeasure_2026-12-21.md）。
    """
    jump = df['芝/ダート'] == '障害'
    s = df[~jump].sort_values(['馬ID', '日付'])
    hab = s.groupby('馬ID')['ten'].transform(lambda x: x.shift(1).rolling(4, min_periods=2).mean())
    hit = (hab <= POS_HAB) & (s['ten'] >= POS_TEN) & (s['fin'] >= POS_FIN) & (s['出走頭数'] >= 8)
    df['flag_pos'] = ''
    df.loc[hit[hit].index, 'flag_pos'] = '位置負け'
    df['note_pos'] = [f'いつもは前なのに1角{int(round(t * n))}番手で{int(c)}着' if f and pd.notna(t) and pd.notna(c) else ''
                      for f, t, n, c in zip(df['flag_pos'], df['ten'], df['出走頭数'], df['着順'])]
    return df


MARGIN_RANK = 10     # 着順負け: 10着以下
MARGIN_SEC = 1.0     # かつ 勝ち馬から1.0秒以内


def margin_flags(df: pd.DataFrame) -> pd.DataFrame:
    """着順は大敗でもタイムは負けていない馬（2026-12-20）。

    前走10着以下・勝ち馬から1.0秒以内 → 次走が**芝**なら、同じ単勝オッズ・同じ頭数の馬より複回 +16（87 対 71・見込み超の確率100%）・
    2022〜2026 毎年プラス（+8〜+27・5,366頭・複回87% vs 見込み71%）。3着内率の上積みは +1pt と小さく、人気薄がときどき来る形。
    ダートは −8 で効かない → 芝かどうかは今走で決まるので、付け外しは src/race_flags.py: attach_prev_flags で行う。
    市場（締切前の売れ方）は前走の着順を見て買う（12/19 の朝→確定で t=−3.4）。docs/late_money_2026-12-20.md
    """
    hit = (df['着順'] >= MARGIN_RANK) & (df['タイム差'] <= MARGIN_SEC) & (df['芝/ダート'] != '障害')
    df['flag_margin'] = np.where(hit, '着順負け', '')
    df['note_margin'] = [f'{int(c)}着だが勝ち馬から{t:.1f}秒差' if h else ''
                         for h, c, t in zip(hit, df['着順'], df['タイム差'])]
    return df


def _jra_note(flags: str, note: str) -> str:
    """JRAの文面を朝刊向けに短くする。斜行は被害馬のときだけ「どこで受けたか」を残す。"""
    out = []
    for t in [x for x in note.split(' / ') if x]:
        if '斜行' in t:
            if '被害' in flags.split('|') and not any('斜行' in o for o in out):
                m = re.search(r'[,、]?([^,、]*?)で(?:内|外)側に斜行', t)
                loc = (m.group(1) if m else 'レース中').replace('最後の直線コース', '直線')
                out.append(f"{loc}で他馬の斜行を受けた（JRA）")
            continue  # 加害側の文面は出さない
        out.append(t.replace(',', '、').rstrip('。'))
    return ' / '.join(out)


def build_jockey_power() -> None:
    with zipfile.ZipFile(ZIP) as z:
        name = [n for n in z.namelist() if n.endswith('.csv')][0]
        with z.open(name) as f:
            d = pd.read_csv(f, usecols=['騎手', '騎手ID', 'レースID', '日付', '着順', '単勝'], dtype=str,
                            encoding='utf-8-sig')
    d['着順'] = pd.to_numeric(d['着順'], errors='coerce')
    d['単勝'] = pd.to_numeric(d['単勝'], errors='coerce')
    d = d.dropna(subset=['着順', '単勝', '騎手ID'])
    d['win'] = (d['着順'] == 1).astype(int)
    d = d[d.groupby('レースID')['win'].transform('sum') == 1]
    inv = 1 / d['単勝']
    d['res'] = d['win'] - inv / inv.groupby(d['レースID']).transform('sum')
    # ID は '1091' と '01091' の2つの書き方が混ざっている（2026-12-20 発覚: 1人が2行に割れ、騎乗の一部しか数えていなかった）
    d['騎手ID'] = d['騎手ID'].str.replace(r'\.0$', '', regex=True).str.zfill(5)
    d = d.sort_values('日付')
    g = d.groupby('騎手ID').agg(騎手=('騎手', 'last'), 残差=('res', 'sum'), 騎乗数=('res', 'size')).reset_index()
    g['残差'] = (g['残差'] / (g['騎乗数'] + 100)).round(5)
    g[['騎手', '騎手ID', '残差', '騎乗数']].sort_values('騎乗数', ascending=False).to_csv(OUT_JOCKEY, index=False)
    print(f'jockey_power.csv: {len(g)}騎手')


def build_name_ids() -> None:
    """name_ids.csv: 騎手・調教師の ID → 名前（学習データの書き方）と画面に出す正式名（src/names.py）。"""
    from src.names import clean
    with zipfile.ZipFile(ZIP) as z:
        with z.open([n for n in z.namelist() if n.endswith('.csv')][0]) as f:
            d = pd.read_csv(f, usecols=['騎手', '騎手ID', '調教師', '調教師ID', '日付'], dtype=str, encoding='utf-8-sig')
    d = d.sort_values('日付', kind='stable')
    # 正式名: JRA の記録の文章「…号の騎手石川裕紀人は」から。学習データの名前は4文字で切れている
    seen = {}
    if os.path.exists(os.path.join(ROOT, 'jra_events.csv')):
        t = pd.read_csv(os.path.join(ROOT, 'jra_events.csv'), dtype=str)['内容'].dropna()
        seen = t.str.extractall(r'騎手([^、,。（(「]{2,12}?)[はが]')[0].map(clean).value_counts().to_dict()
    rows = []
    for kind in ('騎手', '調教師'):
        x = d.dropna(subset=[kind, kind + 'ID'])
        x = pd.DataFrame({'ID': x[kind + 'ID'].str.replace(r'\.0$', '', regex=True).str.zfill(5), '名前': x[kind].map(clean)})
        x = x[(x['ID'] != '00000') & (x['ID'] != '') & (x['名前'] != '')]
        g = x.groupby('ID')['名前'].agg(lambda v: v.value_counts().index[0])   # いちばん多い書き方＝AI の表に実績がある名前
        for i, n in g.items():
            f = ''
            if kind == '騎手' and len(n) == 4 and n not in seen:
                f = next((s for s in seen if s.startswith(n)), '') or next((s for s in seen if n in s), '')
            # 外国人は頭文字を外す（Ｔ．マーカンド → マーカンド）。2人いるデムーロだけ残す（Ｍデムーロ）
            f = f.replace('．', '') if 'デムーロ' in f else re.sub(r'^[Ａ-ＺA-Z]．', '', f)
            f = '' if f == n else f
            rows.append((kind, i, n, f or FULL_NAMES.get(n, '')))
    pd.DataFrame(rows, columns=['種別', 'ID', '名前', '表示']).to_csv(OUT_NAMES, index=False)
    print(f'name_ids.csv: {len(rows)}人（正式名が別にある {sum(bool(r[3]) for r in rows)}人）')


_LOWER = r'新馬|未勝利|勝クラス|\(\d勝\)|\d勝$|特別|万下|障害|JS|ＪＳ|ジャンプ|J・?G|ＪＧ|大障害|ハードル|J$|SJ|HJ|J\(|Ｊ$'


def _style(tsuka: pd.Series, n: pd.Series) -> pd.Series:
    """通過順の最初の数字と頭数から 逃げ/先行/中団/後方。"""
    first = pd.to_numeric(tsuka.astype(str).str.extract(r'^(\d+)')[0], errors='coerce')
    rate = (first - 1) / (n - 1).clip(lower=1)
    out = np.where(first == 1, '逃げ', np.where(rate <= 1 / 3, '先行', np.where(rate <= 2 / 3, '中団', '後方')))
    return pd.Series(np.where(first.isna(), '', out), index=tsuka.index)


def build_grade_tables() -> None:
    """朝刊の重賞ガイド用の表を2つ作る（表示専用）。
    grade_history.csv: OP以上（名前に 新馬/未勝利/N勝/特別 を含まないレース）の1〜3着
    course_style.csv : 場×芝ダ×距離ごとの 勝ち馬・3着内 の脚質の割合（直近4年）"""
    cols = ['レースID', '日付', '競馬場', '芝/ダート', '距離', 'レース名', '着順', '馬名', '人気', '単勝',
            '枠番', '馬番', '出走頭数', '通過']
    with zipfile.ZipFile(ZIP) as z:
        name = [n for n in z.namelist() if n.endswith('.csv')][0]
        with z.open(name) as f:
            df = pd.read_csv(f, usecols=cols, dtype=str, encoding='utf-8-sig')
    for c in ['距離', '着順', '人気', '単勝', '枠番', '馬番', '出走頭数']:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    df['日付'] = pd.to_datetime(df['日付'], errors='coerce')
    df['脚質'] = _style(df['通過'], df['出走頭数'])
    df = df[df['日付'] >= df['日付'].max() - pd.Timedelta(days=365 * 4 + 30)]
    top = df[df['着順'].between(1, 3)]
    g = top[~top['レース名'].fillna('').str.contains(_LOWER) & (top['芝/ダート'] != '障害')].copy()
    g['日付'] = g['日付'].dt.strftime('%Y-%m-%d')
    for c in ['距離', '着順', '人気', '枠番', '出走頭数']:
        g[c] = g[c].astype('Int64')
    g[['レースID', '日付', '競馬場', '芝/ダート', '距離', 'レース名', '着順', '馬名', '人気', '単勝', '枠番', '出走頭数', '脚質']] \
        .sort_values(['日付', 'レースID', '着順']).to_csv(OUT_GRADE, index=False)
    print(f'grade_history.csv: {g["レースID"].nunique()}R')
    rows = []
    df = df[~df['レース名'].fillna('').str.contains(r'JS|ＪＳ|ジャンプ|J・?G|ＪＧ|障害|ハードル|J$|SJ|HJ|J\(|Ｊ$') & (df['芝/ダート'] != '障害')]
    for (v, t, d), x in df[df['脚質'] != ''].groupby(['競馬場', '芝/ダート', '距離']):
        w = x[x['着順'] == 1]
        t3 = x[x['着順'] <= 3]
        if len(w) < 20:
            continue
        r = {'競馬場': v, '芝/ダート': t, '距離': int(d), 'レース数': len(w)}
        for st in ('逃げ', '先行', '中団', '後方'):
            r['勝_' + st] = round((w['脚質'] == st).mean(), 3)
            r['3内_' + st] = round((t3['脚質'] == st).mean(), 3)
            r['出走_' + st] = round((x['脚質'] == st).mean(), 3)
        rows.append(r)
    pd.DataFrame(rows).to_csv(OUT_CSTYLE, index=False)
    print(f'course_style.csv: {len(rows)}コース')


def build_jump_history() -> None:
    """障害のタグ用（表示専用・docs/shogai_2026-12-19.md）。直近3年に走った馬のうち、
    障害を1回以上走った馬か平地で2勝以上の馬だけ: 馬ID, 障害数, 平地勝数, 最終日付。"""
    sys.path.insert(0, ROOT)
    from src.config import is_jump_race
    with zipfile.ZipFile(ZIP) as z:
        name = [n for n in z.namelist() if n.endswith('.csv')][0]
        with z.open(name) as f:
            df = pd.read_csv(f, usecols=['馬ID', '日付', '芝/ダート', 'レース名', '距離', '着順'], dtype=str, encoding='utf-8-sig')
    df['馬ID'] = df['馬ID'].str.replace(r'\.0$', '', regex=True).str.zfill(10)
    df['日付'] = pd.to_datetime(df['日付'], errors='coerce')
    jump = [is_jump_race(t, n, d) for t, n, d in zip(df['芝/ダート'], df['レース名'], df['距離'])]
    df['j'] = np.array(jump, dtype=int)
    df['fw'] = ((df['j'] == 0) & (pd.to_numeric(df['着順'], errors='coerce') == 1)).astype(int)
    g = df.groupby('馬ID').agg(障害数=('j', 'sum'), 平地勝数=('fw', 'sum'), 最終日付=('日付', 'max'))
    g = g[(g['最終日付'] >= df['日付'].max() - pd.Timedelta(days=365 * 3)) & ((g['障害数'] >= 1) | (g['平地勝数'] >= 2))]
    g['最終日付'] = g['最終日付'].dt.strftime('%Y-%m-%d')
    g.reset_index().to_csv(OUT_JUMP, index=False)
    print(f'jump_history.csv: {len(g)}頭（障害経験 {int((g["障害数"] >= 1).sum())}頭）')


def build_sire_dirt_rate() -> None:
    """南関東の目安勝率・タグ用（docs/nankan_data_2026-12-21.md）。JRA で産駒が200走以上の父だけ:
    父, JRA出走数, ダ率（芝・ダートのうちダートの割合）。南関東の成績を見ずに決まる型。"""
    with zipfile.ZipFile(ZIP) as z:
        name = [n for n in z.namelist() if n.endswith('.csv')][0]
        with z.open(name) as f:
            df = pd.read_csv(f, usecols=['父', '芝/ダート'], dtype=str, encoding='utf-8-sig')
    df = df[df['芝/ダート'].isin(['芝', 'ダート']) & df['父'].notna()]
    g = df.groupby('父')['芝/ダート'].agg(JRA出走数='size', ダ率=lambda s: (s == 'ダート').mean())
    g = g[g['JRA出走数'] >= 200].round({'ダ率': 3})
    g.reset_index().to_csv(OUT_SIRE, index=False)
    print(f'sire_dirt_rate.csv: {len(g)}頭（ダ率0.7以上 {int((g["ダ率"] >= 0.7).sum())}・0.5未満 {int((g["ダ率"] < 0.5).sum())}）')


def build_last_trainer() -> None:
    """🔀転厩・休み明け用（表示専用・docs/more_2026-12-21.md）。最後の出走が 80日〜3年前の馬だけ:
    馬ID, 調教師（[東]/[西] とスペースを除いた名前）, 最終日付。"""
    with zipfile.ZipFile(ZIP) as z:
        name = [n for n in z.namelist() if n.endswith('.csv')][0]
        with z.open(name) as f:
            df = pd.read_csv(f, usecols=['馬ID', '日付', '調教師'], dtype=str, encoding='utf-8-sig')
    df['馬ID'] = df['馬ID'].str.replace(r'\.0$', '', regex=True).str.zfill(10)
    df['日付'] = pd.to_datetime(df['日付'], errors='coerce')
    df = df.sort_values('日付').groupby('馬ID').tail(1)
    mx = df['日付'].max()
    df = df[(df['日付'] <= mx - pd.Timedelta(days=80)) & (df['日付'] >= mx - pd.Timedelta(days=365 * 3))]
    df['調教師'] = df['調教師'].astype(str).str.replace(r'\[.\]', '', regex=True).str.replace(r'\s', '', regex=True)
    df['最終日付'] = df['日付'].dt.strftime('%Y-%m-%d')
    df[['馬ID', '調教師', '最終日付']].to_csv(OUT_TRAINER, index=False)
    print(f'last_trainer.csv: {len(df)}頭')


def build_trainer_cond() -> None:
    """調教師ごとの得意・苦手な条件（表示専用・docs/trainer_2026-12-21.md）。
    条件ごとに、その条件の出走だけで (3着内 − 単勝オッズから見た3着内の見込み) を足し、(頭数+30) で割る。
    10頭以上の調教師の上位20%を「得意」・下位20%を「苦手」とする。
    見込み: レース内で正規化した単勝の勝率を40の帯に分け、帯ごとの3着内率（全レース）。
    条件: 芝ダ（前走芝→今走ダート）/ 2歳 / 乗り替わり（前走と騎手が違う）/ ダ（ダート）/ 5歳+。
    出力 trainer_cond.csv: 条件, 調教師, 区分(得意/苦手), 頭数, 残差。"""
    with zipfile.ZipFile(ZIP) as z:
        name = [n for n in z.namelist() if n.endswith('.csv')][0]
        with z.open(name) as f:
            df = pd.read_csv(f, usecols=['馬ID', '日付', 'レースID', '着順', '単勝', '調教師', '芝/ダート', '性齢',
                                         '騎手ID', '前走騎手ID'], dtype=str, encoding='utf-8-sig')
    df['馬ID'] = df['馬ID'].str.replace(r'\.0$', '', regex=True).str.zfill(10)
    df['日付'] = pd.to_datetime(df['日付'], errors='coerce')
    df['着順'] = pd.to_numeric(df['着順'], errors='coerce')
    df['単勝'] = pd.to_numeric(df['単勝'], errors='coerce')
    df = df.dropna(subset=['日付']).sort_values(['馬ID', '日付'])
    df['前芝ダ'] = df.groupby('馬ID')['芝/ダート'].shift()
    df = df[df['着順'].notna() & (df['単勝'] > 0)].copy()
    df['p'] = 1 / df['単勝']
    df['p'] = df['p'] / df.groupby('レースID')['p'].transform('sum')
    df['top3'] = (df['着順'] <= 3).astype(float)
    df['bin'] = pd.qcut(df['p'].rank(method='first'), 40, labels=False)
    df['e3'] = df.groupby('bin')['top3'].transform('mean')
    df['r'] = df['top3'] - df['e3']
    df['調教師'] = df['調教師'].astype(str).str.replace(r'\[.\]', '', regex=True).str.replace(r'\s', '', regex=True)
    df = df[~df['調教師'].isin(['', 'nan'])]
    age = pd.to_numeric(df['性齢'].astype(str).str.extract(r'(\d+)')[0], errors='coerce')
    j1 = df['騎手ID'].astype(str).str.replace(r'\.0$', '', regex=True).str.lstrip('0')
    j0 = df['前走騎手ID'].astype(str).str.replace(r'\.0$', '', regex=True).str.lstrip('0')
    conds = {
        '芝ダ': (df['前芝ダ'] == '芝') & (df['芝/ダート'] == 'ダート'),
        '2歳': age == 2,
        '乗り替わり': df['騎手ID'].notna() & df['前走騎手ID'].notna() & (j1 != j0) & ~j0.isin(['', 'nan']),
        'ダ': df['芝/ダート'] == 'ダート',
        '5歳+': age >= 5,
    }
    out = []
    for cname, m in conds.items():
        g = df[m.fillna(False)].groupby('調教師').agg(頭数=('r', 'size'), s=('r', 'sum'))
        g = g[g['頭数'] >= 10]
        g['残差'] = (g['s'] / (g['頭数'] + 30)).round(4)
        lo, hi = g['残差'].quantile(0.2), g['残差'].quantile(0.8)
        g['区分'] = np.where(g['残差'] >= hi, '得意', np.where(g['残差'] <= lo, '苦手', ''))
        g = g[g['区分'] != ''].reset_index()
        g.insert(0, '条件', cname)
        out.append(g[['条件', '調教師', '区分', '頭数', '残差']])
        print(f'trainer_cond {cname}: 得意 {int((g["区分"] == "得意").sum())}人・苦手 {int((g["区分"] == "苦手").sum())}人')
    pd.concat(out).sort_values(['条件', '残差'], ascending=[True, False]).to_csv(OUT_TR_COND, index=False)

def build_turf_only() -> None:
    """🌱芝血統の初ダート用（表示専用・docs/sire_2026-12-21.md）。直近2年に走った馬のうち
    平地の芝しか走っていない馬だけ: 馬ID, 芝走数, 最終日付。障害は数えない。"""
    sys.path.insert(0, ROOT)
    from src.config import is_jump_race
    with zipfile.ZipFile(ZIP) as z:
        name = [n for n in z.namelist() if n.endswith('.csv')][0]
        with z.open(name) as f:
            df = pd.read_csv(f, usecols=['馬ID', '日付', '芝/ダート', 'レース名', '距離'], dtype=str, encoding='utf-8-sig')
    df['馬ID'] = df['馬ID'].str.replace(r'\.0$', '', regex=True).str.zfill(10)
    df['日付'] = pd.to_datetime(df['日付'], errors='coerce')
    jump = np.array([is_jump_race(t, n, d) for t, n, d in zip(df['芝/ダート'], df['レース名'], df['距離'])])
    df = df[~jump]
    df['t'] = (df['芝/ダート'] == '芝').astype(int)
    df['d'] = (df['芝/ダート'] == 'ダート').astype(int)
    g = df.groupby('馬ID').agg(芝走数=('t', 'sum'), ダ走数=('d', 'sum'), 最終日付=('日付', 'max'))
    g = g[(g['ダ走数'] == 0) & (g['芝走数'] >= 1) & (g['最終日付'] >= df['日付'].max() - pd.Timedelta(days=730))]
    g['最終日付'] = g['最終日付'].dt.strftime('%Y-%m-%d')
    g.reset_index()[['馬ID', '芝走数', '最終日付']].to_csv(OUT_SURF, index=False)
    print(f'turf_only.csv: {len(g)}頭')


def build_jra_si() -> None:
    """交流重賞 AI（src/kouryu_ai.py）用: 直近400日にダートを走った馬の、直近800日の中の最後の6走のスピード指数。
    馬ID, 日付(YYYYMMDD), スピード指数。"""
    with zipfile.ZipFile(ZIP) as z:
        name = [n for n in z.namelist() if n.endswith('.csv')][0]
        with z.open(name) as f:
            df = pd.read_csv(f, usecols=['馬ID', '日付', '芝/ダート', 'スピード指数'], dtype=str, encoding='utf-8-sig')
    df['馬ID'] = df['馬ID'].str.replace(r'\.0$', '', regex=True).str.zfill(10)
    df['日付'] = pd.to_datetime(df['日付'], errors='coerce')
    df['スピード指数'] = pd.to_numeric(df['スピード指数'], errors='coerce')
    df = df[df['日付'].notna() & df['スピード指数'].notna()]
    last = df['日付'].max()
    df = df[df['日付'] >= last - pd.Timedelta(days=800)].sort_values('日付')
    dirt = set(df[df['芝/ダート'].astype(str).str.startswith('ダ') & (df['日付'] >= last - pd.Timedelta(days=400))]['馬ID'])
    df = df[df['馬ID'].isin(dirt)].groupby('馬ID').tail(6)
    out = pd.DataFrame({'馬ID': df['馬ID'], '日付': df['日付'].dt.strftime('%Y%m%d'), 'スピード指数': df['スピード指数'].round(1)})
    out.to_csv(OUT_JRA_SI, index=False)
    print(f'jra_si.csv: {len(out)}行・{out["馬ID"].nunique()}頭')


def build_memo_results() -> None:
    """朝刊の 📝メモ が「次に走った結果」を調べる表。直近180日（メモを始めた 2026-12-19 以降）の全頭を1行ずつ。
    [日付, 着順(0=完走なし), 単勝オッズ, 単勝払戻, 複勝払戻, 同じオッズ・頭数の馬の3着内率%, 同 単回, 同 複回, 馬名]"""
    import json
    with zipfile.ZipFile(ZIP) as z:
        with z.open([n for n in z.namelist() if n.endswith('.csv')][0]) as f:
            d = pd.read_csv(f, usecols=['レースID', '日付', '馬名', '馬番', '着順', '単勝'], dtype=str, encoding='utf-8-sig')
    d['日付'] = pd.to_datetime(d['日付'], errors='coerce')
    d['レースID'] = d['レースID'].str.replace(r'\.0$', '', regex=True)
    for c in ('馬番', '着順', '単勝'):
        d[c] = pd.to_numeric(d[c], errors='coerce')
    d = d[d['日付'].notna() & d['馬番'].notna() & d['単勝'].gt(0)]
    pay = pd.read_csv(os.path.join(ROOT, 'payouts.csv'), dtype={'レースID': str}, encoding='utf-8-sig')
    d = d[d['レースID'].isin(pay['レースID'])].copy()
    pay['馬番'] = pay['馬番'].astype(float)
    for k, c in (('単勝', 't'), ('複勝', 'f')):
        s = pay[pay['券種'] == k].groupby(['レースID', '馬番'])['払戻'].max()
        d[c] = s.reindex(pd.MultiIndex.from_frame(d[['レースID', '馬番']])).fillna(0).to_numpy()
    d['in3'] = d['着順'].le(3) * 100.0
    g = [pd.qcut(d['単勝'], 40, duplicates='drop').cat.codes, pd.cut(d.groupby('レースID')['馬番'].transform('size'), [0, 7, 10, 14, 18]).cat.codes]
    for c in ('in3', 't', 'f'):
        d['e_' + c] = d.groupby(g)[c].transform('mean')
    r = d[d['日付'] >= max(pd.Timestamp(MEMO_FROM), d['日付'].max() - pd.Timedelta(days=180))].sort_values(['日付', 'レースID', '馬番'])
    rows = [json.dumps([int(q.日付.strftime('%Y%m%d')), int(q.着順) if q.着順 == q.着順 else 0, float(q.単勝), int(q.t), int(q.f),
                        round(q.e_in3), round(q.e_t), round(q.e_f), str(q.馬名).strip()], ensure_ascii=False, separators=(',', ':')) for q in r.itertuples()]
    with open(OUT_MEMO, 'w', encoding='utf-8') as f:
        f.write('[\n' + ',\n'.join(rows) + '\n]\n')
    print(f'memo_results.json: {len(rows)}頭')


def main():
    try:
        build_memo_results()
    except Exception as e:
        print(f'memo_results.json を作れなかった（スキップ）: {e}')
    try:
        build_jra_si()
    except Exception as e:
        print(f'jra_si.csv を作れなかった（スキップ）: {e}')
    try:
        build_trainer_cond()
    except Exception as e:
        print(f'trainer_cond.csv を作れなかった（スキップ）: {e}')
    try:
        build_last_trainer()
    except Exception as e:
        print(f'last_trainer.csv を作れなかった（スキップ）: {e}')
    try:
        build_turf_only()
    except Exception as e:
        print(f'turf_only.csv を作れなかった（スキップ）: {e}')
    try:
        build_sire_dirt_rate()
    except Exception as e:
        print(f'sire_dirt_rate.csv を作れなかった（スキップ）: {e}')
    try:
        build_jump_history()
    except Exception as e:
        print(f'jump_history.csv を作れなかった（スキップ）: {e}')
    try:
        build_grade_tables()
    except Exception as e:  # ガイドの表が作れなくても前走フラグは作る
        print(f'grade_history.csv / course_style.csv を作れなかった（スキップ）: {e}')
    try:
        build_name_ids()
    except Exception as e:
        print(f'name_ids.csv を作れなかった（スキップ・前の週の表を使う）: {e}')
    try:
        build_jockey_power()
    except Exception as e:  # 騎手の表が作れなくても前走フラグは作る
        print(f'jockey_power.csv を作れなかった（スキップ）: {e}')
    df = load_races()
    df = pace_flags(df)  # ペースの平均・σは全期間で取る（直近だけだとコースごとの件数が足りない）
    df = bias_flags(df)
    df = margin_flags(df)
    df = position_flags(df)
    df = df[df['日付'] >= df['日付'].max() - pd.Timedelta(days=KEEP_DAYS)].copy()
    df['flag_jra'], df['note_jra'] = '', ''
    if os.path.exists(JRA):
        ev = pd.read_csv(JRA, dtype=str).fillna('')
        ev = ev[ev['馬番'] != '0']
        ev['馬番'] = ev['馬番'].astype(int)
        ev = ev.drop_duplicates(['レースID', '馬番']).set_index(['レースID', '馬番'])
        key = list(zip(df['レースID'], df['馬番'].fillna(0).astype(int)))
        df['flag_jra'] = [ev['フラグ'].get(k, '') for k in key]
        df['note_jra'] = [ev['内容'].get(k, '') for k in key]
        print(f'JRA記録: {ev.index.get_level_values(0).nunique()}R を結合')
    else:
        print('jra_events.csv が無い → 展開のフラグだけ作る')

    def join(a, b, sep):
        return [sep.join([x for x in (p, q) if x]) for p, q in zip(a, b)]
    df['flag_pace'] = join(df['flag_pace'], df['flag_bias'], '|')
    df['note_pace'] = join(df['note_pace'], df['note_bias'], ' / ')
    df['flag_pace'] = join(df['flag_pace'], df['flag_margin'], '|')
    df['note_pace'] = join(df['note_pace'], df['note_margin'], ' / ')
    df['flag_pace'] = join(df['flag_pace'], df['flag_pos'], '|')
    df['note_pace'] = join(df['note_pace'], df['note_pos'], ' / ')
    df['フラグ'] = join(df['flag_pace'], df['flag_jra'], '|')
    df['note_jra'] = [_jra_note(f, n) for f, n in zip(df['flag_jra'], df['note_jra'])]
    df['内容'] = join(df['note_pace'], df['note_jra'], ' / ')
    out = df.loc[df['フラグ'] != '', ['馬ID', '日付', 'レースID', 'フラグ', '内容']].copy()
    out['日付'] = out['日付'].dt.strftime('%Y-%m-%d')
    out.sort_values(['日付', 'レースID']).to_csv(OUT, index=False)
    print(f'race_flags.csv: {len(out)}行（{df["日付"].min():%Y-%m-%d}〜{df["日付"].max():%Y-%m-%d}）')
    print(out['フラグ'].str.split('|').explode().value_counts().to_string())
    return 0


if __name__ == '__main__':
    sys.exit(main())
