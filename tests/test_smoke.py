# -*- coding: utf-8 -*-
"""
最小限のスモークテスト（回帰防止）。
pytest 不要 — `python tests/test_smoke.py` で実行可（pytestがあれば `pytest tests/` も可）。

守りたい不変条件:
  1. 特徴量リストの健全性（重複なし・カテゴリと数値が排他）
  2. bundle のフィールド位置契約（producer=core_model と consumer=inference/backtest の一致）
  3. create_features が実データ先頭で例外なく走り、NUM_FEATURES を全て生成する
  4. 絶対スコア正規化 と EV優先フロア の計算不変条件
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass

from src.features_engine import NUM_FEATURES, CAT_FEATURES, TE_COLS


def test_feature_lists_integrity():
    assert len(NUM_FEATURES) == len(set(NUM_FEATURES)), 'NUM_FEATURES に重複あり'
    assert len(CAT_FEATURES) == len(set(CAT_FEATURES)), 'CAT_FEATURES に重複あり'
    assert not (set(NUM_FEATURES) & set(CAT_FEATURES)), 'NUM と CAT が重複'
    # 騎手能力特徴量（2026-05-22追加）が残っていること
    assert '騎手_通算着順パーセント' in NUM_FEATURES
    assert '騎手_競馬場_着順パーセント' in NUM_FEATURES
    # 削除済みの高カーディナリティ騎手カテゴリが復活していないこと
    assert '騎手_競馬場' not in CAT_FEATURES
    assert '騎手_距離' not in CAT_FEATURES


def test_bundle_field_contract():
    """core_model のbundle並びと、inference(*_extra)/backtest(*_rest) の添字が一致すること。"""
    # core_model.py のbundle並び（名前で表現）
    order = [
        'model', 'model_win', 'model_reg', 'features', 'cat_features', 'num_features',
        'cat_categories_dict', 'latest_horse_data', 'horse_course_dict', 'ped_dict',
        'known_jockeys', 'known_trainers', 'te_dicts', 'global_mean', 'recent_return_rate',
        'best_weight', 'auc_win', 'auc_place', 'calibrator', 'model_d', 'ped_aptitude_dict',
        'horse_heavy_dict', 'sire_heavy_dict', 'jockey_overall_dict', 'jockey_venue_dict',
        'score_norms', 'SOFTMAX_TEMPERATURE', 'place_calibrator',
        'draw_course_dict', 'draw_course_bucket_dict', 'style_course_dict',
    ]
    # inference.py: 18個を固定展開 → *_extra
    extra = order[18:]
    assert extra[5] == 'jockey_overall_dict'
    assert extra[6] == 'jockey_venue_dict'
    assert extra[7] == 'score_norms', 'inference の _extra[7] が score_norms からズレた'
    assert extra[8] == 'SOFTMAX_TEMPERATURE', 'inference の _extra[8] がズレた'
    assert extra[9] == 'place_calibrator', 'inference の _extra[9] が place_calibrator からズレた'
    assert extra[10] == 'draw_course_dict', 'inference の _extra[10] が draw_course_dict からズレた'
    assert extra[11] == 'draw_course_bucket_dict', 'inference の _extra[11] がズレた'
    assert extra[12] == 'style_course_dict', 'inference の _extra[12] が style_course_dict からズレた'
    # backtest.py: 14個を固定展開 → *_rest
    rest = order[14:]
    assert rest[4] == 'calibrator'
    assert rest[11] == 'score_norms', 'backtest の _rest[11] が score_norms からズレた'
    assert rest[12] == 'SOFTMAX_TEMPERATURE', 'backtest の _rest[12] がズレた'
    # 馬テーブル差し替え（core_model.apply_horse_tables）が書き換える位置
    src_cm = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                               'src', 'core_model.py'), encoding='utf-8').read()
    assert '_IDX_LATEST, _IDX_HORSE_COURSE, _IDX_PED, _IDX_HORSE_HEAVY = 7, 8, 9, 21' in src_cm
    assert (order[7], order[8], order[9], order[21]) == (
        'latest_horse_data', 'horse_course_dict', 'ped_dict', 'horse_heavy_dict'), '馬テーブルの位置がズレた'


def test_create_features_smoke():
    """実データ先頭で create_features が例外なく走り、NUM_FEATURES を全生成すること。"""
    import pandas as pd
    from src.features_engine import create_features
    path = None
    for p in ('learning_data_perfect_tier.zip', 'learning_data_perfect_tier.csv'):
        if os.path.exists(p):
            path = p
            break
    if path is None:
        print('  [skip] 学習データが無いため create_features スモークをスキップ')
        return
    comp = 'zip' if path.endswith('.zip') else None
    df = pd.read_csv(path, compression=comp, dtype=str, nrows=5000)
    if '調教師' in df.columns:
        df['調教師'] = df['調教師'].str.replace(r'^\[.+?\]\s*', '', regex=True)
    out, _ = create_features(df)
    missing = [c for c in NUM_FEATURES if c not in out.columns]
    assert not missing, f'create_features が生成しなかった特徴量: {missing}'


def test_absolute_norm_and_ev_floor():
    # 絶対正規化: clip[0,1] かつ 単調
    lo, hi = -2.0, 3.0
    s = np.array([-3.0, -2.0, 0.0, 3.0, 5.0])
    n = np.clip((s - lo) / (hi - lo + 1e-9), 0.0, 1.0)
    assert n.min() >= 0.0 and n.max() <= 1.0
    assert np.all(np.diff(n) >= 0), '正規化が単調でない'
    assert n[0] == 0.0 and n[-1] == 1.0


def test_place_prob_invariants():
    """複勝率の物理制約（機能3・2026-08-16 回帰防止）:
       複勝率 >= 勝率（勝てば必ず3着内）かつ <= 0.98。
       place_calibrator が step 関数で破綻値（0.0 や 0.999）を返しても安全網が守ること。
       inference.py の複勝率算出ロジックと同一式で検証する。"""
    class _PathologicalCalib:
        # わざと破綻させる: 小入力→0.0（複勝率<勝率を誘発）, 大入力→0.999（>0.98を誘発）
        def predict(self, x):
            x = np.asarray(x, dtype=float)
            return np.where(x < 0.1, 0.0, 0.999)

    win_probs     = np.array([0.03, 0.05, 0.20, 0.35, 0.60])
    softmax_probs = np.array([0.02, 0.04, 0.18, 0.40, 0.70])

    # inference.py と同一: place_calibrator は softmax_probs（学習ドメイン）を入力にする
    cal = _PathologicalCalib()
    place_probs = np.clip(cal.predict(softmax_probs), 0.0, 0.95)
    result = np.clip(np.maximum(place_probs, win_probs), 0.0, 0.98)
    assert np.all(result >= win_probs - 1e-9), '複勝率が勝率を下回った（物理制約違反）'
    assert np.all(result <= 0.98 + 1e-9), '複勝率が上限0.98を超えた'

    # フォールバック(Bradley-Terry)も同じ不変条件を満たすこと
    bt = np.clip((3.0 * win_probs) / (2.0 * win_probs + 1.0 + 1e-9), 0, 0.95)
    bt_res = np.clip(np.maximum(bt, win_probs), 0.0, 0.98)
    assert np.all(bt_res >= win_probs - 1e-9), 'BTフォールバックが物理制約違反'
    assert np.all(bt_res <= 0.98 + 1e-9)


def test_http_get_retry_semantics():
    """http_get が requests.get のドロップイン置き換えとして振る舞うこと。

    2026-09-25 追加。netkeiba の一時的な 403/429/5xx や接続断で全滅する
    （朝刊0件・振り返り0件）事故を防ぐための共通リトライ。
    """
    import importlib
    from src import config

    real_requests = sys.modules.get('requests')

    class _Resp:
        def __init__(self, code): self.status_code = code

    try:
        # 一時的な 503 → リトライして成功する
        state = {'n': 0}

        class _Flaky:
            @staticmethod
            def get(url, headers=None, timeout=None, **kw):
                state['n'] += 1
                return _Resp(503 if state['n'] < 3 else 200)

        sys.modules['requests'] = _Flaky
        res = config.http_get('http://x', retries=2, backoff=1.0)
        assert res.status_code == 200, '一時エラーからの復帰に失敗'
        assert state['n'] == 3, f'リトライ回数が想定外: {state["n"]}'
        assert 400 in config.RETRY_STATUS, 'netkeiba の空の 400 は読み直せば通る（2026-12-23）'

        # 恒久的な 403 → 例外にせずレスポンスを返す（呼び出し側の判定に委ねる）
        class _Blocked:
            @staticmethod
            def get(*a, **k): return _Resp(403)

        sys.modules['requests'] = _Blocked
        assert config.http_get('http://x', retries=1, backoff=1.0).status_code == 403

        # 全試行が例外 → 例外を送出する（従来の except 節がそのまま効く）
        class _Boom:
            @staticmethod
            def get(*a, **k): raise ConnectionError('boom')

        sys.modules['requests'] = _Boom
        raised = False
        try:
            config.http_get('http://x', retries=1, backoff=1.0)
        except ConnectionError:
            raised = True
        assert raised, '全失敗時に例外が送出されなかった'
    finally:
        if real_requests is not None:
            sys.modules['requests'] = real_requests
        else:
            sys.modules.pop('requests', None)
        importlib.reload(config)


def test_no_shadowing_local_imports():
    """関数内 import がモジュール先頭の import を隠していないこと（UnboundLocalError 防止）。

    2026-09-20 の振り返りクラッシュの再発防止:
      auto_review.run() の途中に `import pandas as pd` があり、pd が run() のローカル変数に
      なったため、関数前半の pd 参照が UnboundLocalError で落ちて Discord に何も飛ばなかった。
    """
    import ast
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    targets = ['auto_review.py', 'auto_morning.py', 'predict_auto.py',
               'auto_weekend_summary.py', 'health_check.py']
    problems = []
    for fname in targets:
        path = os.path.join(root, fname)
        if not os.path.exists(path):
            continue
        tree = ast.parse(open(path, encoding='utf-8').read())
        # モジュール先頭（トップレベル）で束縛された import 名
        top = set()
        for node in tree.body:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                for a in node.names:
                    top.add((a.asname or a.name).split('.')[0])
        # 関数内の import で同じ名前を再束縛していないか
        for fn in [n for n in ast.walk(tree)
                   if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]:
            for node in ast.walk(fn):
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    for a in node.names:
                        name = (a.asname or a.name).split('.')[0]
                        if name in top:
                            problems.append(f'{fname}:{node.lineno} {fn.name}() が "{name}" を再import')
    assert not problems, 'モジュール先頭の import を関数内で隠している: ' + ' / '.join(problems)


def test_morning_html_js_syntax():
    """朝刊HTMLテンプレートの <script> が JS として構文エラーにならないこと。

    2026-09-26 の朝刊が真っ白になった件の再発防止:
      reports.py の通常の Python 文字列内に JS の \\' を書いたため Python 側で \\ が消え、
      `data-h=''` という構文エラーになり、スクリプト全体が停止してカードが1枚も描画されなかった。
    esprima（pip install esprima）があれば完全な構文チェック、無ければ既知パターンだけ検出する。
    """
    import re
    from src.reports import _MORNING_TEMPLATE
    scripts = re.findall(r'<script[^>]*>(.*?)</script>', _MORNING_TEMPLATE, re.S)
    assert scripts, 'テンプレートに <script> が見つからない'
    assert "=''\n" not in _MORNING_TEMPLATE, "JS に =''（消えたエスケープ）が残っている"
    try:
        import esprima
    except ImportError:
        return
    for i, s in enumerate(scripts):
        # 生成時に埋め込まれるプレースホルダがあれば JS として有効な値に差し替える
        s = re.sub(r'__[A-Z_]+__', '[]', s)
        try:
            esprima.parseScript(s)
        except Exception as e:
            raise AssertionError(f'script[{i}] JS構文エラー: {e}')


def test_post_temperature():
    """Phase 2a 事後温度: 順位不変・合計1・T<1で◎が上がる・T=1で恒等・判定は補正前で行う。"""
    import numpy as np
    from src.config import apply_post_temperature, POST_TEMPERATURE
    p = np.array([0.16, 0.14, 0.12, 0.10, 0.09, 0.08, 0.07, 0.06, 0.05, 0.05, 0.04, 0.04])
    p = p / p.sum()
    q = apply_post_temperature(p)
    assert abs(q.sum() - 1.0) < 1e-9, '合計が1でない'
    assert (np.argsort(-q, kind='stable') == np.argsort(-p, kind='stable')).all(), '順位が変わった'
    if POST_TEMPERATURE < 1.0:
        assert q[0] > p[0] and q[-1] < p[-1], 'T<1 なのに尖っていない'
    assert np.allclose(apply_post_temperature(p, 1.0), p), 'T=1 で恒等にならない'
    # inference.py はラベル/EV昇格を補正前の勝率で判定する（勝負の急増を防ぐ契約）
    src = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src', 'inference.py'), encoding='utf-8').read()
    assert "p1,p2 = df_test.loc[0,'勝率(補正前)']" in src, 'ラベル判定が補正前の勝率になっていない'
    assert 'ev_win_floor' not in src and '_promo_ev' not in src, 'オッズで◎を入れ替える処理が残っている'


def test_smooth_isotonic():
    """較正の段差補間: 単調・同値が出ない・fit 範囲内では段の値をおおむね保つ。"""
    import numpy as np
    from sklearn.isotonic import IsotonicRegression
    from src.config import smooth_isotonic_predict
    rng = np.random.default_rng(0)
    x = rng.uniform(0.0, 0.3, 4000)
    y = (rng.uniform(size=4000) < x * 1.2).astype(float)
    cal = IsotonicRegression(out_of_bounds='clip').fit(x, y)
    q = np.linspace(0.0, 0.6, 500)
    s = smooth_isotonic_predict(cal, q)
    assert np.all(np.diff(s) >= -1e-12), '単調でない'
    inner = (q > 0.02) & (q < 0.28)
    assert len(np.unique(np.round(s[inner], 9))) > 0.9 * inner.sum(), '補間後も同値が多い'
    assert abs(s[inner].mean() - cal.predict(q[inner]).mean()) < 0.02, '段の値から大きくずれた'
    assert np.all(np.diff(s[q > 0.3]) > 0), '最上段より上で同値になる'


def test_pending_review_dates():
    """cron が遅れても開催日の振り返りが抜けず、記録済みの日は再度処理しないこと。"""
    import datetime as dt
    from src.config import pending_review_dates
    sat, sun = dt.date(2026, 11, 7), dt.date(2026, 11, 8)
    held = {sat, sun}
    # 土曜の振り返りが日曜 0:20 に動いた: 翌日ではなく土曜が対象になる
    assert pending_review_dates(dt.datetime(2026, 11, 8, 0, 20), set(), lambda d: d in held) == [sat]
    # 18時前は当日を対象にしない
    assert pending_review_dates(dt.datetime(2026, 11, 8, 17, 59), {sat}, lambda d: d in held) == []
    # 18時以降は当日も対象。古い順に返す
    assert pending_review_dates(dt.datetime(2026, 11, 8, 18, 30), set(), lambda d: d in held) == [sat, sun]
    # 記録済みなら何度動いても対象なし（二重投稿しない）
    assert pending_review_dates(dt.datetime(2026, 11, 8, 19, 0), held, lambda d: d in held) == []
    # 上限を超えたら新しい日を優先する
    many = pending_review_dates(dt.datetime(2026, 11, 8, 19, 0), set(), lambda d: True, cap=2)
    assert many == [sat, sun]


def test_review_wait():
    """振り返りの開始: 17:00 に起動しても最終レースの結果が出るまで待って当日を処理する。"""
    import ast
    import datetime as dt
    from src.config import pending_review_dates
    t = lambda h, m: dt.datetime(2026, 12, 26, h, m)                                         # noqa: E731
    src = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'auto_review.py'), encoding='utf-8').read()
    fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == 'wait_minutes')
    ns = {'datetime': dt, 'RESULT_LAG_MIN': 12, 'MAX_WAIT_MIN': 135, 'REVIEW_CUTOFF_HOUR': 18}
    exec(compile(ast.Module([fn], []), 'x', 'exec'), ns)
    w = ns['wait_minutes']
    rs = [{'time': t(9, 50)}, {'time': t(16, 25)}]
    assert w(rs, t(17, 0)) == 0 and w(rs, t(16, 30)) == 7 and w(rs, t(12, 0)) is None
    assert w([{'time': t(18, 30)}], t(17, 0)) == 102 and w([{'time': None}], t(17, 0)) is None
    held = {dt.date(2026, 12, 26)}
    f = lambda **k: pending_review_dates(t(17, 0), set(), lambda d: d in held, **k)          # noqa: E731
    assert f() == [] and f(today=True) == [dt.date(2026, 12, 26)] and f(today=False) == []


def test_review_text():
    """振り返りの本文: 投稿した印で採点・取消を飛ばす・中止・払戻の読み取り・土日まとめ。"""
    from src import review as V
    row = lambda f, no, nk, o: (f'<tr class="HorseList"><td>{f}</td><td>1</td><td>{no}</td><td>馬{no}</td><td>牡3</td><td>57</td><td>騎手</td><td>1:12.1</td><td></td><td>{nk}</td><td>{o}</td></tr>')   # noqa: E731
    pay = lambda c, r, y: f'<tr class="{c}"><th>x</th><td class="Result"><span>{r}</span></td><td class="Payout"><span>{y}</span></td></tr>'      # noqa: E731
    html = ('<div class="RaceData01">10:00発走 / <!-- <span> --> ダ1200m (右) / 天候:晴 / 馬場:稍 </div>' + row(1, 3, 4, '8.0') + row(2, 1, 1, '2.0') + row(3, 5, 3, '6.0') + row(4, 2, 2, '4.0') + row('中止', 4, 5, '30.0') + row('取消', 6, '', '---')
            + pay('Tansho', 3, '800円') + pay('Fukusho', '3 1 5', '200円<br />110円<br />180円') + pay('Umaren', '1 3', '900円') + pay('Fuku3', '1 3 5', '1,500円') + pay('Tan3', '3 1 5', '12,300円') + pay('Wide', '1 3 3 5 1 5', '300円 500円 250円'))
    res = V.parse_result(html)
    assert res['sf'] == 'ダ' and set(res['fin']) == {1, 2, 3, 4, 5} and res['fin'][4][0] is None, res
    assert res['pay']['三連単'] == {'3-1-5': 12300} and res['pay']['ワイド'] == {'1-3': 300, '3-5': 500, '1-5': 250} and V.parse_result('<p></p>') == {}
    c = lambda no, rk, p, **k: {'馬番': no, '馬名': f'馬{no}', 'AI順位': rk, 'AI勝率': p, 'タグ': '', **k}                     # noqa: E731
    rows = [c(6, 1, .3), c(3, 2, .3, 本線='ワイド 3-5 4.8 0.2', 一発='3 8.0 0.120 ★', 三連単='3-1-5:123.0/1-3-5:90.0 0.05', タグ='おいしい◎|巻き返し'), c(1, 3, .2), c(5, 4, .1), c(2, 5, .06), c(4, 6, .04, タグ=float('nan'))]
    info = {'place': '中山', 'num': 1, 'title': '3歳以上1勝クラス'}
    r = V.race('202606050701', info, rows, res, [c(1, 1, .4), c(3, 2, .3)])
    assert [h['no'] for h in r['h']] == [3, 1, 5, 2, 4] and abs(sum(h['p'] for h in r['h']) - 1) < .01 and r['pre'] == 1, r       # 取消の馬は飛ばして次が◎
    b = {x['k']: x['y'] for x in r['bets']}
    assert b == {'◎の単勝': 800, '◎の複勝': 200, '馬連 ◎→〇▲△☆': 900, '三連複 ◎→〇▲△☆': 1500, '本線': 500, '🎯狙い撃ち': 800, '🎁三連単': 12300}, b
    s = '\n'.join(V.text([dict(r, d='2026-12-26'), {}], ['2026-12-26'], skipped=1))
    assert '◎は1勝・3着内1回（1R）' in s and '12,300円' in s and '💰7倍以上の◎: 1戦1勝' in s and '読めなかった1R' in s and 'nan' not in s, s
    k = '\n'.join(V.text([dict(r, d=d) for d in ('2026-12-26', '2026-12-27')], ['2026-12-26', '2026-12-27'], weekend=True))
    assert '土日のまとめ' in k and '日曜 1R 1勝' in k and '🥇 ◎馬3 8.0倍' in '\n'.join(V.race_list([r]))
    assert V.race('1', info, rows[:1], res) == {}


def test_review_longshots():
    """穴馬の激走理由: 通過順と上がりから来方・材料の良し悪し・次走。朝の記録に無い材料は予想し直した行から補う。"""
    from src import review as V
    row = lambda f, no, nk, o, a: (f'<tr class="HorseList"><td>{f}</td><td>1</td><td>{no}</td><td>馬{no}</td><td>牡3</td><td>57</td><td>騎手</td><td>1:12.1</td><td></td><td>{nk}</td><td>{o}</td><td>{a}</td></tr>')   # noqa: E731
    pay = lambda c, r, y: f'<tr class="{c}"><th>x</th><td class="Result"><span>{r}</span></td><td class="Payout"><span>{y}</span></td></tr>'      # noqa: E731
    cor = lambda n, t: f'<tr><th><strong>{n}</strong>コーナー</th><td>{t}</td></tr>'                                                      # noqa: E731
    html = ('<div class="RaceData01">10:00発走 / ダ1200m (右) / 馬場:稍 </div>' + row(1, 7, 7, '30.0', '38.5') + row(2, 8, 8, '60.0', '36.0') + row(3, 1, 1, '2.0', '37.0') + ''.join(row(i + 2, i, i, str(i * 3.0), '38.0') for i in range(2, 7))
            + pay('Tansho', 7, '3,000円') + pay('Fukusho', '7 8 1', '500円<br />900円<br />110円') + cor(1, '') + cor(3, '(*2,7)<span class="fwB">1</span>,3,4,5-6,8') + cor(4, '7,2,1,3,4,5=6,8'))
    res = V.parse_result(html)
    assert res['run'][7] == {'c1': .143, 'c4': 0.0, 'q': 1, 'a': 8} and res['run'][8] == {'c1': 1.0, 'c4': 1.0, 'q': 8, 'a': 1}, res['run']
    rows = [{'馬番': n, '馬名': f'馬{n}', 'AI順位': i + 1, 'AI勝率': .2 - i * .02, 'タグ': '騎手強化' if n == 7 else ''} for i, n in enumerate([1, 2, 8, 3, 4, 5, 7, 6])]
    now = [{'馬番': 7, '想定位置': .6, '穴材料': '力上位|前走負け|この場○|休み明け'}, {'馬番': 8, '想定位置': .8, '穴材料': '芝→ダ|距離短縮'}]
    r = V.race('202606050701', {'place': '中山', 'num': 1, 'title': 'テスト'}, rows, res, None, now)
    s = '\n'.join(V.ana_list([r, {}]))
    a, b = [x for x in s.split('\n') if x.startswith('・')]
    assert '馬7' in a and '予想より前で運べた（4角1番手・上がり8位）' in a and '**力の数字が上位なのに前走で負けて人気落ち・この競馬場で走れている**' in a and '休み明け' in a and '次は割引き' in a, a
    assert '馬8' in b and '後ろから差してきた（4角8番手・上がり1位）' in b and '材料: 芝→ダート・距離短縮' in b and '次も見直せる' in b, b
    t = '\n'.join(V.text([dict(r, d='2026-12-27')], ['2026-12-27']))
    assert '穴馬の激走理由' in t and '来方: 予想より前で運べた 1頭／末脚 1頭' in t and '力の数字が上位 1/1' in t and '芝→ダート 1/1' in t and 'nan' not in t, t
    q = V.race('1', {}, rows, dict(res, run={}), None, None)                       # 通過順も材料も無い昔の形でも落ちない
    assert V._ana_lines([q]) == [] and V.ana_list([q]) and '穴馬の激走理由' not in '\n'.join(V.text([dict(q, d='2026-12-27')], ['2026-12-27']))


def test_oishii_tag():
    """💰おいしい◎: AI1番手で7〜30倍・新AIの平地・新馬戦以外だけ。"""
    import pandas as pd
    import src.race_flags as rf
    df = pd.DataFrame({'芝/ダート': ['芝'] * 5, 'AIの版': ['新'] * 5, '単勝オッズ': [7.0, 9.0, 2.0, 4.0, 5.0], 'オッズ取得': [True] * 5, '騎手': ['川田'] * 5, '新馬フラグ': [1, 0, 0, 0, 0]})
    f = lambda d: ['おいしい◎' in x for x in rf.attach_today_flags(d)['前走フラグ']]                    # noqa: E731
    assert f(df) == [True, False, False, False, False] and rf.tags_of('巻き返し|おいしい◎')[0][0] == '💰おいしい◎'
    up = lambda o: df.assign(単勝オッズ=[o, 9.0, 2.0, 4.0, 5.0])                                     # noqa: E731
    lem = df.assign(騎手=['ルメール'] + ['川田'] * 4, 単勝オッズ=[9.0, 9.0, 2.0, 4.0, 5.0])
    for d in (up(6.9), up(30.0), df.assign(AIの版='旧'), df.assign(**{'芝/ダート': '障害'}), df.assign(新馬フラグ=1), df.assign(オッズ取得=[False] + [True] * 4), lem):
        assert not any(f(d)), d


def test_result_page_parsers():
    """結果ページの読み取り（2026-12-18）。2026/03〜 db.netkeiba の書式変更で
    馬場=良・天候=晴の固定値、レース名・上りが空になっていた回帰を防ぐ。HTML は実ページの抜粋。"""
    from bs4 import BeautifulSoup
    import update_data as U

    # db.netkeiba（2026年の書式）: 先頭に空の h1、'天候 : 曇 / ダート : 稍重'、グレードはローマ数字
    db = BeautifulSoup(
        '<h1></h1><div class="data_intro"><dl class="racedata"><dd><h1>第19回カペラS(GIII)</h1>'
        '<p><diary_snap_cut><span>ダ右1200m / 天候 : 曇 / ダート : 稍重 / 発走 : 15:20</span>'
        '</diary_snap_cut></p></dd></dl><p class="smalltxt">2026年12月13日 5回中山4日目 3歳以上オープン</p></div>'
        '<table summary="ラップタイム"><tr><th>ラップ</th><td>11.7 - 10.6 - 10.8 - 11.4 - 11.9 - 12.5</td></tr>'
        '<tr><th>ペース</th><td>11.7 - 22.3 - 33.1 - 44.5 - 56.4 - 68.9 (33.1-35.8)</td></tr></table>',
        'html.parser')
    assert U._race_meta(db, '202606050411') == ('ダート', 1200, '稍重', '曇', '第19回カペラS(G3)')
    assert U._laps(db) == [11.7, 10.6, 10.8, 11.4, 11.9, 12.5]

    # db.netkeiba の特別戦: レース名にクラスが無いので条件欄から補う
    sp = BeautifulSoup(
        '<div class="data_intro"><h1>大濠特別</h1><span>芝右1800m / 天候 : 晴 / 芝 : 良</span>'
        '<p>3歳以上2勝クラス</p></div>', 'html.parser')
    assert U._race_meta(sp, '202610020509')[2:] == ('良', '晴', '大濠特別(2勝クラス)')

    # race.netkeiba の結果ページ: 天候はアイコンの title、馬場は略記
    rc = BeautifulSoup(
        '<h1 class="RaceName">カペラS <span class="Icon_GradeType Icon_GradeType3"></span></h1>'
        '<div class="RaceData01">15:20発走 /<span> ダ1200m</span> 右 / '
        '<span class="Icon_Weather02 Icon_W02" title="曇"></span><span class="Item04"> 稍</span></div>'
        '<table summary="ラップタイム"><tr><th>200m</th><th>400m</th><th>600m</th><th>800m</th></tr>'
        '<tr><td>12.3</td><td>23.5</td><td>35.4</td><td>47.0</td></tr>'
        '<tr><td>12.3</td><td>11.2</td><td>11.9</td><td>11.6</td></tr></table>', 'html.parser')
    assert U._race_meta(rc, '202606050411') == ('ダート', 1200, '稍重', '曇', 'カペラS(G3)')
    assert U._laps(rc) == [12.3, 11.2, 11.9, 11.6], '累計の行をラップと取り違えている'

    # レース名の「ダ」をダートと読まない（旧: ダービー卿CT がダート扱い）
    assert U._course('11R ダービー卿CT(GIII) 芝右 外1600m / 天候 : 晴') == ('芝', 1600)
    assert U._course('障芝 ダート3570m') == ('障害', 3570)
    assert U._course('障芝 外-内2890m / 天候 : 晴') == ('障害', 2890)
    assert U._course('第60回ステイヤーズS(GII) 芝右 内2周3600m / 天候 : 晴') == ('芝', 3600)
    assert U._course('芝直線1000m / 天候 : 晴') == ('芝', 1000)
    assert U._course('読めない文字列') == (None, None)   # 黙って既定値を返さない


def test_check_learning_data():
    """点検スクリプトが「中身の壊れたデータ」を失敗として返すこと（2026-12-18 の再発防止）。"""
    import pandas as pd
    import check_learning_data as C
    rows = []
    for i in range(60):
        rid = f'2026050101{i % 12 + 1:02d}' if i < 12 else f'20260501{i // 12 + 1:02d}{i % 12 + 1:02d}'
        good = dict(日付=f'2026/05/{i // 12 + 2:02d}', レースID=rid, 馬ID='0000000001', 競馬場='東京',
                    距離='1600', 着順='1', 単勝='3.4', 上り='34.5', 前半ペース値='12.3', 父='X',
                    **{'芝/ダート': '芝'}, 馬場=['良', '稍重'][i % 2], 天候=['晴', '曇'][i % 2],
                    レース名=['3歳未勝利', '1勝クラス', '府中S(3勝クラス)'][i % 3])
        rows.append(good)
    ok = pd.DataFrame(rows)
    e, _, _ = C.check(ok, months=0)
    assert e == [], e
    broken = ok.assign(馬場='良', 天候='晴', レース名=None, 上り=None)
    e, _, _ = C.check(broken, months=0)
    msg = ' '.join(e)
    assert '馬場' in msg and 'レース名' in msg and '上り' in msg, e
    jump = ok.copy(); jump.loc[:11, '芝/ダート'] = '障害'
    e, _, _ = C.check(jump, months=0)
    assert any('障害なのに' in x for x in e), e


def test_apply_horse_tables():
    """週次の馬テーブル差し替え: 新しい時だけ差し替え・列と型は元の表にそろう・他は不変。"""
    import pandas as pd
    from src.core_model import apply_horse_tables
    old = pd.DataFrame({'馬ID': ['0000000001'], '最新_日付': pd.to_datetime(['2026-08-23']),
                        '最新_着順': [3.0], '最新_通過': ['5-5']})
    bundle = tuple(['x'] * 7 + [old, {('0000000001', '東京', '芝'): 0.4}, {'0000000001': {'父': 'A'}}]
                   + ['y'] * 11 + [{'0000000001': 0.5}] + ['z'] * 9)
    new_csv = '馬ID,最新_日付,最新_着順,最新_通過,余分\n0000000001,2026-10-04,1,2-2,9\n0000000002,2026-10-04,5,8-7,9\n'
    tables = {'data_last_date': '2026-10-04', 'latest_horse_data_csv': new_csv,
              'horse_course': [('0000000002', '京都', 'ダート', 0.3)],
              'horse_heavy': {'0000000002': 0.2}, 'ped': {'0000000002': {'父': 'B'}}}
    b2 = apply_horse_tables(bundle, tables)
    lhd = b2[7]
    assert list(lhd.columns) == list(old.columns), '列が元の表とそろっていない'
    assert len(lhd) == 2 and lhd['最新_通過'].iloc[1] == '8-7'
    assert pd.api.types.is_datetime64_any_dtype(lhd['最新_日付'])
    assert b2[9]['0000000001']['父'] == 'A' and b2[9]['0000000002']['父'] == 'B', '血統は追記マージ'
    assert b2[0] == 'x' and b2[18] == 'y' and b2[22] == 'z', '馬テーブル以外を触った'
    # 新しくなければ差し替えない
    assert apply_horse_tables(bundle, dict(tables, data_last_date='2026-08-01')) is bundle


def test_ana_mask():
    """穴馬: 6番人気以下×AI上位5頭。追込・連闘〜中1週・オッズ未取得は外す。逃げ・先行が先。"""
    import pandas as pd
    from src.config import ana_mask, ana_order
    # 行の並び＝AI順。オッズから人気: 1.5→1 2.0→2 3.0→3 4.0→4 5.0→5 / 20以上→6番人気以下
    df = pd.DataFrame({
        '馬番':       [1,    2,    3,    4,    5,    6,    7,    8,    9,    10],
        '単勝オッズ': [30.0, 1.5,  25.0, 40.0, 50.0, 2.0,  3.0,  4.0,  5.0,  60.0],
        '脚質カテゴリ': ['差し', '逃げ', '先行', '追込', '逃げ', '先行', '差し', '差し', '差し', '逃げ'],
        '休養日数':   [28,   28,   None, 35,   7,    28,   28,   28,   28,   28],
        'オッズ取得': [True] * 10,
    })
    m = ana_mask(df)
    # 1番(AI1位・30倍・差し)=○ / 3番(先行・休養不明は外さない)=○ / 4番(追込)=× / 5番(中0週)=× / 10番(AI10位)=×
    assert m.tolist() == [True, False, True, False, False, False, False, False, False, False], m.tolist()
    assert ana_order(df, m)['馬番'].tolist() == [3, 1], '逃げ・先行を先に並べる'
    df2 = df.copy(); df2.loc[2, 'オッズ取得'] = False
    assert not ana_mask(df2).iloc[2], 'オッズ未取得は穴馬にしない'
    assert not ana_mask(df.drop(columns=['単勝オッズ'])).any()
    assert len(ana_order(df.iloc[0:0])) == 0


def test_odds_snapshot():
    """予想時点のオッズ記録: AI順の行から人気・順位を作る。トークンが無ければ保存せず False（例外を出さない）。"""
    import datetime, os
    import pandas as pd
    from src.odds_log import snapshot_rows, save_snapshot, COLUMNS
    df = pd.DataFrame({'馬番': [3, 1, 2], '馬名': ['A', 'B', 'C'], '単勝オッズ': [5.0, 2.0, 30.0],
                       'オッズ取得': [True, True, False], '勝率(AI予測)': [0.4, 0.35, 0.25],
                       '勝率(補正前)': [0.38, 0.34, 0.28], '印': ['◎', '〇', '▲'], '穴馬': ['', '', '💣']})
    rows = snapshot_rows(df, '202606010101', 'morning', datetime.datetime(2026, 6, 1, 7, 50))
    assert [r['AI順位'] for r in rows] == [1, 2, 3]
    assert [r['人気'] for r in rows] == [2, 1, 3]
    assert rows[2]['オッズ取得'] is False and rows[0]['記録時刻'] == '2026-06-01 07:50'
    assert set(rows[0]) == set(COLUMNS)
    assert snapshot_rows(None, 'x', 'pre', datetime.datetime.now()) == []
    old = os.environ.pop('HF_TOKEN', None)
    try:
        assert save_snapshot(rows, '2026-06-01', 'morning') is False
    finally:
        if old is not None:
            os.environ['HF_TOKEN'] = old


def test_prev_flags():
    """前走フラグ: 本当の前走（最新_日付）とフラグの走が一致したときだけ付く。JRAの文面を読める。"""
    import tempfile
    import pandas as pd
    import src.race_flags as rf
    from fetch_jra_events import flags_from_events
    fl = flags_from_events({'アアア': 3, 'イイイ': 10, 'ウウウ': 13},
                           ['アアア号の騎手某は，３コーナーで内側に斜行したことについて戒告。（被害馬：１０番・１３番）',
                            'ウウウ号は，発進不良〔出遅れ〕。'])
    assert fl[3][0] == {'加害'} and fl[10][0] == {'被害'} and fl[13][0] == {'被害', '出遅れ'}, fl
    with tempfile.NamedTemporaryFile('w', suffix='.csv', delete=False, encoding='utf-8') as f:
        f.write('馬ID,日付,レースID,フラグ,内容\n'
                '0000000001,2026-12-06,202606050101,展開負け強|被害,速い流れを先行して12着\n'
                '0000000002,2026-11-01,202605040101,楽逃げ好走,遅い流れを先行して1着\n'
                '0000000004,2026-12-06,202606050102,展開負け|着順負け,速い流れを先行して11着 / 11着だが勝ち馬から0.8秒差\n'
                '0000000005,2026-12-06,202606050102,着順負け,12着だが勝ち馬から0.9秒差\n'
                '0000000006,2026-08-02,202604010101,位置負け,いつもは前なのに1角12番手で10着\n')
    old = rf._PATH
    try:
        rf._PATH = f.name
        rf._CACHE.clear()
        df = pd.DataFrame({'馬ID': ['1', '0000000002', '0000000003'],
                           '最新_日付': ['2026/12/06', '2026/12/13', '2026/12/06']})
        out = rf.attach_prev_flags(df)
        # 📏着順ほど負けてない は今走が芝のときだけ（ダートでは外し、メモからも消す）
        d2 = pd.DataFrame({'馬ID': ['4', '4', '5'], '最新_日付': ['2026/12/06'] * 3,
                           '芝/ダート': ['芝', 'ダート', 'ダート']})
        o2 = rf.attach_prev_flags(d2)
        assert o2.loc[0, '前走フラグ'] == '展開負け|着順負け' and '0.8秒差' in o2.loc[0, '前走メモ'], o2
        assert o2.loc[1, '前走フラグ'] == '展開負け' and o2.loc[1, '前走メモ'] == '速い流れを先行して11着', o2
        assert o2.loc[2, '前走フラグ'] == '' and o2.loc[2, '前走メモ'] == '', o2
        assert rf.tags_of('着順負け') == [('🌀見えない不利（着差は小さい）', 'g')]
        # 🔙位置取り負け は芝・前走から120日以内だけ
        d3 = pd.DataFrame({'馬ID': ['6', '6', '6'], '最新_日付': ['2026/08/02'] * 3, '芝/ダート': ['芝', 'ダート', '芝']})
        o3 = rf.attach_prev_flags(d3.iloc[:2], race_date='2026-11-29')
        assert o3.loc[0, '前走フラグ'] == '位置負け' and o3.loc[1, '前走フラグ'] == '' and o3.loc[1, '前走メモ'] == '', o3
        assert rf.attach_prev_flags(d3.iloc[2:], race_date='2026-12-20').iloc[0]['前走フラグ'] == ''
        assert out.loc[0, '前走フラグ'] == '展開負け強|被害', out
        assert out.loc[1, '前走フラグ'] == '', '前走がフラグの走より新しいなら付けない'
        assert out.loc[2, '前走フラグ'] == ''
        assert [t[0] for t in rf.tags_of(out.loc[0, '前走フラグ'])] == ['🌀見えない不利（展開・強）'], '不利は「前走:」の文章だけで見せる'
        assert len(out) == 3 and list(out.index) == list(df.index)
    finally:
        rf._PATH = old
        rf._CACHE.clear()
        os.unlink(f.name)


def test_today_flags():
    """🏇騎手強化（乗り替わりで残差が大きく上がる）と ⚖️軽量注意（平均より2kg以上軽い）。表示専用。"""
    import tempfile
    import pandas as pd
    import src.race_flags as rf
    with tempfile.NamedTemporaryFile('w', suffix='.csv', delete=False, encoding='utf-8') as f:
        f.write('騎手,騎手ID,残差,騎乗数\nＣ．ルメ,5339,0.010,2000\n弱い騎手,9001,-0.008,1500\n普通騎手,9002,0.000,1500\n')
    old = rf._JPATH
    try:
        rf._JPATH = f.name
        rf._CACHE.clear()
        df = pd.DataFrame({'騎手': ['Ｃ．ルメール', '普通騎手', 'Ｃ．ルメ', '弱い騎手'],
                           '最新_騎手': ['弱い騎手', '弱い騎手', 'Ｃ．ルメ', 'nan'],
                           '斤量': [57, 57, 57, 54], '前走フラグ': ['展開負け', '', '', ''], '前走メモ': ''})
        out = rf.attach_today_flags(df)
        assert out.loc[0, '前走フラグ'] == '展開負け|騎手強化', out   # 4文字で照合・+0.018
        assert out.loc[1, '前走フラグ'] == '', '残差の差 +0.008 は閾値未満'
        assert out.loc[2, '前走フラグ'] == '', '同じ騎手は乗り替わりではない'
        assert out.loc[3, '前走フラグ'] == '軽量', '前走騎手不明でも軽量は付く（平均56.25より2.25軽い）'
        assert [t[0] for t in rf.tags_of('騎手強化|軽量')] == ['🏇騎手に強み（乗り替わりで強化）', '⚖️軽量注意']
    finally:
        rf._JPATH = old
        rf._CACHE.clear()
        os.unlink(f.name)


def test_today_flags_area_jockey():
    """🏅腕で人気薄（上位10%騎手×8番人気以下）と 🚚関東馬の西遠征（美浦×京都・阪神・中京）。表示専用。"""
    import tempfile
    import pandas as pd
    import src.race_flags as rf
    with tempfile.NamedTemporaryFile('w', suffix='.csv', delete=False, encoding='utf-8') as f:
        f.write('騎手,騎手ID,残差,騎乗数\n岩田望来,1174,0.0107,2625\n普通騎手,9002,0.000,1500\n')
    old = rf._JPATH
    try:
        rf._JPATH = f.name
        rf._CACHE.clear()
        n = 10
        df = pd.DataFrame({'騎手': ['普通騎手'] * n, '最新_騎手': ['普通騎手'] * n, '斤量': [57] * n,
                           '単勝オッズ': [2, 3, 4, 5, 6, 8, 10, 20, 30, 50], 'オッズ取得': [True] * n,
                           '所属': ['栗東'] * n, '競馬場': ['阪神'] * n, '前走フラグ': '', '前走メモ': ''})
        df.loc[0, '騎手'] = '岩田望来'          # 1番人気: 付かない
        df.loc[8, '騎手'] = '岩田望来'          # 9番人気: 付く
        df.loc[9, ['騎手', 'オッズ取得']] = ['岩田望来', False]   # オッズ未取得: 付かない
        df.loc[3, '所属'] = '美浦'
        df.loc[7, '所属'] = '美浦'               # AI8位・8番人気: 買う候補ではないので付けない
        out = rf.attach_today_flags(df)
        assert out.loc[0, '前走フラグ'] == ''
        assert out.loc[8, '前走フラグ'] == '腕人気薄', out
        assert out.loc[9, '前走フラグ'] == ''
        assert out.loc[3, '前走フラグ'] == '西遠征'
        assert out.loc[7, '前走フラグ'] == ''
        df2 = df.assign(競馬場='中山')
        assert rf.attach_today_flags(df2).loc[3, '前走フラグ'] == '', '中山の美浦馬は遠征ではない'
        assert [t[0] for t in rf.tags_of('腕人気薄|西遠征')] == ['🏇騎手に強み（腕のわりに人気薄）', '🚚関東馬の西遠征']
    finally:
        rf._JPATH = old
        rf._CACHE.clear()
        os.unlink(f.name)


def test_track_bias():
    """馬場の偏り（2026-12-22）: 外が走れた日は外枠の勝率が上がる・合計1・2つ前のレースまでしか使わない。"""
    import pandas as pd
    import numpy as np
    from src import track_bias as T
    n = 10
    p = np.full(n, 1 / n)
    uma, crm = np.arange(1, n + 1), np.full(n, .5)
    q = T.apply(p, {'F': 0., 'G': .1}, crm, uma)
    assert abs(q.sum() - 1) < 1e-9 and all(np.diff(q) > 0), q
    q = T.apply(p, {'F': -.1, 'G': 0.}, np.linspace(0, 1, n), uma)
    assert all(np.diff(q) < 0), '前が有利なら前に行く馬の勝率が上がる'
    assert np.allclose(T.apply(p, {'F': 0., 'G': 0.}, crm, uma), p), '偏りが無ければ勝率は変わらない'
    L = T.level({'F': 0., 'G': .2})
    assert L['lg'] == 2 and '外' in L['gt'] and L['lf'] == 0
    # コースの癖の残り（v2026-12-26c）: 中山の芝だけ、内と前を上げる。ほかは0
    d = T.fixed('中山', 0, np.full(n, .5), uma)
    assert all(np.diff(d) < 0) and abs(d.sum()) < 1e-9 and abs(d[0] - .11) < 1e-9, d
    assert all(np.diff(T.fixed('中山', 0, np.linspace(0, 1, n), np.full(n, 5))) < 0)
    assert not T.fixed('中山', 1, crm, uma).any() and not T.fixed('東京', 0, crm, uma).any()
    # 当日のレースは「今のレース番号−2」まで
    runs = pd.DataFrame([{'rid': '202606010199', '日付': pd.Timestamp('2026-12-01'), '場': '中山', 'sf': 1, '馬番': i + 1, '頭数': n,
                          'c1': i / 9, 'RT': 0., 'RTp': .1 * i, '着順': i + 1} for i in range(n)])
    st = {'runs': runs}
    s = T.race_sums(runs).iloc[0]
    days = {f'2026060101{r:02d}': {'d': '2026-12-20', 'v': '中山', 's': 1, 'R': r, 'sum': [float(s[c]) for c in s.index if c in ('a', 'b', 'c', 'e')]}
            for r in range(1, 8)}
    try:
        b = T.bias_of(st, days, '2026-12-20', '中山', 1, 7)
    except KeyError as e:
        raise AssertionError(f'結果の形が変わった: {e}')
    assert b['today'] == 5, b


def test_evening_material():
    """夕刊の材料: 朝の◎の答え合わせは外れも数え、◎が替わったレースを出す。"""
    import pandas as pd
    from src import evening as E
    df = pd.DataFrame({'馬番': [2, 1], '馬名': ['ビー', 'エー'], '印': ['◎', '〇'], '勝率(AI予測)': [.6, .4], '単勝オッズ': [3., 2.], '馬場': ['重', '重']})
    mk = lambda rid, num: {'rid': rid, 'place': '中山', 'num': num, 'df': df, 'time': '15:00', 'title': '', 'track': 'ダート'}     # noqa: E731
    pk = E.picks([mk('1', '1'), mk('2', '2'), mk('3', '11')], '2026-12-20')
    top = lambda no: [{'no': no, 'f': 1, 'nm': 'x', 'nk': 3, 'w': 1, 'c1': 1, 'c4': 1}]                                       # noqa: E731
    days = {'1': {'top': top(2), 'tan': {'2': 300}, 'fuk': {'2': 130}}, '2': {'top': top(1), 'tan': {'1': 200}, 'fuk': {'1': 110}}}
    s = E.score(pk, days)
    assert (s['n'], s['win'], s['tan'], s['fuk']) == (2, 1, 150, 65), s
    assert [r['rk'] for r in s['rows']] == [1, 2]
    now = mk('3', '11')
    now['df'] = df.iloc[::-1].assign(**{'勝率(AI予測)': [.55, .45], '馬場': '不良'}).reset_index(drop=True)
    m = E.moves(pk, [now])
    assert len(m) == 1 and m[0]['chg'] and m[0]['x'] == '1番エー' and '重から不良' in m[0]['why'], m


def test_cushion():
    """クッション値: その日の一番新しい値を読み、無ければ前日、古い開催は出さない。"""
    from src import evening as E
    u = lambda t, x: f'<div class="unit"><div class="time">{t}</div>\n<div class="cushion">{x}</div></div>'                   # noqa: E731
    h = ('<div id="rcA" title="中山">' + u('12月26日（土曜）7時00分', '8.0') + u('12月25日（金曜）10時30分', '7.7') + '</div><div id="rcB" title="阪神">'
         + u('12月25日（金曜）10時00分', '9.1') + '</div><div id="rcC" title="中京">' + u('12月20日（日曜）6時30分', '10.1') + '</div>')
    g = E.parse_cushion(h, '2026-12-26')
    assert set(g) == {'中山', '阪神'} and g['中山'] == {'v': '中山', 'x': 8.0, 'a': 9.6, 'w': 'かなり柔らかめ', 't': '今日7時00分'}, g
    assert g['阪神']['w'] == 'ふつう' and g['阪神']['t'].startswith('前日')
    assert E.parse_cushion('', '2026-12-26') == {} and set(E.parse_cushion(h, '2026-12-27')) == {'中山'}
    assert '前日7時00分' == E.parse_cushion(h, '2026-12-27')['中山']['t']


def test_sports_view():
    """朝刊: 2つの見た目が入り、置き換え忘れの目印が残っていない。夕刊は題字が変わる。"""
    import pandas as pd
    import re as _re
    from src.reports import generate_pdf_report
    df = pd.DataFrame({'枠番': [1, 2], '馬番': [1, 2], '馬名': ['エー', 'ビー'], '印': ['◎', '〇'], '勝率(AI予測)': [.6, .4], '複勝率(AI予測)': [.9, .8],
                       '単勝オッズ': [2., 3.], '期待値': [1.2, 1.2], '騎手': ['山田', '田中'], '斤量': [57.0, 55.0]})
    r = [{'df': df, 'place': '中山', 'num': 1, 'title': 'テスト', 'time': '10:00', 'track': 'ダート', 'dist': '1200', 'date': '2026-12-20', 'rid': '1',
          'confidence': '', 'pace': '', 'topics': [], 'reco': ''}]
    for ed, ja in (('morning', '朝刊'), ('evening', '夕刊')):
        h = generate_pdf_report(r, edition=ed).decode('utf-8')
        assert f'<title>keiba-ebye {ja} ' in h and 'data-view="std"' in h and 'function buildSports' in h
        assert not _re.search(r'__[A-Z_0-9]{3,}__', h), _re.search(r'__[A-Z_0-9]{3,}__', h).group()
        assert '"wk": 1' in h and '"j": "山田"' in h
        # ページは4つに分かれ、下のタブで替える（v2026-12-23g）
        for pg in ('front', 'race', 'bets', 'read'):
            assert f'data-p="{pg}"' in h and f'data-pg="{pg}"' in h, pg
        for i in ('sports', 'summary', 'memo', 'main', 'bets', 'rtab', 'special', 'r-story', 'r-baba', 'r-ppl', 'st-std', 'tabs'):
            assert h.count(f' id="{i}"') == 1, i


def test_danger_favorites():
    """危険な人気馬（2026-12-22 改定）: 1〜3番人気 × (AI6位以下 or 美浦の馬が京都・阪神・中京)。"""
    import pandas as pd
    from src.insights import danger_reasons, danger_favorites
    n = 12
    odds = [13, 6, 7, 8, 3.0, 2.0, 11, 12, 9, 10, 4.0, 50]  # AI順に並んだ表。AI5位=2人気（付かない）・AI6位=1人気（付く）
    df = pd.DataFrame({'馬番': range(1, n + 1), '馬名': [f'H{i}' for i in range(n)], '単勝オッズ': odds,
                       'オッズ取得': [True] * n, '所属': ['栗東'] * n, '競馬場': ['阪神'] * n})
    df.loc[0, '所属'] = '美浦'          # AI1位・13倍 → 人気でないので付かない
    df.loc[10, 'オッズ取得'] = False    # オッズ未取得 → 付かない
    r = danger_reasons(df)
    assert r[4] == '' and r[5] == 'AI6位', r
    assert r[0] == '' and r[10] == '' and r[11] == ''
    df2 = df.copy(); df2.loc[1, ['単勝オッズ', '所属']] = [1.5, '美浦']   # AI2位・1人気・美浦×阪神
    assert danger_reasons(df2)[1] == '関東馬の西遠征'
    assert danger_reasons(df2.assign(競馬場='中山'))[1] == ''
    assert [x[3] for x in danger_favorites(df)] == ['AI6位']


def test_win5_plan():
    """WIN5: ページの読み取り・点数上限の中で的中確率の積を最大にする買い目（表示専用）。"""
    import numpy as np
    import pandas as pd
    from src.win5 import parse_win5_page, make_plan, build_win5, win5_html, _yen
    html = ('<a href="?race_id=202606050610">a</a><a href="?race_id=202609050610">b</a><a href="?race_id=202607040611">c</a>'
            '<a href="?race_id=202606050611">d</a><a href="?race_id=202609050611">e</a>'
            '<p>先週までの キャリーオーバー 2億6716万3960円</p><p>対象レース 1レース 2レース 3レース 4レース 5レース レース '
            '中山10R 北総S 阪神10R ベテルギウスS 中京11R コールドムーンS 中山11R ディセンバーS 阪神11R 朝日杯FS 勝ち馬 -</p>'
            '<p>（締切 14:40）（締切 14:35）</p>')
    info = parse_win5_page(html)
    assert info['rids'][2] == '202607040611' and info['co'] == 267163960 and info['deadline'] == '14:35', info
    assert info['races'][4] == '阪神11R 朝日杯FS'
    assert _yen('3億4019万8740円') == 340198740
    legs = [[(i + 1, f'h{i}', p, 1 / p, '') for i, p in enumerate(ps)] for ps in
            ([0.5, 0.3, 0.2], [0.2] * 5, [0.4, 0.4, 0.2], [0.25] * 4, [0.6, 0.3, 0.1])]
    for b in (16, 64, 256):
        pl = make_plan(legs, b)
        assert pl['points'] <= b and pl['points'] == np.prod([len(x) for x in pl['picks']])
        want = np.prod([sum(r[2] for r in lg if r[0] in pk) for lg, pk in zip(legs, pl['picks'])])
        assert abs(pl['prob'] - want) < 1e-9
    assert make_plan(legs, 1)['points'] == 1
    rl = [{'rid': r, 'df': pd.DataFrame({'馬番': [1, 2, 3], '馬名': list('abc'), '勝率(AI予測)': [0.5, 0.3, 0.2],
                                         '単勝オッズ': [2.0, 3.5, 6.0], '印': ['◎', '〇', '▲']})} for r in info['rids']]
    w = build_win5(info, rl)
    assert w and len(w['plans']) == 2 and w['honmei_band'] == '堅い組' and len(w['judge']) == 5
    assert 'WIN5' in win5_html(w)
    assert build_win5(info, rl[:4]) is None, '5レース揃わなければ出さない'
    # 2026-12-19l: AI勝率と朝のオッズを半々（幾何平均）。AI が推す人気薄は、AI だけより下がり、オッズだけより上がる
    from src.win5 import _legs
    df = pd.DataFrame({'馬番': [1, 2, 3], '馬名': list('abc'), '勝率(AI予測)': [0.2, 0.6, 0.2],
                       '単勝オッズ': [1.5, 20.0, 5.0], '印': ['', '◎', '']})
    lg = _legs([df])[0]
    pb = {r[0]: r[2] for r in lg}
    pm2 = (1 / 20) / (1 / 1.5 + 1 / 20 + 1 / 5)
    assert pm2 < pb[2] < 0.6 and abs(sum(pb.values()) - 1) < 1e-9, pb
    assert {r[0]: r[5] for r in lg}[2] == 0.6, 'AI勝率も持つ'
    df2 = df.assign(単勝オッズ=[np.nan, np.nan, 5.0])
    assert [r[2] for r in _legs([df2])[0]] == sorted([0.6, 0.2, 0.2], reverse=True), 'オッズが足りなければ AI だけ'


def test_grade_notes():
    """重賞ガイド（表示専用）: G1〜G3 だけ・過去の回は名前の揺れ（朝日杯FS / 朝日フューチュリティ）を越えて拾う。"""
    import pandas as pd
    from src.grade_notes import build_grade_notes, past_editions, _norm
    assert _norm('第77回朝日フューチュリティ(G1)') == '朝日フューチュリティ'
    eds = past_editions('朝日杯FS(G1)', '2026-12-20', '芝', 1600)
    assert eds and all('朝日' in e['name'] for e in eds), eds
    df = pd.DataFrame({'馬番': [1, 2, 3], '馬名': list('abc'), '印': ['◎', '〇', '▲'], '勝率(AI予測)': [0.5, 0.3, 0.2],
                       '単勝オッズ': [2.0, 3.5, 6.0], '競馬場': '阪神', '芝/ダート': '芝', '距離': 1600.0,
                       '想定ゾーン': ['逃げ', '中団', '後方'], '想定隊列順': [1, 2, 3]})
    g = build_grade_notes(df, {'title': '朝日杯FS(G1)', 'place': '阪神', 'date': '2026-12-20', 'pace': '【スローペース濃厚】'})
    assert g and len(g['horses']) == 3 and g['trend'] and any('逃げ候補' in x for x in g['pace']), g
    assert build_grade_notes(df, {'title': '2歳未勝利', 'place': '阪神'}) is None


def test_jump_flags():
    """障害のタグ（表示専用）: 2〜3戦目・初障害・平地2勝以上・休み明け・7歳以上。障害でなければ付けない。"""
    import pandas as pd
    from src.race_flags import jump_flags, attach_today_flags
    df = pd.DataFrame({'馬ID': ['2015100744', '9999999999', '2016100550', '2015102942'], '芝/ダート': '障害', '競馬場': '中山',
                       '年齢': [5, 4, 5, 8], '休養日数': [30, 40, 30, 30],
                       '最新_日付': ['2020-01-01'] * 4, '最新_芝ダート': ['障害', '芝', '障害', '障害']})
    f = jump_flags(df)
    assert f[0] == ['障害2〜3戦目'], f
    assert f[1] == ['初障害'] and '平地2勝' in f[2] and f[3] == ['障害7歳'], f
    df2 = df.assign(年齢=[5, 4, 5, 5], 休養日数=[30, 40, 30, 30])
    assert jump_flags(df2)[3] == ['障害2〜3戦目']
    assert jump_flags(df.assign(**{'芝/ダート': '芝'})) == [[], [], [], []]
    out = attach_today_flags(df)
    assert '障害2〜3戦目' in out['前走フラグ'].iloc[0]
    # コース別: 7歳以上は中山・京都だけ、2〜3戦目は中山・京都・阪神・小倉だけ
    assert jump_flags(df.assign(競馬場='中山'))[3] == ['障害7歳']
    assert jump_flags(df.assign(競馬場='新潟'))[3] == [] and jump_flags(df.assign(競馬場='新潟'))[0] == []
    assert jump_flags(df.assign(競馬場='小倉'))[3] == ['障害2〜3戦目']   # 小倉では7歳以上は注意にしない


def test_jra_ai_no_odds_and_contract():
    """新AIの特徴量にオッズ・人気が無い／特徴量の束に漏れが無い／クラス名の読み取り／ラベルの新しい基準。"""
    from src import jra_ai as J
    from src.utils import classify_race_class as C
    from src.config import race_label
    from src.scraper import grade_from_icons
    assert not [f for f in J.FEATS if 'オッズ' in f or '人気' in f or 'odds' in f.lower()]
    assert not [f for f in J.FEATS if (f[2:] if f[:2] in ('z_', 'k_') else f) not in J._FAM_OF], '根拠の束に無い特徴量がある'
    assert [C(x) for x in ('若駒S(L)', '太宰府特別(2勝)', 'アクアラインS(3勝)', 'CBC賞(G3)', '有馬記念(G1)', '2歳未勝利')] == [6, 3, 4, 7, 9, 1]
    assert race_label(.40, .15, new_ai=True)[:2] == ('勝負', True) and race_label(.40, .30, new_ai=True)[:2] == ('勝負', False)
    assert race_label(.30, .10, new_ai=True)[0] == '通常' and race_label(.15, .10, new_ai=True)[0] == '回避'
    assert grade_from_icons('<span class="Icon_GradeType Icon_GradeType1"></span>') == 'G1' and grade_from_icons('') == ''


def test_jra_ai_v2_no_leak():
    """v2の材料（相手のその後・1角の位置・前走の流れ）は、そのレース自身と同じ日以後の結果を使わない。"""
    import numpy as np
    import pandas as pd
    from src import jra_ai as J
    # A が 1/1 に B・C と走り、次に 3/1 に走る。B の次走が 2/1 なら数え、3/1（同じ日）や 4/1 なら数えない
    def aft(day_b):
        r = pd.DataFrame([('r1', '2026-01-01', 'A', 0, .0, 3, 3), ('r1', '2026-01-01', 'B', 0, .0, 2, 3), ('r1', '2026-01-01', 'C', 0, .0, 1, 3),
                          ('r2', day_b, 'B', 0, .4, 1, 8), ('r3', '2026-03-01', 'A', 0, .0, 5, 8)], columns=['rid', '日付', '馬ID', 'sf', 'inc', '着順', '頭数'])
        r['日付'] = pd.to_datetime(r['日付'])
        r['RP1'] = r['RP2'] = 0.0
        r = r.sort_values(['馬ID', '日付', 'rid']).reset_index(drop=True)
        o = J.aftermath(r, r)
        return o[(o['馬ID'] == 'A') & (o['rid'] == 'r3')].iloc[0]
    assert abs(aft('2026-02-01')['aft1'] - .2) < 1e-9 and aft('2026-02-01')['aftn'] == 1          # .4 ÷ 相手2頭
    assert aft('2026-03-01')['aft1'] == 0 and aft('2026-04-01')['aft1'] == 0 and aft('2026-04-01')['aftn'] == 0
    # 位置のモデルの材料に、そのレースの1角の位置・着順・流れが入っていない
    assert not set(J.PF) & {'c1', 'c4', '着順', 'pz', 'dv', 'RTp', 'TF', 'inc'} and not set(J.FEATS) & {'c1', 'c4', '着順', 'pz', 'dv', 'RTp', 'TF', 'inc', 'upx'}
    d = pd.DataFrame({'rid': ['x'] * 4, 'RT': [0., 0, 0, 0]})
    o = J.add_pos(d, [.1, .3, .2, .9])
    assert o['ppk'].tolist() == [1, 3, 2, 4] and abs(o['ppgap'].iloc[0] - .1) < 1e-9 and abs(o['ppgap'].iloc[3] + .8) < 1e-9


def test_jra_pos():
    """1角の位置の予想（表示専用）: 本番の作り方が学習と同じ値・その日の結果を覗かない・オッズなし・🏃のタグ・読めないときは今までどおり。"""
    import numpy as np
    import pandas as pd
    from src import jra_ai as J, jra_pos as P, race_flags as rf
    rng, rows = np.random.default_rng(0), []
    for i, day in enumerate(pd.date_range('2025-01-04', periods=16, freq='7D')):
        for r in range(2):
            n = 7 + r
            c = rng.permutation(n) / (n - 1)
            for k in range(n):
                rows.append(dict(rid=f'{i:02d}{r}', 日付=day, 馬ID=f'h{r}{k}', 馬番=float(k + 1), 頭数=n, 場='中山', sf=i % 2, dB=1, 距離=1600., c1=c[k],
                                 騎手=f'j{rng.integers(6)}', 調教師=f't{k % 4}', 父=f's{k % 3}', pz=rng.normal(), pin=(k + 1) / n, Jnew=float(rng.integers(2))))
    d = pd.DataFrame(rows)
    d.loc[5, 'c1'] = np.nan                                                             # 競走中止
    for c in set(J.PF + P.MORE) - set(d.columns) - {'ven', 'nf', 'nf1', 'z_c1mean', 'k_c1mean', 'z_c1min', 'k_c1min'}:
        d[c] = rng.normal(size=len(d))
    t, _ = P.history(d)
    last = d['日付'].max()
    st = P.history(d[d['日付'] < last])[1]
    for _, x in t[t['日付'] == last].groupby('rid'):
        e = d[d['rid'] == x['rid'].iloc[0]].sample(frac=1, random_state=1).assign(c1=np.nan, pz=np.nan)     # 行順がばらばら・結果は無い
        a, b = P._design(P.online(e, st, last)), P._design(x).set_index(x['馬番'])
        assert np.allclose(a.values, b.loc[e['馬番']].values, atol=1e-4, equal_nan=True), [c for c in P.FEATS if not np.allclose(a[c], b.loc[e['馬番'], c], atol=1e-4, equal_nan=True)]
    new = d[d['日付'] == last].head(7).assign(馬ID='新', 騎手='新', 調教師='新', 父='新')      # 表に無い馬・人でも落ちない
    assert P.online(new, st, last)['EN'].eq(0).all()
    assert not [f for f in P.FEATS if 'オッズ' in f or '人気' in f] and not set(P.FEATS) & {'c1', 'c4', '着順', 'pz', 'er', 'es', 'le'}
    assert P.to_front([.6, .6, .3, float('nan'), .45], [.3, .4, .2, .1, .39]) == [True, False, False, False, True]
    q = pd.DataFrame({'芝/ダート': ['芝'] * 3, 'AIの版': ['新'] * 3, '前へ': [False, True, None]})
    f = lambda z: ['前へ' in x.split('|') for x in rf.attach_today_flags(z)['前走フラグ']]                    # noqa: E731
    assert f(q) == [False, True, False] and not any(f(q.assign(AIの版='旧'))) and not any(f(q.drop(columns='前へ')))
    assert rf.tags_of('前へ') == [('🏃今回は前に行けそう', 'g')]


def test_jra_ai_recent_tables():
    """v3 の「最近ほど重く見る表」: 前日までしか使わない・同じ日の結果は入らない・本番の引き方が学習と同じ・騎手の調子の数え方。"""
    import numpy as np
    import pandas as pd
    from src import jra_ai as J
    rows = []
    for i, d in enumerate(pd.date_range('2025-01-04', periods=12, freq='7D')):
        for k in range(6):
            rows.append(dict(rid=f'r{i:02d}', 日付=d, 馬ID=f'h{k}', 騎手=f'j{k}', 調教師=f't{k % 2}', 父='S', sf=0, jp=0, dbt=0,
                             RT=.1 * k, res=0.0, 着順=float((k + i) % 6 + 1)))
    x = pd.DataFrame(rows)
    x['ew'], x['e3'] = J.over_expected(x)
    assert abs(x.groupby('rid')['ew'].sum()).max() < 1e-9 and abs(x.groupby('rid')['e3'].sum()).max() < 1e-9
    y, last = J._decay_history(x.copy())
    assert (y.loc[y['日付'] == y['日付'].min(), list(J.DTABLES)] == 0).all().all()                    # 初日は前が無い
    # 最後の日の結果を変えても、その日の値は変わらない
    x2 = x.copy()
    m = x2['日付'] == x2['日付'].max()
    x2.loc[m, ['ew', 'e3', 'res']] = 9.0
    y2 = J._decay_history(x2)[0]
    assert np.allclose(y.loc[m, list(J.DTABLES)], y2.loc[m, list(J.DTABLES)])
    # 前日までの表から本番の引き方をした値 = 学習側の値
    e = x[m].drop(columns=['ew', 'e3']).copy()
    q = J._decay_lookup(e, J._decay_history(x[~m].copy())[1], int((x['日付'].max() - J.DAY0).days))
    assert np.allclose(q[list(J.DTABLES)].astype(float).values, y.loc[m, list(J.DTABLES)].values)
    assert set(J.DTABLES) <= set(J.FEATS) and all(J._FAM_OF.get(n) in ('騎手', '厩舎', '血統') for n in J.DTABLES)
    f = J.jockey_form({'runs': x}, ['j0', '知らない人'], x['日付'].max())
    assert f[1] is None and f[0]['n'] == 8 and f[0]['t'] == int(((x['騎手'] == 'j0') & (x['着順'] <= 3) & ~m & (x['日付'] >= x['日付'].max() - pd.Timedelta(days=60))).sum())


def test_jockey_box():
    """乗れてる騎手: 30鞍未満は出さない・今日いちばん勝率の高い騎乗馬・多く来ている順。"""
    import pandas as pd
    from src import paper
    f = lambda n, t, x: {'n': n, 'w': 1, 't': t, 'x': x}                                             # noqa: E731
    mk = lambda R, js, ps: {'place': '中山', 'num': R, 'df': pd.DataFrame({'馬番': range(1, 5), '馬名': [f'{R}ウマ{i}' for i in range(4)], '騎手': js,   # noqa: E731
        '勝率(AI予測)': ps, '騎手の調子': [f(100, 40, 30.), f(20, 15, 5.), f(60, 10, 15.), None]})}
    b = paper.jockey_box([mk(1, list('ABCD'), [.2, .3, .1, .4]), mk(2, list('ABCD'), [.5, .3, .1, .1])])
    assert [x['j'] for x in b] == ['A'] and b[0]['k'] == 2 and b[0]['rc'] == '中山2R' and b[0]['p'] == 50 and 'ウマ0' in b[0]['m']


def test_tickets():
    """馬券の組み立て: 確率の合計・券種の当たり方・見送り・文章。"""
    import numpy as np
    from src import tickets as K
    p = np.array([.4, .2, .12, .1, .08, .06, .04])
    P = K.order_probs(p)
    assert abs(P.sum() - 1) < 1e-9 and np.allclose(P.sum((1, 2)), p)
    assert abs(sum(K.combo_prob(P, '複勝', (i,)) for i in range(7)) - 3) < 1e-9
    assert abs(sum(K.combo_prob(P, '馬連', (i, j)) for i in range(7) for j in range(i)) - 1) < 1e-9
    assert K.any_prob(P, 'ワイド', [(0, 1), (0, 2)]) < K.combo_prob(P, 'ワイド', (0, 1)) + K.combo_prob(P, 'ワイド', (0, 2))
    nos = [7, 3, 5, 1, 2, 4, 6]
    t = K.build(p, nos)
    assert t['go'] and t['kind'] == '馬連' and t['pts'] == [[3, 7]] and 0 < t['hit'] < 1
    t = K.build([.5, .15, .1, .1, .05, .05, .05], nos)
    assert t['kind'] == '馬連' and t['pts'] == [[3, 7], [5, 7]] and K.pts_text('馬連', t['pts']) == '7軸 相手3・5（2点）'
    t = K.build([.16] * 6 + [.04], nos)
    assert t['go'] and len(t['pts']) == 1 and not any(k == '複勝' for k, _, _ in K.PLAN.values())
    t = K.build(p, nos, unraced=True)
    assert not t['go'] and '見送り' in K.text(t) and K.build([.5, .5], [1, 2]) == {}


def test_lemaire_long():
    """🧢ルメール騎手の単勝8〜30倍: 注意タグが付き、🎯💥から外れる。勝率・並びは変わらない。オッズ未取得・8倍未満・ほかの騎手には付かない。"""
    import pandas as pd
    from src import tickets as K
    from src.race_flags import attach_today_flags, lemaire_long, tags_of
    assert lemaire_long(['ルメール', 'ルメール', 'ルメール', '武豊', None], [14.1, 7.9, 30.0, 14.1, None]) == [True, False, False, False, False]
    p = [.35, .2, .15, .10, .10, .06, .04]
    df = pd.DataFrame({'馬番': range(1, 8), '馬名': [f'ウマ{i}' for i in range(7)], '勝率(AI予測)': p, '複勝率(AI予測)': p, '単勝オッズ': [2.2, 4.0, 6.0, 21.0, 9.0, 25.0, 90.0], 'オッズ取得': True,
                       '芝/ダート': '芝', '新馬フラグ': 0., '騎手': ['武豊'] * 3 + ['ルメール'] + ['武豊'] * 3, '斤量': 56., '競馬場': '中山'})
    a = attach_today_flags(df)
    assert [i for i, f in enumerate(a['前走フラグ']) if 'ルメ人気薄' in f] == [3] and ('🧢ルメールの人気薄', 'w') in tags_of(a['前走フラグ'].iloc[3])
    assert list(a['勝率(AI予測)']) == p and K.from_df(df)['val']['no'] != 4 and K.from_df(df.assign(騎手='武豊'))['val']['no'] == 4
    assert not any('ルメ人気薄' in f for f in attach_today_flags(df.assign(オッズ取得=False))['前走フラグ'])


def test_value_bet():
    """一発: 勝率×オッズ最大の馬・狙い撃ちの基準・当たる見込みは市場寄り・新馬戦/障害/オッズ不足では出さない。"""
    import numpy as np
    import pandas as pd
    from src import tickets as K
    p = [.35, .2, .15, .10, .10, .06, .04]
    o = [2.2, 4.0, 6.0, 21.0, 9.0, 25.0, 90.0]
    nm = [f'ウマ{i}' for i in range(7)]
    v = K.value_bet(p, range(1, 8), nm, o[:3] + [20.0] + o[4:])
    assert v['no'] == 4 and not v['star'] and v['close'] < 20 and v['hit'] < .10 and '締切の想定は' in K.value_note(v), v      # 今の20倍なら期待値2.0だが、締切までに売れる分で届かない
    v = K.value_bet(p, range(1, 8), nm, o[:3] + [29.0] + o[4:])
    assert v['no'] == 4 and v['star'] and abs(v['floor'] - 20) < 1e-9 and 20 < v['close'] < 29, v
    assert '20.0倍以上' in K.value_note(v) and 'AIの勝率は10%' in K.value_note(v)
    c = K.closing_share(p, [1 / x for x in o])
    assert abs(c.sum() - 1) < 1e-9 and c[0] > (1 / o[0]) / sum(1 / x for x in o) and c[6] < c[5]
    o = o[:3] + [29.0] + o[4:]
    w = K.value_bet(p, range(1, 8), nm, [2.2, 4.0, 6.0, 12.0, 9.0, 25.0, 90.0])
    assert w['no'] == 6 and not w['star'] and '買い' not in K.value_note(w)              # 勝率8%未満は狙い撃ちにしない
    assert K.value_bet(p, range(1, 8), nm, [2.2, 4.0] + [np.nan] * 5) == {}
    df = pd.DataFrame({'馬番': range(1, 8), '馬名': nm, '勝率(AI予測)': p, '複勝率(AI予測)': p, '単勝オッズ': o, 'オッズ取得': True, '芝/ダート': '芝', '新馬フラグ': 0.})
    t = K.from_df(df)
    assert t['val']['no'] == 4 and '🎯狙い撃ち: 単勝 4番ウマ3（29.0倍）' in K.text(t) and K.text(t).startswith('本線は見送り。ワイドのオッズが')
    assert not K.from_df(df.assign(新馬フラグ=1.), True).get('val') and not K.from_df(df.assign(**{'芝/ダート': '障害'})).get('val')
    t = K.from_df(df.assign(新馬フラグ=[1.] + [0.] * 6), True)                             # 初出走が1頭だけなら本線は見送り・一発は出す
    assert not t['go'] and t['val'] and '狙い撃ち' in K.text(t)
    assert not K.from_df(df.assign(オッズ取得=[True] * 3 + [False] * 4)).get('val')
    assert not K.from_df(df, True, debut=True).get('val') and K.label(dict(v, star=False, o=2.2)) == '👍素直に'


def test_wide_partner():
    """本線の相手: ワイドのオッズが高すぎる組を選ぶ・欠けたら使わない・初出走がいても買う・新馬戦と障害では使わない。"""
    import numpy as np
    import pandas as pd
    from src import tickets as K
    p = np.array([.36, .15, .13, .12, .10, .08, .06])
    o = 1 / p * .8
    nos = [7, 3, 5, 1, 2, 4, 6]
    T = K.order_probs(p)
    base = {}
    for i in range(7):
        for j in range(i + 1, 7):
            x = .775 / K.combo_prob(T, 'ワイド', (i, j))
            base[tuple(sorted((nos[i], nos[j])))] = (x, x * 1.1)
    alt = dict(base)
    alt[(5, 7)] = (base[(5, 7)][0] * 1.6, base[(5, 7)][1] * 1.6)            # ▲のワイドだけ割高に付いている
    w = K.wide_pick(p, p, nos, alt)
    assert w['pts'] == [[5, 7]] and w['j'] == 2 and .06 <= w['hit'] < .5 and w['ev'] >= K.WIDE_EV and abs(w['ev'] - w['hit'] * w['close']) < 1e-9 and w['close'] < w['pay'][0], w
    b = K.wide_pick(p, p, nos, base)
    assert b and b['ev'] < K.WIDE_EV
    assert K.wide_pick(p, p, nos, {k: v for k, v in list(alt.items())[:10]}) == {}
    df = pd.DataFrame({'馬番': nos, '馬名': [f'ウマ{i}' for i in range(7)], '勝率(AI予測)': p, '複勝率(AI予測)': p, '単勝オッズ': o, 'オッズ取得': True, '芝/ダート': '芝', '新馬フラグ': 0.})
    t = K.from_df(df, wide=alt)
    assert t['go'] and t['kind'] == 'ワイド' and t['pts'] == [[5, 7]] and '◎と▲' in t['why'] and 'いまのオッズ' in K.text(t) and '締切の想定は' in K.text(t), K.text(t)
    t0 = K.from_df(df, wide=base)                                               # 期待値が足りないレースは見送り（いちばんましな組は書く）
    assert not t0['go'] and t0['kind'] == '見送り' and 'いちばんましな ワイド' in K.text(t0) and t0['cand'], K.text(t0)
    assert K.from_df(df, True, wide=alt)['go'] and not K.from_df(df, True, debut=True, wide=alt)['go']
    x, y = K.from_df(df), K.from_df(df.assign(**{'芝/ダート': '障害'}), wide=alt)
    assert not x['go'] and 'そろっていなくて' in x['why'] and not y['go'] and '障害' in y['why']
    from src.reports import generate_pdf_report
    df = df.assign(印='', 期待値=1.)
    df.attrs['馬券'] = t
    import datetime
    from src.odds_log import snapshot_rows
    q = snapshot_rows(df, '1', 'pre', datetime.datetime(2026, 12, 26))
    assert q[0]['本線'].startswith('ワイド 5-7 ') and q[1]['本線'] == '' and q[0]['一発'] and q[0]['本線候補'].startswith('5-7 ') and q[0]['本線候補'].count(' ') == 4, q[0]
    df.attrs['馬券'] = t0
    q = snapshot_rows(df, '1', 'pre', datetime.datetime(2026, 12, 26))
    assert q[0]['本線'] == '' and q[0]['本線候補'] and q[1]['本線候補'] == ''
    from track_report import cand_moves
    c = q[0]['本線候補'].split(' ')
    a, b = sorted(map(int, c[0].split('-')))
    s = cand_moves(pd.DataFrame(q), {'1': {'5': {f'{a:02d}{b:02d}': float(c[1]) / 2}}})
    assert '見送り' in s and '0.50' in s and 'まだ記録がない' in cand_moves(pd.DataFrame(q), {}), s
    h0 = generate_pdf_report([{'df': df, 'place': '中山', 'num': 1, 'title': 'テスト', 'time': '10:00', 'pace': '', 'track': '芝', 'dist': 1600, 'rid': '1', 'reco': K.text(t0), 'confidence': ''}]).decode()
    assert '"go": 0' in h0 and 'いちばんましな' in h0
    df.attrs['馬券'] = t
    h = generate_pdf_report([{'df': df, 'place': '中山', 'num': 1, 'title': 'テスト', 'time': '10:00', 'pace': '', 'track': '芝', 'dist': 1600, 'rid': '1', 'reco': K.text(t), 'confidence': ''}]).decode()
    assert '"rl": 1' in h and '◎と▲' in h and '締切の想定' in h


def test_tri_extra():
    """おまけの三連単: ◎〇で1・2着の4点・割高な組が入る・オッズが欠けたら出さない・本線は変わらない・朝刊と記録に出る。"""
    import datetime
    import numpy as np
    import pandas as pd
    from src import tickets as K
    from src.odds_log import snapshot_rows
    from src.reports import generate_pdf_report
    p = np.array([.36, .15, .13, .12, .10, .08, .06])
    nos = [7, 3, 5, 1, 2, 4, 6]
    T = K.order_probs(p)
    od = {(nos[i], nos[j], nos[k]): .725 / T[i, j, k] for i in range(7) for j in range(7) for k in range(7) if len({i, j, k}) == 3}
    od[(3, 7, 6)] *= 5
    x = K.tri_pick(p, nos, od)
    assert len(x['pts']) == 4 and all({q[0], q[1]} == {7, 3} for q in x['pts']) and [3, 7, 6] in x['pts'] and 0 < x['hit'] < .3, x
    assert x['o'] == [od[tuple(q)] for q in x['pts']] == sorted(x['o'])
    assert K.tri_pick(p, nos, dict(list(od.items())[:100])) == {} and K.tri_pick(p[:4], nos[:4], od) == {}
    df = pd.DataFrame({'馬番': nos, '馬名': [f'ウマ{i}' for i in range(7)], '勝率(AI予測)': p, '複勝率(AI予測)': p, '単勝オッズ': 1 / p * .8, 'オッズ取得': True,
                       '芝/ダート': '芝', '新馬フラグ': 0., '印': '', '期待値': 1.})
    a, b = K.from_df(df), K.from_df(df, tri=od)
    assert not a.get('tri') and {k: v for k, v in a.items() if k != 'tri'} == {k: v for k, v in b.items() if k != 'tri'}
    assert '🎁おまけの三連単: ' in K.text(b) and '3→7→6' in K.text(b) and 'おまけ' not in K.text(a)
    assert not K.from_df(df, True, debut=True, tri=od).get('tri') and not K.from_df(df.assign(**{'芝/ダート': '障害'}), tri=od).get('tri')
    df.attrs['馬券'] = b
    q = snapshot_rows(df, '1', 'pre', datetime.datetime(2026, 12, 26))
    assert '3-7-6:' in q[0]['三連単'] and q[1]['三連単'] == '' and set(q[0]) == set(__import__('src.odds_log', fromlist=['x']).COLUMNS), q[0]
    h = generate_pdf_report([{'df': df, 'place': '中山', 'num': 1, 'title': 'テスト', 'time': '10:00', 'pace': '', 'track': '芝', 'dist': 1600, 'rid': '1', 'reco': K.text(b), 'confidence': ''}]).decode()
    assert '"3→7→6"' in h and '3着はオッズのわりに' in h


def test_nankan_overseas_margin():
    """海外の走は着差が載らず 0.0 と出る。2着以下で上りも無い 0.0 は不明にする（国内の同タイム2着は 0.0 のまま）。"""
    from src.nankan_ai import parse_page
    run = lambda pl, no, f3: (f'<td class="Past"><div class="Data01"><span>2026.05.03&nbsp;{pl}</span><span class="Num">{no}</span></div><div class="Data02">x</div>'   # noqa: E731
                              f'<div class="Data05">ダ2000 2:00.0 <strong>良</strong></div><div class="Data03">18頭 10番 8人 甲 57.0</div><div class="Data06">{f3}</div><div class="Data07">乙(0.0)</div></td>')
    h = ('<div class="RaceData01">ダ2000m</div><table><tr class="HorseList" id="tr_1"><td class="Waku">1</td><td class="Waku">1</td><td class="Horse_Info"><a href="/horse/2023101758">馬</a></td>'
         + run('チャーチルダウンズ', 8, '') + run('大井', 2, '2-2-2-2 (38.0) 470(0)') + '</tr></table>')
    d = parse_page(h, '202648122310')
    if len(d) and 'p1_着' in d:
        assert d['p1_着差'].isna().all() and (d['p2_着差'] == 0).all(), d.T
    else:
        raise AssertionError('読めていない')


def test_race_list_retry():
    """レース一覧: 空の400なら待って読み直す・読めたうえで0件なら開催なし・最後まで読めなければ ok=False。"""
    from src import scraper as S
    class R:                                                                                # noqa: E306
        def __init__(self, code, body):
            self.status_code, self.content = code, body
    good = R(200, b'<li><a href="?race_id=202606050601">x</a></li>')
    keep, calls = S.http_get, []
    try:
        seq = [R(400, b'')] * 3 + [good]
        S.http_get = lambda *a, **k: (calls.append(1), seq[min(len(calls) - 1, len(seq) - 1)])[1]
        assert len(S.get_todays_races('20261220', waits=(0, 0))) == 1 and S.RACE_LIST['ok'] and len(calls) == 4
        S.http_get = lambda *a, **k: R(200, b'<div></div>')
        assert S.get_todays_races('20261221', waits=(0,)) == [] and S.RACE_LIST['ok']
        S.http_get = lambda *a, **k: R(400, b'')
        assert S.get_todays_races('20261220', waits=(0,)) == [] and not S.RACE_LIST['ok']
    finally:
        S.http_get = keep


def test_overseas():
    """海外馬: 見分け方・ページの読み取り・勝率の付け方（日本馬どうしの比は変えない・海外馬がいなければ通信しない）。"""
    import datetime
    import numpy as np
    from src import overseas as O
    assert O.is_foreign('2021190001') and not O.is_foreign('2021110099') and not O.is_foreign('2021105143')
    assert O.slug_of('(G1) ジャパンC') == 'jc' and O.slug_of('(G1) 天皇賞(秋)') == 'akiten' and O.slug_of('(G1) マイルCS') == 'mile'
    assert O.slug_of('(G2) セントウルS') == '' and O.slug_of('(3勝クラス) ジャパンC2025ベストレース受賞記念') == '' and O.slug_of('(G1) NHKマイルC') == 'nmc'
    row = lambda *c: '<tr>' + ''.join(f'<td class="x">{x}</td>' for x in c) + '</tr>'                       # noqa: E731
    t = O.parse(row('カランダガン<br>Calandagan（アイルランド産）', 'せん', 5, 'F.グラファール（フランス）', '<span>124</span><span>L</span>', '香港1着')
                + row('クロワデュノール', '牡', 4, '斉藤 崇史', '122', '大阪杯1着') + row('アーバンシック', '牡', 5, '武井 亮', '－', ''))
    assert t['カランダガン'] == {'v': 124, 'c': 'フランス', 'r': '香港1着'} and t['クロワデュノール']['v'] == 122 and 'アーバンシック' not in t
    assert O.ratings('(G1) ジャパンC', datetime.date(2026, 11, 29), ['ア'], ['2021105143']) == {}
    p = np.array([.4, .3, .2, .08, .01, .01])
    fg = [0, 0, 0, 0, 1, 1]
    d = O.shift(p, fg, [122, 118, 116, np.nan, 130, np.nan], [1, 1, 1, 1, 0, 0])
    q = p * np.exp(d) / (p * np.exp(d)).sum()
    assert not d[:4].any() and d[5] == 0 and q[4] > .3 and abs(q[0] / q[1] - 4 / 3) < 1e-9
    assert np.isclose(O.shift(p, fg, [122, 118, 116, np.nan, 130, np.nan], [1] * 6)[4], d[4] / 2)
    assert not O.shift(p, fg, [122, np.nan, 116, np.nan, 130, np.nan], [0] * 6).any()
    assert 'レーティング124' in O.memo('カランダガン', t) and '測れていません' in O.memo('ナイウマ', t)


def test_nankan_sports_view():
    """地方のページ: スポーツ紙といつものの両方が入る・タイトルの形（定期タスクが読む）は変わらない・馬名などに < が入っても壊れない。"""
    import json
    import re
    from src.nankan_html import build_html
    hs = [{'馬番': i, '馬名': f'馬{i}</script>', 'オッズ': 2.0 + i, '人気': i, '目安勝率': .5 / i, 'AI複勝率': .6 / i, '期待値': 1.0, '印': '◎〇▲△△'[i - 1],
           'tags': ['👴7歳以上'], '騎手': '騎手', '性齢': '牡4', '斤量': 56.0, '近走': [('浦和', 2, .3), ('大井', None, None)]} for i in range(1, 6)]
    info = dict(race_id='202642122111', place='浦和', R=11, name='テスト特別', time='17:45', course='ダ1500', baba='不', ranked=hs, horses=hs, ai=True, nankan=True)
    page = build_html([info], '20261222')
    assert '<title>keiba-ebye 地方 2026-12-22</title>' in page and 'data-view="std"' in page and 'function buildSports' in page
    j = json.loads(re.search(r'const R=(\[.*?\]);\nconst FB=', page, re.S).group(1))
    assert j[0]['b'] == '不良' and j[0]['horses'][0]['l3'] == [['浦和', 2, .3], ['大井', None, None]] and len(re.findall('</script>', page)) == len(re.findall('<script', page))
    # 朝刊と同じ4ページ・レースは1つずつ・動きは sports_view と共用
    for k in ('id="tabs"', 'data-p="race"', 'id="bets"', 'id="rtab"', 'id="r-tag"', 'function setPage', 'function firstRace', 'DAY="20261222"', 'details class="cd"'):
        assert k in page, k
    assert page.count('function showRace') == 1 and page.count('function setView') == 1
    assert build_html([], '20261222')


def test_paper_sections():
    """朝刊の読み物: オッズが無くても落ちない・割れた馬・対戦・記者2人・特別号。"""
    import pandas as pd
    from src import paper, reports
    n = 8
    run = lambda b: [{'d': '26/10', 'r': 'テストS(OP)', 'f': 3, 'p': b - 5}, {'d': '26/11', 'r': 'テスト杯(G2)', 'f': 1, 'p': b}, {'d': '26/12', 'r': 'テスト(L)', 'f': 9, 'p': b - 20}]
    w = [.30, .2, .15, .12, .1, .06, .04, .03]
    df = pd.DataFrame({'馬ID': [f'{i:010d}' for i in range(n)], '馬番': range(1, n + 1), '馬名': [f'ウマ{i}' for i in range(n)], '印': ['◎', '〇', '▲', '△', '☆', '', '', ''],
                       '騎手': 'ルメール', '勝率(AI予測)': w, '複勝率(AI予測)': [min(x * 2, .9) for x in w], '単勝オッズ': [6., 2.5, 8, 9, 15, 30, 40, 50], 'オッズ取得': True,
                       '期待値': 1., '複勝期待値': 1., '想定ゾーン': ['先行', '逃げ'] + ['中団'] * 4 + ['後方'] * 2, '想定隊列順': [2, 1, 3, 4, 5, 6, 7, 8], '力': .5, '力順': range(1, n + 1),
                       '力の推移': [run(95 - i) for i in range(n)], 'AI根拠': [[('騎手', .3), ('調教', -.2)]] * n, 'AIの版': '新', '穴馬': [''] * 5 + ['💣'] + [''] * 2,
                       '脚質カテゴリ': '先行', '芝/ダート': '芝', '距離': 2500})
    df.attrs['対戦'] = [{'a': '0000000000', 'b': '0000000001', 'w': 2, 'l': 1, 'last': {'d': '26/11/01', 'r': 'テスト杯(G2)', 'fa': 1, 'fb': 3, 'gap': .3}}]
    r = {'df': df, 'place': '中山', 'num': 11, 'title': '有馬記念(G1)', 'time': '15:25', 'pace': '⚡ 想定ハイペース｜想定先行馬 5頭/8頭', 'track': '芝', 'dist': 2500, 'rid': '1', 'date': '2026-12-27', 'topics': [], 'reco': '', 'confidence': ''}
    f = paper.front_page([r])
    assert f['hero']['nm'] == 'ウマ0' and f['split']['nk'] == 2 and f['split']['fr'] == 2
    assert paper.rivals_lines(df)[0]['t'] == '◎ウマ0 2勝1敗 〇ウマ1'
    tw = paper.two_writers(df, r)
    assert tw['h']['k'] == '1番ウマ0' and '点' not in tw['h']['k'] and '当たる見込み' in tw['h']['b'] and tw['h']['s']
    assert tw['a']['k'] != '1番ウマ0' and 'ワイド' in tw['a']['b'] and 'ウマ1' in tw['a']['c'], tw['a']      # 逃げるのはウマ1
    fr = df.assign(力=[float('nan')] + [.5] * 7, 力順=[float('nan')] + list(range(1, 8)), 海外馬=['レート'] + [''] * 7, 血統メモ=['🌍海外馬（イギリス）: 国際レーティング131'] + [''] * 7,
                   力の推移=[[]] + [run(90)] * 7, AI根拠=[[('国際レーティング', 3.)]] + [[('騎手', .1)]] * 7)
    assert '国際レーティング131' in paper.two_writers(fr, r)['h']['c'] and any('国際レーティング131' in x for x in paper.front_page([dict(r, df=fr)])['hero']['l'])
    assert reports.generate_pdf_report([dict(r, df=fr)])
    # 伊藤ホンメは能力の束だけを見る。展開・騎手の点は順番に影響しない
    d3 = df.assign(**{'AI根拠': [[('力の比較', .1 * i), ('騎手', -9. * i), ('展開', -9. * i)] for i in range(n)]})
    assert paper.two_writers(d3, r)['h']['k'] == '8番ウマ7'
    d6 = df.assign(**{'AI根拠': [[('力の比較', 2. if i == 0 else -.1 * i)] for i in range(n)]})
    assert paper.two_writers(d6, r)['h']['b'].startswith('単勝 1・当たる見込み'), paper.two_writers(d6, r)['h']['b']
    # 単穴あけるズは展開の束で選ぶ（AI 2〜8番手・4番人気以下）
    d4 = df.assign(**{'AI根拠': [[('力の比較', 1.), ('展開', 1. if i == 4 else 0.)] for i in range(n)]})
    assert paper.two_writers(d4, r)['a']['k'] == '5番ウマ4'
    d5 = d4.assign(**{'想定ゾーン': ['先行', '中団', '中団', '後方', '逃げ', '中団', '後方', '中団']})          # ハイペースと読んだら逃げ馬は推さない
    assert paper.two_writers(d5, r)['a']['k'] != '5番ウマ4'
    sp = paper.special_issue(df, r)
    assert len(sp['rows']) == n and sp['sc'] and sp['riv']
    h = reports.generate_pdf_report([r]).decode()
    assert '__FRONT__' not in h and '__SPECIAL__' not in h and '有馬記念' in h
    d2 = df.assign(**{'オッズ取得': False}); d2.attrs = {}
    r2 = dict(r, df=d2, title='3歳未勝利', num=1)
    assert 'split' not in paper.front_page([r2]) and paper.special_issue(d2, r2) == {} and reports.generate_pdf_report([r2])


def test_sm_power_win():
    """2026-12-19: 補正前=softmax^(0.65/0.18)、事後温度を掛けると softmax^(1/0.18)。順位不変・同値に潰れない。"""
    import numpy as np
    from src.config import sm_power_win, apply_post_temperature, WIN_SM_TEMPERATURE, race_label
    sm = np.array([0.079, 0.077, 0.077, 0.077, 0.074, 0.6])
    pre = sm_power_win(sm)
    assert abs(pre.sum() - 1) < 1e-9
    assert list(np.argsort(-pre)) == list(np.argsort(-sm)), '順位が変わった'
    if WIN_SM_TEMPERATURE:
        post = apply_post_temperature(pre)
        want = sm ** (1 / WIN_SM_TEMPERATURE); want = want / want.sum()
        assert np.allclose(post, want), '補正前→事後温度 が softmax^(1/T) にならない'
        assert pre[0] > pre[1] > pre[4], '近いスコアが同じ勝率に潰れた'
        assert race_label(0.30, 0.12)[0] == '勝負' and race_label(0.30, 0.12)[1], '鉄板'
        assert race_label(0.30, 0.20)[0] == '勝負' and not race_label(0.30, 0.20)[1]
        assert race_label(0.10, 0.09)[0] == '回避'
        assert race_label(0.18, 0.17)[0] == '通常'
        assert race_label(0.18, 0.17, unraced=True)[0] == '回避'
        assert race_label(0.12, 0.05, top_ev=5.0)[0] == '回避', 'EV だけで勝負にしない'
    src = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src', 'inference.py'),
               encoding='utf-8').read()
    assert 'win_probs = sm_power_win(softmax_probs)' in src
    assert 'race_label(p1, p2, top_ev, has_unraced, new_ai=_new_ai)' in src


def test_nankan():
    """南関東の出馬表パースと目安勝率（JRA所属×1.3・7歳以上×0.8）。"""
    from src.nankan import parse_shutuba, score, umatan
    row = ('<tr class="HorseList" id="tr_{n}"><td class="Umaban{n}">{n}</td>'
           '<td class="HorseInfo"><span class="HorseName"><a href="https://db.netkeiba.com/horse/20{n:08d}" title="x">馬{n}</a></span></td>'
           '<td> <span class="Age">牡{age}</span> </td><td class="Jockey"><span class="Jockey"><a href="#" title="騎手{n}">騎手</a></span></td>'
           '<td class="Trainer"> <span class="LabelGray">{area}</span> <a href="#">t</a></td>'
           '<td class="Popular Txt_R"> {odds}</span></td><td class="Popular Txt_C "> <span>{nk}</span></td></tr>')
    html = ('<div class="RaceName">テスト賞(S2)</div><div class="RaceData01">20:10発走 /<span> ダ1600m</span> (右) / 馬場:重</div>'
            + row.format(n=1, age=4, area='大井', odds='2.0', nk=1)
            + row.format(n=2, age=5, area='栗東', odds='4.0', nk=2)
            + row.format(n=3, age=8, area='川崎', odds='4.0', nk=3))
    info = parse_shutuba(html)
    assert info['time'] == '20:10' and info['course'] == 'ダ1600' and info['grade']
    assert [h['所属'] for h in info['horses']] == ['大井', '栗東', '川崎']
    hs = score(info['horses'])
    p = {h['馬番']: h['目安勝率'] for h in hs}
    assert abs(sum(p.values()) - 1) < 1e-9
    assert abs(p[2] / p[3] - 1.3 / 0.8) < 1e-9      # 同じオッズでも JRA所属 > 7歳以上
    assert hs[0]['印'] == '◎' and hs[0]['馬番'] == 1
    assert umatan(hs)[0][1:] == (1, 2)
    # 交流重賞（Jpn）: 南関東では JRA×1.3 を掛けない・南関東以外では掛ける。前走芝と地方の1番人気のタグ
    jhtml = html.replace('テスト賞(S2)', '帝王賞<span class="Icon_GradeType Icon_GradeType19">Jpn1</span>')
    ji = parse_shutuba(jhtml)
    assert ji['jpn'] and not info['jpn']
    for h in ji['horses']:
        h['前走芝'] = h['馬番'] == 2
    hs = score(ji['horses'], nankan=True, jpn=True)
    p = {h['馬番']: h['目安勝率'] for h in hs}
    assert abs(p[2] / p[3] - 1.0 / 0.8) < 1e-9
    tg = {h['馬番']: h['tags'] for h in hs}
    assert '🌿前走芝' in tg[2] and '🏠地方の1番人気' in tg[1] and '🏠地方の1番人気' not in tg[3]
    hs = score(ji['horses'], nankan=False, jpn=True)
    p = {h['馬番']: h['目安勝率'] for h in hs}
    assert abs(p[2] / p[3] - 1.3 / 0.8) < 1e-9


def test_nankan_early_grade():
    """南関東の重賞は 16:45 より前の発走なら重賞の投稿に、後なら夕方の投稿に入る。"""
    from src.nankan import grade_ids
    L = [dict(rid=f'2026441231{r:02d}', time=t, grade=g, name='') for r, t, g in
         ((9, '15:45', ''), (10, '16:30', '重賞'), (11, '17:10', '重賞'), (12, '17:50', ''))]
    L.append(dict(rid='202636123112', time='17:00', grade='重賞', name=''))
    assert [x[0] for x in grade_ids('20261231', L)] == ['202644123110', '202636123112']


def test_nankan_past_surface():
    """馬柱の前走に芝/ダを持たせる（交流重賞の 🌿前走芝 用）。"""
    from src.nankan import parse_past
    cell = ('<td class="Past"><div class="Data01"><span>2026.11.30&nbsp;東京</span> <span class="Num">7</span></div>'
            '<div class="Data05">芝1600 1:33.5<strong>良</strong></div>'
            '<div class="Data03">9頭&nbsp;2番&nbsp;3人 丸野勝虎 57.0</div><div class="Data06">5-5 (34.1) 480</div></td>')
    html = '<tr class="HorseList"><td class="Waku1">1</td><td class="Waku">1</td>' + cell + '</tr>'
    runs = parse_past(html)[1]
    assert runs[0][0] == '東京' and runs[0][1] == 7 and runs[0][4] == '芝' and runs[0][5] == 57.0
    assert runs[0][6] is None


def test_nankan_big_loss():
    """💤前走大差負け: 南関で4秒以上、または3秒以上で2走前1秒以内。120日を超えたら付けない。"""
    import datetime
    from src.nankan import parse_past, form_tags
    def cell(place, num, mg):
        return ('<td class="Past"><div class="Data01"><span>2026.12.01&nbsp;' + place + '</span> <span class="Num">' + num +
                '</span></div><div class="Data05">ダ1400 1:30.0</div><div class="Data03">12頭&nbsp;2番&nbsp;9人 X 56.0</div>'
                '<div class="Data07"><a href="#">Y</a>(' + mg + ')</div></td>')
    html = '<tr class="HorseList"><td class="Waku">1</td>' + cell('大井', '11', '3.4') + cell('川崎', '3', '0.5') + '</tr>'
    runs = parse_past(html)[1]
    assert runs[0][6] == 3.4 and runs[1][6] == 0.5
    d = datetime.date(2026, 12, 21)
    assert '💤前走3.4秒負け' in form_tags(runs, d, None)
    runs2 = [runs[0], runs[1][:6] + (2.0,)]
    assert not any(t.startswith('💤') for t in form_tags(runs2, d, None))          # 2走前も負けていて4秒未満
    assert '💤前走4.5秒負け' in form_tags([runs[0][:6] + (4.5,)], d, None)
    assert not any(t.startswith('💤') for t in form_tags(runs, datetime.date(2027, 5, 1), None))  # 120日超
    assert not any(t.startswith('💤') for t in form_tags([('門別',) + runs[0][1:6] + (5.0,)], d, None))
    w = '<td class="Past"><div class="Data01"><span>2026.12.01&nbsp;大井</span> <span class="Num">1</span></div><div class="Data07"><a>Z</a>(-0.3)</div></td>'
    assert parse_past('<tr class="HorseList"><td class="Waku">2</td>' + w + '</tr>')[2][0][6] == -0.3


def test_nankan_kinryo():
    """斤量の表示（前走からの増減）と 🪶軽ハンデの人気馬（交流重賞だけ・牡換算で一番重い馬より4kg以上軽く5倍以下）。"""
    from src.nankan import parse_shutuba, kin_txt, score
    row = ('<tr class="HorseList"><td class="Umaban1">1</td><td class="HorseInfo"><span class="HorseName">'
           '<a href="https://db.netkeiba.com/horse/2020100001" title="A">A</a></span></td>'
           '<td> <span class="Age">牡5</span> </td> <td class="Txt_C"> 59.0 </td> <td class="Jockey"></td></tr>')
    h = parse_shutuba('<div class="RaceName">X</div>' + row)['horses'][0]
    assert h['斤量'] == 59.0
    assert kin_txt({'斤量': 59.0, '前走斤量': 58.0}) == '59kg(+1)'
    assert kin_txt({'斤量': 57.5, '前走斤量': 57.5}) == '57.5kg'
    assert kin_txt({'斤量': 54.0}) == '54kg' and kin_txt({}) == ''
    def hs():
        base = [('牡5', 5, 59.0, 2.0), ('牡5', 5, 57.0, 6.0), ('牝4', 4, 53.0, 4.0),   # 牝53 = 牡55 → 4kg 軽い・4倍
                ('牡4', 4, 54.0, 9.0), ('牡6', 6, 56.0, 20.0), ('牝3', 3, 51.0, 30.0)]  # 牝3歳51 = 54 → 軽いが30倍
        return [{'馬番': i + 1, '性齢': s, '年齢': a, '斤量': k, 'オッズ': o, '所属': '栗東'} for i, (s, a, k, o) in enumerate(base)]
    r = score(hs(), nankan=False, jpn=True)
    tagged = {h['馬番'] for h in r if '🪶軽ハンデの人気馬' in h['tags']}
    assert tagged == {3}, tagged
    r = score(hs(), nankan=True, jpn=False)
    assert not any('🪶軽ハンデの人気馬' in h['tags'] for h in r)


def test_konsen_tag():
    """🌪️混戦の人気薄: 上位3頭の支持45%以下のレースで9番人気以下だけ。オッズが足りなければ付けない。"""
    import pandas as pd
    from src.race_flags import attach_today_flags, konsen_share
    flat = [8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 18.0, 20.0, 25.0]
    df = pd.DataFrame({'単勝オッズ': flat, 'オッズ取得': [True] * 12, '斤量': [56.0] * 12})
    assert konsen_share(df['単勝オッズ']) < 0.45
    out = attach_today_flags(df)
    tagged = [i for i, f in enumerate(out['前走フラグ']) if '混戦人気薄' in f]
    assert tagged == [8, 9, 10, 11], tagged
    fav = pd.DataFrame({'単勝オッズ': [1.5, 4.0, 6.0] + flat[3:], 'オッズ取得': [True] * 12, '斤量': [56.0] * 12})
    assert not any('混戦人気薄' in f for f in attach_today_flags(fav)['前走フラグ'])
    few = df.assign(オッズ取得=[True] * 6 + [False] * 6)
    assert konsen_share(few['単勝オッズ'], few['オッズ取得']) is None


def test_turf_sire_first_dirt():
    """🌱芝血統の初ダート: 今走ダート・芝しか走っていない・父のダ率<0.5。表より後にダートを走った馬と人気薄は外す。"""
    import os, tempfile
    import pandas as pd
    import src.race_flags as rf
    d = tempfile.mkdtemp()
    old = rf._TURF_PATH, rf._SIRE_PATH
    try:
        rf._TURF_PATH, rf._SIRE_PATH = os.path.join(d, 't.csv'), os.path.join(d, 's.csv')
        pd.DataFrame({'馬ID': ['0000000001', '0000000002', '0000000003', '0000000004'],
                      '芝走数': [2, 3, 1, 1], '最終日付': ['2026-11-01'] * 4}).to_csv(rf._TURF_PATH, index=False)
        pd.DataFrame({'父': ['シバ', 'ダトー'], 'JRA出走数': [500, 500], 'ダ率': [0.3, 0.8]}).to_csv(rf._SIRE_PATH, index=False)
        rf._CACHE.pop('turfmt', None)
        df = pd.DataFrame({'馬ID': ['0000000001', '0000000002', '0000000003', '0000000004', '0000000005'],
                           '父': ['シバ', 'ダトー', 'シバ', 'シバ', 'シバ'], '芝/ダート': ['ダート'] * 5,
                           '最新_芝ダート': ['芝', '芝', 'ダート', '芝', '芝'],
                           '最新_日付': ['2026-11-01', '2026-11-01', '2026-12-13', '2026-11-01', '2026-11-01'],
                           '単勝オッズ': [3.0, 4.0, 5.0, 6.0, 50.0], 'オッズ取得': [True] * 5, '斤量': [56.0] * 5})
        assert rf.turf_sire_first_dirt(df) == [True, False, False, True, False]
        df = pd.concat([df] + [df.iloc[[4]].assign(馬ID='0000000009', 単勝オッズ=60.0 + k) for k in range(3)], ignore_index=True)
        out = rf.attach_today_flags(df)
        tagged = [i for i, f in enumerate(out['前走フラグ']) if '芝血統初ダ' in f]
        assert tagged == [0, 3], tagged    # 4番(index3)は AI上位5頭・4番人気。index4以降はリスト外
        assert not any('芝血統初ダ' in f for f in rf.attach_today_flags(df.assign(**{'芝/ダート': '芝'}))['前走フラグ'])
    finally:
        rf._TURF_PATH, rf._SIRE_PATH = old
        rf._CACHE.pop('turfmt', None)


def test_tenkyu_flags():
    """🔀転厩・休み明け: 調教師が違い・90日以上・9番人気以下・表の最終日付が前走と同じ。"""
    import os, tempfile
    import pandas as pd
    import src.race_flags as rf
    d = tempfile.mkdtemp()
    old = rf._TR_PATH
    try:
        rf._TR_PATH = os.path.join(d, 'tr.csv')
        pd.DataFrame({'馬ID': ['0000000001', '0000000002', '0000000003', '0000000004'],
                      '調教師': ['尾形和幸', '尾形和幸', '尾形和幸', '尾形和幸'],
                      '最終日付': ['2026-08-01'] * 4}).to_csv(rf._TR_PATH, index=False)
        rf._CACHE.pop('trmt', None)
        n = 12
        df = pd.DataFrame({'馬ID': [f'{i:010d}' for i in range(1, n + 1)],
                           '調教師': ['田中博康', '尾形和', '田中博康', '田中博康'] + ['x'] * (n - 4),
                           '最新_日付': ['2026-08-01', '2026-08-01', '2026-10-01', '2026-08-01'] + ['2026-08-01'] * (n - 4),
                           '休養日数': [140, 140, 80, 140] + [140] * (n - 4),
                           '単勝オッズ': [60.0, 61.0, 62.0, 2.0] + [10.0 + k for k in range(n - 4)],
                           'オッズ取得': [True] * n, '斤量': [56.0] * n})   # 先頭3頭は10〜12番人気・4番目は1番人気
        ninki = df['単勝オッズ'].rank(method='min')
        assert rf.tenkyu_flags(df, ninki)[:4] == [True, False, False, False]
        out = rf.attach_today_flags(df)
        assert '転厩休み明け' in out.loc[0, '前走フラグ'] and '転厩休み明け' not in out.loc[1, '前走フラグ']
    finally:
        rf._TR_PATH = old
        rf._CACHE.pop('trmt', None)


def test_winter_mare():
    """❄️冬の牝馬: 12〜2月・牡馬もいるレース・3歳以上の牝馬・1〜5番人気。"""
    import pandas as pd
    from src.race_flags import attach_today_flags
    df = pd.DataFrame({'性齢': ['牝4', '牝2', '牡3', '牝5', '牝3', 'セ6', '牡4'],
                       '単勝オッズ': [2.0, 3.0, 4.0, 50.0, 5.0, 6.0, 7.0], 'オッズ取得': [True] * 7})
    out = attach_today_flags(df, race_date='2026-12-27')
    f = ['冬の牝馬' in str(x) for x in out['前走フラグ']]
    assert f == [True, False, False, False, True, False, False]
    assert not any('冬の牝馬' in str(x) for x in attach_today_flags(df, race_date='2026-07-05')['前走フラグ'])
    only = df[df['性齢'].str.startswith('牝')]
    assert not any('冬の牝馬' in str(x) for x in attach_today_flags(only, race_date='2026-12-27')['前走フラグ'])
    assert not any('冬の牝馬' in str(x) for x in attach_today_flags(df)['前走フラグ'])


def test_stay_favorite():
    """🏨滞在の人気馬: 札幌・函館・小倉で前走も同じ場・60日以内・1〜6番人気。"""
    import pandas as pd
    from src.race_flags import attach_today_flags
    n = 8
    df = pd.DataFrame({'競馬場': ['小倉'] * n,
                       '前走場': ['小倉', '小倉', '中京', '小倉', '小倉', '小倉', '小倉', '小倉'],
                       '休養日数': [14, 90, 14, 21, 14, 14, 14, 14],
                       '単勝オッズ': [2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 30.0, 40.0], 'オッズ取得': [True] * n})
    f = ['滞在人気' in str(x) for x in attach_today_flags(df)['前走フラグ']]
    assert f == [True, False, False, True, True, True, False, False]
    df['競馬場'] = '中山'; df['前走場'] = '中山'
    assert not any('滞在人気' in str(x) for x in attach_today_flags(df)['前走フラグ'])


def test_trainer_shiba_da_and_long_rest():
    """🏡/🏚️ 芝→ダの得意・苦手な厩舎（名前は頭一致も可）と 🗓️半年ぶりの人気馬。"""
    import pandas as pd
    import src.race_flags as rf
    old = rf._SD_PATH
    rf._SD_PATH = '/nonexistent'
    rf._CACHE.update(sdmt=None, sdtb={'芝ダ': {'得意太郎': '得意', '苦手次郎': '苦手'}})
    try:
        df = pd.DataFrame({'調教師': ['得意太郎', '得意太', '得意太郎', '苦手次郎', '苦手次郎', '苦手次郎', '他', '得意太郎'],
                           '芝/ダート': ['ダート'] * 7 + ['芝'],
                           '最新_芝ダート': ['芝', '芝', 'ダート', '芝', '芝', '芝', '芝', '芝'],
                           '休養日数': [200, 14, 14, 14, 14, 14, 14, 200],
                           '単勝オッズ': [2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 30.0, 40.0], 'オッズ取得': [True] * 8})
        out = rf.attach_today_flags(df)['前走フラグ'].astype(str)
        assert ['芝ダ得意厩舎' in x for x in out] == [True, True, False, False, False, False, False, False]
        assert ['芝ダ苦手厩舎' in x for x in out] == [False, False, False, True, True, True, False, False]
        assert ['半年休み人気' in x for x in out] == [True, False, False, False, False, False, False, False]
    finally:
        rf._SD_PATH = old
        rf._CACHE.pop('sdmt', None)


def test_trainer_cond_tags():
    """🧒2歳戦が得意（4番人気以下）/ 🍂5歳以上が苦手 / 🪢乗り替わりが苦手（4番人気以下）/ 🏜️ダートが苦手（4番人気以下）。"""
    import pandas as pd
    import src.race_flags as rf
    old = rf._SD_PATH
    rf._SD_PATH = '/nonexistent'
    rf._CACHE.update(sdmt=None, sdtb={'2歳': {'甲': '得意'}, '5歳+': {'乙': '苦手'},
                                      '乗り替わり': {'丙': '苦手'}, 'ダ': {'丁': '苦手'}})
    try:
        df = pd.DataFrame({'調教師': ['甲', '甲', '乙', '乙', '丙', '丙', '丁', '丁'],
                           '性齢': ['牡2', '牡2', '牡5', '牡4', '牡3', '牡3', '牡3', '牡3'],
                           '騎手': ['A', 'A', 'A', 'A', 'B', 'B', 'A', 'A'],
                           '最新_騎手': ['A', 'A', 'A', 'A', 'C', 'C', 'A', 'A'],
                           '芝/ダート': ['芝'] * 6 + ['ダート', 'ダート'],
                           '単勝オッズ': [2.0, 9.0, 3.0, 10.0, 4.0, 11.0, 5.0, 12.0], 'オッズ取得': [True] * 8})
        out = rf.attach_today_flags(df)['前走フラグ'].astype(str)
        assert ['2歳得意厩舎' in x for x in out] == [False, True, False, False, False, False, False, False]
        assert ['古馬苦手厩舎' in x for x in out] == [False, False, True, False, False, False, False, False]
        assert ['乗替苦手厩舎' in x for x in out] == [False, False, False, False, False, True, False, False]
        assert ['ダ苦手厩舎' in x for x in out] == [False, False, False, False, False, False, True, True]
    finally:
        rf._SD_PATH = old
        rf._CACHE.pop('sdmt', None)


def test_nankan_trainer_and_urawa():
    """🏚️人気が先行する厩舎（1〜6番人気）と 🚌浦和へ遠征。"""
    import src.nankan as nk
    nk._TR_CACHE.update(mt=nk._TR_CACHE.get('mt', 'x'), ids={'X1'})
    old = nk._TRAINER_CSV
    nk._TRAINER_CSV = '/nonexistent'
    nk._TR_CACHE.update(mt=None, ids={'X1'})
    try:
        hs = [{'馬番': i + 1, 'オッズ': 2.0 + i, '年齢': 4, '性齢': '牡4', '所属': '浦和',
               '調教師ID': 'X1' if i in (0, 7) else 'Y'} for i in range(8)]
        hs[2]['浦和遠征'] = True
        r = {h['馬番']: h for h in nk.score(hs, nankan=True)}
        assert [n for n in r if '🏚️人気が先行する厩舎' in r[n]['tags']] == [1]
        assert [n for n in r if '🚌浦和へ遠征' in r[n]['tags']] == [3]
    finally:
        nk._TRAINER_CSV = old
        nk._TR_CACHE.clear()

def test_funabashi_outside():
    """🏁船橋短距離の外枠: 船橋ダ1000・1200 で 馬番/頭数 > 0.75 の馬にタグ。"""
    from src.nankan import score
    hs = [{'馬番': i + 1, 'オッズ': 2.0 + i, '年齢': 4, '所属': '船橋', '船橋外': (i + 1) / 8 > 0.75} for i in range(8)]
    r = {h['馬番']: h for h in score(hs, nankan=True)}
    assert [n for n in r if '🏁船橋短距離の外枠' in r[n]['tags']] == [7, 8]


def test_prev_fav_lost():
    """👎前走1番人気で負け: 前走1番人気・4着以下・今回2〜6番人気。"""
    import pandas as pd
    from src.race_flags import attach_today_flags
    df = pd.DataFrame({'前走人気': [1, 1, 1, 2, 1, 1, 1, 1], '最新_着順': [5, 5, 3, 5, 9, 4, 6, 7],
                       '単勝オッズ': [2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 30.0, 40.0], 'オッズ取得': [True] * 8})
    f = ['前走1人気負け' in str(x) for x in attach_today_flags(df)['前走フラグ']]
    assert f == [False, True, False, False, True, True, False, False]


def test_nankan_mare():
    """🚺牝馬の人気馬: 南関東の混合戦で3歳以上の牝馬・1〜5番人気。牝馬限定戦と2歳は付けない。"""
    from src.nankan import score
    sa = ['牝4', '牡4', '牝2', '牝5', '牝3', '牝6', '牡5']
    hs = [{'馬番': i + 1, 'オッズ': 2.0 + i, '性齢': sa[i], '年齢': int(sa[i][1:]), '所属': '大井'} for i in range(7)]
    r = {h['馬番']: h for h in score(hs, nankan=True)}
    assert [n for n in r if '🚺牝馬の人気馬' in r[n]['tags']] == [1, 4, 5]
    only = [dict(h, 性齢='牝4') for h in hs]
    assert not any('🚺牝馬の人気馬' in h['tags'] for h in score(only, nankan=True))


def test_nankan_prev_win():
    """🏆前走勝ち（1番人気でない）: 南関で前走1着・今回2〜8番人気。"""
    from src.nankan import score
    hs = [{'馬番': i + 1, 'オッズ': 2.0 + i, '性齢': '牡4', '年齢': 4, '所属': '大井', '前走南関勝ち': i in (0, 1, 8)} for i in range(10)]
    r = {h['馬番']: h for h in score(hs, nankan=True)}
    assert sorted(n for n in r if '🏆前走勝ち（1番人気でない）' in r[n]['tags']) == [2]


def test_comeback_tag():
    """🔄巻き返し候補: 前走6着以下（後ろ半分）× AI 3番手以内。JRA は新AIの平地だけ・人気は見ない。AI 上位では効かない注意を外す。"""
    import pandas as pd
    import src.race_flags as rf
    assert [rf.comeback(*a) for a in ((6, 12), (6, 13), (7, None), (5, 6), (None, 10), (float('nan'), 10))] == [True, False, True, False, False, False]
    df = pd.DataFrame({'最新_着順': [9, 6, 2, 12, 8], '前走頭数': [16, 16, 16, 16, 9], '芝/ダート': ['芝'] * 5, 'AIの版': ['新'] * 5,
                       '前走人気': [1, 1, 1, 1, 1], '単勝オッズ': [3.0, 50.0, 2.0, 4.0, 5.0], 'オッズ取得': [True] * 5})
    f = rf.attach_today_flags(df)['前走フラグ'].tolist()
    assert ['巻き返し' in x for x in f] == [True, False, False, False, False], f
    assert '前走1人気負け' not in f[0] and '前走1人気負け' in f[3], f
    for bad in (df.assign(AIの版='旧'), df.assign(**{'芝/ダート': '障害'}), df.drop(columns='AIの版')):
        assert not any('巻き返し' in x for x in rf.attach_today_flags(bad)['前走フラグ'])
    assert '巻き返し' in rf.attach_today_flags(df.drop(columns=['単勝オッズ', 'オッズ取得']))['前走フラグ'].iloc[0], 'オッズが無くても付く'


def test_tag_groups():
    """タグのまとめ方: 似たものは1つに・買い材料が先・表の漏れが無い。"""
    import src.race_flags as rf
    t = rf.tags_of('軽量|展開負け|着順負け|騎手強化|巻き返し|乗替苦手厩舎|ダ苦手厩舎|被害')
    assert [x[0] for x in t] == ['🔄巻き返し候補', '🌀見えない不利（展開・着差は小さい）', '🏇騎手に強み（乗り替わりで強化）',
                                 '⚖️軽量注意', '🏚️厩舎の苦手条件（乗り替わり・ダート）'], t
    grouped = [f for g in rf.GROUPS for f in g[2]]
    assert len(grouped) == len(set(grouped)) and set(grouped) <= set(rf.TAGS)
    assert all(rf.TAGS[f][1] == c for _, c, m in rf.GROUPS for f in m), '色がまとめ先とそろっている'
    assert set(rf.TOP5_ONLY) <= set(rf.TAGS)
    assert set(rf.MEMO_ONLY) | set(rf.NO_TOP) <= set(rf.TAGS) and rf.tags_of('') == []


def test_nankan_hidden_trouble():
    """南関東の🌀見えない不利: 3つの負け方を結果から拾う・後のレースを覗かない・AI 4番手以下で前走と日付が合うときだけ付く。"""
    import datetime
    import numpy as np
    import pandas as pd
    from src.nankan import tidy_tags
    from src.nankan_power import hidden_trouble
    rng, rows = np.random.default_rng(0), []
    for k in range(40):
        for i in range(10):
            rows.append(dict(rid=f'R{k:02d}', 馬ID=f'h{i}', 日付=pd.Timestamp('2026-01-01') + pd.Timedelta(days=k), 場='44', 距離=1600., 頭数=10,
                             着順=float(i + 1), c1=i / 9, c4=i / 9, 差=i * .3, pace=60 + rng.normal() * .5))
    h = pd.DataFrame(rows)
    h.loc[h['rid'] == 'R20', 'pace'] = 56.                                             # 速い流れ
    h.loc[(h['rid'] == 'R20') & h['馬ID'].isin(['h0', 'h9']), '着順'] = [9., 1.]        # 逃げた馬が9着
    m = (h['rid'] == 'R30') & (h['馬ID'] == 'h1')
    h.loc[m, ['c1', '着順']] = [1.0, 10.]                                               # いつも前の馬が最後方
    o = hidden_trouble(h).set_index(['rid', '馬ID'])
    assert '展開' in o.loc[('R20', 'h0'), '種類'] and '速い流れを先行して9着' in o.loc[('R20', 'h0'), 'メモ'], o
    assert o.loc[('R30', 'h1'), '種類'] == '位置取り' and ('R20', 'h9') not in o.index, o
    dt = datetime.date(2026, 12, 1)
    mk = lambda d, gap=20, on=True: {'前走日': d, '前走間隔': gap, '見えない不利': (dt, '展開', '速い流れを先行して9着') if on else None, 'tags': []}
    hs = [mk(dt), mk(dt), mk(dt), mk(dt), mk(datetime.date(2026, 12, 8)), mk(dt, 130), mk(dt, on=False)]
    tidy_tags(hs)
    assert [h['tags'] for h in hs] == [[], [], [], ['🌀見えない不利（展開）'], [], [], []] and hs[3]['前走メモ'], hs


def test_nankan_tidy_tags():
    """南関東・ばんえい: 🔄巻き返し候補を足し、AI 上位では効かない注意を外す。馬柱から前走の頭数を読む。"""
    from src.nankan import tidy_tags, parse_past
    from src.banei import comeback_tags
    mk = lambda i, c, n, tg: {'馬番': i, '前走南関着': c, '前走頭数': n, '前走着': c, 'tags': list(tg)}
    hs = [mk(1, 8, 12, ['⚖️体重+8kg', '🟫ダート血統', '🚌浦和へ遠征']), mk(2, 6, 14, ['🏆前走勝ち（1番人気でない）']), mk(3, None, None, []),
          mk(4, 9, 12, ['⚖️体重+8kg', '💤前走5.0秒負け']), mk(5, 1, 12, []), mk(6, 9, 12, ['💤前走5.0秒負け', '🟫ダート血統'])]
    tidy_tags(hs)
    assert [h['tags'] for h in hs] == [['🔄巻き返し候補', '🚌浦和へ遠征'], [], [], ['⚖️体重+8kg'], [], ['💤前走5.0秒負け']], hs
    b = [mk(1, 7, None, []), mk(2, 5, None, []), mk(3, 9, None, ['👎x']), mk(4, 9, None, [])]
    comeback_tags(b)
    assert [h['tags'] for h in b] == [['🔄巻き返し候補'], [], ['🔄巻き返し候補', '👎x'], []]
    p = ('<td class="Past"><div class="Data01"><span>2026.12.01&nbsp;大井</span> <span class="Num">9</span></div>'
         '<div class="Data03">14頭 3番 5人 誰か 56.0</div></td>')
    r = parse_past('<tr class="HorseList"><td class="Waku">1</td>' + p + '</tr>')[1][0]
    assert r[1] == 9 and r[5] == 56.0 and r[7] == 14, r


def test_kochi_final():
    """高知ファイナル: レースの見つけ方・掛け算なし・体重タグ・三連単の確率。"""
    from src.nankan import kochi_final, score, sanrentan
    lst = [{'rid': '202654122010', 'name': 'ターコイズ特別(A)', 'time': '20:20'},
           {'rid': '202654122011', 'name': 'ファイナルレース(C3)', 'time': '20:50'},
           {'rid': '202655122012', 'name': 'ファイナル特別', 'time': '20:00'}]
    assert kochi_final(lst) == ('202654122011', '20:50')
    assert kochi_final(lst[:1]) is None
    hs = [{'馬番': i + 1, 'オッズ': o, '年齢': 8, '所属': '高知', '馬体重増減': w}
          for i, (o, w) in enumerate([(2.0, 8), (4.0, -12), (8.0, 0), (16.0, None)])]
    r = score(hs, nankan=False, kochi=True)
    p = {h['馬番']: h['目安勝率'] for h in r}
    assert abs(p[1] / p[2] - 2.0) < 1e-9          # 7歳以上でも掛けない
    tg = {h['馬番']: h['tags'] for h in r}
    assert tg[1] == ['⚖️体重+8kg'] and tg[2] == ['📉体重-12kg'] and tg[3] == [] and tg[4] == []
    st = sanrentan(r, k=24)
    assert len(st) == 24 and abs(sum(x[0] for x in st) - 1.0) < 1e-9 and st[0][1:] == (1, 2, 3)
    # 2026-12-21: 前走好走で4〜8番人気・休み明け36日以上・転入初戦
    hs = [{'馬番': i + 1, 'オッズ': 2.0 + i, '年齢': 4, '所属': '高知', '前走場': '高知', '前走高知着': 5, '前走間隔': 14}
          for i in range(9)]
    hs[4].update(前走高知着=2)                      # 5番人気・前走2着 → 🪫
    hs[0].update(前走高知着=1)                      # 1番人気・前走1着 → なし
    hs[1].update(前走間隔=40)                       # 🛌
    hs[2].update(前走場='佐賀', 前走高知着=None)     # 🚚
    tg = {h['馬番']: h['tags'] for h in score(hs, nankan=False, kochi=True)}
    assert tg[5] == ['🪫前走好走で4〜8番人気'] and tg[1] == [] and tg[2] == ['🛌休み明け']
    assert tg[3] == ['🚚転入初戦（前走佐賀）'] and tg[9] == []


def test_kochi_comment():
    """2027-01-02: 高知ファイナルの前走コメントの型。表示だけで、印と勝率は変わらない。"""
    from src.kochi_comment import classify, parse_comments, attach, LATE, USE
    from src.nankan import score
    assert classify('出負けしました。') == [LATE] and classify('スタートが決まらなかったです。') == [LATE]
    assert classify('スタートは良かったけど、勝負所からついて行けなかったです。') == []
    assert classify('久々だったので、一回叩いて次です。') == [USE]
    assert classify('脚を使ってよく伸びてくれました。') == [] and classify('') == []
    page = ('<body><p>レース成績表</p><p>1番　<a>アアア</a>　郷間騎手<br>出遅れが痛かったです。</p>'
            '<p>2番　<a>イイイ</a>　多田羅騎手<br><br>休み明けでした。<br><br>4番　<a>ウウウ</a>　井上騎手<br>頑張りました。</p>'
            '<p>この記事は、騎手のコメントを書き起こしています。休み明け</p>')
    assert {k: v[0] for k, v in parse_comments(page).items()} == {1: 'アアア', 2: 'イイイ', 4: 'ウウウ'}
    row = ('<tr class="HorseList"><td class="Waku">{n}</td><td class="Past"><span class="Num">取</span><a href="/race/202654120601"></a></td>'
           '<td class="Past"><span class="Num">5</span><a href="/race/{r}"></a></td></tr>')
    ph = row.format(n=1, r='202654112206') + row.format(n=2, r='202654112206') + row.format(n=3, r='202655112201')
    urls = []

    class R:
        status_code, content = 200, page.encode()
    hs = [{'馬番': i + 1, '馬名': m, 'オッズ': 2.0 + i, '年齢': 4, '所属': '高知', '前走場': '高知'} for i, m in enumerate(['アアア', 'イイイ', 'エエエ'])]
    before = [(h['馬番'], h['目安勝率'], h['印']) for h in score([dict(h) for h in hs], nankan=False, kochi=True)]
    assert attach(hs, ph, '202654122011', get=lambda u: urls.append(u) or R()) == 2
    assert urls == ['https://www.keiba.or.jp/?postracecomment=2026112206']      # 同じレースは1回だけ・他場は読まない
    r = score(hs, nankan=False, kochi=True)
    assert [(h['馬番'], h['目安勝率'], h['印']) for h in r] == before
    assert {h['馬番']: h['tags'] for h in r} == {1: [LATE], 2: [USE], 3: []}


def test_nankan_ai():
    """2026-12-21: 南関東の AI。モデルが読めて、印・勝率・期待値が AI の順になる。"""
    from src.nankan_ai import load, CAT_COLS, cls_code
    m = load()
    assert m is not None
    meta = m[0]
    assert all(c in meta['feats'] for c in CAT_COLS) and 0.5 < meta['a_win'] < 1.6
    assert not any('人気' in f or 'オッズ' in f or '単勝' in f for f in meta['feats'])   # 人気・オッズは入れない
    assert cls_code('サラ系一般 C2七') == 2 and cls_code('カムイユ(A2)') == 7 and cls_code('第27回クラウンC(重賞)') == 9
    from src.nankan import score
    ai = [(0.05, 0.2), (0.10, 0.3), (0.15, 0.4), (0.30, 0.6), (0.05, 0.2), (0.05, 0.2), (0.30, 0.5)]
    hs = [{'馬番': i + 1, 'オッズ': 2.0 + i, '年齢': 4, '所属': '浦和', 'AI': ai[i]} for i in range(7)]
    r = score(hs, nankan=True, ai=True)
    assert [h['馬番'] for h in r[:2]] == [4, 7] and r[0]['印'] == '◎'
    assert abs(sum(h['目安勝率'] for h in r) - 1) < 1e-9
    d = {h['馬番']: h for h in r}
    assert abs(d[4]['期待値'] - d[4]['目安勝率'] * 5.0) < 1e-9
    assert '💣AI上位の人気薄' in d[7]['tags'] and '💣AI上位の人気薄' not in d[4]['tags']


def test_chihou_ai():
    """2026-12-22: 地方全場の AI。場どうしの差は移籍馬から解く・モデルに人気やオッズは無い・高知ファイナルは勝率を平らにする。"""
    import numpy as np
    import pandas as pd
    from src import chihou_power as CP, nankan as K, nankan_power as NP
    m = CP.load_model()
    assert m is not None and len(m[1]) == 3 and 0.8 < m[0]['k'] < 1.3
    assert not any('人気' in f or 'オッズ' in f or '単勝' in f for f in m[0]['feats'])
    assert set(K.OTHER) <= set(CP.GROUP) and set(K.NANKAN) <= set(CP.GROUP) and set(CP.GROUP.values()) == set(CP.GROUP_NAME)
    pr = {1: (.5, .9), 2: (.3, .8), 3: (.15, .7), 4: (.05, .6)}
    q = K.flatten(pr, K.KOCHI_POWER)
    assert abs(sum(v[0] for v in q.values()) - 1) < 1e-9 and .5 > q[1][0] > q[2][0] > q[3][0] > q[4][0] > .05 and all(v[1] >= v[0] for v in q.values())
    # 作り物: 高知の馬は同じ区分でも南関東より 1.0秒/1000m 弱い。移った馬の走りから、その向きの差が出る
    rs = np.random.RandomState(0)
    ab = {f'{i:010d}': rs.normal(-1.0 if i >= 60 else 0.0, .2) for i in range(120)}
    home = {h: '54' if i >= 60 else '44' for i, h in enumerate(ab)}
    rows = []
    for d in range(60):
        day = pd.Timestamp('2026-01-01') + pd.Timedelta(days=4 * d)
        if d >= 20 and d % 4 == 0:                    # ときどき1頭ずつ、相手の場へ移り住む
            k = d // 4
            home[f'{k:010d}'], home[f'{k + 60:010d}'] = '54', '44'
        for pl in ('44', '54'):
            hs = list(rs.choice([h for h in ab if home[h] == pl], 10, replace=False))
            t = [90 - 1.4 * ab[h] + rs.normal(0, .15) for h in hs]
            for k, (h, x) in enumerate(zip(hs, t)):
                rows.append({'rid': f'{day.year}{pl}{day:%m%d}01', '馬番': k + 1, '枠番': k + 1, '着順': int(np.argsort(np.argsort(t))[k]) + 1, '馬ID': h, '性齢': '牡5',
                             '斤量': 56., '騎手名': f'騎{k}', '調教師': f't{k}', '調教師名': f'師{k}', '秒': round(x, 1), 'c1': k + 1, 'c4': k + 1, '上り': 39., '体重': 480,
                             '父': f'父{k}', '母父': f'母父{k}', '距離': 1400, '馬場': 0, 'レース名': 'C2', 'cls': 2., 'prize': 100., 'y2': 0, 'y3': 0, 'pace': 60.})
    h = CP.prep(pd.DataFrame(rows))
    assert set(h['ck']) == {2, 6002}
    lv, o = CP.scale(h, {})
    assert o[0] == 0 and -1.2 < o[6] < -.5 and lv[6002] < lv[2] - .5, o


def test_kochi_banei_ai():
    """2026-12-21: 高知ファイナル（kochi_ai/・勝率を p^0.75）とばんえい（banei_ai/）の AI。"""
    from src.nankan_ai import load
    m = load('kochi')
    assert m is not None and m[0].get('power') == 0.75 and m[0]['cats']['place'] == ['54']
    assert not any('人気' in f or 'オッズ' in f or '単勝' in f for f in m[0]['feats'])
    from src import banei_ai, banei
    mb = banei_ai.load()
    assert mb is not None and not any('人気' in f or 'オッズ' in f or '単勝' in f for f in mb[0]['feats'])
    assert banei_ai.tsec('1:52.1') == 112.1 and banei_ai.tsec('02:05.2') == 125.2
    assert banei_ai.trainer_key('[地]大友栄人') == '大友栄人' == banei_ai.trainer_key('ばんえい・大友栄人')
    past = ('<td class="Past"><div class="Data_Item"><div class="Data01"><span>2026.12.06&nbsp;帯広(ば)</span>'
            '<span class="Num">6</span></div><div class="Data05"> 200 2:06.4 </div>'
            '<div class="Data03">10頭&nbsp;1番&nbsp;2人 阿部優哉 670.0</div><div class="Data06">1080(+1)</div>'
            '<div class="Data07"><a>ホクショウハヤテ</a>(13.2)</div></div></td>')
    row = ('<tr class="HorseList"><td class="Waku">1</td><td class="Horse_Info"><dt class="Horse05">ばんえい・村上慎一&nbsp;</dt></td>'
           '<td class="Jockey"><span class="Barei">セ6栗</span> 阿部優<br /> <span>680.0</span></td>' + past + '</tr>')
    html = '<div class="RaceData01">19:10発走 / 直200m / 天候:晴 / 水分量:2.1</div>' + row
    d = banei_ai.parse_page(html, '202665122110', {1: (1090, 10)})
    r = d.iloc[0]
    assert (r['調教師'], r['騎手'], r['斤量'], r['水分'], r['体重']) == ('村上慎一', '阿部優', 680.0, 2.1, 1090)
    assert (r['p1_着'], r['p1_差'], r['p1_タイム'], r['p1_斤量'], r['p1_頭数'], r['p1_体重']) == (6, 13.2, 126.4, 670.0, 10, 1080)
    hs = [{'馬番': i + 1, 'オッズ': 2.0 + i, 'tags': [], 'AI': (p, min(1, p * 3))} for i, p in
          enumerate([0.02, 0.1, 0.1, 0.3, 0.1, 0.1, 0.1, 0.18])]
    out = banei.score(hs, ai=True)
    assert out[0]['馬番'] == 4 and '⚠️AIが低い人気馬' in next(h for h in out if h['馬番'] == 1)['tags']
    assert '💣AI上位の人気薄' in next(h for h in out if h['馬番'] == 8)['tags']


def test_parse_baba_tenki():
    """2026-12-20: 出馬表の馬場は略記の span（芝=Item03・ダ=Item04）。旧コードは読めず常に「良」だった。"""
    from bs4 import BeautifulSoup
    from src.config import parse_baba_tenki
    def box(h):
        return BeautifulSoup('<div class="RaceData01">' + h + '</div>', 'html.parser').div
    shiba = box('15:20発走 /<span> 芝1800m</span> 右 / <span>予報</span><span class="Icon_Weather02 Icon_W04" aria-label="雨" title="雨"></span><span class="Item03"> 稍</span>')
    dirt = box('09:50発走 /<span> ダ1200m</span> 右 / <span class="Icon_Weather02" title="曇"></span><span class="Item04"> 重</span>')
    old = box('10:00発走 / ダ1200m (右) / 天候:晴 / 馬場:不良')
    assert parse_baba_tenki(shiba, '芝') == ('稍重', '雨')
    assert parse_baba_tenki(dirt, 'ダート') == ('重', '曇')
    assert parse_baba_tenki(old, 'ダート') == ('不良', '晴')
    assert parse_baba_tenki(box('10:00発走 / 芝1200m'), '芝') == (None, None)


def _run_all():
    tests = [v for k, v in sorted(globals().items()) if k.startswith('test_') and callable(v)]
    failed = 0
    for t in tests:
        try:
            t()
            print(f'  PASS  {t.__name__}')
        except AssertionError as e:
            failed += 1
            print(f'  FAIL  {t.__name__}: {e}')
        except Exception as e:
            failed += 1
            print(f'  ERROR {t.__name__}: {type(e).__name__}: {e}')
    print(f'\n{len(tests) - failed}/{len(tests)} passed')
    return failed


def test_ume():
    """👁うちの目: 市場の勝率からのずれだけを学ぶ。表示専用・オッズが無い/古いときは出さない。"""
    import numpy as np
    import pandas as pd
    from src import ume
    rng = np.random.default_rng(0)
    rows = []
    for k in range(400):
        n = 10
        odds = np.round(rng.uniform(1.5, 60, n), 1)
        win = rng.choice(n, p=(1 / odds) / (1 / odds).sum())
        for i in range(n):
            rows.append({'レースID': f'2025{k:08d}', '日付': pd.Timestamp('2025-01-01') + pd.Timedelta(days=k),
                         '馬番': i + 1, '単勝': odds[i], '着順': 1 if i == win else 2 + i,
                         '騎手': f'J{i}', '調教師': 'T', '父': 'S', '母父': 'M', '競馬場': '中山', '芝/ダート': '芝',
                         '休養日数': rng.integers(14, 200), '年齢': 3})
    df = pd.DataFrame(rows)
    art = ume.train(df, valid_days=60, max_rounds=30)
    assert art['n_iter'] >= 20 and '母系' not in art['feats'] and '休養日数' in art['feats']
    race = df[df['レースID'] == df['レースID'].iloc[0]].copy().rename(columns={'単勝': '単勝オッズ'})
    race['オッズ取得'] = True
    out = ume.attach_ume(race, art=art)
    r = out['うちの目倍率']
    assert r.notna().all() and abs((r * ume.market_prob(race["単勝オッズ"])).sum() - 1) < 1e-2, r
    hit = (r >= ume.RATIO_TH) & race['単勝オッズ'].between(ume.ODDS_LO, ume.ODDS_HI)
    assert (out['うちの目'] == '👁').equals(hit)
    assert (ume.attach_ume(race, art=art, odds_stale=True)['うちの目'] == '').all()
    race2 = race.copy(); race2.loc[race2.index[0], 'オッズ取得'] = False
    o2 = ume.attach_ume(race2, art=art)
    assert pd.isna(o2['うちの目倍率'].iloc[0]) and o2['うちの目'].iloc[0] == ''
    ume._CACHE['art'] = None   # モデルが無いときは列だけ足して何もしない
    try:
        o3 = ume.attach_ume(race)
        assert (o3['うちの目'] == '').all() and o3['うちの目倍率'].isna().all()
    finally:
        ume._CACHE.clear()



def test_banei():
    """ばんえい: 前走大差負けの判定・タグ・目安勝率（0.77 を掛けて合計1）。"""
    from src.banei import big_loss, tags_of, score
    assert big_loss([{'差': 78.0}, {'差': 42.8}, {'差': 0.2}])
    assert not big_loss([{'差': 75.2}, {'差': 5.5}, {'差': 14.1}])
    assert not big_loss([{'差': 10.0}, {'差': 0.0}])
    h = {'斤量': 695.0, '性齢': 'セ5', '年齢': 5, '牝': False, '騎手': '金田利貴', '馬体重増減': -16}
    t = tags_of(h, [{'差': 0.0, '斤量': 705.0}])
    assert '⬇️斤量−10kg' in t and 'セ5歳' in t and '🏅金田利貴' in t and '📉体重-16kg' in t, t
    hs = [{'馬番': 1, 'オッズ': 2.0, 'tags': ['💤前走40秒負け']}, {'馬番': 2, 'オッズ': 2.0, 'tags': []}]
    r = score(hs)
    assert r[0]['馬番'] == 2 and abs(sum(x['目安勝率'] for x in r) - 1) < 1e-9
    assert abs(r[1]['目安勝率'] / r[0]['目安勝率'] - 0.77) < 1e-9


def test_upside():
    """🎯上振れ狙い／⏸️見送り: ◎が1番人気（同じオッズも）なら見送り・オッズが足りなければ出さない・ばんえいの投稿とページに出る・印は変えない。"""
    from src.tickets import upside
    from src import banei
    from src.nankan_html import build_html
    o = {1: 2.0, 2: 4.0, 3: 4.0, 4: 9.9, 5: 30.0, 6: 50.0}
    assert not upside(1, o)['go'] and upside(3, o)['go'] and '2番人気の4.0倍' in upside(3, o)['why'] and '僅差' not in upside(3, o)['why']
    assert not upside(1, {**o, 2: 2.0})['go'] and '僅差' in upside(2, {**o, 2: 2.2})['why']
    assert upside(1, {**o, 1: None}) == {} and upside(1, {1: 2.0, 2: None, 3: None, 4: 5, 5: 6, 6: 7}) == {} and upside(None, o) == {} and upside(1, {}) == {}
    def race(ai=True, st='result'):
        hs = [{'馬番': i, '馬名': f'馬{i}', 'オッズ': o[i], '人気': i, '取消': False, 'tags': [], 'AI': ({2: .4}.get(i, .12), .5), '騎手': 'j', '性齢': '牡4'} for i in o]
        r = dict(race_id='202665122110', place='ばんえい', R=10, name='t', time='19:00', course='直200m', baba='', horses=hs, ai=ai, banei=True, nankan=False, grade=False, odds_status=st, v2=ai)
        r['ranked'] = banei.score(hs, ai=ai)
        r['upside'] = banei.upside_of(r)
        return r
    r = race()
    assert r['ranked'][0]['馬番'] == 2 and r['upside']['go'] and '🎯上振れ狙い' in banei.format_race(r)
    page = build_html([r], '20261222')
    assert page.count('class="upx go"') == 1 and '"up": {"go": true' in page
    assert race(ai=False)['upside'] == {} and race(st='yoso')['upside'] == {} and '上振れ狙い' not in banei.format_race(race(st='yoso'))


def test_formation_view():
    """隊列予想図（静止画）: 枠番の計算・前ほど左・アニメーション（JS）を含まない・地方ページに出る。"""
    import pandas as pd
    from src.formation_view import waku_of, formation_rows_from_df, build_formation_html, pace_label
    assert [waku_of(i, 8) for i in (1, 8)] == [1, 8]
    assert [waku_of(i, 10) for i in range(1, 11)] == [1, 2, 3, 4, 5, 6, 7, 7, 8, 8]
    assert [waku_of(i, 18) for i in (1, 2, 3, 16, 17, 18)] == [1, 1, 2, 8, 8, 8]
    df = pd.DataFrame({'馬番': [1, 2, 3, 4, 5, 6], '馬名': list('ABCDEF'), '印': ['◎', '〇', '▲', '', '', ''],
                       '勝率(AI予測)': [.3, .2, .15, .15, .1, .1], '想定位置率': [.6, .2, .4, .3, .5, .45],
                       '想定ゾーン': ['後方', '逃げ', '先行', '先行', '後方', '中団'],
                       '想定位置既知': [True, True, True, True, False, True]})
    rows = formation_rows_from_df(df)
    h = build_formation_html(rows, pace='⚡ 想定ハイペース', track='芝')
    assert '<svg' in h and '<script' not in h and 'stroke-dasharray="3 2"' in h and '想定ハイペース' in h
    # 逃げの 2番 が一番左
    import re
    xs = {int(n): float(x) for x, n in re.findall(r'<text class="hn" x="([\d.]+)"[^>]*>(\d+)<', h)}
    assert min(xs, key=xs.get) == 2, xs
    assert pace_label('x\n⚡ 想定ハイペース｜想定先行馬 4頭/16頭') == '⚡ 想定ハイペース'
    assert build_formation_html(rows[:1]) == ''
    from src.nankan_html import build_html
    hs = [{'馬番': i, '馬名': f'馬{i}', 'オッズ': 2.0 + i, '人気': i, '目安勝率': .5 / i, '印': '◎〇▲△△'[i - 1],
           'tags': [], '騎手': '騎手', '性齢': '牡4', '斤量': 56.0} for i in range(1, 6)]
    info = dict(race_id='202645122111', place='浦和', R=11, name='テスト特別', time='17:45', course='ダ1500',
                baba='良', ranked=hs, horses=hs, ai=False, nankan=True,
                formation=[{'no': i, 'e': .1 * i, 'z': ZONES, 'k': True} for i, ZONES in
                           zip(range(1, 6), ['逃げ', '先行', '中団', '後方', '後方'])], pace='前に行く馬 1頭')
    page = build_html([info], '20261221')
    assert 'kbfm' in page and 'テスト特別' in page and '前に行く馬 1頭' in page and 'kbrs' not in page


def test_nankan_last3():
    """南関東は場ごとの最後の3レース（11R までの日は9〜11R）。その3レースの重賞は、重賞の投稿と重ならない。"""
    from src import nankan as N
    lst = [{'rid': f'2026{pl}1224{r:02d}', 'name': '', 'time': '', 'grade': '重賞' if r in (8, 9) else ''} for pl, n in (('42', 12), ('44', 11), ('50', 12)) for r in range(1, n + 1)]
    assert [x[4:6] + x[10:] for x in N.race_ids('', lst)] == ['4210', '4211', '4212', '4409', '4410', '4411']
    assert [x[0][4:6] + x[0][10:] for x in N.grade_ids('', lst)] == ['4208', '4209', '4408', '5008', '5009']
    assert N.race_ids('', []) == []


def test_nar_rating():
    """プレレーティング: 年で違う列・せん馬・牝馬・無い馬。直しても合計は変わらない。海外帰りのタグ。"""
    from src import nar_rating as nr
    from src.nankan import score, ABROAD
    c = lambda *x: '<tr>' + ''.join(f'<td>{y}</td>' for y in x) + '\n'                   # noqa: E731  行の終わりが閉じていないページ
    t = nr.parse(c('馬名', '性齢', '所属', '調教師', '2025年JPN<br>ランキング', '2026年', '該当') + c('ア', '牡5', '栗東', '矢 作', '119', '123', 'サウジC1着') + c('イ', 'ｾﾝ8', '大井', '荒山', '118T', '', '(東京大賞典1着)')
                 + c('ウ', '牝4', '船橋', '佐藤', '', '110', 'x') + c('エ', '牡4', '船橋', '佐藤', '', '', ''))
    assert t == {'ア': 123, 'イ': 118, 'ウ': 110, 'エ': None}, t
    hs = [{'馬番': i + 1, '馬名': n, '性齢': s} for i, (n, s) in enumerate(zip('アイウエオ', ('牡5', 'セ8', '牝4', '牡4', '牡4')))]
    pr = {i: (.2, .6) for i in range(1, 6)}
    q = nr.adjust(pr, hs, {'ア': 123, 'イ': 118, 'ウ': 110, 'オ': 118})
    assert abs(sum(a for a, _ in q.values()) - 1) < 1e-9 and abs(sum(b for _, b in q.values()) - 3) < 1e-6 and q[1][0] > q[2][0] > q[3][0] and q[4][0] > q[3][0], q
    assert nr.adjust(pr, hs, {'ア': 123, 'イ': 118}) == pr                              # 物差しになる馬が少なければ触らない
    h = [dict(x, 所属='栗東', 年齢=5, オッズ=3. + i, 前走場='デルマー' if i == 0 else '大井', AI=q[i + 1]) for i, x in enumerate(hs)]
    r = score(h, jpn=True, ai=True)
    assert [ABROAD in x['tags'] for x in r].count(True) == 1 and ABROAD in r[0]['tags']


def test_kouryu_ai():
    """交流重賞 AI: 格の付け方・馬IDの読み取り・Harville の3着内・モデルの係数がそろっていること。"""
    import numpy as np
    from src import kouryu_ai as ka
    assert ka.grade('かしわ記念 Jpn1', '船橋') == 9.5 and ka.grade('天王山S OP', '京都') == 8.5
    assert ka.grade('岩鷲賞 重賞', '盛岡') == 6.5 and ka.grade('グランシャ 重賞', '門別') > ka.grade('岩鷲賞 重賞', '盛岡')
    assert ka.grade('3勝クラス', '阪神') > ka.grade('1勝クラス', '阪神')
    html = ('<tr class="HorseList"><td class="Waku4">4</td><td class="Waku">7</td>'
            '<a href="https://db.netkeiba.com/horse/2018103508/">x</a></tr>')
    assert ka.horse_ids(html) == {7: '2018103508'}
    p3 = ka.harville_top3(np.array([.5, .3, .1, .1]))
    assert abs(p3.sum() - 3) < 1e-6 and p3[0] > p3[1] > p3[2]
    m = ka.load()
    assert m is not None and set(m['coef']) == set(ka.FEATS) and set(m['mu']) == set(ka.FEATS)
    assert m['coef']['jra'] > 0
    assert set(m['coef3']) == set(ka.FEATS) and m['coef3']['交流差'] > 0
    # 地方馬の交流での善戦だけを数える（地元の重賞・中央馬は 0）
    import datetime
    import pandas as pd
    row = lambda b, aff, nm, pl, mg: dict(rid='202650122411', 馬番=b, date=datetime.date(2026, 12, 24), place='50', 所属=aff, 性齢='牡4', 斤量=56., dist=1400,      # noqa: E731
                                          baba='良', prize=3000., cls=9., y2=False, y3=False, new=False, R=11, 体重=480., 増減=0., 騎手='a', 調教師='b', 父='c', 母父='d', 脚質='差',
                                          p1_日付='2026.11.03', p1_場=pl, p1_着='5', p1_名=nm, p1_芝ダ='ダ', p1_距離=1400, p1_頭数=12, p1_着差=mg)
    f = ka.features(pd.DataFrame([row(1, '愛知', 'JBCスプ Jpn1', '金沢', .7), row(2, '兵庫', '笠松グラン 重賞', '笠松', .7), row(3, '栗東', 'JBCスプ Jpn1', '金沢', .7)]),
                    pd.Series([np.nan] * 3))
    assert [round(x, 2) for x in f['交流差']] == [2.3, 0, 0], f['交流差'].tolist()


def test_heavy_able_tag():
    """💧不良で能力上位: 不良・平地・スピード指数がメンバー上位半分・AI上位5頭（先頭5行）だけ。人気は見ない。"""
    import pandas as pd
    from src.race_flags import attach_today_flags
    n = 10
    df = pd.DataFrame({'馬番': range(1, n + 1), '芝/ダート': ['ダート'] * n, '馬場': ['不良'] * n,
                       'ベスト3走_中央値スピード指数': [60, 40, 58, 30, 55, 70, 20, 50, 45, 35]})
    f = ['不良能力' in str(x) for x in attach_today_flags(df)['前走フラグ']]
    # 上位半分（5頭）= 70,60,58,55,50 → 行 5,0,2,4,7。そのうち先頭5行は 0,2,4
    assert f == [True, False, True, False, True, False, False, False, False, False], f
    assert not any('不良能力' in str(x) for x in attach_today_flags(df.assign(馬場='重'))['前走フラグ'])
    assert not any('不良能力' in str(x) for x in attach_today_flags(df.assign(**{'芝/ダート': '障害'}))['前走フラグ'])

def _toy_local(n_days=30, banei=False):
    """地方の結果の蓄積の形をした作り物（1日4R×8頭・同じ馬が何度も走る）。"""
    import numpy as np
    import pandas as pd
    rng = np.random.default_rng(1)
    pw = rng.normal(0, 1, 90)
    rows = []
    for k, d in enumerate(pd.date_range('2025-01-06', periods=n_days, freq='6D')):
        hs = rng.permutation(90)[:32].reshape(4, 8)
        for r in range(4):
            s = 100 - pw[hs[r]] + rng.normal(0, .8, 8)
            if banei:
                s = s * 1.2
            rk = s.argsort().argsort() + 1
            for i in range(8):
                x = {'rid': f"2025{'65' if banei else '44'}{d:%m%d}{r + 1:02d}", '馬番': i + 1, '枠番': i + 1, '着順': rk[i], '馬ID': f'h{hs[r][i]}', '性齢': '牡4',
                     '斤量': 600. + 10 * (i % 3) if banei else 56., '騎手': f'j{i}太郎', '調教師': f't{i}', '秒': round(s[i], 1), '体重': 480, 'レース名': 'C1'}
                x.update({'騎手ID': f'j{i}', '水分': 2.0} if banei else {'騎手名': f'j{i}太郎', '調教師名': f't{i}', 'c1': i + 1, 'c4': rk[i], '上り': 39 + i * .1,
                         '父': f's{i % 3}', '母父': 'b', '距離': 1600, '馬場': 0., 'cls': 2., 'prize': 200., 'y2': 0, 'y3': 0, 'pace': 61.})
                rows.append(x)
    return pd.DataFrame(rows)


def test_local_power_no_leak():
    """地方の AI v2: 前日までの表から本番の引き方をした特徴量 = 学習の表の値（＝その日の結果を覗いていない）。"""
    import numpy as np
    import pandas as pd
    import warnings
    from src import nankan_power as NP, banei_power as BP, jra_ai as J
    warnings.simplefilter('ignore')
    for mod, ban in ((NP, False), (BP, True)):
        h = _toy_local(banei=ban)
        last = h['rid'].str[6:10].max()
        d, st0 = mod.build(h) if ban else mod.build(h, {})
        _, st = mod.build(h[h['rid'].str[6:10] < last]) if ban else mod.build(h[h['rid'].str[6:10] < last], {})
        assert st['data_max'] < st0['data_max']
        rid = h.loc[h['rid'].str[6:10] == last, 'rid'].iloc[0]
        q = h[h['rid'] == rid].reset_index(drop=True)
        e = q[['rid', '馬ID', '馬番', '枠番', '斤量', '騎手', '調教師', 'レース名']].assign(性=0, 年齢=4.0)
        e = e.assign(水分=2.0) if ban else e.assign(場='44', 距離=1600., 馬場=0., cls=2., prize=200., y2=0, y3=0, 父=q['父'], 母父='b', 騎手=q['騎手名'].map(J.clean_name))
        date = f'2025-{last[:2]}-{last[2:]}'
        x = mod.features_from_state(e, st, date).set_index('馬番')
        t = d[d['rid'] == rid].set_index('馬番').reindex(x.index)
        for c in mod.POWER_FEATS:
            if c in J.POS or c == '馬番':
                continue
            a, b = x[c].astype(float).values, t[c].astype(float).values
            assert np.allclose(a, b, atol=1e-3, equal_nan=True), (mod.__name__, c, a, b)
        # 後の結果が入った表から作り直しても、力は変わらない（振り返りの作り直し）
        if not ban:
            y = mod.features_from_state(e, st0, date).set_index('馬番')
            assert np.allclose(y['RT'], x['RT'], atol=.03)
        f = J.jockey_form({'runs': st['runs']}, ['t1', 'いない'], date, col='調教師')
        assert f[0]['n'] > 0 and f[1] is None


def test_local_parsers():
    """地方の結果の読み取りの部品: 通過順・前半のペース・区分・2つの AI の混ぜ方・力の表示。"""
    from src import nankan_power as NP, nankan as K
    assert NP.corner_rank('11,9,(3,12),7,1') == {11: 1, 9: 2, 3: 3, 12: 3, 7: 5, 1: 6}
    assert NP.to_sec('1:52.8') == 112.8 and NP.to_sec('59.9') == 59.9 and NP.to_sec('') != NP.to_sec('')
    assert abs(NP.front_pace([12.0] * 7, 1400) - 60) < 1e-9 and NP.front_pace([12.], 1400) != NP.front_pace([12.], 1400)
    assert NP.class_key(float('nan'), 200, 1, 0) > 200 and NP.class_key(3.0, 200, 0, 0) == 3 and NP.class_key(float('nan'), 200, 0, 0) >= 100
    import numpy as np
    from src.jra_ai import to_top3
    q = to_top3([.9, .8, .3, .2, .1], 3)
    assert abs(q.sum() - 3) < 1e-6 and (np.diff(q) < 0).all() and .9 < q[0] < .98 and to_top3([.5, .5], 3).tolist() == [.5, .5]
    b = K.blend({1: (.6, .9), 2: (.3, .8), 3: (.1, .7), 4: (.0001, .6)}, {1: (.3, .8), 2: (.5, .9), 3: (.1, .7), 4: (.1, .6)})
    assert abs(sum(v[0] for v in b.values()) - 1) < 1e-9 and all(v[1] >= v[0] for v in b.values())
    assert K.blend({}, {1: (1., 1.)}) == {1: (1., 1.)} and K.power_txt({'力順': 1, '時計順': 3}) == '力1位・時計3位' and K.power_txt({}) == ''
    assert K.form_box([{'place': '大井', 'R': 1, 'ranked': []}]) == {'jk': [], 'tk': []}


def test_live_log():
    """本番の記録: 地方の予想の行 → 結果の付け足し → 集計。取り直し・除外・月の数え方。"""
    import datetime
    import pandas as pd
    from src import local_log as L, odds_log as O
    import track_report as T
    row = lambda no, rk, od: (f'<tr class="HorseList"><td class="Result_Num"><div class="Rank">{rk}</div></td><td class="Num Waku1"> <div>1</div></td>'   # noqa: E731
                              f'<td class="Num Txt_C"> <div>{no}</div></td><td class="Odds Txt_C"><span class="OddsPeople">1</span></td><td class="Odds Txt_R"><span >{od}</span></td></tr>')
    pay = ('<tr class="Tansho"><th>単勝</th><td class="Result"><div><span>2</span></div><div><span></span></div></td><td class="Payout"><span>1,470円</span></td></tr>'
           '<tr class="Fukusho"><th>複勝</th><td class="Result"><div><span>2</span></div><div><span>1</span></div></td><td class="Payout"><span>190円<br />3,550円</span></td></tr>')
    html = '<table id="All_Result_Table"><tr><th></th></tr>' + row(2, 1, 14.7) + row(1, 2, 3.2) + row(3, '中止', 9.9) + '</table>' + pay
    p = L.parse_payout(html)
    assert p['単勝払戻'] == {2: 1470} and p['複勝払戻'] == {2: 190, 1: 3550} and p['確定単勝'] == {2: 14.7, 1: 3.2, 3: 9.9}, p
    assert L.parse_payout('') == {} and L.parse_payout(html.split('<tr class="Tansho">')[0]) == {}
    h = lambda no, tags: {'馬番': no, '馬名': f'馬{no}', '目安勝率': .3, 'オッズ': 3.0, 'tags': tags, '印': '◎' if no == 1 else ''}       # noqa: E731
    info = {'race_id': '202642122112', 'place': '浦和', 'R': 12, 'nankan': True, 'ai': True, 'v2': True, 'ranked': [h(1, ['🔄巻き返し候補']), h(2, ['⚖️体重+6kg']), h(3, []), h(4, [])]}
    d = L.merge(None, L.rows_of(info))
    assert list(d.columns) == L.COLUMNS and len(d) == 4 and d['日付'][0] == '2026-12-21' and d['種別'][0] == '南関東' and L.rows_of(dict(info, ranked=[])) == []
    assert len(L.merge(d, L.rows_of(info))) == 4
    assert L.fill(d, lambda u: '', datetime.date(2026, 12, 22)) == 0 and L.fill(d, lambda u: html, datetime.date(2026, 12, 21)) == 0
    assert L.fill(d, lambda u: html, datetime.date(2026, 12, 22)) == 1 and d['着順'].tolist() == ['2', '1', '中止', '除外'], d['着順'].tolist()
    assert L.fill(d, lambda u: html, datetime.date(2026, 12, 22)) == 0
    x = T.shape_local(d)
    assert len(x) == 3 and x['単'].tolist() == [0, 1470, 0]
    txt = T.report(x, '南関東')
    assert '🔄巻き返し候補' in txt and '⚖️体重 ' in txt and 'まだ少ない' in txt
    r = pd.DataFrame({'馬番': [1, 2], '単勝オッズ': [2.0, 5.0], '勝率(AI予測)': [.6, .4], '前走フラグ': ['巻き返し|軽量', ''], '印': ['◎', '〇'], 'AIの版': '新'})
    s = pd.DataFrame(O.snapshot_rows(r, '202606050101', 'morning', datetime.datetime(2026, 12, 26)), columns=O.COLUMNS)
    assert s['タグ'].tolist() == ['巻き返し|軽量', ''] and s['AIの版'][0] == '新'
    hist = pd.DataFrame({'日付': '2026/12/26', 'レースID': '202606050101', '馬番': ['1', '2'], '単勝オッズ': [2.1, 4.9], '単勝払戻': [210, 0], '複勝払戻': [110, 0]})
    j = T.shape_jra(s, hist)
    assert len(j) == 2 and '巻き返し' in T.report(j, 'JRA') and 'まだ記録がない' in T.report(pd.DataFrame(), 'JRA')


def test_debut_pedigree():
    """新馬戦: 馬柱から血統を読む・表記をそろえる・兄姉のデビュー戦で動かすのは全馬初出走のレースだけ。"""
    import pandas as pd
    from src import pedigree as P, jra_ai as J
    k = P.key
    assert k('ハービンジャーHarbinger(英)') == k('ハービンジャー') and k('Malibu Moon') == k('MalibuMoon(米)') == 'MalibuMoon'
    assert k('エトワールIIIEtoile(米)') == 'エトワールIII' != k('エトワールII') and k('アルデバランIIAldebaran(米)') == k('アルデバランII') and k("Poet'sVoice(英)") == "Poet'sVoice"
    html = ('<td class="Horse_Info" id="x"><div class="fc"><div class="Horse01 fc">ハービンジャー</div><div class="Horse02"><a href="https://db.netkeiba.com/horse/2024102953">カローナ</a></div>'
            '<div class="Horse03">マレンカヤ</div><div class="Horse04">(Poet&#039;s Voice)</div></div></td>')
    c = P.parse_card(html)
    assert c == {'2024102953': {'父': 'ハービンジャー', '母': 'マレンカヤ', '母父': "Poet's Voice"}}, c
    f = P.Filler({'1': {'父': 'ハービンジャーHarbinger(英)', '父系': 'Danzig系', '母': '甲', '母父': "Poet'sVoice(英)", '母父系': '不明'}, '2': {'父': '不明', '父系': '不明', '母': '不明', '母父': '不明', '母父系': '不明'}})
    o = f.full(c['2024102953'])
    assert o['父'] == 'ハービンジャーHarbinger(英)' and o['父系'] == 'Danzig系' and o['母父'] == "Poet'sVoice(英)" and o['母'] == 'マレンカヤ' and f.full({})['父'] == '不明'
    assert P.memo('ハービンジャーHarbinger(英)', '不明', '兄姉1頭') == '父ハービンジャー・兄姉1頭' and P.memo('不明', '', float('nan')) == '' and P.memo('A', '', '', '好気配') == '父A・調教「好気配」'
    st = {'sib': pd.DataFrame({'母': ['甲', '甲', '乙', '甲'], '馬ID': ['a', 'b', 'c', 'me'], '日付': pd.to_datetime(['2024-07-01', '2025-07-01', '2025-07-01', '2024-01-01']),
                               '着順': [1, 9, 2, 1], 't0': [.8, -.2, .8, .8]})}
    s = J.siblings(st, ['甲', '乙', '不明'], ['me', 'x', 'y'], '2025-06-01')
    assert s['n'].tolist() == [1, 0, 0] and s['t3'].tolist() == [1, 0, 0] and abs(s['s'][0] - .8 / 5) < 1e-9
    e = pd.DataFrame({'母': ['甲', '乙'], '馬ID': ['me', 'x']})
    x = pd.DataFrame({'sf': [0, 0], 'cn': [0., float('nan')]})
    q = J.debut_shift(e.assign(短評=['態勢万全', '動き平凡']), x, st, '2026-01-01')
    assert abs(q['d_sib'][0] - J.SIB_C * .1) < 1e-9 and abs(q['d_sib'][1] - J.SIB_C * .16) < 1e-9 and q['d_com'][0] > .4 > 0 > q['d_com'][1] and J.debut_comments()['好気配'] > .1
    assert J.debut_shift(e, x.assign(cn=[0, 1]), st, '2026-01-01') is None and J.debut_shift(e, x.assign(sf=2), st, '2026-01-01') is None
    assert J.debut_shift(e, x, {}, '2026-01-01') is None and J.debut_shift(e.drop(columns='母'), x, st, '2026-01-01') is None


def test_urare():
    """売れすぎの人気馬（2026-12-23・表示専用）: 1〜3番人気・◎以外・オッズがそろっているときだけ。勝率と◎は動かさない。"""
    import pandas as pd
    from src import urare, nankan as N
    from src.insights import danger_reasons
    for k, n in (('jra', 120), ('nankan', 118)):
        m, b = urare._load(k)
        assert len(m['feats']) == n and len(b) == 4 and not [c for c in m['feats'] if 'オッズ' in c or '人気' in c or c in ('mk', 'bl', 'ai')], k
        x = pd.DataFrame(np.random.default_rng(0).normal(size=(9, n)), columns=m['feats'])
        x['cn'] = 5
        a = urare.adjust(x, k)
        assert a.shape == (9,) and np.isfinite(a).all()
        assert urare.adjust(x.assign(cn=0), k) is None and urare.adjust(x.drop(columns=m['feats'][0]), k) is None
    o, w, a = [2.0, 4.0, 5.0, 8.0, 20.0], [.4, .2, .2, .15, .05], [0, -.6, .1, -.6, -.6]
    f = urare.flags(o, w, a, 'jra')
    assert f[0] is None and f[1] and f[1] < .89 and f[2:] == [None] * 3, f                       # 4番人気以下は付けない
    assert urare.flags(o, w, [-.9, 0, 0, 0, 0], 'jra')[0] is None                              # ◎には付けない
    for bad in ([2.0, None, 5.0, 8.0, 20.0], [2.0, 0, 5.0, 8.0, 20.0]):
        assert urare.flags(bad, w, a, 'jra') == [None] * 5
    assert urare.flags(o, w, [None] * 5, 'jra') == [None] * 5
    d = pd.DataFrame({'単勝オッズ': o, '売れすぎ': [np.nan, .8, np.nan, np.nan, np.nan]})
    assert danger_reasons(d) == ['', '売れすぎ', '', '', '']
    hs = [{'オッズ': q, '目安勝率': p, '売れすぎ材料': z, 'tags': ['⚠️AIが低い人気馬']} for q, p, z in zip(o, w, a)]
    N.urare_tags(hs)
    assert [h['tags'] for h in hs][:3] == [['⚠️AIが低い人気馬'], [N.URARE], ['⚠️AIが低い人気馬']] and [h['目安勝率'] for h in hs] == w


def test_memo_ui():
    """📝メモ（2026-12-23）: 朝刊に部品が入り、データベースが無いと何も出ない作り。"""
    from src import memo_ui as U, reports, sports_view
    assert reports._MORNING_TEMPLATE.count('__MEMO_HTML__') == 1 and '<section id="memo" data-pg="front" hidden>' in reports._MORNING_TEMPLATE
    assert 'class="mm"' in reports._MORNING_TEMPLATE and 'class="mm"' in sports_view.SPORTS_JS
    assert 'if(!window.claude||!window.claude.use) return;' in U.MEMO_JS and "db.doc('memos/owner').get()" in U.MEMO_JS
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    b = open(os.path.join(root, 'build_race_flags.py'), encoding='utf-8').read()
    assert 'build_memo_results()' in b
    for y in ('auto_morning', 'auto_predict'):
        assert 'git add results.json' in open(os.path.join(root, f'.github/workflows/{y}.yml'), encoding='utf-8').read()


def test_name_by_id():
    """騎手・調教師は ID で引く（2026-12-23: 出馬表の「石川」＝石川裕紀人を石川倭にしていた）。"""
    from bs4 import BeautifulSoup
    from src import names
    from src.utils import resolve_name
    jk = ['石川裕紀', '石川倭', '吉村智洋', '吉村誠之', 'Ｍ．デム', '武豊']
    td = BeautifulSoup('<td class="Jockey"><a href="https://db.netkeiba.com/jockey/result/recent/01150/" title="石川"> 石川</a></td>', 'html.parser').td
    assert names.link_id(td) == '01150' and names.link_id(None) == ''
    assert names.person('騎手', '01150', '石川', jk) == '石川裕紀' and names.person('騎手', '05534', '石川倭', jk) == '石川倭'
    assert names.person('騎手', '01216', '▲吉村', jk) == '吉村誠之' and names.person('騎手', '05212', 'Ｍデムーロ', jk) == 'Ｍ．デム'
    assert names.person('調教師', '01164', '栗東安田', ['[西] 安田隆行', '[西] 安田翔伍']) == '[西] 安田翔伍'
    assert names.person('騎手', '09999', '☆武', jk) == '武'                      # 表に無い新人を似た名前の人にしない
    assert resolve_name('石川', jk) == '石川' and resolve_name('武', jk) == '武豊'   # ID が無いとき、2人いるなら選ばない
    assert names.full('石川裕紀') == '石川裕紀人' and names.full('石川倭') == '石川倭' and names.full(None) == ''
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    assert 'name_ids.csv' in open(os.path.join(root, '.github/workflows/weekly_update.yml'), encoding='utf-8').read()


def test_story():
    """きょうの物語・全頭ひとこと物語（表示専用）: 事実の数え方・JRA と断る・土曜の勝ち分がそろわない日曜は節目を書かない。"""
    import pandas as pd
    from src import story as S, track_bias
    rows = []

    def race(rid, day, name, res, place='中山'):
        for f, (i, nm, jk) in enumerate(res, 1):
            rows.append({'着順': f, '馬番': f, '馬名': nm, '性齢': '牡3', '騎手': jk, '人気': f, '馬ID': i, 'レースID': rid, '日付': day, '競馬場': place, '距離': 1600,
                         '芝/ダート': '芝', 'レース名': name, '母': 'ハハ' + nm, '調教師': '[東] 国枝栄', '馬体重': '480(0)', '出走頭数': len(res)})
    A, B = ('2023100001', 'エーホース', '武豊'), ('2023100002', 'ビーホース', '横山典弘')
    race('1', '2025/06/01', '2歳新馬', [A, B])
    race('2', '2025/12/28', '第42回ホープフルS(G1)', [A, B])
    race('3', '2026/12/20', '有馬(仮)特別(3勝クラス)', [B, A])
    d = S.prep(pd.DataFrame(rows))
    df = pd.DataFrame([{'馬番': 1, '馬名': A[1], '馬ID': A[0], '性齢': '牡3', '騎手': '武豊', '調教師': '[東] 国枝栄', '印': '◎', '勝率(AI予測)': .6},
                       {'馬番': 2, '馬名': B[1], '馬ID': B[0], '性齢': '牡3', '騎手': '武豊', '調教師': '[東] 国枝栄', '印': '〇', '勝率(AI予測)': .4}])
    r = {'df': df, 'place': '中山', 'num': 11, 'title': '有馬記念(G1)'}
    f = S.field_lines(df, r, '2026-12-27', d=d)
    assert f[1]['h'] == 'ホープフルSの勝ち馬' and '去年12月のホープフルSを制したG1馬。' in f[1]['s'], f
    assert set(f) == {1, 2} and all(v['h'] and v['s'] for v in f.values())
    x = S.day_stories([r], '2026-12-27', d=d)
    hs = [x['lead']['h']] + [i['h'] for g in x['sec'] for i in g['i']]
    assert any('エーホースとビーホース' in h for h in hs), hs
    assert S.day_stories([r], '2027-02-27', d=d) == {} and S.field_lines(df, r, '2027-02-27', d=d) == {}      # データが古い
    assert S.ago(1200) == '3年ぶり' and S.ago(500) == '500日ぶり' and S.short('第67回宝塚記念(G1)') == '宝塚記念' and S.short('天皇賞(春)(G1)') == '天皇賞(春)'
    # 通算の土台: 公式の通算と合わせた数がそろっている
    b = S._base()
    assert b[('騎手', '武豊')] > 4000 and all(v >= 0 for v in b.values()) and len(b) > 350
    old = track_bias.load_cache
    try:
        w = {'no': 1, 'f': 1, 'j': '武豊', 'tr': '[東] 国枝栄'}
        R = {str(i): {'d': '2026-12-26', 'v': '中山', 'top': [w]} for i in range(12)}
        track_bias.load_cache = lambda *a: {'races': R}
        add, late = S._extra_wins(d, pd.Timestamp('2026-12-27'), {'中山'})
        assert add[('騎手', '武豊')] == 12 and late == 1
        assert S._extra_wins(d, pd.Timestamp('2026-12-27'), {'中山', '阪神'})[0] is None        # 阪神の土曜が無い
        R.pop('0')
        assert S._extra_wins(d, pd.Timestamp('2026-12-27'), {'中山'})[0] is None
        assert S._extra_wins(d, pd.Timestamp('2026-12-26'), {'中山', '阪神'}) == ({}, 0)          # 土曜はそのまま
    finally:
        track_bias.load_cache = old


if __name__ == '__main__':
    sys.exit(1 if _run_all() else 0)
