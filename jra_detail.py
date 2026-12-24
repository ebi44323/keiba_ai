"""JRA のレースを1つずつ詳しく見る（手動・投稿しない・ページも記録も書き換えない）。

  python jra_detail.py 202606050811

朝刊と同じ推論を通して、全頭の勝率・力・時計・1角の予想・AIの根拠・前走のタグと、展開・買い目・記者・全頭ひとことを出す。
枠順が出た直後に見るためのもの（オッズは前売り前なら予想オッズ。調教評価と当日の馬場はまだ入らないことがある）。
Actions では auto_morning.yml の入力 detail にレースID を入れる（結果は実行ページの Summary）。
"""
import sys
import json
import logging

logger = logging.getLogger('jra_detail')
SKIP = ('rows', 'st', 'riv')


def _dump(x) -> str:
    return json.dumps(x, ensure_ascii=False, default=str, indent=1)


def table(df) -> str:
    import pandas as pd
    from src.jra_ai import power
    from src.paper import market
    m = market(df)
    pc = lambda v: '' if v is None or v != v else f'{float(v) * 100:.1f}'                       # noqa: E731
    head = ['印', '枠', '馬番', '馬名', '騎手', '斤量', '単勝', '市場', 'AI', '偏り前', '3着内', '力', '力順', '時計順', '1角', '隊列', '調教', '前走フラグ', 'AI根拠']
    rows = []
    for i, (_, r) in enumerate(df.iterrows()):
        g = lambda k: '' if r.get(k) is None or str(r.get(k)) in ('nan', '<NA>') else r.get(k)   # noqa: E731,B023
        why = r.get('AI根拠')
        why = ' '.join(f'{k}{v:+.2f}' for k, v in why) if isinstance(why, list) else ''
        rt = pd.to_numeric(r.get('力'), errors='coerce')
        rows.append([g('印'), g('枠番'), g('馬番'), g('馬名'), g('騎手'), g('斤量'), g('単勝オッズ'), pc(None if m is None else m.iloc[i]),
                     pc(r.get('勝率(AI予測)')), pc(r.get('勝率(偏り前)')), pc(r.get('複勝率(AI予測)')), power(rt) or '', g('力順'), g('時計順'),
                     g('想定隊列順'), g('想定ゾーン'), g('調教評価'), g('前走フラグ'), why])
    f = lambda r: '| ' + ' | '.join(str(x).replace('|', '/') for x in r) + ' |'               # noqa: E731
    return '\n'.join([f(head), f(['---'] * len(head))] + [f(r) for r in rows])


def show(rid: str, bundle) -> None:
    import datetime
    from auto_morning import get_todays_races, run_real_prediction
    from src import jra_ai, paper, tickets
    from src.grade_notes import build_grade_notes
    # レースID から日付は分からないので、この先8日の一覧から探す
    now = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=9)))
    r = date = None
    for k in range(8):
        d = now + datetime.timedelta(days=k)
        r = next((x for x in get_todays_races(d.strftime('%Y%m%d')) if str(x['id']) == rid), None)
        if r:
            date = d.strftime('%Y-%m-%d')
            break
    if not r:
        print(f'{rid}: この先8日の一覧に見つかりません')
        return
    df, topics, reco, pace, conf, track, _, dist, err = run_real_prediction(rid, date, bundle, skip_live_scrape=False, ev_first=True, ev_threshold=1.5, min_win_prob=0.18)
    if df is None:
        print(f'{rid}: 予想できませんでした（{err}）')
        return
    item = dict(df=df, place=r['place'], num=r['num'], title=r.get('title', ''), time=r['time'].strftime('%H:%M') if r.get('time') else '', track=track or '',
                dist=dist or '', confidence=conf or '', pace=pace or '', topics=topics or [], reco=reco or '', date=date, rid=rid)
    got = f"{int(df['オッズ取得'].fillna(False).sum())}/{len(df)}頭" if 'オッズ取得' in df.columns else '不明'
    ver = df['AIの版'].iloc[0] if 'AIの版' in df.columns else '?'
    print(f"### {r['place']}{r['num']}R {item['title']} {date} {item['time']} {track}{dist}\n\nAIの版: {ver}・オッズ {got}・{jra_ai.reason_text(df)}\n\n{table(df)}\n")
    for name, fn in (('展開', lambda: pace), ('ラベル', lambda: conf), ('買い目', lambda: reco), ('組み立て', lambda: tickets.from_df(df)),
                     ('重賞ガイド', lambda: build_grade_notes(df, item)), ('特別号', lambda: paper.special_issue(df, item))):
        try:
            v = fn()
            if name == '特別号' and v:
                print('\n#### 全頭ひとこと\n\n```\n' + _dump(v.get('st')) + '\n```\n\n#### 対戦\n\n```\n' + _dump(v.get('riv')) + '\n```')
                v = {k: x for k, x in v.items() if k not in SKIP}
            print(f'\n#### {name}\n\n```\n{v if isinstance(v, str) else _dump(v)}\n```')
        except Exception as e:
            print(f'\n#### {name}: 出せません（{type(e).__name__}: {e}）')


if __name__ == '__main__':
    from auto_morning import prepare_model_and_data
    b = prepare_model_and_data(force_retrain=False)
    for x in sys.argv[1:]:
        show(x, b)
