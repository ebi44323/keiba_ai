"""夕刊: 14時ごろ、まだ走っていないレースを当日の馬場と結果を入れて予想し直し、朝刊を夕刊に差し替える（2026-12-22〜）。

- auto_predict.yml の毎回の最後に呼ばれる。開催日の 14:00〜15:30（JST）の最初の1回だけ動き、ほかは何もしない
  （投稿済みの目印は posted_races.json の `evening`）。外部クロックの起動は増やしていない。
- 中身: 馬場診断（内外・前後・時計）／朝の◎の答え合わせ／朝からの変化／残りレースの最新の予想。
- 出力: Discord に1通（HTML 添付）と、morning_out/（ワークフローが morning-report ブランチへ置く）。
使い方: python auto_evening.py [--date YYYYMMDD] [--at HHMM] [--force] [--no-post]
"""
import argparse
import datetime
import json
import os
import sys

import requests

import auto_morning as M

logger = M.logging.getLogger('auto_evening')
MARK = 'evening'
START, END = datetime.time(14, 0), datetime.time(15, 30)      # 2026-12-26: 14:15 → 14:00（ページの差し替えが10Rの発走に間に合わなかった）
PICKS_URL = 'https://raw.githubusercontent.com/{repo}/morning-report/picks.json'


def load_picks(date_hf: str) -> dict:
    """朝刊の印（picks.json）。今日の分でなければ空。"""
    p = os.path.join(M.MORNING_OUT_DIR, 'picks.json')
    try:
        if os.path.exists(p):
            j = json.load(open(p, encoding='utf-8'))
        else:
            r = requests.get(PICKS_URL.format(repo=os.environ.get('GITHUB_REPOSITORY', 'ebi44323/keiba_ai')), timeout=15)
            r.raise_for_status()
            j = r.json()
        if j.get('date') == date_hf:
            return j
        logger.warning(f"朝の印は {j.get('date')} のもの。答え合わせは載せない")
    except Exception as e:
        logger.warning(f'朝の印を読めない（答え合わせは載せない）: {e}')
    return {}


def discord_text(label: str, eve: dict, results: list, first: str) -> str:
    L = [f'🌇 **keiba-ebye 夕刊** | {label}', f'{first}以降の {len(results)}R を、今日の馬場と結果を入れて予想し直しました。', '']
    if eve['tracks']:
        L.append('**馬場診断**')
        for t in eve['tracks']:
            L.append(f"・{t['v']}{t['s']}{'（' + t['b'] + '）' if t['b'] else ''}: {t['gt']}・{t['ft']}" + (f"・{t['tm']}" if t.get('tm') else ''))
        L += [f"・{c['v']}芝のクッション値 {c['x']:.1f}（{c['w']}・平均{c['a']:.1f}）" for c in eve.get('cush') or []]
        L.append('')
    s = eve['score']
    if s['n']:
        L += [f"**朝の◎ ここまで** {s['n']}戦{s['win']}勝・3着以内{s['in3']}回（単勝回収{s['tan']}%・複勝回収{s['fuk']}%）", '']
    ch = [m for m in eve['moves'] if m['chg']]
    if ch:
        L.append('**◎が替わったレース**')
        L += [f"・{m['rc']} {m['o']} → **{m['x']}**（{m['xp']}%）{m['why']}" for m in ch[:6]]
        L.append('')
    L.append('**残りレースの◎**')
    for r in results:
        a = r['df'].iloc[0]
        L.append(f"・{r['place']}{r['num']}R {int(float(a['馬番']))}番 {a['馬名']} {float(a['勝率(AI予測)']) * 100:.0f}%（{float(a['単勝オッズ']):.1f}倍）")
    return '\n'.join(L)[:1950]


def run(date_str=None, at=None, force=False, no_post=False) -> bool:
    now = datetime.datetime.now(M.JST)
    if date_str:
        now = M.JST.localize(datetime.datetime.strptime(date_str + (at or '1431'), '%Y%m%d%H%M'))
    if not force and not (START <= now.time() <= END):
        logger.info('夕刊の時間ではない。終了。')
        return False
    d8, dh, label = now.strftime('%Y%m%d'), now.strftime('%Y-%m-%d'), now.strftime('%Y/%m/%d')
    races = M.get_todays_races(d8)
    if not races:
        logger.info('開催なし。終了。')
        return False
    if not force and MARK in M.posted_races_get(dh):
        logger.info('夕刊は投稿済み。終了。')
        return False
    left = sorted((r for r in races if (r['time'] - now).total_seconds() > 5 * 60), key=lambda r: (r['time'], r['id']))
    if not left:
        logger.info('残りのレースが無い。終了。')
        return False
    from src import evening, jra_ai, track_bias
    bundle = M.prepare_model_and_data(force_retrain=False)
    state, _ = jra_ai.load()
    if state is None:
        logger.warning('新AIの表を読めないので夕刊は出さない。')
        return False
    days = track_bias.ensure(dh, state, now=now)
    memos = M.load_horse_memos()
    results = []
    for r in left:
        try:
            df, topics, reco, pace, conf, track, _, dist, err = M.run_real_prediction(
                r['id'], dh, bundle, skip_live_scrape=False, ev_first=True, ev_threshold=1.5, min_win_prob=0.18)
        except Exception as e:
            logger.warning(f"推論失敗 {r['id']}: {e}")
            continue
        if df is None:
            continue
        results.append({'df': df, 'place': r['place'], 'num': r['num'], 'title': r.get('title', ''), 'time': r['time'].strftime('%H:%M'),
                        'track': track or '', 'dist': dist or '', 'confidence': conf or '', 'pace': pace or '', 'topics': topics or [],
                        'reco': reco or '', 'date': dh, 'rid': str(r['id'])})
    if not results:
        logger.error('夕刊: 1レースも予想できなかった。')
        return False
    pk = load_picks(dh)
    eve = evening.build(state, days, dh, results, pk)
    html = M.generate_pdf_report(results, ev_threshold=1.5, all_memos=memos, edition='evening', extra=eve)
    if not html:
        logger.error('夕刊: HTML を作れなかった。')
        return False
    html = html.decode('utf-8')
    M.export_for_artifact(html, d8, len(results), edition='evening', picks=pk, now=now)
    if no_post:
        logger.info(f'--no-post: 夕刊の HTML だけ作成（{len(results)}R）')
        return True
    text = discord_text(label, eve, results, left[0]['time'].strftime('%H:%M'))
    r = requests.post(M.DISCORD_WEBHOOK_URL, data={'payload_json': json.dumps({'content': text}, ensure_ascii=False)},
                      files={'files[0]': (f'keiba_{d8}_evening.html', html.encode('utf-8'), 'text/html; charset=utf-8')}, timeout=30)
    if r.status_code in (200, 204):
        M.posted_races_mark(MARK, dh)
        logger.info('夕刊を投稿した。')
        return True
    logger.warning(f'夕刊の投稿に失敗 HTTP {r.status_code}: {r.text[:200]}')
    return False


if __name__ == '__main__':
    a = argparse.ArgumentParser(description='夕刊 → Discord・アーティファクト用HTML')
    a.add_argument('--date', default=None)
    a.add_argument('--at', default=None, help='--date と一緒に使う時刻 HHMM（既定 1431）')
    a.add_argument('--force', action='store_true')
    a.add_argument('--no-post', action='store_true')
    a = a.parse_args()
    try:
        run(a.date or None, a.at or None, a.force, a.no_post)
    except Exception as e:
        logger.exception('夕刊が異常終了しました')
        M._send_alert(f'🔴 **夕刊クラッシュ**\n```{type(e).__name__}: {str(e)[:400]}```\nActionsログを確認してください。')
        sys.exit(1)
