"""南関東 夕方投稿（場ごとの最後の3レース）・ばんえいの最終3レースと地方全場の重賞 → Discord。

ばんえい（2026-12-21〜）: 16:45 の回に南関東と一緒に最終3レースを投稿する（src/banei.py）。投稿済みは 'banei'。
高知ファイナル（2026-12-21〜）: 発走の55〜10分前に起動された回で1通（20:50 発走なら 20:15 の外部クロック）。投稿済みは 'kochi_final'。
  この回は南関東のページ（nankan_out）を書き換えない。勝率は地方全場の AI（src/chihou_power.py）。

地方全場の重賞（ばんえい以外・2026-12-21〜）: 16:30 より前に発走するものは、発走40分前以内になった回に
1レースずつ投稿する（auto_predict.yml が 9:00〜16:45 の15分ごとに呼ぶ）。16:30 以降に発走するものは
16:45 の回に南関東と一緒に投稿する。投稿済みは posted_races.json の 'g:<race_id>'。

JRA の朝刊とは別の投稿。南関東の開催がある日だけ、場ごとの最後の3レース（12R の日は10〜12R・11R までの日は9〜11R）の単勝オッズとタグを1回投稿する。
- 起動: auto_predict.yml の最後の回（16:45 JST・外部クロック）と auto_nankan.yml（手動・保険の cron）。
- 南関東は 16:30 より前・21:00 以降は何もしない（--force で無視）。投稿済みなら何もしない（posted_races.json の 'nankan'）。
- 南関東の開催が無い日は静かに終了する。
中身は src/nankan.py。
投稿と同時に nankan_out/latest.html と meta.json を書く（ワークフローが nankan-report ブランチへ置き、
クラウドの定期タスクが南関東専用のアーティファクトを差し替える。src/nankan_html.py）。

  python auto_nankan.py                 # 今日（JST）
  python auto_nankan.py --date 20261221 --force --no-post   # 投稿せず表示だけ
"""
import os
import sys
import argparse
import datetime
import logging

import requests

from src.nankan import collect, format_race, FOOTER, FOOTER_AI, FOOTER_OTHER, FOOTER_JPN, FOOTER_KOCHI, race_list, grade_ids, build_race, kochi_final, NANKAN, OTHER
from src.nankan_html import build_html, build_meta
from src import banei
from src.discord_utils import posted_races_get, posted_races_mark
from src import local_log

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger('nankan')

JST = datetime.timezone(datetime.timedelta(hours=9))
WEBHOOK = os.environ.get('DISCORD_WEBHOOK_URL', '').strip()
MARK = 'nankan'
BANEI = 'banei'
KOCHI = 'kochi_final'
KOCHI_WIN = (10, 55)   # 高知ファイナルは発走の55〜10分前に起動された回で投稿（20:50 発走なら 19:55〜20:40）
EARLIEST = (16, 30)
FIRST_HOUR = 9
GRADE_LEAD = 40   # 16:30 より前の重賞は発走40分前から投稿（15分ごとの起動なので25〜40分前に1回）
LATEST_HOUR = 21
OUT_DIR = 'nankan_out'


def _post(text: str) -> bool:
    try:
        r = requests.post(WEBHOOK, json={'content': text[:1990], 'username': 'keiba-ebye 🌙南関東'}, timeout=15)
        if r.status_code not in (200, 204):
            logger.warning(f'Discord HTTP {r.status_code}: {r.text[:200]}')
        return r.status_code in (200, 204)
    except Exception as e:
        logger.error(f'Discord 送信エラー: {e}')
        return False


def _chunks(blocks, limit=1900):
    out, cur = [], ''
    for b in blocks:
        if cur and len(cur) + len(b) + 2 > limit:
            out.append(cur)
            cur = ''
        cur = (cur + '\n\n' + b) if cur else b
    if cur:
        out.append(cur)
    return out


def _start(now, hhmm):
    try:
        hh, mm = map(int, hhmm.split(':'))
        return now.replace(hour=hh, minute=mm, second=0, microsecond=0)
    except Exception:
        return None


def _post_kochi(rid, d, date_hf, no_post):
    info = build_race(rid)
    if info is None or not info['ranked']:
        logger.info('高知ファイナル: 出馬表かオッズが取れないので載せない。')
        return
    logger.info(f"高知ファイナル: 前走のレース後コメントを {info.get('コメント頭数', 0)}頭分読めた")
    wd = '月火水木金土日'[d.weekday()]
    msg = f"🌃 **高知ファイナルレース {d.month}/{d.day}({wd})**\n\n{format_race(info)}\n\n-# {FOOTER_KOCHI}"
    print(msg)
    print('-' * 40)
    if no_post:
        return
    if not WEBHOOK:
        logger.error('DISCORD_WEBHOOK_URL が未設定です。')
        sys.exit(1)
    if _post(msg[:1990]):
        posted_races_mark(KOCHI, date_hf)
        local_log.save([info])


def full_page(place: str, date8=None):
    """1つの場の全レース＋全国の重賞（発走前のもの）のページだけを作る（手動・Discord には投稿しない・投稿済みの記録も付けない）。"""
    now = datetime.datetime.now(JST)
    date8 = date8 or now.strftime('%Y%m%d')
    today, out, gone = date8 == now.strftime('%Y%m%d'), [], []
    for x in race_list(date8):
        pl = x['rid'][4:6]
        if pl != place and not (x['grade'] and (pl in NANKAN or pl in OTHER)):
            continue
        st = _start(now, x['time']) if today else None
        if st is not None and st - now < datetime.timedelta(minutes=3):
            if pl == place:
                gone.append(f"{int(x['rid'][-2:])}R")
            continue
        r = build_race(x['rid'], x['grade'])
        if r is not None and r['ranked']:
            out.append(r)
    try:      # ばんえいの最終3レースと重賞も一緒に載せる（v2027-01-02a）
        out += [r for r in banei.collect(date8, now=now if today else None)[0] if r['ranked']]
    except Exception as e:
        logger.warning(f'ばんえいの取得に失敗: {e}')
    if not out:
        logger.info('ページにするレースなし。終了。')
        return
    out.sort(key=lambda r: r['time'])
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, 'latest.html'), 'w', encoding='utf-8') as f:
        f.write(build_html(out, date8, gone, made_at=now))
    with open(os.path.join(OUT_DIR, 'meta.json'), 'w', encoding='utf-8') as f:
        f.write(build_meta(out, date8, made_at=now))
    for r in out:
        print((banei.format_race if r.get('banei') else format_race)(r) + '\n' + '-' * 40)


def run(date8=None, force=False, no_post=False):
    now = datetime.datetime.now(JST)
    date8 = date8 or now.strftime('%Y%m%d')
    d = datetime.datetime.strptime(date8, '%Y%m%d')
    date_hf = d.strftime('%Y-%m-%d')
    today = date8 == now.strftime('%Y%m%d')

    lst = None
    # 高知ファイナル（夜・2026-12-21〜）: 南関東とは別の1通。ページ（nankan_out）は書き換えない
    if today or force:
        lst = race_list(date8)
        kf = kochi_final(lst)
        if kf and (force or KOCHI not in posted_races_get(date_hf)):
            st = _start(now, kf[1]) if today else None
            left = (st - now).total_seconds() / 60 if st is not None else None
            if force or (left is not None and KOCHI_WIN[0] <= left <= KOCHI_WIN[1]):
                _post_kochi(kf[0], d, date_hf, no_post)
    if not force and (now.hour < FIRST_HOUR or now.hour >= LATEST_HOUR):
        logger.info('投稿の時間帯（9:00〜21:00）ではないので終了。')
        return
    posted = set() if force else posted_races_get(date_hf)
    lst = race_list(date8) if lst is None else lst
    if not lst:
        logger.info('地方の開催なし（または取得できず）。終了。')
        return
    late = force or (now.hour, now.minute) >= EARLIEST

    # 全場の重賞: 16:30 より前は発走 GRADE_LEAD 分前以内のものを1レースずつ、16:30 以降はまだのものを全部
    gsel, ggone = [], []
    for rid, tm, gr in grade_ids(date8, lst):
        if f'g:{rid}' in posted:
            continue
        st = _start(now, tm) if today else None
        if st is not None and st - now < datetime.timedelta(minutes=3):
            continue
        if late or (st is not None and st - now <= datetime.timedelta(minutes=GRADE_LEAD)):
            gsel.append((rid, gr))
    graded = [x for x in (build_race(rid, gr) for rid, gr in gsel) if x is not None]

    races, gone = [], []
    if late and MARK not in posted:
        races, gone = collect(date8, now=now if today else None, lst=lst)
        # 早い時間の重賞（nankan.EARLY_GRADE）は重賞の方で出すので、ここでは重ねない
        done = {r['race_id'] for r in graded} | {k[2:] for k in posted if str(k).startswith('g:')}
        races = [r for r in races if r['race_id'] not in done]
    braces = []
    if late and BANEI not in posted:
        try:
            braces, bgone = banei.collect(date8, now=now if today else None, lst=lst)
            if any(r['ranked'] for r in braces):
                gone += bgone
            else:
                braces = []   # まだ発売前（オッズが全部0）。投稿済みにはしない
                logger.info('ばんえいのオッズがまだ出ていないので載せない。')
        except Exception as e:
            logger.warning(f'ばんえいの取得に失敗: {e}')
    if not races and not graded and not braces:
        logger.info('今回投稿するレースなし。終了。')
        return

    allr = sorted(races + graded + braces, key=lambda x: (x['time'], x['place']))
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, 'latest.html'), 'w', encoding='utf-8') as f:
        f.write(build_html(allr, date8, gone, made_at=now))
    with open(os.path.join(OUT_DIR, 'meta.json'), 'w', encoding='utf-8') as f:
        f.write(build_meta(allr, date8, made_at=now))
    logger.info(f'{OUT_DIR}/latest.html を書いた（{len(allr)}R）')

    wd = '月火水木金土日'[d.weekday()]
    blocks = []
    if races:
        head = f"🌙 **南関東 {d.month}/{d.day}({wd}) 最後の3レース**"
        if gone:
            head += f"　※発走済み: {'・'.join(gone)}"
        blocks += [head] + [format_race(r) for r in races]
    if braces:
        blocks += [f"🐴 **ばんえい {d.month}/{d.day}({wd}) {'最終3レースと重賞' if len(braces) > banei.N_LAST else '最終3レース'}**"] + [banei.format_race(r) for r in braces]
    if graded:
        blocks += [f"🏆 **地方の重賞 {d.month}/{d.day}({wd})**"] + [format_race(r) for r in graded]
    ai_any = any(r.get('ai') for r in races + graded)
    foot = (FOOTER_AI + ' ' if ai_any else '') + (FOOTER if races and not ai_any else '') + (f' {FOOTER_OTHER}' if any(not r['nankan'] for r in graded) else '') + \
        (f' {FOOTER_JPN}' if any(r.get('jpn') for r in races + graded) else '') + \
        (f' {banei.FOOTER_AI if any(r.get("ai") for r in braces) else banei.FOOTER}' if braces else '')
    blocks.append(f'-# {foot.strip()}')
    msgs = _chunks(blocks)
    for m in msgs:
        print(m)
        print('-' * 40)
    if no_post:
        return
    if not WEBHOOK:
        logger.error('DISCORD_WEBHOOK_URL が未設定です。')
        sys.exit(1)
    ok = all([_post(m) for m in msgs])
    if not ok:
        sys.exit(1)
    if races:
        posted_races_mark(MARK, date_hf)
    if braces:
        posted_races_mark(BANEI, date_hf)
    for r in graded:
        posted_races_mark(f"g:{r['race_id']}", date_hf)
    local_log.save(allr)          # 本番の成績を後で測るための記録（画面には出さない）


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--date')
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--no-post', action='store_true')
    ap.add_argument('--full', help='場コード（大井=44）。その場の全レースと全国の重賞のページだけを作る（投稿しない）')
    a = ap.parse_args()
    if a.full:
        full_page(a.full, a.date)
        sys.exit(0)
    run(a.date, a.force, a.no_post)
