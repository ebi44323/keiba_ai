"""南関東 夕方投稿（10〜12R）→ Discord。

JRA の朝刊とは別の投稿。南関東の開催がある日だけ、10〜12R の単勝オッズとタグを1回投稿する。
- 起動: auto_predict.yml の最後の回（16:45 JST・外部クロック）と auto_nankan.yml（手動・保険の cron）。
- 16:30 より前・21:00 以降は何もしない（--force で無視）。投稿済みなら何もしない（posted_races.json の 'nankan'）。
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

from src.nankan import collect, format_race, FOOTER
from src.nankan_html import build_html, build_meta
from src.discord_utils import posted_races_get, posted_races_mark

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger('nankan')

JST = datetime.timezone(datetime.timedelta(hours=9))
WEBHOOK = os.environ.get('DISCORD_WEBHOOK_URL', '').strip()
MARK = 'nankan'
EARLIEST = (16, 30)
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


def run(date8=None, force=False, no_post=False):
    now = datetime.datetime.now(JST)
    date8 = date8 or now.strftime('%Y%m%d')
    d = datetime.datetime.strptime(date8, '%Y%m%d')
    date_hf = d.strftime('%Y-%m-%d')
    today = date8 == now.strftime('%Y%m%d')

    if not force:
        if (now.hour, now.minute) < EARLIEST or now.hour >= LATEST_HOUR:
            logger.info('投稿の時間帯（16:30〜21:00）ではないので終了。')
            return
        if MARK in posted_races_get(date_hf):
            logger.info('南関東は投稿済み。終了。')
            return

    races, gone = collect(date8, now=now if today else None)
    if not races and not gone:
        logger.info('南関東の開催なし（または取得できず）。終了。')
        return

    if races:
        os.makedirs(OUT_DIR, exist_ok=True)
        with open(os.path.join(OUT_DIR, 'latest.html'), 'w', encoding='utf-8') as f:
            f.write(build_html(races, date8, gone, made_at=now))
        with open(os.path.join(OUT_DIR, 'meta.json'), 'w', encoding='utf-8') as f:
            f.write(build_meta(races, date8, made_at=now))
        logger.info(f'{OUT_DIR}/latest.html を書いた（{len(races)}R）')

    wd = '月火水木金土日'[d.weekday()]
    head = f"🌙 **南関東 {d.month}/{d.day}({wd}) 10〜12R**"
    if gone:
        head += f"　※発走済み: {'・'.join(gone)}"
    blocks = [head] + [format_race(r) for r in races] + [f'-# {FOOTER}']
    msgs = _chunks(blocks)
    for m in msgs:
        print(m)
        print('-' * 40)
    if no_post:
        return
    if not WEBHOOK:
        logger.error('DISCORD_WEBHOOK_URL が未設定です。')
        sys.exit(1)
    if not races:
        logger.info('対象レースはすべて発走済み。投稿しない。')
        return
    ok = all([_post(m) for m in msgs])
    if ok:
        posted_races_mark(MARK, date_hf)
    else:
        sys.exit(1)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--date')
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--no-post', action='store_true')
    a = ap.parse_args()
    run(a.date, a.force, a.no_post)
