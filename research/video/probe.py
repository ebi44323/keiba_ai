"""下調べ: Gemini のキーが使えるか・JRA 公式チャンネルの新着が取れるか（キーの中身は出さない）。"""
import os
import re

import requests

UA = {'User-Agent': 'Mozilla/5.0', 'Accept-Language': 'ja'}
key = os.environ.get('GEMINI_API_KEY', '')
print('GEMINI_API_KEY', 'あり' if key else '無し')
if key:
    r = requests.get('https://generativelanguage.googleapis.com/v1beta/models?pageSize=200', headers={'x-goog-api-key': key}, timeout=20)
    print('models', r.status_code, [m['name'][7:] for m in r.json().get('models', []) if 'flash' in m['name'] or 'pro' in m['name']][:30])
for h in ('jraofficial', 'JRAofficial', 'jra'):
    r = requests.get(f'https://www.youtube.com/@{h}', headers=UA, timeout=20)
    m = re.search(r'channel_id=(UC[\w-]{22})', r.text) or re.search(r'"externalId":"(UC[\w-]{22})"', r.text)
    t = re.search(r'<title>(.*?)</title>', r.text)
    print(h, r.status_code, len(r.text), t and t.group(1), m and m.group(1))
    if m:
        f = requests.get(f'https://www.youtube.com/feeds/videos.xml?channel_id={m.group(1)}', headers=UA, timeout=20)
        for v, tt, p in re.findall(r'<yt:videoId>(.*?)</yt:videoId>.*?<title>(.*?)</title>.*?<published>(.*?)</published>', f.text, re.S):
            print('  ', v, p[:16], tt)
