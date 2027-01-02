"""地方の重賞を1レースずつ詳しく見る（手動・投稿しない）。

  python nankan_detail.py 202642122311 202648122310

投稿に使う AI のほかに、使えるほかの AI（南関東 v2・地方全場 v1・交流重賞）の勝率も横に並べ、
力・時計・1角の位置の予想・騎手と厩舎の調子を出す。見くらべ用で、投稿の勝率・印は変えない。
Actions では auto_nankan.yml の入力 detail にレースID を入れる（結果は実行ページの Summary）。
"""
import sys
import importlib

from src import nankan as N


def views(info: dict, phtml: str, rid: str) -> dict:
    """{AIの名前: {馬番: {'w','t',...}}}。使えなかった AI は入らない。"""
    out = {}
    hs = [dict(h, レース名=info.get('name', '')) for h in info['horses']]
    for name, mod in (('南関v2', 'nankan_power'), ('全場', 'chihou_power')):
        if mod == 'nankan_power' and not info['nankan']:
            continue
        try:
            p = importlib.import_module('src.' + mod).predict(hs, phtml, rid)
        except Exception as e:
            print(f'{rid}: {name} は使えません（{type(e).__name__}: {e}）')
            p = {}
        if p:
            out[name] = p
    if info.get('jpn'):
        from src.kouryu_ai import predict
        p = predict(phtml, rid)
        if p:
            out['交流'] = {k: {'w': w, 't': t} for k, (w, t) in p.items()}
    return out


def table(rid: str) -> str:
    info = N.build_race(rid)
    if info is None:
        return f'{rid}: 取れませんでした'
    phtml = N._get(f'{N._BASE}/race/shutuba_past.html?race_id={rid}')
    v = views(info, phtml, rid)
    base = v.get('南関v2') or v.get('全場') or {}
    zone = {f['no']: f'{f["z"]} {f["e"]:.2f}' for f in info.get('formation', [])}
    head = ['馬番', '馬名', '騎手', '斤量', '単勝', '市場', '投稿AI', '3着内'] + list(v) + ['レーティング', '力', '中央の力', '時計', '1角予想', '隊列', '騎手調子', '厩舎調子', 'タグ']
    ov = {h['馬番']: 1 / h['オッズ'] for h in info['ranked'] if h.get('オッズ')}
    s = sum(ov.values()) or 1
    pc = lambda x: '' if x is None else f'{x * 100:.1f}'                          # noqa: E731
    rows = []
    for h in info['ranked']:
        b = h['馬番']
        d = base.get(b, {})
        ai = h.get('AI') or (None, None)
        rows.append([b, h['馬名'], h.get('騎手', ''), h.get('斤量', ''), h.get('オッズ', ''), pc(ov[b] / s if b in ov else None), pc(ai[0]), pc(ai[1])]
                    + [pc(p.get(b, {}).get('w')) for p in v.values()]
                    + [h.get('レーティング') or '', d.get('rt', ''), d.get('jr', ''), d.get('tf', ''), d.get('pp', ''), zone.get(b, ''), d.get('jf', ''), d.get('sf', ''), ' '.join(h.get('tags') or [])])
    f = lambda r: '| ' + ' | '.join('' if x is None else str(x) for x in r) + ' |'  # noqa: E731
    return '\n'.join([f'### {info["place"]}{info["R"]}R {info.get("name", "")} {info.get("course", "")} {info.get("time", "")}' + (f'（前走のレース後コメント {info.get("コメント頭数", 0)}頭分）' if info.get('kochi') else ''), '',
                      f(head), f(['---'] * len(head))] + [f(r) for r in rows] + [''])


if __name__ == '__main__':
    for x in sys.argv[1:]:
        print(table(x))
