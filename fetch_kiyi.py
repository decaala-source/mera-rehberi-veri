"""Türkiye deniz kıyısının tipi: kumsal, çakıllık, kayalık, mendirek. Kaynak OpenStreetMap (ODbL), Overpass API.

Ayda bir GitHub Actions'ta çalışır (kiyi.yml), sonucu depoya yazar:
  kiyi/<enlem>_<boylam>.json   1x1 derecelik kare (adı karenin güney-batı köşesi, ör. 41_29.json)
  kiyi/index.json              hangi kareler var, ne zaman üretildi, sınıf başına sayı

Kare dosyası: {"f": [{"k": "kaya", "g": [[enlem, boylam], ...]}, {"k": "kaya", "p": [enlem, boylam]}, ...]}
  k: kum | cakil | kaya | plaj (yüzeyi yazılmamış plaj) | mendirek
Yalnızca kıyı çizgisine yakın olanlar alınır (iç kesimdeki kaya ve uçurumlar değil).
Alınamayan karenin eski dosyası kalır; karelerin %30'undan fazlası alınamazsa hiçbir dosya yazılmaz.
"""
import json
import math
import os
import sys
import time
import urllib.parse
import urllib.request
from datetime import date

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'kiyi')

ENDPOINTS = [
    'https://maps.mail.ru/osm/tools/overpass/api/interpreter',
    'https://overpass.private.coffee/api/interpreter',
    'https://overpass-api.de/api/interpreter',  # GitHub makinelerine çoğu zaman 502 veriyor, en sona
]
USER_AGENT = 'mera-rehberi-veri (https://github.com/decaala-source/mera-rehberi-veri)'

# Türkiye kıyısını örten kutular (güney, batı, kuzey, doğu). Sorgu bunları örten 1x1 derecelik karelerle yapılır
# (büyük kutu sunucuda zaman aşımına uğruyor); kare adı çıktı dosyasıyla aynı.
BOXES = [
    (40.9, 27.9, 42.2, 32.0),   # Karadeniz batı
    (40.9, 32.0, 42.2, 36.5),   # Karadeniz orta
    (40.7, 36.5, 41.8, 41.7),   # Karadeniz doğu
    (40.0, 26.0, 41.3, 30.0),   # Marmara, Çanakkale
    (38.6, 25.6, 40.4, 27.4),   # Kuzey Ege
    (37.0, 26.2, 38.8, 28.0),   # Orta Ege
    (36.0, 27.2, 37.4, 30.0),   # Güney Ege, Muğla
    (35.8, 30.0, 37.0, 33.5),   # Antalya, Mersin batı
    (35.8, 33.5, 37.2, 36.5),   # Mersin, Adana, Hatay
]

SAND = {'sand', 'fine_sand', 'dirt', 'ground', 'earth', 'mud'}
GRAVEL = {'gravel', 'fine_gravel', 'pebblestone', 'pebbles', 'shingle', 'stones', 'stone', 'cobblestone'}
ROCK = {'rock', 'rocks', 'rocky', 'bare_rock'}


def classify(tags):
    """OSM etiketlerinden kıyı sınıfı; işimize yaramıyorsa None."""
    nat = tags.get('natural')
    if nat == 'beach':
        s = tags.get('surface', '').split(';')[0].strip()
        if s in SAND:
            return 'kum'
        if s in GRAVEL:
            return 'cakil'
        if s in ROCK:
            return 'kaya'
        return 'plaj'
    if nat in ('cliff', 'bare_rock', 'rock', 'stone', 'reef'):
        return 'kaya'
    if nat == 'shingle':
        return 'cakil'
    if tags.get('man_made') in ('breakwater', 'groyne'):
        return 'mendirek'
    return None


def query(box):
    s, w, n, e = box
    b = f'({s},{w},{n},{e})'
    return (
        f'[out:json][timeout:170];way["natural"="coastline"]{b}->.c;('
        f'nwr["natural"~"^(beach|shingle)$"](around.c:150);'
        f'way["natural"="cliff"](around.c:150);'
        f'nwr["natural"~"^(bare_rock|rock|stone|reef)$"](around.c:80);'
        f'way["man_made"~"^(breakwater|groyne)$"](around.c:100);'
        f');out tags geom qt;'
    )


def fetch(box, tries=2):
    body = urllib.parse.urlencode({'data': query(box)}).encode()
    last = None
    for attempt in range(tries):
        for ep in ENDPOINTS:
            try:
                req = urllib.request.Request(ep, data=body, headers={'User-Agent': USER_AGENT})
                with urllib.request.urlopen(req, timeout=200) as r:
                    data = json.load(r)
                if data.get('remark', '').lower().startswith('runtime error'):
                    raise RuntimeError(data['remark'][:200])
                return data.get('elements', [])
            except Exception as ex:  # noqa: BLE001
                last = f'{ep}: {ex}'
                print(f'  deneme {attempt + 1} başarısız: {last}', flush=True)
                time.sleep(10)
    raise RuntimeError(f'{box} alınamadı ({last})')


def simplify(pts, tol=0.00008):
    """Douglas-Peucker (derece cinsinden, ~8 m)."""
    if len(pts) < 3:
        return pts
    keep = [False] * len(pts)
    keep[0] = keep[-1] = True
    stack = [(0, len(pts) - 1)]
    while stack:
        a, b = stack.pop()
        (y1, x1), (y2, x2) = pts[a], pts[b]
        dx, dy = x2 - x1, y2 - y1
        L = math.hypot(dx, dy)
        best, idx = 0.0, -1
        for i in range(a + 1, b):
            y, x = pts[i]
            d = abs(dy * (x - x1) - dx * (y - y1)) / L if L else math.hypot(x - x1, y - y1)
            if d > best:
                best, idx = d, i
        if best > tol and idx > 0:
            keep[idx] = True
            stack += [(a, idx), (idx, b)]
    return [p for p, k in zip(pts, keep) if k]


def lines_of(el):
    """Elemanın çizgileri [[enlem, boylam], ...] ya da nokta."""
    if el['type'] == 'node':
        return None, [round(el['lat'], 5), round(el['lon'], 5)]
    if el['type'] == 'way' and el.get('geometry'):
        return [[[g['lat'], g['lon']] for g in el['geometry'] if g]], None
    if el['type'] == 'relation':
        out = []
        for m in el.get('members', []):
            if m.get('role', 'outer') in ('outer', '') and m.get('geometry'):
                out.append([[g['lat'], g['lon']] for g in m['geometry'] if g])
        return out, None
    return [], None


def build(elements):
    """Elemanlardan kare dosyaları: {'41_29': [özellik, ...]} ve sınıf sayıları."""
    tiles, counts, seen = {}, {}, set()
    for el in elements:
        key = (el['type'], el['id'])
        if key in seen:
            continue
        seen.add(key)
        k = classify(el.get('tags', {}))
        if not k:
            continue
        lines, point = lines_of(el)
        feats = []
        if point:
            feats.append({'k': k, 'p': point})
        for ln in lines or []:
            ln = [[round(a, 5), round(b, 5)] for a, b in simplify(ln)]
            if len(ln) >= 2:
                feats.append({'k': k, 'g': ln})
        for f in feats:
            lat, lng = f['p'] if 'p' in f else f['g'][0]
            t = f'{math.floor(lat)}_{math.floor(lng)}'
            tiles.setdefault(t, []).append(f)
        if feats:
            counts[k] = counts.get(k, 0) + 1
    return tiles, counts


def cells():
    """Kutuları örten 1x1 derecelik kareler: {'41_29': (41, 29, 42, 30), ...}"""
    out = {}
    for s, w, n, e in BOXES:
        for la in range(math.floor(s), math.ceil(n)):
            for lo in range(math.floor(w), math.ceil(e)):
                out[f'{la}_{lo}'] = (la, lo, la + 1, lo + 1)
    return out


def main():
    todo = cells()
    elements, failed = [], []
    for name, box in sorted(todo.items()):
        print(f'{name} alınıyor', flush=True)
        try:
            els = fetch(box)
        except RuntimeError as ex:
            print(f'  ATLANDI: {ex}', flush=True)
            failed.append(name)
            continue
        print(f'  {len(els)} öğe', flush=True)
        elements += els
        time.sleep(5)
    if len(failed) > len(todo) * 0.3:
        sys.exit(f'{len(failed)}/{len(todo)} kare alınamadı ({failed}); eski veri korunuyor.')
    tiles, counts = build(elements)
    if sum(counts.values()) < 500:
        sys.exit(f'Çok az kıyı öğesi ({counts}); eski veri korunuyor.')
    os.makedirs(OUT, exist_ok=True)
    kept = []
    for f in os.listdir(OUT):
        t = f[:-5]
        if f.endswith('.json') and t != 'index':
            if t in failed:
                kept.append(t)  # bu kare alınamadı: eski dosya kalsın
            else:
                os.remove(os.path.join(OUT, f))
    for t, feats in tiles.items():
        if t in kept:
            continue
        with open(os.path.join(OUT, f'{t}.json'), 'w', encoding='utf-8') as f:
            json.dump({'f': feats}, f, ensure_ascii=False, separators=(',', ':'))
    names = sorted(set(tiles) | set(kept))
    index = {'tarih': date.today().isoformat(), 'kareler': names, 'sayi': counts, 'alinamayan': failed,
             'kaynak': '© OpenStreetMap katkıcıları (ODbL)'}
    with open(os.path.join(OUT, 'index.json'), 'w', encoding='utf-8') as f:
        json.dump(index, f, ensure_ascii=False, indent=1)
    print(f'{len(names)} kare yazıldı, sayılar: {counts}, alınamayan: {failed}')


if __name__ == '__main__':
    main()
