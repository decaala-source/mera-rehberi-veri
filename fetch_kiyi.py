"""Türkiye deniz kıyısının tipi: kumsal, çakıllık, kayalık, mendirek. Kaynak OpenStreetMap (ODbL).

Ayda bir GitHub Actions'ta çalışır (kiyi.yml), sonucu depoya yazar:
  kiyi/<enlem>_<boylam>.json   1x1 derecelik kare (adı karenin güney-batı köşesi, ör. 41_29.json)
  kiyi/index.json              hangi kareler var, ne zaman üretildi, sınıf başına sayı

Kare dosyası: {"f": [{"k": "kaya", "g": [[enlem, boylam], ...]}, {"k": "kaya", "p": [enlem, boylam]}, ...]}
  k: kum | cakil | kaya | plaj (yüzeyi yazılmamış plaj) | mendirek
Yalnızca deniz kıyı çizgisine yakın olanlar alınır (iç kesimdeki kaya ve uçurumlar, göl kıyısı değil).

Yöntem: Geofabrik'in Türkiye OSM dosyası indirilir (günlük güncel), osmium ile gereken etiketler süzülür,
kıyıya yakınlık Python'da hesaplanır. (Overpass sunucuları bu büyüklükte sorguda zaman aşımına uğruyordu.)
Bir şey ters giderse hiçbir dosya yazılmaz, depodaki eski veri kalır.
Elde bir OSM dosyası varsa: python fetch_kiyi.py dosya.osm.pbf
"""
import json
import math
import os
import subprocess
import sys
import urllib.request
from datetime import date

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'kiyi')
WORK = os.path.join(HERE, 'kiyi-is')
PBF_URL = 'https://download.geofabrik.de/europe/turkey-latest.osm.pbf'
USER_AGENT = 'mera-rehberi-veri (https://github.com/decaala-source/mera-rehberi-veri)'

FILTERS = ['nwr/natural=beach,shingle,cliff,bare_rock,rock,stone,reef', 'w/man_made=breakwater,groyne', 'w/natural=coastline']
# Kıyı çizgisine en çok bu kadar metre (kaya noktaları daha sıkı)
NEAR_M = {'line': 150, 'point': 80}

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


class Coast:
    """Kıyı çizgisi noktaları için kaba ızgara; bir nokta kıyıya X metreden yakın mı."""
    CELL = 0.01  # derece (~1 km)

    def __init__(self, lines):
        self.grid = {}
        for ln in lines:
            for (la1, lo1), (la2, lo2) in zip(ln, ln[1:]):
                # Uzun parçaları ~40 m'de bir noktayla doldur
                n = max(1, int(math.hypot((la2 - la1) * 111000, (lo2 - lo1) * 85000) / 40))
                for i in range(n + 1):
                    la, lo = la1 + (la2 - la1) * i / n, lo1 + (lo2 - lo1) * i / n
                    self.grid.setdefault((int(la // self.CELL), int(lo // self.CELL)), []).append((la, lo))

    def near(self, la, lo, m):
        kx = 111320 * math.cos(math.radians(la))
        ci, cj = int(la // self.CELL), int(lo // self.CELL)
        for i in (ci - 1, ci, ci + 1):
            for j in (cj - 1, cj, cj + 1):
                for pla, plo in self.grid.get((i, j), ()):
                    if math.hypot((pla - la) * 110540, (plo - lo) * kx) <= m:
                        return True
        return False


def rings(geom):
    """GeoJSON geometrisinden [[enlem, boylam], ...] çizgileri (çokgende dış halka)."""
    t, c = geom['type'], geom['coordinates']

    def flip(seq):
        return [[y, x] for x, y in seq]
    if t == 'LineString':
        return [flip(c)]
    if t == 'Polygon':
        return [flip(c[0])]
    if t == 'MultiPolygon':
        return [flip(p[0]) for p in c]
    if t == 'MultiLineString':
        return [flip(x) for x in c]
    return []


def to_elements(features, coast):
    """GeoJSON özelliklerini, kıyıya yakınsa, build() biçimine çevirir."""
    out = []
    for f in features:
        props, geom = f.get('properties') or {}, f.get('geometry')
        if not geom or props.get('natural') == 'coastline':
            continue
        oid = f"{props.get('@type', '?')}{props.get('@id', len(out))}"
        tags = {k: v for k, v in props.items() if not k.startswith('@')}
        if geom['type'] == 'Point':
            lo, la = geom['coordinates']
            if coast.near(la, lo, NEAR_M['point']):
                out.append({'type': 'node', 'id': oid, 'lat': la, 'lon': lo, 'tags': tags})
            continue
        lines = rings(geom)
        sample = [p for ln in lines for p in ln[:: max(1, len(ln) // 30)] + ln[-1:]]
        if any(coast.near(la, lo, NEAR_M['line']) for la, lo in sample):
            out.append({'type': 'relation', 'id': oid, 'tags': tags,
                        'members': [{'role': 'outer', 'geometry': [{'lat': a, 'lon': b} for a, b in ln]} for ln in lines]})
    return out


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


def read_osm(src):
    """OSM dosyasını (pbf ya da xml) osmium ile süzüp GeoJSON özellikleri olarak okur."""
    os.makedirs(WORK, exist_ok=True)
    filt, seq = os.path.join(WORK, 'kiyi.osm.pbf'), os.path.join(WORK, 'kiyi.geojsonseq')
    subprocess.run(['osmium', 'tags-filter', src, *FILTERS, '-o', filt, '--overwrite'], check=True)
    subprocess.run(['osmium', 'export', filt, '-f', 'geojsonseq', '-a', 'type,id', '-o', seq, '--overwrite'], check=True)
    feats = []
    with open(seq, encoding='utf-8') as f:
        for line in f:
            line = line.strip().lstrip('\x1e')
            if line:
                feats.append(json.loads(line))
    return feats


def process(features):
    """Süzülmüş özelliklerden kareler ve sayılar."""
    coast = Coast([ln for f in features if (f.get('properties') or {}).get('natural') == 'coastline' and f.get('geometry')
                   for ln in rings(f['geometry'])])
    return build(to_elements(features, coast))


def write(tiles, counts):
    os.makedirs(OUT, exist_ok=True)
    for f in os.listdir(OUT):
        if f.endswith('.json'):
            os.remove(os.path.join(OUT, f))
    for t, feats in tiles.items():
        with open(os.path.join(OUT, f'{t}.json'), 'w', encoding='utf-8') as f:
            json.dump({'f': feats}, f, ensure_ascii=False, separators=(',', ':'))
    index = {'tarih': date.today().isoformat(), 'kareler': sorted(tiles), 'sayi': counts,
             'kaynak': '© OpenStreetMap katkıcıları (ODbL)'}
    with open(os.path.join(OUT, 'index.json'), 'w', encoding='utf-8') as f:
        json.dump(index, f, ensure_ascii=False, indent=1)


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else None
    if not src:
        os.makedirs(WORK, exist_ok=True)
        src = os.path.join(WORK, 'turkey.osm.pbf')
        print(f'{PBF_URL} indiriliyor', flush=True)
        req = urllib.request.Request(PBF_URL, headers={'User-Agent': USER_AGENT})
        with urllib.request.urlopen(req, timeout=600) as r, open(src, 'wb') as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
        print(f'  {os.path.getsize(src) // (1 << 20)} MB', flush=True)
    feats = read_osm(src)
    print(f'{len(feats)} süzülmüş öğe', flush=True)
    tiles, counts = process(feats)
    if sum(counts.values()) < 500:
        sys.exit(f'Çok az kıyı öğesi ({counts}); eski veri korunuyor.')
    write(tiles, counts)
    print(f'{len(tiles)} kare yazıldı, sayılar: {counts}')


if __name__ == '__main__':
    main()
