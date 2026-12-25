"""Marmara ve Boğazlar: kayalık ve taş dolgu kıyıların önüne taban tahmini şeridi. Kaynak OpenStreetMap (ODbL).

Uydu, Marmara ve Boğaz'ın bulanık suyunda dibi göremiyor. Kıyının kendisi ise OSM'de biliniyor:
  - kaya: uçurum (natural=cliff), çıplak kaya / kaya / resif (bare_rock, rock, reef) kıyı çizgisine 40 m'den yakınsa
  - dolgu: rıhtım, kıyı duvarı, set (man_made=quay/embankment, barrier=wall/retaining_wall/sea_wall), mendirek ve mahmuz
           (breakwater, groyne). Bunların önü genelde taş dolgu (anroşman).
  - kıyı çizgisine 30 m'den yakın yol ya da yürüyüş yolu (sahil yolu, kordon): önü kıyı duvarı ve taş dolgu sayılır
Kıyı çizgisinin (OSM'de deniz sağda kalır) ilgili parçasının deniz tarafına şerit çizilir: kaya 120 m, dolgu 50 m.
Kıyı çizgisinden ayrı duran mendireklerin iki yanına 25 m. Kumsal/plaj önündeki parçalar boyanmaz.
Bunlar TAHMİN: haritada taralı çizilir.

Çıktı (kiyi_onu/):
  {z}/{x}/{y}.png   z12-15, şeffaf zemin, taralı şerit
  durum.json        uzunluklar (km) ve karo sayısı
  onizleme/*.png    kontrol görüntüleri

GitHub Actions'ta çalışır (kiyi-onu.yml). Elde OSM dosyası varsa: python kiyi_onu.py dosya.osm.pbf
"""
import json
import math
import os
import subprocess
import sys
import urllib.request

from PIL import Image, ImageDraw
from shapely.geometry import LineString, Polygon, box, shape
from shapely.ops import unary_union
from shapely.strtree import STRtree

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'kiyi_onu')
WORK = os.path.join(HERE, 'kiyi-onu-is')
PBF_URL = 'https://download.geofabrik.de/europe/turkey-latest.osm.pbf'
USER_AGENT = 'mera-rehberi-veri (https://github.com/decaala-source/mera-rehberi-veri)'
BBOX = (25.9, 39.9, 30.4, 41.45)          # Marmara, İstanbul ve Çanakkale boğazları
FILTERS = ['w/natural=coastline', 'nwr/natural=cliff,bare_rock,rock,reef,beach,shingle',
           'w/man_made=breakwater,groyne,quay,embankment,pier', 'w/barrier=retaining_wall,sea_wall',
           'w/highway=motorway,trunk,primary,secondary,tertiary,unclassified,residential,service,pedestrian,footway,path,cycleway']
ROADS = {'motorway', 'trunk', 'primary', 'secondary', 'tertiary', 'unclassified', 'residential', 'service', 'pedestrian',
         'footway', 'path', 'cycleway'}
WIDTH = {'kaya': 120.0, 'dolgu': 50.0}
NEAR = {'kaya': 40.0, 'dolgu': 25.0, 'plaj': 30.0, 'yol': 30.0}
COLOR = {'kaya': (122, 62, 29), 'dolgu': (55, 65, 78)}
ZOOMS = range(12, 16)
LAT0 = 40.8
KX = 111320.0 * math.cos(math.radians(LAT0))
KY = 110540.0


def to_m(lon, lat):
    return ((lon - 28.5) * KX, (lat - LAT0) * KY)


def to_ll(x, y):
    return (x / KX + 28.5, y / KY + LAT0)


def kind_of(tags):
    nat = tags.get('natural')
    if nat in ('cliff', 'bare_rock', 'rock', 'reef'):
        return 'kaya'
    if nat in ('beach', 'shingle'):
        return 'plaj'
    mm = tags.get('man_made')
    if mm in ('breakwater', 'groyne'):
        return 'mendirek'
    if mm in ('quay', 'embankment') or tags.get('barrier') in ('retaining_wall', 'sea_wall'):
        return 'dolgu'
    if tags.get('highway') in ROADS:
        return 'yol'        # kıyıya 30 m'den yakın sahil yolu / kordon: önü kıyı duvarı ve taş dolgu
    return None          # iskele (pier) ayaklı olabilir: taban göstergesi sayılmaz


def read(src):
    os.makedirs(WORK, exist_ok=True)
    ext = os.path.join(WORK, 'bolge.osm.pbf')
    filt = os.path.join(WORK, 'suzulmus.osm.pbf')
    seq = os.path.join(WORK, 'suzulmus.geojsonseq')
    subprocess.run(['osmium', 'extract', '-b', ','.join(map(str, BBOX)), src, '-o', ext, '--overwrite'], check=True)
    subprocess.run(['osmium', 'tags-filter', ext, *FILTERS, '-o', filt, '--overwrite'], check=True)
    subprocess.run(['osmium', 'export', filt, '-f', 'geojsonseq', '-o', seq, '--overwrite'], check=True)
    coast, feats = [], {'kaya': [], 'dolgu': [], 'plaj': [], 'mendirek': [], 'yol': []}
    with open(seq, encoding='utf8') as fh:
        for line in fh:
            line = line.strip().lstrip('\x1e')
            if not line:
                continue
            f = json.loads(line)
            tags = f.get('properties') or {}
            g = f.get('geometry')
            if not g:
                continue
            geom = shape(g)
            if geom.is_empty:
                continue
            gm = _proj(geom)
            if tags.get('natural') == 'coastline' and gm.geom_type == 'LineString':
                coast.append(gm)
                if kind_of(tags) is None:
                    continue
            k = kind_of(tags)
            if k:
                feats[k].append(gm.boundary if gm.geom_type in ('Polygon', 'MultiPolygon') else gm)
    return coast, feats


def _proj(geom):
    from shapely.ops import transform
    return transform(lambda x, y, z=None: to_m(x, y), geom)


def pieces(c, step=25.0):
    """Kıyı çizgisini en çok `step` m'lik parçalara böler (kumsal ile kayanın birleştiği yerde doğru ayrım için)."""
    for (x1, y1), (x2, y2) in zip(c, c[1:]):
        L = math.hypot(x2 - x1, y2 - y1)
        k = max(1, math.ceil(L / step))
        for i in range(k):
            yield ((x1 + (x2 - x1) * i / k, y1 + (y2 - y1) * i / k), (x1 + (x2 - x1) * (i + 1) / k, y1 + (y2 - y1) * (i + 1) / k))


def bands(coast, feats):
    trees = {k: (STRtree(v), v) for k, v in feats.items() if v}
    dolgu_src = feats['dolgu'] + feats['mendirek']
    trees['dolgu+'] = (STRtree(dolgu_src), dolgu_src) if dolgu_src else None
    polys = {'kaya': [], 'dolgu': []}
    length = {'kiyi': 0.0, 'kaya': 0.0, 'dolgu': 0.0, 'plaj': 0.0, 'yol': 0.0}

    def near(key, geom, d):
        t = trees.get(key)
        if not t:
            return False
        tree, items = t
        for i in tree.query(geom.buffer(d)):
            if items[i].distance(geom) <= d:
                return True
        return False

    for ln in coast:
        run, run_k = [], None

        def flush():
            if run_k and len(run) >= 2:
                polys[run_k].append(LineString(run).buffer(-WIDTH[run_k], single_sided=True, join_style=1))

        for (x1, y1), (x2, y2) in pieces(list(ln.coords)):
            L = math.hypot(x2 - x1, y2 - y1)
            if L < 1:
                continue
            length['kiyi'] += L
            seg = LineString([(x1, y1), (x2, y2)])
            if near('plaj', seg, NEAR['plaj']):
                length['plaj'] += L
                k = None
            elif near('dolgu+', seg, NEAR['dolgu']):
                k = 'dolgu'
            elif near('kaya', seg, NEAR['kaya']):
                k = 'kaya'
            elif near('yol', seg, NEAR['yol']):
                k = 'dolgu'
                length['yol'] += L
            else:
                k = None
            if k:
                length[k] += L
            if k != run_k:
                flush()
                run, run_k = ([(x1, y1)] if k else []), k
            if k:
                run.append((x2, y2))
        flush()
    # kıyı çizgisinden ayrı duran mendirekler (denizin içinde)
    coast_tree = STRtree(coast) if coast else None
    for m in feats['mendirek']:
        if coast_tree is not None and any(coast[i].distance(m) < 5 and coast[i].buffer(5).contains(m.centroid) for i in coast_tree.query(m)):
            continue
        polys['dolgu'].append(m.buffer(25, cap_style=2))
    out = {}
    for k, v in polys.items():
        u = unary_union([p.buffer(2) for p in v]).buffer(-2) if v else Polygon()
        out[k] = u
    out['kaya'] = out['kaya'].difference(out['dolgu'])
    return out, {k: round(v / 1000, 1) for k, v in length.items()}


def merc(lon, lat, z):
    n = 256 * 2 ** z
    return ((lon + 180) / 360 * n, (1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n)


def rings(geom):
    if geom.is_empty:
        return
    for p in getattr(geom, 'geoms', [geom]):
        if p.geom_type != 'Polygon':
            continue
        yield p.exterior.coords, [h.coords for h in p.interiors]


def draw(geoms, z, x0, y0, w, h):
    """geoms: {sınıf: metrik poligon}; (x0, y0) dünya pikseli sol üst. RGBA dizi döner."""
    img = Image.new('RGBA', (w, h), (0, 0, 0, 0))
    for k in ('dolgu', 'kaya'):
        g = geoms.get(k)
        if g is None or g.is_empty:
            continue
        mask = Image.new('L', (w, h), 0)
        d = ImageDraw.Draw(mask)
        for ext, holes in rings(g):
            pts = [merc(*to_ll(x, y), z) for x, y in ext]
            d.polygon([(px - x0, py - y0) for px, py in pts], fill=255)
            for hole in holes:
                d.polygon([(px - x0, py - y0) for px, py in (merc(*to_ll(x, y), z) for x, y in hole)], fill=0)
        r, gg, b = COLOR[k]
        stripe = Image.new('RGBA', (w, h), (r, gg, b, 70))
        sd = ImageDraw.Draw(stripe)
        step = 7
        off = (x0 + y0) % step
        for s in range(-h - step, w + step, step):
            sd.line([(s - off, h), (s - off + h, 0)], fill=(r, gg, b, 225), width=2)
        img.paste(stripe, (0, 0), mask)
    return img


def tiles(geoms, out):
    n_tiles = 0
    allg = unary_union([g for g in geoms.values() if not g.is_empty])
    if allg.is_empty:
        return 0
    for z in ZOOMS:
        # şeridi küçük kutulara bölüp dokunduğu karoları bul
        todo = set()
        for p in getattr(allg, 'geoms', [allg]):
            minx, miny, maxx, maxy = p.bounds
            lo0, la0 = to_ll(minx, miny)
            lo1, la1 = to_ll(maxx, maxy)
            ax, ay = merc(lo0, la1, z)
            bx, by = merc(lo1, la0, z)
            for tx in range(int(ax // 256), int(bx // 256) + 1):
                for ty in range(int(ay // 256), int(by // 256) + 1):
                    todo.add((tx, ty))
        for tx, ty in todo:
            n = 2 ** z
            lo0 = tx / n * 360 - 180
            lo1 = (tx + 1) / n * 360 - 180
            la1 = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * ty / n))))
            la0 = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * (ty + 1) / n))))
            tb = box(*to_m(lo0, la0), *to_m(lo1, la1))
            sub = {k: g.intersection(tb) for k, g in geoms.items()}
            if all(g.is_empty for g in sub.values()):
                continue
            img = draw(sub, z, tx * 256, ty * 256, 256, 256)
            os.makedirs(f'{out}/{z}/{tx}', exist_ok=True)
            img.save(f'{out}/{z}/{tx}/{ty}.png')
            n_tiles += 1
    return n_tiles


def preview(geoms, coast, out):
    os.makedirs(f'{out}/onizleme', exist_ok=True)
    regions = {'bogaz-kuzey': (29.02, 41.08, 29.16, 41.24), 'bogaz-guney': (28.96, 40.98, 29.08, 41.09),
               'adalar': (29.0, 40.84, 29.17, 40.9), 'tuzla': (29.22, 40.8, 29.36, 40.88),
               'canakkale': (26.3, 40.05, 26.45, 40.2)}
    z = 15
    for name, (w, s, e, n) in regions.items():
        ax, ay = merc(w, n, z)
        bx, by = merc(e, s, z)
        W, H = int(bx - ax), int(by - ay)
        if W * H > 30_000_000:
            z2 = 14
            ax, ay = merc(w, n, z2)
            bx, by = merc(e, s, z2)
            W, H = int(bx - ax), int(by - ay)
        else:
            z2 = z
        bg = Image.new('RGBA', (W, H), (214, 232, 245, 255))
        d = ImageDraw.Draw(bg)
        tb = box(*to_m(w, s), *to_m(e, n))
        for ln in coast:
            if ln.intersects(tb):
                d.line([(px - ax, py - ay) for px, py in (merc(*to_ll(x, y), z2) for x, y in ln.coords)], fill=(40, 40, 40, 255), width=2)
        sub = {k: g.intersection(tb) for k, g in geoms.items()}
        bg.alpha_composite(draw(sub, z2, int(ax), int(ay), W, H))
        bg.convert('RGB').save(f'{out}/onizleme/{name}.png')


def main():
    if len(sys.argv) > 1:
        src = sys.argv[1]
    else:
        os.makedirs(WORK, exist_ok=True)
        src = os.path.join(WORK, 'turkey.osm.pbf')
        if not os.path.exists(src):
            print(f'{PBF_URL} indiriliyor', flush=True)
            req = urllib.request.Request(PBF_URL, headers={'User-Agent': USER_AGENT})
            with urllib.request.urlopen(req, timeout=600) as r, open(src, 'wb') as fh:
                while True:
                    b = r.read(1 << 20)
                    if not b:
                        break
                    fh.write(b)
    coast, feats = read(src)
    print('kıyı çizgisi', len(coast), {k: len(v) for k, v in feats.items()}, flush=True)
    geoms, length = bands(coast, feats)
    print('uzunluk km', length, flush=True)
    os.makedirs(OUT, exist_ok=True)
    preview(geoms, coast, OUT)
    n = tiles(geoms, OUT)
    json.dump({'uzunluk_km': length, 'karo': n, 'genislik_m': WIDTH, 'kutu': BBOX,
               'kaynak': 'OpenStreetMap katkıcıları (ODbL), kıyı tipinden tahmin'},
              open(f'{OUT}/durum.json', 'w'), ensure_ascii=False, indent=1)
    print('bitti', n, 'karo', flush=True)


if __name__ == '__main__':
    main()
