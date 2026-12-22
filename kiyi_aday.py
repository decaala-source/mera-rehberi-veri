"""Tek seferlik: OSM GeoJSON çıktılarından kıyı mera adaylarını süzer (kiyi-aday.json).
Girdi: out/coast, admin, protected, features (.geojsonseq). Kıyı çizgisinde kara solda, deniz sağda (OSM kuralı)."""
import json
import math
import sys

from shapely.geometry import shape, Point, LineString
from shapely.strtree import STRtree

D = sys.argv[1] if len(sys.argv) > 1 else 'out'


def read(name):
    with open(f'{D}/{name}.geojsonseq', encoding='utf-8') as f:
        for line in f:
            line = line.strip().lstrip('\x1e')
            if line:
                yield json.loads(line)


def m_per_deg(lat):
    return 111320 * math.cos(math.radians(lat)), 110540


# Kıyı çizgisi: segmentlere böl
segs = []
for ft in read('coast'):
    g = ft['geometry']
    if g['type'] != 'LineString':
        continue
    c = g['coordinates']
    for i in range(len(c) - 1):
        segs.append((c[i], c[i + 1]))
seg_geoms = [LineString(s) for s in segs]
coast_tree = STRtree(seg_geoms)
print('kıyı segmenti', len(segs), flush=True)


def coast_info(lon, lat):
    """(metre uzaklık, denize bakan yön derece, kıyıdaki en yakın nokta)"""
    i = coast_tree.nearest(Point(lon, lat))
    (x1, y1), (x2, y2) = segs[i]
    mx, my = m_per_deg(lat)
    ax, ay = (x1 - lon) * mx, (y1 - lat) * my
    bx, by = (x2 - lon) * mx, (y2 - lat) * my
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    t = 0 if L2 == 0 else max(0, min(1, -(ax * dx + ay * dy) / L2))
    px, py = ax + t * dx, ay + t * dy
    dist = math.hypot(px, py)
    bearing = math.degrees(math.atan2(dx, dy)) % 360  # segment yönü (kuzeyden saat yönü)
    facing = (bearing + 90) % 360  # sağ taraf deniz
    return dist, round(facing), (lon + px / mx, lat + py / my)


def polys(name, pred):
    out = []
    for ft in read(name):
        p = ft['properties']
        if not pred(p):
            continue
        try:
            g = shape(ft['geometry'])
        except Exception:
            continue
        if g.is_empty:
            continue
        out.append((g, p))
    return out


admin = polys('admin', lambda p: p.get('boundary') == 'administrative' and p.get('admin_level') in ('4', '6'))
il_polys = [(g, p) for g, p in admin if p['admin_level'] == '4']
ilce_polys = [(g, p) for g, p in admin if p['admin_level'] == '6']
il_tree = STRtree([g for g, _ in il_polys])
ilce_tree = STRtree([g for g, _ in ilce_polys])
prot = polys('protected', lambda p: True)
prot_tree = STRtree([g for g, _ in prot])
isl = polys('island', lambda p: True)
isl_tree = STRtree([g for g, _ in isl])


def island_of(pt):
    best = None
    for i in isl_tree.query(pt.buffer(0.0015), predicate='intersects'):
        g, p = isl[i]
        mx, my = m_per_deg(pt.y)
        a = g.area * mx * my / 1e6
        if best is None or a < best['km2']:
            best = {'n': p.get('name', ''), 'km2': round(a, 3)}
    return best


print('ada', len(isl))
print('il', len(il_polys), 'ilçe', len(ilce_polys), 'koruma/askeri', len(prot), flush=True)


def inside(tree, items, pt, max_deg=0.05):
    for i in tree.query(pt, predicate='within'):
        return items[i][1]
    # Kıyı çizgisinde biten sınırlar: denizdeki nokta için en yakın alan (~5 km'ye kadar)
    i = tree.nearest(pt)
    if i is not None and items[i][0].distance(pt) <= max_deg:
        return items[i][1]
    return None


def prot_of(pt):
    out = []
    for i in prot_tree.query(pt, predicate='within'):
        p = prot[i][1]
        kind = 'askeri' if (p.get('landuse') == 'military' or p.get('military')) else 'koruma'
        out.append({'k': kind, 'n': p.get('name', ''), 'cls': p.get('protect_class', ''), 'bt': p.get('boundary', p.get('leisure', ''))})
    return out


KEEP = ['name', 'name:tr', 'man_made', 'leisure', 'harbour', 'seamark:type', 'seamark:harbour:category', 'landuse', 'natural',
        'amenity', 'place', 'access', 'surface', 'fishing', 'military', 'operator', 'industrial', 'harbour:category']


def kind_of(p):
    mm, le, na = p.get('man_made'), p.get('leisure'), p.get('natural')
    if mm in ('pier',):
        return 'iskele'
    if mm in ('breakwater', 'groyne'):
        return 'mendirek'
    if mm == 'lighthouse':
        return 'fener'
    if le == 'marina':
        return 'marina'
    if le == 'fishing':
        return 'olta'
    if le == 'slipway':
        return 'kizak'
    if p.get('harbour') or p.get('seamark:type') == 'harbour' or p.get('landuse') == 'harbour':
        return 'liman'
    if p.get('amenity') == 'ferry_terminal':
        return 'feribot'
    if na in ('cape', 'peninsula', 'spit'):
        return 'burun'
    if na == 'bay':
        return 'koy'
    if na == 'beach':
        return 'plaj'
    if p.get('place'):
        return 'yer'
    return None


cands, places = [], []
for ft in read('features'):
    p = ft['properties']
    k = kind_of(p)
    if not k:
        continue
    try:
        g = shape(ft['geometry'])
    except Exception:
        continue
    if g.is_empty:
        continue
    if k == 'yer':
        pt = g if g.geom_type == 'Point' else g.representative_point()
        if p.get('place') not in ('city', 'town', 'village', 'hamlet', 'suburb', 'neighbourhood', 'quarter', 'locality', 'island', 'islet', 'isolated_dwelling'):
            continue
        d, fc, _ = coast_info(pt.x, pt.y)
        if d <= 3000 and p.get('name'):
            il = inside(il_tree, il_polys, pt)
            ilce = inside(ilce_tree, ilce_polys, pt)
            _, cf, cp = coast_info(pt.x, pt.y)
            q = Point(cp)
            places.append({'n': p['name'], 'pl': p['place'], 'lat': round(pt.y, 5), 'lng': round(pt.x, 5), 'd': round(d), 'il': (il or {}).get('name', ''),
                           'ilce': (ilce or {}).get('name', ''), 'clat': round(cp[1], 5), 'clng': round(cp[0], 5), 'f': cf,
                           'prot': prot_of(q), 'ada': island_of(q), 'id': ft.get('id', '')})
        continue
    # Temsil noktası
    if g.geom_type == 'Point':
        pt = g
    elif k in ('iskele', 'mendirek') and g.geom_type in ('LineString', 'MultiLineString', 'Polygon', 'MultiPolygon'):
        # Denize en çok giren uç: kıyıdan en uzak köşe
        coords = []
        geoms = getattr(g, 'geoms', [g])
        for gg in geoms:
            coords += list(gg.exterior.coords) if gg.geom_type == 'Polygon' else list(gg.coords)
        best = max(coords, key=lambda c: coast_info(c[0], c[1])[0])
        pt = Point(best)
    else:
        pt = g.representative_point()
    d, fc, near = coast_info(pt.x, pt.y)
    size = 0
    if g.geom_type != 'Point':
        mx, my = m_per_deg(pt.y)
        b = g.bounds
        size = round(max((b[2] - b[0]) * mx, (b[3] - b[1]) * my))
    limit = 2500 if k == 'koy' else 600
    if d > limit:
        continue
    # Koy ve plaj: noktayı kıyıya oturt
    lon, lat = (near if k in ('koy', 'plaj', 'yer') and d > 30 else (pt.x, pt.y))
    q = Point(lon, lat)
    il = inside(il_tree, il_polys, q) or inside(il_tree, il_polys, pt)
    ilce = inside(ilce_tree, ilce_polys, q) or inside(ilce_tree, ilce_polys, pt)
    cands.append({
        'k': k, 'id': ft.get('id') or p.get('@id', ''), 'lat': round(lat, 5), 'lng': round(lon, 5), 'd': round(d), 'f': fc, 'sz': size,
        'il': (il or {}).get('name', ''), 'ilce': (ilce or {}).get('name', ''), 'prot': prot_of(q), 'ada': island_of(q),
        't': {key: p[key] for key in KEEP if key in p},
    })
print('aday', len(cands), 'yerleşim', len(places), flush=True)
json.dump({'cands': cands, 'places': places}, open('kiyi-aday.json', 'w', encoding='utf-8'), ensure_ascii=False, separators=(',', ':'))
