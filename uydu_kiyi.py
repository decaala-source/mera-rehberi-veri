"""
Bütün Türkiye kıyısını uydu taban taraması için 4 km'lik karelere böler.

Kıyı çizgisi: Natural Earth 10 m ülke sınırı (kamu malı); Türkiye sınırından komşu ülkelere değen kara sınırı çıkarılır.
Her ~1 km'de bir nokta alınır, ~3,8 km'lik ızgaranın en yakın düğümüne yuvarlanır; her düğüm bir sahte mera olur
(kimlik `k-<n>`, deniz en yakın gerçek meradan). uydu_dip.py bu listeyle de çalışır, uydu_karo.py kareleri yalnızca haritaya çizer.

Çalıştırma: python uydu_kiyi.py ne_10m_admin_0_countries.geojson meras.json kiyi-kareler.json
  (geojson: github.com/nvkelso/natural-earth-vector, geojson/ klasörü; pip install shapely)
"""
import json
import math
import sys

from shapely.geometry import shape
from shapely.ops import unary_union

SEAS = ('karadeniz', 'marmara', 'bogaz', 'ege', 'akdeniz')
STEP = 0.034        # ızgara aralığı, derece enlem (~3,8 km); uydu_dip penceresi 4 km
SAMPLE = 0.009      # kıyı boyunca örnek aralığı (~1 km)


def main():
    fc = json.load(open(sys.argv[1]))
    geo = {f['properties']['ADM0_A3']: shape(f['geometry']) for f in fc['features']}
    tr = geo['TUR']
    neighbors = unary_union([g for k, g in geo.items() if k != 'TUR' and g.distance(tr) < 0.05])
    coast = tr.boundary.difference(neighbors.buffer(0.02))
    nodes = set()
    for g in getattr(coast, 'geoms', [coast]):
        n = int(g.length / SAMPLE) + 1
        for i in range(n + 1):
            p = g.interpolate(i / n, normalized=True)
            dlon = STEP / math.cos(math.radians(p.y))
            nodes.add((round(p.y / STEP), round(p.x / dlon)))
    meras = [m for m in json.load(open(sys.argv[2])) if m['sea'] in SEAS]
    out = []
    for i, (iy, ix) in enumerate(sorted(nodes)):
        lat = iy * STEP
        lng = ix * STEP / math.cos(math.radians(lat))
        near = min(meras, key=lambda m: (m['lat'] - lat) ** 2 + ((m['lng'] - lng) * math.cos(math.radians(lat))) ** 2)
        out.append({'id': f'k-{i}', 'lat': round(lat, 5), 'lng': round(lng, 5), 'sea': near['sea']})
    json.dump(out, open(sys.argv[3], 'w'))
    print(len(out), 'kare')


if __name__ == '__main__':
    main()
