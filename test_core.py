"""fetch_copernicus.py içindeki saf hesapların denemesi (yalnızca numpy). Çalıştırma: python test_core.py"""
import numpy as np

from fetch_copernicus import align_hourly, local_start, nearest_sea, rounded, speed_dir
import os
import shutil

from fetch_kiyi import build, classify, process, read_osm, simplify
from fetch_dip import paint, tile_bounds, tiles_for_box


def test_nearest_sea():
    lats = np.arange(40.0, 41.0001, 0.025)
    lons = np.arange(28.0, 29.0001, 0.025)
    mask = np.zeros((len(lats), len(lons)), bool)
    mask[:, lons > 28.6] = True  # doğusu deniz
    ij = nearest_sea(lats, lons, mask, 40.5, 28.55, 8)
    assert ij is not None and lons[ij[1]] > 28.6 and abs(lats[ij[0]] - 40.5) < 0.03
    assert nearest_sea(lats, lons, mask, 40.5, 28.0, 8) is None  # 50 km karada
    assert nearest_sea(lats, lons, mask, 43.0, 28.7, 8) is None  # kutunun dışında


def test_align_hourly():
    t0 = np.datetime64('2026-11-16T06:00', 'ns')
    times = t0 + np.array([0, 60, 150, 180], 'timedelta64[m]').astype('timedelta64[ns]')  # 06:00, 07:00, 08:30, 09:00
    vals = np.array([1.0, 2.0, 3.0, 4.0])
    got = align_hourly(times, vals, t0, 4)
    assert got[0] == 1.0 and got[1] == 2.0 and got[3] == 4.0
    assert got[2] == 3.0  # 08:00 için 08:30 (30 dk tolerans içinde)
    got2 = align_hourly(times, vals, t0, 6)
    assert np.isnan(got2[5])  # 11:00 verisi yok


def test_speed_dir():
    s, d = speed_dir(np.array([0.0, 1.0]), np.array([1.0, 0.0]))
    assert abs(s[0] - 3.6) < 1e-9 and abs(d[0] - 0.0) < 1e-9   # kuzeye
    assert abs(d[1] - 90.0) < 1e-9                              # doğuya


def test_rounded_and_start():
    assert rounded(np.array([np.nan, 0.456]), 1) == [None, 0.5]
    assert rounded(np.array([np.nan, np.nan]), 1) is None
    assert rounded(np.array([359.6]), 0) == [360]
    assert local_start(np.datetime64('2026-11-16T22', 'h')) == '2026-11-17T01:00'


def test_kiyi_classify():
    assert classify({'natural': 'beach', 'surface': 'sand'}) == 'kum'
    assert classify({'natural': 'beach', 'surface': 'pebblestone'}) == 'cakil'
    assert classify({'natural': 'beach'}) == 'plaj'
    assert classify({'natural': 'cliff'}) == 'kaya'
    assert classify({'natural': 'bare_rock'}) == 'kaya'
    assert classify({'man_made': 'breakwater'}) == 'mendirek'
    assert classify({'natural': 'coastline'}) is None


def test_kiyi_build():
    line = [{'lat': 41.2 + i * 0.0001, 'lon': 29.1} for i in range(20)]  # düz çizgi: iki uca iner
    els = [
        {'type': 'way', 'id': 1, 'tags': {'natural': 'cliff'}, 'geometry': line},
        {'type': 'way', 'id': 1, 'tags': {'natural': 'cliff'}, 'geometry': line},  # iki kutudan gelen aynı öğe
        {'type': 'node', 'id': 2, 'tags': {'natural': 'rock'}, 'lat': 40.95, 'lon': 28.99},
        {'type': 'relation', 'id': 3, 'tags': {'natural': 'beach', 'surface': 'sand'},
         'members': [{'role': 'outer', 'geometry': [{'lat': 41.5, 'lon': 29.5}, {'lat': 41.51, 'lon': 29.52}]}]},
        {'type': 'way', 'id': 4, 'tags': {'natural': 'coastline'}, 'geometry': line},
    ]
    tiles, counts = build(els)
    assert counts == {'kaya': 2, 'kum': 1}
    assert tiles['41_29'][0] == {'k': 'kaya', 'g': [[41.2, 29.1], [41.2019, 29.1]]}
    assert tiles['40_28'] == [{'k': 'kaya', 'p': [40.95, 28.99]}]
    assert len(tiles['41_29']) == 2
    assert simplify([[0, 0], [0.5, 0.001], [1, 0]], 0.0005) == [[0, 0], [0.5, 0.001], [1, 0]]


def test_kiyi_osmium():
    """Örnek OSM dosyası: kıyıya yakın uçurum, kumsal, kaya ve mendirek alınır; içerideki uçurum ve kaya alınmaz."""
    if not shutil.which('osmium'):
        print('  (osmium yok, atlandı)')
        return
    feats = read_osm(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tests', 'ornek.osm'))
    tiles, counts = process(feats)
    assert counts == {'kaya': 2, 'kum': 1, 'mendirek': 1}, counts
    assert list(tiles) == ['41_29']
    kinds = sorted(f['k'] for f in tiles['41_29'])
    assert kinds == ['kaya', 'kaya', 'kum', 'mendirek']
    assert any(f.get('p') == [41.2001, 29.108] for f in tiles['41_29'])


def test_dip_paint():
    """Yapay ızgara: Bodrum çevresinde çayır olasılığı 0,8; karo orada boyanır, açık denizde boş kalır."""
    sx = 500.0
    gx, gy = 2838625.0, 5100000.0
    w, h = int((4063132 - gx) / sx), int((gy - 4259332) / sx)
    pos = np.full((h, w), np.nan, 'float32')
    cora = np.full((h, w), np.nan, 'float32')
    bx, by = 3050000.0, 4440000.0  # ~27,4 D 37,0 K (Bodrum)
    c, r = int((bx - gx) / sx), int((gy - by) / sx)
    pos[r - 10:r + 10, c - 10:c + 10] = 0.8
    cora[r - 3:r + 3, c - 3:c + 3] = 0.88
    grids = [(pos, gx, gy, sx, sx), (cora, gx, gy, sx, sx)]
    z = 11
    n = 2 ** z
    size = 2 * 20037508.342789244 / n
    x, y = int((bx + 20037508.342789244) // size), int((20037508.342789244 - by) // size)
    assert (x, y) in tiles_for_box(z)
    img = paint(grids, tile_bounds(z, x, y))
    assert img is not None
    assert (img[..., 1] == 122).any()  # koyu yeşil (>= 0,7)
    assert (img[..., 0] == 181).any()  # açık kahve (>= 0,85)
    assert paint(grids, tile_bounds(z, x + 6, y)) is None


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print('ok', name)
