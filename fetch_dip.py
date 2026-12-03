"""Dip yaşam alanları: deniz çayırı (yosunluk, Posidonia) ve kayalık resif (coralligen) olasılık haritası.

Kaynak: EMODnet Seabed Habitats, MEDISEH modelleri (CC BY 4.0): Posidonia oceanica çayırı (~500 m) ve
coralligen (kayalık, yosunlu sert dip; ~400 m). Yalnızca Ege ve Akdeniz; Marmara ve Karadeniz'de bu model yok.
EMODnet sunucusu stil değiştirmeye izin vermediği için ham olasılık indirilir (WCS), karolar burada çizilir:
  dip/{z}/{x}/{y}.png   256 px Web Mercator karo, z 6-11; boş karo yazılmaz
  dip/index.json        tarih, eşikler, karo sayısı
Ayda bir kiyi.yml içinde çalışır. Bir şey ters giderse hiçbir dosya yazılmaz, depodaki eski karolar kalır.
"""
import io
import json
import math
import os
import shutil
import sys
import urllib.request
from datetime import date

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'dip')
WCS = 'https://ows.emodnet-seabedhabitats.eu/geoserver/emodnet_open_maplibrary/wcs'
USER_AGENT = 'mera-rehberi-veri (https://github.com/decaala-source/mera-rehberi-veri)'
R = 6378137.0
HALF = math.pi * R  # Web Mercator yarı genişlik (m)

# Türkiye Ege + Akdeniz kıyısı, Web Mercator (m): 25,5-36,5 D, 35,7-41,6 K
BOX = (2838625, 4259332, 4063132, 5100000)
ZOOMS = range(6, 12)

# (katman, eşik, renk RGBA) — eşiğin üstü boyanır, ikinci eşik daha koyu
LAYERS = [
    ('mediseh_posidonia', [(0.5, (76, 175, 80, 140)), (0.7, (27, 122, 58, 200))]),   # deniz çayırı
    ('mediseh_cora', [(0.85, (181, 101, 58, 130)), (0.93, (122, 62, 29, 190))]),     # kayalık resif (model kıyı boyunca geniş; yalnızca yüksek olasılık)
]


def fetch_grid(cov):
    """WCS'den olasılık ızgarası: (dizi, x0, y0, adım). NaN = veri yok."""
    import tifffile
    x0, y0, x1, y1 = BOX
    url = (f'{WCS}?service=WCS&version=2.0.1&request=GetCoverage&coverageId=emodnet_open_maplibrary__{cov}'
           f'&format=image/tiff&subset=X({x0},{x1})&subset=Y({y0},{y1})')
    req = urllib.request.Request(url, headers={'User-Agent': USER_AGENT})
    with urllib.request.urlopen(req, timeout=600) as r:
        data = r.read()
    with tifffile.TiffFile(io.BytesIO(data)) as tif:
        page = tif.pages[0]
        arr = page.asarray().astype('float32')
        tags = page.tags
        if 'ModelTransformationTag' in tags:  # GeoServer bunu yazıyor
            m = tags['ModelTransformationTag'].value
            gx, sx, gy, sy = m[3], m[0], m[7], -m[5]
        else:
            scale, tie = tags['ModelPixelScaleTag'].value, tags['ModelTiepointTag'].value
            gx, sx, gy, sy = tie[3], scale[0], tie[4], scale[1]
    arr[(arr < 0) | (arr > 1.5) | ~np.isfinite(arr)] = np.nan
    return arr, gx, gy, sx, sy


def tile_bounds(z, x, y):
    n = 2 ** z
    size = 2 * HALF / n
    return -HALF + x * size, HALF - (y + 1) * size, -HALF + (x + 1) * size, HALF - y * size


def tiles_for_box(z):
    x0, y0, x1, y1 = BOX
    n = 2 ** z
    size = 2 * HALF / n
    tx = range(int((x0 + HALF) // size), int((x1 + HALF) // size) + 1)
    ty = range(int((HALF - y1) // size), int((HALF - y0) // size) + 1)
    return [(x, y) for x in tx for y in ty]


def sample(grid, bx0, by0, bx1, by1, px=256):
    """Karo piksellerinin merkezlerine en yakın ızgara değeri (px x px)."""
    arr, gx, gy, sx, sy = grid
    xs = bx0 + (np.arange(px) + 0.5) * (bx1 - bx0) / px
    ys = by1 - (np.arange(px) + 0.5) * (by1 - by0) / px
    ci = np.floor((xs - gx) / sx).astype(int)
    ri = np.floor((gy - ys) / sy).astype(int)
    h, w = arr.shape
    okc, okr = (ci >= 0) & (ci < w), (ri >= 0) & (ri < h)
    out = np.full((px, px), np.nan, dtype='float32')
    sub = arr[np.clip(ri, 0, h - 1)][:, np.clip(ci, 0, w - 1)]
    mask = okr[:, None] & okc[None, :]
    out[mask] = sub[mask]
    return out


def paint(grids, bounds):
    """Karo görüntüsü (RGBA dizi) ya da boşsa None."""
    img = np.zeros((256, 256, 4), dtype='uint8')
    any_px = False
    for (_, steps), grid in zip(LAYERS, grids):
        v = sample(grid, *bounds)
        for thr, rgba in steps:
            m = v >= thr
            if m.any():
                img[m] = rgba
                any_px = True
    return img if any_px else None


def render(grids, out_dir):
    count = 0
    for z in ZOOMS:
        for x, y in tiles_for_box(z):
            img = paint(grids, tile_bounds(z, x, y))
            if img is None:
                continue
            d = os.path.join(out_dir, str(z), str(x))
            os.makedirs(d, exist_ok=True)
            Image.fromarray(img, 'RGBA').save(os.path.join(d, f'{y}.png'), optimize=True)
            count += 1
    return count


def main():
    grids = []
    for cov, _ in LAYERS:
        print(f'{cov} indiriliyor', flush=True)
        g = fetch_grid(cov)
        print(f'  {g[0].shape}, dolu hücre {int(np.isfinite(g[0]).sum())}', flush=True)
        grids.append(g)
    tmp = OUT + '-yeni'
    shutil.rmtree(tmp, ignore_errors=True)
    n = render(grids, tmp)
    if n < 50:
        sys.exit(f'Çok az karo ({n}); eski veri korunuyor.')
    with open(os.path.join(tmp, 'index.json'), 'w', encoding='utf-8') as f:
        json.dump({'tarih': date.today().isoformat(), 'karo': n, 'zoom': [min(ZOOMS), max(ZOOMS)],
                   'katmanlar': {k: [t for t, _ in s] for k, s in LAYERS},
                   'kaynak': 'EMODnet Seabed Habitats, MEDISEH (CC BY 4.0)'}, f, ensure_ascii=False, indent=1)
    shutil.rmtree(OUT, ignore_errors=True)
    os.rename(tmp, OUT)
    print(f'{n} karo yazıldı')


if __name__ == '__main__':
    main()
