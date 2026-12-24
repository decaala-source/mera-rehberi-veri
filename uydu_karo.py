"""
uydu_dip.py çıktısından (iş klasöründeki <kare>.npz) harita karolarını ve mera özetini üretir.

  uydu/{z}/{x}/{y}.png  z8-14 (z8-10 uzaktan görünüm, z11'den), şeffaf zemin; sarı kum, kahverengi koyu zemin (kaya ya da çayır)
  uydu/meralar.json     {"<mera>": [görünen, kum, koyu]}: merada 250 m içindeki denizin yüzdesi
  uydu/durum.json       denize göre özet

Çalıştırma: python uydu_karo.py meras.json <iş klasörü>[,<kıyı kareleri iş klasörü>] [çıktı klasörü]
  Kıyı kareleri (kimlik `k-…`, `uydu_kiyi.py`) haritaya çizilir, mera özetine girmez.
"""
import glob
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np
from PIL import Image
from pyproj import Transformer

ZOOMS = (11, 12, 13, 14)
SUMMARY_M = 250
PALETTE = [0, 0, 0, 245, 205, 80, 150, 75, 30] + [0] * (256 * 3 - 9)
ALPHA = bytes([0, 190, 220])


def lonlat_to_tile(lon, lat, z):
    n = 2 ** z
    x = (lon + 180) / 360 * n
    y = (1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n
    return x, y


def tile_pixel_lonlat(z, tx, ty):
    """256x256 karonun piksel merkezlerinin boylam/enlemi"""
    n = 2 ** z
    px = (tx + (np.arange(256) + 0.5) / 256) / n
    py = (ty + (np.arange(256) + 0.5) / 256) / n
    lon = px * 360 - 180
    lat = np.degrees(np.arctan(np.sinh(math.pi * (1 - 2 * py))))
    return np.meshgrid(lon, lat)


def main():
    meras = {m['id']: m for m in json.load(open(sys.argv[1]))}
    work = sys.argv[2]
    out = sys.argv[3] if len(sys.argv) > 3 else 'uydu'
    windows = []      # (crs, a, c, e, f, c0, r0, cls)
    summary, scenes_used = {}, {}
    paths = sorted(p for w in work.split(',') for p in glob.glob(f'{w}/*.npz'))
    kiyi = {'kare': 0, 'taban': 0}
    for path in paths:
        if path.endswith('.bands.npz'):
            continue
        z = np.load(path)
        tile = os.path.basename(path)[:-4]
        if 'cls' not in z:
            scenes_used.setdefault(tile, 0)
            continue
        scenes_used[tile] = max(scenes_used.get(tile, 0), int(len(z['scenes'])))
        tr = z['tr']; crs = str(z['crs'])
        a, c, e, f = tr[0], tr[2], tr[4], tr[5]
        half = z['cls'].shape[1] // 2
        yy, xx = np.mgrid[0:2 * half, 0:2 * half]
        within = ((yy - half + 0.5) ** 2 + (xx - half + 0.5) ** 2) * 100 <= SUMMARY_M ** 2
        cls_all, sea_all, ok_all, org_all = z['cls'], z['sea'], z['ok'], z['origins']   # npz her erişimde açar; bir kez oku
        for i, mid in enumerate(z['ids']):
            mid = str(mid)
            if not ok_all[i]:
                continue
            cl, sea = cls_all[i], sea_all[i]
            if mid.startswith('k-'):
                kiyi['kare'] += 1
                kiyi['taban'] += int((cl > 0).sum() >= 100)
            s = (sea & within).sum()
            if mid in meras and s >= 20:
                summary[mid] = [round(100 * ((cl > 0) & within).sum() / s), round(100 * ((cl == 1) & within).sum() / s),
                                round(100 * ((cl == 2) & within).sum() / s)]
            if (cl > 0).any():
                c0, r0 = org_all[i]
                cl = cl.copy()   # dosyanın bütün dizisi bellekte kalmasın
                windows.append((crs, a, c, e, f, int(c0), int(r0), cl))
    # karolar
    by_tile = defaultdict(list)
    tfs = {}
    for wi, (crs, a, c, e, f, c0, r0, cl) in enumerate(windows):
        if crs not in tfs:
            tfs[crs] = (Transformer.from_crs(crs, 'EPSG:4326', always_xy=True), Transformer.from_crs('EPSG:4326', crs, always_xy=True))
        inv = tfs[crs][0]
        h, w = cl.shape
        xs = [c + c0 * a, c + (c0 + w) * a]
        ys = [f + r0 * e, f + (r0 + h) * e]
        lons, lats = inv.transform([xs[0], xs[1], xs[0], xs[1]], [ys[0], ys[0], ys[1], ys[1]])
        for zz in ZOOMS:
            x0, y1 = lonlat_to_tile(min(lons), min(lats), zz)
            x1, y0 = lonlat_to_tile(max(lons), max(lats), zz)
            for tx in range(int(x0), int(x1) + 1):
                for ty in range(int(y0), int(y1) + 1):
                    by_tile[(zz, tx, ty)].append(wi)
    n = 0
    for (zz, tx, ty), wis in by_tile.items():
        lon, lat = tile_pixel_lonlat(zz, tx, ty)
        img = np.zeros((256, 256), np.uint8)
        for wi in wis:
            crs, a, c, e, f, c0, r0, cl = windows[wi]
            X, Y = tfs[crs][1].transform(lon, lat)
            col = np.floor((X - c) / a).astype(int) - c0
            row = np.floor((Y - f) / e).astype(int) - r0
            ins = (col >= 0) & (row >= 0) & (col < cl.shape[1]) & (row < cl.shape[0])
            v = np.zeros_like(img)
            v[ins] = cl[row[ins], col[ins]]
            img = np.where(img == 0, v, img)
        if not img.any():
            continue
        im = Image.fromarray(img, 'P')
        im.putpalette(PALETTE)
        os.makedirs(f'{out}/{zz}/{tx}', exist_ok=True)
        im.save(f'{out}/{zz}/{tx}/{ty}.png', transparency=ALPHA)
        n += 1
    json.dump(summary, open(f'{out}/meralar.json', 'w'), separators=(',', ':'))
    # özet: denize göre
    per = defaultdict(lambda: {'mera': 0, 'taban': 0, 'bos': 0, 'veri_yok': 0})
    for mid, m in meras.items():
        if m['sea'] not in ('karadeniz', 'marmara', 'bogaz', 'ege', 'akdeniz'):
            continue
        p = per[m['sea']]
        p['mera'] += 1
        s = summary.get(mid)
        if s is None:
            p['veri_yok'] += 1
        elif s[0] >= 10:
            p['taban'] += 1
        else:
            p['bos'] += 1
    json.dump({'karo': n, 'denizler': per, 'kiyi_kareleri': kiyi, 'gecis': scenes_used,
               'kaynak': 'Copernicus Sentinel-2 L2A (2024-2025 yaz), AWS açık veri'},
              open(f'{out}/durum.json', 'w'), ensure_ascii=False, indent=1)
    n += pyramid(out)
    print(n, 'karo', json.dumps(per, ensure_ascii=False))


def pyramid(out, top=11, low=8):
    """
    Uzaktan bakınca da görünsün: z11 karolarından z10..z8 üretir. 2x2 piksel en büyük değeri alır
    (kıyıdaki ince şerit kaybolmasın; koyu zemin kumdan önce gelir).
    """
    n = 0
    for z in range(top - 1, low - 1, -1):
        parents = defaultdict(list)
        for path in glob.glob(f'{out}/{z + 1}/*/*.png'):
            x, y = int(path.split('/')[-2]), int(os.path.basename(path)[:-4])
            parents[(x // 2, y // 2)].append((x % 2, y % 2, path))
        for (px, py), kids in parents.items():
            big = np.zeros((512, 512), np.uint8)
            for dx, dy, path in kids:
                big[dy * 256:(dy + 1) * 256, dx * 256:(dx + 1) * 256] = np.asarray(Image.open(path))
            small = big.reshape(256, 2, 256, 2).max(axis=(1, 3))
            im = Image.fromarray(small, 'P')
            im.putpalette(PALETTE)
            os.makedirs(f'{out}/{z}/{px}', exist_ok=True)
            im.save(f'{out}/{z}/{px}/{py}.png', transparency=ALPHA)
            n += 1
    return n


if __name__ == '__main__':
    main()
