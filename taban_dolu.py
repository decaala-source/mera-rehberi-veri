"""
Derinlikten taban tahmini: kaya (pürüzlü dip) ve şev (dik iniş), Türkiye denizleri.

Kaynak: EMODnet Bathymetry DTM (1/16 dakika, ~115 m), WCS ile 1 derecelik parçalar halinde indirilir.
  - kaya: 1-80 m derinlikte, dibin çevresine göre pürüzlü olduğu yerler (yerel sapmanın 3x3 karekök ortalaması > ROUGH_M)
  - şev:  3-60 m derinlikte eğim > SLOPE_DEG
Bunlar tahmin: harita karolarında kaya çizgili (taranmış), şev turuncu çizilir.

Çıktı (taban/):
  {z}/{x}/{y}.png        z7-11, şeffaf zemin
  meralar.json           {"<mera>": [d5, d10, d20, d30, sev_basi, sev_ust, sev_alt]} metre; mera yönünde (facing) 3 km'ye kadar
                         d5 = 5 m derinliğe kıyıdan kaç metrede inildiği; sev_* = ilk 1,5 km'deki en dik 100 m'lik iniş
  durum.json             özet ve eşikler
  onizleme/*.png         kontrol görüntüleri

Çalıştırma: python taban_dolu.py taban_meralar.json [dtm klasörü] [çıktı klasörü]
"""
import concurrent.futures as cf
import io
import json
import math
import os
import sys
import time
import urllib.request

import numpy as np
from PIL import Image
from scipy import ndimage as nd

WCS = ('https://ows.emodnet-bathymetry.eu/wcs?service=WCS&version=2.0.1&request=GetCoverage&coverageId=emodnet__mean'
       '&format=image/tiff&subset=Lat({s},{n})&subset=Long({w},{e})')
RES = 1 / 960                      # derece (1/16 dakika)
LON0, LON1, LAT0, LAT1 = (int(x) for x in os.environ.get('TABAN_KUTU', '25,42,35,43').split(','))
ROUGH_M = 1.2
SLOPE_DEG = 6.0
ZOOMS = range(7, 12)
KAYA = (150, 75, 30)
SEV = (235, 120, 30)


def fetch(dtm_dir):
    os.makedirs(dtm_dir, exist_ok=True)
    jobs = [(lo, la) for lo in range(LON0, LON1) for la in range(LAT0, LAT1)]

    def one(job):
        lo, la = job
        path = f'{dtm_dir}/{lo}_{la}.tif'
        if os.path.exists(path):
            return path, 'var'
        url = WCS.format(r=RES, w=lo, s=la, e=lo + 1, n=la + 1)
        for k in range(4):
            try:
                data = urllib.request.urlopen(url, timeout=180).read()
                if data[:2] in (b'II', b'MM'):
                    open(path, 'wb').write(data)
                    return path, len(data)
                return path, 'tiff degil: ' + data[-600:].decode('utf8', 'replace')
            except Exception as ex:   # noqa: BLE001
                err = str(ex)
                time.sleep(5 * (k + 1))
        return path, 'hata: ' + err
    with cf.ThreadPoolExecutor(6) as ex:
        for path, r in ex.map(one, jobs):
            print(os.path.basename(path), r, flush=True)


def mosaic(dtm_dir):
    import tifffile
    W = round((LON1 - LON0) / RES)
    H = round((LAT1 - LAT0) / RES)
    z = np.full((H, W), np.nan, np.float32)
    for lo in range(LON0, LON1):
        for la in range(LAT0, LAT1):
            path = f'{dtm_dir}/{lo}_{la}.tif'
            if not os.path.exists(path):
                continue
            a = tifffile.imread(path).astype(np.float32)
            if a.ndim > 2:
                a = a[..., 0] if a.shape[-1] < 5 else a[0]
            a[(a < -11000) | (a > 9000)] = np.nan
            if (lo, la) == (LON0, LAT0) or a.shape != (960, 960):
                print('karo', lo, la, a.shape, flush=True)
            r0 = round((LAT1 - (la + 1)) / RES)
            c0 = round((lo - LON0) / RES)
            h, w = min(a.shape[0], H - r0), min(a.shape[1], W - c0)
            z[r0:r0 + h, c0:c0 + w] = a[:h, :w]
    return z


def derive(z):
    """sınıf: 0 yok, 1 kaya, 2 şev"""
    H, W = z.shape
    lat = LAT1 - (np.arange(H) + 0.5) * RES
    dy = RES * 111320.0
    dx = (RES * 111320.0 * np.cos(np.radians(lat)))[:, None].astype(np.float32)
    sea = z < 0
    zf = np.where(sea, z, 0).astype(np.float32)            # kara: deniz seviyesi
    gy, gx = np.gradient(zf)
    slope = np.degrees(np.arctan(np.hypot(gx / dx, gy / dy)))
    resid = zf - nd.gaussian_filter(zf, 3)
    rough = np.sqrt(nd.uniform_filter(resid * resid, 3))
    d = -zf
    kaya = sea & (d >= 1) & (d <= 80) & (rough > ROUGH_M)
    sev = sea & (d >= 3) & (d <= 60) & (slope > SLOPE_DEG)
    cls = np.zeros(z.shape, np.uint8)
    cls[kaya] = 1
    cls[sev] = 2
    band = sea & (d <= 80)
    stats = {
        'deniz_hucre_0_80m': int(band.sum()),
        'kaya_hucre': int(kaya.sum()), 'sev_hucre': int(sev.sum()),
        'egim_yuzdelik_50_90_99': [round(float(x), 2) for x in np.percentile(slope[band], [50, 90, 99])] if band.any() else [],
        'puruz_yuzdelik_50_90_99': [round(float(x), 2) for x in np.percentile(rough[band], [50, 90, 99])] if band.any() else [],
    }
    return cls, slope, stats


def tile_lonlat(z, x, y):
    n = 2 ** z
    px = (x + (np.arange(256) + 0.5) / 256) / n
    py = (y + (np.arange(256) + 0.5) / 256) / n
    lon = px * 360 - 180
    lat = np.degrees(np.arctan(np.sinh(math.pi * (1 - 2 * py))))
    return np.meshgrid(lon, lat)


def tiles(cls, out):
    rows, cols = np.nonzero(cls)
    if not len(rows):
        return 0
    n = 0
    for zz in ZOOMS:
        N = 2 ** zz
        lon = LON0 + (cols + 0.5) * RES
        lat = LAT1 - (rows + 0.5) * RES
        tx = ((lon + 180) / 360 * N).astype(int)
        ty = ((1 - np.arcsinh(np.tan(np.radians(lat))) / math.pi) / 2 * N).astype(int)
        for x, y in set(zip(tx.tolist(), ty.tolist())):
            LO, LA = tile_lonlat(zz, x, y)
            c = np.floor((LO - LON0) / RES).astype(int)
            r = np.floor((LAT1 - LA) / RES).astype(int)
            ok = (r >= 0) & (c >= 0) & (r < cls.shape[0]) & (c < cls.shape[1])
            v = np.zeros((256, 256), np.uint8)
            v[ok] = cls[r[ok], c[ok]]
            if not v.any():
                continue
            img = np.zeros((256, 256, 4), np.uint8)
            yy, xx = np.mgrid[0:256, 0:256]
            hatch = ((xx + yy) % 8) < 3                  # tahmin: çizgili
            k = (v == 1)
            img[k & hatch] = (*KAYA, 210)
            img[k & ~hatch] = (*KAYA, 60)
            img[v == 2] = (*SEV, 200)
            os.makedirs(f'{out}/{zz}/{x}', exist_ok=True)
            Image.fromarray(img, 'RGBA').save(f'{out}/{zz}/{x}/{y}.png')
            n += 1
    return n


def bilinear(z, lat, lon):
    fr = (LAT1 - lat) / RES - 0.5
    fc = (lon - LON0) / RES - 0.5
    r, c = int(math.floor(fr)), int(math.floor(fc))
    if r < 0 or c < 0 or r + 1 >= z.shape[0] or c + 1 >= z.shape[1]:
        return float('nan')
    a, b = fr - r, fc - c
    q = z[r:r + 2, c:c + 2]
    return float((q[0, 0] * (1 - b) + q[0, 1] * b) * (1 - a) + (q[1, 0] * (1 - b) + q[1, 1] * b) * a)


def mera_profiles(z, meras):
    out = {}
    step = 20
    for m in meras:
        if m.get('facing') is None:
            continue
        br = math.radians(m['facing'])
        prof = []
        for i in range(0, 3001, step):
            dlat = i * math.cos(br) / 111320.0
            dlon = i * math.sin(br) / (111320.0 * math.cos(math.radians(m['lat'])))
            v = bilinear(z, m['lat'] + dlat, m['lng'] + dlon)
            prof.append(-v if v == v and v < 0 else (0.0 if v == v else float('nan')))
        p = np.array(prof)
        if np.isnan(p[:20]).all() or np.nanmax(p) < 3:
            continue
        p = np.fmax.accumulate(np.nan_to_num(p, nan=0.0))          # kıyıdan açığa en derin nokta (geri sığlaşma yok sayılır)
        res = []
        for d in (5, 10, 20, 30):
            idx = np.argmax(p >= d)
            res.append(int(idx * step) if p[idx] >= d else None)
        k = 100 // step
        lim = 1500 // step
        drops = p[k:lim + k] - p[:lim]
        j = int(np.argmax(drops))
        if drops[j] >= 5:
            res += [j * step, round(float(p[j]), 1), round(float(p[j + k]), 1)]
        else:
            res += [None, None, None]
        out[m['id']] = res
    return out


def preview(z, cls, out):
    os.makedirs(f'{out}/onizleme', exist_ok=True)
    regions = {'istanbul': (28.7, 40.85, 29.4, 41.3), 'cesme': (26.15, 38.2, 26.6, 38.45), 'antalya': (30.4, 36.6, 30.9, 36.95),
               'sile': (29.4, 41.1, 29.8, 41.25), 'bodrum': (27.2, 36.95, 27.6, 37.15)}
    for name, (w, s, e, n) in regions.items():
        if w < LON0 or e > LON1 or s < LAT0 or n > LAT1:
            continue
        r0, r1 = int((LAT1 - n) / RES), int((LAT1 - s) / RES)
        c0, c1 = int((w - LON0) / RES), int((e - LON0) / RES)
        zz = z[r0:r1, c0:c1]
        cc = cls[r0:r1, c0:c1]
        d = np.clip(-np.nan_to_num(zz, nan=1), 0, 100)
        img = np.zeros(zz.shape + (3,), np.uint8)
        land = ~(zz < 0)
        img[land] = (225, 218, 200)
        sea = ~land
        t = (d / 100.0)[sea]
        img[sea] = np.stack([200 - 170 * t, 230 - 150 * t, 255 - 120 * t], -1).astype(np.uint8)
        img[cc == 1] = KAYA
        img[cc == 2] = SEV
        im = Image.fromarray(img).resize((zz.shape[1] * 3, zz.shape[0] * 3), Image.NEAREST)
        im.save(f'{out}/onizleme/{name}.png')


def main():
    meras = json.load(open(sys.argv[1]))
    dtm_dir = sys.argv[2] if len(sys.argv) > 2 else 'dtm'
    out = sys.argv[3] if len(sys.argv) > 3 else 'taban'
    fetch(dtm_dir)
    z = mosaic(dtm_dir)
    print('mozaik', z.shape, 'deniz hücresi', int(np.sum(z < 0)), flush=True)
    cls, slope, stats = derive(z)
    print(json.dumps(stats), flush=True)
    os.makedirs(out, exist_ok=True)
    preview(z, cls, out)
    prof = mera_profiles(z, meras)
    json.dump(prof, open(f'{out}/meralar.json', 'w'), separators=(',', ':'))
    n = tiles(cls, out)
    stats.update({'karo': n, 'mera_profil': len(prof), 'esik': {'puruz_m': ROUGH_M, 'egim_derece': SLOPE_DEG},
                  'kaynak': 'EMODnet Bathymetry DTM (CC BY 4.0), 1/16 dakika'})
    json.dump(stats, open(f'{out}/durum.json', 'w'), ensure_ascii=False, indent=1)
    print('bitti', n, 'karo', len(prof), 'mera', flush=True)


if __name__ == '__main__':
    main()
