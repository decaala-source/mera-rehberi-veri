"""
Uydudan dip haritası: Copernicus Sentinel-2 (L2A, AWS açık veri, ücretsiz, ticari kullanım serbest).

Her deniz merasının çevresinde (yaklaşık 4 x 4 km) yaz aylarının bulutsuz geçişlerinin ortancasından
dibin görünüp görünmediğini ve görünüyorsa açık (kum) ya da koyu (kaya ya da deniz çayırı) olduğunu bulur.
Dibin görünmediği yer (derin ya da bulanık) boş bırakılır; tahmin uydurulmaz.

Çıktı:
  uydu/{z}/{x}/{y}.png   harita karoları (z11-14; 1 kum, 2 koyu zemin)
  uydu/meralar.json      mera başına 250 m içindeki payları: {"<mera>": [görünen, kum, koyu]} (0-100)
  uydu/durum.json        özet (denize göre sayılar, kullanılan geçişler)

Çalıştırma: python uydu_dip.py meras.json [--only 35SMC,...]
meras.json uygulamadan üretilir (id, lat, lng, sea).
"""
import argparse
import concurrent.futures as cf
import json
import math
import os
import sys
import urllib.request
from collections import Counter, defaultdict

import mgrs
import numpy as np
import rasterio
from PIL import Image
from pyproj import Transformer
from rasterio.windows import Window
from scipy import ndimage as nd

BUCKET = 'https://sentinel-cogs.s3.us-west-2.amazonaws.com/sentinel-s2-l2a-cogs'
SEAS = ('karadeniz', 'marmara', 'bogaz', 'ege', 'akdeniz')
YEARS = (2025, 2024)
MONTHS = (6, 7, 8, 9)
MAX_SCENES = 8
HALF = 200          # pencere yarı genişliği (piksel, 10 m) -> 4 x 4 km
DEEP_M = 1500       # kıyıdan bu kadar uzaktaki su "derin su" kabul edilir
SUMMARY_M = 250     # mera özeti yarıçapı
ZOOMS = (11, 12, 13, 14)
OUT = 'uydu'

os.environ.setdefault('GDAL_DISABLE_READDIR_ON_OPEN', 'EMPTY_DIR')
os.environ.setdefault('GDAL_CACHEMAX', '1024')
os.environ.setdefault('CPL_VSIL_CURL_ALLOWED_EXTENSIONS', '.tif')


def list_scenes(tile: str) -> list[dict]:
    """Bir MGRS karesinin yaz geçişleri, bulut ve boşluk oranıyla"""
    zone, band, sq = tile[:2], tile[2], tile[3:]
    names = []
    for y in YEARS:
        for m in MONTHS:
            url = f'{BUCKET.replace("/sentinel-s2-l2a-cogs", "")}/?list-type=2&prefix=sentinel-s2-l2a-cogs/{int(zone)}/{band}/{sq}/{y}/{m}/&delimiter=/'
            xml = urllib.request.urlopen(url, timeout=60).read().decode()
            for part in xml.split('<Prefix>')[1:]:
                p = part.split('</Prefix>')[0].rstrip('/')
                if p.endswith('_L2A') and '/' in p:
                    names.append((y, m, p.split('/')[-1]))

    def meta(t):
        y, m, n = t
        try:
            j = json.load(urllib.request.urlopen(f'{BUCKET}/{int(zone)}/{band}/{sq}/{y}/{m}/{n}/{n}.json', timeout=60))
            p = j['properties']
            return {'name': n, 'base': f'{BUCKET}/{int(zone)}/{band}/{sq}/{y}/{m}/{n}', 'cloud': p.get('eo:cloud_cover', 100),
                    'nodata': p.get('s2:nodata_pixel_percentage', 100), 'year': y}
        except Exception:
            return None
    with cf.ThreadPoolExecutor(16) as ex:
        out = [s for s in ex.map(meta, names) if s]
    return out


def pick_scenes(scenes: list[dict]) -> list[dict]:
    """Önce bu yılın, bulutsuz ve tam kaplayan geçişleri; yetmezse kısmi ve geçen yıl"""
    good = sorted([s for s in scenes if s['cloud'] < 3], key=lambda s: (s['nodata'] > 5, -s['year'], s['cloud']))
    return good[:MAX_SCENES]


def read_windows(scenes, crs_windows, band):
    """Her geçiş için her pencerenin bandı (yoksa 0)"""
    def one(s):
        res = []
        with rasterio.open(f'/vsicurl/{s["base"]}/{band}.tif') as ds:
            for w in crs_windows:
                res.append(ds.read(1, window=w, boundless=True, fill_value=0))
        return res
    with cf.ThreadPoolExecutor(len(scenes)) as ex:
        per_scene = list(ex.map(one, scenes))
    return [np.stack([per_scene[i][j] for i in range(len(scenes))]).astype(np.float32) / 10000 for j in range(len(crs_windows))]


def nanmed(a):
    """Geçiş ekseni boyunca NaN'sız ortanca (np.nanmedian'dan çok daha hızlı)"""
    s = np.sort(a, axis=0)
    n = np.sum(~np.isnan(a), axis=0)
    lo = np.take_along_axis(s, np.maximum((n - 1) // 2, 0)[None], 0)[0]
    hi = np.take_along_axis(s, np.maximum(n // 2, 0)[None], 0)[0]
    return np.where(n > 0, (lo + hi) / 2, np.nan)


def classify(b2, b3, b4, b8, deep_ref=None):
    """
    b*: (geçiş, y, x) yansıma. Döner: sınıf (0 yok/kara, 1 kum, 2 koyu), deniz maskesi, derin su ortancası.
    """
    valid = b2 > 0
    b2, b3, b4, b8 = (np.where(valid, a, np.nan) for a in (b2, b3, b4, b8))
    nir = nanmed(b8)
    grn = nanmed(b3)
    with np.errstate(all='ignore'):
        ndwi = (grn - nir) / (grn + nir)
    # su: yeşil ışık yakın kızılötesinden fazla (Marmara'da suyun NIR'i 0,05'e çıkabiliyor, sabit eşik yetmez)
    # parlamalı Marmara'da yeşil ile NIR eşitleniyor; geçişlerden en az birinde NIR'i düşük olan yer de sudur
    with np.errstate(all='ignore'):
        nir_min = np.nanmin(b8, axis=0)
    land = ~((ndwi > 0.05) | (nir_min < 0.05))  # NaN (hiç veri yok) da kara sayılır
    sea = ~land
    lab, n = nd.label(sea)
    if n:
        sizes = nd.sum(sea, lab, range(1, n + 1))
        sea = np.isin(lab, np.where(sizes >= 2000)[0] + 1)   # göl, havuz, liman içi küçük su yok
    if sea.sum() < 500:
        return None
    # parlama: her geçişte NIR'in deniz üstündeki tabanını çıkar (Hedley yaklaşımı, eğim 1)
    floor = np.nanpercentile(np.where(sea, b8, np.nan).reshape(b8.shape[0], -1), 2, axis=1)[:, None, None]
    g = {k: a - (b8 - floor) for k, a in (('b2', b2), ('b3', b3), ('b4', b4))}
    med = {k: nanmed(a) for k, a in g.items()}
    dist = nd.distance_transform_edt(sea) * 10
    deep = sea & (dist > DEEP_M)
    if deep.sum() >= 300:
        ref = {k: float(np.nanmedian(med[k][deep])) for k in med}
        sd = {k: float(np.nanstd(med[k][deep])) for k in med}
    elif deep_ref:
        ref, sd = deep_ref['ref'], deep_ref['sd']
    else:
        return None

    def smooth(a):
        w = sea.astype(np.float32)
        return nd.uniform_filter(np.where(sea, np.nan_to_num(a), 0), 3) / np.maximum(nd.uniform_filter(w, 3), 1e-6)
    s2 = smooth(med['b2']) - ref['b2']
    s3s = smooth(med['b3']) - ref['b3']
    s3 = nd.median_filter(np.nan_to_num(med['b3'] - ref['b3']), 3)
    # derin suyun gürültüsü (yumuşatılmış); çok küçükse alt sınır
    n3 = max(sd['b3'] / 3, 0.0004)
    n2 = max(sd['b2'] / 3, 0.0004)
    core = sea & (dist > 15)
    vis = core & (s3s > 3 * n3) & (s2 > 2 * n2) & (dist < 3000)
    # bulanıklık koruması: dip her geçişte aynı görünür; askıdaki çamur geçişten geçişe değişir.
    per = g['b3'] - ref['b3']
    cnt = np.sum(~np.isnan(per), axis=0)
    with np.errstate(all='ignore'):
        spread = np.nanstd(per, axis=0) / np.maximum(np.abs(nanmed(per)), 1e-4)
    stable = (cnt >= 3) & (spread < 0.45)
    # kırmızı ışık suda çabuk söner: kıyıdan 200 m açıkta kırmızı da yüksekse bu dip değil, bulanıklıktır
    s4 = smooth(med['b4']) - ref['b4']
    turbid = (dist > 200) & (s4 > 0.35 * np.maximum(s3s, 1e-4)) & (s4 > 0.004)
    vis &= stable & ~turbid
    lv, nv = nd.label(vis)
    if nv:
        # dip kıyıdan başlayarak görünür: kıyıya (100 m) değmeyen ada gibi parçalar bulanıklık ya da gürültü
        sz = nd.sum(vis, lv, range(1, nv + 1))
        shore = nd.maximum(vis & (dist <= 100), lv, range(1, nv + 1))
        vis &= np.isin(lv, np.where((sz >= 20) & (np.asarray(shore) > 0))[0] + 1)
    cls = np.zeros(sea.shape, np.uint8)
    if vis.sum() == 0:
        return cls, sea, {'ref': ref, 'sd': sd}
    # görünen dibin içindeki kapalı boşluklar: çevresi görünen dip, kendisi karanlık -> koyu zemin
    holes = nd.binary_fill_holes(vis) & sea & ~vis
    lh, nh = nd.label(holes)
    if nh:
        hs = nd.sum(holes, lh, range(1, nh + 1))
        holes &= np.isin(lh, np.where(hs <= 400)[0] + 1)
    # koyu leke: çevrenin (~450 m) ortancasından belirgin karanlık
    small = np.where(vis, s3, np.nan)[::3, ::3]
    with np.errstate(all='ignore'):
        loc = nd.generic_filter(small, np.nanmedian, size=15, mode='nearest')
    loc = np.kron(np.nan_to_num(loc), np.ones((3, 3), np.float32))[:s3.shape[0], :s3.shape[1]]
    r = np.where(loc > 0, s3 / np.where(loc > 0, loc, 1), 0)
    near = vis & (dist <= 60)
    near_med = float(np.median(s3[near])) if near.sum() > 20 else float(np.median(s3[vis]))
    dark = holes | (vis & ((r < 0.68) | ((dist <= 60) & (s3 < 0.5 * near_med))))
    cls[vis] = 1
    cls[dark] = 2
    return trim_edge(cls, sea), sea, {'ref': ref, 'sd': sd}


def trim_edge(cls, sea, band=4):
    """
    Görünen dibin dış kenarı (derine geçiş) çevresinden hep karanlık çıkar; orada kaya yok, su derinleşiyor.
    Çoğu bu 40 m'lik kenar şeridinde kalan koyu parçalar kum sayılır.
    """
    vis = cls > 0
    deep = sea & ~nd.binary_fill_holes(vis)
    edge = vis & nd.binary_dilation(deep, iterations=band)
    dark = cls == 2
    ld, n = nd.label(dark)
    if n:
        frac = nd.mean(edge, ld, range(1, n + 1))
        drop = np.isin(ld, np.where(np.asarray(frac) > 0.5)[0] + 1)
        cls = cls.copy()
        cls[drop] = 1
    return cls


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('meras')
    ap.add_argument('--only', default='')
    ap.add_argument('--work', default='uydu_is')
    ap.add_argument('--keep', action='store_true', help='okunan bantları sakla (ayar denemesi için)')
    a = ap.parse_args()
    meras = [m for m in json.load(open(a.meras)) if m['sea'] in SEAS]
    M = mgrs.MGRS()
    by_tile = defaultdict(list)
    for m in meras:
        by_tile[M.toMGRS(m['lat'], m['lng'], MGRSPrecision=0)].append(m)
    tiles = sorted(by_tile)
    if a.only:
        tiles = [t for t in tiles if t in a.only.split(',')]
    os.makedirs(a.work, exist_ok=True)
    for t in tiles:
        path = f'{a.work}/{t}.npz'
        if os.path.exists(path):
            continue
        scenes = pick_scenes(list_scenes(t))
        if len(scenes) < 3:
            # Sentinel karesi komşu enlem kuşağının adıyla kayıtlı olabilir (ör. Bozcaada 35SME değil 35TME)
            bands = 'CDEFGHJKLMNPQRSTUVWX'
            i = bands.index(t[2])
            for alt in (bands[i + 1], bands[i - 1]):
                scenes = pick_scenes(list_scenes(t[:2] + alt + t[3:]))
                if len(scenes) >= 3:
                    break
        ms = by_tile[t]
        print(t, len(ms), 'mera', len(scenes), 'geçiş', flush=True)
        if len(scenes) < 3:
            np.savez_compressed(path, ids=np.array([m['id'] for m in ms]), none=1)
            continue
        with rasterio.open(f'/vsicurl/{scenes[0]["base"]}/B02.tif') as ds:
            crs, tr = ds.crs, ds.transform
        to = Transformer.from_crs('EPSG:4326', crs, always_xy=True)
        wins, origins = [], []
        for m in ms:
            x, y = to.transform(m['lng'], m['lat'])
            col, row = ~tr * (x, y)
            c0, r0 = int(col) - HALF, int(row) - HALF
            wins.append(Window(c0, r0, 2 * HALF, 2 * HALF))
            origins.append((c0, r0))
        cache = f'{a.work}/{t}.bands.npz'
        if os.path.exists(cache):
            z = np.load(cache)
            bands = {b: list(z[b].astype(np.float32) / 10000) for b in ('B02', 'B03', 'B04', 'B08')}
        else:
            bands = {b: read_windows(scenes, wins, b) for b in ('B02', 'B03', 'B04', 'B08')}
            if a.keep:
                np.savez(cache, **{b: (np.stack(v) * 10000).astype(np.uint16) for b, v in bands.items()})
            print(t, 'okundu', flush=True)
        results, deep_ref = [], None
        order = sorted(range(len(ms)), key=lambda i: 0)
        out = {}
        # önce kendi derin suyu olan pencereler, sonra onların ortalamasıyla diğerleri
        pending = []
        refs = []
        for i in order:
            r = classify(bands['B02'][i], bands['B03'][i], bands['B04'][i], bands['B08'][i])
            if r is None:
                pending.append(i)
                continue
            out[i] = r
            refs.append(r[2])
        if refs:
            deep_ref = {'ref': {k: float(np.median([x['ref'][k] for x in refs])) for k in refs[0]['ref']},
                        'sd': {k: float(np.median([x['sd'][k] for x in refs])) for k in refs[0]['sd']}}
            for i in pending:
                r = classify(bands['B02'][i], bands['B03'][i], bands['B04'][i], bands['B08'][i], deep_ref)
                if r is not None:
                    out[i] = r
        cls = np.zeros((len(ms), 2 * HALF, 2 * HALF), np.uint8)
        sea = np.zeros_like(cls, bool)
        for i, r in out.items():
            cls[i], sea[i] = r[0], r[1]
        np.savez_compressed(path, ids=np.array([m['id'] for m in ms]), cls=cls, sea=sea, origins=np.array(origins),
                            tr=np.array(tr)[:6], crs=str(crs), ok=np.array([i in out for i in range(len(ms))]),
                            scenes=np.array([s['name'] for s in scenes]))
        del bands


if __name__ == '__main__':
    main()
