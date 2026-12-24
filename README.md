# Mera Rehberi veri sitesi

Bu klasör, GitHub'daki **mera-rehberi-veri** deposunun içeriğidir (herkese açık depo; içinde yalnızca veri işi ve sayfalar var, uygulama kodu yok).

- Her sabah 06:30'da GitHub Actions, E.U. Copernicus Marine Service'ten dalga, su sıcaklığı ve akıntı tahminini alır.
- Sonuç ve sayfalar GitHub Pages'te yayınlanır: https://decaala-source.github.io/mera-rehberi-veri/
  - `deniz.json`, `akinti/<il>.json`: uygulamanın okuduğu deniz verisi
  - `kiyi/<enlem>_<boylam>.json`: kıyı tipi (kumsal, çakıllık, kayalık, mendirek), OpenStreetMap'ten, ayda bir
  - `dip/{z}/{x}/{y}.png`: deniz çayırı (yosunluk) ve kayalık resif olasılığı, Ege ve Akdeniz
  - `uydu/{z}/{x}/{y}.png`, `uydu/meralar.json`: uydudan sığ su tabanı (kum / koyu zemin), Copernicus Sentinel-2
  - `sev/{z}/{x}/{y}.png`, `sev/meralar.json`: derinlikten şev (dik iniş) karoları ve mera derinlik profili, EMODnet Bathymetry
  - `gizlilik.html`, `kvkk.html`, `kosullar.html`, `destek.html`: App Store'un istediği sayfalar

## Dosyalar
| Dosya | Ne işe yarar |
|---|---|
| `fetch_copernicus.py` | Copernicus'tan veriyi alıp JSON'a çeviren betik |
| `fetch_kiyi.py` | OpenStreetMap Türkiye dosyasından (Geofabrik) kıyı tipini alıp `kiyi/` klasörüne yazan betik (ayda bir, `kiyi.yml`) |
| `fetch_dip.py` | EMODnet MEDISEH modellerinden deniz çayırı ve kayalık resif karolarını (`dip/`) çizen betik (ayda bir, `kiyi.yml`) |
| `uydu_kiyi.py`, `uydu_dip.py`, `uydu_karo.py` | Sentinel-2 yaz görüntülerinden kıyı meralarının sığ su tabanını hesaplayıp `uydu/` karolarını yazan betikler. Elle çalıştırılır: `pip install mgrs rasterio pyproj scipy pillow`, `python uydu_dip.py meras.json --work is`, `python uydu_karo.py meras.json is uydu` (meras.json: uygulamadaki meraların id/lat/lng/sea listesi). Bütün kıyı için: `python uydu_kiyi.py ne_10m_admin_0_countries.geojson meras.json kiyi.json`, `python uydu_dip.py kiyi.json --work kiyi_is`, sonra `python uydu_karo.py meras.json is,kiyi_is uydu` |
| `sev_profil.py` | EMODnet derinlik verisinden (WCS, 1/16 dakika) şev karolarını ve mera yönünde derinlik profilini (`sev/meralar.json`: 5/10/20/30 m'ye kaç metrede inildiği, en dik iniş) hesaplar. GitHub Actions'ta çalışır (`sev.yml`, elle ya da betik değişince); bulut oturumu EMODnet'e erişemiyor. Girdi `sev_meralar.json` (deniz meraları id/lat/lng/sea/facing). Kaya tahmini denendi, DTM kıyıda kaba olduğu için bırakıldı |
| `test_core.py` | Betiğin hesaplarını dener (her çalışmada önce bu çalışır) |
| `points.json` | Hangi noktaların verisi alınacak (uygulamadan üretilir: `npm run sea-points`) |
| `site/` | Gizlilik, KVKK, koşullar, destek sayfaları (uygulama klasöründe `python scripts/build-site.py`) |
| `.github/workflows/deniz.yml` | Günlük işin ayarı |

## Kurulum (bir kez)
1. GitHub'da yeni, **Public** bir depo aç: adı `mera-rehberi-veri`.
2. Bu klasörün içeriğini depoya yükle.
3. Depoda **Settings > Secrets and variables > Actions > New repository secret** ile iki gizli değer ekle:
   - `COPERNICUSMARINE_SERVICE_USERNAME`: Copernicus kullanıcı adın
   - `COPERNICUSMARINE_SERVICE_PASSWORD`: Copernicus şifren
   Bu değerler yalnızca GitHub'da şifreli durur; dosyalara yazılmaz, kimse göremez.
4. **Settings > Pages > Build and deployment > Source**: "GitHub Actions" seç.
5. **Actions** sekmesinde "Deniz verisi" işini aç, **Run workflow** ile ilk kez elle çalıştır. 10-20 dakika sürer.

## Mera ya da sayfa metni değişince
Uygulama klasöründe `npm run sea-points` ve `python scripts/build-site.py` çalıştırılır; değişen `points.json` ve `site/` bu depoya yüklenir.
