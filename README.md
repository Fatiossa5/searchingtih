# Searchingtih

**Türkçe** | [English](README.en.md)

Nesne tespiti veri setlerini (YOLO, COCO, Pascal VOC, CreateML, CSV, TFRecord) **yalnızca etiket dosyalarını okuyarak** analiz eden, doğrulayan ve
gerekçeli öneriler üreten masaüstü/komut satırı aracı.

**[⬇ Windows ve Linux uygulamasını indir](https://github.com/Fatiossa5/searchingtih/releases/latest)** — Python kurulumu gerekmez.

![Sonuçlar ekranı](docs/images/results_tr.png)

## Ekran görüntüleri

> Görüntüler sentetik bir trafik veri setiyle alınmıştır (980 etiket dosyası, 8 sınıf, birkaç bilinçli etiket hatası).

| Basit Analiz | Algoritmalar |
|---|---|
| ![Basit Analiz: eğitim önerileri ve sınıf bazında görsel/etiket sayıları](docs/images/basic_tr.png) | ![Algoritma seçimi ve parametreler](docs/images/algorithms_tr.png) |

| Doğrulama |
|---|
| ![Doğrulama: hatalı etiket satırları dosya ve satır numarasıyla](docs/images/validation_tr.png) |

## Amaç ve temel ilke

Searchingtih eğitimden önce veri setindeki sorunları (bozuk etiketler, sınıf dengesizliği, split'ler arası
sızıntı, küçük nesneler, konum yanlılığı vb.) bulmak için tasarlanmıştır.

- Okunan dosyalar yalnızca şunlardır: etiket/açıklama dosyaları (bkz. [Desteklenen etiket formatları](#desteklenen-etiket-formatları)),
  `classes.txt` ve `data.yaml` (`data.yml`, `dataset.yaml`, `dataset.yml` de kabul edilir).
- **Görsel dosyaları asla açılmaz.** Görsellerden yalnızca *dosya adları* klasör listesinden alınır
  (etiketi olmayan görseli / görseli olmayan etiketi bulmak için); bu da kapatılabilir
  (`--no-image-check` veya ayarlar).
- YAML yalnızca `yaml.safe_load` ile okunur; klasör taraması veri seti kökünün dışına çıkmaz
  (sembolik bağlantı / junction izlenmez).

Bu ilkenin sonucu olarak araç piksel içeriği, görsel kalitesi veya gerçek çözünürlük hakkında bir şey bilemez
(bkz. [Bilinen sınırlamalar](#bilinen-sınırlamalar)).

## Desteklenen klasör yapıları

İki yerleşim desteklenir (klasör adları büyük/küçük harf duyarsız eşleşir):

```text
Split önce (Roboflow tarzı)        Tür önce (Ultralytics tarzı)
veri_seti/                         veri_seti/
├── data.yaml / classes.txt        ├── data.yaml / classes.txt
├── train/                         ├── images/
│   ├── images/                    │   ├── train/
│   └── labels/                    │   └── val/
├── valid/                         └── labels/
│   ├── images/                        ├── train/
│   └── labels/                        └── val/
└── test/        (isteğe bağlı)
```

- Split adları: `train` / `training`, `valid` / `val` / `validation`, `test` / `testing`.
- `test` split'i yoksa bu yalnızca bilgi notudur; `train` veya `valid` eksikse uyarı verilir.
- Split klasöründe `labels/` yoksa etiketler doğrudan split klasöründe aranır; iki yerleşim karışık da olabilir.
- Sınıf adları önceliği: `classes.txt` → `data.yaml` içindeki `names` (liste veya `{id: ad}` sözlüğü) →
  hiçbiri yoksa etiketlerden çıkarılır (`class_0`, `class_1` … yer tutucu adlarla).

## Desteklenen etiket formatları

Format otomatik algılanır. Veri setinde YOLO `.txt` etiketi varsa YOLO kullanılır; yoksa aşağıdaki formatlar
sırayla aranır. Hepsi içeride YOLO koordinatlarına (normalize merkez/boyut) çevrilir, böylece tüm analizler,
algoritmalar ve rapor aynı şekilde çalışır. Kullanılan format Veri Setleri sayfasında ve raporda yazar.

| Format | Dosyalar | Not |
|---|---|---|
| YOLO | `labels/*.txt`, `data.yaml` / `classes.txt` | Yerel format |
| Pascal VOC | Görsel başına bir `.xml` (split klasöründe ya da `annotations/` içinde) | Sınıf adları XML'den; `classes.txt` varsa sırası ondan alınır |
| COCO | `_annotations.coco.json` (split başına bir `.json`) | Sınıf adları `categories` içinden; Roboflow'un boş üst kategori girdisi atlanır |
| CreateML | `_annotations.createml.json` | Dosyada görsel boyutu yok; kutular varsayılan **640×640** ile ölçeklenir (`load.createml_image_size` ayarı) ve uyarı verilir |
| TensorFlow CSV | `_annotations.csv` (`filename,width,height,class,xmin,ymin,xmax,ymax`) | Sınıfı boş satır = arka plan görseli |
| TFRecord | `*.tfrecord` + `*label_map.pbtxt` | Kayıtlardaki gömülü görsel baytları çözülmez, yalnızca etiket alanları okunur |

- Split klasör yapısı YOLO ile aynıdır (`train/`, `valid/`, `test/`); Roboflow dışa aktarımları doğrudan açılır.
- Çok görselli dosyalarda (COCO, CreateML, CSV, TFRecord) bulgular görsel adı ve görseldeki nesne sırasıyla gösterilir;
  okunamayan kayıtlar dosya adı ve kayıt/satır numarasıyla listelenir.
- XML dosyaları `DOCTYPE`/`ENTITY` içeriyorsa güvenlik gereği okunmaz; çok görselli dosyalar için boyut sınırı
  `load.max_annotation_file_bytes` ayarıdır (varsayılan 512 MB, en fazla 2 GB).

## Özellikler

- **Doğrulama:** bozuk satırlar, bilinmeyen sınıf kimliği, `[0, 1]` dışındaki koordinatlar, sıfır/negatif
  boyut, görsel kenarını aşan kutular, birebir ve neredeyse aynı kutular (yüksek IoU, aynı sınıf), çelişen
  etiketler (yüksek IoU, farklı sınıf), hiç kullanılmayan sınıflar, boş etiket dosyaları (arka plan görselleri),
  eşleşmeyen etiket/görsel adları. Ultralytics'in eğitimde sessizce atlayacağı görseller ayrıca sayılır.
- **Dağılım:** sınıf ve split dağılımları, dengesizlik oranı, görsel başına kutu sayısı, split'ler arası
  dağılım farkı.
- **Konum ve boyut:** kutu merkezlerinin konum yanlılığı, küçük/çok küçük nesne oranları, boyut ve en-boy
  oranı dağılımları (piksel değerleri için bkz. çözünürlük sınırlaması).
- **Sızıntı ve kopya:** etiket *içeriğinden* imza çıkarılarak farklı split'lerdeki aynı etiket dosyaları
  (olası sızıntı) ve aynı split içindeki kopyalar bulunur; kesin ve kaba (yuvarlanmış) eşleşme düzeyleri,
  ayrıca split'ler arası aynı dosya adları. Görseller karşılaştırılmaz.
- **Seçilebilir ML algoritmaları** (etiket özellikleri üzerinde; liste için `python -m searchingtih algorithms`):

  | Kimlik | Algoritma | Ne işe yarar |
  |---|---|---|
  | `kmeans` | K-Means | Kutu boyutlarını IoU'ya göre kümeler; anchor tabanlı modellerde (YOLOv5/v7) anchor önerisi, anchor'suz modellerde (YOLOv8/11) boyut çeşitliliği. |
  | `density` | DBSCAN / HDBSCAN | Küme sayısını kendisi bulur; sabit kamera, yol, üretim bandı gibi setlerde konum yoğunluklarını gösterir. |
  | `isolation_forest` | Isolation Forest | Boyutu, şekli veya konumu diğerlerinden çok farklı, muhtemelen hatalı kutuları bulur. |
  | `lof` | Local Outlier Factor | Kendi sınıfındaki kutulara göre boyutu/şekli tutarsız kutuları bulur. |
  | `pca` | PCA | Görselleri etiket özelliklerine göre hızlı ve deterministik olarak 2B haritada gösterir. |
  | `tsne` | t-SNE | Benzer etiket içerikli görselleri 2B haritada toplar (örneklemle çalışır). |
  | `umap` | UMAP | t-SNE benzeri, daha hızlı 2B harita; isteğe bağlı `umap-learn` paketi gerekir. |
  | `gmm` | Gaussian Mixture | Aynı sınıfın birkaç farklı ölçekte (yakın/uzak) görüldüğünü ortaya çıkarır. |

  Varsayılan seçim: `kmeans`, `isolation_forest`, `lof`, `pca`. Parametreler ve tohum (seed) ayarlardan
  değiştirilebilir. Bir algoritma hata verirse (ör. paket kurulu değilse) diğerleri çalışmaya devam eder.
- **Öneri motoru:** her öneri bir önem düzeyi, kategori (veri kalitesi, sızıntı, split'ler, denge, boyut,
  konum, arka plan, aykırı değerler), **gerekçe** ve ilgili dosya listesi taşır. Eşikler
  `searchingtih/core/advisor/rules.yaml` dosyasındadır.
- **Model ve parametre önerisi:** YOLO11 (veya YOLOv8) model boyutu, `imgsz`, batch (GPU belleği
  verilirse kesin değer, verilmezse aralık), epoch aralığı, patience ve varsayılandan farklı Ultralytics
  argümanları; her karar gerekçesiyle gösterilir. Bu öneriler kural tabanlı bir **başlangıç noktasıdır**,
  en iyi sonucun garantisi değildir.
- **HTML rapor:** tek dosya, çevrimdışı açılır; Türkçe veya İngilizce.
- **Çoklu set karşılaştırma:** birden çok veri seti genel değerler, sınıf dağılımları ve dağılım farkları
  (Jensen-Shannon) açısından karşılaştırılır. Sınıflar kimlikle değil **adla** eşleştirilir; eş anlamlılar
  (`pedestrian=person`) tanımlanabilir.
- **Arayüz dili:** Türkçe ve İngilizce (GUI, rapor ve CLI).

## Kurulum

Gereksinim: **Python 3.10 veya üzeri**.

Windows (PowerShell):

```powershell
cd <proje-klasörü>
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[gui]"
# İsteğe bağlı: UMAP algoritması (numba da kurulur)
python -m pip install -e ".[gui,umap]"
```

Linux / macOS:

```bash
cd <proje-klasörü>
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[gui]"
# İsteğe bağlı: UMAP algoritması
python -m pip install -e ".[gui,umap]"
```

- `[gui]` masaüstü arayüzü için PySide6'yı kurar. Yalnızca komut satırı gerekiyorsa `pip install -e .`
  yeterlidir.
- Alternatif: `python -m pip install -r requirements.txt` (GUI dahil bağımlılıklar; paket kurulmaz,
  komutlar proje klasöründen `python -m searchingtih …` ile çalıştırılır).
- Geliştirme için: `python -m pip install -e ".[gui,dev]"` veya `-r requirements-dev.txt` (pytest).

## Çalıştırma

### Masaüstü arayüzü (GUI)

```bash
python -m searchingtih
```

Argümansız çalıştırma arayüzü açar (PySide6 kurulu değilse yardım metni yazdırılır). Sol menü:
Veri Setleri, Basit Analiz, Doğrulama, Algoritmalar, Sonuçlar, Karşılaştır, Raporlar. Analiz arka planda çalışır ve
iptal edilebilir; ayarlar penceresinden JSON ayar dosyası yüklenip kaydedilebilir.

### Komut satırı (CLI)

Paket kurulduysa `python -m searchingtih` yerine `searchingtih` komutu da kullanılabilir.

```bash
python -m searchingtih --version
python -m searchingtih algorithms [--lang tr|en]       # algoritmaları ve açıklamalarını listeler
python -m searchingtih analyze <veri_seti> [seçenekler]
python -m searchingtih compare <set1> <set2> [...] [seçenekler]
```

`analyze` seçenekleri:

| Seçenek | Açıklama |
|---|---|
| `--out DOSYA` | Rapor dosyası (varsayılan: çalışılan klasörde `<veri_seti>_report.html`) |
| `--lang {tr,en}` | Rapor dili (varsayılan `tr`) |
| `--config DOSYA` | JSON ayar dosyası (bkz. `--save-config`) |
| `--save-config DOSYA` | Geçerli ayarları JSON olarak yazar (yalnızca analiz başarılı olursa) |
| `--algorithms a,b,…` | Virgülle ayrılmış algoritma kimlikleri; `none` algoritmaları atlar |
| `--image-size GxY` | Gerçek görsel çözünürlüğü, ör. `1920x1080` |
| `--imgsz N` | Planlanan eğitim boyutu (varsayılan 640) |
| `--gpu-vram GB` | GPU belleği (batch önerisi için) |
| `--balance {median,half_max,ratio}` | Sınıf dengeleme hedefi |
| `--no-image-check` | Görsel dosya adlarını karşılaştırmaz |
| `--no-leakage` | Sızıntı analizini atlar |
| `--quiet` | İlerleme çıktısı yazmaz |

`compare` seçenekleri:

| Seçenek | Açıklama |
|---|---|
| `paths` | İki veya daha fazla veri seti kök klasörü |
| `--out DOSYA` | Rapor dosyası (varsayılan: `comparison_report.html`) |
| `--alias AD=HEDEF` | Sınıf eş anlamlısı, ör. `pedestrian=person` (tekrarlanabilir) |
| `--image-size GxY` | Tüm setler için gerçek görsel çözünürlüğü, ör. `1920x1080` |
| `--lang {tr,en}` | Rapor dili |
| `--quiet` | İlerleme çıktısı yazmaz |

`compare` algoritmaları çalıştırmaz ve varsayılan ayarları kullanır (`--config` almaz); `--image-size`
verilmezse piksel değerleri 640×640 varsayımına dayanır.

Örnekler:

```bash
python -m searchingtih analyze D:/data/cars --out cars_report.html
python -m searchingtih analyze D:/data/cars --lang en --image-size 1920x1080 --gpu-vram 8 \
    --algorithms kmeans,isolation_forest,lof,pca --balance median
python -m searchingtih compare D:/data/setA D:/data/setB --alias pedestrian=person
```

Çıkış kodları: `0` başarılı, `1` kullanıcı hatası (ör. bilinmeyen algoritma, yazılamayan çıktı),
`2` hatalı kullanım. Rapor, veri seti klasörünün içine veya ayar dosyasının üzerine yazılamaz.

## Ayar dosyası

Tüm ayarlar tek bir JSON dosyasında tutulabilir (bölümler: `load`, `validation`, `distribution`,
`geometry`, `leakage`, `advisor`, `algorithms`, `run_leakage`):

```bash
python -m searchingtih analyze <veri_seti> --save-config ayarlar.json   # mevcut ayarları kaydet
python -m searchingtih analyze <başka_set> --config ayarlar.json        # tekrar kullan
```

Komut satırında açıkça verilen seçenekler dosyadaki değerleri geçersiz kılar. Bilinmeyen alanlar ve
geçersiz değerler reddedilir. Aynı dosya GUI'deki ayarlar penceresinden de yüklenip kaydedilebilir.

## Testler

```powershell
# Windows
.venv\Scripts\python -m pytest
```

```bash
# Linux / macOS
.venv/bin/python -m pytest
```

Testler `tests/fixtures/synthetic.py` ile sentetik veri setleri üretir; gerçek veri seti gerekmez.

## Masaüstü uygulaması (Windows / Linux)

Hazır derlenmiş sürümler [Releases](https://github.com/Fatiossa5/searchingtih/releases/latest) sayfasındadır.

**Windows:** `Searchingtih-vX.Y.Z-windows-x64.zip` dosyasını çıkarıp `Searchingtih\Searchingtih.exe`
dosyasını çalıştırın.

**Linux** (x86_64, glibc 2.35+: Ubuntu 22.04, Debian 12, Fedora 36 ve sonrası):

```bash
tar -xzf Searchingtih-vX.Y.Z-linux-x86_64.tar.gz
./Searchingtih/Searchingtih          # başlat
./Searchingtih/install.sh            # isteğe bağlı: uygulama menüsüne ekler (root gerekmez)
./Searchingtih/install.sh --remove   # menü kaydını kaldırır
```

`install.sh` menü kaydını ve ikonu yalnızca kullanıcı klasörüne (`~/.local/share`) yazar. Klasörü taşırsanız
betiği yeni yerinden tekrar çalıştırın. X11'de "Qt platform plugin xcb" hatası alırsanız eksik sistem
kütüphanesini kurun: `sudo apt install libxcb-cursor0` (Fedora: `sudo dnf install xcb-util-cursor`).

Kendiniz derlemek için (proje kökünden; Windows'ta GUI bağımlılıkları kurulu bir `.venv` gerekir, Linux
betiği `.venv` yoksa kendisi oluşturur):

```powershell
powershell -ExecutionPolicy Bypass -File packaging\build_app.ps1
```

```bash
bash packaging/build_app.sh
```

Çıktı `dist/Searchingtih/` klasörüdür (tek klasör, konsolsuz); Linux betiği ayrıca
`dist/Searchingtih-vX.Y.Z-linux-<mimari>.tar.gz` arşivini üretir. Her `vX.Y.Z` etiketinde GitHub Actions
iki platformu da derler, kısa bir açılış testi yapar ve dosyaları taslak bir release'e ekler.

## Proje yapısı ve katmanlar

```text
searchingtih/
├── core/          # analiz motoru (GUI/rapor bağımlılığı yok)
│   ├── discovery.py, class_names.py, parser.py, loader.py   # klasör bulma, sınıf adları, etiket okuma
│   ├── validation.py, distribution.py, geometry.py, leakage.py
│   ├── algorithms/  # seçilebilir ML algoritmaları + registry
│   ├── advisor/     # öneri kuralları, model önerisi, rules.yaml
│   ├── compare.py, pipeline.py, config.py, options.py
├── report/        # HTML rapor (Jinja2 şablonları, matplotlib grafikleri)
├── gui/           # PySide6 masaüstü arayüzü
├── i18n/          # tr.json / en.json çevirileri
└── cli.py         # komut satırı
tests/             # pytest testleri
packaging/         # PyInstaller spec ve derleme betiği
```

Bağımlılık yönü: `gui → report → core` ve `cli → report → core`. `core` hiçbir zaman `gui`, `PySide6`
veya `report` içe aktarmaz; `i18n` her katmanda kullanılabilir. Çekirdek kullanıcıya metin üretmez:
hata ve bulgular anahtar (`SearchingtihError(key, …)`, `Issue(code, …)`) olarak taşınır, GUI ve rapor
bunları `i18n` ile çevirir.

## Genişletme

### Yeni algoritma

1. `searchingtih/core/algorithms/` altında `Algorithm` alt sınıfı tanımlayan bir modül yazın ve
   `@register` ile işaretleyin (`id`, `order`, parametreler için `ParamSpec`, isteğe bağlı paket için
   `requires` / `pip_name`).
2. Modülü `searchingtih/core/algorithms/__init__.py` içinde içe aktarın (kayıt içe aktarmayla olur).
3. `tr.json` ve `en.json` dosyalarına `algo.<id>.name`, `algo.<id>.desc` ve `algo.<id>.finding`
   anahtarlarını, yeni parametreler için `param.<ad>` anahtarlarını ekleyin.
4. Test ekleyin (sentetik veri setiyle).

### Yeni öneri kuralı

1. `searchingtih/core/advisor/rules_quality.py` veya `rules_dataset.py` içinde `@rule("<kural_id>")` ile
   işaretlenmiş, `Recommendation` listesi döndüren bir fonksiyon yazın.
2. Eşikleri koda değil `rules.yaml` dosyasına koyun ve `ctx.rules[...]` ile okuyun.
3. Her iki dil dosyasına `rec.<code>` (mesaj) ve `rec.<code>.why` (gerekçe) anahtarlarını ekleyin.

## Bilinen sınırlamalar

- **Görseller açılmaz:** piksel içeriği, bulanıklık, pozlama, gerçek kopya görseller veya görsel
  çözünürlüğü tespit edilemez. Sızıntı/kopya tespiti yalnızca etiket içeriğine dayanır; etiketsiz (arka plan)
  görseller bu karşılaştırmaya girmez.
- **Çözünürlük:** gerçek çözünürlük verilmezse (`--image-size` veya ayarlar) piksel cinsinden değerler için
  **640×640 varsayılır**; raporda bu varsayım belirtilir.
- **Öneriler kural tabanlıdır:** model/parametre önerileri bir başlangıç noktasıdır; eğitim sonuçlarına
  göre doğrulanmalıdır.
- **Yalnızca nesne tespiti (kutu) etiketleri:** anlamsal segmentasyon maskeleri (`.png`) görsel dosyası olduğu için
  okunmaz; sınıflandırma (klasör yapısı) ve OCR (PaddleOCR) veri setleri kutu içermediğinden bu analizlerin kapsamı
  dışındadır.
- **PDF rapor yok**; yalnızca HTML rapor üretilir.
- **Windows Defender:** bir klasör ilk kez okunurken gerçek zamanlı tarama çok sayıda küçük etiket dosyası
  nedeniyle analizi belirgin biçimde yavaşlatabilir; sonraki çalıştırmalar daha hızlıdır.
- `umap` algoritması `umap-learn` kurulu değilse çalışmaz (raporda belirtilir).
- `rules.yaml` eşikleri yalnızca paket içindeki dosya düzenlenerek değiştirilebilir; CLI/ayar dosyası
  üzerinden başka bir kural dosyası verilemez.
- **Log dosyası:** masaüstü uygulaması uyarı ve hataları `~/.searchingtih/searchingtih.log` dosyasına yazar.

## Lisans

[MIT](LICENSE)
