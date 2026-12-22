# Searchingtih

**Türkçe** | [English](README.en.md)

Nesne tespiti veri setlerini (YOLO, COCO, Pascal VOC, CreateML, CSV, TFRecord) **yalnızca etiket dosyalarını okuyarak** analiz eden, doğrulayan ve
gerekçeli öneriler üreten masaüstü/komut satırı aracı.

**[⬇ Windows ve Linux uygulamasını indir](https://github.com/Fatiossa5/searchingtih/releases/latest)** — Python kurulumu gerekmez.

**Hızlı başlangıç**

1. Arşivi çıkarın ve `Searchingtih` klasöründeki uygulamayı açın (Windows: `Searchingtih.exe`, Linux: `./Searchingtih`).
2. Veri setinizin ana klasörünü (içinde `train/`, `valid/` ya da `images/`, `labels/` olan) pencereye sürükleyin.
3. **Analizi Başlat**'a basın; hazırlık puanı ve öneriler **Sonuçlar** sekmesinde açılır.

![Sonuçlar ekranı](docs/images/results_tr.png)

*Örnek: puan 88, ama 2 öncelikli öneri olduğu için düzey "Neredeyse hazır".*

## Ekran görüntüleri

> Görüntüler sentetik bir trafik veri setiyle alınmıştır (980 etiket dosyası, 8 sınıf, birkaç bilinçli etiket hatası).

| Basit Analiz | Algoritmalar |
|---|---|
| ![Basit Analiz: eğitim önerileri, eğitim komutu ve split bazında görsel/etiket sayıları](docs/images/basic_tr.png) | ![Algoritma seçimi ve parametreler](docs/images/algorithms_tr.png) |

| Doğrulama | Görüş ve Öneriler |
|---|---|
| ![Doğrulama: hatalı etiket satırları dosya ve satır numarasıyla](docs/images/validation_tr.png) | ![Görüş ve Öneriler: konu, yıldız, mesaj ve dosya eki](docs/images/feedback_tr.png) |

## Amaç ve temel ilke

Searchingtih eğitimden önce veri setindeki sorunları (bozuk etiketler, sınıf dengesizliği, split'ler arası
sızıntı, küçük nesneler, konum yanlılığı vb.) bulmak için tasarlanmıştır.

- Okunan dosyalar yalnızca şunlardır: etiket/açıklama dosyaları (bkz. [Desteklenen etiket formatları](#desteklenen-etiket-formatları)),
  `classes.txt` ve `data.yaml` (`data.yml`, `dataset.yaml`, `dataset.yml` de kabul edilir).
- **Görsel dosyaları asla açılmaz.** Görsellerden yalnızca *dosya adları* klasör listesinden alınır
  (etiketi olmayan görseli / görseli olmayan etiketi bulmak için); bu da kapatılabilir
  (`--no-image-check` veya Algoritmalar sayfası). Tek istisna veri setiyle ilgili değildir: **Görüş ve Öneriler**
  sayfasında kendi eklediğiniz görselin küçük önizlemesi gösterilir.
- YAML yalnızca `yaml.safe_load` ile okunur; klasör taraması veri seti kökünün dışına çıkmaz
  (sembolik bağlantı / junction izlenmez).
- **Veri seti klasörüne hiçbir şey yazılmaz:** rapor, JSON/CSV dışa aktarımı, bölme listeleri ve sonuç
  önbelleği her zaman veri setinin dışına yazılır; veri seti içini gösteren bir hedef reddedilir.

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
- Görsel ve etiket sayıları ayrı gösterilir: görseller dosya adlarından sayılır (açılmaz). Çok görselli
  dosyalarda "etiket dosyası" sayısı, dosyadaki görsel kaydı sayısıdır.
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

  Varsayılan seçim: `kmeans`, `isolation_forest`, `lof`, `pca`. Parametreler ve tohum (seed) Algoritmalar
  sayfasından değiştirilebilir. Bir algoritma hata verirse (ör. paket kurulu değilse) diğerleri çalışmaya devam eder.
- **Öneri motoru:** her öneri bir düzey (öncelikli, geliştirilebilir, bilgi), kategori (veri kalitesi, sızıntı,
  split'ler, denge, boyut, konum, arka plan, aykırı değerler), gözlem, ne yapılabileceğini söyleyen **öneri**,
  **gerekçe** ve ilgili dosya listesi taşır. Eşikler
  `searchingtih/core/advisor/rules.yaml` dosyasındadır.
- **Model ve parametre önerisi:** YOLO11 (veya YOLOv8) model boyutu, `imgsz`, batch (GPU belleği
  verilirse kesin değer, verilmezse aralık), epoch aralığı, patience ve varsayılandan farklı Ultralytics
  argümanları; her karar gerekçesiyle gösterilir. Bu öneriler kural tabanlı bir **başlangıç noktasıdır**,
  en iyi sonucun garantisi değildir. Basit Analiz ve Sonuçlar sayfalarındaki **Eğitim komutunu kopyala** düğmesi bu
  önerilerle hazır bir `yolo detect train …` komutunu panoya kopyalar (epoch = önerilen aralığın üst ucu;
  GPU belleği verilmediyse `batch=-1`). Kabuğun yorumlayabileceği karakter (`$ % ! ( ) & ; | < > ' "` vb.)
  içeren bir veri seti yolu yerine `DATASET_FOLDER/data.yaml` yer tutucusu yazılır; böyle bir değer içeren
  ayarlar komuta eklenmez.
- **Hazırlık puanı (0–100):** "Bu veri seti eğitime hazır mı?" sorusuna tek, açıklanabilir bir sayı. Puan
  100'den başlar; öncelikli, geliştirme ve bilgi amaçlı öneriler, geçersiz kutular, eğitimde atlanacak dosyalar,
  sınıf dengesizliği, az örnekli sınıflar, sızıntı, split dağılım farkı, eksik `valid` split'i ve az görsel
  her biri üst sınırlı bir ceza düşer. Düzeyler: Eğitime hazır (≥ 85), Neredeyse hazır (≥ 65), Biraz daha
  iyileştirilebilir (≥ 40), Önce düzeltme gerekiyor; öncelikli bir öneri varsa düzey en fazla "Neredeyse hazır" olur.
  Tüm ağırlıklar ve eşikler `rules.yaml` dosyasının `readiness:` bölümündedir. Puan ve nedenleri Sonuçlar
  sayfasında, geçmiş listesinde, CLI çıktısında, JSON dışa aktarımında ve HTML raporun başında görünür.
- **Son analizden bu yana:** aynı veri seti daha önce analiz edildiyse Sonuçlar sayfası etiket dosyası, nesne,
  sınıf ve hatalı satır sayılarındaki değişimi, çözülen/yeni önerileri ve hazırlık puanı farkını gösterir.
  Sınıflar kimlikle değil adla eşleştirilir (yeniden dışa aktarımda numaralar değişebilir).
- **Model tahminleriyle etiket hatası avı (görselsiz):** eğittiğiniz modeli Ultralytics ile
  `save_txt=True save_conf=True` seçenekleriyle çalıştırın; oluşan `labels/` klasöründeki tahminler
  (`sınıf x_merkez y_merkez genişlik yükseklik güven`) etiketlerle dosya adına göre eşleştirilir ve şu türlerde şüpheli etiketler
  şüphe puanına göre sıralanır: **eksik etiket** (hiçbir kutuyla eşleşmeyen güvenli tahmin), **yanlış sınıf**,
  **hatalı kutu konumu** (aynı sınıfla zayıf örtüşme) ve **fazla/şüpheli etiket** (hiçbir tahminin
  örtüşmediği kutu). Varsayılanlar: en düşük güven 0,5, eşleşme IoU 0,5. Arayüzde Doğrulama sayfasında,
  komut satırında `predictions` komutuyla çalışır.
- **Sızıntısız, sınıf dengeli bölme önerisi:** kopya etiket grupları ve aynı adlı dosyalar her zaman aynı
  split'e düşecek şekilde, sınıf paylarını dengeleyen (gruplara uyarlanmış iteratif katmanlama) yeni bir
  train/val/test dağılımı önerir; önce/sonra sızıntı grubu sayısı ve en büyük sınıf payı sapması gösterilir.
  Veri seti **taşınmaz ve değiştirilmez**: `train.txt` / `val.txt` / `test.txt` (mutlak görsel yolları) ve
  bunlara işaret eden bir `data.yaml`, veri setinin **dışındaki** bir klasöre yazılır. Arayüzde Basit Analiz
  sayfasında, komut satırında `split` komutuyla çalışır.
- **JSON / CSV dışa aktarma:** betik, CI veya Excel için. JSON tek bir özet dosyasıdır (sabit anahtar
  sırası, `NaN` → `null`); CSV klasörü `findings.csv`, `class_distribution.csv`, `split_summary.csv`,
  `recommendations.csv`, `leakage_groups.csv`, `size_buckets.csv` ve algoritma tablolarını içerir. CSV'ler
  Excel'in Türkçe karakterleri doğru göstermesi için BOM'lu UTF-8'dir; `= + - @` ile başlayan hücreler
  formül olarak çalışmasın diye başına `'` eklenir. Arayüzde Raporlar sayfasında, komut satırında
  `analyze --json DOSYA --csv KLASÖR` ile.
- **HTML rapor:** tek dosya, çevrimdışı açılır; Türkçe veya İngilizce. Sade tutulur: üstte hazırlık puanı ve temel
  sayılar, ardından her konu için tek satır (ne bulundu, hangi sınıflar, ne yapmalı). Tam açıklamalar, gerekçeler,
  dosya listeleri ve tablolar tıklanınca açılır. Açık / koyu / sistem teması rapordan değiştirilir; grafikler de
  temaya uyar.
- **Çoklu set karşılaştırma:** birden çok veri seti genel değerler, sınıf dağılımları ve dağılım farkları
  (Jensen-Shannon) açısından karşılaştırılır. Sınıflar kimlikle değil **adla** eşleştirilir; eş anlamlılar
  (`pedestrian=person`) tanımlanabilir.
- **Arayüz dili:** Türkçe ve İngilizce (GUI, rapor ve CLI).

## Kaynak koddan kurulum

Hazır uygulamayı indirdiyseniz bu bölümü atlayın. Komut satırı ve UMAP algoritması hazır uygulamada yoktur; onlar
için buradan kurun. Gereksinim: **Python 3.10 veya üzeri**.

```bash
git clone https://github.com/Fatiossa5/searchingtih.git
```

Windows (PowerShell):

```powershell
cd searchingtih
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[gui]"
# İsteğe bağlı: UMAP algoritması (numba da kurulur)
python -m pip install -e ".[gui,umap]"
```

Linux / macOS:

```bash
cd searchingtih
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

Argümansız çalıştırma arayüzü açar (PySide6 kurulu değilse yardım metni yazdırılır).

- **Sekmeler (üst çubuk):** Veri Setleri, Basit Analiz, Doğrulama, Algoritmalar, Sonuçlar, Karşılaştır, Raporlar.
- **Başlangıç:** hiç veri seti yokken karşılama ekranı açılır; klasör `+` ya da **Veri Seti Yükle** düğmesiyle, `Ctrl+O` ile ya da
  pencereye **sürükle-bırak** ile eklenir. Sonuç sayfaları, gösterilecek bir şey yokken ne yapılacağını
  söyleyen bir boş durum gösterir (klasör ekle / analiz et).
- **Geçmiş (sol liste):** analiz edilen setler oturumlar arasında hatırlanır. Her satırda özet
  (görsel, etiket dosyası ve sınıf sayısı, hazırlık puanı) ve son analiz tarihi yazar. Sağ tık menüsü: **Yeniden analiz et**,
  **Klasörü aç**, **Yolu kopyala**, **Listeden kaldır** (kayıtlı sonucu da siler).
- **Arka planda analiz:** analiz ayrı bir süreçte (process) çalışır, bu yüzden büyük veri setlerinde de pencere
  takılmaz; sonuç önbelleğe de o süreçte yazılır. Analiz animasyonundaki **Arka planda
  sürdür** düğmesiyle (ya da Ayarlar'da animasyon kapatılarak) pencere kullanılmaya devam edilir; ilerleme
  üst çubukta ve geçmiş satırında görünür. Analiz bitince sağ üstten kısa süreli bir bildirim
  ("Sonuçları göster") kayarak gelir; pencere arkadaysa görev çubuğunda uyarı verilir. `Esc` analizi iptal eder.
- **Algoritma seçimi:** her algoritma bir karttır; kartın herhangi bir yerine tıklamak onu seçer ya da
  seçimi kaldırır ve parametrelerini gösterir. Kartta ne zaman işe yaradığı ve bir bulgusunun ne anlama geldiği
  yazar; paketi kurulu olmayan algoritmada kurulum komutu gösterilir. Kartlar, parametreler ve **Analizi Başlat**
  düğmesi tek ekrana sığar; düğme küçük pencerede de altta sabit kalır.
- **Sonuçlar sayfası:** üstte hazırlık puanı (halka), puanı en çok düşüren nedenler, nesne boyutu payları ve temel
  sayılar; altında sınıf dağılımı (halka / çubuk), algoritmaların bulgu sayısı ve süresi ile sonuç tablosu. En altta
  sekmeler vardır: Öneriler, Model önerisi, Konum ve boyut, Görsel başına nesne sayısı, Veri sızıntısı. Önerilerdeki
  dosya adına tıklamak dosyayı klasörde gösterir; dosya listesi kopyalanabilir veya dışa aktarılabilir.
- **Tablolar:** bulgu tablolarında sağ tık ile **Satırı kopyala**, **Dosya yolunu kopyala**, **Klasörde göster**.
  Doğrulama sayfasında dosya adı/açıklamada arama, bulgu kodu, önem düzeyi ve split filtreleri bulunur;
  filtrelenmiş satırların tamamı CSV olarak ya da dosya listesi (`.txt`, satır başına bir dosya) olarak
  dışa aktarılabilir.
- **Sınıf ayrıntısı:** Basit Analiz sayfasında bir sınıf satırına çift tıklamak o sınıfın split'lere göre
  sayılarını, kutu boyutlarını, boyut gruplarını, kenar/konum istatistiklerini, nesne merkezi ısı haritasını
  ve doğrulama bulgularını tek pencerede gösterir.
- **Ayarlar:** analiz ayarlarının tamamı (kontroller, eşikler, algoritmalar, JSON ayar dosyası yükleme/kaydetme)
  **Algoritmalar** sayfasında tek yerdedir. Sağdan açılan Ayarlar paneli (dişli simgesi, `Ctrl+,`) yalnızca arayüz tercihlerini içerir:
  tema (açık / koyu / sistem; üst çubuktaki güneş–ay–ekran düğmesiyle de değişir), dil, analiz sırasında
  ortadaki animasyonu göster (kapalıysa analiz doğrudan arka planda çalışır) ve animasyonları azalt. Değişiklikler seçildiği anda uygulanır; onay düğmesi yoktur.
  Windows'ta pencere başlık çubuğu da seçilen temanın rengini alır. Arayüzün renkleri, ölçüleri ve
  animasyonları `docs/ARAYUZ.md`
  dosyasındadır.
- **Görüş ve Öneriler:** sağ üstteki konuşma balonu simgesi (`Ctrl+8`) geri bildirim sayfasını açar: konu, bölüm,
  yıldız, mesaj ve en fazla 5 dosya (her biri 10 MB; seçerek, sürükleyerek ya da yapıştırarak). **Gönder**, mesajı ve
  dosyaları internet üzerinden doğrudan geliştiriciye iletir; başka bir program açılmaz. Yalnızca sayfada
  girdikleriniz, eklediğiniz dosyalar (toplam en çok 17 MB) ve uygulamanın sürümü gönderilir; **Gönder**'e basmadan
  hiçbir şey gönderilmez. İletim, bir Google Apps Script betiğiyle yapılır (`packaging/feedback_service/Code.gs`).
  Ad ve e-posta isteğe bağlıdır; e-posta yalnızca size yanıt vermek içindir. Yapıştırılan ekran
  görüntüleri `~/.searchingtih/feedback` klasöründe tutulur; bir günden eski olanlar uygulama açılırken silinir.
  Tasarım: `docs/GORUS_ONERILER.md`.

Klavye kısayolları:

| Kısayol | İşlev |
|---|---|
| `Ctrl+O` | Veri seti klasörü ekle |
| `F5` | Seçili seti analiz et |
| `Ctrl+E` | HTML rapor oluştur (Karşılaştır sekmesinde karşılaştırma raporu) |
| `Ctrl+,` | Ayarlar |
| `Ctrl+1` … `Ctrl+7` | Sekmeler (soldan sağa) |
| `Ctrl+8` | Görüş ve Öneriler |
| `Esc` | Çalışan analizi iptal et |

#### Sonuç önbelleği

Arayüz her analizin sonucunu kullanıcı veri klasöründe saklar (Qt `AppLocalDataLocation` altında `cache/`;
Windows'ta `%LOCALAPPDATA%\Searchingtih\cache`, Linux'ta genellikle `~/.local/share/Searchingtih/cache`).

- Bir set yeniden açıldığında dosyaları değişmediyse sonuç **yeniden analiz yapılmadan** önbellekten gösterilir.
  "Değişmedi" kararı araç sürümü, ayarlar ve veri seti kökündeki dosya listesinden alınan bir özete dayanır:
  görsel olmayan dosyaların boyutu ve değişiklik zamanı, görsellerin **yalnızca adı** (görseller açılmaz,
  boyutları bile okunmaz).
- Dosyalar değiştiyse set geçmişte "Dosyalar değişti" olarak işaretlenir ve sonuç sayfaları güncel olmadığını
  söyler; tıklamak yeniden analiz eder (uygulama açılırken seçili olan set kendiliğinden yeniden analiz edilir).
  Eski sonuç "Son analizden bu yana" karşılaştırması için kullanılır.
- Biçim JSON + sıkıştırılmış `.npz` dizileridir (`allow_pickle=False`); **pickle kullanılmaz**. Bozuk kayıtlar
  sessizce silinip yeniden analiz edilir. En son kullanılan 30 set tutulur. Veri setine hiçbir şey yazılmaz.
- Önbellek yalnızca masaüstü arayüzündedir; komut satırı her seferinde analiz eder.

### Komut satırı (CLI)

Paket kurulduysa `python -m searchingtih` yerine `searchingtih` komutu da kullanılabilir.

```bash
python -m searchingtih --version
python -m searchingtih algorithms [--lang tr|en]       # algoritmaları ve açıklamalarını listeler
python -m searchingtih analyze <veri_seti> [seçenekler]
python -m searchingtih compare <set1> <set2> [...] [seçenekler]
python -m searchingtih predictions <veri_seti> <tahmin_klasörü> [seçenekler]
python -m searchingtih split <veri_seti> [seçenekler]
```

`analyze` raporu yazdıktan sonra hazırlık puanını ve puanı düşüren nedenleri de yazdırır.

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
| `--no-image-check` | Görsel dosya adlarını okumaz; görsel sayısı "–" görünür |
| `--no-leakage` | Sızıntı analizini atlar |
| `--json DOSYA` | Ayrıca makine tarafından okunabilir JSON özeti yazar |
| `--csv KLASÖR` | Ayrıca sonuç tablolarını bu klasöre CSV olarak yazar |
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

`predictions` seçenekleri (tahmin klasörü: Ultralytics `save_txt=True save_conf=True` çıktısındaki `labels/`):

| Seçenek | Açıklama |
|---|---|
| `--min-confidence X` | Bu güvenin altındaki tahminleri yok sayar (varsayılan 0.5) |
| `--match-iou X` | Aynı kutu sayılan IoU (varsayılan 0.5) |
| `--csv DOSYA` | Tüm bulguları CSV olarak yazar |
| `--limit N` | Ekrana yazılan bulgu sayısı (varsayılan 20) |
| `--lang {tr,en}` | Çıktı dili |

`split` seçenekleri:

| Seçenek | Açıklama |
|---|---|
| `--out KLASÖR` | `train.txt` / `val.txt` / `test.txt` ve `data.yaml` dosyalarını bu klasöre yazar (veri setinin dışında olmalı); verilmezse yalnızca özet yazdırılır |
| `--train`, `--val`, `--test` | Split payları (varsayılan 0.8 / 0.1 / 0.1; toplam 1 olmalı, `--test 0` test'siz) |
| `--seed N` | Eşit boyutlu grupların sırası için tohum (varsayılan 0) |
| `--overwrite` | `--out` içindeki mevcut liste dosyalarının üzerine yazar |
| `--lang {tr,en}` | Çıktı dili |

Örnekler:

```bash
python -m searchingtih analyze D:/data/cars --out cars_report.html
python -m searchingtih analyze D:/data/cars --lang en --image-size 1920x1080 --gpu-vram 8 \
    --algorithms kmeans,isolation_forest,lof,pca --balance median
python -m searchingtih analyze D:/data/cars --json cars.json --csv cars_tables
python -m searchingtih predictions D:/data/cars runs/detect/predict/labels --csv suspects.csv
python -m searchingtih split D:/data/cars --out D:/splits/cars --train 0.8 --val 0.1 --test 0.1
python -m searchingtih compare D:/data/setA D:/data/setB --alias pedestrian=person
```

Çıkış kodları: `0` başarılı, `1` kullanıcı hatası (ör. bilinmeyen algoritma, yazılamayan çıktı),
`2` hatalı kullanım. Rapor ve dışa aktarılan dosyalar veri seti (ve `predictions` için tahmin) klasörünün içine
veya ayar dosyasının üzerine yazılamaz.

## Ayar dosyası

Tüm ayarlar tek bir JSON dosyasında tutulabilir (bölümler: `load`, `validation`, `distribution`,
`geometry`, `leakage`, `advisor`, `algorithms`, `run_leakage`):

```bash
python -m searchingtih analyze <veri_seti> --save-config ayarlar.json   # mevcut ayarları kaydet
python -m searchingtih analyze <başka_set> --config ayarlar.json        # tekrar kullan
```

Komut satırında açıkça verilen seçenekler dosyadaki değerleri geçersiz kılar. Bilinmeyen alanlar ve
geçersiz değerler reddedilir. Aynı dosya arayüzde Algoritmalar sayfasından da yüklenip kaydedilebilir.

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
dosyasını çalıştırın. Bu dosya küçük bir başlatıcıdır: bir kez klasörünün içinden açıldıktan sonra masaüstüne
ya da başka bir yere taşınabilir veya kopyalanabilir, uygulamayı yine bulur. Uygulamanın kendisi `app\`
klasöründedir; `app\Searchingtih.exe` yanındaki `_internal` klasörü olmadan çalışmaz, bu yüzden onu tek başına
taşımayın. Uygulama dijital olarak imzalı olmadığından Windows ilk açılışta "Windows kişisel bilgisayarınızı korudu"
uyarısını gösterebilir: **Ek bilgi → Yine de çalıştır**. İndirdiğiniz dosyayı Releases sayfasındaki `SHA256SUMS.txt`
ile doğrulayabilirsiniz (`Get-FileHash <dosya>`).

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

Çıktı `dist/Searchingtih/` klasörüdür (tek klasör, konsolsuz; Windows'ta başlatıcı `Searchingtih.exe` ve
uygulama `app\` klasörü); Linux betiği ayrıca
`dist/Searchingtih-vX.Y.Z-linux-<mimari>.tar.gz` arşivini üretir. Her `vX.Y.Z` etiketinde GitHub Actions
iki platformu da derler, kısa bir açılış testi yapar ve dosyaları taslak bir release'e ekler.

## Proje yapısı ve katmanlar

```text
searchingtih/
├── core/          # analiz motoru (GUI/rapor bağımlılığı yok)
│   ├── discovery.py, class_names.py, parser.py, loader.py   # klasör bulma, sınıf adları, etiket okuma
│   ├── validation.py, distribution.py, geometry.py, leakage.py
│   ├── algorithms/  # seçilebilir ML algoritmaları + registry
│   ├── advisor/     # öneri kuralları, model önerisi, hazırlık puanı (readiness), önceki analizle fark (diff), rules.yaml
│   ├── predictions.py, split_suggest.py   # tahminlerle etiket hatası avı, sızıntısız bölme önerisi
│   ├── cache.py     # sonuç önbelleği (JSON + npz, pickle yok)
│   ├── compare.py, pipeline.py, config.py, options.py
├── report/        # HTML rapor (Jinja2 şablonları, öneri özeti (digest), matplotlib grafikleri), JSON/CSV dışa aktarma, eğitim komutu
├── gui/           # PySide6 masaüstü arayüzü
├── i18n/          # tr.json / en.json çevirileri
└── cli.py         # komut satırı
tests/             # pytest testleri
packaging/         # PyInstaller spec, derleme betikleri, geri bildirim betiği (feedback_service/)
docs/              # arayüz tasarım yönergeleri ve ekran görüntüleri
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
3. Her iki dil dosyasına `rec.<code>` (gözlem), `rec.<code>.tip` (öneri), `rec.<code>.why` (gerekçe) ile
   raporun tek satırı için `rec.<code>.short` (kısa başlık) ve `rec.<code>.do` (kısa eylem) anahtarlarını ekleyin;
   satırdaki etiketler `rec.<code>.chip` şablonundan gelir (`ne: ne kadar`).

## Bilinen sınırlamalar

- **Görseller açılmaz:** piksel içeriği, bulanıklık, pozlama, gerçek kopya görseller veya görsel
  çözünürlüğü tespit edilemez. Sızıntı/kopya tespiti yalnızca etiket içeriğine dayanır; etiketsiz (arka plan)
  görseller bu karşılaştırmaya girmez.
- **Çözünürlük:** gerçek çözünürlük verilmezse (`--image-size` veya Algoritmalar sayfası) piksel cinsinden değerler için
  **640×640 varsayılır**; raporda bu varsayım belirtilir.
- **Öneriler kural tabanlıdır:** model/parametre önerileri ve hazırlık puanı bir başlangıç noktasıdır;
  eğitim sonuçlarına göre doğrulanmalıdır.
- **Tahmin kontrolü şüphe listesidir, kesin hüküm değildir:** sonuçlar modelin kalitesine bağlıdır. Ultralytics
  hiç tespit olmayan görsel için dosya yazmadığından, tahmin dosyası olmayan etiket dosyaları ayrıca sayılır ve
  "fazla etiket" olarak raporlanmaz; tahmin dosyaları yalnızca YOLO metin biçiminde kabul edilir.
- **Bölme önerisi görsel yollarını klasör listesinden bulur:** görseli bulunamayan etiket dosyaları liste
  dosyalarına yazılmaz ve uyarı verilir; görsel klasörü yoksa liste yazılamaz. Kopya tespiti etiket içeriğine
  dayandığından, etiketleri farklı olan aynı görüntüler aynı gruba alınamaz.
- **Yalnızca nesne tespiti (kutu) etiketleri:** anlamsal segmentasyon maskeleri (`.png`) görsel dosyası olduğu için
  okunmaz; sınıflandırma (klasör yapısı) ve OCR (PaddleOCR) veri setleri kutu içermediğinden bu analizlerin kapsamı
  dışındadır.
- **PDF rapor yok**; yalnızca HTML rapor üretilir.
- **Windows Defender:** bir klasör ilk kez okunurken gerçek zamanlı tarama çok sayıda küçük etiket dosyası
  nedeniyle analizi belirgin biçimde yavaşlatabilir; sonraki çalıştırmalar daha hızlıdır.
- `umap` algoritması `umap-learn` kurulu değilse çalışmaz (raporda belirtilir). Hazır derlenmiş Windows/Linux
  uygulamasında bu paket yoktur; UMAP için Python kurulumunu kullanın.
- `rules.yaml` eşikleri (hazırlık puanı ağırlıkları dahil) yalnızca paket içindeki dosya düzenlenerek
  değiştirilebilir; CLI/ayar dosyası üzerinden başka bir kural dosyası verilemez.
- **Log dosyası:** masaüstü uygulaması uyarı ve hataları `~/.searchingtih/searchingtih.log` dosyasına yazar.

## Lisans

[MIT](LICENSE)
