# RHINOVA AI veri kartı

Rekonstrüksiyon yeni kişinin yalnızca kendi çekimlerini kullanır. Geliştirme sırasında model eğitimi yapılmadı. Aşağıdaki araştırma girdileri tek tek yerel olarak değerlendirildi. Organizasyonun gönüllü geliştirme seti bu çalışma klasörüne sağlanmadı. Jüri kişilerine ait hiçbir veri mevcut test sonuçlarına dahil edilmedi.

## Kullanılan araştırma örnekleri

| Kaynak | Kişi ve çekimler | Kullanım ve sınırlar |
|---|---|---|
| Lisa DeBruine ve Benedict Jones, Face Research Lab London Set, sürüm 5 | 001, 083, 173. Her yetişkin katılımcı için nötr ön, sol ve sağ çapraz olmak üzere 3 gerçek kamera görüntüsü. | CC BY 4.0. Katılımcılar orijinal ve düzenlenmiş görüntülerin araştırmada kullanılmasına ve araştırmanın sunumlarda anlatılmasına yazılı onay verdi. Kaynak yüzde benzerlik, demografik özellik veya kişisel fiziksel ölçek doğruluğu için referans sunmuyor. [Veri, yazarlar ve izinler](https://figshare.com/articles/dataset/Face_Research_Lab_London_Set/5047666) |
| Digital Reality Lab, HSRD-100 | HSR0040-Body-004. Poz A05, F06 ve B04 kameralarının gerçek JPEG fotoğraflarıyla oluşturulur. Eşzamanlı taramadan türetilmiş 99.994 üçgenli LOD1 nesnesi geometri değerlendirmesi içindir. | CC BY 4.0. Sağlayıcı, katılımcıların veri toplama için bilgilendirilmiş onam verdiğini belirtir ve araştırma-geliştirme kullanımını açıklar. Kaynak lisansı ve kapsamı uyarınca biyometrik kimlik doğrulama, tanı, gözetim uygulanmaz. Tarama yüzeye uzaklık hesabında kullanılır. Rekonstrüksiyon girdileri üç orijinal fotoğraftır. [Kaynak ve etik koşullar](https://huggingface.co/datasets/digitalrealitylab/HSRD-100) |
| Collin Gros ve Jeremy Straub, *Video Recordings of Male Face and Neck Movements*, 2019 | 5 numaralı katılımcının parlak ve orta aydınlatma altındaki iki kesintisiz 4K kaydı. Parlak çekimden üç JPEG kare alınır. Diğer çekimin ilk 240 karesi 8,008 saniyelik kesintisiz videoyu oluşturur. | Mendeley Data CC BY 4.0. NDSU etik kurulu tarafından onaylanan protokolde yetişkin katılımcılar poz verdi. Yüz görüntüleri yalnızca yerel teknik değerlendirmede işlendi. Bir klip 960×540 çözünürlüğe indirildi ve sesi çıkarıldı. [Veri ve lisans](https://data.mendeley.com/datasets/xgg8xcscr5/1) · [Çekim protokolü](https://doi.org/10.3390/data4030130) |

London kişileri uygulama geliştirme ve regresyon kümesidir. HSRD çekimi ayrı bir veri kaynağından dış referans karşılaştırmasıdır. London profil örnekleri, ayrıca çalıştırılabilen ±90° değerlendirmede kullanılır. Aynı kişinin farklı açıları veya farklı videolarından gelen kareler ayrı kişilermiş gibi sayılmaz. Gönüllülerle yeni bir saha çalışması gerçekleştirilmedi. Sabit stüdyo kameralarında alınan sonuçlar ev ışığı, çocuklar, farklı telefonlar ve kapanmalar için genellenemez.

### Tekrar çalıştırma

Proje kökünden aşağıdaki komutlar yalnızca seçilen ve özeti doğrulanan ZIP üyelerini indirir. İndirme isteğe bağlıdır. İlk çalıştırma internet gerektirir. Kaynak fotoğraflar, tarama ve hesaplanan kişiler arşiv dışı tutulan `runtime/` dizinine yazılır.

```sh
.venv/bin/python scripts/fetch_benchmark_data.py london
.venv/bin/python scripts/fetch_benchmark_data.py hsrd
.venv/bin/python -m pytest -q tests/test_preprocessing.py
.venv/bin/python -m benchmarks.scan_reference

# İki gerçek kaydın yaklaşık 415 MB sıkıştırılmış kaynağı isteğe bağlıdır.
.venv/bin/python scripts/fetch_benchmark_data.py motion
.venv/bin/python -m benchmarks.real_video
.venv/bin/python -m pytest -q tests/test_real_video_api.py
```

Referans deneyi 468 kişiselleştirilmiş yüz noktasının ve 28 burun noktasının, taramanın görünür baş bölgesindeki gerçek üçgenlere en kısa uzaklığını ölçer. Birim tarama ölçeğindeki milimetredir. Eşleşme için bağımsız tarama render'ında göz, ağız, alın ve çene üzerinde 18 referans noktası algılanır. Öteleme, dönme ve tekil ölçek hizalaması her aday için ayrı hesaplanır. Frontal görünür ortak alan üzerinde simetrik ortalama Chamfer uzaklığı ve en yakın yüzey normallerinin mutlak kosinüs uyumu ayrıca hesaplanır. Tek çalışmanın tarama uzaklığı, klinik ölçüm veya ameliyat tahmini anlamına gelmez. Uyum hatası ve standart modelle karşılaştırma [ölçüm dosyasındadır](benchmarks/hsrd_scan_metrics.json).

Gerçek video deneyi iki ayrı aydınlatma kaydında aynı kişiyi kullanır. Kaynak fotoğrafları olarak kullanılan JPEG'ler, parlak aydınlatma kaydındaki üç farklı zamandan çıkarılmış karelerdir. İkinci kayıt orta aydınlatma altında başın gerçek dönüşünü içerir. Video seçimi için 8,008 saniyelik kesintisiz bir bölüm kullanıldı. Her iki sürümde de hızlı motorla üretilen koordinatların ve doku karışımına giren video ağırlıklarının karşılaştırması [video deneyinde](benchmarks/real_video_metrics.json) bulunur. Bu deney videonun gerçek girdiler üzerinde etkisini gösterir. Yeni geometrinin kişiye benzerlikte ne kadar iyileşme sağladığı bu kişi için ayrı bir tarama ile sınanmadı.

## Değerlendirilen diğer kaynaklar

| Kaynak | Erişim, kullanım ve yeniden dağıtım durumu |
|---|---|
| FaceScape | Çok açılı fotoğraflar ve yüksek çözünürlüklü taramalar bulunur. Veri sahibi imzalı lisans ve başvuru ister. Ücretsiz erişim kurum içi ticari olmayan araştırma için sınırlıdır. Erişim başvurusu yapılmadı. [Veri erişim koşulları](https://nju-3dv.github.io/projects/FaceScape/) |
| Stirling/ESRC | 3D yüz, fotoğraf ve video. Lisans formu imzalanıp iletilir. Yayında gösterim izni kişi bazında değişir. İşlenmiş çıktıları veri tabanına sunma koşulu bulunur. Ticari kullanım yetkisi alınmadı. [Stirling erişim ve izinleri](https://pics.stir.ac.uk/ESRC/) |
| Florence MICC | Eşleşen 3D tarama ile baş hareketi videoları bulunur. Resmî sayfa araştırma amacını, akademik atfı ve istek formunu verir. Ticari gösterim ve yeniden dağıtım yetkisi doğrulanmadı. [Florence MICC veri sayfası](https://micc.unifi.it/resources/datasets/florence-3d-faces/) |
| Bosphorus 3D Face Database | Yüz ifadeleri, poz ve kapanmalardan oluşan 105 kişilik araştırma taramaları. Orijinal erişim sayfasından güncel lisans metni alınamadı. Yeniden dağıtım ve ticari kullanım izni doğrulanmadığı için indirilmedi. [Araştırma katalog girdisi ve veri sahibinin iletişim bilgileri](https://visionlab.is/stimuli-humans/) |
| Headspace / LYHM | 1.519 kişilik baş taramaları, ayrı beş açılı kamera paketi ve kalibrasyon verisi bulunur. Ham tarama 38 GB; üniversite çalışanının imzalı başvurusu ve ticari olmayan araştırma kullanımı gerekir. [York erişim koşulları](https://www-users.york.ac.uk/~np7/research/Headspace/) |
| Multiface | Çok açılı eşzamanlı görüntü, tarama ve kamera verisi bulunur. CC BY-NC 4.0, mini örnek 16,2 GB. Kullanılmadı. [Meta veri ve lisans sayfası](https://github.com/facebookresearch/multiface) |

## Yarışma ve yerel saklama

İzinli yeni katılımcılar için ön ve her iki çapraz fotoğraf temel girdilerdir. Profil, alt açı, video ve gönüllü tarafından ölçülmüş fiziksel referans isteğe bağlıdır. Kullanıcı her kişiyi ayrı oturuma yükler. Oturum silme, o oturumun içeriğini yerel uygulama dizininden kaldırır. Dışa aktarılmış dosyalar, doğrulama örnekleri, işletim sistemi yedekleri ve SSD geçmiş blokları ayrı saklama alanlarıdır. Yerel silme bunlar için adli düzeyde imha garantisi vermez. Etkinlik sonu temizlikte ilgili dışa aktarımlar ve yerel çalışma dizinleri de kapsanmalıdır. Gerçek gizli test verileri dış servislere veya Git'e gönderilmemelidir.

## Bağımsız tam profil kontrolü

London 001, 083 ve 173’ün nötr sağ/sol tam profil fotoğrafları ayrı klasöre indirilir. Üç fotoğraflı üretimin bağımsız kontrolünde bu profiller yalnızca değerlendirme girdisidir. Bu deneyde kamera, model ve doku önceden üç temel çekimle sabitlenir. Aynı çalışmanın yazılı izinleri geçerlidir. Altı özgün fotoğrafın SHA-256 değerleri örnek indirme dizininde yer alır. Deneyi tekrarlamak için üç temel çekimi ve ayrı profil grubunu indirin.

```sh
.venv/bin/python scripts/fetch_benchmark_data.py london
.venv/bin/python scripts/fetch_benchmark_data.py profiles
.venv/bin/python -m benchmarks.heldout_profile
```

Yoğun yüz noktası algılayıcısı altı tam profilde de yüz bulamadı. YuNet ve kontur yolu bu altı çekimden seyrek profil ölçümleri üretti. Bağımsız kontur deneyi her fotoğrafın gerçek arka plan sınırını ayrı ölçtü. Yerel renkli karşılaştırmalar `runtime/first/verification/<kişi>/heldout_left90.jpg` ve `heldout_right90.jpg` olarak saklanır. Sarı çizgi fotoğraf sınırı, mor noktalar burun dışı hizalama örnekleri, turkuaz noktalar modelin test edilen burun profilidir. [Protokol ve ölçümler](benchmarks/london_heldout_profiles.json)

Ayrı bir işlev deneyinde aynı kişilerin sağ ve sol tam profilleri, üç temel fotoğrafa ek olarak uygulamaya **girdi**. Bu çalışmada YuNet ve RGB silueti kolu, modelin profili kullanabilmesi ve dokulu GLB dışa aktarımı sınandı. Bu kişilerin profil görüntüleri geliştirme sırasında incelendi. Sonuçlar bağımsız genelleme veya fiziksel yüzey doğruluğu ölçümü olarak kullanılmaz. Tekrarlamak için yerel veri indirme adımlarından sonra `.venv/bin/python -m benchmarks.profile_api` çalıştırılır. [Beş fotoğraflı API deneyi](benchmarks/london_profile_api.json)


### Arka saç ve alt açı doğrulaması

HSRD-100’de HSR0040-Body-004 katılımcısının D03 arka çekimi isteğe bağlı ayrı bir örnektir. Önden ve iki çaprazdan oluşan aynı setin, arka çekim eklendiğinde ense dokusunu nasıl değiştirdiğini ölçmek için kullanıldı. Renk hatası, iki modelin de görünür olduğu gerçek saç piksellerinde ölçüldü. D03’ün üretimde kullanıldığı deney onu yeniden oluşturma yeteneğini sınar. [Kaynak ve lisans](https://huggingface.co/datasets/digitalrealitylab/HSRD-100) · [Karşılaştırma](benchmarks/rear_hair_metrics.json)

```sh
.venv/bin/python scripts/fetch_benchmark_data.py hsrd
.venv/bin/python scripts/fetch_benchmark_data.py rear
.venv/bin/python -m benchmarks.rear_hair
```

Yerel hareket videosu çalışma alanındaki **Alt** fotoğrafı, aynı katılımcının orta ışık kaydında 9,45. saniyeden alındı. Modelde kullanılan 8,008 saniyelik video bu karenin öncesinde biter. Kare, yukarı kalkmış burun tabanına ek görüş sağlar. [Gros ve Straub, deney verisi](https://data.mendeley.com/datasets/xgg8xcscr5/1)


### Yeni kişilere aktarım · 1.3

London veri setindeki üç geliştirme kişisinden farklı beş katılımcının kimlik kodları, arşiv dosya adlarına uygulanan sabit bir özet sıralamasıyla görüntülere bakmadan seçildi. 120, 026, 115, 037 ve 041 için yalnız ön ve iki çapraz çekim kullanıldı. Kişi başına iki tam profil değerlendirmeye ayrıldı. [Veri ve katılımcı onamı](https://figshare.com/articles/dataset/Face_Research_Lab_London_Set/5047666/5) · [Protokol ve ölçüm](benchmarks/heldout_faces_v13_metrics.json)

```sh
.venv/bin/python scripts/fetch_benchmark_data.py holdout
RHINOVA_BENCH_DATA=runtime/holdout-workspaces RHINOVA_BENCH_INPUT=runtime/validation/london-holdout RHINOVA_BENCH_SUBJECTS=120,026,115,037,041 RHINOVA_BENCH_METRICS=runtime/holdout-browser.json node benchmarks/browser.mjs
.venv/bin/python -m benchmarks.heldout_faces runtime/holdout-workspaces runtime/validation/london-holdout 120 026 115 037 041 --output runtime/holdout-profile.json
```

Farklı bir çekim düzeni için HSRD-100’ün sabitlenmiş sürümünden, önceden çalışılmış HSR0040 dışındaki ilk iki uygun katılımcı ve ardından gelen iki katılımcı seçildi. Girdiler, her kişi için aynı sırada denenen kamera kodlarıdır. Gerçek tarama yalnızca üretilen yüzeyi ölçmek için açılır. [İlk veri dosyaları](benchmarks/cross_capture_v13_fixtures.json) · [İkinci veri dosyaları](benchmarks/cross_capture_v13_reserve_fixtures.json) · [Tarama protokolü](benchmarks/cross_capture_v13.py)
