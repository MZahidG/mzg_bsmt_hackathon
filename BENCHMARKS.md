# RHINOVA AI performans ve geometri ölçümleri

5 Aralık 2026’da Apple M4 Pro, 12 CPU ve 16 GPU çekirdeği, 24 GiB birleşik bellek, macOS 26.5, Python 3.11.14, Node 20.19 ve Chrome 158.0.8127.108 ile ölçüldü. Üç yetişkinin dokuz özgün London fotoğrafı kullanıldı. Her model ayrı çalışma alanına yazıldı.

## Anatomik araçlar ve fotoğraf görünümü · 1.4

Dört gerçek kişide on iki aracın tekil uçları, bütün araçların alt ve üst sınırları ve kişi başına 24 karışık uç durum denendi. 200 düzenlemede üçgen terslenmesi ya da yüzey kesişmesi gözlenmedi. İki birleşimde geometri koruması hareketi sınırladı. Dört en aracında toplam 64 tek taraflı denemede karşı ölçüm noktası sabit kaldı. Deliğin görünür kenarından örneklenen 72 noktayla iki araştırma kişisinde kanat açıklığı arttıkça iki açıklığın izdüşüm alanının da büyüdüğü doğrulandı. [Geometri](benchmarks/anatomical_motion_v14_metrics.json) · [Delik açıklıkları](benchmarks/alar_aperture_v14_metrics.json)

Yeni seçilen London 016’nın üç özgün fotoğrafından üretim ve 32 tarayıcı araç/tek taraf denemesi tamamlandı. +2 model mm kemerle iki yan duvar yaklaşık 1,01 mm öne ve 0,33 mm dışa, uç üstü 0,58 mm öne gitti. Bunlar tanımlanan hareketin ölçümleridir. Ayrı bir katılımcının (135) sağ çaprazında yüz sayma algoritması görünür kulağı ikinci yüz saydı ve çekim reddedildi. [Seçim protokolü ve iki sonuç](benchmarks/anatomical_fresh_v14.json)

Chrome/Metal üzerinde üç kişinin dokuz kaynak kamerasında, aynı geometri ve dokuyla fotoğraf başına ortalama mutlak kanal hatasının dokuz görünüm ortalaması 255 üzerinden 22,86’dan 14,99’a indi. Altı çapraz görünümün altısı iyileşti, üç önden görünümde hata yükseldi. Bir karma düzenlemede canlı çizim ile dışa aktarılan dokunun değişen alanları arasında ortalama 0,32/255 fark ölçüldü. [Fotoğraf eşleşmesi](benchmarks/photo_light_v14_metrics.json) · [Düzenlenmiş dokunun karşılaştırması](benchmarks/photo_light_v14_bake_metrics.json)

## Yeni kişiler ve akıcılık · 1.3

Geliştirmede kullanılan üç London katılımcısı dışarıda bırakıldı. Arşiv kodlarının sabit SHA-256 sırasıyla ilk beş katılımcısı, fotoğraflar incelenmeden seçildi. Her kişide üç zorunlu açıyla aynı otomatik motor ve 2048² doku kullanıldı. Gerçek tarayıcıda ilk fotoğraf seçiminden düzenlenebilir modele **6,82–7,32 saniyede** ulaşıldı. Ölçülen beş modelin her birinde 12.858 vertex ve 25.424 üçgen vardı. Dikişler geometrik olarak birleştirildiğinde açık kenar, dejenere üçgen veya öz-kesişim bulunmadı. [Tarayıcı sonuçları](benchmarks/heldout_browser_v13_metrics.json) · [Mesh ve profil kontrolü](benchmarks/heldout_faces_v13_metrics.json)

On tam profil üretime verilmedi. Burun dışında kalan yüz sınırlarıyla hizalamadan sonra bu görünümlerdeki medyan yatay burun konturu sapmalarının medyanı 21,10 px, aynı yöntemle hizalanan sabit şablonda 22,74 px oldu. Kişisel model on görünümün beşinde şablondan daha yakındı. Kafa üst sınırının görüntüyle örtüşmesi, kaynak 15 çekimde 0,9045’ten 0,9118’e çıktı. Ayrı olarak hizalanabilen dokuz bağımsız profilde 0,7575’ten 0,7556’ya indi. Bu görüntü karşılaştırmaları fiziksel mesafeyi veya jüri tanınırlık puanını ölçmez. [Tam profil ölçümleri](benchmarks/heldout_faces_v13_metrics.json) · [Kafa sınırı ölçümleri](benchmarks/cranial_outline_metrics.json)

Kişinin önceki ve yeni burunları aynı kamerada büyütülebilir. Chrome’da gerçek yüz üzerinde 80 art arda kaydırıcı güncellemesinin yüzde 95’i en çok 16,8 ms aldı. Üç geliştirme kişisi ve iki motor üzerinde 300 uç düzenlemede ters üçgen ya da öz-kesişim gözlenmedi. [Araç testi](benchmarks/motion_v13_metrics.json)

Aynı yüzey ve kaynak kamera üzerinde, önceki ve yeni dokular üç kişinin dokuz fotoğrafıyla karşılaştırıldı. İnce ayrıntıların fotoğrafla korelasyonu dokuz açıda da yükseldi. Medyan 0,4123’ten 0,4542’ye çıktı. Mutlak renk hatası altı açıda düştü. [Doku ölçümleri](benchmarks/refined_texture_v13_metrics.json)

HSRD-100’ün farklı çekim düzeninde önceden seçilmiş iki ayrı ikişer kişilik grupta ilk denemede birer model üretildi. HSR0023 ve HSR0027’de yüz yüzeyinin bağımsız taramaya medyan uzaklığı sırasıyla 1,49 ve 2,20 mm, burun bölgesinin 2,25 ve 3,02 mm oldu. Aynı taramalarda şablon burnun medyanları 1,79 ve 0,67 mm çıktı. HSR0015’te uzaktan ve çapraz çekilen yüzün bulunması iyileştirildi. Ayrı tanısal tekrarda bu kişinin modeli üretildi. HSR0028’in sağ çekimi +19° ile zorunlu çapraz aralığının dışında kaldı. [İlk grup](benchmarks/cross_capture_v13_metrics.json) · [İkinci grup](benchmarks/cross_capture_v13_reserve_metrics.json) · [Tanısal tekrar](benchmarks/cross_capture_v13_retest.json)

## Doku netliği ve burun yüzeyi · 1.2

Üç London gönüllüsünün dokuz fotoğrafında, aynı geometri ve kamera konumuyla eski ve yeni 2048² dokular karşılaştırıldı. Fotoğraf ve renderdaki ince ayrıntıların medyan korelasyonu 0,110’dan 0,451’e yükseldi. Dokuz açının tamamında bu ölçü arttı. Ortalama mutlak renk hatası yedi açıda azaldı. Karşılaştırma, kaynak çekimlerin yeniden üretimini ölçüyor. [Yöntem](benchmarks/face_texture.py) · [Doku sonuçları](benchmarks/face_texture_metrics.json)

Tek kameraya eklenmiş kırmızı noktanın diğer iki görüntüde eşleşme kanıtı bulunmadığında yüzeyi oynatmadığı kontrol edildi. Altı bağımsız profil fotoğrafında ortalama siluet hatası 15,02’den 14,81 piksele indi. Tek HSRD referans taramasında burun bölgesinin medyan yüzey mesafesi 2,02’den 2,06 mm’ye çıktı. [Yüzey sonuçları](benchmarks/surface_v12_metrics.json)

## Modelleme ve etkileşim · 1.1

Üç gerçek fotoğraf, varsayılan otomatik motor ve 2048² doku kullanıldı. Üç kişide de motor hibrit yolu seçti. Başlangıç yüzeyi, sıklaştırılmış burun tabanı ve kafa ile 10.842 vertex ve 21.392 üçgen oluştu. Aynı Mac’te ilk dosya seçiminden dokulu WebGL görünümüne ölçüm alındı.

| London kişisi | Tarayıcıda toplam (sn) | FPS | Slider → iki çizim (ms) | Tepe sunucu RSS (MiB) |
|---|---:|---:|---:|---:|
| 001 | 5,09 | 60,0 | 28,9 | 1008 |
| 083 | 4,58 | 59,9 | 30,4 | 1066 |
| 173 | 4,05 | 60,0 | 29,7 | 1091 |

Dokuz ön/çapraz kaynak ve altı üretime girmemiş profilin karşılaştırmasında üst kafa siluetinin ortalama kesişim/birleşim oranı, tutulmuş profillerde 0,735’ten 0,794’e yükseldi. Aynı tutulmuş profillerde saç renginin ortalama mutlak hatası 24,63’ten 26,81/255’e çıktı. Kaynak D03 arka çekiminin ayrıca eklendiği tek HSRD örneğinde, ortak görünür saç bölgesindeki RGB hatası 32,08’den 3,87/255’e indi. Bu son deney arka fotoğrafın yeniden üretimini ölçüyor. [Chrome ölçümleri](benchmarks/browser_v11_metrics.json) · [Saç silueti ve doku](benchmarks/hair_revision_metrics.json) · [Arka çekim](benchmarks/rear_hair_metrics.json)

Altı burun deliğinin her birinde açılma sınırını destekleyen fotoğraf gölgesi bulundu. Ön görüntünün renkleri açısından ayrıldığı kontrolde, açıklık merkezinin medyan piksel farkı anatomik başlangıçta 9,38 px, çapraz fotoğraflarla fitting sonrasında 8,39 px çıktı. Tek tek açıklıkların ikisinde hata azaldı. İç derinlik için bağımsız fiziksel ölçüm yoktur. [Açıklık bazında sonuçlar](benchmarks/nostril_revision_metrics.json)

## Önceki sürümün üç bağımsız çalışması · 1.0

| London kişisi | Uçtan uca (sn) | Sunucuda üretim (sn) | Sahne kurulumu → ilk doku (ms) | Kare hızı (FPS) | Slider → iki çizim (ms) | Sunucu tepe RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| 001 | 2,15 | 1,09 | 40,3 | 60,0 | 24,4 | 430 |
| 083 | 2,08 | 1,01 | 35,6 | 60,1 | 30,7 | 451 |
| 173 | 2,07 | 1,06 | 34,2 | 60,0 | 29,6 | 455 |

Sunucu sıfırdan sağlık denetimine **0,84 sn** içinde ulaştı. İlk kişi bu sunucunun ilk üretimiydi. İkinci ve üçüncü kişide modeller bellekteydi. Her deneme ilk dosya seçiminden başladı ve editörün gerçek doku yükleme bildirimi ile iki animasyon karesinin ardından bitti. Chrome açılışı ve fotoğraf çekimi süreye dahil edilmedi. En uzun ölçüm **2,15 sn** oldu. Bu üç deneme geliştirme verisinde 60 saniye hedefini karşıladı. Kişi başına bir ölçüm yapıldı. Jürideki kişinin süresi yarışma kaydında ayrıca ölçülür.

Kare hızı 1440 × 960 pencerede art arda 39 kare aralığından elde edildi. Slider gecikmesi tarayıcıdaki bir girdi olayından iki animasyon karesine kadardır. Ekran paneli ve dokunmatik donanım gecikmesi ölçülmedi. Chrome’un bu üç oturumdaki HTTP istekleri yalnızca yerel sunucuya gitti. [Ham ölçümler ve protokol](benchmarks/browser_metrics.json) · [Çalıştırılabilir tarayıcı deneyi](benchmarks/browser.mjs)

### Aşamalar

| Kişi | Fotoğraf decode (sn) | Landmark (sn) | Kamera, burun ağırlıklı yüz çözümü ve kalibrasyon (sn) | Yüz atlası (sn) | Saç segmentasyonu ve kafa dokusu (sn) | GLB yazımı (sn) |
|---|---:|---:|---:|---:|---:|---:|
| 001 | 0,058 | 0,023 | 0,076 | 0,269 | 0,576 | 0,068 |
| 083 | 0,014 | 0,020 | 0,075 | 0,246 | 0,556 | 0,049 |
| 173 | 0,015 | 0,021 | 0,075 | 0,234 | 0,614 | 0,047 |

Yüz ve burun noktalarının beraber çözüldüğü seyrek geometri adımı 0,062, 0,063, 0,063 saniyeydi. Yüz ve burun aynı optimizasyonun parçalarıdır. Üç fotoğraflı hızlı akışta en uzun tek aşama kafa siluetinin segmentasyonu ve fotoğraf piksellerinin kafa yüzeyine aktarımıydı. Hızlı motor 973 vertex, 1.870 üçgen ve 1024 × 1024 doku üretti. Detaylı motorda 9.274 vertex ve 18.256 üçgen elde edildi. Üç ayrı detay çalıştırmasında ön işlemeden mesh/doku dosyalarının tamamlanmasına kadar sırasıyla 1,60, 1,55 ve 1,55 sn ölçüldü. Bu son üç süre tarayıcıyı kapsamaz. [Detaylı motor](benchmarks/detail_london_metrics.json)

### Bellek ve GPU

| Kişi | Sistem genelinde GPU kullanımındaki bellek, başlangıç (MiB) | Ölçülen tepe (MiB) |
|---|---:|---:|
| 001 | 962 | 1077 |
| 083 | 967 | 997 |
| 173 | 881 | 969 |

Sunucu RSS’si ve macOS AGX sürücüsünün `In use system memory` sayacı 80 ms aralıklarla örneklendi. AGX sayacı diğer uygulamaların kullanımını da içerir. Apple Silicon birleşik belleğinde editöre özel VRAM bu deneyle ayrılamadı. Çekirdek inference CPU/XNNPACK, kamera ve yüz çözümü SciPy/OpenCV, çizim WebGL2 kullandı. Ayrı tanılama ortamında PyTorch 2.15 MPS ve MLX 0.32.5 float32 matris çarpımı çalıştı. MPS float64 işlemini desteklemedi. CUDA aygıtı saptanmadı. [Hızlandırıcı deneyi](benchmarks/apple_acceleration.json)

## Geometri ve kaynak görüntüleri

| Deney | Gözlem |
|---|---|
| Üç zorunlu çekime uyum | 001, 083, 173 için burun landmark’larının medyan yeniden izdüşüm hataları 1,53, 1,60 ve 1,65 px. Bu ölçüm kullanılan görüntülerin kendi kamera düzlemindedir. [Hızlı motor ölçümleri](benchmarks/reconstruction_london_metrics.json) |
| Modele verilmemiş altı ±90° fotoğraf | Ön ve ±45° ile üretilen üç model, iki gerçek profille karşılaştırıldı. Burun dışı satırlarda hizalamanın ardından aynı burun satırlarındaki yatay siluet sapmasının altı medyanının medyanı modelde 10,01 px, başlangıç şablonunda 24,65 px. Lens ve kafa pozu tam bilinmiyor. [Bağımsız profil deneyi](benchmarks/london_heldout_profiles.json) |
| Beş fotoğrafla uyum | Yukarıdaki bağımsız deneyden ayrı bir koşuda aynı iki profil üretime girdi. Her profil, son yüz atlası ağırlığının %7,55–12,18’ini sağladı. Girdideki kontura medyan yatay fark altı görüntüde önce 7,95–18,97 px, sonra 1,80–7,79 px oldu. Bu sonuç kullanılan girdilere uyumdur. [API ve GLB kontrolü](benchmarks/london_profile_api.json) |
| Referans taramasına yüzey uzaklığı | HSRD-100 HSR0040’da burundaki 28 nokta için medyan 2,033 mm, şablonda 0,672 mm. Yüzdeki 468 nokta için 1,671 ve 1,518 mm. Kişiye uydurulan model bu ölçütte daha yüksek hata verdi. |
| Yüzde ortak görünür bölge | Aynı taramaya yedi serbestlik dereceli bağımsız hizalamadan sonra simetrik ortalama Chamfer 1,890 mm ve şablonda 1,834 mm. Mutlak normal kosinüs ortalaması 0,8885 ve 0,8800. [Tarama, hizalama ve ölçümler](benchmarks/hsrd_scan_metrics.json) |
| Aynı taramada fotometrik ayrıntı | Aynı hizalama ve 569 sık burun örneğiyle hızlı yüzeyin doğrusal sıklaştırılmasında medyan 2,0166 mm, fotometrik düzeltmede 1,9679 mm. Yüzde 95 hata 4,7270 mm’den 4,8056 mm’ye yükseldi. [Yoğun geometri deneyi](benchmarks/hsrd_dense_metrics.json) |
| Fotoğraf ve gerçek video | Bir katılımcının farklı ışıkta kaydedilmiş ikinci çekiminden 8,008 sn ve 240 sürekli kare. Seçilen dört karenin yüz atlasına toplam ağırlık katkısı %42,97. Videolu ve videosuz ilk 468 yüz konumu arasındaki medyan değişim 1,524 tahmini mm. Aynı kişi için fiziksel referans taraması yok. [Kareler ve katkıları](benchmarks/real_video_metrics.json) |

Her iki modelin taramaya hizalaması burun dışındaki 18 noktadan yapıldı. Tek kişinin taramasındaki sonuçlar kişisel veya klinik ölçüm doğruluğunu göstermeye yetmez. Üç London çekim setinde kafatası UV yüzeyinin %15,6–17,8’i doğrudan görüntü desteği buldu. Geri kalan bölgenin görünümü ve geometrisi daha belirsizdir. [Örneklerin kaynakları](DATASET_CARD.md)

## Tekrar çalıştırma

Yerel veri edinimi [veri kartında](DATASET_CARD.md), uygulama kurulumu [README’de](README.md) anlatılır. Kök klasörde çalıştırın.

```sh
node benchmarks/browser.mjs
.venv/bin/python -m benchmarks.scan_reference
.venv/bin/python -m benchmarks.dense_reference
.venv/bin/python -m benchmarks.heldout_profile
.venv/bin/python -m benchmarks.real_video
```
