# RHINOVA AI test raporu

## Güncel sürüm · 1.8

Sol çapraz kaynak fotoğrafın 47 satırında dış burun çizgisi ile aynı kameradan alınan WebGL görüntüsü karşılaştırıldı. Ortalama fark 3,49 pikselden 0,98 piksele düştü. Aynı parlaklık eşiğinde kaynak fotoğraftaki görünür delik 24 × 6 pikseldi. Önceki modelde ana bölge 20 × 4, güncel modelde tek bölge 24 × 5 piksel ölçüldü. GLB'den okunan delik çeperinin aynı kameradaki izdüşümü de 14,3 × 4,1 pikselden 19,5 × 5,0 piksele çıktı. Bu ölçüler kaynak görüntü birimindedir.

Altı ayrı kişinin kayıtlarında iki açıdaki sırt çizgileri değerlendirildi. Birbiriyle çelişen çizgilerde başlangıç yüzeyi korundu. Kişisel model ve ikinci bir kişide yapılan toplam 102 sürgü denemesinde ters dönen üçgen veya kesişen yüzey oluşmadı. [Kişi bazında kontür sonuçları](benchmarks/dorsal_contour_v18_metrics.json)

## Önceki sürüm · 1.7

Dört kişinin yüzeyinde 328 düzenleme denendi. 15 uç ayar birleşiminde geometri koruması hareketi sınırladı. İşlenen yüzeylerde ters dönmüş veya birbirini kesen üçgen görülmedi. Tarayıcıda alt, çapraz alt ve profil görünümlerinden alınan 18 görüntü karşılaştırıldı. İki delik arasındaki köprü, uç projeksiyonu ve deliklerin ön ve arka uçları ayrı izlendi. Düzenlenmiş GLB ile editörün 12.858 noktasındaki en büyük koordinat farkı 0,000008 model mm'nin altındaydı. [Dört kişi için ölçümler](benchmarks/aperture_motion_v17_metrics.json)

Alt çekimsiz örnekte kaplama sağ ve sol deliğin içindeki 1.864 doku pikselini değiştirdi. Ayrı bir kişinin dört fotoğrafından oluşturulan modelde +34° çekim iç yüzeyleri destekledi ve iki deliğe uygulanan sentetik kaplama miktarı sıfırdı.

## Önceki sürüm · 1.4

103 Python ve beş Vitest testi geçti. Kontroller arasında yerel yan duvar hareketi, uç ve kanat bağları, kullanıcının seçtiği merkezler, sürgü birimleri, sıfıra dönüş, art arda uzatma ve döndürme, eski senaryoların tekrar oynatılması ve kişisel fotoğraf ışığının 3B dışa aktarımı bulunur. [Otomatik testler](tests) · [Araçların sayısal sonuçları](benchmarks/anatomical_motion_v14_metrics.json) · [Yeni kişide tarayıcı ve GLB](benchmarks/anatomical_fresh_v14.json)

## Önceki sürüm · 1.3

80 Python testi, beş Vitest testi ve üretim derlemesi geçti. Yerel Chrome akışında üç fotoğraf yükleme, on iki aracın tarayıcı ve dışa aktarma geometrisi, karşılaştırma, etiket düzeltme, geri oynatma, GLB ve açılar paftası sınandı. Yakın planda kaydırıcıyı sürüklerken iki görüntü aynı kamerayı izledi. Altı açılı panoya ve tam baş profiline hızlı geçişte son kadraj ayrıca kontrol edildi. [Python kaydı](runtime/qa/smooth-v13/pytest-release.log) · [Tarayıcı akışı](runtime/qa/acceptance-v13/final-studio.log) · [Kaydırıcı ve kamera](benchmarks/motion_v13_metrics.json)

Beş yeni London kişisinde üç fotoğrafla 6,82–7,32 saniyede düzenlenebilir modele ulaşıldı. Beş yüzeyin tamamı kapalı ve öz-kesişimsizdi. Üretime girmeyen on profilde beş kez kişisel burun konturu şablondan daha yakındı. HSRD-100’ün iki ayrı grubunun ilk sonuçları dört katılımcının ikisinde geçerli çekim ve dokulu modeldi. Modellenen iki kişinin burun bölgesinde medyan tarama mesafesi şablonunkini aştı. [London deneyleri](benchmarks/heldout_faces_v13_metrics.json) · [HSRD grubu 1](benchmarks/cross_capture_v13_metrics.json) · [HSRD grubu 2](benchmarks/cross_capture_v13_reserve_metrics.json)

HSR0015’te uzak çekimden yüz kesitini kullanarak yoğun noktalar ve poz geri kazanıldı. Düzeltmeyi geliştirmek için kullanılan bu kişinin tanısal tekrarı ayrıca kaydedildi. Altı kontrollü çift yüz sahnesi reddedildi, altı tek yüz sahnesi kabul edildi. Aynı doğal yüzlerden daha önce çalışan 20 çekimde koordinatlar birebir korundu. Koyu burun deliği fotoğraf dokusunun yeniden karartılmadığı sayısal olarak kontrol edildi. [Tanısal tekrar](benchmarks/cross_capture_v13_retest.json) · [Yüz konumlama testleri](tests/test_face_localization.py) · [Burun tabanı testleri](tests/test_nostrils.py)

## Önceki sürüm · 1.2

66 Python testi ve dört Vitest testi geçti. Büyük bir fotoğrafın yüz kesiti, EXIF yönü ve aynalama sonrasında kaydedilip yeniden okundu. Yüksek çözünürlüklü kesit ile tam fotoğrafın eşdeğer koordinatlarından aynı ayrıntının örneklendiği sınandı. İki farklı ten tonunda seçici renk düzeltmesi, özgün fotoğrafın korunması, tek görüşten gelen kırmızı noktanın geometriyi değiştirmemesi ve dışa aktarılan GLB’de yüzey normallerinin birleşmesi kontrol edildi. [Doku testleri](tests/test_face_texture.py) · [Cilt testleri](tests/test_skin_texture.py) · [Yüzey testleri](tests/test_reconstruction.py)

Aynı çekimlerle ve iki farklı cilt ayarıyla oluşturulan modellerde vertex, üçgen ve UV dizileri birebir eşleşti. Farklı doku dosyaları üretilip iki GLB yeniden açıldı. Üç bağımsız gönüllünün dokuz kaynak görüntüsünde ince ayrıntı ve renk eşleşmesi ayrıca ölçüldü. [Doku ölçümleri](benchmarks/face_texture_metrics.json)

## Önceki sürüm · 1.1

56 Python testi ve dört Vitest testi geçti. Üretim arayüzünde 10 uçtan uca kontrol grubu çalıştı. WebGL ekranının bir bölgesindeki gerçek piksel değişimiyle fare sürüklemesi, yakınlaştırma, dokunmatik emülasyon, 360° dönüş ve duraklatma, kafa arkası ve burun yakın planı doğrulandı. Beş yerel örnek yeniden üretildi. İkisinde ek olarak gerçek arka saç veya gerçek alt açı fotoğrafı kullanıldı. Her örneğin düzenlenmiş GLB’si yeniden açıldığında 2048² doku ve düzenlenmiş mesh birlikte bulundu. [Python kaydı](runtime/qa/pytest-v11.log) · [Stüdyo testleri](runtime/browser-v11/checks.json) · [Hareket ve gezinme kontrolleri](runtime/qa/orbit-production-checks.json)

Üç kişide iki modelleme modunda 50’şer farklı araç birleşimi denendi. 300 düzenleme sonrasında ters üçgen ya da öz-kesişim bulunmadı. Hızlı modda dört uç birleşimde geometri koruması hareketi sınırladı. [Hızlı motor](benchmarks/nostril_fast_deformation_metrics.json) · [Detaylı motor](benchmarks/nostril_detail_deformation_metrics.json)

## Önceki sürüm · 1.0

5 Aralık 2026’da gerçek fotoğraf, kesintisiz video, bağımsız yüzey taraması ve kontrollü test geometrileriyle çalıştırıldı. Python testlerinin **50’si de geçti**. Veri eksikliğinden atlanan test olmadı. TypeScript denetimi, üretim derlemesi ve dört Vitest testi geçti. Chrome’da üç fotoğraflı akışın 10 kontrol grubu ve iki tam profil eklenen akışın 11 kontrol grubu tamamlandı. İki tarayıcı koşusunda da sayfa hatası kaydedilmedi.

## Neleri doğruladık?

| Alan | Gerçekleştirilen kontrol ve sonuç |
|---|---|
| Fotoğraf ve doğrulama | Üç kişinin ön ve iki çapraz fotoğrafı işlendi. Yanlış yön, tekrarlanan veya eksik poz, birden fazla yüz, yetersiz ışık ve netlik için hata üretildi. EXIF yönü, aynalama ve içerikten HEIC tanıma test edildi. HEIC kod çözücüsündeki test girdisi gerçek HEIF biçiminde düz renk örneğidir. |
| Işık ve çözünürlük | Üç kişide normal görüntü, 0,75 parlaklık çarpanı ve 640 px görüntü kabul edildi. Çok karanlık, aşırı pozlanmış, ciddi bulanıklaştırılmış ve 160 px görüntüler reddedildi. İşlenmiş görüntüler aynı kaynaktan gelir. [Sonuçlar](benchmarks/capture_stress.json) |
| Kamera ve ölçek | Bilinen konum, odak ve ölçekli test geometrisiyle yeniden izdüşüm, iki göz merkezi, kart köşelerinden ölçülen IPD ve üç görünümde satranç kartı kontrol edildi. Bilinen 1,12 ölçek çarpanı için test toleransı %4. Köşe bulunmadığında açıklanabilir hata döndü. |
| Mesh bütünlüğü | Üç detaylı modelde ayrı ayrı 50 uç ve birleşik düzenleme denendi. 150 durumda ters yüz, dejenere üçgen veya bitişik olmayan üçgenlerin kesişmesi bulunmadı. UV ve dikiş noktaları ayrıca doğrulandı. [Geometri taraması](benchmarks/deformation_london_metrics.json) |
| On iki burun aracı | On mm aracında ±1 mm, uç rotasyonunda ±1°, eğrilik yüzdesi, tek ve çift taraf, sıfır konum ve birleşik ayarlar kontrol edildi. Genişlik çift taraf seçiliyken iki kanat arasındaki toplam değişimdir. El ile boyanan maskelerde üçgen yönü korunur. Kaynak mesh değişmedi. |
| WebGL ile Python eşliği | Tarayıcıda değişen koordinatlar dışa aktarma yolundaki Python koordinatlarıyla aynı araçlarda karşılaştırıldı. En büyük mutlak fark yaklaşık 0,00000381 model mm. Ölçümler kamera değişiminden bağımsız kaldı. |
| Stüdyo | Döndürme, zoom, otomatik kamera, altı standart açı, perde, üst üste, senkron yan yana, fotoğraf kamerası, anatomik maske ve fark haritası çalıştırıldı. Senaryolar, geri/ileri, fırça, JSON geri yükleme, sayfa yenileme ve mobil genişlik denetlendi. Fotoğraf etiket düzeltmesi yeni model kimliği üretti. [Temel tarayıcı deneyi](runtime/browser-production/checks.json) |
| Tam profil | Üç kişide çift profil kabul edildi. Ölçülen dış kontur geometriye, görünen pikseller dokuya girdi. Sağ ve sol kameralar ayrı eşlendi. Yoğun noktası olmayan çekimde manuel landmark değişikliği API’de 422 döndürdü ve arayüz bu çekimi seçim dışı bıraktı. [Tarayıcı kontrolü](runtime/browser-production-profile/checks.json) · [API sonuçları](benchmarks/london_profile_api.json) |
| Fotoğraf ve video | Gerçek kaydın dört karesi kamera çözümüne girdi ve dokuya pozitif katkı verdi. Normal yükleme, iş durumu, model ve GLB akışı çalıştırıldı. Sabit açılı tekrarlı kareler ek gözlem sayılmadı. [Video ölçümü](benchmarks/real_video_metrics.json) |
| İş ve oturumlar | Çalışan işi iptal edip aynı kişide yeniden başlatma, eşzamanlı ikinci üretim isteği, SSE olayları, kısmi modelin yayımlanmaması, farklı kişilere ait dosyaların yalıtımı ve oturum silme sınandı. Dosya silindikten sonra eski doku adresi 404 döndürdü. |
| Dışa aktarım | Orijinal GLB düzenleme sonrasında bayt düzeyinde aynı kaldı. Düzenlenmiş GLB yeniden açılıp metre ölçeği, vertex’ler ve 1024² gömülü doku doğrulandı. OBJ arşivinde MTL ve PNG bulundu. JSON geri oynatma, CSV, PNG pafta ve PDF doğrulandı. |
| Lisans ve kurulum | Yerel kurulum betiği Python ortamını, dört model/topoloji dosyasının SHA-256 değerini ve arayüz derlemesini doğruladı. Vite 7.3.8 ve Vitest 4.1.12 ile son npm denetimi geliştirme bağımlılıkları dahil sıfır bulgu bildirdi. [Sürümler ve lisanslar](THIRD_PARTY_LICENSES.md) |

İki Python uyarısı kaldı. Starlette TestClient, kullandığı httpx arayüzünün gelecekte değişeceğini bildirdi. MediaPipe segmenter, protobuf’un eski bir çağrısını kullanıyor. Bu çalıştırmada iki uyarı da testlerin tamamlanmasını engellemedi. [Python test kaydı](runtime/qa/pytest-final.log)

## Gözlenen başarısızlıklar ve kapsam

- MediaPipe’ın yoğun yüz algılayıcısı altı gerçek tam profilde de yüz bulamadı. İsteğe bağlı profil için YuNet ve görünür dış kontur yolunu ekledik. Gerekli üç fotoğrafta yoğun yüz noktası şartı korunuyor. Örtülmüş burun, güçlü bulanıklık, yanlış yön, çoklu yüz ve karanlık için ayrı profil testleri var.
- Bir HSRD taramasında kişiselleştirilmiş 28 burun noktasının medyan uzaklığı başlangıç şablonundan daha yüksekti. Detaylı yüzey, sıklaştırılmış burun örneklerinde medyanı düşürdü, yüzde 95 hatayı artırdı. Bağımsız profillerde modelin silueti şablona göre daha yakındı. Bu üç deney farklı soruları ölçüyor. [Geometri sonuçları](BENCHMARKS.md)
- Saha koşullarında birden fazla fiziksel telefonla ve gerçek dokunmatik donanımla çekim yapılmadı. Kaynaklar stüdyo görüntüleri, tarama kamerası ve gerçek videodur. Mobil arayüz farklı ekran genişliklerinde Chrome ile değerlendirildi.
- M4 Pro’da 60 saniye hedefi üç geliştirme kişisinde sağlandı. Gizli kişilerin tanınırlığı, resmi süre ve jüri puanı yarışmanın test penceresinde belirlenecek. [Gereksinim eşlemesi](HACKATHON_CHECKLIST.md)

## Tekrarlama

İsteğe bağlı London, profil, HSRD ve video verilerini önce [veri kartındaki](DATASET_CARD.md) komutlarla hazırlayın. Gerçek video regresyonu için bir kez `.venv/bin/python -m benchmarks.real_video` çalıştırmak JPEG’leri ve kısa klibi oluşturur.

```sh
.venv/bin/python -m pytest -q
npm test --prefix frontend
npm run build --prefix frontend
node benchmarks/browser.mjs
```

Üretim servisi açıkken tarayıcı kontrolleri şöyle tekrar çalıştırılır. Betik kendi oluşturduğu geçici çalışma alanını sonunda siler.

```sh
RHINOVA_QA_OUTPUT="$PWD/runtime/browser-production" node frontend/tests/studio.mjs "$PWD/runtime/london/001"
RHINOVA_PROFILE_DIR="$PWD/runtime/london_profiles/001" RHINOVA_QA_OUTPUT="$PWD/runtime/browser-production-profile" node frontend/tests/studio.mjs "$PWD/runtime/london/001"
```
