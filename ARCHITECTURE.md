# RHINOVA AI mimarisi

Tarayıcı ve Python servisi aynı cihazda çalışır. Üretim kurulumu tek bir yerel HTTP adresinden Vite çıktısını, API’yi, UV dokusunu ve model verisini sunar. İnternet yalnız ilk bağımlılık/ağırlık kurulumu ve isteğe bağlı araştırma seti indirmesi için gerekir.

| Adım | Girdi → çıktı | Gerçekleştirim |
|---|---|---|
| Alım | JPEG, PNG, WebP, HEIC/HEIF veya video → doğrulanmış çekim | FastAPI boyut ve içerik türünü kontrol eder. Görüntü kodu EXIF yönünü ve işaretlenmiş aynalamayı uygular. |
| Poz ve kapsama | RGB → 478 landmark, poz, kalite bulguları | MediaPipe her zorunlu çekimi ayrı doğrular. Tam karede algılama başarısız olduğunda YuNet'in konumlandırdığı yüz kesitinde yeniden 478 nokta aranır. Bu noktalar asıl görüntüye taşınır ve poz tam karenin kamera merkezine göre yeniden hesaplanır. İsteğe bağlı tam profilde seyrek yüz özellikleri ve fotoğrafın dış konturu da kullanılabilir. |
| Video | Yerel kayıt → indeksli ve zamanlı gerçek kareler | OpenCV, en fazla 32 örnekten net ve fotoğraflardan farklı pozları seçer. Seçilen kareler kamera çözümüne ve UV harmanına katılır. |
| Kamera ve şekil | Görüntü noktaları → yüz geometrisi, her çekim için kamera | Perspektif PnP, çok açılı dayanıklı en küçük kareler, burun ağırlıkları ve komşuluk düzenlileştirmesi. Gerekirse kalibrasyon. |
| Yüzey ve doku | Yüz + görüntüler → kafatası, UV, güven | Saç ve cilt siluetleri tepe ve şakaklardaki 25 yerel şekil kontrolünü belirler. Kafatası eğrilerle örneklenir. Fotoğrafların her biri, sıklaştırılmış gerçek yüzey üzerindeki konumu ve görünürlüğüyle 2K dokuya işlenir. Gözlemlenmeyen arka bölge geometrik olarak tamamlanır. |
| Ayrıntı | Kamera başına yerel fotometrik örüntüler → sıklaştırılmış yüzey | Detaylı ve hibrit motorlar arka planı ve az destekli eşleşmeleri dışlar. Güven düşükken hareketi azaltır. |
| Düzenleme | Değişmez model + parametreler → yeni konumlar | Yüzey üzerindeki en kısa yola bağlı kompakt maskeler, yerel ötelemeler ve ağırlıklı eksen dönüşü. Tarayıcı ve Python aynı alanları kullanır. |
| İnceleme ve çıktı | Mesh + doku + senaryo → karşılaştırma, ölçüm, dosya | Three.js, kamera eşleştirme, GLB, OBJ/MTL/PNG, CSV, JSON, pafta ve PDF. |

## Rekonstrüksiyon paketleri

`reconstruction.run` seçilen motoru çalıştırır ve [ReconstructionResult](reconstruction/result.py) sözleşmesini döndürür. `geometry/` yüzey topolojisini ve kalite kontrollerini, `reconstruction/fast/` kamera ile yüz çözümünü ve isteğe bağlı profil uyumunu içerir. `reconstruction/high_fidelity/` fotometrik yüzey aramasını yürütür. `reconstruction/hybrid/` çoklu görüş desteğine göre ayrıntıyı seyrek öncülle birleştirir ve otomatik modun kaynak koşullarını değerlendirir. Manifestteki `weighted_face_nose_solver_s` buruna yüksek ağırlık veren ortak yüz optimizasyonunu, `camera_pose_s` ise PnP çağrılarını ölçer.

## Dosya ve işlem yaşam döngüsü

Her oturum rastgele bir kimlik alır. Çekimlerin piksel verisi ve çıkarılan noktalar ayrı dizinde tutulur. Başlatılan iş bu girdilerin bir anlık kopyasını sabitler. Tek üretim işçisi RAM yükünü sınırlar. Aşama olayları ve iptal kontrolü gerçek işlem çağrılarından gelir. Üretim geçici bir klasöre yazar ve başarılı işin dizini tek adımda görünür hâle gelir. Farklı kişilerin kaynakları, işler ve modeller ayrı kimliklere bağlıdır.

Bir modelin `model.npz`, `texture.png` ve `original.glb` dosyaları slider düzenlemelerinden etkilenmez. Fotoğraf üzerinde landmark düzeltmek yeni bir model kimliği üretir. 3B etiketler ve yerel fırça ayarları etiket dosyasında saklanır. Düzenleme JSON’u kaynak model kimliğini, SHA-256 özetini, parametreleri, tarafları, fiziksel birimleri, etiketleri, ölçek yöntemini ve önce/sonra ölçümlerini taşır.

## Koordinat sözleşmesi

Yatay eksen ön kameradan bakarken sağa, dikey eksen yukarıya, derinlik burun yönüne pozitiftir. İlk 468 nokta her kişinin modelinde aynı anlamı taşır. Göz bebeği merkezleri algılayıcının 468 ve 473 numaralı noktalarıdır. OBJ’nin birimi mm, glTF/GLB’nin birimi metredir. UV düşeyi aşağıdan yukarıya artar. GLB malzemesi atlası içerir. Ölçümler düzenlenmemiş göz, alın ve çene noktalarına sabitlenen anatomik referans düzleminde yapılır.

## Servis arayüzü

| İşlem | Uç |
|---|---|
| Çalışma alanı oluşturma, listeleme, okuma, silme | `POST/GET /api/sessions`, `GET/DELETE /api/sessions/{id}` |
| Fotoğraf/video doğrulama | `POST /api/validate` multipart alanları `session_id, slot, file, mirrored` |
| Ek açılar ve video | `DELETE /api/sessions/{id}/sources/{slot}`, `POST /api/video/extract` |
| Üretim | `POST /api/reconstruct`, JSON içinde `session_id, engine, texture_size` ve isteğe bağlı tek bir ölçek referansı |
| Gerçek iş durumu, SSE ve iptal | `GET /api/jobs/{id}`, `GET /api/jobs/{id}/events`, `POST /api/jobs/{id}/cancel` |
| Model, editör matematiği ve etiketler | `GET /api/models/{id}`, `POST /api/models/{id}/deform`, `POST /api/models/{id}/landmarks` |
| Ölçüm ve dışa aktarma | `GET/POST /api/models/{id}/measurements`, `POST /api/models/{id}/export` |
| Sağlık ve kaynaklar | `GET /api/system/health`, `GET /api/system/hardware` |

İstek şemaları yerel `/openapi.json` adresindedir. Editör tarayıcıda anlık deformasyon yapar ve sayısal ölçümleri servisle yeniler. Malzeme, kamera, geometri ve orijinal konumlar iki karşılaştırma tarafında aynı kayıt sistemini kullanır.

## Teknoloji tercihleri

React, TypeScript, Three.js ve OrbitControls doğrudan kullanıldı. Paylaşılan kamera ve scissor bölgelerini aynı WebGL bağlamında çizebilmek için ek sahne yöneticisine gerek kalmadı. MediaPipe’ın TFLite CPU yolu bu cihazda çalıştı. Seyrek geometrik çözüm SciPy/OpenCV’de, ekran çizimi tarayıcının GPU’sunda yapılır. [Aday motor karşılaştırması](MODEL_CARD.md) ve [yerel donanım ölçümleri](BENCHMARKS.md).


### Saç ve burun ayrıntıları

Arka saç çekimi isteğe bağlı ayrı bir kaynaktır. Alım sırasında yoğun yüz görülürse yanlış açı bildirir. Yerel segmentasyondan saç ve baş derisi maskesi çıkarılır. Yaklaşık arka kamera, kafanın üst ve yan dış sınırlarına göre ölçeklenir ve hizalanır. Bu çekim yalnız saç hacmi ve saç UV adasına girer. Yüz atlasındaki kaynak ağırlığı sıfırdır. Saç katkısı ve kontur uyumu ayrı kaydedilir.

Burun kanatları arasında alttan görülebilen her açıklık için fotoğraflarda gölge ve yön desteği aranır. Yerel üçgenler sıklaştırılır ve yuvarlatılmış kenarın arkasında kapalı bir iç yüzey oluşturulur. İç derinlik tahminidir. İlk 468 anatomik indeks korunur. Fırça, değişmez kaynak model, JSON ve dışa aktarma aynı geometriyi kullanır.
