# Yarışma gereksinimleri ve jüri kontrolü

Kaynaklar Pro Sicht’in 13 sayfalık “Fotoğraftan 3D Burun Simülasyonu” yarışma raporu ve [sponsor sunumu](https://deck.prosicht.com/v/12gii1pd2r). Girdi ve kabul koşulları raporun 3–5., araç ve kamera davranışı 6–8., puanlama 9–10., teslim ve gizli set koşulları 11–13. sayfalarından kontrol edildi. F kodları 5. sayfadaki sırayı izler. Durumlar geliştirme testidir. Gizli kişilerdeki benzerliği ve 135 üzerinden son puanı jüri belirler.

| Kod | Resmî gereksinim | Durum | Kanıt veya sınır |
|---|---|---|---|
| F1 | Üç etiketli zorunlu fotoğraf | Tamamlandı ve test edildi | Geliştirme dışındaki beş kişinin 15 fotoğrafıyla, beş bağımsız Chrome oturumunda dokulu ve düzenlenebilir model üretildi. [Tarayıcı ölçümleri](benchmarks/heldout_browser_v13_metrics.json) |
| F2 | Eksik/uygunsuz girdi uyarısı | Tamamlandı ve test edildi | Eksik çekimler isimleriyle bildirilir. Poz, netlik, ışık, yüz sayısı ve yüz piksel genişliği kontrol edilir. Kılavuz alın ve gözlük koşullarını açıklar. Göz çevresinde gölge/parlama uyarısı vardır; kesin gözlük ya da saç kapanması sınıflandırıcısı yoktur. |
| F3 | Kişiye özgü kafa ve burun | Kısmen tamamlandı | Her kişide görüntüye bağlı farklı 3B koordinatlar. Gözetimsiz profiller ve bağımsız tarama ölçümü var. Görünmeyen anatomi tahmini, klinik doğruluk ve jüri tanınırlığı doğrulanmadı. |
| F4 | Kişinin görüntülerinden ten dokusu | Tamamlandı ve test edildi | UV atlası, poz/ışık/derinlik testi, gömülü dokunun GLB’den tekrar okunması. |
| F5 | Döndürme ve zoom | Tamamlandı ve test edildi | OrbitControls, dokulu WebGL çizimi ve kamera/zoom denetimleri. Fiziksel dokunmatik cihaz yerine mobil viewport kullanıldı. |
| F6 | Altı temel araç ve doğru birim | Tamamlandı ve test edildi | Parametre başına mm veya ° testi, çift taraf toplam genişliği ve dışa aktarım eşliği. Sürükleme sırasında 80 çizim aralığı ölçüldü. [Hareket testi](benchmarks/motion_v13_metrics.json) |
| F7 | Araca göre referans kamerası | Tamamlandı ve test edildi | Kemer seçiminde profil, kanat tabanı seçiminde alt kamera açılır. Fotoğraf veya altı açı panosundan araç seçilirse editör ilgili açıya geçer. Yan yana ve perde modları korunur. Yan yana görünümde burun odaklaması seçilebilir. |
| F8 | Senkron yan yana karşılaştırma | Tamamlandı ve test edildi | Aynı kameralı iki çizim ve orijinal/düzenlenmiş etiketleri. |
| F9 | Kaydırmalı perde | Tamamlandı ve test edildi | Aynı kameranın iki kırpma bölgesi ve doğrudan sürüklenebilen ayraç. Tarayıcı testinde ayraç %72 konumuna getirildi. |
| F10 | Altı standart görünüm | Tamamlandı ve test edildi | 0°, ±45°, ±90°, alt kamera ve altı açı paftası. |
| F11 | Geri al ve sıfırla | Tamamlandı ve test edildi | Bağımsız senaryo geçmişi, geri/ileri ve sıfıra dönüş. |
| F12 | Dokulu model ve değişiklik JSON’u | Tamamlandı ve test edildi | Orijinal/düzenlenmiş GLB, OBJ paketi, JSON geri uygulama ve ölçek doğrulaması. |
| F13 | Fotoğrafla birlikte videolu üretim | Tamamlandı ve test edildi | Frame seçimi, gerçek video manifesti ve görüntü kaynaklı doku/mesh karşılaştırması. Sonuçlar TEST_REPORT.md içinde. |
| F14 | Altı ek araç | Tamamlandı ve test edildi | Kök, uzunluk, columella, açıklık, eğrilik ve supratip araçlarında gerçek vertex hareketi. |
| F15 | Ölçüm çizgileri | Tamamlandı ve test edildi | Ölçüm seçildiğinde alın–burun ve burun–dudak açıları profilden, orta çizgi önden, kanat tabanı ve kolumellanın taban–orta nokta doğrusu alttan gösterilir. Kalibrasyon kaynağı ekranda yer alır. |
| F16 | 3B mm fark haritası | Tamamlandı ve test edildi | Vertex mesafesinden renk ve mm göstergesi. |
| F17 | Altı açının çiftli paftası | Tamamlandı ve test edildi | PNG ve tek sayfa PDF aynı 6×2 karşılaştırmayı içerir. Yazılım çıktısında atlastan bilineer örnekleme, piksel başına dört alt örnek ve editörle aynı alt açı kullanılır. |
| F18 | Yüklemeden modele süre | Tamamlandı ve test edildi | İlk fotoğraf seçim zamanı ve ilk dokulu çizim kaydı. Beş yeni kişide ilk fotoğraf seçiminden düzenlenebilir modele 6,82–7,32 sn ölçüldü. [Zamanlar](benchmarks/heldout_browser_v13_metrics.json) |
| F19 | Mobil uyum | Tamamlandı ve test edildi | Telefon, tablet ve masaüstü genişlikleriyle yatay taşma test edildi. Mobil Chrome emülasyonunda tek parmak dönüş ve iki parmak yakınlaştırmanın çizimi değiştirdiği doğrulandı. |

F1–F12 zorunlu, F13–F19 isteğe bağlıdır. Araç seçimini, kamera geçişlerini, modeli düzenlemeyi, geri almayı, perde sürüklemeyi ve dışa aktarmayı aynı Chrome akışında yeniden çalıştırabilirsiniz. [Uçtan uca kontrol](frontend/tests/studio.mjs) · [Testler](TEST_REPORT.md) · [Gerçek performans](BENCHMARKS.md).

## Jürinin benzerlik ve gerçekçilik incelemesi

Jüri gizli Kişi 1’i modelle aynı açılardan görsel olarak karşılaştırır. Her maddeye 0–4 seviyesi verir. A bölümünün toplam ağırlığı 40 puandır. Aşağıdaki kontroller teknik doğrulamadır. Kabul edilebilirlik ve tanınırlık için resmî değerlendirme test günündedir.

| Madde | Jürinin yüksek seviye için aradığı | Uygulama kanıtı ve açık belirsizlik |
|---|---|---|
| A1 · Tanınırlık | Kişinin ilk bakışta tanınması | “Fotoğraf / model” özgün çekim ve eşlenmiş kamera ile çalışır. Yüzey birden çok açıdan kişiye göre çözülür. Kör insan tanıma puanı ölçülmedi. |
| A2 · Doku | Fotoğrafla eşleşen ten, kaş, göz ve dudak. Görünür dikiş ve bulanıklık olmaması | Sıklaştırılmış yüzeye hizalanan yeni dokuda üç kişinin dokuz kaynak açısında ince ayrıntı korelasyonu arttı. Bu ölçüm aynı girdi kameralarındaki doku eşleşmesini doğrular. Özgün ten dokusu seçilebilir. [Doku sonuçları](benchmarks/refined_texture_v13_metrics.json) |
| A3 · Profil | Her iki profilde kemer, uç ve açı uyumu | Beş yeni kişinin üretim dışındaki on profilinde burun konturu sapmasının görünüm medyanları kişisel modelde 21,10 px, şablonda 22,74 px medyana ulaştı. Kişisel model beş profilde daha yakındı. [Yeni profil deneyi](benchmarks/heldout_faces_v13_metrics.json) |
| A4 · Ön ve alt | Kişinin genişliği, kanatları ve delikleri | İki deliğin görünür sınırı birden çok çekimle kestirilir. Gerçek alt fotoğraf varsa kullanılabilir. Fotoğrafın göstermediği iç derinlik tahmindir. [Delik sınırı ve gözlem kapsamı](benchmarks/nostril_revision_metrics.json) |
| A5 · Bütünlük | Uygun oranlar, deliksiz ve kırıksız yüzey, sivri çıkıntı olmaması | Üç kişide iki motorla 300 düzenlemede ters üçgen veya öz-kesişim bulunmadı. Beş yeni kişinin beşinde de başlangıç yüzeyi kapalıydı. [Düzenleme testleri](benchmarks/motion_v13_metrics.json) · [Yeni yüzler](benchmarks/heldout_faces_v13_metrics.json) |

## Resmî puanlama

| Ölçüt | Üst sınır | Değerlendirme |
|---|---:|---|
| A1–A5 benzerlik ve gerçekçilik | 40 | Kişi 1’in genel tanınırlığı, fotoğraf dokusu, profil uyumu, ön/alt uyum, model bütünlüğü. Her alt madde 0–4 seviyesinde jüri gözlemiyle değerlendirilir. |
| Altı temel araç | 24 | İşlev, gerçek birim, yumuşak geçiş, simetri ve anatomik görünüm. |
| Altı ek araç | 6 | Çalışan ek araçlar. |
| Karşılaştırma | 20 | Altı görünüm, yan yana, perde, otomatik kamera, ölçüm, fark ve pafta. |
| Sunum ve teknik derinlik | 10 | Yöntem, ekip katkısı, lisans, donanım, sınırlar ve akıcı demo. |
| Hız | 20 | Kişi 1, ilk yüklemeden düzenlenebilir modele: 5 dk altı +5, 3 dk altı +10, 1 dk altı +20. Eşiklerden en yükseği uygulanır. |
| Fotoğraf + video | 5 | Video gerçek girdidir. |
| İki ek kişi | 10 | Her ek kişi 10 dakika içinde ve genel benzerlik en az kabul edilebilir ise +5. |
| **Toplam hedef** | **135** | **100 temel + en çok 35 bonus. İç testlerden puan atanmadı.** |

Kişi 1’in modeli on dakika içinde çıkmazsa takım puan alamaz. Dokusuz veya 2D çıktı A ölçütünde sıfır alır. Benzerliği jüri kişiyi ve modeli aynı açılardan inceleyerek belirler. Resmî test 6 Aralık 12.30–13.00 penceresindedir. Test kişilerine ait modeller, değişiklik JSON’u ve saat görünen kesintisiz üretim kaydı bu pencerede üretilir. Hız bonusunu jüri kayıttaki yükleme ve düzenlenebilir model anlarından değerlendirir. Yerel geliştirme videosunda altı temel sürgü, altı kamera ve gerçek GLB/JSON indirmeleri gösterilir. [Geliştirme kaydı](runtime/teslim/RHINOVA_AI_Gelistirme_Demosu.webm) · [Yedi slaytlık sunum](runtime/teslim/RHINOVA_AI_Sunum.pdf) · [Teknik rapor](runtime/teslim/RHINOVA_AI_Teknik_Rapor.pdf). Resmî test, takım kodlu panel teslimi, jüriye erişilebilir kaynak depo ve 5 dakikalık sunum ayrıca tamamlanır.
