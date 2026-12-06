# Jüri akışı

## Beş dakikalık sunum

Yerel teslimde yedi slaytlık sunum, üç sayfalık teknik rapor ve 2 dakika 21 saniyelik ekran kaydı bulunur. Kayıtta London 083’ün üç fotoğrafıyla yeni oturum açılır, altı temel sürgü hareket ettirilir, altı standart kamera gösterilir ve düzenlenmiş GLB ile değişiklik JSON’u indirilir. Gizli setin kesintisiz üretim kaydı resmî üretim penceresinde alınır. [Sunum](runtime/teslim/RHINOVA_AI_Sunum.pdf) · [Rapor](runtime/teslim/RHINOVA_AI_Teknik_Rapor.pdf) · [Ekran kaydı](runtime/teslim/RHINOVA_AI_Gelistirme_Demosu.webm)

| Süre | Anlatım ve ekrandaki eylem |
|---|---|
| 0:00–0:25 | Üç fotoğrafla kişiye özgü, düzenlenebilir yüz üretimini tanıtın. |
| 0:25–0:55 | Aynı kişiyi ve modeli sağ çaprazdan karşılaştırın. |
| 0:55–1:30 | Çok açılı yüz çözümünü, saç siluetini, fotoğraf dokusunu ve ek video karelerinin kullanımını açıklayın. |
| 1:30–3:05 | Canlı editörde kemeri ve uç çıkıklığını değiştirin. Yan yana profil, perde ve ölçümü gösterin. Ölçek kaynağını belirtin. |
| 3:05–3:40 | Apple M4 Pro üzerinde beş yeni kişinin yüklemeden düzenlenebilir modele sürelerini gösterin. |
| 3:40–4:25 | On bağımsız fotoğraf profilini ve HSRD taramasıyla karşılaştırmayı açıklayın. İlk denemelerin iki reddini ve bir kişinin düzeltme sonrası tanılayıcı tekrarını belirtin. |
| 4:25–5:00 | Akıcılık ölçümünü, kullanılan model lisanslarını ve görünmeyen bölge sınırlarını belirtin. Dokulu GLB ve JSON’u açın. |


## 6 Aralık 2026 gerçek üretim

- **12.30 TRT.** Kaynak kodu dondurup o anda kullanılacak commit’i resmi sürüm olarak etiketleyin. Geliştirme sırasında alınan aday etiketin anlamı ayrıdır. Kurulum, tarayıcı WebGL ve boş disk daha önce doğrulanmış olmalı.
- **12.30–13.00.** Saat görünürken ekran kaydını başlatın. macOS’ta `./scripts/record_macos.sh` ana ekranı projedeki özel kayıt dizinine kaydeder. İlk çalıştırmada macOS ekran kaydı izni isteyebilir. Menü çubuğundaki durdur düğmesiyle kaydı sonlandırın. Gereksiz pencere ve bildirimleri kapatın.
- Kişi 1 ile başlayın. Üç çekimi ayrı alanlara yükleyin, gerçek doğrulama ekranını ve düzenlenebilir ilk dokulu modeli kayıtta gösterin. Hızın resmi kanıtı kayıttır. Kişi 1 için sınır on dakikadır.
- Kişi 2 ve Kişi 3 için ayrı alan açın. Bir model hazır olur olmaz orijinal GLB, düzenleme JSON’u, altı açı paftası ve süre/manifesti yerel teslim dizinine alın. Kişi ekran görüntüleri diğer kişinin klasörüne karışmamalıdır.
- **13.00.** Kaydı kapatıp açılabildiğini doğrulayın. Takım koduyla resmi panelden ekran kaydı, dokulu modeller, JSON, rapor ve sunumu teslim edin. Kaynak kod için jüriye erişilebilir depo bağlantısı gerekir. Her dosyanın 2 GB, seçilen dosyaların toplamının 6 GB sınırını denetleyin. `.venv/bin/python scripts/check_submission.py DOSYA_VEYA_KLASOR ...` bu kontrolü yerelde yapar.
- **13.30–16.00.** Takımın beş dakikalık sunumunda gizli veri setinden o gün üretilen modeller kullanılır. Jüri puanını jüri verir.

Model üretimi için etiketli yerel klasörler varsa komut satırı aynı doğrulama ve API yolunu kullanır. Uçtan uca jüri süresini kaydetmek için modeli tarayıcıda açan `--open` kullanılabilir. Bu yolla oluşan sıfır parametreli JSON orijinal senaryodur. Jüride gösterilecek düzenlemeler editörde yapılıp ayrıca dışarı alınır.

```sh
.venv/bin/python scripts/jury_run.py /yerel/kisi1 /yerel/kisi2 /yerel/kisi3 --open --output runtime/jury
```

Her klasörde `front.jpg`, `right45.jpg`, `left45.jpg` ya da desteklenen diğer fotoğraf uzantıları bulunur. `right90`, `left90`, `bottom`, `back`, `extra`, `video.mp4` isteğe bağlıdır. Bir çalışma doğrulama hatası alırsa betik ilgili Türkçe nedeni bildirerek durur. Dosya adları yalnızca hedef alanı belirler. Yön görüntüden ölçülür.

## Jüri soruları

| Soru | Kısa cevap |
|---|---|
| Yapay zekâ nerede? | MediaPipe Face Landmarker yüz noktalarını, Selfie Multiclass saç ve yüz derisi segmentlerini tahmin eder. Tam profilde yoğun noktalar bulunamazsa YuNet yüzü saptar ve görünen kenar ölçülür. Ağlar CPU’da yerel çalışır. |
| Takımın geliştirdiği bölüm hangisi? | Çok görüntülü kamera/şekil çözümü, burun ağırlığı, fotometrik ayrıntı, UV harmanı, kafatası silueti, maskeler, ölçümler, karşılaştırma ve ürün akışı. |
| Kişisel burun nasıl denetlendi? | Beş yeni kişinin on profilinde burun dış sınırı fotoğrafla karşılaştırıldı. Dört yeni HSRD katılımcısından üretimi tamamlanan ikisinde taramaya mm cinsinden uzaklık ölçüldü. |
| mm nasıl işliyor? | IPD veya bilinen mesafeyle ölçekteki çarpan bulunur. Genişlik iki kanat arasındaki toplam değişimdir. Referans yoksa tahmini mm. |
| Video ne yapıyor? | Kaliteli ve daha önce görülmeyen pozları seçip fitting ve dokuya ekliyor. Kaynak kare/saniye ve kamera katkısı manifestte. |
| En büyük darboğaz? | Beş yeni hibrit üretimde yüz dokusu 2,14–2,59 sn, saç segmentasyonu ve projeksiyonu 1,58–1,90 sn sürdü. |
| Üç kişi birbirinden nasıl ayrılıyor? | Her kişinin kendi oturumu, fotoğraf kayıtları, model kimliği ve senaryoları var. |
| Lisans ve gizlilik nasıl yönetiliyor? | Ağırlıklar ve kodun lisansı ayrı kayıtlı. Veriler yerelde, depoya alınmıyor. Gizli set erişimi zamanı geldiğinde yapılır. |
| En belirgin sınır? | İki yeni katılımcının bağımsız taramasında burun bölgesindeki medyan yüzey uzaklığı kanonik şablondan daha yüksekti. Az görüntüyle kafa arkası, saç hacmi ve burun deliğinin iç geometrisi belirsizdir. |

[Organizatör sunumu](https://deck.prosicht.com/v/12gii1pd2r) · [Resmî teslim paneli](https://hackathon.prosicht.com/)
