# RHINOVA AI

Üç yüz fotoğrafından kişiye özgü, dokulu ve düzenlenebilir 3B kafa üreten yerel bir stüdyo. Ön ve iki çapraz fotoğrafa profil, alt açı, arka saç çekimi ve kısa video eklenebilir. Altı temel ve altı ek burun aracı gerçek vertex konumlarını değiştirir.

## Üç fotoğraftan burun delikleri ve ışık dengesi · 1.10

Bir ön, bir sol çapraz ve bir sağ çapraz fotoğraf yükleyin. Yazılım, iki burun deliğinin kenarını, yönünü ve iç yüzeyini ayrı ayrı oluşturur. Çapraz çekimde deliğin yalnızca ince bir kısmı görünüyorsa eksik açıklığı kişinin burun kanadı ve tabanından tahmin eder. Uç çıkıklığı değiştiğinde iç duvar ve kenar birlikte hareket eder. **Yan yana → Alt** görünümünde kaydırıcıyı sürükleyerek sonucu kontrol edebilirsiniz. Eski bir çalışmada **Burnu fotoğraflara göre güncelle** düğmesi arşivlenmiş çekimlerden yeni bir sürüm üretir.

Fotoğrafların ortak gördüğü cilt bölgeleri, pozlama ve beyaz ayarını eşleştirmek için kullanılır. Yüz noktaları ayrıca yerel aydınlık farkları azaltılmış görüntüde kontrol edilir. Üç kişide, çekimler arasındaki ışığı ve rengi yapay olarak değiştirerek yapılan testte açılar arasındaki ortalama cilt rengi farkı 19,85’ten 9,33’e indi (ΔE76). Yeniden oluşturulan modellerde burun noktalarının ortalama konum farkı 0,58’den 0,56 model mm’ye indi. Üretimden ayrı tutulan gerçek bir alt çekimde delikler önceki sürüme göre daha açık görünse de tahmin edilen alan iki tarafta da fotoğraftakinden küçük kaldı. [Kişi bazında ölçümler ve test yöntemi](benchmarks/basal_light_v20_metrics.json)

## Fotoğrafa göre burun ucu · 1.9

Her yeni yüklemede model, fotoğraflarda burun ucunun en çıkıntılı yerinden alt kenarına dönen eğriyi arar. İki çapraz çekim bu eğriyi desteklediğinde veya tek bir tam profil yeterince açık olduğunda, uç yüzeyini kişinin ölçülen biçimine uyarlar. Uç yanakla örtüşüyorsa ve diğer çekimler sınırı ayırt etmeye yetmiyorsa ilk tahmini korur. Çapraz açıdan görülen burun deliği duvarının rengi de o kişinin fotoğrafından alınır.

**Fotoğraf / model → Sağ çapraz → Buruna odaklan** ile başlangıç modelini aynı açı ve ölçekte inceleyebilirsiniz. Eski kayıtlarda **Burnu fotoğraflara göre güncelle** bu işlemi arşivlenmiş çekimlere uygular. Yeni yüklemelerde ayrıca bir düğmeye basmak gerekmez.

Bir çalışmada 1536 × 2048 piksellik iki fotoğrafta elle işaretlenen uç sınırına ortalama uzaklık önceki kayıtla karşılaştırıldığında sağda 15,58'den 1,42 piksele, solda 9,55'ten 0,61 piksele indi. İşaretlemenin belirsizliği yaklaşık 1–2 pikseldir. Ayrı bir kişide bağımsız 3B taramaya hizalandıktan sonra uç bölgesindeki 106 noktanın taramaya ortalama uzaklığı 3,57'den 1,79 mm'ye indi. Üç başka kişinin çekimlerinde ek uyarlama için yeterli kanıt bulunmadı. [Ölçüm yöntemi ve kişi bazında sonuçlar](benchmarks/tip_capture_v19_metrics.json)

## Fotoğraftaki başlangıç biçimi · 1.8

Başlangıç modelini kontrol etmek için **Fotoğraf / model** görünümünde **Sol çapraz** veya **Sağ çapraz** çekimi ve **Başlangıç modeli** seçin. **Buruna odaklan** iki görüntüyü aynı kamera ve ölçekte büyütür. **Senaryo A** seçildiğinde o senaryodaki düzenlemeler görünür.

Model oluşturulurken iki çapraz fotoğraftaki sırt ve uç çizgileri takip edilir. Her deliğin görünür kenarı ayrı ölçülür. Açılar birbiriyle çelişirse hareket sınırlandırılır. Eski kayıtlarda **Burnu fotoğraflara göre güncelle** aynı kaynaktan ve aynı ağ topolojisinden yeni bir başlangıç modeli oluşturur. [İki açıdaki kontür ölçümleri](benchmarks/dorsal_contour_v18_metrics.json)

## Uç çıkıklığı ve burun delikleri · 1.7

**Yan yana → Alt** görünümünde **Burun ucu çıkıklığı** kaydırıcısını ileri ve geri sürükleyin. Her deliğin ön kenarı ucu izler, arka kenarı tabana daha yakın kalır. **Burun sırtı kemeri** de uç altı ve iki delik arasındaki köprüyü harekete katar. **Ölçüm** sekmesinde sağ veya sol delik uzunluğunu seçince, açıklık üzerinde izlenen iki nokta ve aralarındaki mesafe görünür.

Alttan çekimde seçilebilen iç yüzey fotoğraftan alınır. Yeterli görüntü yoksa yazılım, kişinin kendi delik kenarı rengini ve girintisinin derinliğini kullanarak iç yüzeyi gölgelendirir. Bu kaplama modelle birlikte uzayıp kısalır. [Dört yüzde hareket ölçümleri](benchmarks/aperture_motion_v17_metrics.json)

## Burun altı ve kemer · 1.6

**Yan yana** görünümünde **Alt** açısını seçip **Burun sırtı kemeri** kaydırıcısını hareket ettirin. Uçtaki hareket iki delik arasındaki kolumellaya ve delik kenarlarına azalarak aktarılır. Modelde alt çekim varsa bu bölgenin görünen dokusu o fotoğraftan alınır. Alt köprünün çekimlerde görülemeyen yerleri, çevresindeki cilt tonu ve görülebilen piksellerle tamamlanır. Eski bir kaydın **Burun tabanını güncelle** düğmesi dokuyu ve düzenleme araçlarını yeni bir model kopyasına aktarır.

## Fotoğraf dokusu · 1.5

Yeni modellerde ön ve iki çapraz fotoğrafın ayrı dokuları vardır. Modeli döndürdüğünüzde görüntüleyici bu dokuları çekim yönüne ve yüzeyin o kameradan görünürlüğüne göre birleştirir. **Fotoğraf / model** görünümünde kaynak çekimi aynı kameradan bakılan modelle karşılaştırabilirsiniz. GLB ve OBJ dosyaları her yönden kullanılabilen ortak fotoğraf dokusunu taşır.

## Anatomik düzenleme · 1.4

**Yan yana** görünümünde **Burun sırtı kemeri** kaydırıcısını +2 mm’ye getirin. Profilden sırt ile uç üstü geçişini, çaprazdan yan duvarların genişlemesini izleyin. **Fark haritası** gerçek nokta hareketlerini gösterir. **Kanat açıklığı** için aynı karşılaştırmayı alttan yapabilirsiniz. Kaydedilmiş bir eski modelde **Burun tabanını güncelle** aynı yüzeyden yeni bir düzenleme kopyası üretir. Etiket ve fırça ayarlarını devralır.

| Araçlar | Dayanaklar ve uygulanan hareket |
|---|---|
| Kemer, kök, sırt genişliği, uç üstü çukurluğu | [Sırt ve iki yan duvar](docs/dorsum.md) |
| Uç çıkıklığı, uç kalkıklığı, uzunluk, kolumella | [Uç kubbeleri, uç altı ve deliklerin iç kenarı](docs/tip.md) |
| Uç genişliği, kanat tabanı genişliği, kanat açıklığı, eğrilik düzeltme | [Kanatlar, serbest kenar ve enine kesitler](docs/alar.md) |

## Çalıştırma

Bu Mac’te Finder’dan proje klasöründeki **[RHINOVA Aç.command](<RHINOVA Aç.command>)** dosyasına çift tıklayın. Stüdyo hazır olduğunda tarayıcı açılır. **Çalışma alanları** bölümünden bir örnek seçebilir veya **Yeni simülasyon** ekranında kendi üç fotoğrafınızı yükleyebilirsiniz.

Bu projede test edilen donanım Apple M4 Pro (12 CPU, 16 GPU çekirdeği), 24 GiB birleşik bellek ve macOS 26.5. Node.js 20.19+ veya Vite 7 ile uyumlu daha yeni Node, npm, Python 3 ve ilk kurulum için internet gerekir. Kurulum betiği CPython 3.11 sanal ortamını, kilitli bağımlılıkları ve toplam yaklaşık 20,4 MB model verisini hazırlar. CUDA zorunlu değildir.

```sh
./scripts/start.sh
```

Tarayıcıda **http://127.0.0.1:8765** adresini açın. Bağımlılık ve ağırlıklar bu Mac’e kuruldu. Üretim arayüzü derlenmişse `./scripts/serve_local.sh` doğrudan çevrimdışı başlatır. Yeniden kurulum için `./scripts/setup.sh`, farklı port için `RHINOVA_PORT=8768 ./scripts/start.sh` kullanılabilir. macOS/Apple Silicon çalıştırıldı. Diğer POSIX sistemlerinde uyumlu MediaPipe tekerleği bulunmalıdır. Windows kurulumu doğrulanmadı.

## İlk simülasyon

1. Yeni çalışmaya ad verin. Ön görünümde yüz düz ve ifade nötr olsun. “Sağ çapraz” kişinin sağ yanağının göründüğü, burnun görüntüde sağa baktığı çekimdir. Her alan seçtiğiniz fotoğraftaki gerçek pozu denetler.
2. Gerekirse ilgili çekimde **Aynala** seçin. Farklı kişiler için ayrı çalışma alanı açın. **Video ve ek açılar** altında göz hizasından sağ ve sol tam profil ekleyerek kemer ve uç siluetini doğrudan fotoğrafla destekleyin. Alt çekim burun deliklerinin görünür sınırını, **Arka saç** fotoğrafı kafa arkasının dokusunu destekler. Arka çekimde tepe ve ense kadrajda kalsın.
3. Çekim kartında görünen yüz genişliği, dokuyu besleyen gerçek piksel sayısını gösterir. Yakın planda daha net bir model için özgün fotoğrafları kullanın ve yüz genişliğini yaklaşık 500 piksel veya üstünde hedefleyin. **Rekonstrüksiyon ayarları → Cilt dokusu** altında küçük kırmızı izleri hafifletebilir veya özgün ten dokusunu seçebilirsiniz. Aynı bölümde motor, atlas boyutu ve fiziksel ölçek ayarlanır. **3D modeli oluştur** ile başlayın.
4. Sol tuşla veya tek parmakla modeli döndürün. Tekerlek ya da iki parmakla yaklaşın. **Yan yana** karşılaştırmasında **Buruna odaklan** ile kemeri veya uç çıkıklığını değiştirin. İki burun aynı açıdan ve aynı büyütmeyle görünür. **Fotoğraf / model** ile kaynak çekimi karşılaştırabilirsiniz. Fark haritası gerçek vertex yer değişimini gösterir. Anatomik başlangıç noktaları ve etki alanları düzeltilebilir.
5. **Dışa aktar** menüsünden orijinal veya düzenlenmiş GLB, OBJ paketi, JSON, CSV, PNG, karşılaştırma paftası veya PDF alın. JSON aynı kaynak modele tekrar uygulanabilir.

## Veri seti ve çalıştırılabilir örnek

Bu makinenin **Çalışma alanları** bölümünde üç London geliştirme kişisi, daha sonra denenen London 120 ve gerçek video örneği bulunur. İlk London kişisinde iki ek profil, video örneğinde alt çekim vardır. HSRD 0040 gerçek bir arka saç fotoğrafını kullanır. Kaynakları, modelleri ve paftaları `runtime/` içinde özeldir. Araştırma kullanımı için karşılaştırılabilir dokuz gerçek fotoğrafı yeni kurulumda edinmek ve düzenlenebilir örnekleri oluşturmak için uygulama açıkken ikinci terminalde çalıştırın.

```sh
.venv/bin/python scripts/fetch_benchmark_data.py london
.venv/bin/python scripts/jury_run.py runtime/london/001 runtime/london/083 runtime/london/173 --name-prefix London --output runtime/demo-exports
```

Dokuz temel fotoğraf [üç kişi klasöründe](runtime/london), altı profil [ayrı klasörde](runtime/london_profiles), referans taraması ve gerçek hareket videosu [doğrulama verilerinde](runtime/validation) bulunur.

Diğer doğrulama kaynakları ve kullanım şartları [veri kartında](DATASET_CARD.md). Organizasyonun resmi geliştirme ve gizli test çekimleri teslim edilen kaynak koda dahil değildir. Günlük kullanımda örnek veri indirmek gerekmez.

## Algoritma ve lisans

Google MediaPipe Face Landmarker ve Selfie Multiclass (Apache-2.0) gerçek görüntüler üzerinde çalışır. İsteğe bağlı tam profilde yoğun noktalar bulunamazsa OpenCV YuNet ve fotoğraftaki dış kontur kullanılır. RHINOVA kamera pozlarını ve 3B yüzü çok açılı gözlemlere uydurur, burun bölgesini ağırlıklandırır ve fotoğraf piksellerinden UV atlası oluşturur. Hızlı, detaylı ve hibrit motorlar aynı anatomik indisleri korur. Detaylı motor fotometrik yüzey araması yapar. Kafanın görünmeyen arka bölgesi öncülle tamamlanır. [Mimari](ARCHITECTURE.md) · [Model araştırması ve lisansları](MODEL_CARD.md) · [Bağımlılık lisansları](THIRD_PARTY_LICENSES.md)

Google ağırlıklarının model kartları Apache-2.0, YuNet ağırlığının model dizini MIT lisansını belirtir. Araştırılan DECA, MICA ve Skullptor ticari olmayan/araştırma koşulları nedeniyle aktif dağıtıma alınmamıştır. HEIF okuma tekerleğinin içerdiği kodeklerin GPLv2/LGPL koşulları dağıtım biçimine göre ayrıca değerlendirilmelidir. Gönüllü görüntüleri ile bunlardan türetilen modeller kişisel veridir.

## Test ve jüri

```sh
.venv/bin/python -m pytest -q
npm test --prefix frontend
node benchmarks/browser.mjs
```

Tarayıcı benchmark’ı için Chrome, derlenmiş arayüz ve yerel London örnekleri gerekir. Başka bir platformda `CHROME_PATH` belirtilebilir. Ölçüm gerçek ilk yüklemeden dokulu WebGL çizimine kadardır. Python testleri yerel görsel veri eksikse ilgili gerçek veri testini “skipped” olarak bildirir.

- [Gerçek ölçümler](BENCHMARKS.md) ve [test raporu](TEST_REPORT.md)
- [F1–F19 karşılığı ve puanlama koşulları](HACKATHON_CHECKLIST.md)
- [Jüri akışı, ekran kaydı ve teslim](JURY_DEMO.md)
- [Sınırlar ve gizlilik](LIMITATIONS.md)
- [Yedi slaytlık yerel sunum](runtime/teslim/RHINOVA_AI_Sunum.pdf) · [yerel teknik rapor](runtime/teslim/RHINOVA_AI_Teknik_Rapor.pdf) · [2 dk 21 sn ekran kaydı](runtime/teslim/RHINOVA_AI_Gelistirme_Demosu.webm)

Sunum ve raporda özel yerel araştırma çıktıları kullanılır. Bu nedenle `runtime/teslim/` Git dışında kalır. Yerel stüdyo çalışırken `node scripts/record_demo.mjs` London 083 araştırma örneğiyle ekran kaydını ve PDF görsellerini üretir. Ardından `.venv/bin/python scripts/build_submission.py` kayıtlı geliştirme ölçümlerinden iki PDF’yi günceller.

## Verileri kaldırma

Çalışma alanı listesindeki silme işlemi ilgili kişinin kaynaklarını, model revizyonlarını ve sunucu önbelleğini kaldırır. İndirilen dışa aktarım kopyaları, ekran kayıtları, sistem yedekleri ve tarayıcı indirmeleri ayrıca yönetilir. Etkinlik sonunda sunucuyu durdurun, `.venv/bin/python scripts/clean_private.py` ile dizinleri listeleyin. `--erase` ve açık onay bütün yerel çalışma verilerini kaldırır. SSD/APFS ve işletim sistemi yedekleri üzerinde fiziksel güvenli silme iddiası yoktur.

**Bu uygulama görsel simülasyon amacıyla geliştirilmiştir. Tıbbi teşhis, cerrahi planlama doğruluğu veya ameliyat sonucu garantisi sağlamaz.**
