# Görüntü işleme bileşenleri

Kurulum yalnızca aşağıdaki dört sabit dosyayı indirir ve SHA-256 özetlerini denetler. Sürüm kontrolü model ağırlıklarını ve kişisel verileri hariç tutar. Algılama sırasında ağ bağlantısı kullanılmaz.

| Bileşen | Kaynak ve koşullar |
|---|---|
| MediaPipe Tasks Python 0.10.21 | Google LLC, Apache-2.0. [Sürüm ve lisans](https://github.com/google-ai-edge/mediapipe/blob/v0.10.21/LICENSE) |
| Face Landmarker FP16 v1 (3.76 MB) | Google model paketi, [resmî dokümantasyon](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker) ve oradan bağlantılanan [paket kartı, Apache-2.0 ve SHA-256](https://huggingface.co/litert-community/MediaPipe-FaceLandmarker). Algılayıcı, 478 noktalı FaceMesh V2, 52 katsayılı ifade ağı ve geometri metaverisi içerir. |
| Selfie Multiclass 256×256 FP32 v1 (16.37 MB) | Google MediaPipe Image Segmenter, altı sınıflı piksel segmentasyonu. Saç ve cilt maskeleri görünür bölge dokulamasında kullanılır. [Google dokümantasyonu](https://developers.google.com/edge/mediapipe/solutions/vision/image_segmenter), [ağırlık kartı ve Apache-2.0](https://huggingface.co/litert-community/MediaPipe-ImageSegmenter-Selfie-Multiclass). |
| OpenCV Zoo YuNet FP32 2023mar (232.589 bayt) | Tam profil yedek algılayıcısı. Shiqi Yu ve katkıda bulunanlar, MIT. ONNX SHA-256 `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4`. OpenCV FaceDetectorYN kodu Apache-2.0. [Sabit kaynak ve model](https://github.com/opencv/opencv_zoo/tree/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/face_detection_yunet), [MIT metni](licenses/YuNet-MIT.txt). |
| Canonical Face Model | Google MediaPipe v0.10.21 kaynak ağacındaki 468 vertex'li, UV koordinatlı yüz geometrisi. [Dosya](https://github.com/google-ai-edge/mediapipe/blob/v0.10.21/mediapipe/modules/face_geometry/data/canonical_face_model.obj), [depo lisansı](https://github.com/google-ai-edge/mediapipe/blob/v0.10.21/LICENSE). |
| NumPy, SciPy, Pillow, OpenCV | Görüntü/lineer cebir yardımcıları. [NumPy](https://numpy.org/doc/stable/license.html), [SciPy](https://scipy.org/about/), [Pillow](https://pillow.readthedocs.io/en/stable/about.html#license), [OpenCV](https://opencv.org/license/). |

## Poz ve kalite

Tüm fotoğraflar EXIF yönü uygulanmış ve isteğe bağlı olarak ayna kaydı geri çevrilmiş RGB görüntüsü olarak işlenir. Sağ çapraz, kişinin sağ yanağını gösterir. Kameranın karşısından bakıldığında bu pozda burun ucu görüntünün sağına yönelir. Yoğun noktalı fotoğraflarda yaw ve pitch, Face Landmarker dönüşüm matrisindeki yüz normalinden gelir. Anatomik sağ-sol her görüntüden mutlak olarak anlaşılamaz. Kullanıcı ön kamera ayna bilgisini seçmelidir.

Yükleme kontrolü yüz sayısı, poz, kesilmiş kadraj, çözünürlük, burun üzerindeki netlik/parlaklık ve ifade katsayılarını inceler. Göz çevresinde gölge ve parlama bir uyarı üretir. Gözlüğü ve bütün örtülme biçimlerini sınıflandıran ayrı bir model yoktur. Veri setleri arası farklara, profillere ve ışığa duyarlılık devam eder. Aynı kişiyi doğrulamak için biyometrik tanıma yapılmaz. Farklı kişilerin yüzleri aynı oturuma yüklenmemelidir.

OpenCV video çözümleyicisi en fazla 20 saniyelik kaynakta 32 kareyi örnekler. Aynı doğrulama gerçek RGB karelerine uygulanır. Fotoğraflardan veya daha iyi seçilmiş karelerden en az 10° ayrılan, en fazla 6 net açı tutulur. Dönüş içermeyen videoda haklı olarak sıfır ek açı bulunabilir. FPS ve kare sayısı dosyanın codec bilgisinden gelir, değişken kare hızlı videolarda kayıt saniyesi yaklaşık değerdir. Üretilen RGB, landmark, kaynak türü ve kare indeksi rekonstrüksiyon girdisidir.

JPEG, PNG, WebP ve HEIF/HEIC fotoğrafları dosya içeriği üzerinden çözülür. Optik 35 mm eşdeğeri EXIF etiketi bulunur ve dijital yakınlaştırma belirtilmezse piksel odak uzaklığı, yönü düzeltilmiş ve yeniden boyutlandırılmış görüntünün köşegeninden tahmin edilir. Kırpılmış veya yazılımla yeniden işlenmiş bir dosyadaki kopyalanmış EXIF bilgisi bu tahmini yanıltabilir.

Face Landmarker isteğe bağlı tam profil çekiminde yüz bulamadığında YuNet tek bir yüz kutusu ile beş özellik adayı verir. Algılayıcı karşı göz ve karşı ağız köşesini de tahmin edebildiği için yüz yönünü sınadıktan sonra yalnızca görünen tarafın gözünü ve ağız köşesini saklarız. Selfie Multiclass maskesinin yakınında orijinal RGB ve yerel arka plan rengi karşılaştırılır. Burun ucu, YuNet adayının yakınındaki dış konturdan gelir. Netlik, pozlama ve kadraj kontrolleri profil için de uygulanır. Bu kolda ±90° değeri nominal yön bilgisidir. Baş eğimi ölçülmez. Yanlış yönde, birden fazla yüz içeren veya silueti yeterince ayırt edilemeyen fotoğraf reddedilir.
