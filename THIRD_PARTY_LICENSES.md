# Üçüncü taraf bileşenler ve ağırlıklar

Uygulama kaynak kodu, her üçüncü taraf bileşenin lisansını korur. Bağımlılık tekerlekleri, model ağırlıkları, gerçek yüzler ve araştırma arşivleri git teslimine girmez. Bu liste, canlı kullanılan bileşenlerle araştırılan adayları ayrı gösterir.

| Kullanılan bileşen | Dağıtıcı / lisans | İşlev |
|---|---|---|
| MediaPipe Tasks 0.10.21, kanonik yüz ve çekim kılavuzuna türetilen çizgi verisi | Google, Apache-2.0 | Nokta algılayıcı çalışma zamanı ve UV topolojisi. [Depo lisansı](https://github.com/google-ai-edge/mediapipe/blob/v0.10.21/LICENSE) |
| Face Landmarker FP16 v1 | Google; LiteRT dağıtım kartı Apache-2.0 | Yüz algılama, 478 nokta ve ifade. [Model kartı](https://huggingface.co/litert-community/MediaPipe-FaceLandmarker) |
| Selfie Multiclass FP32 v1 | Google; LiteRT dağıtım kartı Apache-2.0 | Saç ve yüz derisi segmentasyonu. [Model kartı](https://huggingface.co/litert-community/MediaPipe-ImageSegmenter-Selfie-Multiclass) |
| YuNet 2023mar FP32 ONNX (232.589 bayt) | Shiqi Yu ve katkıda bulunanlar, OpenCV Zoo profil algılama dizinindeki dosyalar MIT. OpenCV FaceDetectorYN çalışma zamanı Apache-2.0 | İsteğe bağlı tam profil yüz kutusu ve görünen özellikler. [Sabit dağıtım ve lisans](https://github.com/opencv/opencv_zoo/tree/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/face_detection_yunet), [telif bildirimi ve MIT metni](docs/licenses/YuNet-MIT.txt). |
| NumPy, SciPy, psutil | BSD-3-Clause | Sayısal çözüm ve sistem bilgisi. Dağıtılan tekerleklerde alt bileşen bildirimleri de bulunur. |
| OpenCV 4.11, opencv-contrib-python | OpenCV Apache-2.0; paketleme ve dahil edilen kodeklerin bildirimleri ayrıdır | Görüntü, kamera ve video. [OpenCV](https://opencv.org/license/) · [Wheel lisansları](https://github.com/opencv/opencv-python#licensing) |
| Pillow 12.2 | MIT-CMU / HPND | Görüntü çözme, yön düzeltme ve çıktı. [Lisans](https://pillow.readthedocs.io/en/stable/about.html#license) |
| pillow-heif 1.2.0 | Python kaynak BSD-3-Clause. Dağıtıcının macOS wheel bildirimi GPLv2; libheif ve libde265 LGPLv3, x265 GPLv2 | HEIC/HEIF okuma. Dağıtım planında tekerleğin kendi koşulları ayrıca dikkate alınır. `pillow_heif-1.2.0.dist-info/licenses/LICENSES_bundled.txt`. [Proje](https://github.com/bigcat88/pillow_heif) |
| FastAPI ve Trimesh | MIT | Yerel API ve dokulu GLB. [FastAPI](https://github.com/fastapi/fastapi/blob/master/LICENSE) · [Trimesh](https://github.com/mikedh/trimesh/blob/main/LICENSE.md) |
| Uvicorn, Starlette, ReportLab | BSD lisans ailesi | Yerel HTTP, yanıt ve PDF. Lisanslar kurulu Python dağıtımlarında bulunur. |
| python-multipart, Playwright | Apache-2.0 | Yükleme ayrıştırması ve araştırma otomasyonu. |
| React, React DOM, Vite, Three.js, Vitest | MIT | Arayüz, WebGL ve testler. [Three.js](https://github.com/mrdoob/three.js/blob/dev/LICENSE) |
| TypeScript | Apache-2.0 | Derleyici. |
| Lucide | ISC; Feather kökenli simgelerde MIT | Arayüz simgeleri. [Lisanslar](https://lucide.dev/license) |
| Inter variable | Rasmus Andersson, SIL Open Font License 1.1 | Yerel web yazı tipi. [Inter](https://github.com/rsms/inter/blob/master/LICENSE.txt) |
| Face Research Lab London Set, HSRD-100 ve Gros–Straub baş hareketi videoları | Atıf ve amaçlar veri seti kartında | Yalnız geliştirme, ölçüm ve yerel araştırma demosu. [Veri kartı](DATASET_CARD.md) |

Dört kurulum dosyasının tam URL, boyut ve SHA-256 değerleri [kurulum betiğinde](scripts/fetch_models.py) bulunur. Tüm Python sürümleri `requirements.txt`, ön uç bağımlılıkları ve lisans kimlikleri `frontend/package-lock.json` ile kayıtlıdır. Hazır ağırlıklar üzerinde yeniden eğitim yapılmadı. Kaynak kodla birlikte dağıtılacak ön uç paketi için üçüncü taraf lisans metinleri de saklanır.

## Çalışma zamanına dahil edilmeyen araştırma adayları

DECA, MICA, Skullptor ve kimi bağımlılıklarında araştırma / ticari olmayan kullanım kısıtları vardır. FLAME 2023 Open ile eski FLAME modelleri ve doku verilerinin koşulları farklıdır. VGGT'nin ilk checkpoint’i ile ticari checkpoint’i ayrı koşullara tabidir. Bunların hiçbiri çalışan algoritmaya veya teslimdeki ikili dosyalara dahil edilmedi. Her aday için kod, ağırlık ve donanım bilgileri [model kartında](MODEL_CARD.md) yer alır.

Yarışma raporunun 10.5 bölümünde Pro Sicht’in proje kullanım hakkı tanımlanır. Üçüncü tarafların lisansları geçerli kalır. Gönüllülerin çekimleri ve kişisel modelleri bu hak devrinin dışında tutulur.
