"""Create an offline seven-slide jury deck and project report from actual local run records."""

from pathlib import Path
import base64
import json
import os
import subprocess
import tempfile
from statistics import median
from decimal import Decimal, ROUND_HALF_UP
from shutil import which

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runtime" / "teslim"
OUT.mkdir(parents=True, exist_ok=True, mode=0o700)


def read(rel):
    return json.loads((ROOT / rel).read_text())


def tr(value, digits=2):
    precision = Decimal(1).scaleb(-digits)
    rounded = Decimal(str(value)).quantize(precision, rounding=ROUND_HALF_UP)
    return format(rounded, "f").replace(".", ",")


def integer(value):
    return format(value, ",").replace(",", ".")


def source_img(p):
    path = ROOT / p
    return (
        "data:image/"
        + ("jpeg" if path.suffix == ".jpg" else "png")
        + ";base64,"
        + base64.b64encode(path.read_bytes()).decode()
    )


def study(name):
    return read("benchmarks/" + name + "_metrics.json")


bm = study("heldout_browser_v13")
rows = bm["rows"]
motion = study("motion_v13")
faces = study("heldout_faces_v13")
scan_sets = [study("cross_capture_v13"), study("cross_capture_v13_reserve")]
scan_rows_all = [case for cohort in scan_sets for case in cohort["results"]]
video = study("real_video")
retake = next(case for case in read("benchmarks/cross_capture_v13_retest.json")["results"] if case["pose"].startswith("HSR0015-"))
assert retake["status"] == "scored"
photodetail = study("refined_texture_v13")["median_highpass_cosine"]
cranial = study("cranial_outline")
turns = [record["meridian_turn_p90_deg"] for record in cranial["subjects"].values()]
coarse = [item["before"] for item in turns]
smooth = [item["after"] for item in turns]
head_profiles = cranial["withheld_profiles"]
profiles = [p["same_source_rows"] for r in faces["rows"] for p in r["profiles"] if p.get("same_source_rows")]
fitted = [p["fitted_median_abs_x_px"] for p in profiles]
template = [p["template_median_abs_x_px"] for p in profiles]
wins = sum(a < b for a, b in zip(fitted, template))
assert not bm["external_requests"]
scored = [r for r in scan_rows_all if r["status"] == "scored"]
after = motion["after"]
sweeps = [row for engine in motion["extreme_sweeps"].values() for row in engine]
assert all(row["maximum_flips"] == row["maximum_intersections"] == 0 for row in sweeps)
sweep_count = sum(row["cases"] for row in sweeps)
cold = next(row["upload_to_editable_s"] for row in rows if row["cold_pipeline"])
warm = [row["upload_to_editable_s"] for row in rows if not row["cold_pipeline"]]
texture = [row["texture_s"] for row in rows]
scalp = [row["scalp_segmentation_projection_s"] for row in rows]
shotdir = Path("runtime/qa/submission-v13")
comparison = source_img(shotdir / "comparison.png")
edited = source_img(shotdir / "model-side.png")
consent = '<a href="https://doi.org/10.6084/m9.figshare.5047666">DeBruine ve Jones, Face Research Lab London Set (2017), CC BY 4.0</a>'
scan_credit = '<a href="https://huggingface.co/datasets/digitalrealitylab/HSRD-100">Digital Reality Lab, HSRD-100, CC BY 4.0</a>'
scan_rows = "".join(
    f'<tr><td>{r["pose"].split("-")[0]}</td><td>{tr(r["photo_model"]["all_face"]["median_mm"])} / {tr(r["unmodified_template"]["all_face"]["median_mm"])}</td>'
    f'<td>{tr(r["photo_model"]["nasal"]["median_mm"])} / {tr(r["unmodified_template"]["nasal"]["median_mm"])}</td></tr>'
    for r in scored
)
css = """
*{box-sizing:border-box}body{margin:0;font-family:Arial,sans-serif;color:#132c31}
h1,h2,h3,p{margin:0}h1,h2{letter-spacing:-.044em}h2{font-size:47px;line-height:1.04;margin:0 0 23px;font-weight:650}
h3{font-size:23px;margin:10px 0}p,li{font-size:22px;line-height:1.36}
section{position:relative;overflow:hidden;break-after:page;background:#f4f5ee}section:last-of-type{break-after:auto}
.page{padding:46px 58px;width:1120px;height:630px}.dark{background:#10292c;color:#f6f5ec}
.dark a{color:#92e1ce}.accent{color:#1d7168}.dark .accent{color:#9ce4ce}.k{font-size:17px;font-weight:bold;letter-spacing:.03em;margin-bottom:20px}
.foot{position:absolute;bottom:24px;left:58px;right:58px;border-top:1px solid #a4b7ab;padding-top:10px;font-size:13px;color:#526760}
.dark .foot{color:#b7d1c6;border-color:#4d6963}a{color:#285d5c;text-decoration:none}
.pair{display:grid;grid-template-columns:1fr 1.14fr;gap:30px;align-items:center}.pair img{width:100%;max-height:355px;object-fit:contain}
.screen{width:100%;height:310px;object-fit:contain;background:#12202b}
.lead{font-size:32px;line-height:1.2;letter-spacing:-.02em;max-width:840px}
.t{width:100%;border-collapse:collapse;margin-top:15px;font-size:21px}
.t td,.t th{padding:10px 12px;border-bottom:1px solid #acb8ae;text-align:left}.t th{font-size:15px;color:#45615a}
.num{font-size:60px;line-height:1;letter-spacing:-.05em;color:#187265}
.copy{margin-top:20px;max-width:960px}.copy p+p{margin-top:14px}.row{display:flex;gap:36px;margin:24px 0}.row div{flex:1}.row h3{font-size:21px}
.flow{border-top:1px solid #91aaa0;padding:12px 0;display:grid;grid-template-columns:170px 1fr;gap:22px}.flow strong{font-size:24px}.flow p{font-size:20px}
.mini{font-size:15px;line-height:1.35;color:#4c635c;margin:8px 0}.dark .mini{color:#a8c4bc}
@page{size:1120px 630px;margin:0}
"""
def page(title, content, footer="", dark=False):
    return f'<section class="page {"dark" if dark else ""}"><h2>{title}</h2>{content}<div class="foot">{footer}</div></section>'


table = "".join(
    f"<tr><td>London {r['subject']}</td><td>{tr(r['upload_to_editable_s'])} sn</td><td>{tr(r['server_seconds'])} sn</td></tr>"
    for r in rows
)
slide1 = """<section class="page dark"><div class="k accent">Marmara Bölgesi Yapay Zekâ Hackathonu · Aralık 2026</div>
<h1 style="font-size:106px;line-height:1.03;margin:80px 0 20px">RHINOVA AI</h1>
<p class="lead">Üç fotoğraftan düzenlenebilir bir yüz. Burun şeklindeki değişiklikleri kişinin kendi dokusu üzerinde altı açıdan inceleme.</p>
<div class="foot">Sürüm 1.3 · Yerel görsel simülasyon · Apple M4 Pro, 24 GiB birleşik bellek</div></section>"""
slide2 = page(
    "Aynı kişinin fotoğrafı ve modeli",
    f'<img style="display:block;width:100%;height:376px;object-fit:cover;object-position:50% 45%;background:#171e25" src="{comparison}" alt="London 083. Solda sağ çapraz çekim, sağda aynı kameradan üretilen yüz."><div style="display:flex;font-size:19px;margin-top:8px"><span style="width:50%">Kaynak fotoğraf</span><span>Eşlenmiş 3B görünüm</span></div>',
    f"London 083 · Sağ çapraz kaynak çekim ve eşlenmiş 3B kamera · {consent}",
)
slide3 = page(
    "Fotoğraftan düzenlenebilir yüzeye",
    """<div class="flow"><strong>Çekim</strong><p>Ön ve iki çapraz çekim yön, netlik ve pozlama kontrolünden geçer. Face Landmarker göz, burun ve ağız noktalarını çıkarır.</p></div>
<div class="flow"><strong>Burun</strong><p>Perspektif kamera ile yüz birlikte çözülür. Burun köprüsü ve uç çok açılı gözlemlere uyar. Burun deliğinin kenarı ve sığ girişi üçgen yüzeydir.</p></div>
<div class="flow"><strong>Saç ve cilt</strong><p>Saç hacmi fotoğraf siluetlerinden gelir. Yerel renk düzeltmesi küçük kırmızı izleri hafifletir. Kullanıcı özgün ten dokusunu seçebilir.</p></div>
<div class="flow"><strong>Ek görüş</strong><p>Tam profil burun konturuna, arka çekim saça ve enseye bilgi sağlar. Videodan seçilen kareler geometri ve dokuda kullanılır.</p></div>""",
    "Özgün bileşenler · Çok açılı yüz uyumu, doku birleştirme, kafa silueti ve düzenleme alanları",
)
slide4 = page(
    "Kemer ve uç değişimini aynı açıdan izleme",
    f'<div class="pair" style="grid-template-columns:.68fr 1.55fr"><div class="copy"><p>Altı temel ve altı ek araç, buruna bağlı bölgeleri düzenler.</p>'
    '<p>Yan yana görünümde iki kamera aynı burun bölgesine odaklanır.</p>'
    '<p class="mini">Ölçülen göz aralığı veya fiziksel referans kişisel ölçeği belirler. Referanssız değerler tahmini mm olarak gösterilir.</p></div>'
    f'<img style="max-height:370px" src="{edited}" alt="Orijinal ve düzenlenmiş burnun eşlenmiş profil görünümü"></div>',
    "Gerçek zamanlı stüdyo kaydı · London 083 · Hibrit motor, 2048 × 2048 doku",
)
slide5 = page(
    "Beş yeni kişide üretim süresi",
    f'<div class="pair" style="grid-template-columns:1.3fr 1fr"><table class="t"><thead><tr><th>Çalışma</th><th>Tarayıcıda toplam</th><th>Sunucuda</th></tr></thead>{table}</table>'
    f'<div class="copy"><p class="num">{len(rows)} / {len(rows)}</p><h3>Düzenlenebilir model</h3><p class="mini">Geliştirme kişileri dışlandı. Katılımcılar görüntüler açılmadan önce seçildi. Üç çekim kişi başına ayrı oturumda işlendi.</p></div></div>'
    f'<p class="mini" style="margin-top:25px">İlk üretim {tr(cold)} sn. Aynı sunucudaki sonraki dört üretim {tr(min(warm))}–{tr(max(warm))} sn. Chrome {bm["browser"].split(".")[0]}, hibrit motor, 2048² doku.</p>',
    "İlk dosya seçiminden dokulu, düzenlenebilir WebGL görüntüsüne ve iki animasyon karesine kadar geçen gerçek süre.",
)
slide6 = page(
    "Geometri ne kadar benziyor?",
    f'<div class="copy"><p class="lead">Beş yeni kişinin üretim dışında tutulan on profilinde burun konturu sapmasının medyanı <b class="accent">{tr(median(fitted))} px</b>. Kanonik yüzde {tr(median(template))} px.</p>'
    f'<p>Kişisel yüzey {wins}/{len(fitted)} profilde şablondan daha yakın çıktı. Profiller burun dışındaki alın, dudak ve çene noktalarıyla hizalandı.</p>'
    f'<p>İki ayrı HSRD-100 grubunda ilk denemeler toplam {len(scored)}/{len(scan_rows_all)} kişide model üretti. Ek yüz aramasıyla daha önce elenen HSR0015 sonraki tanılayıcı denemede de işlendi.</p></div>'
    f'<table class="t" style="font-size:17px"><tr><th>Kişi</th><th>Yüz, kişisel / şablon (mm)</th><th>Burun, kişisel / şablon (mm)</th></tr>{scan_rows}</table>',
    "Dış kontur fotoğraf pikseliyle, yüzey uzaklığı hizalanmış taramanın ölçeğiyle ölçüldü. İnsan gözüyle benzerlik puanı jüriye aittir.",
)
slide7 = page(
    "Kapsam, lisanslar ve canlı gösterim",
    f'<div class="flow"><strong>Akıcılık</strong><p>Çalışan Chrome editöründe 80 ardışık kaydırıcı adımı. Medyan kare aralığı {tr(after["median_frame_ms"],1)} ms, yüzde 95 değeri {tr(after["p95_frame_ms"],1)} ms. {sweep_count} uç ayar birleşiminde ters üçgen veya öz-kesişim görülmedi.</p></div>'
    '<div class="flow"><strong>Lisans</strong><p>Google Face Landmarker, Selfie Multiclass ve kanonik yüz Apache-2.0 kaynaklarına dayanır. Profil algılayıcısı OpenCV YuNet ağırlıkları MIT lisanslıdır.</p></div>'
    '<div class="flow"><strong>Sınırlar</strong><p>Görünmeyen ense, saç telleri ve burun deliğinin iç derinliği tahminidir. Doğrulanmış cerrahi sonuç veya klinik ölçüm hassasiyeti sunulmaz.</p></div>'
    '<div class="flow"><strong>Canlı demo</strong><p>Modeli döndürün, burun sırtı ve uç şeklini değiştirin, iki görünümü karşılaştırın ve düzenlemeyi dokulu GLB ile JSON olarak kaydedin.</p></div>',
    "Kişisel görüntüler cihazda işlenir. Araştırma oturumları ile resmî gizli test çıktıları ayrı tutulur.",
    True,
)


def html(title, style, body):
    return (
        '<!doctype html><html lang="tr"><meta charset="UTF-8"><title>'
        + title
        + "</title><style>"
        + style
        + "</style><body>"
        + body
        + "</body></html>"
    )


slides = html("RHINOVA AI • Jüri sunumu", css, slide1 + slide2 + slide3 + slide4 + slide5 + slide6 + slide7)

report_css = (
    css
    + """
@page{size:A4;margin:0}.report{width:210mm;height:297mm;padding:21mm 18mm;background:#fff}.report h1{font-size:42px;margin:20px 0 16px}.report h2{font-size:29px;margin:0 0 18px}.report h3{font-size:18px;margin:20px 0 8px}.report p,.report li{font-size:15px;line-height:1.52}.report .t{font-size:14px}.report .t th{font-size:12px}.report .t th,.report .t td{padding:9px 6px}.report .foot{left:18mm;right:18mm;font-size:11px}.report .k{font-size:14px}.report p+p{margin-top:11px}.report a{text-decoration:underline}.report .small{font-size:12px}
"""
)


def reportpage(body, n):
    return f'<section class="report"><div class="k accent">RHINOVA AI · Teknik değerlendirme · v1.3</div>{body}<div class="foot">Marmara Bölgesi Yapay Zekâ Hackathonu · Geliştirme sürümü · {n} / 3</div></section>'


r1 = reportpage(
    f"""<h1>Fotoğraftan kişiye özgü 3B burun simülasyonu</h1>
<p>RHINOVA AI ön ve iki çapraz yüz fotoğrafından tarayıcıda 360° döndürülebilen, dokulu bir baş üretir. Kullanıcı altı temel veya altı ek burun aracını seçip geometriyi düzenleyebilir. Her senaryo, korunmuş orijinal modelden hesaplanır.</p>
<h3>Üç görünümden geometriye</h3>
<p>Yükleme sırasında yüz sayısı, yön, pozlama, kadraj ve burun netliği denetlenir. MediaPipe Face Landmarker yüz noktalarını saptar. Perspektif kamera ve kişisel yüzey dönüşümlü çözülür. Görünürlük ve kaynak netliği her çekimin katkısını belirler. İsteğe bağlı profilde yoğun yüz noktaları elde edilemezse YuNet ve RGB dış sınırı kullanılır.</p>
<p>Hibrit motor çoklu görüşlerde desteklenen ince yüzey ayrıntısını işler. Burun deliklerinin kenarı, sığ iç yüzeyi ve çevresindeki kanatlar yerel üçgenlerden oluşur. İç derinlik için sınırlı bir anatomik öncül kullanılır. Saç ve alın siluetleri baş hacmini sınırlar. Ek ara yüzey halkaları tepe ve ense geçişlerini yumuşatır.</p>
<h3>Gerçek görüntüden renk ve saç</h3>
<p>Bir UV atlası düşük frekanslı rengi birleştirir. İnce fotoğraf ayrıntısı net ve uygun açılı kaynaklardan gelir. Küçük kırmızı izleri hafifletme seçeneği yalnızca renk örneklerini değiştirir. Özgün ten dokusu da seçilebilir. İki ayarda yüzey ve UV koordinatları birebir aynı kaldı. Üç geliştirme kişisinin dokuz kaynak açısında ince görüntü ayrıntısının fotoğrafla medyan benzerliği v1.2’de {tr(photodetail["before"],4)}, v1.3’te {tr(photodetail["after"],4)} oldu. Bu karşılaştırma giriş kameralarındaki doku aktarımını ölçer.</p>
<p>Selfie Multiclass saç ve yüz derisini ayırır. Ek arka çekim, gözlenen ense ve saça doku taşır. Görüntünün kapsamadığı bölgeler işaretlenir. Video kabul edilirse seçilen kareler hem kamera/yüz çözümüne hem de doku birleşimine katılır.</p>
<h3>Canlı düzenleme ve çıktı</h3>
<p>Kemer, uç çıkıklığı, uç kalkıklığı, uç genişliği, kanat tabanı ve sırt genişliği ayarlanır. Seçilen araca uygun kamera açılır. Profiller, çaprazlar, ön ve alt görünümde önce/sonra, perde, saydamlık ve fotoğraf karşılaştırması bulunur. İki senaryo, geri/ileri, dokulu GLB, OBJ/MTL+doku, değişiklik JSON’u, altı açı PNG paftası ve PDF değerlendirme çıktısı desteklenir.</p>""",
    1,
)
r2 = reportpage(
    f"""<h2>Yeni kişilerde üretim ve doğruluk</h2>
<p>London Set’in geliştirme sırasında kullanılan 001, 083 ve 173 numaralı kişileri çıkarıldı. Ön, çapraz ve tam profil çekimleri bulunan adaylardan katılımcı kodlarının sabit bir kuralla sıralanmasıyla beş kişi seçildi. Kişiler seçimden önce incelenmedi. Üretim her defasında yalnız üç fotoğrafla başladı.</p>
<table class="t"><tr><th>Araştırma kişisi</th><th>Yüklemeden düzenlemeye</th><th>Sunucuda üretim</th></tr>{table}</table>
<p class="small">Chrome {bm["browser"].split(".")[0]}, 1440 × 960, Apple M4 Pro, 24 GiB, hibrit motor ve 2048² doku. Yeni hizmetin açılışı {tr(bm["server_cold_start_s"])} sn. İlk üretim {tr(cold)} sn, sonraki dört oturumun medyanı {tr(median(warm))} sn. Her model {integer(rows[0]["vertices"])} vertex ve {integer(rows[0]["triangles"])} üçgen içerdi. Ağ gözleminde dış istek görülmedi.</p>
<h3>Üretime verilmeyen profiller</h3>
<p>On tam profil, alın, dudak ve çene sınırlarıyla hizalandı. Aynı görüntü satırlarında mutlak yatay burun konturu sapmasının görünüm medyanları karşılaştırıldı. Bu medyanların medyanı kişisel yüzeyde {tr(median(fitted))} px, ayrı hizalanan kanonik şablonda {tr(median(template))} px çıktı. Kişisel yüzey {wins}/{len(fitted)} görünümde daha yakındı. Kamera ve siluet çıkarma hatası da bu ölçüme dahildir.</p>
<h3>Ayrı çekim düzeneğinde bağımsız tarama</h3>
<p>İlk iki HSRD katılımcısından biri işlendi. Aynı katalog sırasından, incelenmeden seçilen iki ek kişiden de biri işlendi. HSR0015’in sol çaprazı ve HSR0028’in sağ çaprazı doğrulamadan geçmedi. Üretilen iki model LOD1 taramasına burun dışındaki 18 noktayla hizalandı.</p>
<table class="t"><tr><th>Kişi</th><th>Yüz, kişisel / şablon (mm)</th><th>Burun, kişisel / şablon (mm)</th></tr>{scan_rows}</table>
<p class="small">7.257 yüz ve 569 burun örneğinde en yakın tarama üçgenine medyan uzaklık. Fiziksel ölçek hizalama ile bulundu. Daha sonra yüzün görüntü içinde yeniden aranması eklendi. İlk elenen HSR0015 bu tanılayıcı tekrarda işlendi. Burun medyanı {tr(retake["photo_model"]["nasal"]["median_mm"])} mm, şablonda {tr(retake["unmodified_template"]["nasal"]["median_mm"])} mm idi. Tekrar, bağımsız deneme sayılarına katılmadı.</p>
<h3>Baş yüzeyinin pürüzsüzlüğü</h3><p>Aynı beş kişinin alnından enseye uzanan çizgilerde komşu parçaların dönme açısı ölçüldü. Kişi başına yüzde 90 değeri seyrek yüzeyde {tr(min(coarse))}–{tr(max(coarse))}°, sıklaştırılmış yüzeyde {tr(min(smooth))}–{tr(max(smooth))}° idi. Üretim dışındaki {head_profiles["views"]} kayıtlı profilde üst baş silueti örtüşmesi (IoU) {tr(head_profiles["coarse_mean_iou"],4)}’ten {tr(head_profiles["revised_mean_iou"],4)}’ya indi.</p>""",
    2,
)
r3 = reportpage(
    f"""<h2>Düzenleme, yeniden üretim ve sınırlar</h2>
<h3>Ölçek ve etkileşim</h3>
<p>Ölçülen gözbebekleri arası mesafe, iki etiket arası fiziksel uzunluk, kart veya dama tahtası kişisel ölçek için kullanılabilir. Ölçek referansı sağlanmadığında editör “Tahmini mm” gösterir. Nazofrontal ve nazolabial açı, projeksiyon, uzunluk, kanat tabanı ve simetri ayrı geometrik ölçümlerdir.</p>
<p>London 083 üzerinde Chrome’da gerçek kaydırıcı ile uygulanan 80 aralıkta medyan kare süresi {tr(after["median_frame_ms"],1)} ms ve yüzde 95 değeri {tr(after["p95_frame_ms"],1)} ms oldu. Üç kişi, iki motor ve {sweep_count} uç ayar birleşiminde ters üçgen veya öz-kesişim görülmedi. Prova, 12 aracın tarayıcı ve sunucu geometrisinin, geri alma, senaryo ve GLB/JSON dışa aktarımının tutarlılığını sınadı.</p>
<h3>Hesaplama ve video</h3>
<p>FastAPI, MediaPipe ve SciPy/OpenCV üretimi yerel CPU’da çalıştırır. Chrome WebGL modeli çizer. Beş yeni üretimde yüz dokusu hesaplaması {tr(min(texture))}–{tr(max(texture))} sn, saç segmentasyonu ve projeksiyonu {tr(min(scalp))}–{tr(max(scalp))} sn sürdü. Ayrı bir gerçek video deneyinde Gros ve Straub kaydındaki {tr(video["duration_s"],3)} saniyeden {len(video["selected"])} kare seçildi. Bu kareler yüz atlası ağırlığının toplam %{tr(sum(video["video_texture_fractions"])*100)}’sini sağladı.</p>
<h3>Model ve veri lisansları</h3>
<p>Google Face Landmarker FP16, Selfie Multiclass FP32 ve kanonik yüz Apache-2.0 kaynaklarına, OpenCV YuNet 2023mar ONNX ağırlıkları MIT lisansına dayanır. Yerel modele özel yüz/kamera çözümü, saç hacmi, UV harmanlama, deformasyon ve arayüz proje geliştirmesidir. Ağırlık ve kaynak kayıtları MODEL_CARD.md ve THIRD_PARTY_LICENSES.md içindedir.</p>
<p class="small">{consent}. Araştırma demosundaki London 083 çekimleri ve düzenlenmiş görüntüler araştırma sunumu amacıyla kullanıldı. {scan_credit}. Gros ve Straub, Mendeley Data xgg8xcscr5.v1 (2019), CC BY 4.0. Yüzler ve modeller yerel çalışma alanındadır.</p>
<h3>Jüri ve kullanım sınırları</h3>
<p>Uç profil, örtülü yüz veya zayıf ışık kalite kontrolünde elenebilir. Saç telleri, görünmeyen ense ve burun iç derinliği zayıf gözlenir. Görsel simülasyon cerrahi tahmin sunmaz. 6 Aralık 2026, 12.30–13.00 TRT gizli üretiminde üç kişi ayrı işlenir, saat ve kesintisiz ekran kaydı korunur. İlk kişi için 10 dakika barajı ve benzerlik kararı jüriye aittir.</p>""",
    3,
)
report = html("RHINOVA AI • Teknik rapor", report_css, r1 + r2 + r3)
chrome = (
    os.environ.get("CHROME_PATH")
    or which("chromium")
    or "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
)
for name, doc in [("RHINOVA_AI_Sunum", slides), ("RHINOVA_AI_Teknik_Rapor", report)]:
    target = OUT / (name + ".html")
    target.write_text(doc)
    with tempfile.TemporaryDirectory(dir=OUT) as profile:
        subprocess.run(
            [
                chrome,
                "--headless",
                "--disable-gpu",
                "--disable-extensions",
                "--disable-background-networking",
                "--no-pdf-header-footer",
                "--user-data-dir=" + profile,
                "--print-to-pdf=" + str(OUT / (name + ".pdf")),
                target.as_uri(),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    print(OUT / (name + ".pdf"))
