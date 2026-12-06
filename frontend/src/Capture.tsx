import { useEffect, useRef, useState } from "react";
import {
  Aperture,
  ArrowRight,
  Box,
  Check,
  ChevronDown,
  CircleAlert,
  Cpu,
  Film,
  Focus,
  LoaderCircle,
  Plus,
  ScanFace,
  Settings2,
  ShieldCheck,
  Trash2,
  X,
} from "lucide-react";
import Guide from "./Guide";
import { readTiming, recordTiming } from "./timing";
import { jsonPost, request } from "./api";
import {
  cameraAngles,
  requiredSlots as obliqueSlots,
  profileSlots,
  sourceName,
  faceWidthPixels,
  type CameraName,
  type Job,
  type Session,
  type Source,
} from "./types";

type CaptureItem = {
  valid: boolean;
  url?: string;
  localUrl?: string;
  issues: string[];
  metrics?: Source["metrics"];
  checking?: boolean;
  name?: string;
  yaw?: number;
  mirrored?: boolean;
  file?: File;
};
type UploadReply = {
  valid: boolean;
  issues?: string[];
  warnings?: string[];
  metrics?: Source["metrics"];
  yaw?: number;
  url?: string;
  slot?: string;
};
const describe = (err: unknown) =>
  err instanceof Error ? err.message : String(err);
export default function Capture({
  initial,
  create,
  refresh,
  ready,
  onSession,
}: {
  initial?: Session;
  create: (name: string) => Promise<Session>;
  refresh: () => void;
  ready: (id: string) => void;
  onSession: (s: Session) => void;
}) {
  const [name, setName] = useState(initial?.name ?? ""),
    [session, setSession] = useState<Session | undefined>(initial);
  const [items, setItems] = useState<Record<string, CaptureItem>>(() =>
    Object.fromEntries(
      (initial?.sources ?? []).map((s: Source) => [
        s.slot,
        { ...s, valid: s.valid ?? true, issues: [...(s.issues ?? []), ...(s.warnings ?? [])] },
      ]),
    ),
  );
  type SetMode = "oblique" | "profile" | "free";
  const [setMode, setSetMode] = useState<SetMode>(() =>
    Object.keys(items).some((s) => s.startsWith("extra"))
      ? "free"
      : !items.right45 && !items.left45 && (items.right90 || items.left90)
        ? "profile"
        : "oblique",
  );
  const profileMode = setMode === "profile",
    freeMode = setMode === "free";
  const requiredSlots: CameraName[] = freeMode
    ? ["front"]
    : profileMode
      ? profileSlots
      : obliqueSlots;
  const [angle, setAngle] = useState<CameraName>(profileMode ? "right90" : freeMode ? "front" : "right45"),
    [options, setOptions] = useState(false),
    [extra, setExtra] = useState(false);
  const [engine, setEngine] = useState("auto"),
    [size, setSize] = useState(2048),
    [skinCleanup, setSkinCleanup] = useState(initial?.skin_cleanup ?? true),
    [ipd, setIpd] = useState(""),
    [message, setMessage] = useState(""),
    [mirror, setMirror] = useState(false);
  const [scaleMethod, setScaleMethod] = useState("estimated"),
    [reference, setReference] = useState({ a: 33, b: 263, mm: "" }),
    [cardSize, setCardSize] = useState({ width: 85.6, height: 53.98 }),
    [corners, setCorners] = useState<number[][]>([]),
    [square, setSquare] = useState("");
  const [job, setJob] = useState<Job | null>(() => {
      try {
        return initial
          ? (JSON.parse(
              sessionStorage.getItem("rhinova:job:" + initial.id) ?? "null",
            )?.job ?? null)
          : null;
      } catch {
        return null;
      }
    }),
    [launch, setLaunch] = useState(false),
    [elapsed, setElapsed] = useState(0);
  const [engines, setEngines] = useState<{ id: string; label: string }[]>([
    { id: "auto", label: "Otomatik" },
    { id: "fast", label: "Hızlı" },
  ]);
  const pending = useRef<Promise<Session> | undefined>(undefined),
    urlList = useRef<string[]>([]),
    started = useRef(
      (() => {
        try {
          return initial
            ? (JSON.parse(
                sessionStorage.getItem("rhinova:job:" + initial.id) ?? "null",
              )?.started ?? 0)
            : 0;
        } catch {
          return 0;
        }
      })(),
    ),
    alive = useRef(true);
  const firstUploadAt = useRef<number | null>(null);
  const seq = useRef<Record<string, number>>({}),
    jobId = job?.id;
  // Any photo counts for the side it shows, whatever slot or angle it came in.
  const sideOf = (slot: string, it?: CaptureItem) =>
    !it?.valid || it.checking || slot === "front" || slot === "video" || it.yaw == null
      ? null
      : it.yaw >= 20
        ? "right"
        : it.yaw <= -20
          ? "left"
          : null;
  const covered = new Set(Object.entries(items).map(([s, it]) => sideOf(s, it)));
  const sides = {
    front: !!items.front?.valid,
    right: covered.has("right"),
    left: covered.has("left"),
  };
  const requiredOk = [sides.front, sides.right, sides.left].filter(Boolean).length;
  const missing = [
    ...(sides.front ? [] : ["Ön"]),
    ...(sides.right ? [] : ["yüzün sağ tarafı (herhangi bir sağ açı)"]),
    ...(sides.left ? [] : ["yüzün sol tarafı (herhangi bir sol açı)"]),
  ];
  const working = !!job && ["queued", "running"].includes(job.status);
  useEffect(() => {
    if (session && job) {
      try {
        if (working)
          sessionStorage.setItem(
            "rhinova:job:" + session.id,
            JSON.stringify({ job, started: started.current }),
          );
        else sessionStorage.removeItem("rhinova:job:" + session.id);
      } catch {}
    }
  }, [session, job, working]);
  useEffect(() => {
    alive.current = true;
    const urls = urlList.current;
    return () => {
      alive.current = false;
      urls.forEach(URL.revokeObjectURL);
    };
  }, []);
  useEffect(() => {
    request<{ engines?: { id: string; label: string; available?: boolean }[] }>(
      "/system/hardware",
    )
      .then((h) => {
        if (Array.isArray(h.engines) && h.engines.length) {
          const choices = h.engines
            .map((e) =>
              typeof e === "string"
                ? {
                    id: e,
                    label:
                      (
                        {
                          auto: "Otomatik",
                          fast: "Hızlı",
                          detail: "Detaylı",
                          hybrid: "Hibrit",
                        } as Record<string, string>
                      )[e] ?? e,
                  }
                : e,
            )
            .filter(
              (e) =>
                ("available" in e ? e.available !== false : true) &&
                typeof e.id === "string",
            );
          if (choices.length)
            setEngines([
              { id: "auto", label: "Otomatik" },
              ...choices.filter((e) => e.id !== "auto"),
            ]);
        }
      })
      .catch(() => {});
  }, []);
  async function ensure() {
    if (session) return session;
    if (!pending.current)
      pending.current = create(
        name.trim() ||
          "Simülasyon " +
            new Date().toLocaleTimeString("tr-TR", {
              hour: "2-digit",
              minute: "2-digit",
            }),
      )
        .then((s) => {
          setSession(s);
          setName(s.name);
          onSession(s);
          return s;
        })
        .finally(() => {
          pending.current = undefined;
        });
    return pending.current;
  }
  function patch(slot: string, updates: Partial<CaptureItem>) {
    setItems((prev) => ({ ...prev, [slot]: { ...prev[slot], ...updates } }));
  }
  async function upload(slot: string, file: File, mirrored = mirror) {
    if (items[slot]?.checking || working) return;
    firstUploadAt.current ??= Date.now();
    const token = (seq.current[slot] ?? 0) + 1;
    seq.current[slot] = token;
    const previous = items[slot];
    const url = URL.createObjectURL(file);
    urlList.current.push(url);
    patch(slot, {
      valid: false,
      checking: true,
      localUrl: url,
      file,
      name: file.name,
      mirrored,
      issues: [],
    });
    setMessage("");
    try {
      const s = await ensure();
      const previousTiming = readTiming(s.id);
      if (!previousTiming?.firstUploadAt || previousTiming.firstTextureAt)
        recordTiming(s.id, {
          firstUploadAt: firstUploadAt.current ?? Date.now(),
          firstTextureAt: undefined,
          totalMs: undefined,
          browserMs: undefined,
        });
      const fd = new FormData();
      fd.set("session_id", s.id);
      fd.set("slot", slot);
      fd.set("file", file);
      fd.set("mirrored", String(mirrored));
      const reply = await request<UploadReply>("/validate", {
        method: "POST",
        body: fd,
      });
      if (token !== seq.current[slot]) return;
      const key = reply.slot ?? slot,
        patchData = {
          checking: false,
          valid: reply.valid,
          url: reply.url || undefined,
          yaw: reply.yaw,
          metrics: reply.metrics,
          issues: [...(reply.issues ?? []), ...(reply.warnings ?? [])],
        };
      if (key === slot) patch(slot, patchData);
      else
        setItems((prev) => ({
          ...prev,
          [slot]: previous ?? { valid: false, issues: [] },
          [key]: { ...prev[slot], ...patchData },
        }));
      refresh();
    } catch (err) {
      if (token === seq.current[slot])
        patch(slot, { checking: false, valid: false, issues: [describe(err)] });
    }
  }
  async function remove(slot: string) {
    try {
      if (session)
        await request("/sessions/" + session.id + "/sources/" + slot, {
          method: "DELETE",
        });
      seq.current[slot] = (seq.current[slot] ?? 0) + 1;
      setItems((prev) => {
        const next = { ...prev };
        delete next[slot];
        return next;
      });
      refresh();
    } catch (err) {
      setMessage(describe(err));
    }
  }
  async function run() {
    setLaunch(true);
    setMessage("");
    try {
      const s = await ensure();
      const result = await request<{ id: string }>(
        "/reconstruct",
        jsonPost({
          session_id: s.id,
          engine,
          texture_size: size,
          skin_cleanup: skinCleanup,
          ...(scaleMethod === "ipd"
            ? { ipd_mm: Number(ipd) }
            : scaleMethod === "reference"
              ? { reference: { ...reference, mm: Number(reference.mm) } }
              : scaleMethod === "card"
                ? {
                    card: {
                      slot: "front",
                      corners,
                      width_mm: cardSize.width,
                      height_mm: cardSize.height,
                    },
                  }
                : scaleMethod === "checker"
                  ? { checker_square_mm: Number(square) }
                  : {}),
        }),
      );
      started.current = Date.now();
      recordTiming(s.id, {
        firstUploadAt: readTiming(s.id)?.firstTextureAt
          ? undefined
          : readTiming(s.id)?.firstUploadAt,
        modelRequestedAt: started.current,
        firstTextureAt: undefined,
        browserMs: undefined,
        totalMs: undefined,
      });
      setElapsed(0);
      setJob({
        id: result.id,
        status: "queued",
        stage: "İş kuyruğa alındı",
        progress: 0,
        logs: [],
      });
    } catch (err) {
      setMessage(describe(err));
    } finally {
      setLaunch(false);
    }
  }
  useEffect(() => {
    if (!jobId || !working) return;
    let stopped = false,
      timer: number;
    const poll = async () => {
      try {
        const update = await request<Job>("/jobs/" + jobId);
        if (stopped) return;
        setJob(update);
        setElapsed((Date.now() - started.current) / 1000);
        if (update.status === "complete" && update.model_id) {
          const timing = readTiming(update.model_id.split("-")[0]);
          if (timing) recordTiming(update.model_id, timing);
          refresh();
          ready(update.model_id);
          return;
        }
        if (update.status === "failed" || update.status === "cancelled") return;
        setMessage("");
      } catch (err) {
        if (!stopped) setMessage(describe(err));
      }
      if (!stopped) timer = window.setTimeout(poll, 450);
    };
    void poll();
    return () => {
      stopped = true;
      clearTimeout(timer);
    };
    // Parent callback identities may change when the session list refreshes.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [jobId, working]);
  function card(slot: string, optional = false) {
    const it = items[slot],
      faceWidth = faceWidthPixels(it?.metrics),
      isVideo = slot === "video",
      label = sourceName(slot),
      detected = (it?.metrics as { view?: string } | undefined)?.view,
      sub =
        slot === "back"
          ? "Başın tam arkası"
          : slot.startsWith("extra")
            ? it?.valid && !it.checking
              ? detected === "rear"
                ? "Arka kafa algılandı"
                : it.yaw != null
                  ? `${it.yaw > 0 ? "+" : ""}${Math.round(it.yaw)}° algılandı`
                  : "Her açı"
              : "Her açı"
            : (cameraAngles as Record<string, string>)[slot];
    return (
      <div className={"source-wrap " + (optional ? "optional" : "")} key={slot}>
        <label
          className={
            "drop " +
            (it?.checking
              ? "checking"
              : it?.valid
                ? "valid"
                : it?.issues.length
                  ? "invalid"
                  : "")
          }
          onDragOver={(e) => e.preventDefault()}
          onDrop={(e) => {
            e.preventDefault();
            const f = e.dataTransfer.files[0];
            if (f && !working) void upload(slot, f);
          }}
          onFocus={() => {
            if (requiredSlots.includes(slot as CameraName))
              setAngle(slot as CameraName);
          }}
        >
          <input
            aria-label={label + " yükle"}
            type="file"
            disabled={working || it?.checking}
            accept={
              isVideo
                ? "video/*,.mov,.mp4"
                : "image/jpeg,image/png,image/webp,image/heic,image/heif"
            }
            onChange={(e) => {
              const f = e.currentTarget.files?.[0];
              if (f) void upload(slot, f);
              e.currentTarget.value = "";
            }}
          />
          {it?.localUrl || it?.url ? (
            <>
              {isVideo ? (
                <Film size={27} />
              ) : (
                <img src={it.url ?? it.localUrl} alt={label} />
              )}
              <span className="source-overlay">
                {it.checking ? (
                  <LoaderCircle className="spin" size={14} />
                ) : it.valid ? (
                  <Check size={15} />
                ) : (
                  <CircleAlert size={15} />
                )}
              </span>
            </>
          ) : (
            <>
              <div className="slot-icon">
                {isVideo ? (
                  <Film size={25} />
                ) : slot === "front" ? (
                  <ScanFace size={27} />
                ) : (
                  <Focus size={25} />
                )}
              </div>
              <span className="add-file">
                <Plus size={13} />
              </span>
            </>
          )}
          <strong>{label}</strong>
          <small>
            {it?.checking
              ? "Kontrol ediliyor"
              : it?.valid
                ? faceWidth
                  ? `Yüz genişliği · ${Math.round(faceWidth)} px`
                  : "Doğrulandı"
                : (sub ?? (isVideo ? "5–10 sn" : "İsteğe bağlı"))}
          </small>
        </label>
        {it && !working && (
          <div className="file-actions">
            {!isVideo && it.file && (
              <button
                type="button"
                disabled={it.checking}
                onClick={() => upload(slot, it.file!, !it.mirrored)}
                title="Bu görüntüyü yatay çevir"
              >
                {it.mirrored ? "Ayna açık" : "Aynala"}
              </button>
            )}
            <button
              type="button"
              disabled={it.checking}
              onClick={() => remove(slot)}
              aria-label={label + " kaldır"}
            >
              <Trash2 size={12} />
            </button>
          </div>
        )}
        {it?.issues?.map((issue, i) => (
          <small className={"issue " + (it.valid ? "warning" : "")} key={i}>
            {issue}
          </small>
        ))}
      </div>
    );
  }
  const loadedExtras = Object.keys(items).filter((s) => s.startsWith("extra"));
  const nextExtra = [
    "extra1",
    "extra2",
    "extra3",
    "extra4",
    "extra5",
    "extra6",
    "extra7",
    "extra8",
    "extra",
  ].find((s) => !items[s]);
  const invalid = Object.values(items).some((i) => i.checking || !i.valid);
  const smallFace = requiredSlots.some((slot) => {
    const item = items[slot];
    const width = faceWidthPixels(item?.metrics);
    return item?.valid && width != null && width < 500;
  });
  return (
    <main className="page capture-page">
      <div className="page-heading">
        <div>
          <div className="path">
            <span className="accent-line" /> SİMÜLASYON STÜDYOSU
          </div>
          <h1>Yeni simülasyon</h1>
          <p>
            Üç farklı açıdan çekilmiş fotoğraflarla kişiye özel bir 3D model
            oluşturun.
          </p>
        </div>
        <div className="steps">
          <span className="current">
            <i /> Çekim
          </span>
          <em />
          <span className={working ? "current" : ""}>
            <i /> İşleme
          </span>
          <em />
          <span>
            <i /> Editör
          </span>
        </div>
      </div>
      <div className="capture-grid">
        <Guide angle={angle} setAngle={setAngle} slots={requiredSlots} />
        <section className="capture-config panel">
          <div className="panel-title">
            <div className="eyebrow">
              <Aperture size={15} /> KAYNAK GÖRÜNTÜLER
            </div>
            <span className="count">
              <b>{requiredOk}</b> / 3 hazır
            </span>
          </div>
          <div className="config-body">
            <div className="field-title">
              <h2>Çekim seti</h2>
              <span className="micro">ZORUNLU</span>
            </div>
            <div className="angle-tabs capture-mode" role="group" aria-label="Çekim seti">
              {(
                [
                  ["oblique", "Ön + çapraz (45°)"],
                  ["profile", "Ön + profil (90°)"],
                  ["free", "Her açı"],
                ] as const
              ).map(([mode, label]) => (
                <button
                  key={label}
                  type="button"
                  className={setMode === mode ? "active" : ""}
                  aria-pressed={setMode === mode}
                  disabled={working}
                  onClick={() => {
                    setSetMode(mode);
                    setAngle(mode === "profile" ? "right90" : mode === "free" ? "front" : "right45");
                  }}
                >
                  {label}
                </button>
              ))}
            </div>
            <p className="muted helper">
              {freeMode
                ? "Ön fotoğraf zorunlu. Diğerlerini istediğiniz açıdan ekleyin (çapraz, profil, arka). Açı ve yön otomatik bulunur; yüzün sağını ve solunu gösteren en az birer fotoğraf yeterlidir."
                : profileMode
                  ? "Ön fotoğraf ile sağ ve sol tam profil. Kafa yapısı ve boyun profillerden ölçülür."
                  : "Her görünüm için bir fotoğraf seçin veya sürükleyip bırakın."}
            </p>
            <div className="drops">
              {(freeMode
                ? ["front", ...loadedExtras, ...(nextExtra ? [nextExtra] : [])]
                : requiredSlots
              ).map((s) => card(s, false))}
            </div>
            {smallFace && (
              <p className="capture-angle-tip" role="status">
                Yakın planda daha fazla ayrıntı için yüz genişliğini yaklaşık 500 piksel
                veya üstünde hedefleyin. Orijinal fotoğrafı yükleyin ya da alnı ve çeneyi
                kadrajda tutarak daha sıkı bir çekim yapın.
              </p>
            )}
            <button
              className="extra-toggle"
              onClick={() => setExtra(!extra)}
              aria-expanded={extra}
            >
              <span>
                <Film size={17} /> Video ve ek açılar{" "}
                <small>İsteğe bağlı</small>
              </span>
              <ChevronDown size={15} className={extra ? "rotate" : ""} />
            </button>
            {extra && (
              <>
                <p className="capture-angle-tip">
                  Kemer ve uç çizgisi için göz hizasında birer sağ ve sol tam profil ekleyin.
                  Burun delikleri için başınızı hafifçe kaldırıp alttan çekin.
                  Arka saç çekiminde ense ve tepe kadrajda kalsın.
                </p>
                <div className="drops extra-drops">
                  {[
                    "video",
                    ...(profileMode ? [] : ["right90", "left90"]),
                    "bottom",
                    "back",
                    ...(freeMode ? [] : loadedExtras),
                    ...(!freeMode && nextExtra ? [nextExtra] : []),
                  ].map((s) => card(s, true))}
                </div>
              </>
            )}
            <div className="session-entry">
              <label htmlFor="project">Çalışma alanı adı</label>
              <input
                id="project"
                value={name}
                disabled={!!session || working}
                onChange={(e) => setName(e.target.value)}
                maxLength={80}
                placeholder="Örn. Gönüllü 01"
              />
            </div>
            <button
              className="options-toggle"
              onClick={() => setOptions(!options)}
              aria-expanded={options}
            >
              <span>
                <Settings2 size={15} /> Rekonstrüksiyon ayarları
              </span>
              <ChevronDown size={15} className={options ? "rotate" : ""} />
            </button>
            {options && (
              <div className="options">
                <label>
                  Motor
                  <select
                    disabled={working}
                    value={engine}
                    onChange={(e) => setEngine(e.target.value)}
                  >
                    {engines.map((e) => (
                      <option key={e.id} value={e.id}>
                        {e.label}
                      </option>
                    ))}
                  </select>
                </label>
                <label>
                  Doku çözünürlüğü
                  <select
                    disabled={working}
                    value={size}
                    onChange={(e) => setSize(+e.target.value)}
                  >
                    <option value="1024">1024 × 1024</option>
                    <option value="2048">2048 × 2048</option>
                  </select>
                </label>
                <label>
                  Cilt dokusu
                  <select
                    disabled={working}
                    value={skinCleanup ? "clean" : "original"}
                    onChange={(e) => setSkinCleanup(e.target.value === "clean")}
                  >
                    <option value="clean">Küçük kırmızı izleri hafiflet</option>
                    <option value="original">Özgün ten dokusunu koru</option>
                  </select>
                </label>
                <label>
                  Fiziksel ölçek
                  <select
                    disabled={working}
                    value={scaleMethod}
                    onChange={(e) => setScaleMethod(e.target.value)}
                  >
                    <option value="estimated">
                      Tahmini mm (şablon ölçeği)
                    </option>
                    <option value="ipd">
                      Ölçülen gözbebekleri arası mesafe
                    </option>
                    <option value="reference">
                      İki anatomik nokta arası uzunluk
                    </option>
                    <option value="card">Bilinen boyutta düz kart</option>
                    <option value="checker">
                      7 × 5 iç köşeli kalibrasyon tahtası
                    </option>
                  </select>
                </label>
                {scaleMethod === "ipd" && (
                  <label>
                    Gözbebekleri arası mesafe (mm)
                    <input
                      type="number"
                      disabled={working}
                      min={30}
                      max={95}
                      step=".1"
                      value={ipd}
                      onChange={(e) => setIpd(e.target.value)}
                      placeholder="Ölçülen uzunluğu girin"
                    />
                  </label>
                )}
                {scaleMethod === "reference" && (
                  <>
                    <label>
                      Ölçülen noktalar
                      <select
                        value={reference.a + "," + reference.b}
                        onChange={(e) => {
                          const [a, b] = e.target.value.split(",").map(Number);
                          setReference({ ...reference, a, b });
                        }}
                      >
                        <option value="33,263">İki gözün dış köşeleri</option>
                        <option value="133,362">İki gözün iç köşeleri</option>
                        <option value="61,291">Ağız köşeleri</option>
                      </select>
                    </label>
                    <label>
                      İki nokta arası gerçek uzunluk (mm)
                      <input
                        type="number"
                        min={1}
                        max={350}
                        step=".1"
                        value={reference.mm}
                        onChange={(e) =>
                          setReference({ ...reference, mm: e.target.value })
                        }
                      />
                    </label>
                  </>
                )}
                {scaleMethod === "checker" && (
                  <label>
                    Kare kenarı (mm)
                    <input
                      type="number"
                      min="3"
                      max="60"
                      step=".1"
                      value={square}
                      onChange={(e) => setSquare(e.target.value)}
                    />
                    <small>
                      3–60 mm aralığında bir kare kenarı girin. Tahta her açıda
                      görünür olmalı ve başa göre sabit tutulmalı.
                    </small>
                  </label>
                )}
                {scaleMethod === "card" && (
                  <>
                    <label>
                      Kart genişliği (mm)
                      <input
                        type="number"
                        min="1"
                        max="500"
                        step=".01"
                        value={cardSize.width}
                        onChange={(e) =>
                          setCardSize({ ...cardSize, width: +e.target.value })
                        }
                      />
                    </label>
                    <label>
                      Kart yüksekliği (mm)
                      <input
                        type="number"
                        min="1"
                        max="500"
                        step=".01"
                        value={cardSize.height}
                        onChange={(e) =>
                          setCardSize({ ...cardSize, height: +e.target.value })
                        }
                      />
                    </label>
                    <div className="card-pick">
                      <p>
                        Ön çekimde gözlerle aynı düzlemdeki kartın köşelerini
                        sol üstten başlayıp saat yönünde seçin. {corners.length}{" "}
                        / 4
                      </p>
                      {items.front?.url ? (
                        <button
                          type="button"
                          className="photo-point"
                          onClick={(e) => {
                            const r = e.currentTarget.getBoundingClientRect(),
                              p = [
                                (e.clientX - r.left) / r.width,
                                (e.clientY - r.top) / r.height,
                              ];
                            setCorners((old) =>
                              old.length === 4 ? [p] : [...old, p],
                            );
                          }}
                        >
                          <img
                            src={items.front.url}
                            alt="Kart köşelerini seçin"
                          />
                          {corners.map(([x, y], i) => (
                            <i
                              key={i}
                              style={{
                                left: x * 100 + "%",
                                top: y * 100 + "%",
                              }}
                            />
                          ))}
                        </button>
                      ) : (
                        <small>Önce ön fotoğrafı yükleyin.</small>
                      )}
                      <button
                        onClick={() => setCorners([])}
                        disabled={!corners.length}
                      >
                        Köşeleri sıfırla
                      </button>
                    </div>
                  </>
                )}
                <label className="check">
                  <input
                    type="checkbox"
                    checked={mirror}
                    disabled={working}
                    onChange={(e) => setMirror(e.target.checked)}
                  />{" "}
                  Yeni yüklenen özçekimleri yatay çevir
                </label>
              </div>
            )}
            {message && (
              <p role="alert" className="error-text">
                {message}
              </p>
            )}
            {job && (
              <div className="job">
                <strong>{job.stage}</strong>
                <span>
                  {Math.round(job.progress * 100)}% · {elapsed.toFixed(1)} sn
                </span>
                <progress max={1} value={job.progress} />
                {job.error && <small className="error-text">{job.error}</small>}
                {job.logs.length > 0 && (
                  <details>
                    <summary>İşlem günlüğü</summary>
                    <pre>
                      {job.logs
                        .map((l) =>
                          typeof l === "string" ? l : JSON.stringify(l),
                        )
                        .join("\n")}
                    </pre>
                  </details>
                )}
                {working && (
                  <button
                    onClick={() =>
                      request("/jobs/" + job.id + "/cancel", {
                        method: "POST",
                      }).catch((e) => setMessage(describe(e)))
                    }
                  >
                    <X size={13} /> İptal et
                  </button>
                )}
              </div>
            )}
            {missing.length > 0 && (
              <p className="muted helper" role="status" id="required-captures">
                Eksik çekimler · {missing.join(", ")}
              </p>
            )}
            <button
              className="primary generate"
              aria-describedby={missing.length ? "required-captures" : undefined}
              disabled={
                requiredOk !== 3 ||
                invalid ||
                working ||
                launch ||
                (scaleMethod === "ipd" && (+ipd < 30 || +ipd > 95)) ||
                (scaleMethod === "reference" &&
                  (+reference.mm <= 0 || +reference.mm > 350)) ||
                (scaleMethod === "checker" &&
                  (+square < 3 || +square > 60)) ||
                (scaleMethod === "card" &&
                  (corners.length !== 4 ||
                    cardSize.width <= 1 ||
                    cardSize.width > 500 ||
                    cardSize.height <= 1 ||
                    cardSize.height > 500))
              }
              onClick={run}
            >
              {working || launch ? (
                <LoaderCircle size={18} className="spin" />
              ) : (
                <Box size={18} />
              )}{" "}
              {working ? "Model oluşturuluyor" : "3D modeli oluştur"}
              <ArrowRight size={17} />
            </button>
          </div>
        </section>
      </div>
      <div className="capture-foot">
        <div>
          <ShieldCheck size={16} /> Görüntüler bu cihazda işlenir.
        </div>
        <div>
          <Cpu size={16} /> Yerel rekonstrüksiyon
        </div>
      </div>
    </main>
  );
}
