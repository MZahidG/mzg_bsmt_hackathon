import { useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  ArrowLeft,
  ArrowUpRight,
  Box,
  Camera,
  Check,
  Columns2,
  Download,
  Expand,
  Focus,
  History as HistoryIcon,
  Image,
  Layers,
  LoaderCircle,
  Minus,
  MousePointer2,
  Orbit,
  Pause,
  Play,
  Plus,
  Redo2,
  RotateCcw,
  Undo2,
  X,
} from "lucide-react";
import { readTiming, recordTiming } from "./timing";
import { StudioRenderer, type EditorView } from "./Renderer";
import {
  deformWithLimit,
  pairedVertex,
  stepHistory,
  updateHistory,
  type History,
} from "./geometry";
import { downloadBlob, exportFile, jsonPost, request } from "./api";
import {
  allCameras,
  cameraNames,
  sourceName,
  faceWidthPixels,
  type Brushes,
  type CameraName,
  type Compare,
  type Measures,
  type Model,
  type PhotoCrop,
  type Params,
  type Sides,
  type Source,
  type Surface,
} from "./types";
interface Props {
  model: Model;
  name: string;
  latestModelId?: string | null;
  replace: (m: Model) => void;
  home: () => void;
}
const compareNames: Record<Compare, string> = {
  single: "Tek model",
  side: "Yan yana",
  curtain: "Perde",
  overlay: "Üst üste",
  grid: "Altı açı",
  photo: "Fotoğraf / model",
};
const editorViews: Record<EditorView, string> = {
  ...cameraNames,
  back: "Arka",
  nostrils: "Burun yakın plan",
};
const surfaceNames: Record<Surface, string> = {
  texture: "Fotoğraf dokusu",
  wire: "Tel kafes",
  anatomy: "Anatomik maske",
  heat: "Fark haritası",
  confidence: "Geometri güveni",
};
const toolMotion: Record<string, string> = {
  hump: "Kemer yükselirken yan duvarlar öne ve dışa açılır. Hareket uca doğru azalır.",
  root: "Kök öne veya geriye gider. Alın geçişi ve üst sırt onu daha az izler.",
  bridge_width: "İki sırt çizgisi yana açılır veya kapanır. Orta sırt çizgisi yerinde kalır.",
  supratip: "Pozitif değer uç üstündeki geçişi derinleştirir. Alt sırt ve uç omuzları harekete eşlik eder.",
  projection: "Uç öne veya geriye gider. İki uç kubbesi, delik kenarları ve kolumella onu farklı ölçülerde izler.",
  rotation: "Uç ve altındaki kolumella bir yay çizer. Önceden uzattığın uç daha geniş bir yayda döner.",
  length: "Uç kökten uzaklaşır veya köke yaklaşır. Burun sırtı kendi eğrisi boyunca bu harekete katılır.",
  columella: "Delikler arasındaki köprü aşağı veya yukarı gider. İç delik kenarları ve uç altı onu izler.",
  tip_width: "İki uç kubbesi yaklaşır veya ayrılır. Daraltıldığında uç merkezi hafifçe öne çıkar.",
  base_width: "Kanatların yüze bağlandığı noktalar yana kayar. Kanat gövdesi ve delik kenarı bu hareketi izler.",
  flare: "Burun deliğinin serbest kenarı yana açılır ve kanat hafifçe öne kıvrılır. Taban bağlantısı yerinde kalır.",
  straighten: "Sırtın her seviyesindeki yana sapma ayrı azalır. İki yan duvar kendi seviyelerindeki sırtı izler.",
};
const makeHistory = (label: string): History => ({
  label,
  past: [],
  future: [],
  value: {},
});
const number = (v: number | undefined) =>
  typeof v === "number" && Number.isFinite(v)
    ? v.toLocaleString("tr-TR", { maximumFractionDigits: 2 })
    : "—";
const msg = (e: unknown) => (e instanceof Error ? e.message : String(e));
function restore(model: Model) {
  try {
    const stored = JSON.parse(
      localStorage.getItem("rhinova:edit:" + model.id) ??
        (model.meta.tool_parent ? localStorage.getItem("rhinova:edit:" + model.meta.tool_parent) : null) ??
        "null",
    );
    if (
      Array.isArray(stored?.scenarios) &&
      stored.scenarios.length &&
      stored.scenarios.every(
        (s: History) =>
          typeof s.label === "string" && s.value && s.past && s.future,
      )
    )
      return {
        scenarios: stored.scenarios as History[],
        active: Math.max(
          0,
          Math.min(stored.active || 0, stored.scenarios.length - 1),
        ),
      };
  } catch {}
  return { scenarios: [makeHistory("Senaryo A")], active: 0 };
}
const labelNames: Record<string, string> = {
  nasion: "Nasion · kök",
  rhinion: "Rhinion · sırt",
  pronasale: "Pronasale · uç",
  subnasale: "Subnasale",
  supratip: "Supratip",
  columella: "Kolumella",
  left_alare: "Sol alare",
  right_alare: "Sağ alare",
  alare_left: "Sol alare",
  alare_right: "Sağ alare",
};
function labelFor(v: string) {
  return labelNames[v] ?? v.replaceAll("_", " ");
}
function PhotoPoint({
  source,
  onPick,
  corrected,
  vertex,
}: {
  source: Source;
  onPick: (x: number, y: number) => void;
  corrected?: { x: number; y: number };
  vertex?: number;
}) {
  const marker = corrected
    ? [corrected.x, corrected.y]
    : vertex === undefined
      ? undefined
      : source.landmarks?.[vertex];
  return (
    <button
      className="photo-point"
      title="Fotoğrafta doğru konumu seçin"
      onClick={(e) => {
        const r = e.currentTarget.getBoundingClientRect();
        onPick((e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height);
      }}
    >
      <img src={source.url} alt={sourceName(source.slot)} />
      {marker && (
        <i
          style={{ left: marker[0] * 100 + "%", top: marker[1] * 100 + "%" }}
        />
      )}
    </button>
  );
}
export default function Editor({
  model,
  name,
  latestModelId,
  replace,
  home,
}: Props) {
  const initial = useMemo(() => restore(model), [model.id]);
  const [scenarios, setScenarios] = useState(initial.scenarios),
    [active, setActive] = useState(initial.active),
    [preview, setPreview] = useState<Params | null>(null);
  const current = scenarios[active],
    values = preview ?? current.value;
  const query = new URLSearchParams(location.search);
  const requestedView = query.get("gorunum");
  const initialTool = model.tools.find((t) => t.id === query.get("arac")) ?? model.tools[0];
  const basalComparison = requestedView === "burun-alti";
  const photoComparison = requestedView === "fotograf" && model.sources.some((s) =>
    s.url && model.meta.cameras?.some((c) => c.slot === s.slot));
  const openComparison = requestedView === "karsilastirma" || basalComparison;
  let startingView: EditorView = "front";
  if (basalComparison) startingView = "bottom";
  else if (openComparison) startingView = initialTool?.view ?? "right90";
  else if (requestedView === "doku") startingView = "right45";
  const [view, setView] = useState<EditorView | null>(startingView),
    [spinning, setSpinning] = useState(false),
    [mode, setMode] = useState<Compare>(photoComparison ? "photo" : openComparison ? "side" : "single"),
    [photoFocus, setPhotoFocus] = useState(photoComparison && query.get("odak") === "burun"),
    [photoOriginal, setPhotoOriginal] = useState(photoComparison),
    [noseFocus, setNoseFocus] = useState(true),
    [surface, setSurface] = useState<Surface>("texture"),
    [fraction, setFraction] = useState(0.5);
  const [tool, setTool] = useState(initialTool?.id),
    [tab, setTab] = useState("tools"),
    [label, setLabel] = useState(Object.keys(model.landmarks)[0] ?? ""),
    [labels, setLabels] = useState({ ...model.landmarks });
  const lining = model.meta.basal_texture?.vestibule_source;
  const modeledOpenings = Object.entries(lining ?? {}).filter(([, source]) => source === "modeled_lining");
  const balancedPhotos = model.meta.photometry?.views.filter(
    (v) => v.source === "photo" && [...v.rgb_gain_stops, ...v.image_gradient_stops].some((gain) => Math.abs(gain) > 0.025),
  );
  const [assign, setAssign] = useState<"off" | "vertex" | "ridge" | "brush">(
      "off",
    ),
    [ridge, setRidge] = useState<number[]>(model.ridge ?? []),
    [brushes, setBrushes] = useState<Brushes>(model.brushes ?? {}),
    [brushRadius, setBrushRadius] = useState(8),
    [brushStrength, setBrushStrength] = useState(0.65),
    [radii, setRadii] = useState<Params>(model.radii ?? {}),
    [photoEdits, setPhotoEdits] = useState<
      { slot: string; vertex: number; x: number; y: number }[]
    >(model.photo_points ?? []),
    [photoForm, setPhotoForm] = useState(false);
  const sources = model.sources.filter((s) => s.slot !== "video" && s.url);
  const fittedCameras = useMemo(
    () => new Map((model.meta.cameras ?? []).map((c) => [c.slot, c])),
    [model.meta.cameras],
  );
  const alignedSources = sources.filter((s) => fittedCameras.has(s.slot));
  const landmarkSources = alignedSources.filter(
    (s) =>
      (s.landmarks?.length ?? 0) >= 468 &&
      fittedCameras.get(s.slot)?.observation_type !== "profile_silhouette",
  );
  const [sourceSlot, setSourceSlot] = useState(
    alignedSources.find((s) => s.slot === query.get("cekim"))?.slot ??
    alignedSources.find((s) => s.slot === "front")?.slot ?? alignedSources[0]?.slot ?? "front",
  );
  const source =
    alignedSources.find((s) => s.slot === sourceSlot) ?? alignedSources[0];
  const [editSourceSlot, setEditSourceSlot] = useState(
    landmarkSources[0]?.slot ?? "front",
  );
  const editSource =
    landmarkSources.find((s) => s.slot === editSourceSlot) ??
    landmarkSources[0];
  const [saving, setSaving] = useState(false),
    [error, setError] = useState(""),
    [toast, setToast] = useState(""),
    [exporting, setExporting] = useState(""),
    [menu, setMenu] = useState(false),
    [format, setFormat] = useState("glb");
  const [metrics, setMetrics] = useState<Measures | null>(null),
    [line, setLine] = useState(""),
    [fps, setFps] = useState(0),
    [heatMax, setHeatMax] = useState(0),
    [loaded, setLoaded] = useState(false),
    [webglError, setWebglError] = useState("");
  const [totalMs, setTotalMs] = useState<number | undefined>(undefined);
  const [renderMs, setRenderMs] = useState(0),
    [sidebar, setSidebar] = useState(false);
  const host = useRef<HTMLDivElement>(null),
    arena = useRef<HTMLElement>(null),
    renderer = useRef<StudioRenderer | undefined>(undefined),
    importRef = useRef<HTMLInputElement>(null);
  const lastPick = useRef<(index: number) => void>(() => {});
  const params = useMemo(
    () => Object.fromEntries(model.tools.map((t) => [t.id, values[t.id] ?? 0])),
    [model.tools, values],
  );
  const sides = useMemo(
    () =>
      Object.fromEntries(
        model.tools
          .filter((t) => t.bilateral)
          .map((t) => [
            t.id,
            values["side:" + t.id] === 1
              ? "left"
              : values["side:" + t.id] === 2
                ? "right"
                : "both",
          ]),
      ) as Sides,
    [model.tools, values],
  );
  const { positions, factor: motionFraction } = useMemo(
    () => deformWithLimit(model, params, sides),
    [model, params, sides],
  );
  const measurement = metrics?.definitions.find((d) => d.key === line);
  const partner = label.endsWith("_right")
    ? label.replace(/_right$/, "_left")
    : label.endsWith("_left")
      ? label.replace(/_left$/, "_right")
      : "";
  const selectedTool = model.tools.find((t) => t.id === tool);
  const defaultMark = model.default_landmarks?.[label];
  const noseLength = (a: number, b: number) =>
    Math.hypot(...model.vertices[a].map((coord, i) => coord - model.vertices[b][i]));
  const rootNearTip = label === "nasion" && defaultMark !== undefined &&
    noseLength(labels.nasion, labels.pronasale) < 0.4 * noseLength(defaultMark, labels.pronasale);
  const camFit = source ? fittedCameras.get(source.slot) : undefined;
  const photoCrop = useMemo<PhotoCrop | undefined>(() => {
    if (!camFit || !source?.landmarks || source.landmarks.length < 468) return;
    const [w, h] = camFit.image_size;
    const points = [168, 98, 327, 2, 4].map((i) => source.landmarks![i]);
    const xx = points.map((p) => p[0] * w), yy = points.map((p) => p[1] * h);
    const left = Math.min(...xx), top = Math.min(...yy);
    const width = Math.max(...xx) - left, height = Math.max(...yy) - top;
    if (width < 1 || height < 1) return;
    const span = Math.max(width, height);
    return [left + width / 2 - 0.95 * span, top + height / 2 - 0.81 * span, 1.9 * span, 1.62 * span];
  }, [source, camFit]);
  const activeCrop = mode === "photo" && photoFocus ? photoCrop : undefined;
  function commit(next: Params) {
    setPhotoOriginal(false);
    setScenarios((all) =>
      all.map((s, i) => (i === active ? updateHistory(s, next) : s)),
    );
    setPreview(null);
  }
  function undo(redo = false) {
    setPhotoOriginal(false);
    setScenarios((all) =>
      all.map((s, i) => (i === active ? stepHistory(s, redo) : s)),
    );
    setPreview(null);
  }
  function chooseView(a: EditorView, focus = mode === "side" && noseFocus) {
    setSpinning(false);
    setView(a);
    renderer.current?.setView(a, focus && a !== "back");
  }
  function matchSourceDirection(slot: string) {
    if (slot === "back" || slot in cameraNames) chooseView(slot as EditorView);
  }
  function inspectFrom(a: CameraName) {
    if (mode === "photo" || mode === "grid") changeMode("single");
    chooseView(a);
  }
  function chooseTool(id: string) {
    const t = model.tools.find((t) => t.id === id);
    if (t) {
      setTool(id);
      inspectFrom(t.view);
    }
  }
  function changeMode(m: Compare) {
    setMode(m);
    setAssign("off");
    renderer.current?.setSpinning(false);
    setSpinning(false);
    if (m === "side") chooseView(selectedTool?.view ?? "front", noseFocus);
    else if (m === "photo") matchSourceDirection(sourceSlot);
    else if (mode === "side" && noseFocus) chooseView(view ?? "front", false);
    if (m === "grid" && view === "nostrils") chooseView("front", false);
  }
  lastPick.current = (i: number) => {
    if (assign === "vertex") {
      setLabels((old) => ({ ...old, [label]: i }));
      setAssign("off");
    }
    if (assign === "brush") {
      if (i >= (model.meta.geometry_counts?.face_vertices ?? 468)) {
        setError("Fırçayı görüntü destekli yüz bölgesinde kullanın.");
        return;
      }
      setBrushes((old) => {
        const strokes = old[tool] ?? [];
        if (strokes.length >= 96 || strokes.at(-1)?.vertex === i) return old;
        return {
          ...old,
          [tool]: [
            ...strokes,
            { vertex: i, mm: brushRadius, strength: brushStrength },
          ],
        };
      });
      return;
    }
    if (assign === "ridge") {
      if (i >= 468) {
        setError("Sırt eğrisi için yüz yüzeyinden bir nokta seçin.");
        return;
      }
      setRidge((old) => (old.at(-1) === i ? old : [...old, i]));
    }
  };
  useEffect(() => {
    if (!host.current) return;
    setLoaded(false);
    setWebglError("");
    const start = performance.now();
    try {
      renderer.current = new StudioRenderer(
        host.current,
        model,
        setFps,
        () => {
          setLoaded(true);
          const browserMs = performance.now() - start,
            sid = model.id.split("-")[0],
            prior = readTiming(model.id);
          setRenderMs(browserMs);
          if (prior?.firstUploadAt) {
            const firstTextureAt = prior.firstTextureAt ?? Date.now(),
              totalMs = firstTextureAt - prior.firstUploadAt;
            const result = {
              firstTextureAt,
              browserMs: prior.browserMs ?? browserMs,
              totalMs,
            };
            recordTiming(model.id, result);
            if (!prior.firstTextureAt) recordTiming(sid, result);
            setTotalMs(totalMs);
          }
        },
        (i) => lastPick.current(i),
        setWebglError,
        () => {
          setSpinning(false);
          setView(null);
        },
      );
      if (openComparison || requestedView === "doku") renderer.current.setView(startingView, openComparison);
    } catch (err) {
      setWebglError("WebGL görüntüleyici başlatılamadı. " + msg(err));
    }
    return () => {
      renderer.current?.destroy();
      renderer.current = undefined;
    };
  }, [model]);
  useEffect(() => {
    renderer.current?.setMode(mode, fraction);
    renderer.current?.setSourceCamera(camFit, activeCrop, photoOriginal);
  }, [mode, fraction, camFit, activeCrop, photoOriginal, model]);
  useEffect(() => {
    setHeatMax(renderer.current?.update(positions, surface, tool) ?? 0);
  }, [positions, surface, tool]);
  useEffect(() => {
    renderer.current?.setBrushMode(
      assign === "brush",
      assign === "brush" ? (brushes[tool] ?? []) : [],
    );
    if (assign !== "off") {
      renderer.current?.setSpinning(false);
      setSpinning(false);
    }
    renderer.current?.setMarks(
      assign === "ridge" ? ridge : (measurement?.vertices ?? []),
      tab === "anatomy" ? labels[label] : undefined,
      assign === "ridge" ? undefined : measurement?.samples,
    );
  }, [labels, label, tab, measurement, assign, ridge, model, brushes, tool]);
  useEffect(() => {
    let stopped = false;
    const timer = setTimeout(
      () =>
        request<Measures>(
          "/models/" + model.id + "/measurements",
          jsonPost({ parameters: params, sides }),
        )
          .then((data) => {
            if (!stopped) setMetrics(data);
          })
          .catch((err) => {
            if (!stopped) setError(msg(err));
          }),
      220,
    );
    return () => {
      stopped = true;
      clearTimeout(timer);
    };
  }, [model, params, sides]);
  useEffect(() => {
    try {
      localStorage.setItem(
        "rhinova:edit:" + model.id,
        JSON.stringify({ active, scenarios }),
      );
    } catch {}
  }, [active, scenarios, model.id]);
  useEffect(() => {
    if (!toast) return;
    const id = setTimeout(() => setToast(""), 3500);
    return () => clearTimeout(id);
  }, [toast]);
  useEffect(() => {
    function key(e: KeyboardEvent) {
      if (
        e.target instanceof HTMLInputElement ||
        e.target instanceof HTMLSelectElement
      )
        return;
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "z") {
        e.preventDefault();
        undo(e.shiftKey);
      }
    }
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  }, [active]);
  function applyModel(next: Model, nextScenarios = scenarios) {
    if (next.id !== model.id) {
      try {
        localStorage.setItem(
          "rhinova:edit:" + next.id,
          JSON.stringify({ active, scenarios: nextScenarios }),
        );
      } catch {}
    }
    replace(next);
  }
  async function refitCaptures() {
    setSaving(true);
    setError("");
    try {
      const revision = await request<{ id: string }>("/models/" + model.id + "/fit-captures", jsonPost({}));
      applyModel(await request<Model>("/models/" + revision.id));
    } catch (err) {
      setError(msg(err));
    } finally {
      setSaving(false);
    }
  }
  async function saveLabels() {
    setSaving(true);
    setError("");
    try {
      const next = await request<Model>(
        "/models/" + model.id + "/landmarks",
        jsonPost({
          landmarks: labels,
          radii,
          ridge,
          brushes,
          photo_points: photoEdits,
        }),
      );
      applyModel(next);
      setLabels(next.landmarks);
      setPhotoEdits(next.photo_points ?? []);
      setRidge(next.ridge ?? []);
      setBrushes(next.brushes ?? {});
      setAssign("off");
      setToast("Anatomik düzeltmeler modele uygulandı.");
    } catch (err) {
      setError(msg(err));
    } finally {
      setSaving(false);
    }
  }
  async function download() {
    setExporting(format);
    setError("");
    try {
      if (format === "png" || format === "board") {
        if (!renderer.current || !loaded)
          throw Error("Doku yüklenirken dışa aktarım bekleniyor.");
        downloadBlob(
          format === "png"
            ? await renderer.current.snapshot()
            : await renderer.current.board(),
          "RHINOVA-" + format + ".png",
        );
      } else await exportFile(model.id, format, params, current.label, sides);
      setMenu(false);
    } catch (err) {
      setError(msg(err));
    } finally {
      setExporting("");
    }
  }
  async function importJson(file: File) {
    try {
      const data = JSON.parse(await file.text());
      if ((data.model_id ?? data.id) !== model.id)
        throw Error("JSON başka bir modele ait.");
      const parameters = data.parameters ?? data.changes;
      if (!parameters || typeof parameters !== "object")
        throw Error("JSON düzenleme değerlerini içermiyor.");
      const next: Params = {};
      for (const t of model.tools) {
        const v = parameters[t.id] ?? 0;
        if (!Number.isFinite(v) || v < t.min || v > t.max)
          throw Error(t.label + " değeri aralık dışında.");
        next[t.id] = v;
        if (data.sides?.[t.id])
          next["side:" + t.id] =
            data.sides[t.id] === "left"
              ? 1
              : data.sides[t.id] === "right"
                ? 2
                : 0;
      }
      const restored = {
        landmarks: data.landmarks ?? model.landmarks,
        radii: data.labels?.radii ?? {},
        ridge: data.labels?.ridge ?? [],
        brushes: data.labels?.brushes ?? {},
        photo_points: data.labels?.photo_points ?? [],
      };
      const currentLabels = {
        landmarks: model.landmarks,
        radii: model.radii ?? {},
        ridge: model.ridge ?? [],
        brushes: model.brushes ?? {},
        photo_points: model.photo_points ?? [],
      };
      if (JSON.stringify(restored) !== JSON.stringify(currentLabels)) {
        const adjusted = await request<Model>(
          "/models/" + model.id + "/landmarks",
          jsonPost(restored),
        );
        applyModel(
          adjusted,
          scenarios.map((s, i) => (i === active ? updateHistory(s, next) : s)),
        );
        setLabels(adjusted.landmarks);
        setRadii(adjusted.radii ?? {});
        setRidge(adjusted.ridge ?? []);
        setBrushes(adjusted.brushes ?? {});
        setPhotoEdits(adjusted.photo_points ?? []);
      }
      commit(next);
      setMenu(false);
      setToast("JSON etiketleri ve düzenlemeleri senaryoya uygulandı.");
    } catch (err) {
      setError(msg(err));
    }
  }
  const alteredCount = model.tools.filter((t) => params[t.id] !== 0).length;
  const fixedView = mode === "grid" || mode === "photo";
  return (
    <main className="editor">
      <div className="editor-bar">
        <div className="editor-project">
          <button
            className="icon-button"
            onClick={home}
            aria-label="Çalışma alanlarına dön"
          >
            <ArrowLeft size={18} />
          </button>
          <div>
            <small>3D SİMÜLASYON EDİTÖRÜ</small>
            <h1>{name}</h1>
            {latestModelId && latestModelId !== model.id && (
              <a className="latest-model" href={"#model/" + latestModelId}>
                Güncel modeli aç <ArrowUpRight size={12} />
              </a>
            )}
          </div>
        </div>
        <div className="editor-actions">
          <button
            className="icon-button"
            disabled={!current.past.length}
            onClick={() => undo()}
            title="Geri al"
          >
            <Undo2 size={17} />
          </button>
          <button
            className="icon-button"
            disabled={!current.future.length}
            onClick={() => undo(true)}
            title="İleri al"
          >
            <Redo2 size={17} />
          </button>
          <label className="combo">
            <Columns2 size={15} />
            <select
              value={mode}
              aria-label="Karşılaştırma modu"
              onChange={(e) => changeMode(e.target.value as Compare)}
            >
              {Object.entries(compareNames).map(([k, v]) => (
                <option
                  key={k}
                  value={k}
                  disabled={k === "photo" && !alignedSources.length}
                >
                  {v}
                </option>
              ))}
            </select>
          </label>
          <button className="primary compact" onClick={() => setMenu(true)}>
            <Download size={15} /> Dışa aktar
          </button>
        </div>
      </div>
      {error && (
        <div role="alert" className="notice error-text">
          {error}
          <button
            className="icon-button"
            onClick={() => setError("")}
            title="Kapat"
          >
            <X size={14} />
          </button>
        </div>
      )}
      {toast && (
        <div role="status" className="notice">
          <Check size={14} />
          {toast}
        </div>
      )}
      <div className="editor-layout">
        <aside className={"editor-left " + (sidebar ? "show" : "")}>
          <div className="side-heading">
            <Layers size={15} /> ÇALIŞMA ALANI
          </div>
          <h3>Kaynak görüntüler</h3>
          <div className="source-list">
            {sources.map((s, i) => (
              <button
                key={s.slot + i}
                disabled={!fittedCameras.has(s.slot)}
                title={
                  model.meta.profile_fit?.excluded?.find(
                    (p) => p.slot === s.slot,
                  )?.reason
                }
                onClick={() => {
                  setSourceSlot(s.slot);
                  changeMode("photo");
                  matchSourceDirection(s.slot);
                }}
              >
                <img src={s.url} alt="" />
                <span>
                  {sourceName(s.slot)}
                  {!fittedCameras.has(s.slot) ? (
                    <small>Hizalamaya alınmadı</small>
                  ) : fittedCameras.get(s.slot)?.observation_type ===
                    "profile_silhouette" ? (
                    <small>Profil silueti</small>
                  ) : faceWidthPixels(s.metrics) ? (
                    <small>Yüz genişliği · {Math.round(faceWidthPixels(s.metrics)!)} px</small>
                  ) : null}
                </span>
                <ArrowUpRight size={12} />
              </button>
            ))}
          </div>
          <h3>Senaryolar</h3>
          <div className="scenario-list">
            {scenarios.map((s, i) => (
              <button
                key={i}
                className={active === i ? "active" : ""}
                onClick={() => {
                  setActive(i);
                  setPreview(null);
                }}
              >
                <Layers size={14} />
                {s.label}
                {i === active && <Check size={12} />}
              </button>
            ))}
          </div>
          <button
            className="text-btn"
            onClick={() => {
              const n = scenarios.length;
              setScenarios((a) => [
                ...a,
                {
                  ...makeHistory(
                    "Senaryo " + (n < 26 ? String.fromCharCode(65 + n) : n + 1),
                  ),
                  value: { ...current.value },
                },
              ]);
              setActive(n);
              setPreview(null);
            }}
          >
            <Plus size={14} /> Senaryo ekle
          </button>
          <div className="engine-panel">
            <small>REKONSTRÜKSİYON MOTORU</small>
            <strong>
              <Box size={15} />
              {model.meta.engine}
            </strong>
            <p>{model.meta.calibration?.label}</p>
            {Boolean(balancedPhotos?.length) && <p>Fotoğraflardaki ışık ve renk farkları ortak cilt bölgelerine göre dengelendi.</p>}
            {modeledOpenings.length > 0 && (
              <p>{modeledOpenings.length === 2
                ? "İki burun deliğinin çekimlerde görünmeyen iç yüzeyleri tahmin edildi."
                : (modeledOpenings[0][0] === "left" ? "Sol" : "Sağ") + " burun deliğinin görünmeyen iç yüzeyi tahmin edildi."}</p>
            )}
            {model.meta.capture_update_available && (
              <button className="text-btn" disabled={saving} onClick={refitCaptures}>
                {saving ? "Fotoğraflar eşleştiriliyor…" : "Burnu fotoğraflara göre güncelle"}
              </button>
            )}
            {model.meta.capture_fit?.tip?.status === "insufficient_tip_evidence" && (
              <p>Çekimlerde burun ucunun alt kenarı yeterince seçilemiyor. Bu bölgeyi daha iyi ölçmek için ucu belirgin gösteren bir tam profil fotoğrafı ekleyebilirsiniz.</p>
            )}
            {Array.isArray(model.meta.selected_video_frames) &&
              model.sources.some((s) => s.slot === "video") && (
                <p>
                  {model.meta.selected_video_frames.length} video karesi
                  kullanıldı.
                </p>
              )}
            <p>Kafa arkası, saç ve kulaklar şablonla tamamlanır.</p>
            {typeof model.meta.fallback_reason === "string" &&
              model.meta.fallback_reason && <p>{model.meta.fallback_reason}</p>}
          </div>
        </aside>
        <section className="arena" ref={arena}>
          <div className="viewport-tools">
            <button
              className="icon-button mobile-only"
              onClick={() => setSidebar(!sidebar)}
              title="Çalışma alanı"
            >
              <Layers size={15} />
            </button>
            <label className="combo">
              <Layers size={14} />
              <select
                aria-label="Yüzey görünümü"
                value={surface}
                onChange={(e) => {
                  setSurface(e.target.value as Surface);
                  if (mode === "photo" && e.target.value !== "texture") setPhotoOriginal(false);
                }}
              >
                {Object.entries(surfaceNames).map(([k, v]) => (
                  <option key={k} value={k}>
                    {v}
                  </option>
                ))}
              </select>
            </label>
            {mode === "side" && (
              <button
                type="button"
                aria-pressed={noseFocus}
                onClick={() => {
                  const enabled = !noseFocus;
                  setNoseFocus(enabled);
                  const angle = view && view !== "back" && view !== "nostrils" ? view : selectedTool?.view ?? "front";
                  chooseView(angle, enabled);
                }}
              >
                <Focus size={14} /> Buruna odaklan
              </button>
            )}
            {mode === "photo" && photoCrop && (
              <button type="button" aria-pressed={photoFocus} onClick={() => setPhotoFocus(!photoFocus)}>
                <Focus size={14} /> Buruna odaklan
              </button>
            )}
            <span className="viewport-top-spacer" />
            <button
              className="icon-button"
              title="Yakınlaştır"
              disabled={mode === "photo"}
              onClick={() => renderer.current?.zoom(1.2)}
            >
              <Plus size={15} />
            </button>
            <button
              className="icon-button"
              title="Uzaklaştır"
              disabled={mode === "photo"}
              onClick={() => renderer.current?.zoom(1 / 1.2)}
            >
              <Minus size={15} />
            </button>
            <button
              className="icon-button"
              title="Kadrajı sıfırla"
              disabled={mode === "photo"}
              onClick={() => {
                setView("front");
                setNoseFocus(false);
                setSpinning(false);
                renderer.current?.fit();
              }}
            >
              <Focus size={15} />
            </button>
            <button
              className="icon-button"
              title="Tam ekran"
              onClick={() => {
                if (document.fullscreenElement) void document.exitFullscreen();
                else
                  arena.current
                    ?.requestFullscreen()
                    .catch((e) => setError(msg(e)));
              }}
            >
              <Expand size={15} />
            </button>
          </div>
          <div className={"viewport " + (mode === "photo" ? "photo-mode" : "")}>
            {mode === "photo" && source && (
              <div className="photo-compare">
                {activeCrop && camFit ? (
                  <svg viewBox={activeCrop.join(" ")} width="100%" height="100%"
                    style={{ position: "absolute" }} role="img" aria-label={sourceName(source.slot) + " kaynak fotoğrafı"}>
                    <image width={camFit.image_size[0]} height={camFit.image_size[1]} href={source.url} />
                  </svg>
                ) : <img
                  src={source.url}
                  alt={sourceName(source.slot) + " kaynak fotoğrafı"}
                />}
                <span className="canvas-tag">Kaynak fotoğraf</span>
              </div>
            )}
            <div className="canvas-wrap">
              <div className="canvas-host" ref={host} />
              {webglError ? (
                <div className="canvas-error">{webglError}</div>
              ) : (
                !loaded && (
                  <div className="canvas-error">
                    <LoaderCircle size={18} className="spin" /> Doku yükleniyor
                  </div>
                )
              )}
              {mode === "side" || mode === "curtain" ? (
                <>
                  <span className="canvas-tag left">Orijinal</span>
                  <span className="canvas-tag right">Düzenlenmiş</span>
                </>
              ) : mode === "grid" ? (
                <div className="grid-labels">
                  {allCameras.map((a) => (
                    <span key={a}>{cameraNames[a]}</span>
                  ))}
                </div>
              ) : (
                <span className="canvas-tag">
                  {mode === "photo" && photoOriginal ? "Başlangıç modeli" : mode === "overlay" ? "Üst üste" : current.label}
                </span>
              )}
              {mode === "side" && (
                <div className="split-mark" style={{ left: "50%" }} />
              )}
              {mode === "curtain" && (
                <label
                  className="curtain-handle"
                  style={{ left: fraction * 100 + "%" }}
                  onPointerDown={(e) => {
                    e.preventDefault();
                    e.currentTarget.setPointerCapture(e.pointerId);
                  }}
                  onPointerMove={(e) => {
                    if (!e.currentTarget.hasPointerCapture(e.pointerId)) return;
                    const r =
                      e.currentTarget.parentElement!.getBoundingClientRect();
                    setFraction(
                      Math.min(
                        0.985,
                        Math.max(0.015, (e.clientX - r.left) / r.width),
                      ),
                    );
                  }}
                >
                  <input
                    aria-label="Perdeyi sürükle"
                    type="range"
                    min="0"
                    max="100"
                    step=".1"
                    value={fraction * 100}
                    onChange={(e) => setFraction(+e.target.value / 100)}
                  />
                  <i>‹ ›</i>
                </label>
              )}
              {assign !== "off" && (
                <div className="pick-msg">
                  <MousePointer2 size={14} />
                  {assign === "vertex"
                    ? "Yüzeyden bir nokta seçin"
                    : assign === "brush"
                      ? "Etki alanını boyamak için yüzeyi sürükleyin"
                      : "Burun sırtı boyunca noktaları seçin"}
                </div>
              )}
              {loaded && assign === "off" && (
                <div className="orbit-controls">
                  {fixedView ? (
                    <button type="button" onClick={() => changeMode("single")}>
                      <Orbit size={15} /> Serbest 3D
                    </button>
                  ) : (
                    <>
                      <button
                        type="button"
                        aria-pressed={spinning}
                        aria-label={
                          spinning
                            ? "Otomatik dönüşü durdur"
                            : "Modeli 360° döndür"
                        }
                        onClick={() => {
                          const next = !spinning;
                          setView(null);
                          setSpinning(next);
                          renderer.current?.setSpinning(next);
                        }}
                      >
                        {spinning ? <Pause size={14} /> : <Play size={14} />}
                        {spinning ? "Durdur" : "360° döndür"}
                      </button>
                      <span className="orbit-instruction">
                        Sürükleyerek döndür
                      </span>
                    </>
                  )}
                </div>
              )}
              {motionFraction < 1 && (
                <div className="surface-limit" role="status">
                  Yüzeyi korumak için hareket sınırlandı. %
                  {Math.round(motionFraction * 100)}
                </div>
              )}
              {surface === "confidence" && (
                <div className="heat-key confidence">
                  Şablon <i /> Görüntü desteği
                </div>
              )}
              {surface === "heat" && (
                <div className="heat-key">
                  0 mm <i /> {number(heatMax)} mm
                </div>
              )}
            </div>
          </div>
          <div className="view-bottom">
            {mode === "overlay" || mode === "curtain" ? (
              <label className="fraction">
                {mode === "overlay" ? "Saydamlık" : "Perde konumu"}
                <input
                  type="range"
                  step=".01"
                  min="0"
                  max="1"
                  value={fraction}
                  onChange={(e) => setFraction(+e.target.value)}
                />
                {Math.round(fraction * 100)}%
              </label>
            ) : null}
            {mode === "photo" ? (
              <>
              <label className="photo-select">
                <Camera size={14} />
                <select
                  aria-label="Karşılaştırma fotoğrafı"
                  value={sourceSlot}
                  onChange={(e) => {
                    setSourceSlot(e.target.value);
                    matchSourceDirection(e.target.value);
                  }}
                >
                  {alignedSources.map((s, i) => (
                    <option key={s.slot + i} value={s.slot}>
                      {sourceName(s.slot)}
                    </option>
                  ))}
                </select>
              </label>
              <label className="photo-select">
                <select aria-label="Fotoğrafla karşılaştırılan model" value={photoOriginal ? "base" : "edit"}
                  onChange={(e) => {
                    const original = e.target.value === "base";
                    setPhotoOriginal(original);
                    if (original) setSurface("texture");
                  }}>
                  <option value="base">Başlangıç modeli</option>
                  <option value="edit">{current.label}</option>
                </select>
              </label>
              </>
            ) : (
              mode !== "grid" && (
                <div className="camera-tabs">
                  {(Object.keys(editorViews) as EditorView[]).map((a) => (
                    <button
                      key={a}
                      className={view === a ? "active" : ""}
                      onClick={() => chooseView(a)}
                    >
                      {editorViews[a]}
                    </button>
                  ))}
                </div>
              )
            )}
          </div>
        </section>
        <aside className="editor-right">
          <div className="inspector-tabs">
            {[
              ["tools", "Araçlar"],
              ["measure", "Ölçüm"],
              ["anatomy", "Anatomi"],
              ["history", "Geçmiş"],
            ].map(([k, v]) => (
              <button
                className={tab === k ? "active" : ""}
                key={k}
                onClick={() => {
                  setTab(k);
                  if (k !== "anatomy") setAssign("off");
                }}
              >
                {v}
              </button>
            ))}
          </div>
          {tab === "tools" ? (
            <div className="inspector">
              <div className="inspector-heading">
                <div>
                  <span className="micro">GEOMETRİ</span>
                  <h2>Burun araçları</h2>
                </div>
                <button
                  className="icon-button"
                  disabled={!alteredCount}
                  title="Tüm araçları sıfırla"
                  onClick={() => commit({})}
                >
                  <RotateCcw size={15} />
                </button>
              </div>
              {model.tools.map((t, i) => (
                <div key={t.id}>
                  {(i === 0 || i === 6) && (
                    <div className="tool-group">
                      {i === 0 ? "Temel araçlar" : "Ek araçlar"}
                    </div>
                  )}
                  <div className={"tool " + (tool === t.id ? "selected" : "")}>
                    <div className="tool-top">
                      <button onClick={() => chooseTool(t.id)}>
                        {t.label}
                      </button>
                      <label>
                        <input
                          aria-label={t.label + " değeri"}
                          type="number"
                          step={t.step}
                          min={t.min}
                          max={t.max}
                          value={params[t.id]}
                          onFocus={() => setTool(t.id)}
                          onChange={(e) => {
                            const val = e.currentTarget.valueAsNumber;
                            if (Number.isFinite(val)) {
                              setPhotoOriginal(false);
                              setPreview({
                                ...values,
                                [t.id]: Math.max(t.min, Math.min(t.max, val)),
                              });
                            }
                          }}
                          onBlur={() => {
                            if (preview) commit(preview);
                          }}
                          onKeyDown={(e) => {
                            if (e.key === "Enter") e.currentTarget.blur();
                          }}
                        />
                        {t.unit}
                      </label>
                    </div>
                    <input
                      className="tool-slider"
                      type="range"
                      aria-label={t.label}
                      aria-describedby={tool === t.id && (model.meta.deformation_version ?? 1) >= 3 ? "motion-" + t.id : undefined}
                      disabled={saving}
                      min={t.min}
                      max={t.max}
                      step={t.step}
                      value={params[t.id]}
                      onFocus={() => setTool(t.id)}
                      onChange={(e) => {
                        setPhotoOriginal(false);
                        setPreview({ ...values, [t.id]: Number(e.currentTarget.value) });
                      }}
                      onPointerUp={(e) =>
                        commit({
                          ...values,
                          [t.id]: Number(e.currentTarget.value),
                        })
                      }
                      onKeyUp={(e) => {
                        if (preview)
                          commit({
                            ...preview,
                            [t.id]: Number(e.currentTarget.value),
                          });
                      }}
                      onBlur={() => {
                        if (preview) commit(preview);
                      }}
                    />
                    {tool === t.id && (
                      <div className="tool-caption">
                        <small>{cameraNames[t.view]}</small>
                        {t.bilateral && (
                          <select
                            aria-label="Simetri"
                            value={values["side:" + t.id] ?? 0}
                            onChange={(e) =>
                              commit({
                                ...values,
                                ["side:" + t.id]: +e.target.value,
                              })
                            }
                          >
                            <option value={0}>Toplam genişlik</option>
                            <option value={1}>Yalnız sol</option>
                            <option value={2}>Yalnız sağ</option>
                          </select>
                        )}
                        <button
                          className="reset-one"
                          title={t.label + " sıfırla"}
                          onClick={() => commit({ ...values, [t.id]: 0 })}
                        >
                          <RotateCcw size={11} />
                        </button>
                      </div>
                    )}
                    {tool === t.id && (model.meta.deformation_version ?? 1) >= 3 && (
                      <p id={"motion-" + t.id} className="tool-motion">{t.id === "projection" && (model.meta.deformation_version ?? 1) >= 11
                        ? "Sadece burun ucu öne veya geriye gider. Kökten uç üstüne kadar sırt ve kemer yerinde kalır."
                        : t.id === "projection" && (model.meta.deformation_version ?? 1) >= 5
                        ? "Uç öne çıktıkça deliklerin ön kenarı ucu izler. Arka kenarlar tabana daha yakın kalır ve iki açıklık uzar."
                        : t.id === "hump" && (model.meta.deformation_version ?? 1) >= 7
                        ? (model.ridge?.length || ["rhinion", "dorsum"].some((mark) =>
                            model.default_landmarks && model.landmarks[mark] !== model.default_landmarks[mark])
                          ? "Kemer hareketi seçtiğin sırt bölgesini izler."
                          : "Kemer hareketi kişinin profilindeki çıkıntılara odaklanır. Burun ucu ve deliklerin iç kenarları daha az hareket eder.")
                        : t.id === "hump" && (model.meta.deformation_version ?? 1) >= 4
                        ? "Kemer yükselirken burun ucu, delikler arasındaki köprü ve deliklerin iç kenarları daha küçük bir hareketle eşlik eder."
                        : t.id === "rotation" && (model.meta.deformation_version ?? 1) >= 10
                        ? "Değer, burun ucunun mm cinsinden yukarı-aşağı hareketidir; ucun öne çıkıklığı korunur. Uç aşağı indikçe sırtta yumuşak bir kemer belirir; uç kalktıkça kemer kaybolur."
                        : toolMotion[t.id]}</p>
                    )}
                  </div>
                </div>
              ))}
            </div>
          ) : null}
          {tab === "measure" && (
            <div className="inspector">
              <span className="micro">3D LANDMARK ÖLÇÜMLERİ</span>
              <h2>Öncesi / sonrası</h2>
              <p className="muted helper">{model.meta.calibration.label}</p>
              {metrics ? (
                <>
                  <div className="measure-row head">
                    <span>Ölçüm</span>
                    <span>Önce</span>
                    <span>Sonra</span>
                  </div>
                  {metrics.definitions.map((d) => (
                    <button
                      className={
                        "measure-row " + (line === d.key ? "active" : "")
                      }
                      aria-pressed={line === d.key}
                      onClick={() => {
                        const selected = line !== d.key;
                        setLine(selected ? d.key : "");
                        if (selected && d.view) inspectFrom(d.view);
                      }}
                      key={d.key}
                    >
                      <span>
                        {d.label}
                        <small>{d.unit}</small>
                      </span>
                      <span>{number(metrics.before[d.key])}</span>
                      <b>{number(metrics.after[d.key])}</b>
                    </button>
                  ))}
                </>
              ) : (
                <p>Ölçümler hesaplanıyor…</p>
              )}
            </div>
          )}
          {tab === "anatomy" && (
            <div className="inspector anatomy">
              <span className="micro">ANATOMİK ETİKETLEME</span>
              <h2>Referans noktaları</h2>
              <label>
                Etiket
                <select
                  aria-label="Etiket"
                  value={label}
                  onChange={(e) => setLabel(e.target.value)}
                >
                  {Object.keys(labels).filter((k) => k !== "root" && k !== "tip").map((k) => (
                    <option key={k} value={k}>
                      {labelFor(k)}
                    </option>
                  ))}
                </select>
              </label>
              <p className="mono muted">Vertex {labels[label]}</p>
              {rootNearTip && <p role="status">Seçilen kök burun ucuna çok yakın. Profilden, alın ile üst sırtın birleştiği noktayı kontrol et.</p>}
              {defaultMark !== undefined && labels[label] !== defaultMark && (
                <button onClick={() => {
                  setLabels((old) => ({ ...old, [label]: defaultMark }));
                  setAssign("off");
                }}>Bu etiketi otomatik noktaya döndür</button>
              )}
              <button
                className={assign === "vertex" ? "accent-btn" : ""}
                onClick={() => {
                  setMode("single");
                  setAssign(assign === "vertex" ? "off" : "vertex");
                }}
              >
                <MousePointer2 size={14} />{" "}
                {assign === "vertex" ? "Seçimi bitir" : "Modelde nokta seç"}
              </button>
              {partner && partner in labels && (
                <button
                  onClick={() => {
                    setLabels((old) => ({
                      ...old,
                      [partner]: pairedVertex(model.vertices, old[label]),
                    }));
                    setToast(
                      "Karşı taraftaki etiket eşleştirildi. Uygulamak için kaydedin.",
                    );
                  }}
                >
                  Karşı tarafı eşleştir
                </button>
              )}
              <button
                disabled={!landmarkSources.length}
                onClick={() => setPhotoForm(!photoForm)}
              >
                <Image size={14} /> Fotoğrafta düzelt
                {photoEdits.length ? " (" + photoEdits.length + ")" : ""}
              </button>
              {photoForm && editSource && (
                <>
                  <select
                    aria-label="Etiket fotoğrafı"
                    value={editSource.slot}
                    onChange={(e) => setEditSourceSlot(e.target.value)}
                  >
                    {landmarkSources.map((s, i) => (
                      <option value={s.slot} key={s.slot + i}>
                        {sourceName(s.slot)}
                      </option>
                    ))}
                  </select>
                  <PhotoPoint
                    source={editSource}
                    vertex={labels[label]}
                    corrected={photoEdits.find(
                      (p) =>
                        p.slot === editSource.slot &&
                        p.vertex === labels[label],
                    )}
                    onPick={(x, y) => {
                      if (labels[label] >= 468) {
                        setError(
                          "Fotoğraf düzeltmesi için özgün yüz noktalarından birini seçin.",
                        );
                        return;
                      }
                      setPhotoEdits((old) => [
                        ...old.filter(
                          (p) =>
                            p.slot !== editSource.slot ||
                            p.vertex !== labels[label],
                        ),
                        { slot: editSource.slot, vertex: labels[label], x, y },
                      ]);
                      setToast(
                        "Fotoğraf noktası seçildi. Uygulamak için kaydedin.",
                      );
                    }}
                  />
                </>
              )}
              <button
                className={assign === "ridge" ? "accent-btn" : ""}
                onClick={() => {
                  setMode("single");
                  setAssign(assign === "ridge" ? "off" : "ridge");
                }}
              >
                <Activity size={14} />{" "}
                {assign === "ridge" ? "Eğriyi bitir" : "Sırt eğrisi çiz"}{" "}
                {ridge.length ? "(" + ridge.length + ")" : ""}
              </button>
              {ridge.length > 0 && (
                <button onClick={() => setRidge([])}>
                  Sırt eğrisini sıfırla
                </button>
              )}
              <label>
                Maske aracı
                <select
                  value={tool}
                  onChange={(e) => {
                    setTool(e.target.value);
                    setSurface("anatomy");
                  }}
                >
                  {model.tools.map((t) => (
                    <option key={t.id} value={t.id}>
                      {t.label}
                    </option>
                  ))}
                </select>
              </label>
              {selectedTool && (
                <label>
                  Maske genişliği · {selectedTool.label}
                  <input
                    type="range"
                    min=".6"
                    max="1.6"
                    step=".05"
                    value={radii[tool] ?? 1}
                    onChange={(e) =>
                      setRadii((o) => ({ ...o, [tool]: +e.target.value }))
                    }
                  />
                  {number(radii[tool] ?? 1)} ×
                </label>
              )}
              <div className="brush-area">
                <label>
                  Fırça yarıçapı · {brushRadius} mm
                  <input
                    aria-label="Fırça yarıçapı"
                    type="range"
                    min="1"
                    max="35"
                    value={brushRadius}
                    onChange={(e) => setBrushRadius(+e.target.value)}
                  />
                </label>
                <label>
                  Fırça etkisi
                  <select
                    aria-label="Fırça etkisi"
                    value={brushStrength}
                    onChange={(e) => setBrushStrength(+e.target.value)}
                  >
                    <option value="0.65">Maskeye ekle</option>
                    <option value="-0.65">Maskeden çıkar</option>
                  </select>
                </label>
                <div>
                  <button
                    className={assign === "brush" ? "accent-btn" : ""}
                    onClick={() => {
                      setMode("single");
                      setSurface("anatomy");
                      setAssign(assign === "brush" ? "off" : "brush");
                    }}
                  >
                    {assign === "brush" ? "Fırçayı bırak" : "Yüzeyde boya"}
                  </button>
                  <button
                    title="Son fırça izini geri al"
                    disabled={!brushes[tool]?.length}
                    onClick={() =>
                      setBrushes((old) => ({
                        ...old,
                        [tool]: old[tool].slice(0, -1),
                      }))
                    }
                  >
                    <Undo2 size={13} />
                  </button>
                </div>
                <small>
                  {brushes[tool]?.length ?? 0} / 96 iz · Kaydedince maske
                  güncellenir.
                </small>
              </div>
              <button
                className="primary"
                disabled={saving}
                onClick={saveLabels}
              >
                {saving ? (
                  <LoaderCircle size={14} className="spin" />
                ) : (
                  <Check size={14} />
                )}{" "}
                Düzeltmeleri uygula
              </button>
            </div>
          )}
          {tab === "history" && (
            <div className="inspector">
              <span className="micro">{current.label}</span>
              <h2>Değişiklik geçmişi</h2>
              {!current.past.length ? (
                <p className="muted helper">
                  Bu senaryo için henüz kayıtlı düzenleme yok.
                </p>
              ) : (
                [...current.past, current.value].slice(1).map((v, i) => {
                  const old = current.past[i];
                  const changed = model.tools.filter(
                    (t) =>
                      v[t.id] !== old[t.id] ||
                      v["side:" + t.id] !== old["side:" + t.id],
                  );
                  return (
                    <div className="history-row" key={i}>
                      <HistoryIcon size={13} />
                      <span>
                        {changed
                          .map(
                            (t) =>
                              t.label + " " + number(v[t.id] ?? 0) + t.unit,
                          )
                          .join(", ") || "Senaryo güncellendi"}
                      </span>
                    </div>
                  );
                })
              )}
            </div>
          )}
        </aside>
      </div>
      <footer className="model-status">
        <span>
          <i className="dot" />
          {model.meta.engine}
        </span>
        <span>{number(model.meta.seconds)} sn</span>
        <span>
          {model.vertices.length.toLocaleString("tr-TR")} vertex ·{" "}
          {model.faces.length.toLocaleString("tr-TR")} üçgen
        </span>
        <span>{model.meta.texture_size} px doku</span>
        {typeof model.meta.skin_cleanup === "boolean" && (
          <span>{model.meta.skin_cleanup ? "Kırmızı iz azaltma açık" : "Özgün ten dokusu"}</span>
        )}
        <span>{model.meta.calibration?.label}</span>
        {totalMs !== undefined && (
          <span title="İlk dosya seçiminden ilk dokulu çizime kadar geçen süre (kullanıcı beklemeleri dahil)">
            Uçtan uca {number(totalMs / 1000)} sn
          </span>
        )}
        <span
          title={
            "Tarayıcı doku yükleme ve ilk çizim " + Math.round(renderMs) + " ms"
          }
        >
          {fps} FPS
        </span>
      </footer>
      {menu && (
        <div className="modal-back" onClick={() => setMenu(false)}>
          <section
            className="modal panel"
            role="dialog"
            aria-label="Dışa aktar"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="panel-title">
              <h2>Dışa aktar</h2>
              <button
                className="icon-button"
                onClick={() => setMenu(false)}
                title="Kapat"
              >
                <X size={16} />
              </button>
            </div>
            <div className="modal-body">
              <p>
                {name} · {current.label}
              </p>
              <label>
                Dosya biçimi
                <select
                  value={format}
                  onChange={(e) => setFormat(e.target.value)}
                >
                  {Object.entries({
                    glb: "Düzenlenmiş dokulu GLB",
                    original_glb: "Orijinal dokulu GLB",
                    obj: "OBJ + MTL + doku (ZIP)",
                    json: "Düzenleme ve ölçüm JSON",
                    csv: "Ölçüm CSV",
                    png: "3D görünüm PNG",
                    board: "Altı açı karşılaştırma paftası",
                    pdf: "PDF değerlendirme raporu",
                  }).map(([k, v]) => (
                    <option key={k} value={k}>
                      {v}
                    </option>
                  ))}
                </select>
              </label>
              <button
                className="primary"
                disabled={!!exporting}
                onClick={download}
              >
                {exporting ? (
                  <LoaderCircle className="spin" size={15} />
                ) : (
                  <Download size={15} />
                )}{" "}
                Dosyayı indir
              </button>
              <button onClick={() => importRef.current?.click()}>
                <HistoryIcon size={14} /> Düzenleme JSON’u aç
              </button>
              <input
                ref={importRef}
                type="file"
                accept="application/json"
                hidden
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  if (f) void importJson(f);
                  e.target.value = "";
                }}
              />
              {error && <small className="error-text">{error}</small>}
            </div>
          </section>
        </div>
      )}
    </main>
  );
}
