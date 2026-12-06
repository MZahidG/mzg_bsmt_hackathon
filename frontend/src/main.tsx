import {
  lazy,
  Suspense,
  useCallback,
  useEffect,
  useRef,
  useState,
} from "react";
import { createRoot } from "react-dom/client";
import {
  Box,
  ChevronRight,
  Cpu,
  Folder,
  FolderOpen,
  Info,
  Layers,
  LoaderCircle,
  Moon,
  Plus,
  RefreshCw,
  ScanFace,
  ShieldCheck,
  Sun,
  Trash2,
  X,
} from "lucide-react";
import Capture from "./Capture";
const Editor = lazy(() => import("./Editor"));
import { jsonPost, request } from "./api";
import type { Model, Session } from "./types";
import "@fontsource-variable/inter/wght.css";
import "./style.css";
const disclaimer =
  "Bu uygulama görsel simülasyon amacıyla geliştirilmiştir. Tıbbi teşhis, cerrahi planlama doğruluğu veya ameliyat sonucu garantisi sağlamaz.";
const describe = (e: unknown) => (e instanceof Error ? e.message : String(e));
function Clock() {
  const [now, setNow] = useState(new Date());
  useEffect(() => {
    const t = setInterval(() => setNow(new Date()), 1000);
    return () => clearInterval(t);
  }, []);
  return (
    <time
      className="local-clock"
      aria-label="Türkiye saati"
      title="Türkiye saati"
      dateTime={now.toISOString()}
    >
      {now.toLocaleTimeString("tr-TR", {
        hour12: false,
        timeZone: "Europe/Istanbul",
      })}{" "}
      <small>TRT</small>
    </time>
  );
}
function App() {
  const [page, setPage] = useState<"capture" | "projects" | "editor">(
      "capture",
    ),
    [sessions, setSessions] = useState<Session[]>([]),
    [session, setSession] = useState<Session>(),
    [model, setModel] = useState<Model>(),
    [captureKey, setCaptureKey] = useState(0);
  const [online, setOnline] = useState(false),
    [hardware, setHardware] = useState<Record<string, unknown>>({}),
    [dialog, setDialog] = useState(""),
    [error, setError] = useState(""),
    [loading, setLoading] = useState(false),
    [doDelete, setDoDelete] = useState<Session>(),
    [theme, setTheme] = useState(
      () => localStorage.getItem("rhinova:theme") ?? "dark",
    );
  const navigation = useRef(0);
  const refresh = useCallback(() => {
    request<{ sessions: Session[] }>("/sessions")
      .then((data) => setSessions(data.sessions))
      .catch((e) => setError(describe(e)));
  }, []);
  const open = useCallback(async (id: string, s?: Session) => {
    const requestId = ++navigation.current;
    setLoading(true);
    setError("");
    try {
      const m = await request<Model>("/models/" + id);
      if (requestId !== navigation.current) return;
      setModel(m);
      if (s) setSession(s);
      setPage("editor");
      history.replaceState(null, "", "#model/" + m.id);
    } catch (e) {
      if (requestId === navigation.current) setError(describe(e));
    } finally {
      if (requestId === navigation.current) setLoading(false);
    }
  }, []);
  function health() {
    request("/system/health")
      .then(() => setOnline(true))
      .catch(() => setOnline(false));
    request<Record<string, unknown>>("/system/hardware")
      .then(setHardware)
      .catch(() => {});
  }
  useEffect(() => {
    health();
    refresh();
    function openLinkedModel() {
      const match = location.hash.match(/^#model\/([a-zA-Z0-9_-]+)$/);
      if (match) {
        void open(match[1]);
      } else if (!location.hash) {
        navigation.current++;
        setLoading(false);
        setError("");
        setSession(undefined);
        setPage("capture");
        setCaptureKey((k) => k + 1);
      }
    }
    if (location.hash) openLinkedModel();
    window.addEventListener("hashchange", openLinkedModel);
    const id = setInterval(health, 30000);
    return () => {
      clearInterval(id);
      window.removeEventListener("hashchange", openLinkedModel);
    };
  }, [refresh, open]);
  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    try {
      localStorage.setItem("rhinova:theme", theme);
    } catch {}
  }, [theme]);
  useEffect(() => {
    function escape(e: KeyboardEvent) {
      if (e.key === "Escape") {
        setDialog("");
        setDoDelete(undefined);
      }
    }
    window.addEventListener("keydown", escape);
    return () => window.removeEventListener("keydown", escape);
  }, []);
  function go(p: "capture" | "projects", s?: Session) {
    if (page === "capture" && p === "capture" && !s) return;
    navigation.current++;
    setLoading(false);
    setError("");
    history.replaceState(null, "", location.pathname + location.search);
    if (p === "capture") {
      setSession(s);
      setCaptureKey((k) => k + 1);
    } else refresh();
    setPage(p);
  }
  function visibleHardware() {
    const entries: Object[] = [];
    for (const [k, v] of Object.entries(hardware)) {
      if (v === null || typeof v === "object") continue;
      entries.push(
        <div key={k}>
          <span>
            {(
              {
                os: "İşletim sistemi",
                system: "Sistem",
                platform: "Platform",
                machine: "Mimari",
                architecture: "Mimari",
                processor: "İşlemci",
                cpu: "İşlemci",
                memory_gb: "Bellek (GB)",
                ram_gb: "Bellek (GB)",
                gpu: "GPU",
                python: "Python",
                node: "Node.js",
                disk_free_gb: "Boş disk (GB)",
                mps: "PyTorch MPS",
                cuda: "CUDA",
              } as Record<string, string>
            )[k] ?? k.replaceAll("_", " ")}
          </span>
          <b>{typeof v === "boolean" ? (v ? "Evet" : "Hayır") : String(v)}</b>
        </div>,
      );
    }
    if (hardware.torch && typeof hardware.torch === "object") {
      for (const [k, v] of Object.entries(
        hardware.torch as Record<string, boolean>,
      )) {
        entries.push(
          <div key={"torch-" + k}>
            <span>
              {(
                {
                  mps: "PyTorch MPS",
                  cuda: "PyTorch CUDA",
                  installed: "PyTorch kurulu",
                } as Record<string, string>
              )[k] ?? k}
            </span>
            <b>{v ? "Evet" : "Hayır"}</b>
          </div>,
        );
      }
    }
    if (hardware.tools && typeof hardware.tools === "object") {
      entries.push(
        <div key="tools">
          <span>Geliştirme araçları</span>
          <b>
            {Object.entries(hardware.tools)
              .filter(([, v]) => v)
              .map(([k]) => k)
              .join(", ")}
          </b>
        </div>,
      );
    }
    return entries as React.ReactNode[];
  }
  async function erase() {
    if (!doDelete) return;
    try {
      await request("/sessions/" + doDelete.id, { method: "DELETE" });
      for (const key of Object.keys(localStorage))
        if (
          key.startsWith("rhinova:edit:" + doDelete.id + "-") ||
          key.startsWith("rhinova:timing:" + doDelete.id + "-") ||
          key === "rhinova:timing:" + doDelete.id
        )
          localStorage.removeItem(key);
      sessionStorage.removeItem("rhinova:job:" + doDelete.id);
      if (session?.id === doDelete.id) {
        setSession(undefined);
        setModel(undefined);
      }
      setDoDelete(undefined);
      refresh();
    } catch (e) {
      setError(describe(e));
    }
  }
  const lastModel =
    page === "capture" && !session
      ? sessions.find((item) => item.model_id)
      : undefined;
  const modelSession =
    model && sessions.find((item) => model.id.startsWith(item.id + "-"));
  return (
    <div className="app-shell">
      <header className="site-header">
        <div className="brand">
          <div className="brand-mark" aria-hidden="true">
            <i />
            <i />
            <i />
          </div>
          <div>
            <div className="brand-name">
              RHINOVA <b>AI</b>
            </div>
            <small>Precision 3D Face &amp; Nose Simulation</small>
          </div>
        </div>
        <nav className="main-nav" aria-label="Ana menü">
          <button
            className={page !== "projects" ? "active" : ""}
            title={lastModel ? lastModel.name + " · 3D editörü aç" : undefined}
            onClick={() => {
              if (lastModel?.model_id) {
                void open(lastModel.model_id, lastModel);
                return;
              }
              if (page === "editor") return;
              go("capture");
            }}
          >
            {lastModel ? (
              <>
                <Box size={16} /> 3D modeli aç
              </>
            ) : (
              <>
                <ScanFace size={16} /> Stüdyo
              </>
            )}
          </button>
          <button
            className={page === "projects" ? "active" : ""}
            onClick={() => go("projects")}
          >
            <FolderOpen size={16} /> Çalışma alanları
          </button>
        </nav>
        <div className="header-actions">
          <Clock />
          <button
            className="device-status"
            onClick={() => setDialog("hardware")}
          >
            <i className={"dot " + (online ? "" : "offline")} />
            <span>{online ? "Yerel sistem" : "Bağlantı bekleniyor"}</span>
            <Cpu size={14} />
          </button>
          <div className="header-divider" />
          <button
            className="icon-button theme-btn"
            aria-label={
              theme === "dark" ? "Açık temaya geç" : "Koyu temaya geç"
            }
            onClick={() => setTheme(theme === "dark" ? "light" : "dark")}
          >
            {theme === "dark" ? <Sun size={17} /> : <Moon size={17} />}
          </button>
        </div>
      </header>
      {error && (
        <div className="global-error" role="alert">
          <Info size={15} />
          {error}
          <button
            onClick={() => {
              setError("");
              refresh();
              health();
            }}
          >
            <RefreshCw size={13} /> Yenile
          </button>
        </div>
      )}
      {loading ? (
        <main className="page loading">
          <LoaderCircle size={22} className="spin" /> Model açılıyor…
        </main>
      ) : page === "capture" ? (
        <Capture
          key={captureKey}
          initial={session}
          onSession={setSession}
          refresh={refresh}
          create={async (name) => {
            const s = await request<Session>("/sessions", jsonPost({ name }));
            refresh();
            return s;
          }}
          ready={(id) => void open(id)}
        />
      ) : page === "editor" && model ? (
        <Suspense
          fallback={
            <main className="page loading">
              <LoaderCircle size={22} className="spin" /> 3D editör açılıyor…
            </main>
          }
        >
          <Editor
            key={model.id}
            model={model}
            name={modelSession?.name ?? session?.name ?? "Simülasyon"}
            latestModelId={modelSession?.model_id}
            replace={(next) => {
              setModel(next);
              history.replaceState(null, "", "#model/" + next.id);
              refresh();
            }}
            home={() => go("projects")}
          />
        </Suspense>
      ) : (
        <main className="page projects">
          <div className="page-heading">
            <div>
              <div className="path">
                <span className="accent-line" /> YEREL KÜTÜPHANE
              </div>
              <h1>Çalışma alanları</h1>
              <p>
                Her kişinin kaynakları, modeli ve düzenlemeleri ayrı bir alanda
                saklanır.
              </p>
            </div>
            <button className="primary" onClick={() => go("capture")}>
              <Plus size={16} /> Yeni simülasyon
            </button>
          </div>
          <section className="panel project-panel">
            <div className="panel-title">
              <div className="eyebrow">
                <Folder size={15} /> KAYITLI ÇALIŞMALAR
              </div>
              <span className="micro">{sessions.length} ALAN</span>
            </div>
            {sessions.length ? (
              <div className="project-list">
                {sessions.map((s) => (
                  <div className="project" key={s.id}>
                    <div className="project-icon">
                      {s.model_id ? <Box size={20} /> : <Layers size={20} />}
                    </div>
                    <div className="project-title">
                      <strong>{s.name}</strong>
                      <small>
                        {s.model_id ? "Düzenlemeye hazır" : "Çekim seti"}
                      </small>
                      {s.model_id && (
                        <button
                          type="button"
                          className="edit-captures"
                          onClick={() => go("capture", s)}
                        >
                          Çekimleri düzenle
                        </button>
                      )}
                    </div>
                    <button
                      className="open-btn"
                      onClick={() =>
                        s.model_id ? open(s.model_id, s) : go("capture", s)
                      }
                    >
                      Aç <ChevronRight size={14} />
                    </button>
                    <button
                      className="icon-button"
                      title="Çalışma alanını sil"
                      onClick={() => setDoDelete(s)}
                    >
                      <Trash2 size={15} />
                    </button>
                  </div>
                ))}
              </div>
            ) : (
              <div className="empty-projects">
                <FolderOpen size={36} />
                <h2>Henüz çalışma alanı yok</h2>
                <p>
                  İlk fotoğrafı yüklediğinizde yeni çalışma alanınız burada
                  görünür.
                </p>
                <button onClick={() => go("capture")}>
                  <Plus size={15} /> Simülasyon oluştur
                </button>
              </div>
            )}
          </section>
        </main>
      )}
      <footer className="legal">
        <ShieldCheck size={13} />
        <span>{disclaimer}</span>
      </footer>
      {(dialog || doDelete) && (
        <div
          className="modal-back"
          onClick={() => {
            setDialog("");
            setDoDelete(undefined);
          }}
        >
          <section
            className="modal panel"
            role="dialog"
            aria-label={doDelete ? "Silme onayı" : "Sistem bilgileri"}
            onClick={(e) => e.stopPropagation()}
          >
            <div className="panel-title">
              <h2>{doDelete ? "Çalışma alanını sil" : "Yerel sistem"}</h2>
              <button
                className="icon-button"
                title="Kapat"
                onClick={() => {
                  setDialog("");
                  setDoDelete(undefined);
                }}
              >
                <X size={16} />
              </button>
            </div>
            <div className="modal-body">
              {doDelete ? (
                <>
                  <p>
                    <strong>{doDelete.name}</strong> alanındaki fotoğraflar,
                    video, model ve düzenlemeler cihazdan silinecek.
                  </p>
                  <button className="danger" onClick={erase}>
                    <Trash2 size={15} /> Kalıcı olarak sil
                  </button>
                  <button onClick={() => setDoDelete(undefined)}>Vazgeç</button>
                </>
              ) : (
                <>
                  <p>
                    <i className={"dot " + (online ? "" : "offline")} />{" "}
                    {online
                      ? "Yerel sunucu çalışıyor"
                      : "Yerel sunucuya ulaşılamıyor"}
                  </p>
                  <div className="hardware-list">{visibleHardware()}</div>
                </>
              )}
            </div>
          </section>
        </div>
      )}
    </div>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
