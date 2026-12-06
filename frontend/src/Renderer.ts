import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import type {
  BrushStroke,
  CameraFit,
  CameraName,
  Compare,
  Model,
  PhotoCrop,
  Surface,
  SurfacePoint,
} from "./types";
import { allCameras, cameraNames } from "./types";
import { displacement } from "./geometry";
import { PhotoViews } from "./PhotoViews";
import { VestibuleMaterial } from "./VestibuleMaterial";
export type EditorView = CameraName | "back" | "nostrils";
const directions: Record<EditorView, number[]> = {
  front: [0, 0, 1],
  right45: [-0.707, 0, 0.707],
  left45: [0.707, 0, 0.707],
  right90: [-1, 0, 0],
  left90: [1, 0, 0],
  bottom: [0, -0.935, 0.355],
  back: [0, 0, -1],
  nostrils: [0, -0.81, 0.586],
};
type Mesh = THREE.Mesh<THREE.BufferGeometry, THREE.MeshStandardMaterial>;
const background = 0x151d24;

export class StudioRenderer {
  private renderer: THREE.WebGLRenderer;
  private scene = new THREE.Scene();
  private camera: THREE.OrthographicCamera;
  private controls: OrbitControls;
  private base: Mesh;
  private edited: Mesh;
  private guides = new THREE.Group();
  private atlas?: THREE.Texture;
  private photoViews?: PhotoViews;
  private editedLining?: VestibuleMaterial;
  private liningTexture?: THREE.Texture;
  private viewDirection = new THREE.Vector3();
  private observer: ResizeObserver;
  private frame = 0;
  private active = true;
  private lastFrameAt = performance.now();
  private center = new THREE.Vector3();
  private span: number;
  private mode: Compare = "single";
  private fraction = 0.5;
  private viewTween?: {
    start: number;
    from: THREE.Vector3;
    to: THREE.Vector3;
    target: THREE.Vector3;
    nextTarget: THREE.Vector3;
    initialZoom: number;
    nextZoom: number;
  };
  private previousWideZoom?: number;
  private sourceCamera?: CameraFit;
  private sourceCrop?: PhotoCrop;
  private photoOriginal = false;
  private measurement: number[] = [];
  private surfacePoints: SurfacePoint[] = [];
  private editedPosition: Float32Array;
  private pointIndex?: number;
  private maxDistance = 0;
  private brushing = false;
  private lastPaintVertex = -1;
  private brushPreview: BrushStroke[] = [];
  private pointerDown?: [number, number];
  private model: Model;
  private toolId?: string;
  private surface?: Surface;
  private onReady: () => void;
  private fpsFrames = 0;
  private fpsSince = performance.now();
  constructor(
    private host: HTMLElement,
    model: Model,
    private onFps: (fps: number) => void,
    onReady: () => void,
    private onPick: (vertex: number) => void,
    private onError: (text: string) => void,
    private onFreeView: () => void,
  ) {
    this.model = model;
    this.onReady = onReady;
    this.renderer = new THREE.WebGLRenderer({
      antialias: true,
      alpha: false,
      preserveDrawingBuffer: true,
      powerPreference: "high-performance",
    });
    this.renderer.setClearColor(background);
    this.renderer.domElement.setAttribute(
      "aria-label",
      "Etkileşimli üç boyutlu yüz modeli. Sürükleyin veya yön tuşlarıyla döndürün.",
    );
    this.renderer.domElement.tabIndex = 0;
    host.append(this.renderer.domElement);
    const geo = new THREE.BufferGeometry();
    this.editedPosition = new Float32Array(model.vertices.flat());
    geo.setAttribute(
      "position",
      new THREE.Float32BufferAttribute(this.editedPosition, 3),
    );
    geo.setIndex(model.faces.flat());
    geo.setAttribute(
      "uv",
      new THREE.Float32BufferAttribute(model.uv.flat(), 2),
    );
    this.updateNormals(geo);
    geo.computeBoundingBox();
    const box = geo.boundingBox!,
      size = box.getSize(new THREE.Vector3());
    box.getCenter(this.center);
    this.span = Math.max(size.y * 1.23, size.x * 1.25, 1);
    const material = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      roughness: 1,
      metalness: 0,
      side: THREE.DoubleSide,
    });
    this.base = new THREE.Mesh(geo, material);
    this.edited = new THREE.Mesh(geo.clone(), material.clone());
    const mask = {value: null as THREE.Texture | null};
    const useMask = {value: false};
    const baseLining = VestibuleMaterial.create(model, mask, useMask);
    this.editedLining = baseLining?.copy();
    if (baseLining && model.meta.lining_mask_url) {
      this.liningTexture = new THREE.TextureLoader().load(model.meta.lining_mask_url, texture => {
        if (!this.active) return;
        mask.value = texture;
        useMask.value = true;
        this.draw();
      });
    }
    if (model.meta.photo_views?.length)
      this.photoViews = new PhotoViews(model.meta.photo_views, model.meta.photo_view_coverage);
    if (model.meta.photo_light || this.photoViews?.count) {
      const light = new THREE.Vector3(...(model.meta.photo_light ?? [0, 0, 0]));
      for (const mesh of [this.base, this.edited]) {
        const lining = mesh === this.base ? baseLining : this.editedLining;
        lining?.update(this.editedPosition);
        mesh.geometry.setAttribute("photoRestNormal", geo.getAttribute("normal").clone());
        mesh.material.customProgramCacheKey = () =>
          "photo-surface-" + (this.photoViews?.count ?? 0) + (lining ? "-vestibule" : "");
        mesh.material.onBeforeCompile = (shader) => {
          shader.uniforms.photoLight = { value: light };
          shader.vertexShader = shader.vertexShader
            .replace("#include <common>", `#include <common>
              attribute vec3 photoRestNormal;
              uniform vec3 photoLight;
              varying float photoGain;`)
            .replace("#include <beginnormal_vertex>", `#include <beginnormal_vertex>
              photoGain = exp(clamp(dot(normal - photoRestNormal, photoLight), -0.26, 0.26));`);
          shader.fragmentShader = shader.fragmentShader
            .replace("#include <common>", "#include <common>\nvarying float photoGain;")
            .replace("#include <opaque_fragment>", `#ifdef USE_MAP
              outgoingLight = diffuseColor.rgb * photoGain;
              #endif
              #include <opaque_fragment>`);
          this.photoViews?.attach(shader);
          lining?.attach(shader);
        };
      }
    }
    (
      this.edited.geometry.getAttribute("position") as THREE.BufferAttribute
    ).setUsage(THREE.DynamicDrawUsage);
    this.scene.add(this.base, this.edited, this.guides);
    this.camera = new THREE.OrthographicCamera(
      -1,
      1,
      1,
      -1,
      0.01,
      this.span * 20,
    );
    this.camera.position
      .copy(this.center)
      .add(new THREE.Vector3(0, 0, this.span * 2.5));
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.target.copy(this.center);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.16;
    this.controls.autoRotateSpeed = 2.4;
    this.controls.minZoom = 0.35;
    this.controls.maxZoom = 7;
    this.controls.panSpeed = 0.75;
    this.controls.addEventListener("start", () => {
      this.interruptPreset();
      this.setSpinning(false);
      this.onFreeView();
    });
    this.scene.add(new THREE.AmbientLight(0xffffff, 1.55));
    const key = new THREE.DirectionalLight(0xfffff4, 1.45);
    key.position.set(-1, 3, 5);
    this.scene.add(key);
    this.atlas = new THREE.TextureLoader().load(
      model.texture_url,
      () => {
        if (this.active) {
          this.draw();
          this.photoViews?.load(this.atlas!.anisotropy, () => this.draw());
          this.onReady();
        }
      },
      undefined,
      () =>
        this.active &&
        this.onError("Doku dosyası yüklenemedi. Modeli yeniden açın."),
    );
    this.atlas.colorSpace = THREE.SRGBColorSpace;
    this.atlas.anisotropy = this.renderer.capabilities.getMaxAnisotropy() || 1;
    this.base.material.map = this.atlas;
    this.edited.material.map = this.atlas;
    this.renderer.domElement.addEventListener("pointerdown", this.down);
    this.renderer.domElement.addEventListener("pointerup", this.up);
    this.renderer.domElement.addEventListener("pointermove", this.move);
    this.renderer.domElement.addEventListener("keydown", this.keydown);
    this.renderer.domElement.addEventListener(
      "pointercancel",
      this.cancelPointer,
    );
    this.observer = new ResizeObserver(() => this.resize());
    this.observer.observe(host);
    this.resize();
    this.tick();
  }
  private down = (event: PointerEvent) => {
    this.renderer.domElement.focus({ preventScroll: true });
    this.pointerDown = [event.clientX, event.clientY];
    if (this.brushing) {
      this.lastPaintVertex = -1;
      this.renderer.domElement.setPointerCapture(event.pointerId);
      this.pick(event);
    }
  };
  private cancelPointer = () => {
    this.pointerDown = undefined;
    this.lastPaintVertex = -1;
  };
  private move = (event: PointerEvent) => {
    if (
      !this.brushing ||
      !this.pointerDown ||
      !this.renderer.domElement.hasPointerCapture(event.pointerId)
    )
      return;
    this.pick(event);
  };
  private up = (event: PointerEvent) => {
    if (this.brushing) {
      this.cancelPointer();
      return;
    }
    if (
      !this.pointerDown ||
      Math.hypot(
        event.clientX - this.pointerDown[0],
        event.clientY - this.pointerDown[1],
      ) > 5 ||
      this.mode !== "single"
    )
      return;
    this.cancelPointer();
    this.pick(event);
  };
  private pick(event: PointerEvent) {
    const rect = this.renderer.domElement.getBoundingClientRect();
    const ray = new THREE.Raycaster();
    ray.setFromCamera(
      new THREE.Vector2(
        ((event.clientX - rect.left) / rect.width) * 2 - 1,
        1 - ((event.clientY - rect.top) / rect.height) * 2,
      ),
      this.viewportCamera(rect.width, rect.height),
    );
    const hit = ray.intersectObject(this.edited)[0];
    if (!hit?.face) return;
    const ids = [hit.face.a, hit.face.b, hit.face.c];
    ids.sort(
      (a, b) =>
        this.at(a).distanceToSquared(hit.point) -
        this.at(b).distanceToSquared(hit.point),
    );
    if (this.brushing && ids[0] === this.lastPaintVertex) return;
    this.lastPaintVertex = ids[0];
    this.onPick(ids[0]);
  }
  private at(i: number) {
    return new THREE.Vector3().fromArray(this.editedPosition, 3 * i);
  }
  private updateNormals(geo: THREE.BufferGeometry) {
    geo.computeVertexNormals();
    const positions = geo.getAttribute("position");
    const normals = geo.getAttribute("normal");
    for (const [a, b] of this.model.uv_seam_pairs ?? []) {
      if (
        positions.getX(a) !== positions.getX(b) ||
        positions.getY(a) !== positions.getY(b) ||
        positions.getZ(a) !== positions.getZ(b)
      )
        continue;
      const x = normals.getX(a) + normals.getX(b);
      const y = normals.getY(a) + normals.getY(b);
      const z = normals.getZ(a) + normals.getZ(b);
      const length = Math.hypot(x, y, z);
      if (length <= 1e-8) continue;
      normals.setXYZ(a, x / length, y / length, z / length);
      normals.setXYZ(b, x / length, y / length, z / length);
    }
  }
  private resize() {
    const width = Math.max(1, this.host.clientWidth);
    const height = Math.max(1, this.host.clientHeight);
    // Compact HiDPI panels can display all their device pixels. Keep the
    // additional cost above 2x bounded on large displays.
    const ratio = Math.min(
      window.devicePixelRatio || 1,
      Math.max(2, Math.sqrt(8_300_000 / (width * height))),
    );
    if (this.renderer.getPixelRatio() !== ratio)
      this.renderer.setPixelRatio(ratio);
    const aspect = width / height,
      half = this.span / 2 / Math.min(Math.max(aspect, 0.01), 1);
    this.camera.left = -half * aspect;
    this.camera.right = half * aspect;
    this.camera.top = half;
    this.camera.bottom = -half;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(width, height);
    this.draw();
  }
  private viewportCamera(w: number, h: number, angle?: CameraName) {
    const camera = this.camera.clone(),
      aspect = w / h,
      half = this.span / 2;
    const height = half / Math.min(aspect, 1);
    camera.left = -height * aspect;
    camera.right = height * aspect;
    camera.top = height;
    camera.bottom = -height;
    if (angle) {
      const d = directions[angle];
      camera.position
        .copy(this.center)
        .add(new THREE.Vector3(...d).multiplyScalar(this.span * 2.5));
      camera.lookAt(this.center);
    }
    camera.updateProjectionMatrix();
    camera.updateMatrixWorld();
    return camera;
  }
  private tick = () => {
    if (!this.active) return;
    const time = performance.now();
    const elapsedSeconds = Math.min((time - this.lastFrameAt) / 1000, 0.08);
    this.lastFrameAt = time;
    if (this.viewTween) {
      const { start, from, to, target, nextTarget, initialZoom, nextZoom } =
          this.viewTween,
        t = Math.min(1, (performance.now() - start) / 290),
        s = t * t * (3 - 2 * t);
      const fromRadius = from.length(),
        toRadius = to.length();
      const rotation = new THREE.Quaternion().setFromUnitVectors(
        from.clone().normalize(),
        to.clone().normalize(),
      );
      const interpolated = new THREE.Quaternion().slerp(rotation, s);
      this.camera.position
        .copy(from)
        .normalize()
        .applyQuaternion(interpolated)
        .multiplyScalar(fromRadius + (toRadius - fromRadius) * s);
      this.controls.target.lerpVectors(target, nextTarget, s);
      this.camera.position.add(this.controls.target);
      if (initialZoom !== nextZoom) {
        this.camera.zoom = THREE.MathUtils.lerp(initialZoom, nextZoom, s);
        this.camera.updateProjectionMatrix();
      }
      if (t === 1) this.viewTween = undefined;
    }
    this.controls.update(elapsedSeconds);
    this.draw();
    this.fpsFrames++;
    if (time - this.fpsSince >= 1100) {
      this.onFps(Math.round((this.fpsFrames * 1000) / (time - this.fpsSince)));
      this.fpsSince = time;
      this.fpsFrames = 0;
    }
    this.frame = requestAnimationFrame(this.tick);
  };
  private renderPart(
    kind: "before" | "after" | "both",
    x: number,
    y: number,
    w: number,
    h: number,
    angle?: CameraName,
    clip?: [number, number],
  ) {
    const r = this.renderer;
    this.base.visible = kind !== "after";
    this.edited.visible = kind !== "before";
    this.guides.visible = kind === "after";
    const overlay = kind === "both";
    this.edited.material.opacity = overlay ? this.fraction : 1;
    this.edited.material.transparent = overlay;
    this.edited.material.polygonOffset = overlay;
    this.edited.material.polygonOffsetFactor = -1;
    this.edited.material.polygonOffsetUnits = -2;
    this.edited.material.depthTest = !overlay;
    this.edited.renderOrder = overlay ? 1 : 0;
    r.setViewport(x, y, w, h);
    r.setScissor(clip?.[0] ?? x, y, clip?.[1] ?? w, h);
    const fit = this.mode === "photo" && !angle ? this.sourceCamera : undefined;
    const camera = fit ? this.fittedCamera(w, h, fit) : this.viewportCamera(w, h, angle);
    if (this.photoViews) {
      if (fit) this.viewDirection.copy(camera.position).sub(this.center).normalize();
      else camera.getWorldDirection(this.viewDirection).negate();
      this.photoViews.aim(this.viewDirection, fit?.slot);
    }
    r.render(this.scene, camera);
  }
  private draw() {
    if (!this.active) return;
    const w = this.host.clientWidth,
      h = this.host.clientHeight;
    if (w < 1 || h < 1) return;
    this.renderer.setScissorTest(true);
    if (this.mode === "side") {
      const mid = Math.floor(w / 2);
      this.renderPart("before", 0, 0, mid, h);
      this.renderPart("after", mid, 0, w - mid, h);
    } else if (this.mode === "grid") {
      allCameras.forEach((a, i) => {
        const x = Math.floor(((i % 3) * w) / 3),
          right = Math.floor((((i % 3) + 1) * w) / 3),
          y = Math.floor(((1 - Math.floor(i / 3)) * h) / 2);
        this.renderPart("after", x, y, right - x, Math.floor(h / 2), a);
      });
    } else if (this.mode === "curtain") {
      const mid = Math.round(w * this.fraction);
      this.renderPart("before", 0, 0, w, h, undefined, [0, mid]);
      this.renderPart("after", 0, 0, w, h, undefined, [mid, w - mid]);
    } else if (this.mode === "photo" && this.photoOriginal)
      this.renderPart("before", 0, 0, w, h);
    else
      this.renderPart(this.mode === "overlay" ? "both" : "after", 0, 0, w, h);
    this.renderer.setScissorTest(false);
  }
  setSourceCamera(camera?: CameraFit, crop?: PhotoCrop, original = false) {
    this.sourceCamera = camera;
    this.sourceCrop = crop;
    this.photoOriginal = original;
    this.draw();
  }
  private fittedCamera(w: number, h: number, fit: CameraFit) {
    const camera = new THREE.PerspectiveCamera(),
      [left, top, iw, ih] = this.sourceCrop ?? [0, 0, ...fit.image_size],
      s = Math.min(w / iw, h / ih),
      f = fit.focal_px * s;
    const cx = (fit.center_px[0] - left) * s + (w - iw * s) / 2,
      cy = (fit.center_px[1] - top) * s + (h - ih * s) / 2,
      n = 0.1,
      far = this.span * 100;
    camera.projectionMatrix.makePerspective(
      (-cx * n) / f,
      ((w - cx) * n) / f,
      (cy * n) / f,
      (-(h - cy) * n) / f,
      n,
      far,
    );
    camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert();
    const [a, b, c] = fit.rotation,
      [tx, ty, tz] = fit.translation_mm;
    const inverse = new THREE.Matrix4().set(
      ...a,
      tx,
      -b[0],
      -b[1],
      -b[2],
      -ty,
      -c[0],
      -c[1],
      -c[2],
      -tz,
      0,
      0,
      0,
      1,
    );
    inverse
      .invert()
      .decompose(camera.position, camera.quaternion, camera.scale);
    camera.updateMatrixWorld();
    return camera;
  }
  setView(name: EditorView, focusNose = false) {
    this.setSpinning(false);
    const d = directions[name];
    if (!d) return;
    let nextTarget = this.center;
    const wideZoom =
      this.previousWideZoom ?? this.viewTween?.nextZoom ?? this.camera.zoom;
    let nextZoom = wideZoom;
    if (name === "nostrils") {
      this.previousWideZoom = wideZoom;
      nextTarget = this.at(this.model.landmarks.pronasale ?? 4);
      nextTarget.y -= 4;
      nextZoom = THREE.MathUtils.clamp(this.span / 78, 1.4, 5.5);
    } else if (focusNose) {
      this.previousWideZoom = wideZoom;
      // Both panels orbit the same rest-space target even when the edited tip moves.
      const marks = this.model.landmarks;
      const rest = (index: number) =>
        new THREE.Vector3(...this.model.vertices[index]);
      const root = rest(marks.nasion ?? 168),
        lip = rest(marks.upper_lip ?? 0);
      nextTarget = root
        .clone()
        .lerp(lip, 0.55)
        .lerp(rest(marks.pronasale ?? 4), 0.25);
      const span = Math.max(
        root.distanceTo(lip) * 1.55,
        rest(marks.alare_left ?? 327).distanceTo(
          rest(marks.alare_right ?? 98),
        ) * 2.1,
        1,
      );
      nextZoom = THREE.MathUtils.clamp(this.span / span, 1.3, 5.5);
    } else {
      this.previousWideZoom = undefined;
    }
    this.viewTween = {
      start: performance.now(),
      from: this.camera.position.clone().sub(this.controls.target),
      to: new THREE.Vector3(...d).multiplyScalar(this.span * 2.5),
      target: this.controls.target.clone(),
      nextTarget,
      initialZoom: this.camera.zoom,
      nextZoom,
    };
  }
  private interruptPreset() {
    // An orbit or wheel gesture can arrive during the return from a close-up.
    // Finish that framing while retaining the current orbit direction.
    const tween = this.viewTween;
    if (tween && this.previousWideZoom === undefined) {
      this.camera.position.sub(this.controls.target).add(tween.nextTarget);
      this.controls.target.copy(tween.nextTarget);
      this.camera.zoom = tween.nextZoom;
      this.camera.updateProjectionMatrix();
    }
    this.viewTween = undefined;
  }
  zoom(factor: number) {
    this.interruptPreset();
    this.camera.zoom = Math.max(0.35, Math.min(7, this.camera.zoom * factor));
    this.camera.updateProjectionMatrix();
  }
  setSpinning(enabled: boolean) {
    if (!enabled && this.controls.autoRotate) {
      const position = this.camera.position.clone();
      this.controls.autoRotate = false;
      this.controls.enableDamping = false;
      this.controls.update();
      this.camera.position.copy(position);
      this.controls.update();
      this.controls.enableDamping = true;
    }
    this.controls.autoRotate = enabled && this.controls.enabled;
  }
  private keydown = (event: KeyboardEvent) => {
    if (
      !this.controls.enabled ||
      event.ctrlKey ||
      event.metaKey ||
      event.altKey
    )
      return;
    if (["+", "=", "-"].includes(event.key)) {
      event.preventDefault();
      this.zoom(event.key === "-" ? 1 / 1.2 : 1.2);
      return;
    }
    const step = Math.PI / 12;
    const turns: Record<string, [number, number]> = {
      ArrowLeft: [-step, 0],
      ArrowRight: [step, 0],
      ArrowUp: [0, -step],
      ArrowDown: [0, step],
    };
    const turn = turns[event.key];
    if (!turn) return;
    event.preventDefault();
    this.interruptPreset();
    this.setSpinning(false);
    this.onFreeView();
    const offset = this.camera.position.clone().sub(this.controls.target);
    const angles = new THREE.Spherical().setFromVector3(offset);
    angles.theta += turn[0];
    angles.phi += turn[1];
    angles.makeSafe();
    this.camera.position
      .copy(this.controls.target)
      .add(offset.setFromSpherical(angles));
    this.controls.update();
  };
  fit() {
    this.previousWideZoom = undefined;
    this.viewTween = undefined;
    this.camera.zoom = 1;
    this.setView("front");
  }
  setMode(mode: Compare, fraction: number) {
    this.mode = mode;
    this.fraction = fraction;
    this.syncControls();
    this.draw();
  }
  update(position: Float32Array, surface: Surface, toolId?: string) {
    const moved = this.editedPosition !== position;
    this.editedPosition = position;
    this.toolId = toolId;
    const geo = this.edited.geometry;
    if (moved) {
      const attribute = geo.getAttribute("position") as THREE.BufferAttribute;
      attribute.copyArray(position);
      attribute.needsUpdate = true;
      this.updateNormals(geo);
      this.editedLining?.update(position);
      geo.computeBoundingSphere();
    }
    const distances =
      moved || surface === "heat"
        ? displacement(this.model.vertices, position)
        : [];
    if (moved) this.maxDistance = distances.reduce((a, b) => Math.max(a, b), 0);
    if (
      surface === "heat" ||
      surface === "anatomy" ||
      surface === "confidence"
    ) {
      const mask =
        surface === "anatomy"
          ? this.model.tools.find((t) => t.id === this.toolId)
          : undefined;
      const weights =
        mask?.weights ?? mask?.basis?.map((v) => Math.hypot(...v)) ?? [];
      const weightMax = weights.reduce((a, b) => Math.max(a, b), 0.00001);
      const color = new THREE.Color(),
        neutral = new THREE.Color("#718089"),
        cool = new THREE.Color("#32cfc0"),
        hot = new THREE.Color("#ffab52");
      let attribute = geo.getAttribute("color") as
        THREE.BufferAttribute | undefined;
      if (!attribute) {
        attribute = new THREE.BufferAttribute(
          new Float32Array(position.length),
          3,
        );
        attribute.setUsage(THREE.DynamicDrawUsage);
        geo.setAttribute("color", attribute);
      }
      for (let i = 0; i < this.model.vertices.length; i++) {
        const t =
          surface === "heat"
            ? distances[i] / Math.max(this.maxDistance, 0.001)
            : surface === "confidence"
              ? (this.model.confidence?.[i] ?? 0)
              : (weights[i] ?? 0) / weightMax;
        color.copy(neutral);
        if (surface === "heat" && t > 0.5) {
          color.copy(cool).lerp(hot, (t - 0.5) * 2);
        } else color.lerp(cool, Math.min(1, surface === "heat" ? t * 2 : t));
        attribute.setXYZ(i, color.r, color.g, color.b);
      }
      attribute.needsUpdate = true;
    }
    this.edited.material.map =
      surface === "texture" ? (this.atlas ?? null) : null;
    this.edited.material.wireframe = surface === "wire";
    this.edited.material.vertexColors =
      surface === "anatomy" || surface === "heat" || surface === "confidence";
    this.edited.material.color.set(surface === "wire" ? 0x64d8bd : 0xffffff);
    if (this.surface !== surface) this.edited.material.needsUpdate = true;
    this.surface = surface;
    if (moved) this.rebuildGuides();
    return this.maxDistance;
  }
  setBrushMode(enabled: boolean, preview: BrushStroke[]) {
    this.brushing = enabled;
    this.brushPreview = preview;
    this.syncControls();
    this.rebuildGuides();
  }
  private syncControls() {
    const fixed = this.mode === "photo" || this.mode === "grid";
    this.controls.enabled = !this.brushing && !fixed;
    if (!this.controls.enabled) this.controls.autoRotate = false;
    this.renderer.domElement.dataset.navigation = this.brushing
      ? "paint"
      : fixed
        ? "fixed"
        : "orbit";
  }
  setMarks(indices: number[], point?: number, samples: SurfacePoint[] = []) {
    this.measurement = indices;
    this.pointIndex = point;
    this.surfacePoints = samples;
    this.rebuildGuides();
  }
  private clearGuides() {
    this.guides.children.forEach((child) => {
      const drawable = child as THREE.Line;
      drawable.geometry.dispose();
      (drawable.material as THREE.Material).dispose();
    });
    this.guides.clear();
  }
  private rebuildGuides() {
    this.clearGuides();
    const indices = this.measurement.filter(
      (i) => Number.isInteger(i) && i >= 0 && i < this.model.vertices.length,
    );
    const points = indices.map((i) => this.at(i));
    for (const sample of this.surfacePoints) {
      const point = new THREE.Vector3();
      sample.vertices.forEach((vertex, i) => point.addScaledVector(this.at(vertex), sample.weights[i]));
      points.push(point);
    }
    if (points.length >= 2) {
      const geo = new THREE.BufferGeometry().setFromPoints(points);
      const line = new THREE.Line(
        geo,
        new THREE.LineBasicMaterial({ color: 0xffc369, depthTest: false }),
      );
      line.renderOrder = 3;
      this.guides.add(line);
    }
    if (this.brushPreview.length) {
      const last = this.brushPreview[this.brushPreview.length - 1];
      const radius = new THREE.Mesh(
        new THREE.SphereGeometry(last.mm, 12, 8),
        new THREE.MeshBasicMaterial({
          color: last.strength > 0 ? 0x73dfc7 : 0xfc9a7d,
          wireframe: true,
          transparent: true,
          opacity: 0.22,
          depthWrite: false,
        }),
      );
      radius.position.copy(this.at(last.vertex));
      this.guides.add(radius);
      for (const sign of [-1, 1]) {
        const points = this.brushPreview
          .filter((stroke) => Math.sign(stroke.strength) === sign)
          .map((stroke) => this.at(stroke.vertex));
        if (!points.length) continue;
        const markers = new THREE.Points(
          new THREE.BufferGeometry().setFromPoints(points),
          new THREE.PointsMaterial({
            color: sign > 0 ? 0x73dfc7 : 0xfc9a7d,
            size: 4,
            sizeAttenuation: false,
            depthTest: false,
          }),
        );
        markers.renderOrder = 4;
        this.guides.add(markers);
      }
    }
    if (this.pointIndex !== undefined && this.pointIndex >= 0 && this.pointIndex < this.model.vertices.length)
      points.push(this.at(this.pointIndex));
    points.forEach((point) => {
      const dot = new THREE.Mesh(
        new THREE.SphereGeometry(this.span * 0.006, 10, 8),
        new THREE.MeshBasicMaterial({ color: 0xffbb55, depthTest: false }),
      );
      dot.renderOrder = 4;
      dot.position.copy(point);
      this.guides.add(dot);
    });
  }
  async snapshot() {
    await this.photoViews?.ready;
    this.draw();
    return new Promise<Blob>((res, rej) =>
      this.renderer.domElement.toBlob((b) =>
        b ? res(b) : rej(Error("PNG üretilemedi.")),
      ),
    );
  }
  async board() {
    await this.photoViews?.ready;
    const width = 1600,
      cellW = width / 4,
      cellH = 360,
      bar = 38;
    const sheet = document.createElement("canvas");
    sheet.width = width;
    sheet.height = cellH * 3 + 64;
    const ctx = sheet.getContext("2d");
    if (!ctx) throw Error("Görsel pafta üretilemedi.");
    ctx.fillStyle = "#131b21";
    ctx.fillRect(0, 0, sheet.width, sheet.height);
    ctx.fillStyle = "#e9f0ed";
    ctx.font = "bold 23px sans-serif";
    ctx.fillText("RHINOVA AI   /   Altı açı karşılaştırması", 22, 40);
    const r = this.renderer,
      ratio = r.getPixelRatio(),
      zoom = this.camera.zoom;
    try {
      this.camera.zoom = 1;
      r.setPixelRatio(1);
      r.setSize(cellW, cellH - bar, false);
      r.setScissorTest(true);
      allCameras.forEach((a, i) => {
        ["before", "after"].forEach((kind, j) => {
          this.renderPart(
            kind as "before" | "after",
            0,
            0,
            cellW,
            cellH - bar,
            a,
          );
          const x = ((i % 2) * 2 + j) * cellW,
            y = Math.floor(i / 2) * cellH + 64;
          ctx.drawImage(r.domElement, x, y + bar, cellW, cellH - bar);
          ctx.fillStyle = j === 0 ? "#213139" : "#203b37";
          ctx.fillRect(x, y, cellW, bar);
          ctx.fillStyle = "#f0f4f4";
          ctx.font = "17px sans-serif";
          ctx.fillText(
            cameraNames[a] + "  ·  " + (j ? "Düzenlenmiş" : "Orijinal"),
            x + 14,
            y + 25,
          );
        });
      });
    } finally {
      this.camera.zoom = zoom;
      r.setPixelRatio(ratio);
      this.resize();
    }
    return new Promise<Blob>((res, rej) =>
      sheet.toBlob((b) => (b ? res(b) : rej(Error("Pafta kaydedilemedi.")))),
    );
  }
  destroy() {
    this.active = false;
    cancelAnimationFrame(this.frame);
    this.observer.disconnect();
    this.controls.dispose();
    this.clearGuides();
    this.renderer.domElement.removeEventListener("pointerdown", this.down);
    this.renderer.domElement.removeEventListener("pointerup", this.up);
    this.renderer.domElement.removeEventListener("pointermove", this.move);
    this.renderer.domElement.removeEventListener("keydown", this.keydown);
    this.renderer.domElement.removeEventListener(
      "pointercancel",
      this.cancelPointer,
    );
    for (const mesh of [this.base, this.edited]) {
      mesh.geometry.dispose();
      mesh.material.dispose();
    }
    this.atlas?.dispose();
    this.photoViews?.dispose();
    this.liningTexture?.dispose();
    this.renderer.dispose();
    this.renderer.domElement.remove();
  }
}
