export type V3 = [number, number, number];
export type PhotoCrop = [number, number, number, number];
export type CameraName =
  "front" | "right45" | "left45" | "right90" | "left90" | "bottom";
export const cameraNames: Record<CameraName, string> = {
  front: "Ön",
  right45: "Sağ çapraz",
  left45: "Sol çapraz",
  right90: "Sağ profil",
  left90: "Sol profil",
  bottom: "Alt",
};
export const cameraAngles: Record<CameraName, string> = {
  front: "0°",
  right45: "+45°",
  left45: "−45°",
  right90: "+90°",
  left90: "−90°",
  bottom: "Alt görünüm",
};
export const requiredSlots: CameraName[] = ["front", "right45", "left45"];
/** Without 45° shots, both 90° profiles stand in for them (head shape from the profiles). */
export const profileSlots: CameraName[] = ["front", "right90", "left90"];
export const allCameras = Object.keys(cameraNames) as CameraName[];
export type Params = Record<string, number>;
export type Sides = Record<string, "left" | "right" | "both">;
export interface CameraFit {
  observation_type?:
    "dense_landmarks" | "profile_silhouette" | "rear_silhouette";
  slot: string;
  image_size: [number, number];
  center_px: [number, number];
  focal_px: number;
  rotation: V3[];
  translation_mm: V3;
}
export interface PhotoView {
  slot?: string;
  url: string;
  direction: V3;
}
export interface Tool {
  bilateral?: boolean;
  side_weights?: number[];
  id: string;
  label: string;
  unit: string;
  min: number;
  max: number;
  step: number;
  view: CameraName;
  basis?: V3[];
  weights?: number[];
  pivot?: V3;
  pivot_index?: number;
  axis?: V3;
  /** v8 hump: field applied per |value| (the lobule lowers for either slider direction). */
  abs_basis?: V3[];
  /** v9 hump: below `knee` the basis stops and knee_basis carries on (ski-slope). */
  knee?: number;
  knee_basis?: V3[];
  /** v10 tip rotation: radians per slider mm (above / below zero). */
  angle_per_unit?: number;
  angle_per_unit_low?: number;
  /** v10 tip rotation: keep only the turn's component along this axis (vertical). */
  lift_axis?: V3;
  /** v10 tip rotation: soft hump added below zero, per (-value)^drop_power. */
  drop_basis?: V3[];
  drop_power?: number;
}
export interface Source {
  slot: string;
  url: string;
  landmarks?: number[][];
  valid?: boolean;
  issues?: string[];
  warnings?: string[];
  metrics?: { faceWidthPx?: number; faceTextureWidthPx?: number };
  yaw?: number;
}
export interface BrushStroke {
  vertex: number;
  mm: number;
  strength: number;
}
export type Brushes = Record<string, BrushStroke[]>;
export interface NostrilFootprint {
  center_uv: [number, number];
  footprint_axes: [[number, number], [number, number]];
  radii_reference_texels: [number, number];
  modeling_axis: V3;
}
export interface Model {
  manual_mask?: boolean;
  geometry_guard?: boolean;
  brushes?: Brushes;
  confidence?: number[];
  radii?: Params;
  ridge?: number[];
  photo_points?: { slot: string; vertex: number; x: number; y: number }[];
  id: string;
  vertices: V3[];
  faces: V3[];
  uv: [number, number][];
  uv_seam_pairs?: [number, number][];
  texture_url: string;
  tools: Tool[];
  landmarks: Record<string, number>;
  default_landmarks?: Record<string, number>;
  sources: Source[];
  meta: {
    engine: string;
    seconds: number;
    calibration: { label: string };
    cameras?: CameraFit[];
    profile_fit?: { excluded: { slot: string; reason: string }[] };
    geometry_counts?: { face_vertices: number };
    selected_video_frames?: unknown[];
    texture_size: number;
    skin_cleanup?: boolean;
    deformation_version?: number;
    photo_light?: V3;
    photo_texture_version?: number;
    photometry?: { views: { source: string; rgb_gain_stops: number[]; image_gradient_stops: number[] }[] };
    basal_texture?: { vestibule_source?: Record<string, string> };
    lining_mask_url?: string;
    nostrils?: Record<string, NostrilFootprint>;
    capture_fit?: { version: number; tip?: { status: string } };
    capture_update_available?: boolean;
    photo_views?: PhotoView[];
    photo_view_coverage?: string;
    tool_parent?: string;
    timings: Record<string, number>;
    [key: string]: unknown;
  };
}
export interface Session {
  id: string;
  name: string;
  model_id?: string | null;
  skin_cleanup?: boolean;
  sources?: Source[];
}
export interface Job {
  id: string;
  status: "queued" | "running" | "complete" | "failed" | "cancelled";
  progress: number;
  stage: string;
  logs: string[];
  model_id?: string;
  error?: string;
}
export type Compare =
  "single" | "side" | "curtain" | "overlay" | "grid" | "photo";
export type Surface = "texture" | "wire" | "heat" | "anatomy" | "confidence";
export type SurfacePoint = { vertices: V3; weights: V3 };
export type Measures = {
  before: Params;
  after: Params;
  definitions: {
    key: string;
    label: string;
    unit: string;
    vertices: number[];
    samples?: SurfacePoint[];
    view?: CameraName;
  }[];
};
export const sourceName = (slot: string) =>
  cameraNames[slot as CameraName] ??
  (slot === "video"
    ? "Dönüş videosu"
    : slot === "back"
      ? "Arka saç"
      : slot.startsWith("extra")
        ? "Ek açı " + slot.slice(5)
        : slot);

export const faceWidthPixels = (metrics?: Source["metrics"]) =>
  metrics?.faceTextureWidthPx ?? metrics?.faceWidthPx;
