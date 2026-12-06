export type Timing = {
  firstUploadAt: number;
  modelRequestedAt?: number;
  firstTextureAt?: number;
  browserMs?: number;
  totalMs?: number;
};
export function readTiming(id: string): Timing | undefined {
  try {
    const value = localStorage.getItem("rhinova:timing:" + id);
    return value ? JSON.parse(value) : undefined;
  } catch {
    return;
  }
}
export function recordTiming(id: string, data: Partial<Timing>) {
  try {
    localStorage.setItem(
      "rhinova:timing:" + id,
      JSON.stringify({ ...readTiming(id), ...data }),
    );
  } catch {}
}
