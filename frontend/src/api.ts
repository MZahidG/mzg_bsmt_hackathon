export async function request<T>(
  path: string,
  options?: RequestInit,
): Promise<T> {
  let response: Response;
  try {
    response = await fetch("/api" + path, options);
  } catch {
    throw new Error(
      "Yerel sunucuya bağlanılamadı. RHINOVA servisinin çalıştığını kontrol edin.",
    );
  }
  if (!response.ok) {
    const body = await response.text();
    let message = body || response.statusText;
    try {
      const parsed = JSON.parse(body);
      message =
        typeof parsed.detail === "string"
          ? parsed.detail
          : parsed.detail?.message ||
            parsed.message ||
            JSON.stringify(parsed.detail ?? parsed);
    } catch {
      /* Plain server error */
    }
    throw new Error(message);
  }
  if (response.status === 204) return undefined as T;
  return response.json() as Promise<T>;
}
export const jsonPost = (data: unknown): RequestInit => ({
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(data),
});
export function downloadBlob(blob: Blob, filename: string) {
  const url = URL.createObjectURL(blob),
    link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.click();
  window.setTimeout(() => URL.revokeObjectURL(url), 2000);
}
export async function exportFile(
  modelId: string,
  format: string,
  parameters: Record<string, number>,
  scenario: string,
  sides: Record<string, string> = {},
) {
  const response = await fetch(
    "/api/models/" + modelId + "/export",
    jsonPost({ format, parameters, scenario, sides }),
  );
  if (!response.ok) {
    const msg = await response.text();
    throw new Error(msg);
  }
  const ext =
    ({ original_glb: "glb", obj: "zip" } as Record<string, string>)[format] ??
    format;
  downloadBlob(
    await response.blob(),
    "RHINOVA-" + modelId.slice(0, 8) + "-" + format + "." + ext,
  );
}
