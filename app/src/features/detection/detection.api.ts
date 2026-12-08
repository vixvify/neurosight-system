export const MAX_IMAGE_BYTES = 10 * 1024 * 1024;

export type SegmentationResult = {
  width: number;
  height: number;
  mask_png: string | null;
  coverage: number;
  threshold: number;
};

export async function analyzeImage(file: File): Promise<SegmentationResult> {
  let response: Response;
  try {
    response = await fetch("/api/detect", { method: "POST", body: file });
  } catch {
    throw new Error("Cannot reach the Python service. Check that it is running.");
  }
  const data = await response.json().catch(() => null);
  if (!response.ok || !data) {
    throw new Error(data?.detail || "Cannot analyze the image. Check that the Python service is running.");
  }
  return data;
}
