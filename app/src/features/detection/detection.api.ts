export const MAX_IMAGE_BYTES = 10 * 1024 * 1024;

export type Detection = {
  class: string;
  confidence: number;
  bbox: [number, number, number, number];
};

export type DetectionResult = {
  width: number;
  height: number;
  detections: Detection[];
};

export async function analyzeImage(file: File): Promise<DetectionResult> {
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
