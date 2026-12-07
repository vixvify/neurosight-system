import {
  Crosshair, ImagePlus, LoaderCircle, ScanLine,
} from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { analyzeImage, MAX_IMAGE_BYTES } from "./detection.api";
import type { DetectionResult } from "./detection.api";

export function DetectionWorkspace() {
  const input = useRef<HTMLInputElement>(null);
  const dragDepth = useRef(0);
  const [file, setFile] = useState<File>();
  const [preview, setPreview] = useState("");
  const [result, setResult] = useState<DetectionResult>();
  const [selected, setSelected] = useState(0);
  const [busy, setBusy] = useState(false);
  const [dragging, setDragging] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    if (!file) return;
    const url = URL.createObjectURL(file);
    setPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  function chooseFiles(files: FileList | null) {
    if (!files?.length || busy) return;
    const next = files[0];
    if (files.length > 1 || !(/\.(jpe?g|png)$/i.test(next.name) || /^(image\/jpeg|image\/png)$/.test(next.type))) {
      setError("Choose a single JPG or PNG image.");
      return;
    }
    if (next.size === 0 || next.size > MAX_IMAGE_BYTES) {
      setError("Choose a non-empty image up to 10 MB.");
      return;
    }
    setFile(next);
    setResult(undefined);
    setSelected(0);
    setError("");
  }

  async function scan() {
    if (!file || busy) return;
    setError("");
    setResult(undefined);
    setSelected(0);
    setBusy(true);
    try {
      setResult(await analyzeImage(file));
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Could not analyze the image.");
    } finally {
      setBusy(false);
    }
  }

  const status = busy ? "Scanning" : result ? "Scan complete" : file ? "Ready to scan" : "Awaiting image";

  return (
    <>
      <div className="workspace-heading">
        <h1>Brain MRI analysis</h1>
        <p>Scan a single image for suspected tumor regions.</p>
      </div>
      <div
        className={`workspace ${dragging ? "is-dragging" : ""}`}
        onDragEnter={(event) => {
          if (!event.dataTransfer.types.includes("Files")) return;
          event.preventDefault();
          if (++dragDepth.current === 1 && !busy) setDragging(true);
        }}
        onDragOver={(event) => {
          if (event.dataTransfer.types.includes("Files")) {
            event.preventDefault();
            event.dataTransfer.dropEffect = busy ? "none" : "copy";
          }
        }}
        onDragLeave={() => {
          dragDepth.current = Math.max(0, dragDepth.current - 1);
          if (!dragDepth.current) setDragging(false);
        }}
        onDrop={(event) => {
          if (!event.dataTransfer.files.length && !event.dataTransfer.types.includes("Files")) return;
          event.preventDefault();
          dragDepth.current = 0;
          setDragging(false);
          chooseFiles(event.dataTransfer.files);
        }}
      >
        <section className={`scanner ${busy ? "is-scanning" : ""}`} aria-labelledby="viewer-title">
          <div className="scanner-header">
            <h2 id="viewer-title"><ScanLine size={17} aria-hidden="true" /> Image viewer</h2>
            <span className="scan-status" role="status"><i aria-hidden="true" />{status}</span>
          </div>
          <div className={`viewer ${preview ? "has-upload" : ""}`}>
            {preview ? (
              <div className="image-layer" key={preview}>
                <img className="mri-image" src={preview} alt="Uploaded MRI slice" />
                {busy && <div className="scan-sweep" aria-hidden="true" />}
                {!busy && result && <div className="scan-flash" aria-hidden="true" />}
                {result?.detections.map(({ bbox: [x1, y1, x2, y2] }, index) => (
                  <div
                    key={index}
                    aria-hidden="true"
                    className={`box ${selected === index ? "is-selected" : ""}`}
                    style={{
                      left: `${100 * x1 / result.width}%`,
                      top: `${100 * y1 / result.height}%`,
                      width: `${100 * (x2 - x1) / result.width}%`,
                      height: `${100 * (y2 - y1) / result.height}%`,
                      animationDelay: `${Math.min(index, 6) * 45}ms`,
                    }}
                  ><span>{index + 1}</span></div>
                ))}
              </div>
            ) : (
              <div className="reference-stage" aria-hidden="true">
                <div className="reference-crosshair" />
                <div className="reference-scan" />
                <div className="reference-frame"><i /><i /><i /><i /></div>
              </div>
            )}
          </div>
          <div className="scanner-footer">
            <span className="image-name" title={file?.name}>{file?.name ?? "Illustrative MRI"}</span>
            {result && <span className="image-dimensions">{result.width} × {result.height} px</span>}
            {busy && <span className="scan-progress" aria-hidden="true" />}
          </div>
        </section>

        <aside className="scan-sidebar" aria-label="Scan controls and findings">
          <section className="side-panel" aria-labelledby="input-title">
            <h2 id="input-title">Image input</h2>
            <input
              hidden ref={input} type="file" aria-label="Choose MRI image"
              accept="image/jpeg,image/png,.jpg,.jpeg,.png" disabled={busy}
              onChange={(event) => {
                chooseFiles(event.currentTarget.files);
                event.currentTarget.value = "";
              }}
            />
            <button className="file-picker" type="button" disabled={busy} onClick={() => input.current?.click()}>
              <ImagePlus size={22} strokeWidth={1.6} aria-hidden="true" />
              <span>
                <strong>{file ? "Replace image" : "Choose MRI image"}</strong>
                <small>{file ? "JPG or PNG · Up to 10 MB" : "Or drop a JPG or PNG · Up to 10 MB"}</small>
              </span>
            </button>
            <button className="scan-button" type="button" disabled={!file || busy} onClick={scan}>
              {busy ? <LoaderCircle className="spinner" size={17} aria-hidden="true" /> : <ScanLine size={17} aria-hidden="true" />}
              {busy ? "Scanning…" : "Start scan"}
            </button>
            {error && <p role="alert" className="scan-error">{error}</p>}
          </section>
          <section className="side-panel findings" aria-labelledby="findings-title">
            <div className="findings-heading">
              <h2 id="findings-title">Findings</h2>
              {result && <span>{result.detections.length} {result.detections.length === 1 ? "region" : "regions"}</span>}
            </div>
            {result?.detections.length ? (
              <ul className="detection-list">
                {result.detections.map((item, index) => {
                  const confidence = Math.round(item.confidence * 100);
                  return (
                    <li key={index} style={{ animationDelay: `${Math.min(index, 6) * 45}ms` }}>
                      <button aria-pressed={selected === index} onClick={() => setSelected(index)}>
                        <span className="region-number">{index + 1}</span>
                        <span className="region-info">
                          <span className="region-label">{item.class}</span>
                          <span className="confidence-track" aria-hidden="true">
                            <span style={{ width: `${confidence}%` }} />
                          </span>
                        </span>
                        <strong aria-label={`${confidence}% model confidence`}>{confidence}%</strong>
                      </button>
                    </li>
                  );
                })}
              </ul>
            ) : (
              <div className="findings-empty">
                <Crosshair size={23} strokeWidth={1.45} aria-hidden="true" />
                {result ? (
                  <div>
                    <p>No regions flagged</p>
                    <span>No detection passed the confidence threshold.</span>
                  </div>
                ) : (
                  <p>{busy ? "Looking for suspected regions…" : "Findings will appear here after a scan."}</p>
                )}
              </div>
            )}
          </section>
        </aside>
      </div>
    </>
  );
}
