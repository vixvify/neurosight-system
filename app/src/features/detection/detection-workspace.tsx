import { LoaderCircle, ScanLine, Upload } from "lucide-react";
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

  async function analyze() {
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

  return (
    <>
      <div className="workspace-heading">
        <h1>Brain MRI detection</h1>
        <button className="primary" disabled={!file || busy} onClick={analyze}>
          {busy ? <LoaderCircle className="spinner" size={16} aria-hidden="true" /> : <ScanLine size={16} aria-hidden="true" />}
          {busy ? "Analyzing…" : "Analyze image"}
        </button>
      </div>
      <div className="workspace">
        <section className="scan" aria-labelledby="scan-title">
          <div className="panel-heading">
            <h2 id="scan-title">MRI image</h2>
            {file && (
              <div className="file-controls">
                <span className="filename" title={file.name}>{file.name}</span>
                <button className="secondary" disabled={busy} onClick={() => input.current?.click()}>
                  Replace image
                </button>
              </div>
            )}
          </div>
          <input
            hidden ref={input} type="file" aria-label="Choose MRI image"
            accept="image/jpeg,image/png,.jpg,.jpeg,.png" disabled={busy}
            onChange={(event) => {
              chooseFiles(event.currentTarget.files);
              event.currentTarget.value = "";
            }}
          />
          <div
            className={`viewer ${dragging ? "dragging" : ""}`}
            onDragEnter={(event) => {
              event.preventDefault();
              if (++dragDepth.current === 1 && !busy) setDragging(true);
            }}
            onDragOver={(event) => event.preventDefault()}
            onDragLeave={() => {
              if (--dragDepth.current <= 0) {
                dragDepth.current = 0;
                setDragging(false);
              }
            }}
            onDrop={(event) => {
              event.preventDefault();
              dragDepth.current = 0;
              setDragging(false);
              chooseFiles(event.dataTransfer.files);
            }}
          >
            {preview ? (
              <div className="image-layer">
                <img key={preview} src={preview} alt="Uploaded MRI slice" />
                {result?.detections.map(({ bbox: [x1, y1, x2, y2] }, index) => (
                  <div
                    key={index} aria-hidden="true"
                    className={`box ${selected === index ? "selected" : ""}`}
                    style={{
                      left: `${100 * x1 / result.width}%`,
                      top: `${100 * y1 / result.height}%`,
                      width: `${100 * (x2 - x1) / result.width}%`,
                      height: `${100 * (y2 - y1) / result.height}%`,
                    }}
                  ><span>{index + 1}</span></div>
                ))}
              </div>
            ) : (
              <div className="drop-content">
                <p>Drop an MRI image here</p>
                <span>JPG or PNG · Up to 10 MB</span>
                <button className="primary" onClick={() => input.current?.click()}>
                  <Upload size={16} aria-hidden="true" /> Choose image
                </button>
              </div>
            )}
          </div>
          {error && <p role="alert" className="error">{error}</p>}
        </section>
        <section className="results" aria-labelledby="results-title">
          <div className="panel-heading">
            <h2 id="results-title">Results</h2>
            {result && <span className="count">{result.detections.length}</span>}
          </div>
          <div className="result-content" aria-live="polite">
            {result?.detections.length ? (
              <>
                <div className="result-labels" aria-hidden="true">
                  <span>Region</span>
                  <span>Confidence</span>
                </div>
                <ul className="detection-list">
                  {result.detections.map((item, index) => (
                    <li key={index}>
                      <button aria-pressed={selected === index} onClick={() => setSelected(index)}>
                        <span className="region-number">{index + 1}</span>
                        <span className="region-name">{item.class}</span>
                        <strong aria-label={`${Math.round(item.confidence * 100)}% model confidence`}>
                          {Math.round(item.confidence * 100)}%
                        </strong>
                      </button>
                    </li>
                  ))}
                </ul>
              </>
            ) : (
              <div className="result-empty">
                {result ? (
                  <>
                    <p>No regions flagged</p>
                    <span>No detection passed the model’s confidence threshold.</span>
                  </>
                ) : (
                  <span>{busy ? "Analyzing the MRI slice…" : "Analyze an MRI image to see results."}</span>
                )}
              </div>
            )}
          </div>
        </section>
      </div>
    </>
  );
}
