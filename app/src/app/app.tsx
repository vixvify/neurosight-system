import { ScanLine } from "lucide-react";
import { DetectionWorkspace } from "../features/detection/detection-workspace";

export function App() {
  return (
    <>
      <header className="site-header">
        <div className="frame brand">
          <span className="brand-mark"><ScanLine size={20} aria-hidden="true" /></span>
          NeuroSight
        </div>
      </header>
      <main className="frame">
        <div className="intro">
          <h1>Brain MRI detection</h1>
          <p>Upload an MRI slice to highlight regions the model flags.</p>
        </div>
        <DetectionWorkspace />
        <footer>For research and education only. Do not use for medical diagnosis.</footer>
      </main>
    </>
  );
}
