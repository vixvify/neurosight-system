import { ScanLine } from "lucide-react";
import { DetectionWorkspace } from "../features/detection/detection-workspace";

export function App() {
  return (
    <>
      <header className="site-header">
        <div className="frame brand">
          <span className="brand-mark"><ScanLine size={18} strokeWidth={1.65} aria-hidden="true" /></span>
          NeuroSight
        </div>
      </header>
      <main className="frame">
        <DetectionWorkspace />
        <footer>For research and education only. Do not use for medical diagnosis.</footer>
      </main>
    </>
  );
}
