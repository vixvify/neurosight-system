import { ScanLine } from "lucide-react";
import { DetectionWorkspace } from "../features/detection/detection-workspace";

export function App() {
  return (
    <>
      <header className="site-header">
        <div className="frame brand">
          <ScanLine size={21} strokeWidth={1.65} aria-hidden="true" />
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
