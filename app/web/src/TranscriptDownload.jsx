import { useState } from "react";

import { downloadFile, errorMessage } from "./api.js";

export default function TranscriptDownload() {
  const jobId = new URLSearchParams(window.location.search).get("job_id");
  const validJobId = Boolean(jobId && /^[0-9a-f]{32}$/i.test(jobId));
  const [status, setStatus] = useState("Ready.");
  const [error, setError] = useState(
    validJobId ? "" : "No valid temporary job was selected.",
  );
  const [downloading, setDownloading] = useState(false);

  async function handleDownload() {
    if (!validJobId) return;
    setDownloading(true);
    setError("");
    setStatus("Preparing transcript download...");
    try {
      await downloadFile(
        `/api/v1/jobs/${encodeURIComponent(jobId)}/transcript.txt`,
        "meetscribe-transcript.txt",
      );
      setStatus("Transcript download started.");
    } catch (problem) {
      setStatus("Transcript download failed.");
      setError(errorMessage(problem));
    } finally {
      setDownloading(false);
    }
  }

  return (
    <div className="app-shell transcript-page">
      <header className="site-header">
        <a className="brand" href="/" aria-label="MeetScribe home">
          <span className="brand-mark" aria-hidden="true">M</span>
          <span>MeetScribe</span>
        </a>
        <span className="local-badge">
          <span className="local-dot" aria-hidden="true" />
          Local workspace
        </span>
      </header>

      <main className="transcript-card">
        <p className="eyebrow">OPTIONAL EXPORT</p>
        <h1>Transcript download</h1>
        <p className="lede">
          The transcript is not displayed on this page. Download it only when
          needed; speaker labels are anonymous and may be incorrect.
        </p>
        <div className="status-panel" data-state={error ? "error" : "ready"}>
          <span className="status-indicator" aria-hidden="true" />
          <p id="status" role="status" aria-live="polite">{status}</p>
        </div>
        {error && <p id="error" className="error-message" role="alert">{error}</p>}
        <div className="transcript-actions">
          <button
            id="download-transcript"
            className="button button-primary"
            type="button"
            disabled={!validJobId || downloading}
            onClick={handleDownload}
          >
            {downloading ? "Preparing download..." : "Download transcript TXT"}
          </button>
          <a className="button button-secondary" href="/">Return to MeetScribe</a>
        </div>
        <p className="subtle-copy">
          The transcript stays temporary and is not saved by this page.
        </p>
      </main>
    </div>
  );
}
