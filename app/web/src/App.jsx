import { useEffect, useRef, useState } from "react";

import MinutesEditor from "./MinutesEditor.jsx";
import { downloadFile, errorMessage, request } from "./api.js";

function isValidMinutes(minutes) {
  return Boolean(
    minutes &&
      typeof minutes.summary === "string" &&
      Array.isArray(minutes.topics) &&
      Array.isArray(minutes.decisions) &&
      Array.isArray(minutes.action_items),
  );
}

function cloneMinutes(minutes) {
  return JSON.parse(JSON.stringify(minutes));
}

export default function App() {
  const [language, setLanguage] = useState("en");
  const [selectedFile, setSelectedFile] = useState(null);
  const [uploading, setUploading] = useState(false);
  const [activeJob, setActiveJob] = useState(null);
  const [latestJobId, setLatestJobId] = useState(null);
  const [transcriptReady, setTranscriptReady] = useState(false);
  const [minutesSnapshot, setMinutesSnapshot] = useState(null);
  const [draft, setDraft] = useState(null);
  const [dirty, setDirty] = useState(false);
  const [saving, setSaving] = useState(false);
  const [reviewing, setReviewing] = useState(false);
  const [cancellationPending, setCancellationPending] = useState(false);
  const [retryVisible, setRetryVisible] = useState(false);
  const [status, setStatus] = useState("Ready.");
  const [error, setError] = useState("");
  const [transcriptError, setTranscriptError] = useState("");
  const activeJobRef = useRef(null);
  const pollTimerRef = useRef(null);
  const pollRef = useRef(null);
  const pollingErrorRef = useRef(false);

  function updateActiveJob(next) {
    activeJobRef.current = next;
    setActiveJob(next);
    window.clearTimeout(pollTimerRef.current);
    pollTimerRef.current = null;
  }

  function schedulePoll(jobId, stage) {
    window.clearTimeout(pollTimerRef.current);
    pollTimerRef.current = window.setTimeout(() => {
      if (pollRef.current) void pollRef.current(jobId, stage);
    }, 1000);
  }

  useEffect(() => () => window.clearTimeout(pollTimerRef.current), []);

  function clearError() {
    setError("");
  }

  function finishJob() {
    updateActiveJob(null);
    setCancellationPending(false);
  }

  function showMinutes(snapshot) {
    if (!isValidMinutes(snapshot?.minutes)) {
      finishJob();
      setStatus("Summary generation failed.");
      setError("The server returned invalid draft minutes.");
      setRetryVisible(true);
      return false;
    }

    setLatestJobId(snapshot.job_id);
    setMinutesSnapshot(snapshot);
    setDraft(cloneMinutes(snapshot.minutes));
    setDirty(false);
    setRetryVisible(false);
    finishJob();

    if (snapshot.regeneration_error) {
      setError(
        `Regeneration failed; the previous draft was retained. ${snapshot.regeneration_error.message}`,
      );
      setStatus("Summary regeneration failed.");
    } else {
      clearError();
      setStatus(
        snapshot.regeneration_cancelled
          ? "Regeneration cancelled; the previous draft was retained."
          : snapshot.stale
            ? "The source transcript changed. Regenerate the summary before review."
            : "Draft summary ready. Review and edit it before sharing.",
      );
    }
    return true;
  }

  function applyMinutesSnapshot(snapshot, jobId) {
    if (activeJobRef.current?.id !== jobId) return;
    if (snapshot?.regenerating) {
      setStatus(
        snapshot.regeneration_cancelling || cancellationPending
          ? "Cancelling summary regeneration..."
          : "Regenerating draft minutes...",
      );
    } else if (snapshot?.state === "succeeded") {
      showMinutes(snapshot);
    } else if (snapshot?.state === "failed") {
      finishJob();
      setStatus("Summary generation failed.");
      setError(snapshot.error?.message || "The minutes job failed.");
      setRetryVisible(true);
    } else if (snapshot?.state === "cancelled") {
      finishJob();
      setStatus("Summary generation cancelled.");
      setRetryVisible(true);
    } else if (snapshot?.state === "cancelling" || cancellationPending) {
      setStatus("Cancelling summary generation...");
    } else if (snapshot?.state === "running") {
      setStatus("Generating draft minutes...");
    } else {
      finishJob();
      setError("The server returned an unknown minutes job state.");
    }
  }

  async function beginMinutes(jobId) {
    if (activeJobRef.current?.id !== jobId) return;
    updateActiveJob({ id: jobId, stage: "minutes" });
    setStatus("Generating draft minutes...");
    try {
      const { response, body } = await request(
        `/api/v1/jobs/${encodeURIComponent(jobId)}/minutes`,
        { method: "POST" },
      );
      if (!response.ok) {
        throw new Error(body.detail || `Minutes request failed (${response.status}).`);
      }
      applyMinutesSnapshot(body, jobId);
      if (activeJobRef.current?.id === jobId && activeJobRef.current.stage === "minutes") {
        schedulePoll(jobId, "minutes");
      }
    } catch (problem) {
      if (activeJobRef.current?.id === jobId) {
        finishJob();
        setStatus("Summary generation could not start.");
        setError(errorMessage(problem));
        setRetryVisible(true);
      }
    }
  }

  async function applyTranscriptionSnapshot(snapshot, jobId) {
    if (activeJobRef.current?.id !== jobId) return;
    if (snapshot.state === "succeeded") {
      setLatestJobId(jobId);
      setTranscriptReady(true);
      updateActiveJob({ id: jobId, stage: "minutes" });
      await beginMinutes(jobId);
    } else if (snapshot.state === "failed") {
      finishJob();
      setStatus("Transcription failed.");
      setError(snapshot.error?.message || "The transcription job failed.");
    } else if (snapshot.state === "cancelled") {
      finishJob();
      setStatus("Transcription cancelled.");
    } else if (snapshot.state === "cancelling" || cancellationPending) {
      setStatus("Cancelling transcription...");
    } else if (snapshot.state === "running") {
      setStatus("Transcribing and analyzing speakers...");
    } else {
      finishJob();
      setError("The server returned an unknown transcription state.");
    }
  }

  async function poll(jobId, stage) {
    const currentJob = activeJobRef.current;
    if (currentJob?.id !== jobId || currentJob.stage !== stage) return;
    try {
      const endpoint =
        stage === "minutes"
          ? `/api/v1/jobs/${encodeURIComponent(jobId)}/minutes`
          : `/api/v1/jobs/${encodeURIComponent(jobId)}`;
      const { response, body } = await request(endpoint);
      if (
        activeJobRef.current?.id !== jobId ||
        activeJobRef.current.stage !== stage
      ) {
        return;
      }
      if (!response.ok) {
        if (response.status === 404) {
          finishJob();
          setError(body.detail || "The job is no longer available.");
          setRetryVisible(false);
          return;
        }
        throw new Error(body.detail || `Status request failed (${response.status}).`);
      }
      if (pollingErrorRef.current) {
        pollingErrorRef.current = false;
        clearError();
      }
      if (stage === "minutes") {
        applyMinutesSnapshot(body, jobId);
      } else {
        await applyTranscriptionSnapshot(body, jobId);
      }
    } catch (problem) {
      if (
        activeJobRef.current?.id === jobId &&
        activeJobRef.current.stage === stage
      ) {
        pollingErrorRef.current = true;
        setError(`Could not check the job: ${errorMessage(problem)}. Retrying...`);
      }
    }

    if (
      activeJobRef.current?.id === jobId &&
      activeJobRef.current.stage === stage
    ) {
      schedulePoll(jobId, stage);
    }
  }
  pollRef.current = poll;

  async function startMinutes(jobId) {
    setRetryVisible(false);
    setCancellationPending(false);
    pollingErrorRef.current = false;
    clearError();
    updateActiveJob({ id: jobId, stage: "minutes" });
    setStatus("Generating draft minutes...");
    await beginMinutes(jobId);
  }

  async function handleUpload(event) {
    event.preventDefault();
    if (activeJobRef.current || uploading || !selectedFile) return;
    setUploading(true);
    pollingErrorRef.current = false;
    setRetryVisible(false);
    clearError();
    setStatus("Uploading and validating recording...");
    let replacement = null;

    try {
      while (true) {
        const data = new FormData();
        data.append("file", selectedFile);
        data.append("language", language);
        if (replacement) data.append("replace_oldest_job_id", replacement);
        const { response, body } = await request("/api/v1/jobs", {
          method: "POST",
          body: data,
        });
        if (response.status === 409 && body.oldest_job_id) {
          if (!window.confirm("The result limit is full. Replace the oldest result?")) {
            setStatus("Upload cancelled; the oldest result was kept.");
            return;
          }
          replacement = body.oldest_job_id;
          continue;
        }
        if (!response.ok) {
          throw new Error(body.detail || `Upload failed (${response.status}).`);
        }

        const jobId = body.job_id;
        setLatestJobId(jobId);
        setTranscriptReady(false);
        setMinutesSnapshot(null);
        setDraft(null);
        setDirty(false);
        setTranscriptError("");
        setCancellationPending(false);
        updateActiveJob({ id: jobId, stage: "transcription" });
        setStatus("Transcribing and analyzing speakers...");
        schedulePoll(jobId, "transcription");
        return;
      }
    } catch (problem) {
      setStatus("Upload failed.");
      setError(errorMessage(problem));
    } finally {
      setUploading(false);
    }
  }

  async function handleCancel() {
    const job = activeJobRef.current;
    if (!job || cancellationPending) return;
    setCancellationPending(true);
    pollingErrorRef.current = false;
    clearError();
    setStatus(
      job.stage === "minutes"
        ? "Cancelling summary generation..."
        : "Cancelling transcription...",
    );
    const endpoint =
      job.stage === "minutes"
        ? `/api/v1/jobs/${encodeURIComponent(job.id)}/minutes/cancel`
        : `/api/v1/jobs/${encodeURIComponent(job.id)}/cancel`;
    try {
      const { response, body } = await request(endpoint, { method: "POST" });
      if (activeJobRef.current?.id !== job.id) return;
      if (response.status === 409) {
        setCancellationPending(false);
        return;
      }
      if (!response.ok) {
        throw new Error(body.detail || `Cancellation failed (${response.status}).`);
      }
      if (job.stage === "minutes") {
        applyMinutesSnapshot(body, job.id);
      } else {
        await applyTranscriptionSnapshot(body, job.id);
      }
    } catch (problem) {
      if (activeJobRef.current?.id === job.id) {
        setCancellationPending(false);
        pollingErrorRef.current = false;
        setError(`Could not cancel the job: ${errorMessage(problem)}`);
      }
    }
  }

  async function handleSave() {
    if (!latestJobId || !draft || !minutesSnapshot || !dirty) return;
    setSaving(true);
    try {
      const { response, body } = await request(
        `/api/v1/jobs/${encodeURIComponent(latestJobId)}/minutes`,
        {
          method: "PATCH",
          headers: { "content-type": "application/json" },
          body: JSON.stringify({
            expected_revision: minutesSnapshot.minutes_revision,
            minutes: {
              ...draft,
              action_items: draft.action_items.map((item) => ({
                ...item,
                owner_name: item.owner_name?.trim() || null,
                deadline_text: item.deadline_text?.trim() || null,
              })),
            },
          }),
        },
      );
      if (!response.ok) {
        throw new Error(body.detail || `Saving edits failed (${response.status}).`);
      }
      if (showMinutes(body)) setStatus("Summary edits saved.");
    } catch (problem) {
      setError(errorMessage(problem));
    } finally {
      setSaving(false);
    }
  }

  async function handleReview() {
    if (!latestJobId || !minutesSnapshot || dirty) return;
    setReviewing(true);
    try {
      const { response, body } = await request(
        `/api/v1/jobs/${encodeURIComponent(latestJobId)}/minutes/review`,
        {
          method: "POST",
          headers: { "content-type": "application/json" },
          body: JSON.stringify({
            expected_revision: minutesSnapshot.minutes_revision,
          }),
        },
      );
      if (!response.ok) {
        throw new Error(body.detail || `Review update failed (${response.status}).`);
      }
      if (showMinutes(body)) {
        setStatus("Current summary revision marked as reviewed.");
      }
    } catch (problem) {
      setError(errorMessage(problem));
    } finally {
      setReviewing(false);
    }
  }

  async function handleDownload(url, filename, reportError = setError) {
    try {
      await downloadFile(url, filename);
    } catch (problem) {
      reportError(errorMessage(problem));
    }
  }

  async function handleRegenerate() {
    if (!latestJobId || !minutesSnapshot || activeJobRef.current) return;
    if (
      !window.confirm(
        "Regeneration will replace the saved summary and any unsaved edits if it succeeds. Continue?",
      )
    ) {
      return;
    }

    const jobId = latestJobId;
    setCancellationPending(false);
    pollingErrorRef.current = false;
    clearError();
    updateActiveJob({ id: jobId, stage: "minutes" });
    setStatus("Regenerating draft minutes...");
    try {
      const { response, body } = await request(
        `/api/v1/jobs/${encodeURIComponent(jobId)}/minutes/regenerate`,
        {
          method: "POST",
          headers: { "content-type": "application/json" },
          body: JSON.stringify({
            expected_revision: minutesSnapshot.minutes_revision,
            confirm_overwrite: true,
          }),
        },
      );
      if (!response.ok) {
        throw new Error(
          body.detail || `Regeneration request failed (${response.status}).`,
        );
      }
      applyMinutesSnapshot(body, jobId);
      if (
        activeJobRef.current?.id === jobId &&
        activeJobRef.current.stage === "minutes"
      ) {
        schedulePoll(jobId, "minutes");
      }
    } catch (problem) {
      if (activeJobRef.current?.id === jobId) {
        finishJob();
        setStatus("Summary regeneration could not start.");
        setError(errorMessage(problem));
      }
    }
  }

  async function handleTranscriptDownload() {
    if (!latestJobId) return;
    setTranscriptError("");
    await handleDownload(
      `/api/v1/jobs/${encodeURIComponent(latestJobId)}/transcript.txt`,
      "meetscribe-transcript.txt",
      setTranscriptError,
    );
  }

  const busy = uploading || Boolean(activeJob) || saving || reviewing;
  const ready =
    Boolean(draft) &&
    Boolean(minutesSnapshot) &&
    Number.isInteger(minutesSnapshot?.minutes_revision);
  const stale = Boolean(minutesSnapshot?.stale);
  const reviewStatus = dirty
    ? "Unsaved edits — save before review or export."
    : stale
      ? `STALE — based on transcript revision ${minutesSnapshot.minutes_source_transcript_revision}; current revision is ${minutesSnapshot.transcript_revision}. Regenerate before marking reviewed.`
      : minutesSnapshot?.review_status || "DRAFT / UNREVIEWED";

  return (
    <div className="app-shell">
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

      <main className="page-content">
        <section className="hero">
          <p className="eyebrow">MEETING NOTES, MADE CLEAR</p>
          <h1>Turn a recording into a clear, reviewable summary.</h1>
          <p className="lede">
            Create a private draft, make it yours, then review it before you share.
          </p>
        </section>

        <aside className="notice" aria-label="Recording privacy and review notice">
          <span className="notice-icon" aria-hidden="true">!</span>
          <p>
            Use only synthetic or explicitly authorized, non-sensitive recordings.
            Drafts may contain errors and require human review.
          </p>
        </aside>

        <section className="panel upload-panel" aria-labelledby="upload-title">
          <div className="section-heading panel-heading">
            <div>
              <p className="eyebrow">STEP 01 · START WITH AUDIO</p>
              <h2 id="upload-title">Create a draft summary</h2>
            </div>
            <span className="step-number" aria-hidden="true">01</span>
          </div>
          <p className="section-copy">
            Mono or stereo WAV or MP3, up to 3 hours and 10 GB. Stereo channels are
            mixed to mono; speech may be lost if the channels cancel each other.
            Results are temporary and are not restored on refresh or restart.
          </p>

          <form id="upload-form" onSubmit={handleUpload} aria-busy={busy}>
            <div className="upload-grid">
              <div className="form-field recording-field">
                <label htmlFor="audio">Recording</label>
                <input
                  id="audio"
                  name="file"
                  type="file"
                  accept=".wav,.mp3,audio/wav,audio/mpeg"
                  required
                  disabled={busy}
                  onChange={(event) => setSelectedFile(event.target.files?.[0] ?? null)}
                />
                <p className="field-hint">
                  {selectedFile ? selectedFile.name : "WAV or MP3 · Maximum 10 GB"}
                </p>
              </div>
              <div className="form-field language-field">
                <label htmlFor="language">Recording language</label>
                <select
                  id="language"
                  name="language"
                  value={language}
                  disabled={busy}
                  onChange={(event) => setLanguage(event.target.value)}
                >
                  <option value="en">English</option>
                  <option value="it">Italian</option>
                </select>
              </div>
            </div>
            <div className="actions upload-actions">
              <button
                id="submit"
                className="button button-primary"
                type="submit"
                disabled={busy}
              >
                {uploading ? "Uploading recording..." : "Create draft summary"}
              </button>
              <button
                id="cancel"
                className="button button-secondary"
                type="button"
                disabled={!activeJob || cancellationPending}
                onClick={handleCancel}
              >
                {activeJob?.stage === "minutes"
                  ? "Cancel summary generation"
                  : activeJob
                    ? "Cancel transcription"
                    : "Cancel processing"}
              </button>
            </div>
          </form>

          <div className="status-panel" data-state={error ? "error" : activeJob ? "working" : "ready"}>
            <span className="status-indicator" aria-hidden="true" />
            <p id="status" role="status" aria-live="polite">{status}</p>
          </div>
          <p id="error" className="error-message" role="alert" hidden={!error}>{error}</p>
          <button
            id="retry-minutes"
            className="button button-secondary retry-button"
            type="button"
            hidden={!retryVisible}
            onClick={() => latestJobId && void startMinutes(latestJobId)}
          >
            Retry summary generation
          </button>
        </section>

        <section
          id="minutes"
          className="panel minutes-panel"
          hidden={!minutesSnapshot || !draft}
          aria-labelledby="minutes-title"
        >
          <div className="section-heading panel-heading">
            <div>
              <p className="eyebrow">STEP 02 · REVIEW AND REFINE</p>
              <h2 id="minutes-title">Meeting summary</h2>
            </div>
            <span className="draft-badge">
              {minutesSnapshot?.review_status === "REVIEWED" && !dirty
                ? "Reviewed"
                : "Draft"}
            </span>
          </div>
          <p className="notice review-notice">
            Review the draft carefully. Names, decisions and deadlines may be wrong.
            Only the summary is shown here; the original transcript is available
            separately.
          </p>
          <p
            id="review-status"
            className={`review-status${stale ? " is-stale" : dirty ? " is-dirty" : ""}`}
            role="status"
          >
            {reviewStatus}
          </p>

          {draft && (
            <MinutesEditor
              minutes={draft}
              stale={stale}
              onChange={(next) => {
                setDraft(next);
                setDirty(true);
              }}
            />
          )}

          <div className="actions minutes-actions">
            <button
              id="save-minutes"
              className="button button-primary"
              type="button"
              disabled={!ready || !dirty || busy}
              onClick={handleSave}
            >
              Save edits
            </button>
            <button
              id="mark-reviewed"
              className="button button-secondary"
              type="button"
              disabled={
                !ready ||
                dirty ||
                minutesSnapshot?.review_status === "REVIEWED" ||
                stale ||
                busy
              }
              onClick={handleReview}
            >
              Mark as reviewed
            </button>
            <button
              id="download-minutes-txt"
              className="button button-secondary"
              type="button"
              disabled={!ready || dirty || busy}
              onClick={() => latestJobId && void handleDownload(
                `/api/v1/jobs/${encodeURIComponent(latestJobId)}/minutes.txt`,
                "meetscribe-minutes.txt",
              )}
            >
              Download TXT
            </button>
            <button
              id="download-minutes-json"
              className="button button-secondary"
              type="button"
              disabled={!ready || dirty || busy}
              onClick={() => latestJobId && void handleDownload(
                `/api/v1/jobs/${encodeURIComponent(latestJobId)}/minutes.json`,
                "meetscribe-minutes.json",
              )}
            >
              Download JSON
            </button>
            <button
              id="regenerate-minutes"
              className="button button-quiet"
              type="button"
              disabled={!ready || busy}
              onClick={handleRegenerate}
            >
              Regenerate summary
            </button>
          </div>
        </section>
      </main>

      <footer className="site-footer">
        <div id="transcript-tools" className="transcript-tools" hidden={!transcriptReady}>
          <button
            id="download-transcript"
            className="text-button"
            type="button"
            onClick={() => void handleTranscriptDownload()}
          >
            Download transcript TXT
          </button>
          <span>Speaker labels are anonymous and may be incorrect.</span>
          <p
            id="transcript-error"
            className="error-message"
            role="alert"
            hidden={!transcriptError}
          >
            {transcriptError}
          </p>
        </div>
        <p>MeetScribe · Temporary drafts, processed locally.</p>
      </footer>
    </div>
  );
}
