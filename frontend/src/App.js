import { useCallback, useEffect, useRef, useState } from "react";
import MeshReplayViewer from "./components/MeshReplayViewer";
import MetricsDashboard from "./components/MetricsDashboard";
import CoachingPanel from "./components/CoachingPanel";
import "./App.css";

// The dev server on this computer forwards /api to the backend.
const API = "";
const TOKEN_KEY = "courtsense-token";
// Drop the how-to-record clip at frontend/public/recording-guide.mp4
const GUIDE_VIDEO = "/recording-guide.mp4";
// Drop the one mesh at frontend/public/demo/mesh.ply (.obj or .glb also work if you change this name)
const DEMO_MESH = "/demo/mesh.ply";

const STATUS_ORDER = ["received", "analyzing", "ready"];
const STATUS_LABELS = {
  received: "Video received",
  analyzing: "Running analysis",
  ready: "Comparison ready",
};

const RETENTION_OPTIONS = [
  {
    value: "none",
    label: "None (ephemeral)",
    description: "In-memory analysis only. Video and session data are not saved after processing.",
  },
  {
    value: "history",
    label: "History only",
    description: "Save results and video to your private History for replay.",
  },
  {
    value: "training",
    label: "History + Training",
    description: "Save to History and allow anonymized 3D pose features to improve coaching models.",
  },
];

const COMPUTE_OPTIONS = [
  {
    value: "local",
    label: "Local compute",
    description: "Run reconstruction and analysis locally on this host.",
  },
  {
    value: "remote_gpu",
    label: "Remote GPU",
    description: "Send anonymized frames to a remote GPU worker for faster 3D mesh recovery.",
  },
];

async function readError(response) {
  try {
    const body = await response.json();
    if (typeof body.detail === "string") return body.detail;
    if (Array.isArray(body.detail)) {
      return body.detail.map((item) => item.msg).filter(Boolean).join(", ");
    }
  } catch {
    // The body was not JSON.
  }
  return `API error ${response.status}`;
}

async function api(path, token, options = {}) {
  const headers = { ...(options.headers || {}) };
  if (token) headers.Authorization = `Bearer ${token}`;
  const response = await fetch(`${API}${path}`, { ...options, headers });
  if (!response.ok) throw new Error(await readError(response));
  if (response.status === 204) return null;
  return response.json();
}

function BasketballLogo() {
  return (
    <svg className="basketball" viewBox="0 0 64 64" aria-hidden="true">
      <circle cx="32" cy="32" r="30" fill="#f97316" />
      <path
        d="M32 2.5c7.5 9 7.5 50 0 59M32 2.5c-7.5 9-7.5 50 0 59M3 32h58M9.5 16.5c13 7 32 7 45 0M9.5 47.5c13-7 32-7 45 0"
        fill="none"
        stroke="#7c2d12"
        strokeWidth="2.4"
        strokeLinecap="round"
      />
    </svg>
  );
}

function Brand() {
  return (
    <span className="brand">
      <BasketballLogo />
      <strong>CourtSense</strong>
    </span>
  );
}

function Progress({ status }) {
  const active = STATUS_ORDER.indexOf(status);
  return (
    <ol className="progress">
      {STATUS_ORDER.map((step, index) => (
        <li key={step} className={index <= active ? "done" : ""}>
          {STATUS_LABELS[step]}
        </li>
      ))}
    </ol>
  );
}

function AuthScreen({ onAuth }) {
  const [mode, setMode] = useState("login");
  const [error, setError] = useState(null);
  const [submitting, setSubmitting] = useState(false);

  async function submit(event) {
    event.preventDefault();
    setSubmitting(true);
    setError(null);
    const form = new FormData(event.currentTarget);
    const body = Object.fromEntries(form.entries());
    if (mode === "signup") {
      body.age = Number(body.age);
      body.height_cm = Number(body.height_cm);
      body.weight_kg = Number(body.weight_kg);
    }
    try {
      const result = await api(mode === "login" ? "/api/login" : "/api/signup", null, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      onAuth(result.access_token, result.user);
    } catch (err) {
      setError(err.message);
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <main className="setup-screen">
      <form className="card" onSubmit={submit}>
        <span className="brand brand-mark"><BasketballLogo /></span>
        <p className="eyebrow">{mode === "login" ? "Welcome back" : "Create an account"}</p>
        <h1>CourtSense</h1>
        {mode === "signup" ? (
          <>
            <label className="field">First name<input name="first_name" required /></label>
            <label className="field">Last name<input name="last_name" required /></label>
          </>
        ) : null}
        <label className="field">Email<input name="email" type="email" required /></label>
        <label className="field">
          Password
          <input name="password" type="password" minLength={mode === "signup" ? 8 : undefined} required />
        </label>
        {mode === "signup" ? (
          <>
            <label className="field">Age<input name="age" type="number" min="1" max="120" required /></label>
            <label className="field">Height (cm)<input name="height_cm" type="number" min="1" step="0.1" required /></label>
            <label className="field">Weight (kg)<input name="weight_kg" type="number" min="1" step="0.1" required /></label>
          </>
        ) : null}
        {error ? <p className="alert" role="alert">{error}</p> : null}
        <button type="submit" disabled={submitting}>{mode === "login" ? "Log in" : "Sign up"}</button>
        <button
          type="button"
          className="secondary auth-switch"
          onClick={() => {
            setMode(mode === "login" ? "signup" : "login");
            setError(null);
          }}
        >
          {mode === "login" ? "Need an account? Sign up" : "Have an account? Log in"}
        </button>
      </form>
    </main>
  );
}

const GUIDE_STEPS = [
  "Place the camera to your side, about chest height (or add 2+ angles for multi-view 3D).",
  "Keep your whole body in frame, from feet to hands.",
  "Start still. Record one jump shot.",
  "After the ball leaves your hand, keep your shooting arm up.",
  "Use enough light that your arms and the basketball are visible against the background.",
];

function GuideTab() {
  return (
    <div className="page">
      <section className="panel">
        <p className="eyebrow">Video guide</p>
        <h1>How to record</h1>
        <p>Hold the phone upright and record vertical, from the side. A sideways video cuts off the body.</p>
        <ol className="steps">
          {GUIDE_STEPS.map((text, index) => (
            <li key={text}>
              <span className="num" aria-hidden="true">{index + 1}</span>
              <span>{text}</span>
            </li>
          ))}
        </ol>
        <div className="clip-frame">
          <video className="guide-video portrait" controls src={GUIDE_VIDEO} />
        </div>
      </section>
    </div>
  );
}

function videoFile(blob, mimeType, index = 1) {
  const type = mimeType || blob.type || "video/webm";
  const extension = type.includes("mp4") ? "mp4" : "webm";
  return new File([blob], `jump-shot-cam${index}.${extension}`, { type });
}

function waitFor(target, eventName) {
  return new Promise((resolve, reject) => {
    const finish = () => {
      target.removeEventListener(eventName, finish);
      target.removeEventListener("error", fail);
      resolve();
    };
    const fail = () => {
      target.removeEventListener(eventName, finish);
      target.removeEventListener("error", fail);
      reject(new Error("This video could not be read."));
    };
    target.addEventListener(eventName, finish);
    target.addEventListener("error", fail);
  });
}

async function trimFile(file, start, end, index = 1) {
  const url = URL.createObjectURL(file);
  const video = document.createElement("video");
  video.muted = true;
  video.playsInline = true;
  video.hidden = true;
  video.src = url;
  document.body.appendChild(video);
  try {
    if (video.readyState < 1) await waitFor(video, "loadedmetadata");
    if (typeof video.captureStream !== "function") {
      throw new Error("This browser cannot trim a video. You can still analyse the full clip.");
    }
    if (Math.abs(video.currentTime - start) > 0.05) {
      video.currentTime = start;
      await waitFor(video, "seeked");
    }
    const stream = video.captureStream();
    const mimeType = MediaRecorder.isTypeSupported("video/webm") ? "video/webm" : "";
    const recorder = new MediaRecorder(stream, mimeType ? { mimeType } : undefined);
    const chunks = [];
    recorder.ondataavailable = (event) => {
      if (event.data.size) chunks.push(event.data);
    };
    const stopped = waitFor(recorder, "stop");
    recorder.start();
    await video.play();
    await new Promise((resolve) => {
      const timer = setInterval(() => {
        if (video.currentTime >= end || video.ended) {
          clearInterval(timer);
          video.pause();
          resolve();
        }
      }, 100);
    });
    recorder.stop();
    await stopped;
    stream.getTracks().forEach((track) => track.stop());
    return videoFile(new Blob(chunks, { type: recorder.mimeType || "video/webm" }), recorder.mimeType, index);
  } finally {
    video.remove();
    URL.revokeObjectURL(url);
  }
}

function UploadTab({ token, onStarted }) {
  const previewRef = useRef(null);
  const fileRef = useRef(null);
  const calRef = useRef(null);
  const recorderRef = useRef(null);

  const [clips, setClips] = useState([]);
  const [activeClipIndex, setActiveClipIndex] = useState(0);
  const [clipUrl, setClipUrl] = useState(null);
  const [calibrationFile, setCalibrationFile] = useState(null);
  const [retention, setRetention] = useState("history");
  const [computeBoundary, setComputeBoundary] = useState("local");

  const [recording, setRecording] = useState(false);
  const [duration, setDuration] = useState(0);
  const [startAt, setStartAt] = useState(0);
  const [endAt, setEndAt] = useState(0);
  const [trimming, setTrimming] = useState(false);
  const [error, setError] = useState(null);
  const [submitting, setSubmitting] = useState(false);

  const activeClip = clips[activeClipIndex] || null;

  useEffect(() => {
    if (!activeClip) {
      setClipUrl(null);
      setDuration(0);
      setStartAt(0);
      setEndAt(0);
      return undefined;
    }
    const url = URL.createObjectURL(activeClip);
    setClipUrl(url);
    setDuration(0);
    setStartAt(0);
    setEndAt(0);
    return () => URL.revokeObjectURL(url);
  }, [activeClip]);

  useEffect(() => () => {
    const recorder = recorderRef.current;
    if (recorder) recorder.onstop = null;
    previewRef.current?.srcObject?.getTracks().forEach((track) => track.stop());
    if (recorder?.state === "recording") recorder.stop();
  }, []);

  function clearFileInput() {
    if (fileRef.current) fileRef.current.value = "";
  }

  function removeClipAt(index) {
    const recorder = recorderRef.current;
    if (recorder?.state === "recording") {
      recorder.onstop = null;
      recorder.stop();
    }
    previewRef.current?.srcObject?.getTracks().forEach((track) => track.stop());
    if (previewRef.current) previewRef.current.srcObject = null;
    setRecording(false);
    setClips((current) => {
      const next = current.filter((_, idx) => idx !== index);
      setActiveClipIndex((prevIdx) => Math.min(prevIdx, Math.max(next.length - 1, 0)));
      return next;
    });
    clearFileInput();
  }

  async function startRecording() {
    setError(null);
    clearFileInput();
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
      setRecording(true);
      previewRef.current.srcObject = stream;
      await previewRef.current.play();
      const mimeType = MediaRecorder.isTypeSupported("video/webm") ? "video/webm" : "";
      const recorder = new MediaRecorder(stream, mimeType ? { mimeType } : undefined);
      const chunks = [];
      const startedAt = performance.now();
      recorder.ondataavailable = (event) => {
        if (event.data.size) chunks.push(event.data);
      };
      recorder.onstop = () => {
        stream.getTracks().forEach((track) => track.stop());
        if (previewRef.current) previewRef.current.srcObject = null;
        const seconds = Math.max((performance.now() - startedAt) / 1000, 0.1);
        setClips((current) => {
          const nextFile = videoFile(
            new Blob(chunks, { type: recorder.mimeType || "video/webm" }),
            recorder.mimeType,
            current.length + 1
          );
          const next = [...current, nextFile];
          setActiveClipIndex(next.length - 1);
          return next;
        });
        setDuration(seconds);
        setStartAt(0);
        setEndAt(seconds);
        setRecording(false);
      };
      recorder.start();
      recorderRef.current = recorder;
    } catch {
      previewRef.current?.srcObject?.getTracks().forEach((track) => track.stop());
      setRecording(false);
      setError("Allow the camera, then record again.");
    }
  }

  function stopRecording() {
    if (recorderRef.current?.state === "recording") recorderRef.current.stop();
  }

  function addFiles(event) {
    const selected = Array.from(event.target.files || []);
    if (selected.length === 0) return;
    setError(null);
    setClips((current) => {
      const next = [...current, ...selected];
      if (current.length === 0) setActiveClipIndex(0);
      return next;
    });
    clearFileInput();
  }

  function chooseCalibration(event) {
    const file = event.target.files?.[0] || null;
    setCalibrationFile(file);
  }

  function clearCalibration() {
    setCalibrationFile(null);
    if (calRef.current) calRef.current.value = "";
  }

  function noteLength(event) {
    const length = event.currentTarget.duration;
    if (!Number.isFinite(length) || length <= 0) return;
    setDuration(length);
    setStartAt((current) => Math.min(current, Math.max(length - 0.1, 0)));
    setEndAt((current) => (current === 0 || current > length ? length : current));
  }

  function moveStart(value) {
    const next = Math.min(value, Math.max(endAt - 0.1, 0));
    setStartAt(next);
    if (previewRef.current) previewRef.current.currentTime = next;
  }

  async function applyTrim() {
    if (!activeClip || endAt - startAt < 0.2) {
      setError("Choose a longer part of the video.");
      return;
    }
    setTrimming(true);
    setError(null);
    try {
      const trimmed = await trimFile(activeClip, startAt, endAt, activeClipIndex + 1);
      const length = endAt - startAt;
      setDuration(length);
      setStartAt(0);
      setEndAt(length);
      setClips((current) =>
        current.map((item, idx) => (idx === activeClipIndex ? trimmed : item))
      );
    } catch (err) {
      setError(err.message);
    } finally {
      setTrimming(false);
    }
  }

  async function submit(event) {
    event.preventDefault();
    if (clips.length === 0) {
      setError("Record a shot or choose at least one video clip.");
      return;
    }
    setSubmitting(true);
    setError(null);
    const body = new FormData();
    if (clips.length === 1) {
      body.append("video", clips[0]);
    } else {
      clips.forEach((file) => {
        body.append("videos", file);
      });
    }
    if (calibrationFile) {
      body.append("calibration", calibrationFile);
    }
    body.append("retention", retention);
    body.append("compute_boundary", computeBoundary);

    try {
      const session = await api("/api/sessions", token, { method: "POST", body });
      onStarted(session);
    } catch (err) {
      setError(err.message);
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <div className="page">
      <section className="panel">
        <div className="upload-header-row">
          <h1 className="accent">Upload a jump shot</h1>
          {clips.length > 0 ? (
            <span className={`status-badge ${clips.length >= 2 ? "badge-privacy" : "badge-neutral"}`}>
              {clips.length >= 2
                ? `Multi-view 3D (${clips.length} angles)`
                : "Single-view 3D (1 angle)"}
            </span>
          ) : null}
        </div>
        <ul className="reminders">
          <li>
            <span className="mark" aria-hidden="true">
              <svg viewBox="0 0 24 24">
                <rect x="8" y="2.5" width="8" height="19" rx="2" fill="none" stroke="currentColor" strokeWidth="1.8" />
                <path d="M10.5 18.5h3" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" />
              </svg>
            </span>
            <span>Hold phones upright. Add 2+ camera angles for multi-view 3D triangulation.</span>
          </li>
          <li>
            <span className="mark" aria-hidden="true">
              <svg viewBox="0 0 24 24">
                <rect x="3" y="3" width="18" height="18" rx="2" fill="none" stroke="currentColor" strokeWidth="1.6" />
                <circle cx="12" cy="8" r="1.7" fill="none" stroke="currentColor" strokeWidth="1.6" />
                <path d="M12 10.2v4.2M9.2 12.6l2.8 1.2 2.8-1M9.6 18.2l2.4-3.6 2.4 3.6" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
              </svg>
            </span>
            <span>Side view, chest height, whole body and ball arc in frame.</span>
          </li>
          <li>
            <span className="mark" aria-hidden="true">
              <svg viewBox="0 0 24 24">
                <circle cx="12" cy="5" r="1.8" fill="none" stroke="currentColor" strokeWidth="1.6" />
                <path d="M12 7.2v6.2M8.8 18.6l3.2-5 3.2 5M12 10.2l5.2-3.4" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
              </svg>
            </span>
            <span>One jump shot, then hold the follow-through.</span>
          </li>
        </ul>
      </section>

      <section className="panel">
        <video
          ref={previewRef}
          className="guide-video"
          muted={recording}
          playsInline
          controls={!recording}
          hidden={!recording && !clipUrl}
          src={recording ? undefined : clipUrl || undefined}
          onLoadedMetadata={noteLength}
          onDurationChange={noteLength}
        />

        <div className="record-row">
          {recording ? (
            <button type="button" className="stop" onClick={stopRecording}>Stop</button>
          ) : (
            <button type="button" className="record" onClick={startRecording} disabled={trimming}>
              {clips.length === 0 ? "Record" : "Record another angle"}
            </button>
          )}
          {activeClip && !recording ? <span className="hint">{activeClip.name}</span> : null}
        </div>

        {activeClip && !recording && duration > 0 ? (
          <div className="trim">
            <p className="hint">Start {startAt.toFixed(1)}s · End {endAt.toFixed(1)}s</p>
            <div className="trim-bar">
              <span
                className="trim-span"
                style={{
                  left: `${(startAt / duration) * 100}%`,
                  width: `${((endAt - startAt) / duration) * 100}%`,
                }}
              />
              <input
                type="range"
                min="0"
                max={duration}
                step="0.1"
                value={startAt}
                aria-label="Trim start"
                style={{ zIndex: startAt > endAt - 0.4 ? 5 : 3 }}
                onChange={(event) => moveStart(Number(event.target.value))}
              />
              <input
                type="range"
                min="0"
                max={duration}
                step="0.1"
                value={endAt}
                aria-label="Trim end"
                onChange={(event) => setEndAt(Math.max(Number(event.target.value), startAt + 0.1))}
              />
            </div>
            <div className="record-row">
              <button type="button" onClick={applyTrim} disabled={trimming}>
                {trimming ? "Trimming…" : "Trim clip"}
              </button>
              <button
                type="button"
                className="danger"
                onClick={() => removeClipAt(activeClipIndex)}
              >
                Remove clip
              </button>
            </div>
          </div>
        ) : null}

        {clips.length > 0 ? (
          <div className="clip-queue">
            <p className="field-label">Camera clips ({clips.length})</p>
            <ul className="clip-list">
              {clips.map((file, idx) => (
                <li
                  key={`${file.name}-${idx}`}
                  className={idx === activeClipIndex ? "clip-item active" : "clip-item"}
                >
                  <button
                    type="button"
                    className="secondary clip-select"
                    onClick={() => setActiveClipIndex(idx)}
                  >
                    <strong>Camera {idx + 1}</strong>
                    <span>{file.name}</span>
                  </button>
                  <button
                    type="button"
                    className="danger clip-remove"
                    onClick={() => removeClipAt(idx)}
                  >
                    Remove
                  </button>
                </li>
              ))}
            </ul>
          </div>
        ) : null}

        <form onSubmit={submit}>
          <label className="field">
            Add camera clip(s) (select 1 or 2+ angles)
            <input
              ref={fileRef}
              name="videos"
              type="file"
              multiple
              accept="video/mp4,video/quicktime,video/webm,video/x-m4v,.mp4,.mov,.webm,.m4v"
              disabled={recording || trimming}
              onChange={addFiles}
            />
          </label>

          <label className="field">
            Optional calibration.json (multi-camera intrinsics/extrinsics)
            <div className="inline-file-row">
              <input
                ref={calRef}
                name="calibration"
                type="file"
                accept=".json,application/json"
                disabled={recording || trimming}
                onChange={chooseCalibration}
              />
              {calibrationFile ? (
                <button type="button" className="secondary" onClick={clearCalibration}>
                  Clear
                </button>
              ) : null}
            </div>
            {calibrationFile ? (
              <span className="hint">Attached: {calibrationFile.name}</span>
            ) : null}
          </label>

          <fieldset className="option-group">
            <legend>Data retention & privacy</legend>
            <div className="option-cards">
              {RETENTION_OPTIONS.map((opt) => (
                <label
                  key={opt.value}
                  className={`option-card ${retention === opt.value ? "selected" : ""}`}
                >
                  <input
                    type="radio"
                    name="retention"
                    value={opt.value}
                    checked={retention === opt.value}
                    onChange={() => setRetention(opt.value)}
                  />
                  <div>
                    <strong>{opt.label}</strong>
                    <span className="hint">{opt.description}</span>
                  </div>
                </label>
              ))}
            </div>
          </fieldset>

          <fieldset className="option-group">
            <legend>Compute boundary</legend>
            <div className="option-cards">
              {COMPUTE_OPTIONS.map((opt) => (
                <label
                  key={opt.value}
                  className={`option-card ${computeBoundary === opt.value ? "selected" : ""}`}
                >
                  <input
                    type="radio"
                    name="compute_boundary"
                    value={opt.value}
                    checked={computeBoundary === opt.value}
                    onChange={() => setComputeBoundary(opt.value)}
                  />
                  <div>
                    <strong>{opt.label}</strong>
                    <span className="hint">{opt.description}</span>
                  </div>
                </label>
              ))}
            </div>
          </fieldset>

          {error ? <p className="alert" role="alert">{error}</p> : null}
          <button type="submit" disabled={submitting || recording || trimming || clips.length === 0}>
            {submitting ? "Sending…" : "Start analysis"}
          </button>
        </form>
      </section>
    </div>
  );
}

function useVideoSrc(token, path, enabled = true) {
  const [src, setSrc] = useState(null);
  const [missing, setMissing] = useState(!enabled);

  useEffect(() => {
    if (!enabled || !token || !path) {
      setSrc(null);
      setMissing(true);
      return undefined;
    }
    let cancelled = false;
    let objectUrl;
    setMissing(false);
    fetch(`${API}${path}`, { headers: { Authorization: `Bearer ${token}` } })
      .then(async (response) => {
        if (!response.ok) throw new Error(await readError(response));
        return response.blob();
      })
      .then((blob) => {
        if (cancelled) return;
        objectUrl = URL.createObjectURL(blob);
        setSrc(objectUrl);
        setMissing(false);
      })
      .catch(() => {
        if (!cancelled) {
          setSrc(null);
          setMissing(true);
        }
      });
    return () => {
      cancelled = true;
      if (objectUrl) URL.revokeObjectURL(objectUrl);
    };
  }, [token, path, enabled]);

  return { src, missing };
}

function ShotFilm({ token, path, seekRequest, hideWhenMissing = false }) {
  const { src, missing } = useVideoSrc(token, path, true);
  const videoRef = useRef(null);
  const lastAppliedSeqRef = useRef(null);

  useEffect(() => {
    if (!src || !videoRef.current || !seekRequest) return;
    const { time, seq } = seekRequest;
    if (typeof time !== "number" || !Number.isFinite(time)) return;
    if (lastAppliedSeqRef.current === seq) return;
    lastAppliedSeqRef.current = seq;
    try {
      videoRef.current.currentTime = Math.max(0, time);
    } catch {
      // Ignore seek errors before metadata loads.
    }
  }, [src, seekRequest]);

  if (hideWhenMissing && missing) return null;

  return (
    <div className="shot-video">
      <h2>Your video</h2>
      {src ? (
        <video ref={videoRef} className="media-frame" src={src} controls playsInline />
      ) : (
        <div className="media-frame">
          <p>{missing ? "Video is not saved for this session." : "Loading video…"}</p>
        </div>
      )}
    </div>
  );
}

function Comparison({ session, token }) {
  const result = session.result;
  const [replayTime, setReplayTime] = useState(0);
  const [seekRequest, setSeekRequest] = useState(null);
  const seekSeqRef = useRef(0);
  const [meshPayload, setMeshPayload] = useState(null);
  const [meshError, setMeshError] = useState(null);

  const hasMesh = Boolean(result?.has_mesh);
  const videoRetained =
    session.retention !== "none" && session.retention !== "no_retention";

  useEffect(() => {
    if (!token || !session?.session_id || !hasMesh) {
      setMeshPayload(null);
      setMeshError(null);
      return undefined;
    }
    let cancelled = false;
    api(`/api/sessions/${session.session_id}/mesh`, token)
      .then((payload) => {
        if (!cancelled) {
          setMeshPayload(payload);
          setMeshError(null);
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setMeshPayload(null);
          setMeshError(err.message);
        }
      });
    return () => {
      cancelled = true;
    };
  }, [token, session?.session_id, hasMesh]);

  const handleSeek = useCallback((timestampS) => {
    if (typeof timestampS !== "number" || !Number.isFinite(timestampS)) return;
    seekSeqRef.current += 1;
    setReplayTime(timestampS);
    setSeekRequest({ time: timestampS, seq: seekSeqRef.current });
  }, []);

  if (!result) return null;

  return (
    <div className="viewer">
      <section className="stage compare-stage">
        {videoRetained ? (
          <ShotFilm
            token={token}
            path={`/api/sessions/${session.session_id}/video`}
            seekRequest={seekRequest}
            hideWhenMissing
          />
        ) : null}
        <MeshReplayViewer
          meshPayload={meshPayload}
          currentTime={replayTime}
          onTimeChange={setReplayTime}
          fallbackMeshUrl={DEMO_MESH}
        />
      </section>
      <section className="report">
        <p className="eyebrow">3D Biomechanics & Coaching</p>
        <h1>Shot comparison</h1>
        <p className="hint">
          {session.video_name}
          {!videoRetained ? " · Video not retained (ephemeral mode)" : ""}
        </p>
        {meshError ? (
          <p className="alert" role="alert">
            3D mesh replay unavailable ({meshError}). Showing fallback view.
          </p>
        ) : null}
        <MetricsDashboard result={result} onSeek={handleSeek} />
        <CoachingPanel
          tips={result.tips}
          limitations={result.limitations}
          comparison={result.comparison}
          onSeek={handleSeek}
        />
      </section>
    </div>
  );
}

function AnalysisTab({ token, session }) {
  if (!session) {
    return (
      <div className="viewer">
        <section className="stage compare-stage">
          <div className="shot-video">
            <h2>How to record</h2>
            <video className="media-frame" src={GUIDE_VIDEO} controls playsInline />
          </div>
          <MeshReplayViewer meshPayload={null} fallbackMeshUrl={DEMO_MESH} />
        </section>
        <section className="report">
          <h1>How the app works</h1>
          <ol className="steps">
            <li><span className="num" aria-hidden="true">1</span><span>Video guide plays the recording clip.</span></li>
            <li><span className="num" aria-hidden="true">2</span><span>Upload records a shot or picks 1 or 2+ camera angles.</span></li>
            <li><span className="num" aria-hidden="true">3</span><span>Analysis displays interactive 3D mesh, skeleton, and ball flight.</span></li>
            <li><span className="num" aria-hidden="true">4</span><span>History keeps retained sessions.</span></li>
            <li><span className="num" aria-hidden="true">5</span><span>Profile holds the account and log out.</span></li>
          </ol>
        </section>
      </div>
    );
  }
  if (session.status === "failed") {
    return <div className="page"><h1>Analysis</h1><p className="alert" role="alert">{session.error}</p></div>;
  }
  if (session.status !== "ready") {
    const videoRetained =
      session.retention !== "none" && session.retention !== "no_retention";
    return (
      <div className="viewer">
        <section className="stage compare-stage">
          {videoRetained ? (
            <ShotFilm
              token={token}
              path={`/api/sessions/${session.session_id}/video`}
              hideWhenMissing
            />
          ) : null}
          <MeshReplayViewer meshPayload={null} fallbackMeshUrl={DEMO_MESH} />
        </section>
        <section className="report">
          <h1>Analysis</h1>
          <p>{session.video_name}</p>
          <Progress status={session.status} />
        </section>
      </div>
    );
  }
  return <Comparison key={session.session_id} session={session} token={token} />;
}

function HistoryTab({ token, onOpen, onDeleted }) {
  const [rows, setRows] = useState(null);
  const [error, setError] = useState(null);

  useEffect(() => {
    let cancelled = false;
    api("/api/sessions", token)
      .then((body) => { if (!cancelled) setRows(body); })
      .catch((err) => { if (!cancelled) setError(err.message); });
    return () => { cancelled = true; };
  }, [token]);

  async function remove(sessionId, videoName) {
    if (!window.confirm(`Delete ${videoName}?`)) return;
    try {
      await api(`/api/sessions/${sessionId}`, token, { method: "DELETE" });
      setRows((current) => current.filter((row) => row.session_id !== sessionId));
      onDeleted(sessionId);
    } catch (err) {
      setError(err.message);
    }
  }

  if (error) return <div className="page"><p className="alert" role="alert">{error}</p></div>;
  if (!rows) return <div className="page"><p>Loading history…</p></div>;
  return (
    <div className="page">
      <section className="panel">
        <h1>History</h1>
        {rows.length === 0 ? <p>No comparisons yet. Record a jump shot to add one.</p> : null}
        <ul className="history">
          {rows.map((row) => (
            <li key={row.session_id}>
              <button type="button" className="secondary" onClick={() => onOpen(row.session_id)}>
                <strong>{row.video_name}</strong>
                <small>{new Date(row.created_at).toLocaleString()} · {row.status}</small>
              </button>
              <button type="button" className="danger" onClick={() => remove(row.session_id, row.video_name)}>
                Delete
              </button>
            </li>
          ))}
        </ul>
      </section>
    </div>
  );
}

function ProfileTab({ token, user, onUser, onDeleted }) {
  const [error, setError] = useState(null);
  const [saved, setSaved] = useState(false);

  async function save(event) {
    event.preventDefault();
    setError(null);
    setSaved(false);
    const form = new FormData(event.currentTarget);
    try {
      const next = await api("/api/me", token, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          first_name: form.get("first_name"),
          last_name: form.get("last_name"),
          age: Number(form.get("age")),
          height_cm: Number(form.get("height_cm")),
          weight_kg: Number(form.get("weight_kg")),
        }),
      });
      onUser(next);
      setSaved(true);
    } catch (err) {
      setError(err.message);
    }
  }

  async function remove() {
    if (!window.confirm("Delete this account and every kept video and result?")) return;
    try {
      await api("/api/me", token, { method: "DELETE" });
      onDeleted();
    } catch (err) {
      setError(err.message);
    }
  }

  return (
    <div className="page">
      <section className="panel">
        <div className="profile-head">
          <div className="avatar" aria-hidden="true">{`${user.first_name[0] || ""}${user.last_name[0] || ""}`}</div>
          <div>
            <h1>{user.first_name} {user.last_name}</h1>
            <p className="hint">{user.email}</p>
          </div>
        </div>
        <form onSubmit={save}>
          <label className="field">First name<input name="first_name" defaultValue={user.first_name} required /></label>
          <label className="field">Last name<input name="last_name" defaultValue={user.last_name} required /></label>
          <label className="field">Age<input name="age" type="number" min="1" max="120" defaultValue={user.age} required /></label>
          <label className="field">Height (cm)<input name="height_cm" type="number" min="1" step="0.1" defaultValue={user.height_cm} required /></label>
          <label className="field">Weight (kg)<input name="weight_kg" type="number" min="1" step="0.1" defaultValue={user.weight_kg} required /></label>
          {error ? <p className="alert" role="alert">{error}</p> : null}
          {saved ? <p className="hint">Saved.</p> : null}
          <button type="submit">Save profile</button>
        </form>
        <div className="account-actions">
          <button type="button" className="logout" onClick={onDeleted}>Log out</button>
          <button type="button" className="danger" onClick={remove}>Delete account</button>
        </div>
      </section>
    </div>
  );
}

function App() {
  const [token, setToken] = useState(() => localStorage.getItem(TOKEN_KEY));
  const [user, setUser] = useState(null);
  const [authError, setAuthError] = useState(null);
  const [tab, setTab] = useState("upload");
  const [session, setSession] = useState(null);

  useEffect(() => {
    if (!token) return undefined;
    let cancelled = false;
    api("/api/me", token)
      .then((body) => { if (!cancelled) setUser(body); })
      .catch((err) => {
        if (cancelled) return;
        localStorage.removeItem(TOKEN_KEY);
        setToken(null);
        setAuthError(err.message);
      });
    return () => { cancelled = true; };
  }, [token]);

  useEffect(() => {
    if (!token || !session?.session_id) return undefined;
    if (session.status === "ready" || session.status === "failed") return undefined;
    let cancelled = false;
    const timer = setInterval(() => {
      api(`/api/sessions/${session.session_id}`, token)
        .then((next) => { if (!cancelled) setSession(next); })
        .catch((err) => {
          if (!cancelled) setSession((current) => ({ ...current, status: "failed", error: err.message }));
        });
    }, 700);
    return () => {
      cancelled = true;
      clearInterval(timer);
    };
  }, [token, session?.session_id, session?.status]);

  function signIn(accessToken, nextUser) {
    localStorage.setItem(TOKEN_KEY, accessToken);
    setToken(accessToken);
    setUser(nextUser);
    setAuthError(null);
    setTab("upload");
  }

  function signOut() {
    localStorage.removeItem(TOKEN_KEY);
    setToken(null);
    setUser(null);
    setSession(null);
    setTab("upload");
  }

  if (!token) return <AuthScreen onAuth={signIn} />;
  if (!user) {
    return (
      <main className="setup-screen">
        <section className="card">
          <span className="brand brand-mark"><BasketballLogo /></span>
          <h1>CourtSense</h1>
          <p>{authError || "Checking your account…"}</p>
        </section>
      </main>
    );
  }

  return (
    <div className="shell">
      <header className="nav">
        <Brand />
        {[["guide", "Video guide"], ["upload", "Upload"], ["analysis", "Analysis"], ["history", "History"]].map(([name, label]) => (
          <button key={name} type="button" className={tab === name ? "active" : ""} onClick={() => setTab(name)}>
            {label}
          </button>
        ))}
        <div className="nav-end">
          <button
            type="button"
            className={tab === "profile" ? "profile-link active" : "profile-link"}
            aria-label="Profile"
            onClick={() => setTab("profile")}
          >
            <svg viewBox="0 0 24 24" aria-hidden="true">
              <circle cx="12" cy="8" r="3.2" fill="none" stroke="currentColor" strokeWidth="1.8" />
              <path d="M5.5 19.2c1.4-3 3.6-4.4 6.5-4.4s5.1 1.4 6.5 4.4" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" />
            </svg>
          </button>
        </div>
      </header>
      {tab === "guide" ? <GuideTab /> : null}
      {tab === "upload" ? <UploadTab token={token} onStarted={(next) => { setSession(next); setTab("analysis"); }} /> : null}
      {tab === "analysis" ? <AnalysisTab token={token} session={session} /> : null}
      {tab === "history" ? (
        <HistoryTab
          token={token}
          onOpen={async (sessionId) => {
            const next = await api(`/api/sessions/${sessionId}`, token);
            setSession(next);
            setTab("analysis");
          }}
          onDeleted={(sessionId) => {
            setSession((current) => (current?.session_id === sessionId ? null : current));
          }}
        />
      ) : null}
      {tab === "profile" ? <ProfileTab token={token} user={user} onUser={setUser} onDeleted={signOut} /> : null}
    </div>
  );
}

export default App;
