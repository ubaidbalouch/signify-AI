"use client";

import { useCallback, useEffect, useRef, useState } from "react";

type Prediction = {
  label: string;
  confidence: number;
  detected: boolean;
  model_ready: boolean;
  hand_present?: boolean;
  message?: string;
};

type HistoryItem = {
  label: string;
  time: number;
  confidence: number;
};

const API = process.env.NEXT_PUBLIC_INFERENCE_URL?.replace(/\/$/, "") || "http://localhost:8000";
const FRAMES_TO_LOCK = 2;

function Icon({ name, size = 18 }: { name: string; size?: number }) {
  const shared = {
    width: size,
    height: size,
    viewBox: "0 0 24 24",
    fill: "none",
    stroke: "currentColor",
    strokeWidth: 1.8,
    strokeLinecap: "round" as const,
    strokeLinejoin: "round" as const,
  };
  const paths: Record<string, React.ReactNode> = {
    camera: (
      <>
        <path d="M14 5h-4L8 7H5a2 2 0 0 0-2 2v9a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2V9a2 2 0 0 0-2-2h-3z" />
        <circle cx="12" cy="13" r="3" />
      </>
    ),
    play: <path d="m8 5 12 7-12 7z" />,
    stop: <rect x="6" y="6" width="12" height="12" rx="2" />,
    copy: (
      <>
        <rect x="8" y="8" width="13" height="13" rx="2" />
        <path d="M16 8V5a2 2 0 0 0-2-2H5a2 2 0 0 0-2 2v9a2 2 0 0 0 2 2h3" />
      </>
    ),
    back: (
      <>
        <path d="M21 4H8l-7 8 7 8h13a2 2 0 0 0 2-2V6a2 2 0 0 0-2-2z" />
        <line x1="18" y1="9" x2="12" y2="15" />
        <line x1="12" y1="9" x2="18" y2="15" />
      </>
    ),
    sound: (
      <>
        <path d="M11 5 6 9H3v6h3l5 4z" />
        <path d="M15.5 8.5a5 5 0 0 1 0 7" />
        <path d="M19 5a10 10 0 0 1 0 14" />
      </>
    ),
    trash: (
      <>
        <path d="M3 6h18" />
        <path d="M8 6V4h8v2m3 0-1 14H6L5 6" />
      </>
    ),
    plus: (
      <>
        <path d="M12 5v14M5 12h14" />
      </>
    ),
    check: <path d="m5 12 4 4L19 6" />,
    hand: (
      <path d="M8 12V5a1.5 1.5 0 0 1 3 0v6-8a1.5 1.5 0 0 1 3 0v8-6a1.5 1.5 0 0 1 3 0v8-4a1.5 1.5 0 0 1 3 0v7a7 7 0 0 1-7 7h-1a7 7 0 0 1-6-3l-3-4a1.5 1.5 0 0 1 2-2z" />
    ),
    close: (
      <>
        <path d="m18 6-12 12M6 6l12 12" />
      </>
    ),
  };
  return (
    <svg {...shared} aria-hidden="true">
      {paths[name] || paths.hand}
    </svg>
  );
}

export default function Home() {
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const busyRef = useRef(false);
  const activeRef = useRef(false);

  const [threshold, setThreshold] = useState(50);
  const thresholdRef = useRef(threshold);
  thresholdRef.current = threshold;

  const stableRef = useRef<{ label: string; count: number }>({ label: "", count: 0 });
  const armedRef = useRef(true);
  const lastEmittedLabelRef = useRef("");

  const [cameraOn, setCameraOn] = useState(false);
  const [handPresent, setHandPresent] = useState(false);
  const [holdCount, setHoldCount] = useState(0);
  const [status, setStatus] = useState("Camera is off");
  const [errorMsg, setErrorMsg] = useState("");
  const [modelReady, setModelReady] = useState<boolean | null>(null);
  const [prediction, setPrediction] = useState<Prediction | null>(null);
  const [sentence, setSentence] = useState("");
  const [history, setHistory] = useState<HistoryItem[]>([]);
  const [toast, setToast] = useState("");

  useEffect(() => {
    try {
      setHistory(JSON.parse(localStorage.getItem("signify-history") || "[]"));
    } catch {
      setHistory([]);
    }
    fetch(`${API}/health`)
      .then((r) => r.json())
      .then((d) => setModelReady(Boolean(d.model_ready)))
      .catch(() => setModelReady(false));
    return () => {
      activeRef.current = false;
      streamRef.current?.getTracks().forEach((t) => t.stop());
    };
  }, []);

  useEffect(() => {
    localStorage.setItem("signify-history", JSON.stringify(history.slice(0, 30)));
  }, [history]);

  useEffect(() => {
    if (!toast) return;
    const t = window.setTimeout(() => setToast(""), 2200);
    return () => clearTimeout(t);
  }, [toast]);

  const stopCamera = useCallback(() => {
    activeRef.current = false;
    streamRef.current?.getTracks().forEach((track) => track.stop());
    streamRef.current = null;
    if (videoRef.current) videoRef.current.srcObject = null;
    stableRef.current = { label: "", count: 0 };
    armedRef.current = true;
    lastEmittedLabelRef.current = "";
    setCameraOn(false);
    setHandPresent(false);
    setHoldCount(0);
    setPrediction(null);
    setStatus("Camera is off");
  }, []);

  const startCamera = async () => {
    setErrorMsg("");
    if (!navigator.mediaDevices?.getUserMedia) {
      setErrorMsg("Your browser does not support camera access. Try Chrome, Edge, or Safari.");
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" },
        audio: false,
      });
      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }
      activeRef.current = true;
      setCameraOn(true);
      setStatus("Show one hand in the frame");
      void inferLoop();
    } catch (e) {
      const err = e as DOMException;
      setErrorMsg(
        err.name === "NotAllowedError"
          ? "Camera permission was denied. Allow camera access in your browser settings and try again."
          : err.name === "NotFoundError"
          ? "No camera found. Connect a webcam and try again."
          : "Could not start the camera. Make sure no other app is using it."
      );
      setStatus("Camera unavailable");
    }
  };

  const inferLoop = async () => {
    while (activeRef.current) {
      if (!busyRef.current && videoRef.current && canvasRef.current && videoRef.current.readyState >= 2) {
        busyRef.current = true;
        try {
          const ctx = canvasRef.current.getContext("2d");
          if (ctx) {
            const vw = videoRef.current.videoWidth || 640;
            const vh = videoRef.current.videoHeight || 480;
            const scale = Math.min(1, 640 / Math.max(vw, vh));
            canvasRef.current.width = Math.round(vw * scale);
            canvasRef.current.height = Math.round(vh * scale);
            ctx.drawImage(videoRef.current, 0, 0, canvasRef.current.width, canvasRef.current.height);
            const image = canvasRef.current.toDataURL("image/jpeg", 0.72);
            const response = await fetch(`${API}/predict`, {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ image }),
            });
            if (!response.ok) {
              const body = await response.json().catch(() => ({}));
              throw new Error(body.detail || "Inference service returned an error.");
            }

            const result = (await response.json()) as Prediction;
            setModelReady(result.model_ready);
            setHandPresent(Boolean(result.hand_present));
            setPrediction(result.label ? result : null);

            const minConf = thresholdRef.current / 100;
            if (result.detected && result.confidence >= minConf && result.label) {
              if (stableRef.current.label === result.label) {
                stableRef.current.count += 1;
              } else {
                stableRef.current = { label: result.label, count: 1 };
              }
              setHoldCount(Math.min(FRAMES_TO_LOCK, stableRef.current.count));

              if (result.label !== lastEmittedLabelRef.current) {
                armedRef.current = true;
              }

              if (stableRef.current.count >= FRAMES_TO_LOCK && armedRef.current) {
                const item = {
                  label: result.label,
                  confidence: result.confidence,
                  time: Date.now(),
                };
                setSentence((s) => s + result.label);
                setHistory((h) => [item, ...h].slice(0, 30));
                lastEmittedLabelRef.current = result.label;
                armedRef.current = false;
                setStatus(`Added "${result.label === " " ? "Space" : result.label}" to sentence`);
              } else if (!armedRef.current) {
                setStatus(`Showing "${result.label === " " ? "Space" : result.label}" — change sign or lower hand to repeat`);
              } else {
                setStatus(`Hold steady (${stableRef.current.count}/${FRAMES_TO_LOCK})`);
              }
            } else {
              stableRef.current = { label: "", count: 0 };
              setHoldCount(0);
              if (result.hand_present === false) {
                armedRef.current = true;
                lastEmittedLabelRef.current = "";
                setStatus("No hand detected — place your hand in the frame");
              } else if (result.label) {
                setStatus(`Seeing "${result.label}" (${Math.round(result.confidence * 100)}%) — below ${thresholdRef.current}% threshold`);
              } else {
                setStatus(result.message || "Hold a clear ASL letter sign");
              }
            }
          }
        } catch (e) {
          setErrorMsg(e instanceof Error ? e.message : "Could not reach the inference service.");
          activeRef.current = false;
          streamRef.current?.getTracks().forEach((t) => t.stop());
          streamRef.current = null;
          setCameraOn(false);
          setStatus("Connection error");
        } finally {
          busyRef.current = false;
        }
      }
      await new Promise((resolve) => window.setTimeout(resolve, 150));
    }
  };

  const addSpace = () => setSentence((s) => `${s}${s.endsWith(" ") || !s ? "" : " "}`);
  const backspace = () => setSentence((s) => s.slice(0, -1));
  const clear = () => setSentence("");
  const copy = async () => {
    if (!sentence) return;
    await navigator.clipboard.writeText(sentence);
    setToast("Copied to clipboard");
  };
  const speak = () => {
    if (!sentence || !("speechSynthesis" in window)) {
      setToast("Text-to-speech is not available");
      return;
    }
    speechSynthesis.cancel();
    speechSynthesis.speak(new SpeechSynthesisUtterance(sentence));
  };
  const clearHistory = () => {
    setHistory([]);
    setToast("History cleared");
  };

  const displayLabel = prediction?.label === " " ? "SPACE" : prediction?.label || "—";
  const confPct = prediction ? Math.round(prediction.confidence * 100) : 0;
  const meetsThreshold = Boolean(prediction && confPct >= threshold);

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <span className="brand-mark">
            <Icon name="hand" size={20} />
          </span>
          <div>
            <span className="brand-name">
              Signify<span className="brand-ai">.ai</span>
            </span>
            <span className="brand-sub">ASL Letter Recognition Studio</span>
          </div>
        </div>

        <div className={`status-pill ${modelReady ? "ready" : modelReady === false ? "error" : "loading"}`}>
          <span className="dot" />
          {modelReady === true
            ? "AI Model Ready"
            : modelReady === false
            ? "Backend Offline"
            : "Checking Model..."}
        </div>
      </header>

      <main className="workspace">
        <section className="panel camera-panel">
          <div className="panel-header">
            <div>
              <h2>1. Camera Feed</h2>
              <p className="panel-sub">Place one hand clearly in front of your webcam</p>
            </div>
            <span className={`badge ${cameraOn ? (handPresent ? "badge-green" : "badge-blue") : ""}`}>
              {cameraOn ? (handPresent ? "Hand Detected" : "Live") : "Standby"}
            </span>
          </div>

          <div className={`video-box ${cameraOn ? "active" : ""}`}>
            <video ref={videoRef} playsInline muted />
            <canvas ref={canvasRef} className="hidden" />

            {cameraOn && (
              <div className={`hand-guide ${handPresent ? "hand-found" : ""}`}>
                <span>{handPresent ? "Hand in view" : "Center your hand here"}</span>
              </div>
            )}

            {!cameraOn && (
              <div className="video-placeholder">
                <div className="placeholder-icon">
                  <Icon name="camera" size={28} />
                </div>
                <h3>Camera is off</h3>
                <p>Click &ldquo;Start Camera&rdquo; below to begin recognizing ASL letters.</p>
              </div>
            )}
          </div>

          <div className="camera-bar">
            <button
              className={`btn ${cameraOn ? "btn-danger" : "btn-primary"}`}
              onClick={cameraOn ? stopCamera : startCamera}
            >
              <Icon name={cameraOn ? "stop" : "play"} size={16} />
              {cameraOn ? "Stop Camera" : "Start Camera"}
            </button>
            <span className="live-status">{status}</span>
          </div>

          {errorMsg && (
            <div className="alert-error" role="alert">
              <div>
                <strong>Recognition paused</strong>
                <p>{errorMsg}</p>
              </div>
              <button onClick={() => setErrorMsg("")} aria-label="Dismiss error">
                <Icon name="close" size={16} />
              </button>
            </div>
          )}

          <div className="tips-bar">
            <div className="tip">
              <strong>1. Good lighting</strong>
              <span>Face a light source so fingers are clearly visible.</span>
            </div>
            <div className="tip">
              <strong>2. Hold steady</strong>
              <span>Keep a sign steady for ~1 second ({FRAMES_TO_LOCK} frames) to add it.</span>
            </div>
            <div className="tip">
              <strong>3. Repeat letters</strong>
              <span>Briefly lower your hand or switch signs to type the same letter twice.</span>
            </div>
          </div>
        </section>

        <section className="right-column">
          <div className="panel prediction-panel">
            <div className="panel-header">
              <div>
                <h2>2. Live Prediction</h2>
                <p className="panel-sub">Real-time sign &amp; confidence review</p>
              </div>
              {prediction && (
                <span className={`badge ${meetsThreshold ? "badge-green" : "badge-amber"}`}>
                  {confPct}% match
                </span>
              )}
            </div>

            <div className="prediction-hero">
              <div
                className={`letter-box ${meetsThreshold ? "locked" : prediction ? "candidate" : ""} ${
                  displayLabel.length > 1 ? "letter-box-word" : ""
                }`}
              >
                {displayLabel}
              </div>

              <div className="prediction-meta">
                <div className="meta-title">
                  {!cameraOn
                    ? "Start the camera to begin"
                    : !handPresent
                    ? "Waiting for your hand..."
                    : meetsThreshold
                    ? `Recognized "${displayLabel}"`
                    : prediction
                    ? `Possible "${displayLabel}" (${confPct}%)`
                    : "Adjust hand angle for a clearer sign"}
                </div>

                <div className="meter-group">
                  <div className="meter-label">
                    <span>Confidence</span>
                    <span>{prediction ? `${confPct}%` : "0%"}</span>
                  </div>
                  <div className="meter-track">
                    <div
                      className={`meter-fill ${meetsThreshold ? "fill-good" : "fill-warn"}`}
                      style={{ width: `${confPct}%` }}
                    />
                  </div>
                </div>

                <div className="meter-group">
                  <div className="meter-label">
                    <span>Steady Hold</span>
                    <span>
                      {holdCount} / {FRAMES_TO_LOCK}
                    </span>
                  </div>
                  <div className="hold-dots">
                    {Array.from({ length: FRAMES_TO_LOCK }).map((_, i) => (
                      <span key={i} className={`hold-step ${i < holdCount ? "filled" : ""}`} />
                    ))}
                  </div>
                </div>
              </div>
            </div>

            <div className="threshold-control">
              <div className="threshold-header">
                <label htmlFor="threshold">Required Confidence</label>
                <strong>{threshold}%</strong>
              </div>
              <input
                id="threshold"
                type="range"
                min="40"
                max="90"
                step="5"
                value={threshold}
                onChange={(e) => setThreshold(Number(e.target.value))}
              />
              <div className="threshold-hints">
                <span>40% (More forgiving)</span>
                <span>90% (Very strict)</span>
              </div>
            </div>
          </div>

          <div className="panel sentence-panel">
            <div className="panel-header">
              <div>
                <h2>3. Your Sentence</h2>
                <p className="panel-sub">Edit, copy, or listen to your recognized text</p>
              </div>
            </div>

            <textarea
              className="sentence-input"
              aria-label="Generated sentence"
              placeholder="Recognized letters will appear here..."
              value={sentence}
              onChange={(e) => setSentence(e.target.value)}
            />

            <div className="sentence-actions">
              <div className="action-group">
                <button className="btn-secondary" onClick={addSpace}>
                  <Icon name="plus" size={15} /> Space
                </button>
                <button className="btn-secondary" onClick={backspace} title="Backspace">
                  <Icon name="back" size={15} /> Backspace
                </button>
                <button className="btn-secondary" onClick={clear} title="Clear sentence">
                  <Icon name="trash" size={15} /> Clear
                </button>
              </div>
              <div className="action-group">
                <button className="btn-secondary" onClick={copy} disabled={!sentence}>
                  <Icon name="copy" size={15} /> Copy
                </button>
                <button className="btn-secondary" onClick={speak} disabled={!sentence}>
                  <Icon name="sound" size={15} /> Speak
                </button>
              </div>
            </div>
          </div>

          <div className="panel history-panel">
            <div className="panel-header">
              <div>
                <h2>Recent Predictions</h2>
                <p className="panel-sub">Review recognized letters &amp; confidence scores</p>
              </div>
              <button className="link-btn" onClick={clearHistory} disabled={!history.length}>
                Clear
              </button>
            </div>

            {history.length ? (
              <div className="history-list">
                {history.slice(0, 6).map((item, i) => (
                  <div className="history-item" key={`${item.time}-${i}`}>
                    <span className="history-badge">{item.label === " " ? "␣" : item.label}</span>
                    <span className="history-conf">{Math.round(item.confidence * 100)}% confidence</span>
                    <span className="history-time">
                      {new Date(item.time).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" })}
                    </span>
                  </div>
                ))}
              </div>
            ) : (
              <p className="history-empty">No letters recognized yet. Start the camera and hold a sign.</p>
            )}
          </div>
        </section>
      </main>

      {toast && (
        <div className="toast" role="status">
          <Icon name="check" size={16} />
          <span>{toast}</span>
        </div>
      )}
    </div>
  );
}
