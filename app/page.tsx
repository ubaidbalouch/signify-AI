"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import {
  Camera, Copy, Delete, Hand as HandIcon, History, Info, Play, Plus, Sparkles, Square, Trash2, Volume2, X, CircleDot,
} from "lucide-react";
import { toast } from "sonner";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Empty, EmptyDescription, EmptyHeader, EmptyMedia, EmptyTitle } from "@/components/ui/empty";
import { Field, FieldGroup, FieldLabel } from "@/components/ui/field";
import { Progress } from "@/components/ui/progress";
import { Select, SelectContent, SelectGroup, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Separator } from "@/components/ui/separator";
import { Slider } from "@/components/ui/slider";
import { Spinner } from "@/components/ui/spinner";
import { Textarea } from "@/components/ui/textarea";
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group";
import { cn } from "@/lib/utils";
import { SmoothingWindow } from "./lib/smoothing";
import { applySuggestion, currentWord, suggest } from "./lib/words";

type HandInfo = { side: "Left" | "Right"; selected: boolean; landmarks: [number, number][] };
type HandPreference = "auto" | "right" | "left";
type RankedLabel = { label: string; p: number };

type Prediction = {
  label: string;
  confidence: number;
  detected: boolean;
  model_ready: boolean;
  hand_present?: boolean;
  hand_count?: number;
  selected_side?: "Left" | "Right";
  hands?: HandInfo[];
  top?: RankedLabel[];
  probs?: Record<string, number>;
  source?: string;
  message?: string;
};

type HistoryItem = {
  label: string;
  time: number;
  confidence: number;
};

const API = process.env.NEXT_PUBLIC_INFERENCE_URL?.replace(/\/$/, "") || "http://localhost:8000";
const FRAMES_TO_LOCK = 3;
const SMOOTHING_FRAMES = 5;
const BURST_FRAMES = 20;
const SAMPLE_LABELS = [..."ABCDEFGHIJKLMNOPQRSTUVWXYZ", "space"];
const HAND_BONES: [number, number][] = [
  [0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [17, 18], [18, 19], [19, 20], [0, 17],
];

export default function Home() {
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const overlayRef = useRef<HTMLCanvasElement>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const busyRef = useRef(false);
  const activeRef = useRef(false);

  const [threshold, setThreshold] = useState(50);
  const thresholdRef = useRef(threshold);
  thresholdRef.current = threshold;

  const [handPref, setHandPref] = useState<HandPreference>("auto");
  const handPrefRef = useRef<HandPreference>("auto");
  handPrefRef.current = handPref;
  const stickyRef = useRef<string | null>(null);
  const windowRef = useRef(new SmoothingWindow(SMOOTHING_FRAMES));

  const armedRef = useRef(true);
  const lastEmittedLabelRef = useRef("");

  const [cameraOn, setCameraOn] = useState(false);
  const [handPresent, setHandPresent] = useState(false);
  const [handCount, setHandCount] = useState(0);
  const [selectedSide, setSelectedSide] = useState<string>("");
  const [landmarkModel, setLandmarkModel] = useState(false);
  const [collectionEnabled, setCollectionEnabled] = useState(false);
  const [recordLabel, setRecordLabel] = useState("A");
  const [recordCondition, setRecordCondition] = useState("single");
  const [recording, setRecording] = useState(0);
  const [recordedTotal, setRecordedTotal] = useState(0);
  const [holdCount, setHoldCount] = useState(0);
  const [status, setStatus] = useState("Camera is off");
  const [errorMsg, setErrorMsg] = useState("");
  const [modelReady, setModelReady] = useState<boolean | null>(null);
  const [prediction, setPrediction] = useState<Prediction | null>(null);
  const [sentence, setSentence] = useState("");
  const [history, setHistory] = useState<HistoryItem[]>([]);
  const setToast = (message: string) => toast.success(message);

  useEffect(() => {
    try {
      setHistory(JSON.parse(localStorage.getItem("signify-history") || "[]"));
    } catch {
      setHistory([]);
    }
    const savedPref = localStorage.getItem("signify-hand");
    if (savedPref === "left" || savedPref === "right" || savedPref === "auto") setHandPref(savedPref);
    fetch(`${API}/health`)
      .then((r) => r.json())
      .then((d) => {
        setModelReady(Boolean(d.model_ready));
        setLandmarkModel(Boolean(d.landmark_model));
        setCollectionEnabled(Boolean(d.collection_enabled));
      })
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
    localStorage.setItem("signify-hand", handPref);
    stickyRef.current = null;
  }, [handPref]);

  const stopCamera = useCallback(() => {
    activeRef.current = false;
    streamRef.current?.getTracks().forEach((track) => track.stop());
    streamRef.current = null;
    if (videoRef.current) videoRef.current.srcObject = null;
    windowRef.current.clear();
    stickyRef.current = null;
    armedRef.current = true;
    lastEmittedLabelRef.current = "";
    overlayRef.current?.getContext("2d")?.clearRect(0, 0, overlayRef.current.width, overlayRef.current.height);
    setCameraOn(false);
    setHandPresent(false);
    setHandCount(0);
    setSelectedSide("");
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

  const grabFrame = (): string | null => {
    const video = videoRef.current;
    const canvas = canvasRef.current;
    const ctx = canvas?.getContext("2d");
    if (!video || !canvas || !ctx || video.readyState < 2) return null;
    const vw = video.videoWidth || 640;
    const vh = video.videoHeight || 480;
    const scale = Math.min(1, 640 / Math.max(vw, vh));
    canvas.width = Math.round(vw * scale);
    canvas.height = Math.round(vh * scale);
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    return canvas.toDataURL("image/jpeg", 0.85);
  };

  const drawOverlay = (hands: HandInfo[]) => {
    const canvas = overlayRef.current;
    const video = videoRef.current;
    if (!canvas || !video) return;
    const box = canvas.parentElement;
    const W = box?.clientWidth || 640;
    const H = box?.clientHeight || 480;
    if (canvas.width !== W || canvas.height !== H) {
      canvas.width = W;
      canvas.height = H;
    }
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.clearRect(0, 0, W, H);
    // The video fills its box with object-fit: cover; map landmarks through the same crop.
    const vw = video.videoWidth || W;
    const vh = video.videoHeight || H;
    const scale = Math.max(W / vw, H / vh);
    const ox = (W - vw * scale) / 2;
    const oy = (H - vh * scale) / 2;
    const at = ([x, y]: [number, number]) => [x * vw * scale + ox, y * vh * scale + oy] as const;

    const css = getComputedStyle(document.documentElement);
    const themeColor = (name: string) => `hsl(${css.getPropertyValue(name).trim()})`;
    for (const hand of hands) {
      const color = hand.selected ? themeColor("--foreground") : themeColor("--muted-foreground");
      ctx.strokeStyle = color;
      ctx.fillStyle = color;
      ctx.lineWidth = hand.selected ? 3 : 2;
      ctx.globalAlpha = hand.selected ? 0.95 : 0.55;
      ctx.setLineDash(hand.selected ? [] : [5, 5]);
      ctx.beginPath();
      for (const [a, b] of HAND_BONES) {
        const [x1, y1] = at(hand.landmarks[a]);
        const [x2, y2] = at(hand.landmarks[b]);
        ctx.moveTo(x1, y1);
        ctx.lineTo(x2, y2);
      }
      ctx.stroke();
      for (const lm of hand.landmarks) {
        const [x, y] = at(lm);
        ctx.beginPath();
        ctx.arc(x, y, hand.selected ? 3.5 : 2.5, 0, Math.PI * 2);
        ctx.fill();
      }
    }
    ctx.globalAlpha = 1;
    ctx.setLineDash([]);
  };

  const requestBody = (image: string) => ({
    image,
    hand: handPrefRef.current,
    sticky: stickyRef.current,
    mirrored: false,
  });

  const showLetter = (label: string) => (label === " " ? "Space" : label);

  const inferLoop = async () => {
    while (activeRef.current) {
      if (!busyRef.current && videoRef.current && videoRef.current.readyState >= 2) {
        busyRef.current = true;
        try {
          const image = grabFrame();
          if (image) {
            const response = await fetch(`${API}/predict`, {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify(requestBody(image)),
            });
            if (!response.ok) {
              const body = await response.json().catch(() => ({}));
              throw new Error(body.detail || "Inference service returned an error.");
            }
            if (!activeRef.current) break;

            const result = (await response.json()) as Prediction;
            setModelReady(result.model_ready);
            setHandPresent(Boolean(result.hand_present));
            setHandCount(result.hand_count ?? 0);
            drawOverlay(result.hands ?? []);

            const hasProbs = Boolean(result.probs && Object.keys(result.probs).length);
            if (!result.hand_present || !hasProbs) {
              windowRef.current.clear();
              setHoldCount(0);
              setPrediction(null);
              setSelectedSide("");
              if (result.hand_present === false) {
                armedRef.current = true;
                lastEmittedLabelRef.current = "";
                stickyRef.current = null;
                setStatus("No hand detected — place your hand in the frame");
              } else {
                setStatus(result.message || "Hold a clear ASL letter sign");
              }
            } else {
              stickyRef.current = result.selected_side ?? stickyRef.current;
              setSelectedSide(result.selected_side ?? "");
              windowRef.current.push(result.probs as Record<string, number>);
              const sum = windowRef.current.summary();
              if (sum) {
                setPrediction({ ...result, label: sum.label, confidence: sum.confidence, top: sum.top });
                const minConf = thresholdRef.current / 100;
                const name = showLetter(sum.label);
                if (sum.confidence >= minConf) {
                  setHoldCount(Math.min(FRAMES_TO_LOCK, sum.stable));
                  if (sum.label !== lastEmittedLabelRef.current) armedRef.current = true;

                  if (sum.stable >= FRAMES_TO_LOCK && armedRef.current) {
                    setSentence((cur) => cur + sum.label);
                    setHistory((h) => [{ label: sum.label, confidence: sum.confidence, time: Date.now() }, ...h].slice(0, 30));
                    lastEmittedLabelRef.current = sum.label;
                    armedRef.current = false;
                    setStatus(`Added "${name}" to sentence`);
                  } else if (!armedRef.current) {
                    setStatus(`Showing "${name}" — change sign or lower hand to repeat`);
                  } else {
                    setStatus(`Hold steady (${Math.min(FRAMES_TO_LOCK, sum.stable)}/${FRAMES_TO_LOCK})`);
                  }
                } else {
                  setHoldCount(0);
                  setStatus(`Seeing "${name}" (${Math.round(sum.confidence * 100)}%) — below ${thresholdRef.current}% threshold`);
                }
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
      await new Promise((resolve) => window.setTimeout(resolve, 120));
    }
  };

  const recordBurst = async () => {
    if (!cameraOn || recording) return;
    const session = `${recordLabel}-${Date.now().toString(36)}`;
    let saved = 0;
    setRecording(BURST_FRAMES);
    for (let i = 0; i < BURST_FRAMES && activeRef.current; i++) {
      // Wait for the live loop's request so both never use the shared canvas at once.
      while (busyRef.current) await new Promise((r) => window.setTimeout(r, 20));
      busyRef.current = true;
      try {
        const image = grabFrame();
        if (image) {
          const res = await fetch(`${API}/sample`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ ...requestBody(image), label: recordLabel, condition: recordCondition, session }),
          });
          const body = await res.json().catch(() => ({}));
          if (!res.ok) throw new Error(body.detail || "Could not record sample");
          if (body.saved) {
            saved += 1;
            setRecordedTotal(body.total_samples ?? 0);
          }
        }
      } catch (e) {
        setErrorMsg(e instanceof Error ? e.message : "Could not record sample");
        break;
      } finally {
        busyRef.current = false;
      }
      setRecording(BURST_FRAMES - i - 1);
      await new Promise((r) => window.setTimeout(r, 120));
    }
    setRecording(0);
    setToast(`Recorded ${saved} sample${saved === 1 ? "" : "s"} for "${showLetter(recordLabel === "space" ? " " : recordLabel)}"`);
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

  const suggestions = suggest(currentWord(sentence));
  const displayLabel = prediction?.label === " " ? "SPACE" : prediction?.label || "—";
  const confPct = prediction ? Math.round(prediction.confidence * 100) : 0;
  const meetsThreshold = Boolean(prediction && confPct >= threshold);

  const locked = Boolean(meetsThreshold);

  return (
    <div className="mx-auto w-full max-w-6xl px-4 pb-12 pt-6 sm:px-6">
      <header className="mb-6 flex flex-wrap items-center justify-between gap-4">
        <div className="flex items-center gap-3">
          <span className="flex size-10 items-center justify-center rounded-lg bg-primary text-primary-foreground">
            <HandIcon />
          </span>
          <div className="flex flex-col">
            <h1 className="text-lg font-semibold tracking-tight">Signify AI</h1>
            <p className="text-sm text-muted-foreground">ASL letter recognition studio</p>
          </div>
        </div>
        <Badge className="gap-1.5" variant={modelReady === false ? "destructive" : modelReady === true ? "secondary" : "outline"}>
          {modelReady === null && <Spinner data-icon="inline-start" />}
          {modelReady === true ? "AI model ready" : modelReady === false ? "Backend offline" : "Checking model"}
        </Badge>
      </header>

      <main className="grid gap-6 lg:grid-cols-2">
        {/* ---------- Camera ---------- */}
        <Card className="h-fit">
          <CardHeader>
            <div className="flex items-start justify-between gap-4">
              <div className="flex flex-col gap-1.5">
                <CardTitle>Camera</CardTitle>
                <CardDescription>
                  Spell with one hand. A second hand in view is tracked but ignored for letters.
                </CardDescription>
              </div>
              <Badge variant={cameraOn && handPresent ? "default" : "outline"}>
                {cameraOn ? (handPresent ? (handCount > 1 ? "2 hands detected" : "Hand detected") : "Live") : "Standby"}
              </Badge>
            </div>
          </CardHeader>
          <CardContent className="flex flex-col gap-4">
            <div className="relative aspect-[4/3] overflow-hidden rounded-lg border bg-muted">
              <video
                ref={videoRef}
                playsInline
                muted
                className={cn("size-full -scale-x-100 object-cover transition-opacity", cameraOn ? "opacity-100" : "opacity-0")}
              />
              <canvas ref={canvasRef} className="hidden" />
              <canvas ref={overlayRef} className="pointer-events-none absolute inset-0 size-full -scale-x-100" />

              {cameraOn && (
                <div
                  className={cn(
                    "pointer-events-none absolute inset-x-[20%] inset-y-[14%] flex items-end justify-center rounded-xl border-2 border-dashed pb-2 transition-colors",
                    handPresent ? "border-foreground/60" : "border-muted-foreground/40"
                  )}
                >
                  <Badge variant="secondary">{handPresent ? "Hand in view" : "Center your hand here"}</Badge>
                </div>
              )}

              {cameraOn && handCount > 1 && (
                <Badge variant="secondary" className="absolute left-1/2 top-3 -translate-x-1/2 whitespace-nowrap">
                  {handCount} hands in view. Reading your {selectedSide.toLowerCase()} hand
                </Badge>
              )}

              {!cameraOn && (
                <Empty className="absolute inset-0">
                  <EmptyHeader>
                    <EmptyMedia variant="icon">
                      <Camera />
                    </EmptyMedia>
                    <EmptyTitle>Camera is off</EmptyTitle>
                    <EmptyDescription>Start the camera to begin recognizing ASL letters.</EmptyDescription>
                  </EmptyHeader>
                </Empty>
              )}
            </div>

            <div className="flex flex-wrap items-center gap-3">
              <Button variant={cameraOn ? "destructive" : "default"} onClick={cameraOn ? stopCamera : startCamera}>
                {cameraOn ? <Square data-icon="inline-start" /> : <Play data-icon="inline-start" />}
                {cameraOn ? "Stop camera" : "Start camera"}
              </Button>
              <span className="text-sm text-muted-foreground" aria-live="polite">
                {status}
              </span>
            </div>

            <Field orientation="horizontal">
              <FieldLabel>Signing hand</FieldLabel>
              <ToggleGroup
                type="single"
                variant="outline"
                size="sm"
                value={handPref}
                onValueChange={(v) => v && setHandPref(v as HandPreference)}
                aria-label="Signing hand"
              >
                <ToggleGroupItem value="auto">Auto</ToggleGroupItem>
                <ToggleGroupItem value="right">Right</ToggleGroupItem>
                <ToggleGroupItem value="left">Left</ToggleGroupItem>
              </ToggleGroup>
            </Field>

            {errorMsg && (
              <Alert variant="destructive" className="relative pr-10">
                <Info />
                <AlertTitle>Recognition paused</AlertTitle>
                <AlertDescription>{errorMsg}</AlertDescription>
                <Button
                  variant="ghost"
                  size="icon"
                  className="absolute right-2 top-2 size-7"
                  onClick={() => setErrorMsg("")}
                  aria-label="Dismiss error"
                >
                  <X />
                </Button>
              </Alert>
            )}

            <Separator />

            <div className="grid gap-3 sm:grid-cols-3">
              {[
                ["Good lighting", "Face a light source so fingers are clearly visible."],
                ["Hold steady", `Keep a sign steady for about half a second (${FRAMES_TO_LOCK} frames) to add it.`],
                ["Repeat letters", "Lower your hand or switch signs to type the same letter twice."],
              ].map(([title, text]) => (
                <div key={title} className="flex flex-col gap-1 rounded-lg border p-3">
                  <p className="text-sm font-medium">{title}</p>
                  <p className="text-xs text-muted-foreground">{text}</p>
                </div>
              ))}
            </div>
          </CardContent>
        </Card>

        {/* ---------- Right column ---------- */}
        <div className="flex flex-col gap-6">
          <Card>
            <CardHeader>
              <div className="flex items-start justify-between gap-4">
                <div className="flex flex-col gap-1.5">
                  <CardTitle>Live prediction</CardTitle>
                  <CardDescription>Real-time sign and confidence</CardDescription>
                </div>
                {prediction && <Badge variant={locked ? "default" : "secondary"}>{confPct}% match</Badge>}
              </div>
            </CardHeader>
            <CardContent className="flex flex-col gap-5">
              <div className="flex items-center gap-5">
                <div
                  className={cn(
                    "flex size-28 shrink-0 items-center justify-center rounded-xl border font-semibold transition-colors",
                    displayLabel.length > 1 ? "text-2xl" : "text-6xl",
                    locked && "border-primary bg-primary text-primary-foreground",
                    !locked && prediction && "border-dashed border-foreground/50 bg-muted",
                    !prediction && "bg-muted text-muted-foreground"
                  )}
                  aria-live="polite"
                >
                  {displayLabel}
                </div>

                <div className="flex min-w-0 flex-1 flex-col gap-3">
                  <p className="text-sm font-medium">
                    {!cameraOn
                      ? "Start the camera to begin"
                      : !handPresent
                      ? "Waiting for your hand"
                      : locked
                      ? `Recognized “${displayLabel}”`
                      : prediction
                      ? `Possible “${displayLabel}” (${confPct}%)`
                      : "Adjust hand angle for a clearer sign"}
                  </p>

                  <div className="flex flex-col gap-1.5">
                    <div className="flex justify-between text-xs text-muted-foreground">
                      <span>Confidence</span>
                      <span>{prediction ? `${confPct}%` : "0%"}</span>
                    </div>
                    <Progress value={confPct} className="h-2" />
                  </div>

                  <div className="flex flex-col gap-1.5">
                    <div className="flex justify-between text-xs text-muted-foreground">
                      <span>Steady hold</span>
                      <span>{holdCount} / {FRAMES_TO_LOCK}</span>
                    </div>
                    <div className="flex gap-1.5">
                      {Array.from({ length: FRAMES_TO_LOCK }).map((_, i) => (
                        <span key={i} className={cn("h-2 flex-1 rounded-full transition-colors", i < holdCount ? "bg-primary" : "bg-muted")} />
                      ))}
                    </div>
                  </div>
                </div>
              </div>

              {prediction?.top && prediction.top.length > 0 && (
                <div className="flex flex-wrap items-center gap-2" aria-label="Top guesses">
                  {prediction.top.map((t, idx) => (
                    <Badge key={t.label} variant={idx === 0 ? "default" : "secondary"}>
                      {t.label === " " ? "␣" : t.label} {Math.round(t.p * 100)}%
                    </Badge>
                  ))}
                  <span className="ml-auto flex items-center gap-1 text-xs text-muted-foreground">
                    <Sparkles className="size-3" />
                    {landmarkModel ? "landmark + image model" : "image model"}
                  </span>
                </div>
              )}

              <Separator />

              <Field>
                <div className="flex items-center justify-between">
                  <FieldLabel htmlFor="threshold">Required confidence</FieldLabel>
                  <span className="text-sm font-medium">{threshold}%</span>
                </div>
                <Slider id="threshold" min={40} max={90} step={5} value={[threshold]} onValueChange={([v]) => setThreshold(v)} />
                <div className="flex justify-between text-xs text-muted-foreground">
                  <span>40% (more forgiving)</span>
                  <span>90% (very strict)</span>
                </div>
              </Field>
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <div className="flex flex-col gap-1.5">
                <CardTitle>Your sentence</CardTitle>
                <CardDescription>Edit, copy, or listen to your recognized text</CardDescription>
              </div>
            </CardHeader>
            <CardContent className="flex flex-col gap-3">
              <Textarea
                className="min-h-28 resize-y text-base"
                aria-label="Generated sentence"
                placeholder="Recognized letters will appear here..."
                value={sentence}
                onChange={(e) => setSentence(e.target.value)}
              />

              {suggestions.length > 0 && (
                <div className="flex flex-wrap items-center gap-2" aria-label="Word suggestions">
                  <span className="text-xs text-muted-foreground">Did you mean</span>
                  {suggestions.map((w) => (
                    <Button key={w} size="sm" variant="outline" onClick={() => setSentence((cur) => applySuggestion(cur, w))}>
                      {w}
                    </Button>
                  ))}
                </div>
              )}

              <div className="flex flex-wrap justify-between gap-2">
                <div className="flex flex-wrap gap-2">
                  <Button variant="secondary" size="sm" onClick={addSpace}><Plus data-icon="inline-start" /> Space</Button>
                  <Button variant="secondary" size="sm" onClick={backspace}><Delete data-icon="inline-start" /> Backspace</Button>
                  <Button variant="secondary" size="sm" onClick={clear}><Trash2 data-icon="inline-start" /> Clear</Button>
                </div>
                <div className="flex flex-wrap gap-2">
                  <Button variant="outline" size="sm" onClick={copy} disabled={!sentence}><Copy data-icon="inline-start" /> Copy</Button>
                  <Button size="sm" onClick={speak} disabled={!sentence}><Volume2 data-icon="inline-start" /> Speak</Button>
                </div>
              </div>
            </CardContent>
          </Card>

          {collectionEnabled && (
            <Card>
              <CardHeader>
                <div className="flex items-start justify-between gap-4">
                  <div className="flex flex-col gap-1.5">
                    <CardTitle>Record training samples</CardTitle>
                    <CardDescription>Saves hand landmarks only (no images) to improve the model</CardDescription>
                  </div>
                  {recordedTotal > 0 && <Badge variant="secondary">{recordedTotal} saved</Badge>}
                </div>
              </CardHeader>
              <CardContent className="flex flex-col gap-3">
                <FieldGroup className="flex-row flex-wrap items-end">
                  <Field className="w-24">
                    <FieldLabel>Letter</FieldLabel>
                    <Select value={recordLabel} onValueChange={setRecordLabel}>
                      <SelectTrigger><SelectValue /></SelectTrigger>
                      <SelectContent>
                        <SelectGroup>
                          {SAMPLE_LABELS.map((l) => (
                            <SelectItem key={l} value={l}>{l === "space" ? "Space" : l}</SelectItem>
                          ))}
                        </SelectGroup>
                      </SelectContent>
                    </Select>
                  </Field>
                  <Field className="w-56">
                    <FieldLabel>Scene</FieldLabel>
                    <Select value={recordCondition} onValueChange={setRecordCondition}>
                      <SelectTrigger><SelectValue /></SelectTrigger>
                      <SelectContent>
                        <SelectGroup>
                          <SelectItem value="single">One hand only</SelectItem>
                          <SelectItem value="other_hand_visible">Other hand resting in view</SelectItem>
                          <SelectItem value="two_hand">Two-hand sign</SelectItem>
                        </SelectGroup>
                      </SelectContent>
                    </Select>
                  </Field>
                  <Button variant="secondary" onClick={recordBurst} disabled={!cameraOn || recording > 0}>
                    {recording > 0 ? <Spinner data-icon="inline-start" /> : <CircleDot data-icon="inline-start" />}
                    {recording > 0 ? `Recording ${recording}` : `Record ${BURST_FRAMES} frames`}
                  </Button>
                </FieldGroup>
                <p className="text-xs text-muted-foreground">
                  Start the camera, hold the sign and vary your hand angle slightly while recording. Aim for 20+ bursts per letter from different people and rooms.
                </p>
              </CardContent>
            </Card>
          )}

          <Card>
            <CardHeader>
              <div className="flex items-start justify-between gap-4">
                <div className="flex flex-col gap-1.5">
                  <CardTitle>Recent predictions</CardTitle>
                  <CardDescription>Recognized letters and confidence scores</CardDescription>
                </div>
                <Button variant="ghost" size="sm" onClick={clearHistory} disabled={!history.length}>Clear</Button>
              </div>
            </CardHeader>
            <CardContent>
              {history.length ? (
                <ul className="flex flex-col gap-2">
                  {history.slice(0, 6).map((item, i) => (
                    <li key={`${item.time}-${i}`} className="flex items-center gap-3 rounded-lg border px-3 py-2">
                      <Badge variant="secondary" className="size-7 justify-center">
                        {item.label === " " ? "␣" : item.label}
                      </Badge>
                      <span className="text-sm">{Math.round(item.confidence * 100)}% confidence</span>
                      <span className="ml-auto text-xs text-muted-foreground">
                        {new Date(item.time).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" })}
                      </span>
                    </li>
                  ))}
                </ul>
              ) : (
                <Empty className="border p-6 md:p-6">
                  <EmptyHeader>
                    <EmptyMedia variant="icon">
                      <History />
                    </EmptyMedia>
                    <EmptyTitle>No letters yet</EmptyTitle>
                    <EmptyDescription>Start the camera and hold a sign.</EmptyDescription>
                  </EmptyHeader>
                </Empty>
              )}
            </CardContent>
          </Card>
        </div>
      </main>
    </div>
  );
}
