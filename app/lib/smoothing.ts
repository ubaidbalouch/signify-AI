export type Probs = Record<string, number>;

export type Summary = {
  label: string;
  confidence: number;
  /** How many recent frames individually agree with the averaged winner. */
  stable: number;
  frames: number;
  top: { label: string; p: number }[];
};

const argmax = (p: Probs): string => {
  let best = "";
  let bestP = -1;
  for (const [label, v] of Object.entries(p)) {
    if (v > bestP) {
      best = label;
      bestP = v;
    }
  }
  return best;
};

/**
 * Rolling average of per-frame letter probabilities. Averaging before deciding removes the
 * flicker that comes from judging each webcam frame on its own.
 */
export class SmoothingWindow {
  private frames: Probs[] = [];
  private readonly size: number;

  constructor(size = 5) {
    this.size = size;
  }

  push(probs: Probs): void {
    this.frames.push(probs);
    if (this.frames.length > this.size) this.frames.shift();
  }

  clear(): void {
    this.frames = [];
  }

  get length(): number {
    return this.frames.length;
  }

  summary(): Summary | null {
    if (!this.frames.length) return null;
    const total: Probs = {};
    for (const f of this.frames) {
      for (const [label, v] of Object.entries(f)) total[label] = (total[label] ?? 0) + v;
    }
    const n = this.frames.length;
    const top = Object.entries(total)
      .map(([label, v]) => ({ label, p: v / n }))
      .sort((a, b) => b.p - a.p);
    if (!top.length) return null;
    const label = top[0].label;
    return {
      label,
      confidence: top[0].p,
      stable: this.frames.filter((f) => argmax(f) === label).length,
      frames: n,
      top: top.slice(0, 3),
    };
  }
}
