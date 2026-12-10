import { test } from "node:test";
import assert from "node:assert/strict";
import { SmoothingWindow } from "../app/lib/smoothing.ts";
import { applySuggestion, currentWord, editDistance, suggest } from "../app/lib/words.ts";

test("smoothing averages away a single flickering frame", () => {
  const w = new SmoothingWindow(5);
  for (const p of [{ A: 0.8, B: 0.1 }, { A: 0.7, B: 0.2 }, { B: 0.6, A: 0.3 }, { A: 0.75, B: 0.15 }]) w.push(p);
  const s = w.summary()!;
  assert.equal(s.label, "A");
  assert.equal(s.stable, 3);
  assert.ok(s.confidence > 0.5 && s.confidence < 0.8);
});

test("smoothing window drops old frames and clears", () => {
  const w = new SmoothingWindow(3);
  for (let i = 0; i < 10; i++) w.push({ C: 1 });
  assert.equal(w.length, 3);
  w.clear();
  assert.equal(w.summary(), null);
});

test("smoothing missing labels count as zero", () => {
  const w = new SmoothingWindow(2);
  w.push({ A: 1 });
  w.push({ B: 1 });
  const s = w.summary()!;
  assert.equal(s.top.length, 2);
  assert.ok(Math.abs(s.top[0].p - 0.5) < 1e-9);
});

test("edit distance", () => {
  assert.equal(editDistance("HELO", "HELLO"), 1);
  assert.equal(editDistance("", "ABC"), 3);
  assert.equal(editDistance("SAME", "SAME"), 0);
  assert.equal(editDistance("THNAK", "THANK"), 1);
});

test("suggestions complete and correct words", () => {
  assert.ok(suggest("HEL").includes("HELLO"));
  assert.ok(suggest("HELO").includes("HELLO"));
  assert.ok(suggest("THNAK").includes("THANK"));
  assert.deepEqual(suggest("H"), []);
  assert.ok(!suggest("HELLO").includes("HELLO"), "exact match is not suggested");
});

test("current word and applying a suggestion", () => {
  assert.equal(currentWord("HI HEL"), "HEL");
  assert.equal(currentWord("HI "), "");
  assert.equal(applySuggestion("HI HEL", "HELLO"), "HI HELLO ");
});
