import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { computeMatchAnalytics } from "../src/lib/matchAnalytics.ts";

test("Smash coverage excludes other strokes and unavailable speeds", () => {
  const doc = JSON.parse(readFileSync(new URL("../../fixtures/mock_match.json", import.meta.url)));
  const shot = doc.shots[0];
  doc.shots = [
    { ...shot, shot_type: "Smash", speed_kmh: 70 },
    { ...shot, idx: 2, shot_type: "Smash", speed_kmh: null },
    { ...shot, idx: 3, shot_type: "Clear", speed_kmh: 100 },
  ];
  const result = computeMatchAnalytics(doc);
  assert.equal(result.maxSmashKmh, 70);
  assert.equal(result.confidence.smashSpeed, "1/2 Smash có tốc độ ước tính");
  assert.equal(result.confidence.shuttleSpeed, "2/3 cú có tốc độ ước tính");
  for (const frame of doc.frames) frame.players = {};
  const missingTracks = computeMatchAnalytics(doc);
  assert.equal(missingTracks.confidence.contacts, "0/3 cú thấy cả cầu và người");
  assert.equal(missingTracks.confidence.movement, "Có vị trí ở 0% mẫu VĐV");
});
