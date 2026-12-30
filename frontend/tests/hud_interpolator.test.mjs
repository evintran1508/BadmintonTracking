import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import { createCanvas } from "@napi-rs/canvas";
import {
  samplePlayerAtTime,
  sampleShuttleAtTime,
  sampleShuttleRibbon,
} from "../src/lib/hudInterpolator.ts";
import { renderHudFrame } from "../dist/hudRenderer.mjs";

const mockDoc = JSON.parse(fs.readFileSync(new URL("../../fixtures/mock_match.json", import.meta.url), "utf-8"));

test("sub-frame Catmull-Rom interpolation returns smooth midpoints and ribbons", () => {
  const s0 = sampleShuttleAtTime(mockDoc.frames, 90);
  const sMid = sampleShuttleAtTime(mockDoc.frames, 90.5);
  const s1 = sampleShuttleAtTime(mockDoc.frames, 91);
  assert.ok(s0 && sMid && s1);
  const distSpan = Math.hypot(s1.x - s0.x, s1.y - s0.y);
  const distHalf = Math.hypot(sMid.x - s0.x, sMid.y - s0.y);
  assert.ok(distHalf > 0 && distHalf < distSpan + 2.0, `Expected smooth midpoint between frames: ${distHalf} vs ${distSpan}`);

  const ribbon = sampleShuttleRibbon(mockDoc.frames, 90.5, 12, 4);
  assert.ok(ribbon.length >= 10, "Ribbon should contain subdivided curve samples");
  assert.equal(ribbon[ribbon.length - 1].t, 1.0);
  assert.ok(ribbon[0].t <= ribbon[1].t);

  const pMid = samplePlayerAtTime(mockDoc.frames, "p1", 90.5);
  assert.ok(pMid?.footPx);
  assert.ok(pMid?.posePx && pMid.posePx.length === 13);
});

test("renderHudFrame draws Game AR rings, pose skeleton & hides 2D court when uncalibrated", () => {
  const uncal = structuredClone(mockDoc);
  uncal.court.calibrated = false;
  uncal.court.homography_img_to_court = null;
  uncal.court.reproj_error_m = null;
  uncal.court.calib_points = [];
  for (const fr of uncal.frames) {
    for (const pf of Object.values(fr.players)) {
      pf.foot_court_m = null;
      pf.speed_mps = null;
      pf.dist_cum_m = null;
      pf.kcal_cum = null;
    }
  }
  for (const sh of uncal.shots) {
    sh.speed_kmh = null;
    sh.from_court_m = null;
    sh.to_court_m = null;
  }

  const canvas = createCanvas(390, 844);
  const ctx = canvas.getContext("2d");
  const stats = renderHudFrame(
    ctx,
    uncal,
    90,
    {
      topBar: true,
      footRings: true,
      playerTags: true,
      lockOn: true,
      poseSkeleton: true,
      moveTable: true,
      courtMap: true,
    },
    null,
    390,
    844,
    false,
    3.0,
    90.5
  );

  assert.ok(stats);
  assert.equal(stats.drawn.footRings, true, "Calibration-free AR foot rings must render");
  assert.equal(stats.drawn.playerTags, true, "Player tags must render");
  assert.equal(stats.drawn.lockOn, true, "Shuttle ribbon & reticle must render");
  assert.equal(stats.drawn.poseSkeleton, true, "AR Pose Skeleton must render when enabled");
  assert.equal(stats.drawn.courtMap, false, "2D court radar must hide when uncalibrated");
  assert.equal(stats.drawn.moveTable, true, "Relative movement & energy panel must stay visible on all videos");
  assert.equal(stats.drawn.distCalories, false, "Meter/kcal values must stay hidden when uncalibrated");
});

test("renderHudFrame shows measured meters even when the 2D court is not calibrated", () => {
  const doc = structuredClone(mockDoc);
  doc.court.calibrated = false;
  doc.court.homography_img_to_court = null;
  const canvas = createCanvas(854, 480);
  const stats = renderHudFrame(
    canvas.getContext("2d"),
    doc,
    90,
    { topBar: true, footRings: true, playerTags: true, lockOn: true, moveTable: true, courtMap: true },
    null,
    854,
    480,
    false,
    3.0,
    90.0
  );
  assert.ok(stats);
  assert.equal(stats.drawn.courtMap, false, "2D court must stay hidden without a trusted calibration");
  assert.equal(stats.drawn.distCalories, true, "Measured meters must show on every angle");
});

test("renderHudFrame triggers hero smashEffect only on Smash and renders colored label on Clear", () => {
  const docSmash = structuredClone(mockDoc);
  docSmash.shots = [{ ...docSmash.shots[0], frame: 85, shot_type: "Smash", speed_kmh: 220 }];
  const c1 = createCanvas(854, 480);
  const s1 = renderHudFrame(
    c1.getContext("2d"),
    docSmash,
    90,
    { topBar: true, footRings: true, playerTags: true, lockOn: true, moveTable: true, courtMap: false },
    null,
    854,
    480,
    false,
    3.0,
    90.0
  );
  assert.ok(s1);
  assert.equal(s1.drawn.smashEffect, true, "Smash must trigger hero smashEffect");
  assert.equal(s1.drawn.shotType, true);

  const docClear = structuredClone(mockDoc);
  docClear.shots = [{ ...docClear.shots[0], frame: 85, shot_type: "Clear", speed_kmh: 110 }];
  const c2 = createCanvas(854, 480);
  const s2 = renderHudFrame(
    c2.getContext("2d"),
    docClear,
    90,
    { topBar: true, footRings: true, playerTags: true, lockOn: true, moveTable: true, courtMap: false },
    null,
    854,
    480,
    false,
    3.0,
    90.0
  );
  assert.ok(s2);
  assert.equal(s2.drawn.shotType, true, "Clear must render shot type label");
  assert.equal(s2.drawn.smashEffect, false, "Non-Smash shots must not trigger hero smashEffect");
});
