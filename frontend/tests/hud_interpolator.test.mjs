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
  assert.equal(stats.drawn.moveTable, false, "Meter/kcal table must hide when uncalibrated");
});
