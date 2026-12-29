import test from "node:test";
import assert from "node:assert/strict";
import {
  ANCHOR_OUTSIDE_MESSAGE,
  DURATION_LIMIT_MESSAGE,
  MAX_UPLOAD_BYTES,
  MAX_UPLOAD_MB,
  MAX_VIDEO_DURATION_MIN,
  MAX_VIDEO_DURATION_SEC,
  UPLOAD_SIZE_LIMIT_MESSAGE,
  isAnchorOutsideRange,
  workflowErrorMessage,
} from "../workflow.mjs";

test("shared upload limits match 300 MB and 15 minutes", () => {
  assert.equal(MAX_UPLOAD_MB, 300);
  assert.equal(MAX_UPLOAD_BYTES, 300 * 1024 * 1024);
  assert.equal(MAX_VIDEO_DURATION_MIN, 15);
  assert.equal(MAX_VIDEO_DURATION_SEC, 900);
});

test("analysis range ends immediately before start plus frame count", () => {
  assert.equal(isAnchorOutsideRange(10, 10, 20), false);
  assert.equal(isAnchorOutsideRange(29, 10, 20), false);
  assert.equal(isAnchorOutsideRange(30, 10, 20), true);
  assert.equal(isAnchorOutsideRange(9, 10, 20), true);
  assert.equal(isAnchorOutsideRange(100, 10, 0), false);
  assert.equal(isAnchorOutsideRange(null, 10, 20), false);
});

test("workflow errors show an action without exposing the Python traceback", () => {
  const trace = 'Traceback (most recent call last):\n  File "/kaggle/working/ai_core/pipeline.py", line 249\nValueError: ';
  assert.equal(workflowErrorMessage(trace + "Khung gán VĐV nằm ngoài đoạn phân tích", "Generic"), ANCHOR_OUTSIDE_MESSAGE);
  assert.equal(workflowErrorMessage("PermissionError: Video dài 1020.0s vượt giới hạn 900.0s", "Generic"), DURATION_LIMIT_MESSAGE);
  assert.equal(workflowErrorMessage("Video vượt quá giới hạn 300 MB", "Generic"), UPLOAD_SIZE_LIMIT_MESSAGE);
  assert.equal(workflowErrorMessage(trace + "unexpected internal details", "Generic"), "Generic");
  assert.match(workflowErrorMessage(new Error("ENOTFOUND"), "Generic"), /thử lại/i);
  assert.doesNotMatch(workflowErrorMessage(new Error("ENOTFOUND"), "Generic"), /Kaggle|Cell 4/i);
});
