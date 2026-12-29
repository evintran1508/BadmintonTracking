import fs from "node:fs";
import path from "node:path";
import { spawn } from "node:child_process";
import { once } from "node:events";
import { fileURLToPath } from "node:url";
import { createCanvas } from "@napi-rs/canvas";
import { renderHudFrame } from "../dist/hudRenderer.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "../..");

function parseArgs(argv) {
  const args = {};
  for (let i = 2; i < argv.length; i += 2) {
    const key = argv[i]?.replace(/^--/, "");
    const val = argv[i + 1];
    if (key && val !== undefined) args[key] = val;
  }
  return args;
}

function findFfmpeg() {
  const exe = process.platform === "win32" ? "ffmpeg.exe" : "ffmpeg";
  const toolsDir = path.join(ROOT, "tools", "ffmpeg");
  if (fs.existsSync(toolsDir)) {
    const stack = [toolsDir];
    while (stack.length > 0) {
      const dir = stack.pop();
      for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
        const full = path.join(dir, entry.name);
        if (entry.isDirectory()) stack.push(full);
        else if (entry.isFile() && entry.name.toLowerCase() === exe) return full;
      }
    }
  }
  return exe;
}

async function main() {
  const args = parseArgs(process.argv);
  const videoPath = path.resolve(args.video || "");
  const matchPath = path.resolve(args.match || "");
  const outPath = path.resolve(args.out || "");
  const layers = args.layers ? JSON.parse(args.layers) : {};

  if (!fs.existsSync(videoPath)) throw new Error(`Video not found: ${videoPath}`);
  if (!fs.existsSync(matchPath)) throw new Error(`Match JSON not found: ${matchPath}`);

  const matchDoc = JSON.parse(fs.readFileSync(matchPath, "utf-8"));
  const vw = Number(matchDoc.video?.width || 1280);
  const vh = Number(matchDoc.video?.height || 720);
  const fps = Number(matchDoc.video?.fps || 30);
  const startFrame = Math.max(0, Number(matchDoc.video?.start_frame || 0));
  const totalFrames = (matchDoc.frames || []).length;
  if (totalFrames < 1) throw new Error("No frames in match.json");

  const outW = vw - (vw % 2);
  const outH = vh - (vh % 2);
  fs.mkdirSync(path.dirname(outPath), { recursive: true });
  const tmpOut = `${outPath}.tmp.mp4`;

  const ffmpegBin = findFfmpeg();
  const ffArgs = ["-y", "-i", videoPath];
  if (startFrame > 0) {
    ffArgs.push("-ss", (startFrame / fps).toFixed(4));
  }
  ffArgs.push(
    "-f",
    "rawvideo",
    "-pix_fmt",
    "rgba",
    "-s",
    `${outW}x${outH}`,
    "-r",
    String(fps),
    "-i",
    "pipe:0",
    "-filter_complex",
    `[0:v]scale=${outW}:${outH},fps=${fps}[v0];[v0][1:v]overlay=0:0:eof_action=pass[vout]`,
    "-map",
    "[vout]",
    "-map",
    "0:a?",
    "-c:v",
    "libx264",
    "-preset",
    "fast",
    "-crf",
    "20",
    "-pix_fmt",
    "yuv420p",
    "-movflags",
    "+faststart",
    "-c:a",
    "aac",
    "-b:a",
    "128k",
    "-frames:v",
    String(totalFrames),
    tmpOut
  );

  const ff = spawn(ffmpegBin, ffArgs, { stdio: ["pipe", "ignore", "pipe"] });
  let ffErr = "";
  ff.stderr.on("data", (d) => {
    ffErr = (ffErr + d.toString()).slice(-4096);
  });

  const canvas = createCanvas(outW, outH);
  const ctx = canvas.getContext("2d");
  let lastPct = -1;

  for (let i = 0; i < totalFrames; i++) {
    ctx.clearRect(0, 0, outW, outH);
    renderHudFrame(ctx, matchDoc, i, layers, null, outW, outH, true);
    const rgba = canvas.data();
    if (!ff.stdin.write(rgba)) {
      await once(ff.stdin, "drain");
    }
    const pct = Math.min(99, Math.round(((i + 1) * 100) / totalFrames));
    if (pct !== lastPct && (pct % 5 === 0 || i === totalFrames - 1)) {
      lastPct = pct;
      console.log(`PROGRESS:${pct}`);
    }
  }

  ff.stdin.end();
  const [code] = await once(ff, "close");
  if (code !== 0 || !fs.existsSync(tmpOut)) {
    throw new Error(`FFmpeg export failed (code=${code}): ${ffErr.slice(-400)}`);
  }
  fs.renameSync(tmpOut, outPath);
  console.log("PROGRESS:100");
}

main().catch((err) => {
  console.error(String(err?.stack || err));
  process.exit(1);
});
