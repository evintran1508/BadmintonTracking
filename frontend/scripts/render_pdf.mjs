import { chromium } from "playwright-core";
import fs from "node:fs";
import path from "node:path";

const CHROME_CANDIDATES = [
  process.env.CHROME_BIN,
  "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe",
  "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe",
  "/usr/bin/chromium",
  "/usr/bin/chromium-browser",
  "/usr/bin/google-chrome",
].filter(Boolean);

function findBrowser() {
  for (const p of CHROME_CANDIDATES) {
    if (fs.existsSync(p)) return p;
  }
  throw new Error("Không tìm thấy trình duyệt Chrome/Edge/Chromium để xuất PDF");
}

function parseArgs(argv) {
  const out = {};
  for (let i = 0; i < argv.length; i += 2) {
    const k = argv[i];
    const v = argv[i + 1];
    if (k && k.startsWith("--") && v !== undefined) {
      out[k.slice(2)] = v;
    }
  }
  return out;
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  const targetUrl = args.url;
  const htmlPath = args.html;
  const outPdf = args.out;
  if (!outPdf || (!targetUrl && !htmlPath)) {
    console.error("Usage: node render_pdf.mjs (--url <url> | --html <file>) --out <pdf>");
    process.exit(2);
  }

  fs.mkdirSync(path.dirname(path.resolve(outPdf)), { recursive: true });
  const browser = await chromium.launch({
    executablePath: findBrowser(),
    headless: true,
    args: ["--no-sandbox", "--disable-gpu"],
  });

  try {
    const context = await browser.newContext({
      viewport: { width: 1120, height: 1584 },
      deviceScaleFactor: 2,
    });
    const page = await context.newPage();
    if (targetUrl) {
      await page.goto(targetUrl, { waitUntil: "networkidle", timeout: 25000 });
      await page.waitForSelector('[data-report-ready="true"]', { timeout: 15000 });
    } else {
      const html = fs.readFileSync(htmlPath, "utf-8");
      await page.setContent(html, { waitUntil: "load" });
    }
    await page.evaluate(() => document.fonts?.ready);
    await page.waitForTimeout(250);
    await page.pdf({
      path: outPdf,
      format: "A4",
      printBackground: true,
      preferCSSPageSize: true,
      margin: { top: "10mm", right: "10mm", bottom: "12mm", left: "10mm" },
    });
    console.log(`PDF_OK: ${outPdf}`);
  } finally {
    await browser.close();
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
