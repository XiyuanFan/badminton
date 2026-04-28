const fs = require("fs");
const path = require("path");
const { spawn } = require("child_process");

const puppeteer = require("puppeteer-core");

const ROOT_DIR = path.resolve(__dirname, "..");
const HOST = "127.0.0.1";
const PORT = 8000;
const BASE_URL = `http://${HOST}:${PORT}`;
const TASK_ID = process.env.BENCHMARK_TASK_ID || "9540745902e7";
const RUN_COUNT = Number(process.env.BENCHMARK_RUNS || 3);
const CHROME_PATH =
  process.env.CHROME_PATH ||
  "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe";

const SCENARIOS = [
  {
    name: "baseline",
    label: "Baseline",
    url: `${BASE_URL}/benchmarks/baseline.html?benchmarkTask=${TASK_ID}`,
  },
  {
    name: "optimized",
    label: "Optimized",
    url: `${BASE_URL}/?benchmarkTask=${TASK_ID}`,
  },
];

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function waitForHealth() {
  const deadline = Date.now() + 30000;
  while (Date.now() < deadline) {
    try {
      const response = await fetch(`${BASE_URL}/api/health`);
      if (response.ok) {
        return;
      }
    } catch (_error) {
      // Ignore boot-time connection errors.
    }
    await sleep(500);
  }
  throw new Error("Timed out waiting for local Flask server");
}

async function startServer() {
  const child = spawn("python", ["run_app.py"], {
    cwd: ROOT_DIR,
    env: {
      ...process.env,
      HOST,
      PORT: String(PORT),
      PYTHONIOENCODING: "utf-8",
    },
    stdio: ["ignore", "pipe", "pipe"],
  });

  child.stdout.on("data", () => {});
  child.stderr.on("data", () => {});

  await waitForHealth();
  return child;
}

function installPageObservers(page) {
  return page.evaluateOnNewDocument(() => {
    window.__perfBench = {
      mutations: 0,
      mutationNodes: 0,
      longTasks: 0,
      longTaskDuration: 0,
      playbackActive: false,
      playbackMutations: 0,
      playbackMutationNodes: 0,
      playbackLongTasks: 0,
      playbackLongTaskDuration: 0,
      observedFrameChanges: 0,
      lastObservedFrame: 0,
      framePoller: null,
    };

    const observeDom = () => {
      if (window.__perfBench.domObserver) return;
      const observer = new MutationObserver((records) => {
        let nodeDelta = 0;
        for (const record of records) {
          nodeDelta += record.addedNodes.length + record.removedNodes.length;
          if (record.type === "attributes" || record.type === "characterData") {
            nodeDelta += 1;
          }
        }
        window.__perfBench.mutations += records.length;
        window.__perfBench.mutationNodes += nodeDelta;
        if (window.__perfBench.playbackActive) {
          window.__perfBench.playbackMutations += records.length;
          window.__perfBench.playbackMutationNodes += nodeDelta;
        }
      });
      observer.observe(document.documentElement, {
        subtree: true,
        childList: true,
        attributes: true,
        characterData: true,
      });
      window.__perfBench.domObserver = observer;
    };

    if (document.documentElement) {
      observeDom();
    } else {
      document.addEventListener("DOMContentLoaded", observeDom, { once: true });
    }

    if (window.PerformanceObserver) {
      const observer = new PerformanceObserver((list) => {
        for (const entry of list.getEntries()) {
          window.__perfBench.longTasks += 1;
          window.__perfBench.longTaskDuration += entry.duration;
          if (window.__perfBench.playbackActive) {
            window.__perfBench.playbackLongTasks += 1;
            window.__perfBench.playbackLongTaskDuration += entry.duration;
          }
        }
      });
      observer.observe({ type: "longtask", buffered: true });
      window.__perfBench.longTaskObserver = observer;
    }
  });
}

async function collectInitialMetrics(page) {
  return page.evaluate(() => {
    const resourceEntries = performance.getEntriesByType("resource");
    const imageResourceCount = resourceEntries.filter((entry) => /\.(jpg|jpeg|png|gif|webp)(\?|$)/i.test(entry.name)).length;
    const videoResourceCount = resourceEntries.filter((entry) => /\.(mp4|webm|mov|m4v)(\?|$)/i.test(entry.name)).length;
    return {
      readyMs: window.__benchmarkReadyAt || performance.now(),
      domNodes: document.querySelectorAll("*").length,
      imgElements: document.images.length,
      videoElements: document.querySelectorAll("video").length,
      keyframeImages: document.querySelectorAll(".keyframe-item img").length,
      resourceCount: resourceEntries.length,
      imageResourceCount,
      videoResourceCount,
      jsHeapUsedMb: performance.memory ? performance.memory.usedJSHeapSize / (1024 * 1024) : null,
      mutationRecords: window.__perfBench.mutations,
      mutationNodes: window.__perfBench.mutationNodes,
      longTasks: window.__perfBench.longTasks,
      longTaskDurationMs: window.__perfBench.longTaskDuration,
    };
  });
}

async function collectPlaybackMetrics(page) {
  await page.evaluate(() => {
    const app = window.__app__;
    if (!app) {
      throw new Error("window.__app__ missing");
    }
    window.__perfBench.playbackActive = true;
    window.__perfBench.observedFrameChanges = 0;
    window.__perfBench.lastObservedFrame = app.currentFrame || 0;
    if (window.__perfBench.framePoller) {
      window.clearInterval(window.__perfBench.framePoller);
    }
    window.__perfBench.framePoller = window.setInterval(() => {
      const nextFrame = window.__app__?.currentFrame ?? 0;
      if (nextFrame !== window.__perfBench.lastObservedFrame) {
        window.__perfBench.observedFrameChanges += 1;
        window.__perfBench.lastObservedFrame = nextFrame;
      }
    }, 16);
    app.toggleComparePlayback();
  });

  await sleep(3200);

  return page.evaluate(() => {
    const app = window.__app__;
    if (app?.comparePlaying) {
      app.toggleComparePlayback();
    }
    window.__perfBench.playbackActive = false;
    if (window.__perfBench.framePoller) {
      window.clearInterval(window.__perfBench.framePoller);
      window.__perfBench.framePoller = null;
    }
    return {
      finalFrame: app?.currentFrame ?? 0,
      selectedSegmentId: app?.selectedSegmentId || "",
      observedFrameChanges: window.__perfBench.observedFrameChanges,
      playbackMutations: window.__perfBench.playbackMutations,
      playbackMutationNodes: window.__perfBench.playbackMutationNodes,
      playbackLongTasks: window.__perfBench.playbackLongTasks,
      playbackLongTaskDurationMs: window.__perfBench.playbackLongTaskDuration,
      jsHeapUsedMbAfterPlayback: performance.memory ? performance.memory.usedJSHeapSize / (1024 * 1024) : null,
    };
  });
}

function average(items, key) {
  const numbers = items.map((item) => item[key]).filter((value) => typeof value === "number" && Number.isFinite(value));
  if (!numbers.length) return null;
  return numbers.reduce((sum, value) => sum + value, 0) / numbers.length;
}

function summarizeScenario(scenario, runs) {
  return {
    scenario: scenario.name,
    label: scenario.label,
    runs,
    averages: {
      readyMs: average(runs, "readyMs"),
      domNodes: average(runs, "domNodes"),
      imgElements: average(runs, "imgElements"),
      videoElements: average(runs, "videoElements"),
      keyframeImages: average(runs, "keyframeImages"),
      resourceCount: average(runs, "resourceCount"),
      imageResourceCount: average(runs, "imageResourceCount"),
      videoResourceCount: average(runs, "videoResourceCount"),
      jsHeapUsedMb: average(runs, "jsHeapUsedMb"),
      observedFrameChanges: average(runs, "observedFrameChanges"),
      playbackMutations: average(runs, "playbackMutations"),
      playbackMutationNodes: average(runs, "playbackMutationNodes"),
      playbackLongTasks: average(runs, "playbackLongTasks"),
      playbackLongTaskDurationMs: average(runs, "playbackLongTaskDurationMs"),
      jsHeapUsedMbAfterPlayback: average(runs, "jsHeapUsedMbAfterPlayback"),
      finalFrame: average(runs, "finalFrame"),
    },
  };
}

async function runScenario(browser, scenario) {
  const runs = [];
  for (let index = 0; index < RUN_COUNT; index += 1) {
    const context = await browser.createBrowserContext();
    const page = await context.newPage();
    await page.setCacheEnabled(false);
    await page.setViewport({ width: 1440, height: 1600, deviceScaleFactor: 1 });
    await installPageObservers(page);
    await page.goto(scenario.url, { waitUntil: "domcontentloaded" });
    await page.waitForFunction(() => window.__benchmarkReady === true, { timeout: 30000 });
    await sleep(1200);
    const initial = await collectInitialMetrics(page);
    const playback = await collectPlaybackMetrics(page);
    runs.push({ ...initial, ...playback });
    await context.close();
  }
  return summarizeScenario(scenario, runs);
}

function roundMetric(value) {
  return typeof value === "number" ? Math.round(value * 10) / 10 : value;
}

function printSummary(summary) {
  for (const scenario of summary.scenarios) {
    console.log(`\n[${scenario.label}]`);
    for (const [key, value] of Object.entries(scenario.averages)) {
      console.log(`${key}: ${roundMetric(value)}`);
    }
  }

  const [baseline, optimized] = summary.scenarios;
  if (!baseline || !optimized) return;

  const compareKeys = [
    "readyMs",
    "domNodes",
    "imageResourceCount",
    "videoElements",
    "jsHeapUsedMb",
    "observedFrameChanges",
    "playbackMutations",
    "playbackMutationNodes",
    "playbackLongTaskDurationMs",
    "jsHeapUsedMbAfterPlayback",
  ];

  console.log("\n[Delta]");
  for (const key of compareKeys) {
    const before = baseline.averages[key];
    const after = optimized.averages[key];
    if (typeof before !== "number" || typeof after !== "number") continue;
    const delta = after - before;
    const ratio = before === 0 ? null : ((after - before) / before) * 100;
    console.log(
      `${key}: ${roundMetric(before)} -> ${roundMetric(after)} (${roundMetric(delta)}, ${ratio === null ? "n/a" : `${roundMetric(ratio)}%`})`,
    );
  }
}

async function main() {
  if (!fs.existsSync(CHROME_PATH)) {
    throw new Error(`Chrome executable not found: ${CHROME_PATH}`);
  }

  const server = await startServer();
  let browser;
  try {
    browser = await puppeteer.launch({
      executablePath: CHROME_PATH,
      headless: "new",
      args: [
        "--no-first-run",
        "--disable-background-networking",
        "--disable-default-apps",
        "--disable-renderer-backgrounding",
        "--autoplay-policy=no-user-gesture-required",
      ],
    });

    const scenarios = [];
    for (const scenario of SCENARIOS) {
      scenarios.push(await runScenario(browser, scenario));
    }

    const summary = {
      generatedAt: new Date().toISOString(),
      taskId: TASK_ID,
      runsPerScenario: RUN_COUNT,
      scenarios,
    };

    const outputPath = path.join(ROOT_DIR, "docs", "performance-benchmark.json");
    fs.writeFileSync(outputPath, `${JSON.stringify(summary, null, 2)}\n`, "utf8");
    printSummary(summary);
    console.log(`\nSaved JSON summary to ${outputPath}`);
  } finally {
    if (browser) {
      await browser.close();
    }
    server.kill();
  }
}

main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
