import { env, pipeline, TextStreamer } from "@huggingface/transformers";
import { runBufferReuseBenchmark, runGemvBenchmark, runMatmulBenchmark } from "./matmul-linear-optimization/benchmark.js";
import "./styles.css";

env.allowLocalModels = false;
env.allowRemoteModels = true;

const ui = {
  gpuStatus: document.querySelector("#gpuStatus"),
  model: document.querySelector("#model"),
  prompt: document.querySelector("#prompt"),
  tokens: document.querySelector("#tokens"),
  temperature: document.querySelector("#temperature"),
  run: document.querySelector("#run"),
  runBaseline: document.querySelector("#runBaseline"),
  downloadBaseline: document.querySelector("#downloadBaseline"),
  runMatmul: document.querySelector("#runMatmul"),
  runGemv: document.querySelector("#runGemv"),
  runBufferReuse: document.querySelector("#runBufferReuse"),
  downloadMatmul: document.querySelector("#downloadMatmul"),
  loadTime: document.querySelector("#loadTime"),
  genTime: document.querySelector("#genTime"),
  tokensPerSecond: document.querySelector("#tokensPerSecond"),
  firstTokenTime: document.querySelector("#firstTokenTime"),
  promptTokens: document.querySelector("#promptTokens"),
  generatedTokens: document.querySelector("#generatedTokens"),
  memoryUsage: document.querySelector("#memoryUsage"),
  log: document.querySelector("#log"),
  result: document.querySelector("#result"),
};

let generator = null;
let loadedModel = null;
let gpuAdapterInfo = null;
let latestBaseline = null;
let baselineDownloadUrl = null;
let latestMatmulReport = null;
let matmulDownloadUrl = null;

function writeLog(message) {
  const time = new Date().toLocaleTimeString();
  ui.log.textContent += `[${time}] ${message}\n`;
  ui.log.scrollTop = ui.log.scrollHeight;
}

function setBusy(isBusy, label = "运行中...") {
  ui.run.disabled = isBusy;
  ui.runBaseline.disabled = isBusy;
  ui.runMatmul.disabled = isBusy;
  ui.runGemv.disabled = isBusy;
  ui.runBufferReuse.disabled = isBusy;
  ui.downloadBaseline.disabled = isBusy || !latestBaseline;
  ui.downloadMatmul.disabled = isBusy || !latestMatmulReport;
  ui.run.textContent = isBusy ? label : "加载模型并生成";
  ui.runBaseline.textContent = isBusy ? label : "跑基线 5 次";
  ui.runMatmul.textContent = isBusy ? label : "跑全量 MatMul";
  ui.runGemv.textContent = isBusy ? label : "跑 Decode Final 复测";
  ui.runBufferReuse.textContent = isBusy ? label : "跑 Buffer Reuse";
}

function formatSeconds(ms) {
  return `${(ms / 1000).toFixed(2)}s`;
}

function formatMs(ms) {
  if (!Number.isFinite(ms)) return "-";
  return `${ms.toFixed(0)}ms`;
}

function getMemorySnapshot() {
  const memory = performance.memory;
  if (!memory) return null;

  return {
    usedJSHeapMB: memory.usedJSHeapSize / 1024 / 1024,
    totalJSHeapMB: memory.totalJSHeapSize / 1024 / 1024,
    jsHeapLimitMB: memory.jsHeapSizeLimit / 1024 / 1024,
  };
}

function formatMemory(memory) {
  if (!memory) return "n/a";
  return `${memory.usedJSHeapMB.toFixed(0)} MB`;
}

function median(values) {
  const sorted = values.filter(Number.isFinite).toSorted((a, b) => a - b);
  if (sorted.length === 0) return null;

  const middle = Math.floor(sorted.length / 2);
  if (sorted.length % 2 === 1) return sorted[middle];

  return (sorted[middle - 1] + sorted[middle]) / 2;
}

function roundMetric(value) {
  return value === null ? null : Number(value.toFixed(2));
}

function summarizeRuns(runs) {
  return {
    generationMedianMs: roundMetric(median(runs.map((run) => run.generationMs))),
    firstTokenMedianMs: roundMetric(median(runs.map((run) => run.firstTokenMs))),
    avgInterTokenMedianMs: roundMetric(median(runs.map((run) => run.avgInterTokenMs))),
    tokensPerSecondMedian: roundMetric(median(runs.map((run) => run.tokensPerSecond))),
    generatedTokensMedian: roundMetric(median(runs.map((run) => run.generatedTokens))),
  };
}

function setLatestBaseline(baseline) {
  latestBaseline = baseline;
  ui.downloadBaseline.disabled = !baseline;

  if (baselineDownloadUrl) {
    URL.revokeObjectURL(baselineDownloadUrl);
    baselineDownloadUrl = null;
  }
}

function downloadLatestBaseline() {
  if (!latestBaseline) return;

  const blob = new Blob([JSON.stringify(latestBaseline, null, 2)], {
    type: "application/json",
  });
  baselineDownloadUrl = URL.createObjectURL(blob);

  const anchor = document.createElement("a");
  anchor.href = baselineDownloadUrl;
  anchor.download = `${latestBaseline.name}.json`;
  anchor.click();
}

function setLatestMatmulReport(report) {
  latestMatmulReport = report;
  ui.downloadMatmul.disabled = !report;

  if (matmulDownloadUrl) {
    URL.revokeObjectURL(matmulDownloadUrl);
    matmulDownloadUrl = null;
  }
}

function downloadLatestMatmulReport() {
  if (!latestMatmulReport) return;

  const blob = new Blob([JSON.stringify(latestMatmulReport, null, 2)], {
    type: "application/json",
  });
  matmulDownloadUrl = URL.createObjectURL(blob);

  const anchor = document.createElement("a");
  anchor.href = matmulDownloadUrl;
  anchor.download = `${latestMatmulReport.name}.json`;
  anchor.click();
}

function resetMetrics() {
  ui.loadTime.textContent = "-";
  ui.genTime.textContent = "-";
  ui.tokensPerSecond.textContent = "-";
  ui.firstTokenTime.textContent = "-";
  ui.promptTokens.textContent = "-";
  ui.generatedTokens.textContent = "-";
  ui.memoryUsage.textContent = "-";
}

async function checkWebGPU() {
  if (!navigator.gpu) {
    ui.gpuStatus.textContent = "WebGPU 不可用";
    ui.gpuStatus.classList.add("bad");
    writeLog("当前浏览器没有 navigator.gpu。请使用新版 Chrome/Edge，并检查 WebGPU flag。");
    return false;
  }

  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) {
    ui.gpuStatus.textContent = "没有可用 GPU adapter";
    ui.gpuStatus.classList.add("bad");
    writeLog("navigator.gpu 存在，但 requestAdapter() 失败。可能是浏览器/驱动/系统策略问题。");
    return false;
  }

  const device = await adapter.requestDevice();
  gpuAdapterInfo = adapter.info || null;
  ui.gpuStatus.textContent = `WebGPU 可用: ${adapter.info?.description || "GPU adapter ready"}`;
  ui.gpuStatus.classList.add("good");
  device.destroy();
  return true;
}

async function loadGenerator(modelId) {
  if (generator && loadedModel === modelId) {
    return { generator, loadMs: 0, cached: true };
  }

  writeLog(`开始加载模型: ${modelId}`);
  const loadStart = performance.now();
  generator = await pipeline("text-generation", modelId, {
    device: "webgpu",
    progress_callback: (progress) => {
      if (progress.status === "progress") {
        const loaded = progress.loaded ? (progress.loaded / 1024 / 1024).toFixed(1) : "?";
        const total = progress.total ? (progress.total / 1024 / 1024).toFixed(1) : "?";
        writeLog(`下载 ${progress.file}: ${loaded}/${total} MB`);
      } else if (progress.status) {
        writeLog(`${progress.status}: ${progress.file || modelId}`);
      }
    },
  });
  loadedModel = modelId;
  return { generator, loadMs: performance.now() - loadStart, cached: false };
}

async function countTokens(text) {
  try {
    const encoded = await generator.tokenizer(text, { add_special_tokens: false });
    const inputIds = encoded.input_ids;

    if (Array.isArray(inputIds)) {
      return inputIds.flat(Infinity).length;
    }

    if (inputIds?.data) {
      return inputIds.data.length;
    }

    if (inputIds?.size) {
      return inputIds.size;
    }

    if (inputIds?.dims?.length) {
      return inputIds.dims.reduce((total, dim) => total * dim, 1);
    }

    return 0;
  } catch {
    return Math.max(1, Math.round(text.trim().split(/\s+/).length * 1.3));
  }
}

function getExperimentConfig() {
  const prompt = ui.prompt.value.trim();

  if (!prompt) {
    throw new Error("请输入初始文本。");
  }

  return {
    modelId: ui.model.value,
    prompt,
    maxNewTokens: Number(ui.tokens.value),
    temperature: Number(ui.temperature.value),
  };
}

function createBaselineName(modelId, kind) {
  const timestamp = new Date().toISOString().replace(/[:.]/g, "-");
  const modelSlug = modelId.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "");
  return `baseline-${timestamp}-${modelSlug}-${kind}`;
}

async function measureGeneration(loaded, config, promptTokenCount) {
  let genStart = 0;
  let firstTokenMs = null;
  let streamedTokenCount = 0;
  let lastTokenAt = null;
  const interTokenMs = [];

  const streamer = new TextStreamer(loaded.generator.tokenizer, {
    skip_prompt: true,
    callback_function: () => {},
    token_callback_function: (tokens) => {
      const now = performance.now();
      if (firstTokenMs === null) {
        firstTokenMs = now - genStart;
      }
      if (lastTokenAt !== null) {
        interTokenMs.push(now - lastTokenAt);
      }
      lastTokenAt = now;
      streamedTokenCount += tokens.length;
    },
  });

  genStart = performance.now();
  const output = await loaded.generator(config.prompt, {
    max_new_tokens: config.maxNewTokens,
    do_sample: config.temperature > 0,
    temperature: config.temperature,
    return_full_text: false,
    streamer,
  });
  const genMs = performance.now() - genStart;

  const text = Array.isArray(output) ? output[0]?.generated_text || "" : output.generated_text || "";
  const generatedTokens = await countTokens(text);
  const tps = generatedTokens / (genMs / 1000);
  const memory = getMemorySnapshot();
  const avgInterTokenMs = interTokenMs.length
    ? interTokenMs.reduce((sum, value) => sum + value, 0) / interTokenMs.length
    : null;

  return {
    text,
    timestamp: new Date().toISOString(),
    modelId: config.modelId,
    device: "webgpu",
    gpuAdapter: gpuAdapterInfo,
    prompt: config.prompt,
    promptChars: config.prompt.length,
    promptTokens: promptTokenCount,
    requestedNewTokens: config.maxNewTokens,
    temperature: config.temperature,
    generatedTokens,
    streamedTokenCallbacks: streamedTokenCount,
    loadMs: loaded.cached ? 0 : Number(loaded.loadMs.toFixed(2)),
    loadCached: loaded.cached,
    generationMs: Number(genMs.toFixed(2)),
    firstTokenMs: firstTokenMs === null ? null : Number(firstTokenMs.toFixed(2)),
    avgInterTokenMs: avgInterTokenMs === null ? null : Number(avgInterTokenMs.toFixed(2)),
    tokensPerSecond: Number(tps.toFixed(2)),
    memory,
    userAgent: navigator.userAgent,
  };
}

function updateMetricsFromRun(run) {
  ui.genTime.textContent = formatSeconds(run.generationMs);
  ui.tokensPerSecond.textContent = run.tokensPerSecond.toFixed(2);
  ui.firstTokenTime.textContent = formatMs(run.firstTokenMs);
  ui.promptTokens.textContent = String(run.promptTokens);
  ui.generatedTokens.textContent = String(run.generatedTokens);
  ui.memoryUsage.textContent = formatMemory(run.memory);
  ui.result.textContent = run.text;
}

async function runExperiment() {
  setBusy(true);
  ui.log.textContent = "";
  ui.result.textContent = "";
  resetMetrics();
  setLatestBaseline(null);

  try {
    const config = getExperimentConfig();
    const loaded = await loadGenerator(config.modelId);
    ui.loadTime.textContent = loaded.cached ? "cached" : formatSeconds(loaded.loadMs);

    const promptTokenCount = await countTokens(config.prompt);
    writeLog(`开始生成: max_new_tokens=${config.maxNewTokens}, temperature=${config.temperature}`);
    const run = await measureGeneration(loaded, config, promptTokenCount);

    const baseline = {
      name: createBaselineName(config.modelId, "single-run"),
      kind: "single-run",
      measuredRuns: 1,
      summary: summarizeRuns([run]),
      runs: [run],
    };

    updateMetricsFromRun(run);
    setLatestBaseline(baseline);
    writeLog(`完成。生成 tokens=${run.generatedTokens}，首 token=${formatMs(run.firstTokenMs)}，均值间隔=${formatMs(run.avgInterTokenMs)}`);
    writeLog(`BASELINE ${JSON.stringify(run, null, 2)}`);
  } catch (error) {
    writeLog(`错误: ${error.message}`);
    ui.result.textContent = error.stack || error.message;
  } finally {
    setBusy(false);
  }
}

async function runBaselineSuite() {
  setBusy(true, "跑基线中...");
  ui.log.textContent = "";
  ui.result.textContent = "";
  resetMetrics();
  setLatestBaseline(null);

  try {
    const config = getExperimentConfig();
    const measuredRuns = 5;
    const warmupRuns = 1;
    const loaded = await loadGenerator(config.modelId);
    ui.loadTime.textContent = loaded.cached ? "cached" : formatSeconds(loaded.loadMs);

    const promptTokenCount = await countTokens(config.prompt);
    ui.promptTokens.textContent = String(promptTokenCount);

    writeLog(`基线配置: warmup=${warmupRuns}, measured=${measuredRuns}, max_new_tokens=${config.maxNewTokens}, temperature=${config.temperature}`);

    for (let index = 0; index < warmupRuns; index += 1) {
      writeLog(`Warmup ${index + 1}/${warmupRuns}`);
      await measureGeneration(loaded, config, promptTokenCount);
    }

    const runs = [];
    for (let index = 0; index < measuredRuns; index += 1) {
      writeLog(`Measured run ${index + 1}/${measuredRuns}`);
      const run = await measureGeneration(loaded, config, promptTokenCount);
      runs.push(run);
      updateMetricsFromRun(run);
      writeLog(`Run ${index + 1}: TTFT=${formatMs(run.firstTokenMs)}, Token/s=${run.tokensPerSecond.toFixed(2)}, 总耗时=${formatSeconds(run.generationMs)}`);
    }

    const baseline = {
      name: createBaselineName(config.modelId, "warm-suite"),
      kind: "warm-suite",
      warmupRuns,
      measuredRuns,
      summary: summarizeRuns(runs),
      runs,
    };

    setLatestBaseline(baseline);
    writeLog(`BASELINE_SUMMARY ${JSON.stringify(baseline, null, 2)}`);
  } catch (error) {
    writeLog(`错误: ${error.message}`);
    ui.result.textContent = error.stack || error.message;
  } finally {
    setBusy(false);
  }
}

async function runMatmulExperiment() {
  setBusy(true, "跑 MatMul 中...");
  ui.log.textContent = "";
  ui.result.textContent = "";
  resetMetrics();
  setLatestMatmulReport(null);

  try {
    const report = await runMatmulBenchmark({ onLog: writeLog });
    setLatestMatmulReport(report);
    ui.result.textContent = JSON.stringify(report.summary, null, 2);
    writeLog(`MATMUL_BENCHMARK ${JSON.stringify(report, null, 2)}`);
    writeLog("MatMul benchmark 完成。请点击“下载 benchmark JSON”，并把文件放到 src/matmul-linear-optimization/results/。 ");
  } catch (error) {
    writeLog(`错误: ${error.message}`);
    ui.result.textContent = error.stack || error.message;
  } finally {
    setBusy(false);
  }
}

async function runGemvExperiment() {
  setBusy(true, "跑 Decode Final 中...");
  ui.log.textContent = "";
  ui.result.textContent = "";
  resetMetrics();
  setLatestMatmulReport(null);

  try {
    const report = await runGemvBenchmark({ onLog: writeLog });
    setLatestMatmulReport(report);
    ui.result.textContent = JSON.stringify(report.summary, null, 2);
    writeLog(`DECODE_FINAL_BENCHMARK ${JSON.stringify(report, null, 2)}`);
    writeLog("Decode final 复测完成。请点击“下载 benchmark JSON”，并把文件放到 src/matmul-linear-optimization/results/。 ");
  } catch (error) {
    writeLog(`错误: ${error.message}`);
    ui.result.textContent = error.stack || error.message;
  } finally {
    setBusy(false);
  }
}

async function runBufferReuseExperiment() {
  setBusy(true, "跑 Buffer Reuse 中...");
  ui.log.textContent = "";
  ui.result.textContent = "";
  resetMetrics();
  setLatestMatmulReport(null);

  try {
    const report = await runBufferReuseBenchmark({ onLog: writeLog });
    setLatestMatmulReport(report);
    ui.result.textContent = JSON.stringify(report.summary, null, 2);
    writeLog(`BUFFER_REUSE_BENCHMARK ${JSON.stringify(report, null, 2)}`);
    writeLog("Buffer reuse benchmark 完成。请点击“下载 benchmark JSON”，并把文件放到 src/matmul-linear-optimization/results/。 ");
  } catch (error) {
    writeLog(`错误: ${error.message}`);
    ui.result.textContent = error.stack || error.message;
  } finally {
    setBusy(false);
  }
}

checkWebGPU();
ui.run.addEventListener("click", runExperiment);
ui.runBaseline.addEventListener("click", runBaselineSuite);
ui.downloadBaseline.addEventListener("click", downloadLatestBaseline);
ui.runMatmul.addEventListener("click", runMatmulExperiment);
ui.runGemv.addEventListener("click", runGemvExperiment);
ui.runBufferReuse.addEventListener("click", runBufferReuseExperiment);
ui.downloadMatmul.addEventListener("click", downloadLatestMatmulReport);
