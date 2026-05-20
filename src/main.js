import { env, pipeline } from "@huggingface/transformers";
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
  loadTime: document.querySelector("#loadTime"),
  genTime: document.querySelector("#genTime"),
  tokensPerSecond: document.querySelector("#tokensPerSecond"),
  log: document.querySelector("#log"),
  result: document.querySelector("#result"),
};

let generator = null;
let loadedModel = null;

function writeLog(message) {
  const time = new Date().toLocaleTimeString();
  ui.log.textContent += `[${time}] ${message}\n`;
  ui.log.scrollTop = ui.log.scrollHeight;
}

function setBusy(isBusy) {
  ui.run.disabled = isBusy;
  ui.run.textContent = isBusy ? "运行中..." : "加载模型并生成";
}

function formatSeconds(ms) {
  return `${(ms / 1000).toFixed(2)}s`;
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

async function runExperiment() {
  setBusy(true);
  ui.log.textContent = "";
  ui.result.textContent = "";
  ui.loadTime.textContent = "-";
  ui.genTime.textContent = "-";
  ui.tokensPerSecond.textContent = "-";

  try {
    const modelId = ui.model.value;
    const prompt = ui.prompt.value.trim();
    const maxNewTokens = Number(ui.tokens.value);
    const temperature = Number(ui.temperature.value);

    if (!prompt) {
      throw new Error("请输入初始文本。");
    }

    const loaded = await loadGenerator(modelId);
    ui.loadTime.textContent = loaded.cached ? "cached" : formatSeconds(loaded.loadMs);

    writeLog(`开始生成: max_new_tokens=${maxNewTokens}, temperature=${temperature}`);
    const genStart = performance.now();
    const output = await loaded.generator(prompt, {
      max_new_tokens: maxNewTokens,
      do_sample: temperature > 0,
      temperature,
      return_full_text: false,
    });
    const genMs = performance.now() - genStart;

    const text = Array.isArray(output) ? output[0]?.generated_text || "" : output.generated_text || "";
    const generatedTokens = await countTokens(text);
    const tps = generatedTokens / (genMs / 1000);

    ui.genTime.textContent = formatSeconds(genMs);
    ui.tokensPerSecond.textContent = tps.toFixed(2);
    ui.result.textContent = text;
    writeLog(`完成。估算生成 tokens=${generatedTokens}`);
  } catch (error) {
    writeLog(`错误: ${error.message}`);
    ui.result.textContent = error.stack || error.message;
  } finally {
    setBusy(false);
  }
}

checkWebGPU();
ui.run.addEventListener("click", runExperiment);
