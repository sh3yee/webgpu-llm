# WebGPU LLM Browser Experiment

这个实验用 Transformers.js 在浏览器端跑 GPT 文本生成，并记录加载耗时、生成耗时和估算 Token/s。

## 环境

- Chrome 或 Edge 最新版
- 地址栏打开 `chrome://gpu`，确认 WebGPU 没有被禁用
- 如果你的浏览器版本较旧，再打开 `chrome://flags/#enable-unsafe-webgpu` 启用 WebGPU
- Node.js 18+

## 运行

```bash
npm install
npm run dev
```

然后打开 Vite 输出的本地地址，通常是 `http://localhost:5173/`。

首次运行会从 Hugging Face 下载模型文件，`distilgpt2` 更适合先跑通；确认流程没问题后再切到 `Xenova/gpt2`。如果下载很慢，可以保持页面开着等缓存完成。

## 实验步骤

1. 页面加载后先看右上角 WebGPU 状态。
2. 选择 `distilgpt2`，输入 prompt，例如 `In the future, WebGPU will make browser AI`。
3. 设置 `生成 tokens` 为 16 或 32，点击“加载模型并生成”。
4. 记录页面里的 `Token/s`，并用 Chrome Task Manager 观察 GPU Process 和页面内存。
5. 跑通后切换 `Xenova/gpt2`，重复记录。

## 指标说明

- `加载耗时`: 模型和 tokenizer 初始化耗时，首次包含下载和编译成本。
- `生成耗时`: 调用 text-generation pipeline 的耗时。
- `Token/s`: 用 tokenizer 对生成文本重新计数后的估算值。

## 常见问题

- `WebGPU 不可用`: 升级 Chrome/Edge，检查 `chrome://gpu` 和系统显卡驱动。
- 模型加载失败: 检查网络能否访问 Hugging Face。
- GPT-2 small 加载很慢或失败: 先用 `distilgpt2` 验证流程，浏览器端建议模型小于 500MB。
