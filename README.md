# WebGPU LLM Browser Experiment

这个实验用 Transformers.js 在浏览器端跑 GPT 文本生成，并记录加载耗时、生成耗时、首 token 延迟、Token/s、token 数和 JS heap 快照。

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
4. 首次生成可视为冷启动，第二次点击同一模型会复用已加载模型，更适合作为 warm baseline。
5. 记录页面里的 `首 token`、`Token/s`、`生成 tokens` 和日志里的 `BASELINE` JSON，并用 Chrome Task Manager 观察 GPU Process 和页面内存。
6. 跑通后切换 `Xenova/gpt2`，重复记录。

## 当前下一步

当前 MatMul / Linear 实验已经完成 f32 tile search、f32 / f16 对比、GEMV search、decode final 复测和 buffer reuse 验证。最终 decode 策略已经收敛：qkv / out-proj / mlp-down 使用 `gemv-f32-colwise-64`，mlp-up 使用 `tiled-f32-8x16xk16`。buffer reuse 也确认有收益：总体 median 从 8.70ms 降到 7.95ms，buffer 创建次数从 720 降到 80。

记录入口：

```text
src/matmul-linear-optimization/results/EXPERIMENT_LOG.md
```

当前真实模型 warm baseline：

- `Xenova/distilgpt2`: TTFT=8.10ms，Token/s=93.78，generation=202.60ms，generatedTokens=19
- `Xenova/gpt2`: TTFT=19.50ms，Token/s=61.67，generation=518.90ms，generatedTokens=32

建议下一阶段只做一件事：

1. 如果要公平比较两个模型，换一个更不容易提前结束的 prompt，再分别跑 `distilgpt2` 和 `Xenova/gpt2` 的“跑基线 5 次”，保证都生成满 32 token。
2. 如果只关心 gpt2 small 目标模型，可以直接整理实验报告。
3. 若报告需要补充底层管理开销，再增加 no-readback decode chain benchmark。

## 指标说明

- `加载耗时`: 模型和 tokenizer 初始化耗时，首次包含下载和编译成本。
- `生成耗时`: 调用 text-generation pipeline 的完整耗时。
- `首 token`: `TextStreamer` 在真实生成过程中收到第一个新 token 的时间，适合观察 TTFT。
- `Token/s`: 用 tokenizer 对生成文本重新计数后的估算吞吐。
- `Prompt tokens` / `生成 tokens`: prompt 和输出文本的 token 数，用来保证不同实验可比较。
- `JS heap`: Chrome/Edge 暴露的 `performance.memory.usedJSHeapSize` 快照；不支持时显示 `n/a`。
- `BASELINE`: 日志里的完整 JSON，包含模型、WebGPU adapter、浏览器 UA、耗时、吞吐和内存快照。

## 常见问题

- `WebGPU 不可用`: 升级 Chrome/Edge，检查 `chrome://gpu` 和系统显卡驱动。
- 模型加载失败: 检查网络能否访问 Hugging Face。
- GPT-2 small 加载很慢或失败: 先用 `distilgpt2` 验证流程，浏览器端建议模型小于 500MB。
