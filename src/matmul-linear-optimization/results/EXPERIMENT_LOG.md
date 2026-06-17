# 实验记录

## 2026-06-17 - 下一步：f32 / f16 MatMul 对比

### 当前决策点

f32 tile search 已经基本收敛，可以停止大范围 tile 探索。

- 默认 f32 候选：`tiled-f32-16x16-specialized`
- decode 特化 f32 候选：`tiled-f32-8x16xk16`
- 后续不再纳入决策的无效候选：`32 x 32`，因为 square tile search 中 correctness 全失败
- 当前实现已经加入 f16 候选，并通过 `shader-f16` feature 自动判断是否运行

本轮实验只回答一个问题：

```text
f16 是否足够稳定、足够快，值得作为下一阶段默认路径保留？
```

### 运行步骤

1. 启动应用：

```bash
npm run dev
```

2. 用 Chrome 或 Edge 打开 Vite 输出的本地地址。

3. 确认页面右上角 WebGPU 状态显示可用。

4. 点击 `跑 MatMul Benchmark`。

5. benchmark 完成后，点击 `下载 MatMul JSON`。

6. 将下载得到的 JSON 放入这个目录：

```text
src/matmul-linear-optimization/results/
```

建议保留自动生成的文件名，格式应类似：

```text
matmul-f32-f16-comparison-YYYY-MM-DDTHH-MM-SS-sssZ.json
```

### 跑完后需要记录什么

在下方新增一条记录，至少写清楚：

- JSON 里的浏览器和 GPU adapter 信息
- `summary.correctnessPassed`
- 如果 f16 kernel 被跳过，记录 `skippedKernels`
- 以下 kernel 的 `summary.kernelSummaries`：
  - `tiled-f32-16x16-specialized`
  - `tiled-f32-8x16xk16`
  - `tiled-f16-16x16-specialized`
  - `tiled-f16-8x16xk16`
- 哪些 shape 中 f16 比对应 f32 更慢
- 哪些 shape 中 f16 的 `maxAbsDiff` 明显偏大

### 决策规则

如果以下条件都满足，就保留 f16 path：

- 目标机器没有跳过 f16 kernel。
- `summary.correctnessPassed` 为 `true`。
- `tiled-f16-16x16-specialized` 在大多数 prefill shape 上快于 `tiled-f32-16x16-specialized`。
- `tiled-f16-8x16xk16` 在 decode shape 上快于或接近 `tiled-f32-8x16xk16`。
- raw runs 没有反复出现明显抖动。

如果出现以下任意情况，就暂时不要把 f16 作为主线继续扩展：

- 因为缺少 `shader-f16`，f16 kernel 被跳过。
- 任意 f16 correctness check 失败。
- f16 只在少数 shape 上胜出。
- f16 的 raw timings 不稳定，即使 median 看起来不错。

### 后续分支

如果 f16 胜出：

- 保留两个 f16 候选在 focused benchmark 中。
- 增加一个简洁的结果分析脚本，输出每个 shape 的最快 kernel。
- 然后进入 buffer reuse benchmark，因为 kernel dtype 问题已经收敛。

如果 f16 没有胜出：

- 暂停继续扩展 f16。
- 开始做 `M = 1` 的专门 GEMV benchmark。
- 比较 `gemv-f32`，如果设备支持 `shader-f16`，再比较 `gemv-f16`。

## 运行记录

### 2026-06-17 - f32 / f16 对比结果

```text
日期：2026-06-17
结果文件：matmul-f32-f16-comparison-2026-06-17T08-12-52-708Z.json
浏览器：Edge 149.0.0.0
GPU adapter：NVIDIA Lovelace
是否支持 shader-f16：是
correctnessPassed：true
跳过的 kernel：无

Kernel summary：
- tiled-f32-16x16-specialized：medianAvgDispatchMs=0.055，medianGflops=1384.12
- tiled-f32-8x16xk16：medianAvgDispatchMs=0.070，medianGflops=1285.646
- tiled-f16-16x16-specialized：medianAvgDispatchMs=0.051，medianGflops=1384.12
- tiled-f16-8x16xk16：medianAvgDispatchMs=0.060，medianGflops=1209.896

重点 shape 结果：
- decode-qkv：最快为 tiled-f32-8x32xk16，0.030ms；tiled-f16-8x16xk16 为 0.031ms，接近但未胜出。
- decode-out-proj：多个 f32 tiled kernel 同为 0.030ms，f16 没有明显优势。
- decode-mlp-up：tiled-f32-8x32xk16 和 tiled-f16-8x16xk16 同为 0.030ms。
- decode-mlp-down：tiled-f32-16x16-specialized 和 tiled-f16-16x16-specialized 同为 0.070ms。
- prefill64-qkv：最快为 tiled-f32-16x16xk16，0.090ms；tiled-f16-16x16-specialized 为 0.099ms。
- prefill64-mlp-up：最快为 tiled-f32-16x16-specialized，0.110ms；tiled-f16-16x16-specialized 为 0.115ms。
- prefill64-mlp-down：最快为 tiled-f32-16x16-specialized，0.151ms；tiled-f16-16x16-specialized 为 0.160ms。

结论：f16 correctness 通过，也没有被跳过，但没有在关键 prefill shape 上稳定胜过 f32；decode shape 上最多接近或持平。因此暂时不把 f16 作为主线继续扩展。
下一步动作：转向 M = 1 的专门 GEMV benchmark，验证专用 decode kernel 是否能超过通用 MatMul tile。
备注：已新增 GEMV benchmark 入口，下一轮结果建议保存为 gemv-decode-comparison-*.json。
```

### 2026-06-17 - GEMV decode 对比结果

```text
日期：2026-06-17
结果文件：gemv-decode-comparison-2026-06-17T08-19-40-027Z.json
浏览器：Edge 149.0.0.0
GPU adapter：NVIDIA Lovelace
是否支持 shader-f16：是
correctnessPassed：true
跳过的 kernel：无

Kernel summary：
- tiled-f32-16x16-specialized：medianAvgDispatchMs=0.040，medianGflops=88.609
- tiled-f32-8x16xk16：medianAvgDispatchMs=0.030，medianGflops=86.739
- tiled-f32-8x32xk16：medianAvgDispatchMs=0.033，medianGflops=80.430
- tiled-f16-16x16-specialized：medianAvgDispatchMs=0.040，medianGflops=87.867
- tiled-f16-8x16xk16：medianAvgDispatchMs=0.030，medianGflops=87.576
- gemv-f32-colwise-256：medianAvgDispatchMs=0.042，medianGflops=86.950
- gemv-f16-colwise-256：medianAvgDispatchMs=0.038，medianGflops=94.372

重点 shape 结果：
- decode-qkv：最快为 tiled-f32-8x16xk16，0.030ms；GEMV 未胜出。
- decode-out-proj：最快为 gemv-f32-colwise-256，0.015ms；比通用 tiled kernel 明显更快。
- decode-mlp-up：最快为 tiled-f32-8x16xk16，0.030ms；GEMV 未胜出。
- decode-mlp-down：最快为 gemv-f32-colwise-256，0.040ms；比通用 tiled kernel 更快。

结论：GEMV 专用 kernel 不是全局默认解，但在 N=768 的 decode-out-proj 和 decode-mlp-down 上成立；宽输出的 qkv / mlp-up 仍应优先保留 tiled kernel。
下一步动作：做 GEMV workgroup size 搜索，比较 64 / 128 / 256 线程，重点看 out-proj 与 mlp-down 是否还能进一步下降。
备注：当前 f16 GEMV 整体接近，但每个最快 shape 都没有超过 f32 GEMV，因此下一轮先聚焦 f32 GEMV workgroup size；结果建议保存为 gemv-decode-workgroup-search-*.json。
```

### 2026-06-17 - GEMV workgroup size 搜索结果

```text
日期：2026-06-17
结果文件：gemv-decode-workgroup-search-2026-06-17T08-27-05-627Z.json
浏览器：Edge 149.0.0.0
GPU adapter：NVIDIA Lovelace
是否支持 shader-f16：是
correctnessPassed：true
跳过的 kernel：无

Kernel summary：
- tiled-f32-16x16-specialized：medianAvgDispatchMs=0.042，medianGflops=82.546
- tiled-f32-8x16xk16：medianAvgDispatchMs=0.030，medianGflops=85.344
- tiled-f32-8x32xk16：medianAvgDispatchMs=0.034，medianGflops=72.314
- tiled-f16-16x16-specialized：medianAvgDispatchMs=0.038，medianGflops=87.867
- tiled-f16-8x16xk16：medianAvgDispatchMs=0.030，medianGflops=86.739
- gemv-f32-colwise-64：medianAvgDispatchMs=0.030，medianGflops=134.817
- gemv-f32-colwise-128：medianAvgDispatchMs=0.035，medianGflops=102.986
- gemv-f32-colwise-256：medianAvgDispatchMs=0.040，medianGflops=91.423
- gemv-f16-colwise-256：medianAvgDispatchMs=0.038，medianGflops=91.423

重点 shape 结果：
- decode-qkv：最快为 gemv-f32-colwise-64，0.025ms；领先 tiled-f32-8x16xk16 的 0.030ms，但优势接近计时粒度。
- decode-out-proj：最快为 gemv-f32-colwise-64 / gemv-f32-colwise-256 / gemv-f16-colwise-256，同为 0.015ms；优先保留 f32 64 作为更统一的 GEMV 候选。
- decode-mlp-up：最快为 tiled-f32-8x16xk16 / tiled-f32-8x32xk16 / tiled-f16-8x16xk16，同为 0.030ms；GEMV 64 为 0.035ms，未胜出。
- decode-mlp-down：最快为 gemv-f32-colwise-64 / gemv-f32-colwise-128 / gemv-f16-colwise-256，同为 0.035ms；明显快于 tiled-f32-16x16-specialized 的 0.063ms。

结论：GEMV 64 是当前最值得保留的 decode GEMV 候选；decode-mlp-up 仍保留 tiled kernel。qkv 虽然本轮由 GEMV 64 胜出，但优势较小，需要 final 复测确认。
下一步动作：做 decode final 复测，只比较最终候选：gemv-f32-colwise-64、tiled-f32-8x16xk16、tiled-f32-8x32xk16、tiled-f16-8x16xk16，并增加 iterations / repeatDispatches 观察稳定性。
备注：如果 final 复测仍然显示 qkv/out-proj/mlp-down 由 GEMV 64 胜出，mlp-up 由 tiled-f32-8x16xk16 胜出，就可以形成 decode kernel 选择策略。
```

### 2026-06-17 - Decode final 复测结果

```text
日期：2026-06-17
结果文件：decode-final-comparison-2026-06-17T08-32-11-217Z.json
浏览器：Edge 149.0.0.0
GPU adapter：NVIDIA Lovelace
是否支持 shader-f16：是
correctnessPassed：true
跳过的 kernel：无

Kernel summary：
- tiled-f32-8x16xk16：medianAvgDispatchMs=0.027，medianGflops=92.599
- tiled-f32-8x32xk16：medianAvgDispatchMs=0.030，medianGflops=82.000
- tiled-f16-8x16xk16：medianAvgDispatchMs=0.029，medianGflops=92.101
- gemv-f32-colwise-64：medianAvgDispatchMs=0.027，medianGflops=135.863

重点 shape 结果：
- decode-qkv：最快为 gemv-f32-colwise-64，0.025ms；tiled-f32-8x16xk16 为 0.028ms。
- decode-out-proj：最快为 gemv-f32-colwise-64，0.013ms；tiled-f32-8x16xk16 为 0.022ms。
- decode-mlp-up：最快为 tiled-f32-8x16xk16，0.025ms；gemv-f32-colwise-64 为 0.036ms。
- decode-mlp-down：最快为 gemv-f32-colwise-64，0.029ms；tiled-f32-8x16xk16 为 0.084ms。

结论：decode kernel 选择策略可以收敛：qkv / out-proj / mlp-down 使用 gemv-f32-colwise-64，mlp-up 使用 tiled-f32-8x16xk16。f16 decode 路径没有进入最终策略。
下一步动作：进入 buffer reuse / 端到端验证。先在 benchmark 层减少重复 buffer 创建，确认端到端管理成本是否已经开始主导；随后回到 Transformers.js baseline，对照 distilgpt2 与 gpt2 small 的真实生成指标。
备注：本轮结果仍是 synthetic GPT-2 family shape，不依赖实际模型权重；端到端 token/s 和 TTFT 仍需要单独跑模型 baseline。
```

### 2026-06-17 - Buffer reuse benchmark 结果

```text
日期：2026-06-17
结果文件：matmul-buffer-reuse-2026-06-17T08-41-29-328Z.json
浏览器：Edge 149.0.0.0
GPU adapter：NVIDIA Lovelace
是否支持 shader-f16：是
correctnessPassed：true
跳过的 kernel：无

实验范围：decode final 候选 kernel 与 4 个 decode shape。
对比方式：
- fresh-buffers：每轮创建 A/B/C/readback/shape buffer，运行后销毁。
- reuse-buffers：每个 kernel/shape 只创建一次 buffer，后续轮次复用。

生命周期汇总：
- fresh-buffers：resultCount=16，totalMedianMs=8.70，submitMedianMs=6.00，bufferCreationCount=720
- reuse-buffers：resultCount=16，totalMedianMs=7.95，submitMedianMs=5.45，bufferCreationCount=80

最终策略相关 shape：
- decode-qkv / gemv-f32-colwise-64：8.00ms -> 7.10ms，speedup=1.127，buffer 创建 45 -> 5。
- decode-out-proj / gemv-f32-colwise-64：3.10ms -> 3.00ms，speedup=1.033，buffer 创建 45 -> 5。
- decode-mlp-up / tiled-f32-8x16xk16：9.10ms -> 8.00ms，speedup=1.137，buffer 创建 45 -> 5。
- decode-mlp-down / gemv-f32-colwise-64：9.00ms -> 8.00ms，speedup=1.125，buffer 创建 45 -> 5。

观察：
- 复用 buffer 后，总体 median 从 8.70ms 降到 7.95ms，约 1.09 倍提升。
- buffer 创建次数从 720 降到 80，减少 9 倍。
- submitMedianMs 从 6.00ms 降到 5.45ms，说明管理开销有下降，但计算 kernel 本身不是本轮变量。
- f16 tiled 在 decode-qkv 与 decode-mlp-up 上复用后反而更慢，继续支持此前“不把 f16 作为主线”的判断。

结论：buffer reuse 值得保留，尤其是最终 decode 策略中的 GEMV 64 和 tiled-f32-8x16xk16 都有正收益。不过本 benchmark 每轮仍包含 readback，因此它更像管理成本探针，不等同于真实模型生成耗时。
下一步动作：回到端到端 baseline，分别记录 distilgpt2 与 Xenova/gpt2 的 warm run 指标；重点看 TTFT、Token/s、生成耗时和内存。若端到端指标仍被 JS / readback / 调度开销主导，再增加 no-readback 的 decode chain benchmark。
备注：当前 synthetic benchmark 已经完成 kernel 选择和 buffer 生命周期验证；后续不要继续扩大 tile search，优先验证真实 Transformers.js pipeline。
```

### 2026-06-17 - 端到端 baseline 单次 warm run

```text
日期：2026-06-17
结果文件：
- baseline-2026-06-17T08-48-34-025Z-xenova-distilgpt2-single-run.json
- baseline-2026-06-17T08-50-32-779Z-xenova-gpt2-single-run.json
浏览器：Edge 149.0.0.0
设备：WebGPU
是否为 warm run：是，两个结果均为 loadMs=0 且 loadCached=true
measuredRuns：1

distilgpt2 单次结果：
- promptTokens=10
- requestedNewTokens=32
- generatedTokens=19
- generationMs=235.70
- firstTokenMs=16.40
- avgInterTokenMs=7.07
- tokensPerSecond=80.61
- JS heap used=29.97MB

Xenova/gpt2 单次结果：
- promptTokens=10
- requestedNewTokens=32
- generatedTokens=32
- generationMs=572.30
- firstTokenMs=20.00
- avgInterTokenMs=17.81
- tokensPerSecond=55.91
- JS heap used=26.83MB

观察：
- 两个结果都是缓存后的 warm run，可以排除模型加载耗时。
- gpt2 small 比 distilgpt2 慢，Token/s 从 80.61 降到 55.91，符合模型更大的预期。
- TTFT 都较低，distilgpt2 为 16.40ms，gpt2 small 为 20.00ms，当前更明显的差距在后续 token 间隔。
- distilgpt2 只生成了 19 个 token，少于 requestedNewTokens=32，说明本次输出提前结束或 tokenizer 计数与 streamer callback 不完全一致；单次结果不适合作最终表格。

结论：端到端 warm baseline 已经跑通，真实生成指标没有暴露出模型加载干扰。当前数据可作为 smoke test，但因为 measuredRuns=1，且 distilgpt2 生成 token 数不足 32，不能作为最终性能结论。
下一步动作：使用页面中的“跑基线 5 次”按钮，分别对 distilgpt2 和 Xenova/gpt2 跑 warm-suite，并保存 `baseline-*-warm-suite.json`。后续以 warm-suite 的 median 作为正式端到端 baseline。
备注：跑 5 次时保持 prompt、生成 tokens=32、temperature=0 不变；不要刷新页面，先让模型缓存住。
```

### 2026-06-17 - distilgpt2 端到端 warm-suite

```text
日期：2026-06-17
结果文件：baseline-2026-06-17T08-52-53-742Z-xenova-distilgpt2-warm-suite.json
模型：Xenova/distilgpt2
浏览器：Edge 149.0.0.0
设备：WebGPU
warmupRuns：1
measuredRuns：5
是否为 warm run：是，全部 measured run 均为 loadMs=0 且 loadCached=true

配置：
- prompt：In the future, WebGPU will make browser AI
- promptTokens=10
- requestedNewTokens=32
- temperature=0

summary median：
- generationMedianMs=202.60
- firstTokenMedianMs=8.10
- avgInterTokenMedianMs=6.26
- tokensPerSecondMedian=93.78
- generatedTokensMedian=19

raw run 范围：
- generationMs：200.80 - 208.70
- firstTokenMs：7.80 - 8.40
- avgInterTokenMs：6.21 - 6.47
- tokensPerSecond：91.04 - 94.62
- JS heap used：664.15MB - 680.21MB

观察：
- 5 次 warm run 非常稳定，generationMs 抖动约 8ms，TTFT 抖动小于 1ms。
- 相比单次结果，TTFT 从 16.40ms 降到 8.10ms，Token/s 从 80.61 提高到 93.78；说明单次结果有明显偶发波动，正式记录应采用 warm-suite median。
- generatedTokensMedian 仍为 19，低于 requestedNewTokens=32；这主要影响 Token/s 与 gpt2 的直接横向比较，因为两者实际生成 token 数不同。

结论：distilgpt2 的端到端 warm baseline 可以暂定为 TTFT=8.10ms、Token/s=93.78、generation=202.60ms，但该结论只适用于当前 prompt 在 temperature=0 下生成 19 个 token 的情况。
下一步动作：继续跑 Xenova/gpt2 的“跑基线 5 次”，保存 `baseline-*-xenova-gpt2-warm-suite.json`。拿到 gpt2 warm-suite 后，再决定是否需要换一个不会提前结束的 prompt 来统一 32 token 对比。
备注：如果后续要做论文式表格，建议增加一个固定 prompt，要求两个模型都稳定生成满 32 token，避免 distilgpt2 提前结束带来的吞吐偏差。
```

### 2026-06-17 - Xenova/gpt2 端到端 warm-suite

```text
日期：2026-06-17
结果文件：baseline-2026-06-17T08-52-36-121Z-xenova-gpt2-warm-suite.json
模型：Xenova/gpt2
浏览器：Edge 149.0.0.0
设备：WebGPU
warmupRuns：1
measuredRuns：5
是否为 warm run：是，全部 measured run 均为 loadMs=0 且 loadCached=true

配置：
- prompt：In the future, WebGPU will make browser AI
- promptTokens=10
- requestedNewTokens=32
- temperature=0

summary median：
- generationMedianMs=518.90
- firstTokenMedianMs=19.50
- avgInterTokenMedianMs=16.13
- tokensPerSecondMedian=61.67
- generatedTokensMedian=32

raw run 范围：
- generationMs：511.50 - 565.90
- firstTokenMs：18.80 - 20.70
- avgInterTokenMs：15.83 - 17.58
- tokensPerSecond：56.55 - 62.56
- JS heap used：26.17MB - 39.13MB

与 distilgpt2 warm-suite 对比：
- TTFT：gpt2 为 19.50ms，distilgpt2 为 8.10ms，gpt2 约 2.41 倍。
- generation median：gpt2 为 518.90ms，distilgpt2 为 202.60ms，gpt2 约 2.56 倍。
- Token/s：gpt2 为 61.67，distilgpt2 为 93.78，gpt2 约为 distilgpt2 的 65.76%。
- generatedTokens：gpt2 稳定生成 32，distilgpt2 只生成 19，因此吞吐横向比较需要谨慎。

观察：
- gpt2 的 5 次 measured run 全部生成满 32 token，适合作为当前 prompt 下的正式 gpt2 baseline。
- gpt2 的 TTFT 与后续 token 间隔都明显高于 distilgpt2，符合模型规模更大的预期。
- raw run 中第一轮 generationMs=565.90ms，后续多在 511.50 - 549.20ms；中位数仍可用，但后续如果做正式报告，建议保留 raw run 范围。

结论：Xenova/gpt2 的端到端 warm baseline 可以记录为 TTFT=19.50ms、Token/s=61.67、generation=518.90ms、generatedTokens=32。至此真实模型 baseline 已经跑通，当前 synthetic kernel 优化阶段可以收束。
下一步动作：为了得到更公平的 distilgpt2 vs gpt2 对比，换一个更不容易提前结束的 prompt，固定 temperature=0、生成 tokens=32，再分别跑两组 warm-suite。若只关心 gpt2 small 目标模型，则可以直接进入报告整理或 no-readback decode chain 作为补充实验。
备注：当前项目的底层 kernel benchmark 与真实模型 baseline 已经形成闭环；不要再继续盲目扩大 MatMul tile 搜索。
```

### 模板

```text
日期：
结果文件：
浏览器：
GPU adapter：
是否支持 shader-f16：
correctnessPassed：
跳过的 kernel：

Kernel summary：
- tiled-f32-16x16-specialized：
- tiled-f32-8x16xk16：
- tiled-f16-16x16-specialized：
- tiled-f16-8x16xk16：

重点 shape 结果：
- decode-qkv：
- decode-out-proj：
- decode-mlp-up：
- decode-mlp-down：
- prefill64-qkv：
- prefill64-mlp-up：
- prefill64-mlp-down：

结论：
下一步动作：
备注：
```
