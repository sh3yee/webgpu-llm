# MatMul / Linear 层性能优化实验

## 目标

这次实验聚焦 LLM 推理中最核心的 MatMul / Linear 层性能优化。当前主应用已经能通过 Transformers.js + WebGPU 跑通文本生成，但主推理链路里的 MatMul / Linear kernel 由底层 WebGPU backend 管理，直接在完整 LLM 推理里观察性能变化，很难判断变快或变慢来自哪个 kernel。

因此本实验先建立独立、可控、可重复的 MatMul benchmark。我们先在 GPT-2 / distilgpt2 的真实 Linear shape 上验证 kernel 设计，再决定哪些优化值得迁移到完整推理链路或后续自研 kernel。

## 为什么先单独做 MatMul benchmark

主应用入口调用的是 `pipeline("text-generation", modelId, { device: "webgpu" })`。这能证明模型可跑通，但它把 MatMul、bias、activation、attention、buffer 管理和 dispatch 调度都封装在库内部。

独立 benchmark 的作用是拆出一个变量：只测 MatMul / Linear。这样每轮实验都能明确回答：

- 当前 shape 的计算量是多少
- 当前 kernel 是否正确
- workgroup size / tile size 是否真的带来收益
- 优化对 decode 和 prefill 是否表现不同
- 性能变化是计算改进，还是被 dispatch/synchronization 开销掩盖

## 实验范围

优先覆盖 GPT-2 / distilgpt2 类模型中的典型 Linear 层形状：

- QKV projection: `M x 768 * 768 x 2304`
- Output projection: `M x 768 * 768 x 768`
- MLP up projection: `M x 768 * 768 x 3072`
- MLP down projection: `M x 3072 * 3072 x 768`

选择这些 shape 的原因：

- 当前项目页面里的 `Xenova/distilgpt2` 和 `Xenova/gpt2` 都属于 GPT-2 系列，hidden size 是 `768`。
- QKV projection 会把 hidden 映射到 `3 * hidden = 2304`，是 attention 前的主要 Linear 层。
- Output projection 是 `768 -> 768`，代表 attention 输出回投影。
- MLP up 是 `768 -> 3072`，对应 GPT-2 中 `4 * hidden` 的 feed-forward 扩张。
- MLP down 是 `3072 -> 768`，上一轮 baseline 显示 naive kernel 在这个 shape 上最慢，因此需要重点观察。

其中 `M` 分两类：

- decode 场景: `M = 1`
- prefill 场景: `M = 16, 32, 64`

选择这些 `M` 的原因：

- `M = 1` 对应逐 token decode，更接近 GEMV，是生成阶段每个新 token 都会反复发生的热点。
- `M = 16 / 32 / 64` 对应不同 prompt length 的 prefill，小到中等长度 prompt 更贴近浏览器端小模型实验。
- 如果只测大方阵 MatMul，会错过 decode 阶段 row 方向大量线程浪费的问题。

## 指标

每次 benchmark 至少记录：

- kernel 名称，例如 `naive-f32`、`tiled-f32-16x16-specialized`
- shape: `m`、`k`、`n`
- workgroup size
- tile size
- tileK
- warmup iterations
- measured iterations
- repeat dispatches
- total times
- average dispatch times
- median / min / max
- GFLOPS
- correctness check 是否通过
- GPU adapter
- browser user agent
- timestamp

### 为什么使用 median

浏览器 WebGPU 有调度噪声，单次耗时可能被系统负载、driver scheduling、页面状态影响。median 比 mean 更不容易被偶发 spike 误导，因此所有结论优先看 median。

### 为什么记录 raw runs

summary 只能说明大概趋势，raw runs 能判断数据是否稳定。例如某个 kernel 可能 median 很好，但 5 次里有 2 次明显抖动，这种 kernel 不一定适合作为默认实现。

## 计时方法

### repeatDispatches

首次 naive baseline 如果每次只 dispatch 一次，很容易主要测到 WebGPU submit / synchronization 固定开销，而不是 MatMul kernel 本身。早期结果中几乎所有 shape 都在 `~3ms`，说明测到的是 dispatch/sync latency。

当前 benchmark 使用：

- `warmupIterations = 2`
- `iterations = 5`
- `repeatDispatches = 100`

选择这些参数的原因：

- `warmupIterations = 2` 用来消化 pipeline 创建后的首次执行、driver 准备和缓存影响。
- `iterations = 5` 能得到基本稳定的 median，同时避免浏览器 benchmark 时间过长。
- `repeatDispatches = 100` 在同一个 command buffer 里重复 dispatch，再用总耗时除以 100，能摊薄 `queue.submit()` 和 `queue.onSubmittedWorkDone()` 的固定开销。
- 100 次是折中值：足够摊薄 fixed overhead，又不会让每个 shape 太慢，方便频繁迭代。

结果中重点看：

- `totalMedianMs`: 100 次 dispatch 的总耗时中位数
- `avgDispatchMedianMs`: 单次 dispatch 的平均耗时中位数

## 实验步骤

### 1. 建立 naive f32 baseline

naive kernel 的设计：

- 每个 output element 对应一个 shader invocation
- 每个 invocation 独立遍历 K 维度
- 不使用 workgroup memory
- 不做 tiling
- 使用 f32
- 使用固定初始化数据
- 和 CPU reference 做 sampled correctness check

选择 naive kernel 的原因：

- 它是最简单、最容易验证正确性的 baseline。
- 它能暴露最明显的访存瓶颈，尤其是 `M x 3072 * 3072 x 768` 这类长 K 维度 shape。
- 后续所有 tiled / f16 / buffer reuse 优化都需要和它对比，才能量化收益。

这一阶段只回答一个问题：最基础 MatMul 在目标 shape 上有多慢。

### 2. 校准 benchmark 计时

早期单 dispatch 计时发现所有 shape 几乎都在 `~3ms`，无法反映计算量差异。原因是 WebGPU submit 和同步等待开销主导了测量结果。

因此改为 repeat dispatch：

```text
一个 command buffer 中 dispatch 100 次
submit 一次
等待完成一次
totalMs / 100 = avgDispatchMs
```

选择这个方法的原因：

- 能保留浏览器端真实 WebGPU 执行路径。
- 不需要 timestamp query，也能先得到可用数据。
- 能让不同 shape 的计算量差异显现出来。

### 3. 实现 tiled f32 MatMul

第一版 tiled kernel 使用：

- tile size: `16 x 16`
- tileK: `16`
- workgroup size: `16 x 16`
- workgroup memory 缓存 A tile 和 B tile
- 每个 workgroup 计算一个 output tile

选择 `16 x 16 x k16` 的原因：

- 256 threads/workgroup 是 WebGPU 常见限制下的上限，能充分利用并行度。
- `16 x 16` 是 MatMul 里常见的入门 tile，结构简单，容易和 naive 对比。
- `tileK = 16` 让每轮 workgroup 缓存 `16` 个 K 维片段，能明显减少 global memory 重复读取。
- 对 GPT-2 的 `768` 和 `3072` 来说，16 都能整除，边界处理少。

这一轮结果显示 `tiled-f32-16x16` 对 `mlp-down` 提升很大，因此确认 workgroup memory 是有效方向。

### 4. square tile search

测试过：

- `8 x 8 x k8`
- `16 x 16 x k16`
- `32 x 32 x k32`

选择这些参数的原因：

- `8 x 8` 线程数少，可能更适合 `M = 1` 的 decode 场景，因为 row 方向浪费更少。
- `16 x 16` 是上一轮有效默认值。
- `32 x 32` 原本用于测试更大 tile 是否提升吞吐，但它需要 1024 threads/workgroup。

实验结论：

- `32 x 32` correctness 全失败，且耗时异常低，说明它是无效 kernel。原因是 1024 threads/workgroup 超过 WebGPU 常见限制。
- `8 x 8` 没有全面超过 `16 x 16`。
- `16 x 16` 仍然是更稳的默认方向。

因此移除 `32 x 32`。

### 5. rectangular tile search

随后测试 rectangular tile：

- `8 x 16 x k16`
- `16 x 8 x k16`
- `8 x 32 x k16`
- `32 x 8 x k16`

选择这些参数的原因：

- `8 x 16` 和 `8 x 32` 减少 row 方向线程，更可能适合 `M = 1` 的 decode 场景。
- `16 x 8` 和 `32 x 8` 增加 row 方向覆盖，更可能适合 prefill 场景。
- 这些配置的 workgroup threads 都不超过 256，符合 WebGPU 常见限制。
- `tileK = 16` 保持和有效的 `16 x 16` baseline 一致，避免同时改变输出 tile 和 K tile 两个变量。

为了支持 rectangular tile，benchmark 改成 workgroup 内线性协作加载：

- 将 local invocation flatten 成 `localLinearIndex`
- 用循环加载完整 A tile
- 用循环加载完整 B tile
- 再 barrier 后做 K 维累加

选择这种加载方式的原因：

- square tile 可以一线程加载一个 A/B 元素，但 rectangular tile 的 A tile 和 B tile 大小不同，简单映射会漏加载。
- 线性协作加载能保证 correctness，适合搜索多种 tile shape。

实验结论：

- rectangular tile correctness 全通过。
- 非方形 tile 没有全面超过 `16 x 16`。
- `8 x 16` 对部分 decode shape 有价值，尤其是 `decode-mlp-up`。
- `32 x 8` 收益较弱，已从聚焦候选中移除。
- `8 x 8 x k8` 收益较弱，已从聚焦候选中移除。

### 6. focused tile comparison

当前 benchmark 聚焦比较：

- `naive-f32`
- `tiled-f32-16x16-specialized`
- `tiled-f32-8x16xk16`
- `tiled-f32-16x8xk16`
- `tiled-f32-16x16xk16`
- `tiled-f32-8x32xk16`

选择这些候选的原因：

- `naive-f32` 保留为 baseline。
- `tiled-f32-16x16-specialized` 是早期表现最好的 square tiled kernel，需要作为默认候选保留。
- `tiled-f32-16x16xk16` 是 generic loader 版本，用于判断 specialized loader 和 generic loader 的差距。
- `8 x 16 x k16` 和 `8 x 32 x k16` 针对 decode 场景，减少 row 方向浪费。
- `16 x 8 x k16` 用于对照更偏 row 方向的 tile 是否适合 prefill。

输出文件命名：

```text
matmul-focused-tile-comparison-*-f32.json
```

这一轮要回答的问题：

- 默认 f32 tiled kernel 是否应选择 `tiled-f32-16x16-specialized`
- decode `mlp-up` 是否值得单独选择 `8 x 16` 或 `8 x 32`
- generic loader 是否比 specialized loader 慢
- 是否已经可以进入 f16 path

### 7. 增加 f16 path

在设备支持 `shader-f16` 时加入 f16 kernel。当前只给 f32 阶段胜出的两个候选添加 f16 path：

- `tiled-f16-16x16-specialized`
- `tiled-f16-8x16xk16`

选择这两个 f16 候选的原因：

- `16 x 16 specialized` 是当前最适合作为默认 f32 kernel 的候选。
- `8 x 16` 在 `decode-mlp-up` 上表现最好，是唯一值得单独保留的 decode 特化候选。
- 不给所有 tile 都做 f16，可以避免变量重新发散。

当前 f16 实现策略：

- 检查 adapter feature 是否支持 `shader-f16`。
- 如果设备不支持 `shader-f16`，自动跳过 f16 kernel，并在 report 的 `skippedKernels` 中记录原因。
- JS 侧将 Float32 输入转换为 IEEE half 的 `Uint16Array` 后写入 GPU buffer。
- shader 中 A/B 使用 `array<f16>`，workgroup tile 也使用 f16。
- 累加使用 f32，输出 C 仍写入 f32 buffer，方便和 f32 CPU reference 对比。
- f16 correctness tolerance 放宽到 `0.25`，避免半精度量化误差导致误判。

选择 f16 放在 tile search 之后的原因：

- 如果 f32 kernel 结构还没确定，直接做 f16 会混淆变量。
- f16 的收益可能来自数据类型，也可能来自 tile shape，必须先把 f32 的结构基线稳定下来。
- f16 correctness 需要更宽松的误差阈值，不适合作为早期 debugging 入口。

### 8. Buffer 复用

避免每次 benchmark 都重复创建 buffer：

- 初始化阶段创建 input / output / uniform / readback buffer
- 每轮只更新必要数据
- 记录 buffer 创建次数
- 对比复用前后的端到端 benchmark 时间

选择 buffer reuse 放在 kernel 搜索后的原因：

- 当前 benchmark 的 kernel timing 已经通过 repeat dispatch 摊薄了 submit/sync 开销。
- buffer reuse 更接近完整应用端到端优化，会影响 JS/WebGPU 管理成本。
- 先确定 kernel，再优化 buffer 生命周期，结论更清楚。

### 9. 减少 dispatch 和小 kernel 开销

在 MatMul benchmark 稳定后，再考虑：

- 合并 bias add
- 合并 activation
- 减少小 kernel dispatch 次数
- 针对 `M = 1` 做专门 GEMV kernel

选择最后做这些的原因：

- 完整 LLM decode 阶段会遇到很多小 kernel，dispatch overhead 很重要。
- 但 kernel fusion 会改变计算图，不再是单纯 MatMul benchmark。
- 需要先知道单个 MatMul kernel 的最优形态，再决定 fusion 是否值得。

## 保存结果

每次实验结果保存为 JSON，建议放在：

```text
src/matmul-linear-optimization/results/
```

建议命名：

- `matmul-baseline-*-naive-f32.json`
- `matmul-comparison-*-naive-vs-tiled-f32.json`
- `matmul-tile-search-*-f32.json`
- `matmul-rect-tile-search-*-f32.json`
- `matmul-focused-tile-comparison-*-f32.json`
- `matmul-tiled-f16-*.json`
- `matmul-buffer-reuse-*.json`

每个 JSON 必须包含原始 runs 和 summary，不能只保存最终结论。

## 当前状态

- 主应用端到端 baseline 按钮已添加
- MatMul / Linear 实验目录已建立
- 独立 MatMul benchmark 已接入页面
- naive f32 baseline 已完成
- repeat dispatch 计时已完成
- specialized `16 x 16` tiled f32 已验证有效
- rectangular tile search 已完成
- focused tile comparison 已完成
- 默认 f32 候选收敛到 `tiled-f32-16x16-specialized`
- decode `mlp-up` 特化候选收敛到 `tiled-f32-8x16xk16`
- 当前正在测试 f32/f16 对比
- 下一步：根据 f16 结果决定是否保留 f16 path，或者进入专门 GEMV kernel
