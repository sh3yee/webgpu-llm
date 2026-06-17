# MatMul / Linear Benchmark Results

浏览器不能在未授权的情况下直接写入项目源码目录，所以页面会把 benchmark 结果下载成 JSON 文件。

请将下载得到的 MatMul benchmark JSON 放在这个目录中归档。

当前 decode kernel 策略已经收敛。具体实验过程、判断标准和记录模板见：

```text
src/matmul-linear-optimization/results/EXPERIMENT_LOG.md
```

建议命名：

- `matmul-baseline-naive-f32.json`
- `matmul-comparison-naive-vs-tiled-f32.json`
- `matmul-tile-search-f32.json`
- `matmul-rect-tile-search-f32.json`
- `matmul-focused-tile-comparison-f32.json`
- `matmul-f32-f16-comparison.json`
- `matmul-tiled-f32-16x16.json`
- `matmul-tiled-f16-16x16.json`
- `matmul-buffer-reuse.json`

每个结果文件都应包含：

- `summary`
- `results`
- 每个 shape 的 `totalTimesMs`
- 每个 shape 的 `avgDispatchTimesMs`
- `totalMedianMs`
- `avgDispatchMedianMs`
- `gflops`
- `correctness`
- GPU adapter 和浏览器信息

## 当前记录重点

已经完成的 `matmul-f32-f16-comparison-*.json` 说明：f16 correctness 通过，但没有在关键 prefill shape 上稳定胜过 f32。已经完成的 `gemv-decode-comparison-*.json` 与 `gemv-decode-workgroup-search-*.json` 说明：GEMV 64 是有效 decode 候选。已经完成的 `decode-final-comparison-*.json` 说明：decode 策略可以收敛。已经完成的 `matmul-buffer-reuse-*.json` 说明：buffer reuse 可以减少管理成本，但它仍是 synthetic benchmark，不等同于真实模型生成耗时。

当前 decode kernel 策略：

- `decode-qkv`: `gemv-f32-colwise-64`
- `decode-out-proj`: `gemv-f32-colwise-64`
- `decode-mlp-up`: `tiled-f32-8x16xk16`
- `decode-mlp-down`: `gemv-f32-colwise-64`

当前 buffer reuse 结论：

- correctness 已通过。
- fresh-buffers 总体 median 为 8.70ms，reuse-buffers 为 7.95ms，约 1.09 倍提升。
- buffer 创建次数从 720 降到 80，减少 9 倍。
- 最终策略相关 shape 中，qkv、mlp-up、mlp-down 都有明确收益；out-proj 因形状较小，收益较弱。
- f16 tiled 在部分 shape 上复用后反而更慢，继续不作为主线。

已经归档的 `baseline-*-single-run.json` 说明：真实模型 warm run 已经跑通，但单次结果只能作为 smoke test，不能作为最终性能表。已经完成的 `baseline-*-xenova-distilgpt2-warm-suite.json` 显示：distilgpt2 的 warm median 为 TTFT=8.10ms、Token/s=93.78、generation=202.60ms，但当前 prompt 只生成了 19 个 token。已经完成的 `baseline-*-xenova-gpt2-warm-suite.json` 显示：gpt2 的 warm median 为 TTFT=19.50ms、Token/s=61.67、generation=518.90ms，并稳定生成 32 个 token。

当前真实模型 baseline：

- `Xenova/distilgpt2`: TTFT=8.10ms，Token/s=93.78，generation=202.60ms，generatedTokens=19
- `Xenova/gpt2`: TTFT=19.50ms，Token/s=61.67，generation=518.90ms，generatedTokens=32

下一轮如果要做公平横向对比，建议换一个更不容易提前结束的 prompt，再分别点击“跑基线 5 次”，保证两个模型都生成满 32 token。记录这些指标：

- TTFT
- Token/s
- 生成耗时
- Prompt tokens 与生成 tokens
- JS heap
- GPU adapter 与浏览器版本

回看 f32 / f16 对比时，重点看：

- f16 kernel 是否因为缺少 `shader-f16` 被跳过
- `summary.correctnessPassed` 是否为 `true`
- `tiled-f16-16x16-specialized` 是否稳定超过 `tiled-f32-16x16-specialized`
- `tiled-f16-8x16xk16` 是否在 decode shape 上超过或接近 `tiled-f32-8x16xk16`
