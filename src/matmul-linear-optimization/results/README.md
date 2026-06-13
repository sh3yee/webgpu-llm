# MatMul / Linear Benchmark Results

浏览器不能在未授权的情况下直接写入项目源码目录，所以页面会把 benchmark 结果下载成 JSON 文件。

请将下载得到的 MatMul benchmark JSON 放在这个目录中归档。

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
