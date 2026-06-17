const DEFAULT_SHAPES = [
  { name: "decode-qkv", m: 1, k: 768, n: 2304 },
  { name: "decode-out-proj", m: 1, k: 768, n: 768 },
  { name: "decode-mlp-up", m: 1, k: 768, n: 3072 },
  { name: "decode-mlp-down", m: 1, k: 3072, n: 768 },
  { name: "prefill16-qkv", m: 16, k: 768, n: 2304 },
  { name: "prefill16-out-proj", m: 16, k: 768, n: 768 },
  { name: "prefill16-mlp-up", m: 16, k: 768, n: 3072 },
  { name: "prefill16-mlp-down", m: 16, k: 3072, n: 768 },
  { name: "prefill32-qkv", m: 32, k: 768, n: 2304 },
  { name: "prefill32-out-proj", m: 32, k: 768, n: 768 },
  { name: "prefill32-mlp-up", m: 32, k: 768, n: 3072 },
  { name: "prefill32-mlp-down", m: 32, k: 3072, n: 768 },
  { name: "prefill64-qkv", m: 64, k: 768, n: 2304 },
  { name: "prefill64-out-proj", m: 64, k: 768, n: 768 },
  { name: "prefill64-mlp-up", m: 64, k: 768, n: 3072 },
  { name: "prefill64-mlp-down", m: 64, k: 3072, n: 768 },
];

const DECODE_SHAPES = DEFAULT_SHAPES.filter((shape) => shape.m === 1);

const F32_BINDINGS = `
struct Shape {
  m: u32,
  k: u32,
  n: u32,
};

@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> c: array<f32>;
@group(0) @binding(3) var<uniform> shape: Shape;
`;

const F16_BINDINGS = `
enable f16;

struct Shape {
  m: u32,
  k: u32,
  n: u32,
};

@group(0) @binding(0) var<storage, read> a: array<f16>;
@group(0) @binding(1) var<storage, read> b: array<f16>;
@group(0) @binding(2) var<storage, read_write> c: array<f32>;
@group(0) @binding(3) var<uniform> shape: Shape;
`;

const NAIVE_F32_SHADER = `
${F32_BINDINGS}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
  let row = global_id.y;
  let col = global_id.x;

  if (row >= shape.m || col >= shape.n) {
    return;
  }

  var sum = 0.0;
  for (var i = 0u; i < shape.k; i = i + 1u) {
    sum = sum + a[row * shape.k + i] * b[i * shape.n + col];
  }

  c[row * shape.n + col] = sum;
}
`;

function createSpecialized16x16F32Shader() {
  return `
${F32_BINDINGS}

const TILE_SIZE = 16u;
var<workgroup> tileA: array<f32, 256>;
var<workgroup> tileB: array<f32, 256>;

@compute @workgroup_size(16, 16)
fn main(
  @builtin(global_invocation_id) global_id: vec3<u32>,
  @builtin(local_invocation_id) local_id: vec3<u32>
) {
  let row = global_id.y;
  let col = global_id.x;
  let localRow = local_id.y;
  let localCol = local_id.x;
  let tileCount = (shape.k + TILE_SIZE - 1u) / TILE_SIZE;

  var sum = 0.0;

  for (var tile = 0u; tile < tileCount; tile = tile + 1u) {
    let aCol = tile * TILE_SIZE + localCol;
    let bRow = tile * TILE_SIZE + localRow;
    let localIndex = localRow * TILE_SIZE + localCol;

    if (row < shape.m && aCol < shape.k) {
      tileA[localIndex] = a[row * shape.k + aCol];
    } else {
      tileA[localIndex] = 0.0;
    }

    if (bRow < shape.k && col < shape.n) {
      tileB[localIndex] = b[bRow * shape.n + col];
    } else {
      tileB[localIndex] = 0.0;
    }

    workgroupBarrier();

    for (var i = 0u; i < TILE_SIZE; i = i + 1u) {
      sum = sum + tileA[localRow * TILE_SIZE + i] * tileB[i * TILE_SIZE + localCol];
    }

    workgroupBarrier();
  }

  if (row < shape.m && col < shape.n) {
    c[row * shape.n + col] = sum;
  }
}
`;
}

function createSpecialized16x16Kernel() {
  return {
    name: "tiled-f32-16x16-specialized",
    shader: createSpecialized16x16F32Shader(),
    workgroupSize: [16, 16],
    tileSize: [16, 16],
    tileK: 16,
    dtype: "f32",
    requiredFeatures: [],
  };
}

function createRectTiledF32Shader(tileRows, tileCols, tileK) {
  const tileAElements = tileRows * tileK;
  const tileBElements = tileK * tileCols;
  const threadCount = tileRows * tileCols;

  return `
${F32_BINDINGS}

const TILE_ROWS = ${tileRows}u;
const TILE_COLS = ${tileCols}u;
const TILE_K = ${tileK}u;
const THREAD_COUNT = ${threadCount}u;
const TILE_A_ELEMENTS = ${tileAElements}u;
const TILE_B_ELEMENTS = ${tileBElements}u;
var<workgroup> tileA: array<f32, ${tileAElements}>;
var<workgroup> tileB: array<f32, ${tileBElements}>;

@compute @workgroup_size(${tileCols}, ${tileRows})
fn main(
  @builtin(workgroup_id) workgroup_id: vec3<u32>,
  @builtin(local_invocation_id) local_id: vec3<u32>
) {
  let localRow = local_id.y;
  let localCol = local_id.x;
  let localLinearIndex = localRow * TILE_COLS + localCol;
  let row = workgroup_id.y * TILE_ROWS + localRow;
  let col = workgroup_id.x * TILE_COLS + localCol;
  let tileCount = (shape.k + TILE_K - 1u) / TILE_K;

  var sum = 0.0;

  for (var tile = 0u; tile < tileCount; tile = tile + 1u) {
    for (var index = localLinearIndex; index < TILE_A_ELEMENTS; index = index + THREAD_COUNT) {
      let aRow = index / TILE_K;
      let aColInTile = index % TILE_K;
      let globalRow = workgroup_id.y * TILE_ROWS + aRow;
      let globalCol = tile * TILE_K + aColInTile;

      if (globalRow < shape.m && globalCol < shape.k) {
        tileA[index] = a[globalRow * shape.k + globalCol];
      } else {
        tileA[index] = 0.0;
      }
    }

    for (var index = localLinearIndex; index < TILE_B_ELEMENTS; index = index + THREAD_COUNT) {
      let bRowInTile = index / TILE_COLS;
      let bCol = index % TILE_COLS;
      let globalRow = tile * TILE_K + bRowInTile;
      let globalCol = workgroup_id.x * TILE_COLS + bCol;

      if (globalRow < shape.k && globalCol < shape.n) {
        tileB[index] = b[globalRow * shape.n + globalCol];
      } else {
        tileB[index] = 0.0;
      }
    }

    workgroupBarrier();

    for (var i = 0u; i < TILE_K; i = i + 1u) {
      sum = sum + tileA[localRow * TILE_K + i] * tileB[i * TILE_COLS + localCol];
    }

    workgroupBarrier();
  }

  if (row < shape.m && col < shape.n) {
    c[row * shape.n + col] = sum;
  }
}
`;
}

function createTiledKernel(tileRows, tileCols, tileK = 16) {
  return {
    name: `tiled-f32-${tileRows}x${tileCols}xk${tileK}`,
    shader: createRectTiledF32Shader(tileRows, tileCols, tileK),
    workgroupSize: [tileCols, tileRows],
    tileSize: [tileRows, tileCols],
    tileK,
    dtype: "f32",
    requiredFeatures: [],
  };
}

function createSpecialized16x16F16Shader() {
  return `
${F16_BINDINGS}

const TILE_SIZE = 16u;
var<workgroup> tileA: array<f16, 256>;
var<workgroup> tileB: array<f16, 256>;

@compute @workgroup_size(16, 16)
fn main(
  @builtin(global_invocation_id) global_id: vec3<u32>,
  @builtin(local_invocation_id) local_id: vec3<u32>
) {
  let row = global_id.y;
  let col = global_id.x;
  let localRow = local_id.y;
  let localCol = local_id.x;
  let tileCount = (shape.k + TILE_SIZE - 1u) / TILE_SIZE;

  var sum = 0.0;

  for (var tile = 0u; tile < tileCount; tile = tile + 1u) {
    let aCol = tile * TILE_SIZE + localCol;
    let bRow = tile * TILE_SIZE + localRow;
    let localIndex = localRow * TILE_SIZE + localCol;

    if (row < shape.m && aCol < shape.k) {
      tileA[localIndex] = a[row * shape.k + aCol];
    } else {
      tileA[localIndex] = 0.0h;
    }

    if (bRow < shape.k && col < shape.n) {
      tileB[localIndex] = b[bRow * shape.n + col];
    } else {
      tileB[localIndex] = 0.0h;
    }

    workgroupBarrier();

    for (var i = 0u; i < TILE_SIZE; i = i + 1u) {
      sum = sum + f32(tileA[localRow * TILE_SIZE + i]) * f32(tileB[i * TILE_SIZE + localCol]);
    }

    workgroupBarrier();
  }

  if (row < shape.m && col < shape.n) {
    c[row * shape.n + col] = sum;
  }
}
`;
}

function createRectTiledF16Shader(tileRows, tileCols, tileK) {
  const tileAElements = tileRows * tileK;
  const tileBElements = tileK * tileCols;
  const threadCount = tileRows * tileCols;

  return `
${F16_BINDINGS}

const TILE_ROWS = ${tileRows}u;
const TILE_COLS = ${tileCols}u;
const TILE_K = ${tileK}u;
const THREAD_COUNT = ${threadCount}u;
const TILE_A_ELEMENTS = ${tileAElements}u;
const TILE_B_ELEMENTS = ${tileBElements}u;
var<workgroup> tileA: array<f16, ${tileAElements}>;
var<workgroup> tileB: array<f16, ${tileBElements}>;

@compute @workgroup_size(${tileCols}, ${tileRows})
fn main(
  @builtin(workgroup_id) workgroup_id: vec3<u32>,
  @builtin(local_invocation_id) local_id: vec3<u32>
) {
  let localRow = local_id.y;
  let localCol = local_id.x;
  let localLinearIndex = localRow * TILE_COLS + localCol;
  let row = workgroup_id.y * TILE_ROWS + localRow;
  let col = workgroup_id.x * TILE_COLS + localCol;
  let tileCount = (shape.k + TILE_K - 1u) / TILE_K;

  var sum = 0.0;

  for (var tile = 0u; tile < tileCount; tile = tile + 1u) {
    for (var index = localLinearIndex; index < TILE_A_ELEMENTS; index = index + THREAD_COUNT) {
      let aRow = index / TILE_K;
      let aColInTile = index % TILE_K;
      let globalRow = workgroup_id.y * TILE_ROWS + aRow;
      let globalCol = tile * TILE_K + aColInTile;

      if (globalRow < shape.m && globalCol < shape.k) {
        tileA[index] = a[globalRow * shape.k + globalCol];
      } else {
        tileA[index] = 0.0h;
      }
    }

    for (var index = localLinearIndex; index < TILE_B_ELEMENTS; index = index + THREAD_COUNT) {
      let bRowInTile = index / TILE_COLS;
      let bCol = index % TILE_COLS;
      let globalRow = tile * TILE_K + bRowInTile;
      let globalCol = workgroup_id.x * TILE_COLS + bCol;

      if (globalRow < shape.k && globalCol < shape.n) {
        tileB[index] = b[globalRow * shape.n + globalCol];
      } else {
        tileB[index] = 0.0h;
      }
    }

    workgroupBarrier();

    for (var i = 0u; i < TILE_K; i = i + 1u) {
      sum = sum + f32(tileA[localRow * TILE_K + i]) * f32(tileB[i * TILE_COLS + localCol]);
    }

    workgroupBarrier();
  }

  if (row < shape.m && col < shape.n) {
    c[row * shape.n + col] = sum;
  }
}
`;
}

function createSpecialized16x16F16Kernel() {
  return {
    name: "tiled-f16-16x16-specialized",
    shader: createSpecialized16x16F16Shader(),
    workgroupSize: [16, 16],
    tileSize: [16, 16],
    tileK: 16,
    dtype: "f16",
    requiredFeatures: ["shader-f16"],
  };
}

function createTiledF16Kernel(tileRows, tileCols, tileK = 16) {
  return {
    name: `tiled-f16-${tileRows}x${tileCols}xk${tileK}`,
    shader: createRectTiledF16Shader(tileRows, tileCols, tileK),
    workgroupSize: [tileCols, tileRows],
    tileSize: [tileRows, tileCols],
    tileK,
    dtype: "f16",
    requiredFeatures: ["shader-f16"],
  };
}

function createGemvF32Shader(workgroupSize) {
  return `
${F32_BINDINGS}

const WORKGROUP_SIZE = ${workgroupSize}u;
var<workgroup> partialSums: array<f32, ${workgroupSize}>;

@compute @workgroup_size(${workgroupSize})
fn main(
  @builtin(workgroup_id) workgroup_id: vec3<u32>,
  @builtin(local_invocation_id) local_id: vec3<u32>
) {
  let col = workgroup_id.x;
  let localIndex = local_id.x;

  var sum = 0.0;
  for (var i = localIndex; i < shape.k; i = i + WORKGROUP_SIZE) {
    sum = sum + a[i] * b[i * shape.n + col];
  }

  partialSums[localIndex] = sum;
  workgroupBarrier();

  var stride = WORKGROUP_SIZE / 2u;
  loop {
    if (localIndex < stride) {
      partialSums[localIndex] = partialSums[localIndex] + partialSums[localIndex + stride];
    }

    workgroupBarrier();

    if (stride == 1u) {
      break;
    }
    stride = stride / 2u;
  }

  if (localIndex == 0u) {
    c[col] = partialSums[0];
  }
}
`;
}

function createGemvF16Shader(workgroupSize) {
  return `
${F16_BINDINGS}

const WORKGROUP_SIZE = ${workgroupSize}u;
var<workgroup> partialSums: array<f32, ${workgroupSize}>;

@compute @workgroup_size(${workgroupSize})
fn main(
  @builtin(workgroup_id) workgroup_id: vec3<u32>,
  @builtin(local_invocation_id) local_id: vec3<u32>
) {
  let col = workgroup_id.x;
  let localIndex = local_id.x;

  var sum = 0.0;
  for (var i = localIndex; i < shape.k; i = i + WORKGROUP_SIZE) {
    sum = sum + f32(a[i]) * f32(b[i * shape.n + col]);
  }

  partialSums[localIndex] = sum;
  workgroupBarrier();

  var stride = WORKGROUP_SIZE / 2u;
  loop {
    if (localIndex < stride) {
      partialSums[localIndex] = partialSums[localIndex] + partialSums[localIndex + stride];
    }

    workgroupBarrier();

    if (stride == 1u) {
      break;
    }
    stride = stride / 2u;
  }

  if (localIndex == 0u) {
    c[col] = partialSums[0];
  }
}
`;
}

function createGemvKernel(dtype, workgroupSize = 256) {
  return {
    name: `gemv-${dtype}-colwise-${workgroupSize}`,
    shader: dtype === "f16" ? createGemvF16Shader(workgroupSize) : createGemvF32Shader(workgroupSize),
    workgroupSize: [workgroupSize, 1],
    tileSize: null,
    tileK: null,
    dtype,
    dispatchStrategy: "one-workgroup-per-column",
    requiredFeatures: dtype === "f16" ? ["shader-f16"] : [],
  };
}

const KERNELS = [
  {
    name: "naive-f32",
    shader: NAIVE_F32_SHADER,
    workgroupSize: [16, 16],
    tileSize: null,
    tileK: null,
    dtype: "f32",
    requiredFeatures: [],
  },
  createSpecialized16x16Kernel(),
  createTiledKernel(8, 16, 16),
  createTiledKernel(16, 8, 16),
  createTiledKernel(16, 16, 16),
  createTiledKernel(8, 32, 16),
  createSpecialized16x16F16Kernel(),
  createTiledF16Kernel(8, 16, 16),
];

const GEMV_KERNELS = [
  createSpecialized16x16Kernel(),
  createTiledKernel(8, 16, 16),
  createTiledKernel(8, 32, 16),
  createSpecialized16x16F16Kernel(),
  createTiledF16Kernel(8, 16, 16),
  createGemvKernel("f32", 64),
  createGemvKernel("f32", 128),
  createGemvKernel("f32", 256),
  createGemvKernel("f16", 256),
];

const FINAL_DECODE_KERNELS = [
  createTiledKernel(8, 16, 16),
  createTiledKernel(8, 32, 16),
  createTiledF16Kernel(8, 16, 16),
  createGemvKernel("f32", 64),
];

function createInput(length, offset) {
  const values = new Float32Array(length);
  for (let index = 0; index < values.length; index += 1) {
    values[index] = (((index + offset) % 31) - 15) / 16;
  }
  return values;
}

function float32ToFloat16Bits(value) {
  const floatView = new Float32Array(1);
  const intView = new Uint32Array(floatView.buffer);
  floatView[0] = value;

  const bits = intView[0];
  const sign = (bits >> 16) & 0x8000;
  const exponent = ((bits >> 23) & 0xff) - 127 + 15;
  const mantissa = bits & 0x7fffff;

  if (exponent <= 0) {
    if (exponent < -10) return sign;
    return sign | ((mantissa | 0x800000) >> (14 - exponent));
  }

  if (exponent >= 31) {
    return sign | 0x7c00;
  }

  return sign | (exponent << 10) | (mantissa >> 13);
}

function toFloat16Array(values) {
  const output = new Uint16Array(values.length);
  for (let index = 0; index < values.length; index += 1) {
    output[index] = float32ToFloat16Bits(values[index]);
  }
  return output;
}

function createShapeUniform({ m, k, n }) {
  const data = new ArrayBuffer(16);
  const view = new DataView(data);
  view.setUint32(0, m, true);
  view.setUint32(4, k, true);
  view.setUint32(8, n, true);
  return data;
}

function cpuMatmulReference(a, b, { m, k, n }, sampleRows, sampleCols) {
  const output = new Map();
  for (const row of sampleRows) {
    for (const col of sampleCols) {
      let sum = 0;
      for (let i = 0; i < k; i += 1) {
        sum += a[row * k + i] * b[i * n + col];
      }
      output.set(row * n + col, sum);
    }
  }
  return output;
}

function buildSampleIndexes(size) {
  const indexes = [0, Math.floor(size / 2), size - 1];
  return [...new Set(indexes.filter((value) => value >= 0 && value < size))];
}

function verifySample(output, reference, tolerance = 0.001) {
  let maxAbsDiff = 0;

  for (const [index, expected] of reference) {
    const actual = output[index];
    const diff = Math.abs(actual - expected);
    maxAbsDiff = Math.max(maxAbsDiff, diff);
    if (diff > tolerance) {
      return {
        passed: false,
        maxAbsDiff,
        failedIndex: index,
        expected,
        actual,
      };
    }
  }

  return { passed: true, maxAbsDiff };
}

function median(values) {
  const sorted = values.toSorted((a, b) => a - b);
  const middle = Math.floor(sorted.length / 2);
  if (sorted.length % 2 === 1) return sorted[middle];
  return (sorted[middle - 1] + sorted[middle]) / 2;
}

function round(value) {
  return Number(value.toFixed(3));
}

function getAdapterInfo(adapter) {
  const info = adapter.info;
  if (!info) return null;

  return {
    vendor: info.vendor || "",
    architecture: info.architecture || "",
    device: info.device || "",
    description: info.description || "",
  };
}

function summarizeTimes(times, shape) {
  const totalMedianMs = median(times.map((time) => time.totalMs));
  const avgDispatchMedianMs = median(times.map((time) => time.avgDispatchMs));
  const operations = 2 * shape.m * shape.k * shape.n;
  const gflops = operations / (avgDispatchMedianMs / 1000) / 1e9;

  return {
    totalMedianMs: round(totalMedianMs),
    totalMinMs: round(Math.min(...times.map((time) => time.totalMs))),
    totalMaxMs: round(Math.max(...times.map((time) => time.totalMs))),
    avgDispatchMedianMs: round(avgDispatchMedianMs),
    avgDispatchMinMs: round(Math.min(...times.map((time) => time.avgDispatchMs))),
    avgDispatchMaxMs: round(Math.max(...times.map((time) => time.avgDispatchMs))),
    gflops: round(gflops),
  };
}

function summarizeLifecycleTimes(times, shape) {
  const totalMedianMs = median(times.map((time) => time.totalMs));
  const submitMedianMs = median(times.map((time) => time.submitMs));
  const operations = 2 * shape.m * shape.k * shape.n;
  const endToEndGflops = operations / (totalMedianMs / 1000) / 1e9;

  return {
    totalMedianMs: round(totalMedianMs),
    totalMinMs: round(Math.min(...times.map((time) => time.totalMs))),
    totalMaxMs: round(Math.max(...times.map((time) => time.totalMs))),
    submitMedianMs: round(submitMedianMs),
    submitMinMs: round(Math.min(...times.map((time) => time.submitMs))),
    submitMaxMs: round(Math.max(...times.map((time) => time.submitMs))),
    endToEndGflops: round(endToEndGflops),
  };
}

function getDispatchSize(kernel, shape) {
  return {
    x: kernel.dispatchStrategy === "one-workgroup-per-column"
      ? shape.n
      : Math.ceil(shape.n / kernel.workgroupSize[0]),
    y: kernel.dispatchStrategy === "one-workgroup-per-column"
      ? 1
      : Math.ceil(shape.m / kernel.workgroupSize[1]),
  };
}

async function createDevice() {
  if (!navigator.gpu) {
    throw new Error("WebGPU 不可用：navigator.gpu 不存在。");
  }

  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) {
    throw new Error("WebGPU 不可用：requestAdapter() 失败。");
  }

  const requiredFeatures = [];
  if (adapter.features.has("shader-f16")) {
    requiredFeatures.push("shader-f16");
  }

  const device = await adapter.requestDevice({ requiredFeatures });
  return { adapter, device, supportedFeatures: new Set(requiredFeatures) };
}

async function runOneShape(device, pipeline, bindGroupLayout, kernel, shape, options, onLog) {
  const a = createInput(shape.m * shape.k, 3);
  const b = createInput(shape.k * shape.n, 11);
  const gpuA = kernel.dtype === "f16" ? toFloat16Array(a) : a;
  const gpuB = kernel.dtype === "f16" ? toFloat16Array(b) : b;
  const outputBytes = shape.m * shape.n * Float32Array.BYTES_PER_ELEMENT;
  const shapeUniform = createShapeUniform(shape);

  const aBuffer = device.createBuffer({
    size: gpuA.byteLength,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });
  const bBuffer = device.createBuffer({
    size: gpuB.byteLength,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });
  const cBuffer = device.createBuffer({
    size: outputBytes,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
  });
  const readBuffer = device.createBuffer({
    size: outputBytes,
    usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
  });
  const shapeBuffer = device.createBuffer({
    size: shapeUniform.byteLength,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });

  device.queue.writeBuffer(aBuffer, 0, gpuA);
  device.queue.writeBuffer(bBuffer, 0, gpuB);
  device.queue.writeBuffer(shapeBuffer, 0, shapeUniform);

  const bindGroup = device.createBindGroup({
    layout: bindGroupLayout,
    entries: [
      { binding: 0, resource: { buffer: aBuffer } },
      { binding: 1, resource: { buffer: bBuffer } },
      { binding: 2, resource: { buffer: cBuffer } },
      { binding: 3, resource: { buffer: shapeBuffer } },
    ],
  });

  const dispatchSize = getDispatchSize(kernel, shape);

  async function submitRepeated(repeatDispatches, copyToReadBuffer = false) {
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);

    for (let index = 0; index < repeatDispatches; index += 1) {
      pass.dispatchWorkgroups(dispatchSize.x, dispatchSize.y);
    }

    pass.end();

    if (copyToReadBuffer) {
      encoder.copyBufferToBuffer(cBuffer, 0, readBuffer, 0, outputBytes);
    }

    const commands = encoder.finish();
    const start = performance.now();
    device.queue.submit([commands]);
    await device.queue.onSubmittedWorkDone();
    const totalMs = performance.now() - start;

    return {
      totalMs,
      avgDispatchMs: totalMs / repeatDispatches,
    };
  }

  for (let index = 0; index < options.warmupIterations; index += 1) {
    await submitRepeated(options.repeatDispatches);
  }

  const times = [];
  for (let index = 0; index < options.iterations; index += 1) {
    times.push(await submitRepeated(options.repeatDispatches));
  }

  await submitRepeated(1, true);
  await readBuffer.mapAsync(GPUMapMode.READ);
  const output = new Float32Array(readBuffer.getMappedRange().slice(0));
  readBuffer.unmap();

  const sampleRows = buildSampleIndexes(shape.m);
  const sampleCols = buildSampleIndexes(shape.n);
  const reference = cpuMatmulReference(a, b, shape, sampleRows, sampleCols);
  const correctness = verifySample(output, reference, kernel.dtype === "f16" ? 0.25 : 0.001);

  for (const buffer of [aBuffer, bBuffer, cBuffer, readBuffer, shapeBuffer]) {
    buffer.destroy();
  }

  const summary = summarizeTimes(times, shape);
  onLog?.(`${kernel.name} ${shape.name}: avg dispatch median=${summary.avgDispatchMedianMs}ms, total median=${summary.totalMedianMs}ms, ${summary.gflops} GFLOPS, correctness=${correctness.passed ? "pass" : "fail"}`);

  return {
    kernel: kernel.name,
    shape,
    workgroupSize: kernel.workgroupSize,
    tileSize: kernel.tileSize,
    tileK: kernel.tileK,
    dtype: kernel.dtype,
    dispatchStrategy: kernel.dispatchStrategy || "tiled-output-grid",
    warmupIterations: options.warmupIterations,
    iterations: options.iterations,
    repeatDispatches: options.repeatDispatches,
    totalTimesMs: times.map((time) => round(time.totalMs)),
    avgDispatchTimesMs: times.map((time) => round(time.avgDispatchMs)),
    ...summary,
    correctness,
  };
}

function createBenchmarkBuffers(device, gpuA, gpuB, outputBytes, shapeUniform) {
  const aBuffer = device.createBuffer({
    size: gpuA.byteLength,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });
  const bBuffer = device.createBuffer({
    size: gpuB.byteLength,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });
  const cBuffer = device.createBuffer({
    size: outputBytes,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
  });
  const readBuffer = device.createBuffer({
    size: outputBytes,
    usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
  });
  const shapeBuffer = device.createBuffer({
    size: shapeUniform.byteLength,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });

  return {
    buffers: { aBuffer, bBuffer, cBuffer, readBuffer, shapeBuffer },
    bufferCreationCount: 5,
  };
}

function destroyBenchmarkBuffers({ aBuffer, bBuffer, cBuffer, readBuffer, shapeBuffer }) {
  for (const buffer of [aBuffer, bBuffer, cBuffer, readBuffer, shapeBuffer]) {
    buffer.destroy();
  }
}

function createBenchmarkBindGroup(device, bindGroupLayout, buffers) {
  return device.createBindGroup({
    layout: bindGroupLayout,
    entries: [
      { binding: 0, resource: { buffer: buffers.aBuffer } },
      { binding: 1, resource: { buffer: buffers.bBuffer } },
      { binding: 2, resource: { buffer: buffers.cBuffer } },
      { binding: 3, resource: { buffer: buffers.shapeBuffer } },
    ],
  });
}

async function submitLifecycleTrial(device, pipeline, bindGroup, buffers, kernel, shape, outputBytes, repeatDispatches) {
  const dispatchSize = getDispatchSize(kernel, shape);
  const encoder = device.createCommandEncoder();
  const pass = encoder.beginComputePass();
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, bindGroup);

  for (let index = 0; index < repeatDispatches; index += 1) {
    pass.dispatchWorkgroups(dispatchSize.x, dispatchSize.y);
  }

  pass.end();
  encoder.copyBufferToBuffer(buffers.cBuffer, 0, buffers.readBuffer, 0, outputBytes);

  const commands = encoder.finish();
  const submitStart = performance.now();
  device.queue.submit([commands]);
  await device.queue.onSubmittedWorkDone();
  const submitMs = performance.now() - submitStart;

  await buffers.readBuffer.mapAsync(GPUMapMode.READ);
  const output = new Float32Array(buffers.readBuffer.getMappedRange().slice(0));
  buffers.readBuffer.unmap();

  return { submitMs, output };
}

async function runBufferLifecycleCase(device, pipeline, bindGroupLayout, kernel, shape, lifecycleMode, options, onLog) {
  const a = createInput(shape.m * shape.k, 3);
  const b = createInput(shape.k * shape.n, 11);
  const gpuA = kernel.dtype === "f16" ? toFloat16Array(a) : a;
  const gpuB = kernel.dtype === "f16" ? toFloat16Array(b) : b;
  const outputBytes = shape.m * shape.n * Float32Array.BYTES_PER_ELEMENT;
  const shapeUniform = createShapeUniform(shape);
  let bufferCreationCount = 0;
  let reusableBuffers = null;
  let reusableBindGroup = null;
  let lastOutput = null;

  async function runTrial() {
    const totalStart = performance.now();
    let buffers;
    let bindGroup;

    if (lifecycleMode === "reuse-buffers") {
      buffers = reusableBuffers;
      bindGroup = reusableBindGroup;
    } else {
      const created = createBenchmarkBuffers(device, gpuA, gpuB, outputBytes, shapeUniform);
      buffers = created.buffers;
      bindGroup = createBenchmarkBindGroup(device, bindGroupLayout, buffers);
      bufferCreationCount += created.bufferCreationCount;
    }

    device.queue.writeBuffer(buffers.aBuffer, 0, gpuA);
    device.queue.writeBuffer(buffers.bBuffer, 0, gpuB);
    device.queue.writeBuffer(buffers.shapeBuffer, 0, shapeUniform);

    const { submitMs, output } = await submitLifecycleTrial(
      device,
      pipeline,
      bindGroup,
      buffers,
      kernel,
      shape,
      outputBytes,
      options.repeatDispatches,
    );
    lastOutput = output;

    if (lifecycleMode === "fresh-buffers") {
      destroyBenchmarkBuffers(buffers);
    }

    return {
      totalMs: performance.now() - totalStart,
      submitMs,
    };
  }

  if (lifecycleMode === "reuse-buffers") {
    const created = createBenchmarkBuffers(device, gpuA, gpuB, outputBytes, shapeUniform);
    reusableBuffers = created.buffers;
    reusableBindGroup = createBenchmarkBindGroup(device, bindGroupLayout, reusableBuffers);
    bufferCreationCount += created.bufferCreationCount;
  }

  for (let index = 0; index < options.warmupIterations; index += 1) {
    await runTrial();
  }

  const times = [];
  for (let index = 0; index < options.iterations; index += 1) {
    times.push(await runTrial());
  }

  if (lifecycleMode === "reuse-buffers") {
    destroyBenchmarkBuffers(reusableBuffers);
  }

  const sampleRows = buildSampleIndexes(shape.m);
  const sampleCols = buildSampleIndexes(shape.n);
  const reference = cpuMatmulReference(a, b, shape, sampleRows, sampleCols);
  const correctness = verifySample(lastOutput, reference, kernel.dtype === "f16" ? 0.25 : 0.001);
  const summary = summarizeLifecycleTimes(times, shape);

  onLog?.(`${lifecycleMode} ${kernel.name} ${shape.name}: total median=${summary.totalMedianMs}ms, submit median=${summary.submitMedianMs}ms, buffers=${bufferCreationCount}, correctness=${correctness.passed ? "pass" : "fail"}`);

  return {
    lifecycleMode,
    kernel: kernel.name,
    shape,
    workgroupSize: kernel.workgroupSize,
    tileSize: kernel.tileSize,
    tileK: kernel.tileK,
    dtype: kernel.dtype,
    dispatchStrategy: kernel.dispatchStrategy || "tiled-output-grid",
    warmupIterations: options.warmupIterations,
    iterations: options.iterations,
    repeatDispatches: options.repeatDispatches,
    readbackEachIteration: true,
    bufferCreationCount,
    totalTimesMs: times.map((time) => round(time.totalMs)),
    submitTimesMs: times.map((time) => round(time.submitMs)),
    ...summary,
    correctness,
  };
}

async function runKernelSuite({ namePrefix, kind, shapes, kernels, options, onLog }) {
  const { adapter, device, supportedFeatures } = await createDevice();
  const runnableKernels = kernels.filter((kernel) =>
    kernel.requiredFeatures.every((feature) => supportedFeatures.has(feature)),
  );
  const skippedKernels = kernels.filter((kernel) => !runnableKernels.includes(kernel)).map((kernel) => ({
    name: kernel.name,
    missingFeatures: kernel.requiredFeatures.filter((feature) => !supportedFeatures.has(feature)),
  }));
  const bindGroupLayout = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
      { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
      { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
      { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform" } },
    ],
  });
  const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [bindGroupLayout] });

  const results = [];
  onLog?.(`开始 ${kind}: kernels=${runnableKernels.length}, shapes=${shapes.length}`);
  for (const skipped of skippedKernels) {
    onLog?.(`跳过 kernel: ${skipped.name}, missing features=${skipped.missingFeatures.join(", ")}`);
  }

  for (const kernel of runnableKernels) {
    const shaderModule = device.createShaderModule({ code: kernel.shader });
    const pipeline = device.createComputePipeline({
      layout: pipelineLayout,
      compute: {
        module: shaderModule,
        entryPoint: "main",
      },
    });

    onLog?.(`开始 kernel: ${kernel.name}`);
    for (const shape of shapes) {
      results.push(await runOneShape(device, pipeline, bindGroupLayout, kernel, shape, options, onLog));
    }
  }

  const failed = results.filter((result) => !result.correctness.passed);
  const kernelSummaries = Object.fromEntries(
    runnableKernels.map((kernel) => {
      const kernelResults = results.filter((result) => result.kernel === kernel.name);
      return [
        kernel.name,
        {
          shapeCount: kernelResults.length,
          medianAvgDispatchMs: round(median(kernelResults.map((result) => result.avgDispatchMedianMs))),
          medianGflops: round(median(kernelResults.map((result) => result.gflops))),
        },
      ];
    }),
  );
  const fastestByShape = Object.fromEntries(
    shapes.map((shape) => {
      const shapeResults = results
        .filter((result) => result.shape.name === shape.name)
        .toSorted((a, b) => a.avgDispatchMedianMs - b.avgDispatchMedianMs);
      const fastest = shapeResults[0];

      return [
        shape.name,
        {
          kernel: fastest.kernel,
          avgDispatchMedianMs: fastest.avgDispatchMedianMs,
          gflops: fastest.gflops,
        },
      ];
    }),
  );
  const name = `${namePrefix}-${new Date().toISOString().replace(/[:.]/g, "-")}`;

  const report = {
    name,
    kind,
    kernels: runnableKernels.map(({ name, workgroupSize, tileSize, tileK, dtype, dispatchStrategy, requiredFeatures }) => ({ name, workgroupSize, tileSize, tileK, dtype, dispatchStrategy: dispatchStrategy || "tiled-output-grid", requiredFeatures })),
    skippedKernels,
    supportedFeatures: [...supportedFeatures],
    timestamp: new Date().toISOString(),
    options,
    gpuAdapter: getAdapterInfo(adapter),
    userAgent: navigator.userAgent,
    summary: {
      shapeCount: shapes.length,
      resultCount: results.length,
      correctnessPassed: failed.length === 0,
      failedResults: failed.map((result) => ({ kernel: result.kernel, shape: result.shape.name })),
      kernelSummaries,
      fastestByShape,
    },
    results,
  };

  device.destroy();
  return report;
}

async function runBufferReuseSuite({ onLog } = {}) {
  const options = {
    warmupIterations: 2,
    iterations: 7,
    repeatDispatches: 100,
  };
  const lifecycleModes = ["fresh-buffers", "reuse-buffers"];
  const { adapter, device, supportedFeatures } = await createDevice();
  const kernels = FINAL_DECODE_KERNELS.filter((kernel) =>
    kernel.requiredFeatures.every((feature) => supportedFeatures.has(feature)),
  );
  const skippedKernels = FINAL_DECODE_KERNELS.filter((kernel) => !kernels.includes(kernel)).map((kernel) => ({
    name: kernel.name,
    missingFeatures: kernel.requiredFeatures.filter((feature) => !supportedFeatures.has(feature)),
  }));
  const bindGroupLayout = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
      { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
      { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
      { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform" } },
    ],
  });
  const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [bindGroupLayout] });
  const results = [];

  onLog?.(`开始 buffer reuse benchmark: kernels=${kernels.length}, shapes=${DECODE_SHAPES.length}, modes=${lifecycleModes.length}`);
  for (const skipped of skippedKernels) {
    onLog?.(`跳过 kernel: ${skipped.name}, missing features=${skipped.missingFeatures.join(", ")}`);
  }

  for (const kernel of kernels) {
    const shaderModule = device.createShaderModule({ code: kernel.shader });
    const pipeline = device.createComputePipeline({
      layout: pipelineLayout,
      compute: {
        module: shaderModule,
        entryPoint: "main",
      },
    });

    for (const shape of DECODE_SHAPES) {
      for (const lifecycleMode of lifecycleModes) {
        results.push(await runBufferLifecycleCase(
          device,
          pipeline,
          bindGroupLayout,
          kernel,
          shape,
          lifecycleMode,
          options,
          onLog,
        ));
      }
    }
  }

  const failed = results.filter((result) => !result.correctness.passed);
  const lifecycleSummaries = Object.fromEntries(
    lifecycleModes.map((mode) => {
      const modeResults = results.filter((result) => result.lifecycleMode === mode);
      return [
        mode,
        {
          resultCount: modeResults.length,
          totalMedianMs: round(median(modeResults.map((result) => result.totalMedianMs))),
          submitMedianMs: round(median(modeResults.map((result) => result.submitMedianMs))),
          bufferCreationCount: modeResults.reduce((total, result) => total + result.bufferCreationCount, 0),
        },
      ];
    }),
  );
  const reuseImpactByKernelShape = Object.fromEntries(
    kernels.flatMap((kernel) =>
      DECODE_SHAPES.map((shape) => {
        const fresh = results.find((result) =>
          result.kernel === kernel.name &&
          result.shape.name === shape.name &&
          result.lifecycleMode === "fresh-buffers"
        );
        const reused = results.find((result) =>
          result.kernel === kernel.name &&
          result.shape.name === shape.name &&
          result.lifecycleMode === "reuse-buffers"
        );
        const speedup = fresh && reused ? fresh.totalMedianMs / reused.totalMedianMs : null;

        return [
          `${kernel.name}/${shape.name}`,
          {
            freshTotalMedianMs: fresh?.totalMedianMs ?? null,
            reuseTotalMedianMs: reused?.totalMedianMs ?? null,
            speedup: speedup === null ? null : round(speedup),
            freshBufferCreations: fresh?.bufferCreationCount ?? null,
            reuseBufferCreations: reused?.bufferCreationCount ?? null,
          },
        ];
      }),
    ),
  );
  const report = {
    name: `matmul-buffer-reuse-${new Date().toISOString().replace(/[:.]/g, "-")}`,
    kind: "buffer-reuse-optimization",
    kernels: kernels.map(({ name, workgroupSize, tileSize, tileK, dtype, dispatchStrategy, requiredFeatures }) => ({ name, workgroupSize, tileSize, tileK, dtype, dispatchStrategy: dispatchStrategy || "tiled-output-grid", requiredFeatures })),
    skippedKernels,
    supportedFeatures: [...supportedFeatures],
    timestamp: new Date().toISOString(),
    options,
    gpuAdapter: getAdapterInfo(adapter),
    userAgent: navigator.userAgent,
    summary: {
      shapeCount: DECODE_SHAPES.length,
      resultCount: results.length,
      lifecycleModes,
      correctnessPassed: failed.length === 0,
      failedResults: failed.map((result) => ({ lifecycleMode: result.lifecycleMode, kernel: result.kernel, shape: result.shape.name })),
      lifecycleSummaries,
      reuseImpactByKernelShape,
    },
    results,
  };

  device.destroy();
  return report;
}

export async function runMatmulBenchmark({ onLog } = {}) {
  return runKernelSuite({
    namePrefix: "matmul-f32-f16-comparison",
    kind: "matmul-linear-optimization",
    shapes: DEFAULT_SHAPES,
    kernels: KERNELS,
    options: {
      warmupIterations: 2,
      iterations: 5,
      repeatDispatches: 100,
    },
    onLog,
  });
}

export async function runGemvBenchmark({ onLog } = {}) {
  return runKernelSuite({
    namePrefix: "decode-final-comparison",
    kind: "decode-final-kernel-comparison",
    shapes: DECODE_SHAPES,
    kernels: FINAL_DECODE_KERNELS,
    options: {
      warmupIterations: 2,
      iterations: 11,
      repeatDispatches: 400,
    },
    onLog,
  });
}

export async function runBufferReuseBenchmark({ onLog } = {}) {
  return runBufferReuseSuite({ onLog });
}
