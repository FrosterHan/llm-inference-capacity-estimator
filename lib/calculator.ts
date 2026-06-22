import {
  BoundType,
  EstimationTier,
  NumericDtype,
  ParallelComparisonPoint,
  ParallelConfig,
  PlannerInput,
  PlannerResults,
  TierResult
} from "./types";

const GB = 1024 ** 3;
const TFLOP = 1e12;

const dtypeBytes: Record<NumericDtype, number> = {
  fp32: 4,
  bf16: 2,
  fp16: 2,
  fp8: 1,
  int8: 1,
  w8a8: 1,
  int4: 0.5,
  w4a8: 0.5,
  w4a4: 0.5
};

const tierAssumptions: Record<
  EstimationTier,
  {
    label: string;
    memoryUtilization: number;
    computeEfficiency: number;
    bandwidthEfficiency: number;
    schedulerOverhead: number;
  }
> = {
  theoretical: {
    label: "Theoretical",
    memoryUtilization: 0.92,
    computeEfficiency: 0.9,
    bandwidthEfficiency: 0.9,
    schedulerOverhead: 1
  },
  optimistic: {
    label: "Optimistic",
    memoryUtilization: 0.84,
    computeEfficiency: 0.68,
    bandwidthEfficiency: 0.72,
    schedulerOverhead: 1.12
  },
  conservative: {
    label: "Conservative",
    memoryUtilization: 0.72,
    computeEfficiency: 0.42,
    bandwidthEfficiency: 0.5,
    schedulerOverhead: 1.3
  }
};

const tiers: EstimationTier[] = ["theoretical", "optimistic", "conservative"];

function safePositive(value: number | null | undefined, fallback = 1) {
  return Number.isFinite(value) && Number(value) > 0 ? Number(value) : fallback;
}

function hasPositive(value: number | null | undefined) {
  return Number.isFinite(value) && Number(value) > 0;
}

function bytesToGb(bytes: number) {
  return bytes / GB;
}

function hasPreciseKvStructure(input: PlannerInput) {
  return (
    input.model.architecture !== "mla-moe" &&
    hasPositive(input.model.layers) &&
    hasPositive(input.model.kvHeads) &&
    hasPositive(input.model.headDim)
  );
}

function getPeakTflops(input: PlannerInput) {
  const dtype = input.model.weightDtype;
  if (dtype === "fp8" || dtype === "int8" || dtype === "int4" || dtype === "w8a8" || dtype === "w4a8" || dtype === "w4a4") {
    return safePositive(input.hardware.peakTflopsFp8, input.hardware.peakTflopsBf16);
  }
  if (dtype === "fp16") {
    return safePositive(input.hardware.peakTflopsFp16, input.hardware.peakTflopsBf16);
  }
  return safePositive(input.hardware.peakTflopsBf16, input.hardware.peakTflopsFp16);
}

function normalizeParallel(parallel: ParallelConfig): ParallelConfig {
  return {
    tp: Math.max(1, Math.floor(parallel.tp || 1)),
    dp: Math.max(1, Math.floor(parallel.dp || 1)),
    pp: Math.max(1, Math.floor(parallel.pp || 1)),
    ep: Math.max(1, Math.floor(parallel.ep || 1)),
    pdSeparated: parallel.pdSeparated
  };
}

function getEffectiveDp(input: PlannerInput, parallel = normalizeParallel(input.parallel)) {
  const cards = Math.max(1, Math.floor(input.hardware.acceleratorCount));
  const requestedCards = parallel.tp * parallel.dp * parallel.pp;
  if (requestedCards <= cards) {
    return parallel.dp;
  }
  return Math.max(1, Math.floor(cards / Math.max(1, parallel.tp * parallel.pp)));
}

function getWeightShardFactor(input: PlannerInput, parallel = normalizeParallel(input.parallel)) {
  const epFactor = input.model.architecture === "moe" || input.model.architecture === "mla-moe" ? parallel.ep : 1;
  return Math.max(1, parallel.tp * parallel.pp * epFactor);
}

function getKvShardFactor(input: PlannerInput, parallel = normalizeParallel(input.parallel)) {
  const kvTpShard = Math.min(parallel.tp, Math.max(1, safePositive(input.model.kvHeads)));
  return Math.max(1, kvTpShard * parallel.pp);
}

function getBytesPerKvToken(input: PlannerInput) {
  if (!hasPreciseKvStructure(input)) {
    return null;
  }
  return (
    safePositive(input.model.layers) *
    2 *
    safePositive(input.model.kvHeads) *
    safePositive(input.model.headDim) *
    dtypeBytes[input.model.kvCacheDtype]
  );
}

function getActiveParams(input: PlannerInput) {
  const active =
    input.model.architecture === "moe" || input.model.architecture === "mla-moe"
      ? input.model.activeParamsB
      : input.model.totalParamsB;
  return safePositive(active, input.model.totalParamsB) * 1e9;
}

function getAttentionFlops(input: PlannerInput, inputTokens: number) {
  if (!hasPositive(input.model.layers) || !hasPositive(input.model.hiddenSize)) {
    return 0;
  }
  return 4 * safePositive(input.model.layers) * safePositive(input.model.hiddenSize) * inputTokens * inputTokens;
}

function getPrefillFlops(input: PlannerInput, inputTokens: number) {
  return 2 * getActiveParams(input) * inputTokens + getAttentionFlops(input, inputTokens);
}

function getDecodeFlopsPerToken(input: PlannerInput, contextTokens: number) {
  const attentionFlops =
    hasPositive(input.model.layers) && hasPositive(input.model.hiddenSize)
      ? 4 * safePositive(input.model.layers) * safePositive(input.model.hiddenSize) * contextTokens
      : 0;
  return 2 * getActiveParams(input) + attentionFlops;
}

function getDecodeBytesPerToken(input: PlannerInput, contextTokens: number) {
  const weightBytes = getActiveParams(input) * dtypeBytes[input.model.weightDtype];
  const kvBytesPerToken = getBytesPerKvToken(input);
  const kvBytes = kvBytesPerToken === null ? 0 : kvBytesPerToken * contextTokens;
  return weightBytes + kvBytes;
}

function classifyBound(computeTimeSeconds: number, memoryTimeSeconds: number): BoundType {
  const ratio = computeTimeSeconds / Math.max(memoryTimeSeconds, 1e-12);
  if (ratio > 1.15) {
    return "compute-bound";
  }
  if (ratio < 0.87) {
    return "memory-bound";
  }
  return "balanced";
}

function calculateTier(input: PlannerInput, tier: EstimationTier): TierResult {
  const assumptions = tierAssumptions[tier];
  const parallel = normalizeParallel(input.parallel);
  const effectiveDp = getEffectiveDp(input, parallel);
  const cards = safePositive(input.hardware.acceleratorCount);
  const peakTflops = getPeakTflops(input);
  const weightBytesTotal = input.model.totalParamsB * 1e9 * dtypeBytes[input.model.weightDtype];
  const weightBytesPerGpu = weightBytesTotal / getWeightShardFactor(input, parallel);
  const usableMemoryBytes = input.hardware.memoryGb * GB * assumptions.memoryUtilization;
  const availableKvBytesPerGpu = Math.max(0, usableMemoryBytes - weightBytesPerGpu);
  const kvBytesPerToken = getBytesPerKvToken(input);
  const kvShardFactor = getKvShardFactor(input, parallel);
  const avgRequestTokens = input.workload.avgInputTokens + input.workload.avgOutputTokens;
  const p95RequestTokens = input.workload.p95InputTokens + input.workload.p95OutputTokens;
  const concurrentPerDp = input.workload.targetConcurrency / effectiveDp;
  const kvCacheBytesAtTargetPerGpu =
    kvBytesPerToken === null ? null : (kvBytesPerToken * avgRequestTokens * concurrentPerDp) / kvShardFactor;
  const maxConcurrency =
    kvBytesPerToken === null
      ? null
      : Math.max(
          0,
          Math.floor(
            (availableKvBytesPerGpu * effectiveDp * kvShardFactor) /
              Math.max(1, kvBytesPerToken * p95RequestTokens)
          )
        );
  const aggregateComputeFlops = cards * peakTflops * TFLOP * assumptions.computeEfficiency;
  const aggregateBandwidthBytes = cards * input.hardware.memoryBandwidthGbps * GB * assumptions.bandwidthEfficiency;
  const prefillFlopsPerAvgRequest = getPrefillFlops(input, input.workload.avgInputTokens);
  const prefillFlopsPerP95Request = getPrefillFlops(input, input.workload.p95InputTokens);
  const prefillTokensPerSecond =
    aggregateComputeFlops / Math.max(1, prefillFlopsPerAvgRequest / input.workload.avgInputTokens);
  const prefillComputeAvgSeconds = prefillFlopsPerAvgRequest / aggregateComputeFlops;
  const prefillComputeP95Seconds = prefillFlopsPerP95Request / aggregateComputeFlops;
  const prefillWeightReadBytes = getActiveParams(input) * dtypeBytes[input.model.weightDtype];
  const prefillMemoryAvgSeconds = prefillWeightReadBytes / aggregateBandwidthBytes;
  const prefillMemoryP95Seconds = prefillWeightReadBytes / aggregateBandwidthBytes;
  const decodeContextAvg = input.workload.avgInputTokens + input.workload.avgOutputTokens / 2;
  const decodeContextP95 = input.workload.p95InputTokens + input.workload.p95OutputTokens / 2;
  const decodeFlopsAvg = getDecodeFlopsPerToken(input, decodeContextAvg);
  const decodeBytesAvg = getDecodeBytesPerToken(input, decodeContextAvg);
  const decodeComputeTokensPerSecond = aggregateComputeFlops / Math.max(1, decodeFlopsAvg);
  const decodeMemoryTokensPerSecond = aggregateBandwidthBytes / Math.max(1, decodeBytesAvg);
  const decodeTokensPerSecond = Math.min(decodeComputeTokensPerSecond, decodeMemoryTokensPerSecond);
  const decodeComputeTokenSeconds = getDecodeFlopsPerToken(input, decodeContextP95) / aggregateComputeFlops;
  const decodeMemoryTokenSeconds = getDecodeBytesPerToken(input, decodeContextP95) / aggregateBandwidthBytes;
  const workloadConcurrencyPenalty = Math.max(1, input.workload.targetConcurrency / Math.max(1, effectiveDp));
  const tpotMs = (workloadConcurrencyPenalty / Math.max(1, decodeTokensPerSecond)) * 1000 * assumptions.schedulerOverhead;
  const prefillTimeMsAvg =
    Math.max(prefillComputeAvgSeconds, prefillMemoryAvgSeconds) * 1000 * assumptions.schedulerOverhead;
  const prefillTimeMsP95 =
    Math.max(prefillComputeP95Seconds, prefillMemoryP95Seconds) * 1000 * assumptions.schedulerOverhead;
  const decodeTimeMsAvg =
    (input.workload.avgOutputTokens * workloadConcurrencyPenalty * 1000 * assumptions.schedulerOverhead) /
    Math.max(1, decodeTokensPerSecond);
  const decodeTimeMsP95 =
    (input.workload.p95OutputTokens * workloadConcurrencyPenalty * 1000 * assumptions.schedulerOverhead) /
    Math.max(1, decodeTokensPerSecond);

  return {
    tier,
    weightMemoryGbPerGpu: bytesToGb(weightBytesPerGpu),
    kvCacheMemoryGbAtTargetPerGpu: kvCacheBytesAtTargetPerGpu === null ? null : bytesToGb(kvCacheBytesAtTargetPerGpu),
    availableKvMemoryGbPerGpu: kvBytesPerToken === null ? null : bytesToGb(availableKvBytesPerGpu),
    maxConcurrency,
    memoryHeadroomGb:
      kvCacheBytesAtTargetPerGpu === null ? null : bytesToGb(availableKvBytesPerGpu - kvCacheBytesAtTargetPerGpu),
    prefillTokensPerSecond,
    decodeTokensPerSecond,
    prefillTimeMsAvg,
    prefillTimeMsP95,
    decodeTimeMsAvg,
    decodeTimeMsP95,
    tpotMs,
    ttftMeetsTarget: prefillTimeMsP95 <= input.workload.targetTtftMs,
    tpotMeetsTarget: tpotMs <= input.workload.targetTpotMs,
    prefillBound: classifyBound(prefillComputeP95Seconds, prefillMemoryP95Seconds),
    decodeBound: classifyBound(decodeComputeTokenSeconds, decodeMemoryTokenSeconds)
  };
}

function calculateForParallel(input: PlannerInput, parallel: ParallelConfig): ParallelComparisonPoint {
  const nextInput = { ...input, parallel };
  const result = calculateTier(nextInput, "optimistic");
  return {
    name: `TP${parallel.tp}/DP${parallel.dp}`,
    tp: parallel.tp,
    dp: parallel.dp,
    maxConcurrency: result.maxConcurrency,
    decodeTokensPerSecond: result.decodeTokensPerSecond,
    kvCacheGbAtTarget: result.kvCacheMemoryGbAtTargetPerGpu
  };
}

function buildCharts(input: PlannerInput, calculated: Record<EstimationTier, TierResult>) {
  const parallel = normalizeParallel(input.parallel);
  const cardCount = Math.max(1, Math.floor(input.hardware.acceleratorCount));
  const candidates: ParallelConfig[] = [
    { ...parallel, tp: 1, dp: cardCount, pp: 1 },
    { ...parallel, tp: 2, dp: Math.max(1, Math.floor(cardCount / 2)), pp: 1 },
    { ...parallel, tp: 4, dp: Math.max(1, Math.floor(cardCount / 4)), pp: 1 },
    { ...parallel, tp: 8, dp: Math.max(1, Math.floor(cardCount / 8)), pp: 1 },
    parallel
  ].filter((candidate, index, all) => {
    const valid = candidate.tp * candidate.dp * candidate.pp <= cardCount;
    const firstIndex = all.findIndex(
      (item) => item.tp === candidate.tp && item.dp === candidate.dp && item.pp === candidate.pp
    );
    return valid && firstIndex === index;
  });

  const kvBytesPerToken = getBytesPerKvToken(input);
  const concurrencyKv =
    kvBytesPerToken === null
      ? []
      : (() => {
          const targetConcurrency = safePositive(input.workload.targetConcurrency);
          const maxConcurrencyValues = tiers
            .map((tier) => calculated[tier].maxConcurrency)
            .filter((value): value is number => value !== null);
          const maxObservedConcurrency = Math.max(targetConcurrency * 2, ...maxConcurrencyValues, 16);
          const concurrencySteps = Array.from({ length: 8 }, (_, index) =>
            Math.max(1, Math.round((maxObservedConcurrency / 7) * index))
          );
          const effectiveDp = getEffectiveDp(input, parallel);
          const kvShardFactor = getKvShardFactor(input, parallel);
          const avgRequestTokens = input.workload.avgInputTokens + input.workload.avgOutputTokens;
          return concurrencySteps.map((concurrency) => {
            const perGpuGb = bytesToGb(
              (kvBytesPerToken * avgRequestTokens * (concurrency / effectiveDp)) / kvShardFactor
            );
            return {
              name: `${concurrency}`,
              concurrency,
              "KV cache GB/GPU": Number(perGpuGb.toFixed(2))
            };
          });
        })();

  const inputLengths = [256, 512, 1024, 2048, 4096, 8192, 16384].filter(
    (tokens) => tokens <= Math.max(16384, input.workload.p95InputTokens * 2)
  );
  const inputPrefill = inputLengths.map((tokens) => {
    const nextInput = {
      ...input,
      workload: {
        ...input.workload,
        avgInputTokens: tokens,
        p95InputTokens: tokens
      }
    };
    return {
      name: `${tokens}`,
      tokens,
      theoretical: Number(calculateTier(nextInput, "theoretical").prefillTimeMsP95.toFixed(1)),
      optimistic: Number(calculateTier(nextInput, "optimistic").prefillTimeMsP95.toFixed(1)),
      conservative: Number(calculateTier(nextInput, "conservative").prefillTimeMsP95.toFixed(1))
    };
  });

  const outputLengths = [64, 128, 256, 512, 1024, 2048, 4096].filter(
    (tokens) => tokens <= Math.max(4096, input.workload.p95OutputTokens * 2)
  );
  const outputDecode = outputLengths.map((tokens) => {
    const nextInput = {
      ...input,
      workload: {
        ...input.workload,
        avgOutputTokens: tokens,
        p95OutputTokens: tokens
      }
    };
    return {
      name: `${tokens}`,
      tokens,
      theoretical: Number(calculateTier(nextInput, "theoretical").decodeTimeMsP95.toFixed(1)),
      optimistic: Number(calculateTier(nextInput, "optimistic").decodeTimeMsP95.toFixed(1)),
      conservative: Number(calculateTier(nextInput, "conservative").decodeTimeMsP95.toFixed(1))
    };
  });

  return {
    concurrencyKv,
    inputPrefill,
    outputDecode,
    parallelComparison: candidates.map((candidate) => calculateForParallel(input, candidate))
  };
}

function buildWarnings(input: PlannerInput, optimistic: TierResult, kvCachePrecise: boolean) {
  const parallel = normalizeParallel(input.parallel);
  const warnings: string[] = [];
  const requestedCards = parallel.tp * parallel.dp * parallel.pp;
  if (requestedCards > input.hardware.acceleratorCount) {
    warnings.push(`并行策略需要 ${requestedCards} 张卡，但硬件只配置了 ${input.hardware.acceleratorCount} 张卡。计算已按可用 DP 自动降级。`);
  }
  if (input.model.presetConfidence === "partial") {
    warnings.push("部分结构参数未验证，估算结果仅供粗略参考。");
  }
  if (!kvCachePrecise) {
    warnings.push("需要补充结构参数：numLayers、numKVHeads、headDim，才能启用 KV cache 精确估算。");
  }
  if (optimistic.memoryHeadroomGb !== null && optimistic.memoryHeadroomGb < 0) {
    warnings.push("目标并发下 KV cache 已超过可用显存。");
  }
  if (input.model.architecture === "mla-moe") {
    warnings.push("MLA 模型 KV cache 估算需要专门公式，当前结果为近似估算。");
  }
  if ((input.model.architecture === "moe" || input.model.architecture === "mla-moe") && parallel.ep <= 1) {
    warnings.push("当前是 MoE 模型且 EP=1，专家权重不会按 EP 进一步切分。");
  }
  return warnings;
}

export function calculateCapacity(input: PlannerInput): PlannerResults {
  const calculated = tiers.reduce(
    (acc, tier) => {
      acc[tier] = calculateTier(input, tier);
      return acc;
    },
    {} as Record<EstimationTier, TierResult>
  );
  const kvCachePrecise = hasPreciseKvStructure(input);

  return {
    tiers: calculated,
    kvCachePrecise,
    charts: buildCharts(input, calculated),
    warnings: buildWarnings(input, calculated.optimistic, kvCachePrecise)
  };
}

export const calculatorMetadata = {
  dtypeBytes,
  tierAssumptions
};
