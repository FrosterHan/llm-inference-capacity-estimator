import type { AttentionType, ModelArchitecture, NumericDtype } from "@/lib/types";

const GB = 1024 ** 3;

export type KvShardingAssumption = "auto" | "conservative" | "optimistic";
export type ModelFitStatus =
  | "fits"
  | "weights_exceed_memory"
  | "available_kv_memory_non_positive"
  | "missing_standard_kv_params"
  | "missing_mla_kv_params";

export interface ModelFitBaseInput {
  deviceMemoryPerDeviceGB: number;
  memoryUtilization: number;
  runtimeReserveGB: number;
  activationReserveGB: number;
  totalParamsB: number;
  architecture: ModelArchitecture;
  attentionType: AttentionType;
  layers: number | null;
  hiddenSize: number | null;
  attentionHeads: number | null;
  kvHeads: number | null;
  headDim: number | null;
  kvLoraRank?: number | null;
  qkRopeHeadDim?: number | null;
  mlaOverheadFactor?: number | null;
  manualKvBytesPerTokenOverride?: number | null;
  kvShardingAssumption?: KvShardingAssumption;
  weightDtype: NumericDtype;
  weightOverheadFactor?: number | null;
  kvCacheDtype: NumericDtype;
}

export interface ParallelStrategyInput {
  id: string;
  tp: number;
  pp: number;
  dp: number;
  ep?: number;
}

export interface ModelFitStrategyResult extends ParallelStrategyInput {
  strategyLabel: string;
  fitStatus: ModelFitStatus;
  usableMemoryPerDeviceGB: number;
  totalWeightMemoryGB: number;
  weightMemoryPerDeviceGB: number;
  availableKvMemoryPerDeviceGB: number;
  kvBytesPerTokenTotal: number | null;
  kvBytesPerTokenPerDevice: number | null;
  maxContextTokensSingleRequest: number;
  mlaApproximation: boolean;
  usedKvOverride: boolean;
}

export interface WorkloadCapacityResult {
  strategyId: string;
  strategyLabel: string;
  tokensPerRequest: number;
  maxConcurrencyPerReplica: number;
  dp: number;
  maxTotalConcurrency: number;
}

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

const defaultWeightOverheadFactor: Record<NumericDtype, number> = {
  fp32: 1,
  bf16: 1,
  fp16: 1,
  fp8: 1.05,
  int8: 1.05,
  w8a8: 1.05,
  int4: 1.1,
  w4a8: 1.1,
  w4a4: 1.1
};

export const commonParallelStrategies: ParallelStrategyInput[] = [
  { id: "tp1-pp1-dp1", tp: 1, pp: 1, dp: 1, ep: 1 },
  { id: "tp2-pp1-dp1", tp: 2, pp: 1, dp: 1, ep: 1 },
  { id: "tp4-pp1-dp1", tp: 4, pp: 1, dp: 1, ep: 1 },
  { id: "tp8-pp1-dp1", tp: 8, pp: 1, dp: 1, ep: 1 },
  { id: "tp4-pp2-dp1", tp: 4, pp: 2, dp: 1, ep: 1 },
  { id: "tp8-pp2-dp1", tp: 8, pp: 2, dp: 1, ep: 1 },
  { id: "tp4-pp1-dp2", tp: 4, pp: 1, dp: 2, ep: 1 },
  { id: "tp8-pp1-dp4", tp: 8, pp: 1, dp: 4, ep: 1 }
];

function bytesToGB(bytes: number) {
  return bytes / GB;
}

function normalizePositive(value: number | undefined, fallback = 1) {
  return Number.isFinite(value) && Number(value) > 0 ? Number(value) : fallback;
}

function hasPositive(value: number | null | undefined) {
  return Number.isFinite(value) && Number(value) > 0;
}

function getStandardKvHeads(input: ModelFitBaseInput) {
  if (input.attentionType === "mha") {
    return hasPositive(input.attentionHeads) ? Number(input.attentionHeads) : null;
  }
  if (input.attentionType === "mqa") {
    return 1;
  }
  return hasPositive(input.kvHeads) ? Number(input.kvHeads) : null;
}

function getHeadDim(input: ModelFitBaseInput) {
  if (hasPositive(input.headDim)) {
    return Number(input.headDim);
  }
  if (hasPositive(input.hiddenSize) && hasPositive(input.attentionHeads)) {
    return Number(input.hiddenSize) / Number(input.attentionHeads);
  }
  return null;
}

function getKvBytesPerTokenTotal(input: ModelFitBaseInput, bytesPerKv: number) {
  if (hasPositive(input.manualKvBytesPerTokenOverride)) {
    return {
      value: Number(input.manualKvBytesPerTokenOverride),
      missingStatus: null,
      usedOverride: true
    };
  }

  if (input.attentionType === "mla") {
    const hasMla = hasPositive(input.layers) && hasPositive(input.kvLoraRank) && hasPositive(input.qkRopeHeadDim);
    return {
      value: hasMla
        ? Number(input.layers) *
          (Number(input.kvLoraRank) + Number(input.qkRopeHeadDim)) *
          bytesPerKv *
          normalizePositive(input.mlaOverheadFactor ?? 1)
        : null,
      missingStatus: hasMla ? null : ("missing_mla_kv_params" as const),
      usedOverride: false
    };
  }

  const kvHeads = getStandardKvHeads(input);
  const headDim = getHeadDim(input);
  const hasStandard = hasPositive(input.layers) && hasPositive(kvHeads) && hasPositive(headDim);
  return {
    value: hasStandard ? 2 * Number(input.layers) * Number(kvHeads) * Number(headDim) * bytesPerKv : null,
    missingStatus: hasStandard ? null : ("missing_standard_kv_params" as const),
    usedOverride: false
  };
}

function getContextTokens(availableKvMemoryPerDeviceGB: number, kvBytesPerTokenPerDevice: number | null, concurrencyPerReplica: number) {
  if (availableKvMemoryPerDeviceGB <= 0) {
    return 0;
  }
  if (kvBytesPerTokenPerDevice === null || kvBytesPerTokenPerDevice <= 0) {
    return 0;
  }
  return Math.max(0, Math.floor((availableKvMemoryPerDeviceGB * GB) / (concurrencyPerReplica * kvBytesPerTokenPerDevice)));
}

function getKvShardFactor(input: ModelFitBaseInput, tp: number, pp: number) {
  const assumption = input.kvShardingAssumption ?? "auto";
  if (input.attentionType === "mla") {
    return pp;
  }
  return assumption === "optimistic" ? pp * tp : pp;
}

export function calculateModelFitStrategies(
  input: ModelFitBaseInput,
  strategies: ParallelStrategyInput[]
): ModelFitStrategyResult[] {
  const bytesPerWeight = dtypeBytes[input.weightDtype];
  const bytesPerKv = dtypeBytes[input.kvCacheDtype];
  const weightOverheadFactor = hasPositive(input.weightOverheadFactor)
    ? Number(input.weightOverheadFactor)
    : defaultWeightOverheadFactor[input.weightDtype];
  const usableMemoryPerDeviceGB = input.deviceMemoryPerDeviceGB * input.memoryUtilization - input.runtimeReserveGB;
  const totalWeightMemoryGB = bytesToGB(input.totalParamsB * 1e9 * bytesPerWeight * weightOverheadFactor);
  const kvTotal = getKvBytesPerTokenTotal(input, bytesPerKv);

  return strategies.map((strategy) => {
    const tp = normalizePositive(strategy.tp);
    const pp = normalizePositive(strategy.pp);
    const dp = normalizePositive(strategy.dp);
    const ep = normalizePositive(strategy.ep);
    const weightMemoryPerDeviceGB = totalWeightMemoryGB / (tp * pp);
    const availableKvMemoryPerDeviceGB = usableMemoryPerDeviceGB - weightMemoryPerDeviceGB - input.activationReserveGB;
    const weightsExceedMemory = weightMemoryPerDeviceGB > usableMemoryPerDeviceGB;
    const missingStatus = kvTotal.missingStatus;
    const availableKvNonPositive = availableKvMemoryPerDeviceGB <= 0;
    const fitStatus: ModelFitStatus = weightsExceedMemory
      ? "weights_exceed_memory"
      : missingStatus
        ? missingStatus
        : availableKvNonPositive
          ? "available_kv_memory_non_positive"
          : "fits";
    const kvShardFactor = getKvShardFactor(input, tp, pp);
    const kvBytesPerTokenPerDevice = kvTotal.value === null ? null : kvTotal.value / kvShardFactor;
    return {
      ...strategy,
      tp,
      pp,
      dp,
      ep,
      strategyLabel: `TP${tp} PP${pp} DP${dp} EP${ep}`,
      fitStatus,
      usableMemoryPerDeviceGB,
      totalWeightMemoryGB,
      weightMemoryPerDeviceGB,
      availableKvMemoryPerDeviceGB,
      kvBytesPerTokenTotal: kvTotal.value,
      kvBytesPerTokenPerDevice,
      maxContextTokensSingleRequest:
        fitStatus === "weights_exceed_memory" || fitStatus === "available_kv_memory_non_positive"
          ? 0
          : getContextTokens(availableKvMemoryPerDeviceGB, kvBytesPerTokenPerDevice, 1),
      mlaApproximation: input.attentionType === "mla" || input.architecture === "mla-moe",
      usedKvOverride: kvTotal.usedOverride
    };
  });
}

export function calculateWorkloadCapacity(
  strategyResults: ModelFitStrategyResult[],
  inputTokens: number,
  outputTokens: number
): WorkloadCapacityResult[] {
  const tokensPerRequest = Math.max(0, inputTokens + outputTokens);
  return strategyResults.map((result) => {
    const capacityBytes = Math.max(0, result.availableKvMemoryPerDeviceGB * GB);
    const maxConcurrencyPerReplica =
      result.kvBytesPerTokenPerDevice === null || result.kvBytesPerTokenPerDevice <= 0 || tokensPerRequest <= 0
        ? 0
        : Math.floor(capacityBytes / (tokensPerRequest * result.kvBytesPerTokenPerDevice));
    return {
      strategyId: result.id,
      strategyLabel: result.strategyLabel,
      tokensPerRequest,
      maxConcurrencyPerReplica,
      dp: result.dp,
      maxTotalConcurrency: maxConcurrencyPerReplica * result.dp
    };
  });
}
