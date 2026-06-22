export type ModelArchitecture = "dense" | "moe" | "mla-moe";
export type ActivationDtype = "bf16" | "fp16" | "fp8" | "int8" | "int4";
export type NumericDtype = "fp32" | ActivationDtype | "w8a8" | "w4a8" | "w4a4";
export type AttentionType = "mha" | "gqa" | "mqa" | "mla";
export type EstimationTier = "theoretical" | "optimistic" | "conservative";
export type BoundType = "compute-bound" | "memory-bound" | "balanced";

export interface HardwareConfig {
  selectedHardwarePresetId?: string;
  vendor?: string;
  name: string;
  category?: string;
  memoryGb: number;
  memoryBandwidthGbps: number;
  peakTflopsBf16: number;
  peakTflopsFp16: number;
  peakTflopsFp8: number;
  acceleratorCount: number;
  memoryType?: string;
  interconnect?: string;
  sourceConfidence?: "official" | "partner" | "public-report" | "user-provided" | "roadmap";
  notes?: string;
}

export interface ModelConfig {
  selectedBaseModelId?: string;
  selectedVariantId?: string;
  architecture: ModelArchitecture;
  attentionType?: AttentionType;
  totalParamsB: number;
  activeParamsB: number;
  layers: number | null;
  hiddenSize: number | null;
  attentionHeads: number | null;
  kvHeads: number | null;
  headDim: number | null;
  kvLoraRank?: number | null;
  qkRopeHeadDim?: number | null;
  mlaOverheadFactor?: number | null;
  qkNopeHeadDim?: number | null;
  vHeadDim?: number | null;
  kvBytesPerTokenOverride?: number | null;
  kvEstimateConfidence?: "exact" | "approximate";
  weightDtype: NumericDtype;
  activationDtype?: ActivationDtype;
  kvCacheDtype: NumericDtype;
  quantizationMethod?: string;
  sourceRepo?: string;
  targetHardware?: string;
  targetFramework?: string;
  weightSource?: "original" | "eco-tech" | "custom";
  weightOverheadFactor?: number | null;
  presetConfidence?: "verified" | "partial";
  maxContextLength?: number | null;
}

export interface WorkloadConfig {
  avgInputTokens: number;
  avgOutputTokens: number;
  p95InputTokens: number;
  p95OutputTokens: number;
  targetConcurrency: number;
  targetTtftMs: number;
  targetTpotMs: number;
}

export interface ParallelConfig {
  tp: number;
  dp: number;
  pp: number;
  ep: number;
  pdSeparated: boolean;
}

export interface PlannerInput {
  hardware: HardwareConfig;
  model: ModelConfig;
  workload: WorkloadConfig;
  parallel: ParallelConfig;
}

export interface TierResult {
  tier: EstimationTier;
  weightMemoryGbPerGpu: number;
  kvCacheMemoryGbAtTargetPerGpu: number | null;
  availableKvMemoryGbPerGpu: number | null;
  maxConcurrency: number | null;
  memoryHeadroomGb: number | null;
  prefillTokensPerSecond: number;
  decodeTokensPerSecond: number;
  prefillTimeMsAvg: number;
  prefillTimeMsP95: number;
  decodeTimeMsAvg: number;
  decodeTimeMsP95: number;
  tpotMs: number;
  ttftMeetsTarget: boolean;
  tpotMeetsTarget: boolean;
  prefillBound: BoundType;
  decodeBound: BoundType;
}

export interface ChartPoint {
  name: string;
  [key: string]: string | number | null;
}

export interface ParallelComparisonPoint {
  name: string;
  tp: number;
  dp: number;
  maxConcurrency: number | null;
  decodeTokensPerSecond: number;
  kvCacheGbAtTarget: number | null;
}

export interface PlannerResults {
  tiers: Record<EstimationTier, TierResult>;
  kvCachePrecise: boolean;
  charts: {
    concurrencyKv: ChartPoint[];
    inputPrefill: ChartPoint[];
    outputDecode: ChartPoint[];
    parallelComparison: ParallelComparisonPoint[];
  };
  warnings: string[];
}
