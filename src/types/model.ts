import type { ActivationDtype, AttentionType, ModelArchitecture, NumericDtype } from "@/lib/types";

export type ModelPresetConfidence = "verified" | "partial";

export interface BaseModelPreset {
  id: string;
  displayName: string;
  family: string;
  architecture: ModelArchitecture;
  attentionType?: AttentionType;
  totalParamsB: number;
  activeParamsB: number;
  numLayers: number | null;
  hiddenSize: number | null;
  numAttentionHeads: number | null;
  numKVHeads: number | null;
  headDim: number | null;
  kvLoraRank?: number | null;
  qkRopeHeadDim?: number | null;
  mlaOverheadFactor?: number | null;
  qkNopeHeadDim?: number | null;
  vHeadDim?: number | null;
  kvBytesPerTokenOverride?: number | null;
  kvEstimateConfidence?: "exact" | "approximate";
  defaultWeightDtype: NumericDtype;
  defaultKVCacheDtype: NumericDtype;
  contextLength?: number;
  sourceRepo?: string;
  confidence: ModelPresetConfidence;
  notes?: string;
}

export interface QuantizedModelVariant {
  id: string;
  displayName: string;
  baseModelId: string;
  weightDtype: NumericDtype;
  activationDtype?: ActivationDtype;
  kvCacheDtype?: NumericDtype;
  quantizationMethod: string;
  sourceRepo: string;
  targetHardware: string;
  targetFramework: string;
  confidence: ModelPresetConfidence;
  notes?: string;
}

export type QuantizedWeightVariant = {
  id: string;
  name: string;
  source: "Eco-Tech" | "Custom";
  repoId: string;
  baseModelId: string;
  weightDtype: "bf16" | "fp16" | "fp8" | "int8" | "int4" | "w8a8" | "w4a8" | "w4a4";
  activationDtype?: ActivationDtype;
  quantizationMethod?: string;
  targetFramework?: "vllm-ascend" | "sglang" | "xllm" | "unknown";
  targetHardware?: string;
  weightOverheadFactor?: number;
  inheritsStructureFromBase: true;
  notes?: string;
};

export interface ResolvedModelPreset {
  base: BaseModelPreset;
  variant?: QuantizedModelVariant;
}
