import type { ActivationDtype, HardwareConfig, ModelConfig, NumericDtype, PlannerInput } from "@/lib/types";
import type { HardwarePreset } from "@/src/types/hardware";
import type { BaseModelPreset, QuantizedModelVariant, QuantizedWeightVariant } from "@/src/types/model";

// Single preset adapter shared by all pages. Keep model/hardware preset data in src/data/* only.
export function inferActivationDtype(weightDtype: NumericDtype): ActivationDtype {
  if (weightDtype === "fp16") {
    return "fp16";
  }
  if (weightDtype === "fp8") {
    return "fp8";
  }
  if (weightDtype === "int8" || weightDtype === "w8a8" || weightDtype === "w4a8") {
    return "int8";
  }
  if (weightDtype === "w4a4") {
    return "int4";
  }
  return "bf16";
}

export function defaultWeightOverheadFactor(weightDtype: NumericDtype) {
  if (weightDtype === "fp8" || weightDtype === "int8" || weightDtype === "w8a8") {
    return 1.05;
  }
  if (weightDtype === "int4" || weightDtype === "w4a8" || weightDtype === "w4a4") {
    return 1.1;
  }
  return 1;
}

export function hardwareFromPreset(preset: HardwarePreset): HardwareConfig {
  return {
    selectedHardwarePresetId: preset.id,
    vendor: preset.vendor,
    name: preset.name,
    category: preset.category,
    memoryGb: preset.memoryGB,
    memoryBandwidthGbps: preset.memoryBandwidthGBs,
    peakTflopsBf16: preset.bf16Tflops,
    peakTflopsFp16: preset.fp16Tflops,
    peakTflopsFp8: preset.fp8Tflops,
    acceleratorCount: preset.defaultCardCount,
    memoryType: preset.memoryType,
    interconnect: preset.interconnect,
    sourceConfidence: preset.sourceConfidence,
    notes: preset.notes
  };
}

export function modelFromPreset(base: BaseModelPreset, variant?: QuantizedModelVariant): ModelConfig {
  const weightDtype = variant?.weightDtype ?? base.defaultWeightDtype;
  return {
    selectedBaseModelId: base.id,
    selectedVariantId: variant?.id,
    architecture: base.architecture,
    attentionType: base.attentionType ?? (base.architecture === "mla-moe" ? "mla" : "gqa"),
    totalParamsB: base.totalParamsB,
    activeParamsB: base.activeParamsB,
    layers: base.numLayers,
    hiddenSize: base.hiddenSize,
    attentionHeads: base.numAttentionHeads,
    kvHeads: base.numKVHeads,
    headDim: base.headDim,
    kvLoraRank: base.kvLoraRank ?? null,
    qkRopeHeadDim: base.qkRopeHeadDim ?? null,
    qkNopeHeadDim: base.qkNopeHeadDim ?? null,
    vHeadDim: base.vHeadDim ?? null,
    mlaOverheadFactor: base.mlaOverheadFactor ?? 1,
    kvBytesPerTokenOverride: base.kvBytesPerTokenOverride ?? null,
    kvEstimateConfidence: base.kvEstimateConfidence,
    weightDtype,
    activationDtype: variant?.activationDtype ?? inferActivationDtype(weightDtype),
    kvCacheDtype: variant?.kvCacheDtype ?? base.defaultKVCacheDtype,
    quantizationMethod: variant?.quantizationMethod ?? "",
    sourceRepo: variant?.sourceRepo ?? base.sourceRepo ?? "",
    targetHardware: variant?.targetHardware ?? "",
    targetFramework: variant?.targetFramework ?? "",
    weightSource: variant ? "eco-tech" : "original",
    weightOverheadFactor: defaultWeightOverheadFactor(weightDtype),
    presetConfidence: base.confidence === "partial" || variant?.confidence === "partial" ? "partial" : "verified",
    maxContextLength: base.contextLength ?? null
  };
}

export function modelFromWeightVariant(base: BaseModelPreset, variant: QuantizedWeightVariant): ModelConfig {
  const weightDtype = variant.weightDtype;
  return {
    ...modelFromPreset(base),
    selectedVariantId: variant.id,
    weightSource: "eco-tech",
    weightDtype,
    activationDtype: variant.activationDtype ?? inferActivationDtype(weightDtype),
    quantizationMethod: variant.quantizationMethod ?? "",
    sourceRepo: `https://modelscope.cn/models/${variant.repoId}`,
    targetHardware: variant.targetHardware ?? "",
    targetFramework: variant.targetFramework ?? "unknown",
    weightOverheadFactor: variant.weightOverheadFactor ?? defaultWeightOverheadFactor(weightDtype)
  };
}

export const defaultWorkload: PlannerInput["workload"] = {
  avgInputTokens: 2048,
  avgOutputTokens: 512,
  p95InputTokens: 4096,
  p95OutputTokens: 1024,
  targetConcurrency: 64,
  targetTtftMs: 1500,
  targetTpotMs: 40
};

export const defaultParallel: PlannerInput["parallel"] = {
  tp: 4,
  dp: 2,
  pp: 1,
  ep: 1,
  pdSeparated: false
};
