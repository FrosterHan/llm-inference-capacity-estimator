import type { ModelArchitecture, ModelConfig, NumericDtype } from "@/lib/types";
import { modelPresetById, modelPresets } from "@/src/data/modelPresets";
import { quantizedVariantById, quantizedVariants } from "@/src/data/quantizedVariants";
import type { BaseModelPreset, QuantizedModelVariant } from "@/src/types/model";

export type ModelConfigSource = "local-preset" | "hugging-face" | "modelscope";
export type ModelConfigResolveStatus = "auto-resolved" | "partial" | "manual-required";

export interface ResolveModelConfigRequest {
  source: ModelConfigSource;
  repoId?: string;
  baseModelId?: string;
  variantId?: string;
  currentModel: ModelConfig;
}

export interface ResolveModelConfigResult {
  status: ModelConfigResolveStatus;
  model: ModelConfig;
  source: ModelConfigSource;
  resolvedFrom?: string;
  message: string;
}

type RawConfig = Record<string, unknown>;

const dtypeAliases: Record<string, NumericDtype> = {
  bfloat16: "bf16",
  bf16: "bf16",
  float16: "fp16",
  fp16: "fp16",
  half: "fp16",
  float32: "fp32",
  fp32: "fp32",
  fp8: "fp8",
  float8: "fp8",
  int8: "int8",
  uint8: "int8",
  int4: "int4",
  uint4: "int4"
};

function numberFromConfig(value: unknown) {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

function stringFromConfig(value: unknown) {
  return typeof value === "string" ? value : null;
}

function normalizeRepoId(repoId: string) {
  return repoId
    .trim()
    .replace(/^https:\/\/huggingface\.co\//, "")
    .replace(/^https:\/\/www\.modelscope\.cn\/models\//, "")
    .replace(/^https:\/\/modelscope\.cn\/models\//, "")
    .replace(/\/summary$/, "")
    .replace(/^models\//, "")
    .replace(/\/$/, "");
}

function inferDtype(value: unknown): NumericDtype | undefined {
  const raw = stringFromConfig(value)?.replace(/^torch\./, "").toLowerCase();
  return raw ? dtypeAliases[raw] : undefined;
}

function inferQuantizationMethod(value: unknown): string | undefined {
  if (!value || typeof value !== "object") {
    return undefined;
  }
  const config = value as RawConfig;
  const method =
    stringFromConfig(config.quant_method) ??
    stringFromConfig(config.quantization_method) ??
    stringFromConfig(config.load_in) ??
    stringFromConfig(config.bits);
  if (method) {
    return method;
  }
  try {
    return JSON.stringify(config);
  } catch {
    return "quantization_config";
  }
}

function inferArchitecture(config: RawConfig, fallback: ModelArchitecture): ModelArchitecture {
  const modelType = stringFromConfig(config.model_type)?.toLowerCase() ?? "";
  const architectures = Array.isArray(config.architectures) ? config.architectures.join(" ").toLowerCase() : "";
  const hasMla =
    "kv_lora_rank" in config ||
    "q_lora_rank" in config ||
    "qk_rope_head_dim" in config ||
    "v_head_dim" in config ||
    modelType.includes("deepseek") ||
    architectures.includes("deepseek");
  if (hasMla) {
    return "mla-moe";
  }
  const hasMoe =
    "num_experts" in config ||
    "n_routed_experts" in config ||
    "moe_intermediate_size" in config ||
    modelType.includes("moe") ||
    fallback === "moe";
  return hasMoe ? "moe" : "dense";
}

function mergePresetModel(base: BaseModelPreset, variant?: QuantizedModelVariant): ModelConfig {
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
    weightDtype: variant?.weightDtype ?? base.defaultWeightDtype,
    kvCacheDtype: variant?.kvCacheDtype ?? base.defaultKVCacheDtype,
    quantizationMethod: variant?.quantizationMethod ?? "",
    sourceRepo: variant?.sourceRepo ?? base.sourceRepo ?? "",
    targetHardware: variant?.targetHardware ?? "",
    targetFramework: variant?.targetFramework ?? "",
    presetConfidence: base.confidence === "partial" || variant?.confidence === "partial" ? "partial" : "verified",
    maxContextLength: base.contextLength ?? null
  };
}

function applyConfigToModel(config: RawConfig, current: ModelConfig, sourceRepo?: string): ModelConfig {
  const numLayers = numberFromConfig(config.num_hidden_layers) ?? current.layers;
  const hiddenSize = numberFromConfig(config.hidden_size) ?? current.hiddenSize;
  const numAttentionHeads = numberFromConfig(config.num_attention_heads) ?? current.attentionHeads;
  const numKVHeads = numberFromConfig(config.num_key_value_heads) ?? numAttentionHeads ?? current.kvHeads;
  const configHeadDim = numberFromConfig(config.head_dim);
  const derivedHeadDim =
    configHeadDim ??
    (hiddenSize !== null && numAttentionHeads !== null && numAttentionHeads > 0
      ? hiddenSize / numAttentionHeads
      : current.headDim);
  const maxContextLength =
    numberFromConfig(config.max_position_embeddings) ??
    numberFromConfig(config.max_sequence_length) ??
    numberFromConfig(config.seq_length) ??
    current.maxContextLength ??
    null;
  const weightDtype = inferDtype(config.torch_dtype) ?? current.weightDtype;
  const quantizationMethod = inferQuantizationMethod(config.quantization_config) ?? current.quantizationMethod ?? "";
  const architecture = inferArchitecture(config, current.architecture);
  const attentionType = architecture === "mla-moe" ? "mla" : current.attentionType ?? "gqa";
  const activeParamsB =
    current.activeParamsB > 0
      ? current.activeParamsB
      : architecture === "dense"
        ? current.totalParamsB
        : current.activeParamsB;

  return {
    ...current,
    architecture,
    attentionType,
    layers: numLayers,
    hiddenSize,
    attentionHeads: numAttentionHeads,
    kvHeads: numKVHeads,
    headDim: derivedHeadDim,
    kvLoraRank: numberFromConfig(config.kv_lora_rank) ?? current.kvLoraRank ?? null,
    qkRopeHeadDim: numberFromConfig(config.qk_rope_head_dim) ?? current.qkRopeHeadDim ?? null,
    qkNopeHeadDim: numberFromConfig(config.qk_nope_head_dim) ?? current.qkNopeHeadDim ?? null,
    vHeadDim: numberFromConfig(config.v_head_dim) ?? current.vHeadDim ?? null,
    mlaOverheadFactor: current.mlaOverheadFactor ?? 1,
    kvEstimateConfidence: architecture === "mla-moe" ? "approximate" : current.kvEstimateConfidence,
    weightDtype,
    activeParamsB,
    quantizationMethod,
    sourceRepo: sourceRepo ?? current.sourceRepo,
    maxContextLength,
    presetConfidence: architecture === "mla-moe" ? "partial" : current.presetConfidence
  };
}

async function fetchJson(url: string): Promise<RawConfig | null> {
  try {
    const response = await fetch(url, { cache: "no-store" });
    if (!response.ok) {
      return null;
    }
    const payload = (await response.json()) as unknown;
    return unwrapConfigPayload(payload);
  } catch {
    return null;
  }
}

function parseMaybeJson(value: unknown): RawConfig | null {
  if (typeof value !== "string") {
    return null;
  }
  try {
    const parsed = JSON.parse(value) as unknown;
    return parsed && typeof parsed === "object" && !Array.isArray(parsed) ? (parsed as RawConfig) : null;
  } catch {
    return null;
  }
}

function unwrapConfigPayload(payload: unknown): RawConfig | null {
  if (!payload || typeof payload !== "object" || Array.isArray(payload)) {
    return parseMaybeJson(payload);
  }
  const objectPayload = payload as RawConfig;
  if ("model_type" in objectPayload || "num_hidden_layers" in objectPayload || "architectures" in objectPayload) {
    return objectPayload;
  }
  const candidates = [
    objectPayload.Data,
    objectPayload.data,
    objectPayload.Content,
    objectPayload.content,
    objectPayload.File,
    objectPayload.file
  ];
  for (const candidate of candidates) {
    const parsed = parseMaybeJson(candidate);
    if (parsed) {
      return parsed;
    }
    if (candidate && typeof candidate === "object" && !Array.isArray(candidate)) {
      const nested = unwrapConfigPayload(candidate);
      if (nested) {
        return nested;
      }
    }
  }
  return null;
}

function findVariantByRepoId(repoId: string) {
  const normalized = normalizeRepoId(repoId).toLowerCase();
  return quantizedVariants.find((variant) => {
    const source = normalizeRepoId(variant.sourceRepo).toLowerCase();
    return source === normalized || variant.displayName.toLowerCase() === normalized;
  });
}

function findBaseByRepoId(repoId: string) {
  const normalized = normalizeRepoId(repoId).toLowerCase();
  return modelPresets.find((preset) => {
    const source = preset.sourceRepo ? normalizeRepoId(preset.sourceRepo).toLowerCase() : "";
    return source === normalized || preset.displayName.toLowerCase() === normalized || preset.id.toLowerCase() === normalized;
  });
}

async function resolveHuggingFace(repoId: string, currentModel: ModelConfig): Promise<ResolveModelConfigResult> {
  const normalized = normalizeRepoId(repoId);
  const url = `https://huggingface.co/${normalized}/raw/main/config.json`;
  const config = await fetchJson(url);
  if (!config) {
    return {
      status: "manual-required",
      model: {
        ...currentModel,
        sourceRepo: normalized,
        presetConfidence: "partial"
      },
      source: "hugging-face",
      resolvedFrom: url,
      message: "无法读取 Hugging Face config.json，请手动填写模型结构参数。"
    };
  }
  return {
    status: "auto-resolved",
    model: applyConfigToModel(config, currentModel, normalized),
    source: "hugging-face",
    resolvedFrom: url,
    message: "已从 Hugging Face config.json 自动填充。"
  };
}

async function resolveModelScope(repoId: string, currentModel: ModelConfig): Promise<ResolveModelConfigResult> {
  const normalized = normalizeRepoId(repoId);
  const variant = findVariantByRepoId(normalized);
  const base = variant ? modelPresetById.get(variant.baseModelId) : findBaseByRepoId(normalized);
  const inherited = base ? mergePresetModel(base, variant) : currentModel;
  const [owner, ...nameParts] = normalized.split("/");
  const modelName = nameParts.join("/");
  const encodedFile = encodeURIComponent("config.json");
  const urls = [
    `https://modelscope.cn/api/v1/models/${normalized}/repo?Revision=master&FilePath=config.json`,
    `https://www.modelscope.cn/api/v1/models/${normalized}/repo?Revision=master&FilePath=config.json`,
    owner && modelName
      ? `https://modelscope.cn/api/v1/models/${owner}/${modelName}/repo?Revision=master&FilePath=${encodedFile}`
      : "",
    `https://modelscope.cn/models/${normalized}/resolve/master/config.json`,
    `https://www.modelscope.cn/models/${normalized}/resolve/master/config.json`
  ].filter(Boolean);

  for (const url of urls) {
    const config = await fetchJson(url);
    if (config) {
      return {
        status: "auto-resolved",
        model: applyConfigToModel(config, inherited, normalized),
        source: "modelscope",
        resolvedFrom: url,
        message: "已从 ModelScope config.json 自动填充。"
      };
    }
  }

  if (base) {
    return {
      status: "partial",
      model: {
        ...inherited,
        sourceRepo: variant?.sourceRepo ?? base.sourceRepo ?? normalized,
        presetConfidence: "partial"
      },
      source: "modelscope",
      resolvedFrom: variant?.sourceRepo ?? base.sourceRepo ?? normalized,
      message: variant
        ? "未读取到 ModelScope config.json，已通过量化变体的 baseModelId 继承基础模型结构。"
        : "未读取到 ModelScope config.json，已使用本地 preset 作为 partial 结构。"
    };
  }

  return {
    status: "partial",
    model: {
      ...currentModel,
      sourceRepo: normalized,
      presetConfidence: "partial"
    },
    source: "modelscope",
    resolvedFrom: normalized,
    message: "未读取到 ModelScope config.json，请手动补充缺失结构参数。"
  };
}

export async function resolveModelConfig(request: ResolveModelConfigRequest): Promise<ResolveModelConfigResult> {
  if (request.source === "local-preset") {
    const variant = request.variantId ? quantizedVariantById.get(request.variantId) : undefined;
    const baseId = variant?.baseModelId ?? request.baseModelId;
    const base = baseId ? modelPresetById.get(baseId) : undefined;
    if (!base) {
      return {
        status: "manual-required",
        model: request.currentModel,
        source: "local-preset",
        message: "未选择可解析的本地 preset。"
      };
    }
    return {
      status: base.confidence === "partial" || variant?.confidence === "partial" ? "partial" : "auto-resolved",
      model: mergePresetModel(base, variant),
      source: "local-preset",
      resolvedFrom: variant?.displayName ?? base.displayName,
      message: "已从本地 preset 填充。"
    };
  }

  const repoId = request.repoId?.trim();
  if (!repoId) {
    return {
      status: "manual-required",
      model: request.currentModel,
      source: request.source,
      message: "请输入 repo id。"
    };
  }

  return request.source === "hugging-face"
    ? resolveHuggingFace(repoId, request.currentModel)
    : resolveModelScope(repoId, request.currentModel);
}
