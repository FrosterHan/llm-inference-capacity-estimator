"use client";

import Link from "next/link";
import { useMemo, useState } from "react";
import { ArrowLeft, Plus, RotateCcw, Trash2, Wand2 } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Select } from "@/components/ui/select";
import { formatNumber } from "@/lib/utils";
import type { ActivationDtype, AttentionType, HardwareConfig, ModelArchitecture, ModelConfig, NumericDtype } from "@/lib/types";
import { hardwarePresetById, hardwarePresets } from "@/src/data/hardwarePresets";
import { modelPresetById, modelPresets } from "@/src/data/modelPresets";
import { ecoTechWeightVariantById, ecoTechWeightVariants } from "@/src/data/quantizedVariants";
import {
  calculateWorkloadCapacity,
  calculateModelFitStrategies,
  commonParallelStrategies,
  type KvShardingAssumption,
  type ModelFitStatus,
  type ParallelStrategyInput
} from "@/src/lib/calculators/modelFitCalculator";
import type { HardwarePreset } from "@/src/types/hardware";
import type { BaseModelPreset } from "@/src/types/model";

type WeightSource = "original" | "eco-tech" | "custom";
type ActivationReserveMode = "auto" | "manual";

const weightDtypes: NumericDtype[] = ["bf16", "fp16", "fp8", "int8", "w8a8", "int4", "w4a8", "w4a4", "fp32"];
const activationDtypes: ActivationDtype[] = ["bf16", "fp16", "fp8", "int8", "int4"];
const kvCacheDtypes: NumericDtype[] = ["fp16", "bf16", "fp8", "int8"];

function inferActivationDtype(weightDtype: NumericDtype): ActivationDtype {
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

function defaultWeightOverheadFactor(weightDtype: NumericDtype) {
  if (weightDtype === "fp8" || weightDtype === "int8" || weightDtype === "w8a8") {
    return 1.05;
  }
  if (weightDtype === "int4" || weightDtype === "w4a8" || weightDtype === "w4a4") {
    return 1.1;
  }
  return 1;
}

const fitStatusLabel: Record<ModelFitStatus, string> = {
  fits: "weights fit",
  weights_exceed_memory: "weights exceed memory",
  available_kv_memory_non_positive: "available KV <= 0",
  missing_standard_kv_params: "missing MHA/GQA/MQA KV params",
  missing_mla_kv_params: "missing MLA KV params"
};

function hardwareFromPreset(preset: HardwarePreset): HardwareConfig {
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

function modelFromPreset(preset: BaseModelPreset): ModelConfig {
  return {
    selectedBaseModelId: preset.id,
    architecture: preset.architecture,
    attentionType: preset.attentionType ?? (preset.architecture === "mla-moe" ? "mla" : "gqa"),
    totalParamsB: preset.totalParamsB,
    activeParamsB: preset.activeParamsB,
    layers: preset.numLayers,
    hiddenSize: preset.hiddenSize,
    attentionHeads: preset.numAttentionHeads,
    kvHeads: preset.numKVHeads,
    headDim: preset.headDim,
    kvLoraRank: preset.kvLoraRank ?? null,
    qkRopeHeadDim: preset.qkRopeHeadDim ?? null,
    qkNopeHeadDim: preset.qkNopeHeadDim ?? null,
    vHeadDim: preset.vHeadDim ?? null,
    mlaOverheadFactor: preset.mlaOverheadFactor ?? 1,
    kvBytesPerTokenOverride: preset.kvBytesPerTokenOverride ?? null,
    kvEstimateConfidence: preset.kvEstimateConfidence,
    weightDtype: preset.defaultWeightDtype,
    activationDtype: inferActivationDtype(preset.defaultWeightDtype),
    kvCacheDtype: preset.defaultKVCacheDtype,
    quantizationMethod: "",
    sourceRepo: preset.sourceRepo ?? "",
    targetHardware: "",
    targetFramework: "",
    weightSource: "original",
    weightOverheadFactor: defaultWeightOverheadFactor(preset.defaultWeightDtype),
    presetConfidence: preset.confidence,
    maxContextLength: preset.contextLength ?? null
  };
}

function defaultHardware(): HardwareConfig {
  const preset = hardwarePresetById.get("nvidia-h100-sxm-80gb") ?? hardwarePresets[0];
  return hardwareFromPreset(preset);
}

function defaultHardwarePreset(): HardwarePreset {
  return hardwarePresetById.get("nvidia-h100-sxm-80gb") ?? hardwarePresets[0];
}

function defaultModel(): ModelConfig {
  const preset = modelPresetById.get("qwen3-8b") ?? modelPresets[0];
  return modelFromPreset(preset);
}

function Field({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <div className="grid min-w-0 gap-1.5">
      <Label>{label}</Label>
      {children}
    </div>
  );
}

function NumberInput({
  value,
  onChange,
  min = 0,
  step = 1,
  placeholder,
  disabled = false
}: {
  value: number | null;
  onChange: (value: number | null) => void;
  min?: number;
  step?: number;
  placeholder?: string;
  disabled?: boolean;
}) {
  return (
    <Input
      type="number"
      min={min}
      step={step}
      value={value ?? ""}
      placeholder={placeholder}
      disabled={disabled}
      onChange={(event) => onChange(event.target.value === "" ? null : Number(event.target.value))}
    />
  );
}

function formatMaybe(value: number | null, digits = 0, suffix = "") {
  return value === null ? "需要结构参数" : `${formatNumber(value, digits)}${suffix}`;
}

function statusTone(status: ModelFitStatus) {
  if (status === "fits") {
    return "border-emerald-200 bg-emerald-50 text-emerald-700";
  }
  if (status === "weights_exceed_memory") {
    return "border-red-200 bg-red-50 text-red-700";
  }
  return "border-amber-200 bg-amber-50 text-amber-700";
}

function makeStrategyId() {
  return `strategy-${Date.now()}-${Math.round(Math.random() * 1000)}`;
}

export default function ModelFitPage() {
  const [hardware, setHardware] = useState<HardwareConfig>(defaultHardware());
  const [model, setModel] = useState<ModelConfig>(defaultModel());
  const [memoryUtilization, setMemoryUtilization] = useState(defaultHardwarePreset().defaultMemoryUtilization ?? 0.9);
  const [runtimeReserveGB, setRuntimeReserveGB] = useState(defaultHardwarePreset().defaultRuntimeReserveGB ?? 4);
  const [activationReserveMode, setActivationReserveMode] = useState<ActivationReserveMode>("auto");
  const [activationReserveRatio, setActivationReserveRatio] = useState(0.05);
  const [activationReserveGB, setActivationReserveGB] = useState(2);
  const [weightSource, setWeightSource] = useState<WeightSource>("original");
  const [strategies, setStrategies] = useState<ParallelStrategyInput[]>(commonParallelStrategies);
  const [advancedOpen, setAdvancedOpen] = useState(false);
  const [kvShardingAssumption, setKvShardingAssumption] = useState<KvShardingAssumption>("auto");
  const [manualKvBytesPerTokenOverride, setManualKvBytesPerTokenOverride] = useState<number | null>(null);
  const [workloadOpen, setWorkloadOpen] = useState(false);
  const [workloadTokens, setWorkloadTokens] = useState({
    avgInputTokens: 2048,
    avgOutputTokens: 512,
    p95InputTokens: 4096,
    p95OutputTokens: 1024,
    mode: "average" as "average" | "p95"
  });
  const effectiveActivationReserveGB =
    activationReserveMode === "auto" ? hardware.memoryGb * activationReserveRatio : activationReserveGB;
  const selectedEcoTechVariant = model.selectedVariantId ? ecoTechWeightVariantById.get(model.selectedVariantId) : undefined;

  const results = useMemo(
    () =>
      calculateModelFitStrategies(
        {
          deviceMemoryPerDeviceGB: hardware.memoryGb,
          memoryUtilization,
          runtimeReserveGB,
          activationReserveGB: effectiveActivationReserveGB,
          totalParamsB: model.totalParamsB,
          architecture: model.architecture,
          layers: model.layers,
          hiddenSize: model.hiddenSize,
          attentionHeads: model.attentionHeads,
          kvHeads: model.kvHeads,
          headDim: model.headDim,
          kvLoraRank: model.kvLoraRank,
          qkRopeHeadDim: model.qkRopeHeadDim,
          mlaOverheadFactor: model.mlaOverheadFactor,
          manualKvBytesPerTokenOverride,
          kvShardingAssumption,
          attentionType: model.attentionType ?? (model.architecture === "mla-moe" ? "mla" : "gqa"),
          weightDtype: model.weightDtype,
          weightOverheadFactor: model.weightOverheadFactor,
          kvCacheDtype: model.kvCacheDtype
        },
        strategies
      ),
    [effectiveActivationReserveGB, hardware.memoryGb, kvShardingAssumption, manualKvBytesPerTokenOverride, memoryUtilization, model, runtimeReserveGB, strategies]
  );
  const workloadCapacityResults = useMemo(() => {
    const inputTokens = workloadTokens.mode === "average" ? workloadTokens.avgInputTokens : workloadTokens.p95InputTokens;
    const outputTokens = workloadTokens.mode === "average" ? workloadTokens.avgOutputTokens : workloadTokens.p95OutputTokens;
    return calculateWorkloadCapacity(results, inputTokens, outputTokens);
  }, [results, workloadTokens]);

  const setHardwareField = <K extends keyof HardwareConfig>(key: K, value: HardwareConfig[K]) =>
    setHardware((current) => ({ ...current, [key]: value }));
  const setModelField = <K extends keyof ModelConfig>(key: K, value: ModelConfig[K]) =>
    setModel((current) => ({ ...current, [key]: value }));
  const setAttentionType = (attentionType: AttentionType) =>
    setModel((current) => ({
      ...current,
      attentionType,
      kvHeads:
        attentionType === "mha"
          ? current.attentionHeads
          : attentionType === "mqa"
            ? 1
            : current.kvHeads
    }));
  const setAttentionHeads = (value: number | null) =>
    setModel((current) => ({
      ...current,
      attentionHeads: value,
      kvHeads: current.attentionType === "mha" ? value : current.attentionType === "mqa" ? 1 : current.kvHeads
    }));
  const setWeightDtype = (weightDtype: NumericDtype) =>
    setModel((current) => ({
      ...current,
      weightDtype,
      activationDtype: inferActivationDtype(weightDtype),
      weightOverheadFactor: defaultWeightOverheadFactor(weightDtype)
    }));
  const setWeightSourceValue = (nextSource: WeightSource) => {
    setWeightSource(nextSource);
    if (nextSource === "original") {
      const base = model.selectedBaseModelId ? modelPresetById.get(model.selectedBaseModelId) : undefined;
      setModel((current) => ({
        ...(base ? modelFromPreset(base) : current),
        selectedVariantId: undefined,
        weightSource: "original"
      }));
      return;
    }
    if (nextSource === "custom") {
      setModel((current) => ({ ...current, selectedVariantId: undefined, weightSource: "custom" }));
    }
  };
  const applyEcoTechVariant = (variantId: string) => {
    const variant = ecoTechWeightVariantById.get(variantId);
    const base = variant ? modelPresetById.get(variant.baseModelId) : undefined;
    if (!variant || !base) {
      setModel((current) => ({ ...current, selectedVariantId: undefined }));
      return;
    }
    setWeightSource("eco-tech");
    setModel({
      ...modelFromPreset(base),
      selectedVariantId: variant.id,
      weightSource: "eco-tech",
      weightDtype: variant.weightDtype,
      activationDtype: variant.activationDtype ?? inferActivationDtype(variant.weightDtype),
      quantizationMethod: variant.quantizationMethod ?? "",
      sourceRepo: `https://modelscope.cn/models/${variant.repoId}`,
      targetHardware: variant.targetHardware ?? "",
      targetFramework: variant.targetFramework ?? "unknown",
      weightOverheadFactor: variant.weightOverheadFactor ?? defaultWeightOverheadFactor(variant.weightDtype)
    });
  };
  const updateStrategy = <K extends keyof ParallelStrategyInput>(
    id: string,
    key: K,
    value: ParallelStrategyInput[K]
  ) => setStrategies((current) => current.map((strategy) => (strategy.id === id ? { ...strategy, [key]: value } : strategy)));
  const setWorkloadToken = <K extends keyof typeof workloadTokens>(key: K, value: (typeof workloadTokens)[K]) =>
    setWorkloadTokens((current) => ({ ...current, [key]: value }));

  const applyHardwarePreset = (presetId: string) => {
    const preset = hardwarePresetById.get(presetId);
    if (preset) {
      setHardware(hardwareFromPreset(preset));
      setMemoryUtilization(preset.defaultMemoryUtilization ?? 0.9);
      setRuntimeReserveGB(preset.defaultRuntimeReserveGB ?? 4);
      return;
    }
    setHardware((current) => ({ ...current, selectedHardwarePresetId: undefined, sourceConfidence: "user-provided" }));
  };

  const applyModelPreset = (presetId: string) => {
    const preset = modelPresetById.get(presetId);
    if (preset) {
      setModel(modelFromPreset(preset));
      setWeightSource("original");
      return;
    }
    setModel((current) => ({ ...current, selectedBaseModelId: undefined, presetConfidence: undefined }));
  };

  const addStrategy = () =>
    setStrategies((current) => [
      ...current,
      {
        id: makeStrategyId(),
        tp: 1,
        pp: 1,
        dp: 1,
        ep: 1
      }
    ]);

  return (
    <main className="min-h-screen px-4 py-5 md:px-8">
      <div className="mx-auto flex max-w-[1500px] flex-col gap-5">
        <section className="flex flex-col gap-4 border-b border-border pb-5 lg:flex-row lg:items-end lg:justify-between">
          <div>
            <Link href="/" className="mb-3 inline-flex items-center gap-2 text-sm font-medium text-muted-foreground hover:text-foreground">
              <ArrowLeft className="h-4 w-4" />
              Back to estimator
            </Link>
            <h1 className="text-3xl font-semibold tracking-normal md:text-4xl">Model Fit & Max Context Explorer</h1>
            <p className="mt-3 max-w-3xl text-sm leading-6 text-muted-foreground">
              根据硬件显存、模型结构、精度和多组并行策略估算模型权重是否放得下，以及单请求可支持的最大上下文长度。
            </p>
          </div>
          <Button
            variant="outline"
            onClick={() => {
              const preset = defaultHardwarePreset();
              setHardware(hardwareFromPreset(preset));
              setMemoryUtilization(preset.defaultMemoryUtilization ?? 0.9);
              setRuntimeReserveGB(preset.defaultRuntimeReserveGB ?? 4);
              setModel(defaultModel());
              setActivationReserveMode("auto");
              setActivationReserveRatio(0.05);
              setActivationReserveGB(2);
              setWeightSource("original");
              setStrategies(commonParallelStrategies);
              setKvShardingAssumption("auto");
              setManualKvBytesPerTokenOverride(null);
            }}
          >
            <RotateCcw className="h-4 w-4" />
            Reset
          </Button>
        </section>

        <section className="grid min-w-0 gap-4 xl:grid-cols-[420px_minmax(0,1fr)]">
          <div className="flex min-w-0 flex-col gap-4">
            <Card>
              <CardHeader>
                <CardTitle>Hardware</CardTitle>
                <CardDescription>选择预设硬件或手动填写显存参数</CardDescription>
              </CardHeader>
              <CardContent className="grid gap-3 md:grid-cols-2 xl:grid-cols-1">
                <Field label="Hardware preset">
                  <Select value={hardware.selectedHardwarePresetId ?? ""} onChange={(event) => applyHardwarePreset(event.target.value)}>
                    <option value="">Manual hardware</option>
                    {hardwarePresets.map((preset) => (
                      <option value={preset.id} key={preset.id}>
                        {preset.name}
                      </option>
                    ))}
                  </Select>
                </Field>
                <Field label="Name">
                  <Input value={hardware.name} onChange={(event) => setHardwareField("name", event.target.value)} />
                </Field>
                <Field label="Device memory GB">
                  <NumberInput value={hardware.memoryGb} onChange={(value) => setHardwareField("memoryGb", value ?? 0)} />
                </Field>
                <Field label="Device count">
                  <NumberInput value={hardware.acceleratorCount} onChange={(value) => setHardwareField("acceleratorCount", value ?? 1)} />
                </Field>
                <Field label="Memory utilization">
                  <NumberInput value={memoryUtilization} min={0} step={0.01} onChange={(value) => setMemoryUtilization(value ?? 0)} />
                </Field>
                <Field label="Runtime reserve GB">
                  <NumberInput value={runtimeReserveGB} onChange={(value) => setRuntimeReserveGB(value ?? 0)} />
                </Field>
                {hardware.sourceConfidence && hardware.sourceConfidence !== "official" && (
                  <div className="rounded-md border border-amber-200 bg-amber-50 p-3 text-sm text-amber-900 md:col-span-2 xl:col-span-1">
                    {hardware.sourceConfidence === "public-report"
                      ? "该硬件参数来自公开资料，可能与不同厂商服务器版本存在差异。"
                      : "该硬件参数来自公开报道、伙伴资料、路线图或用户提供，可能与实际设备版本存在差异。"}
                  </div>
                )}
              </CardContent>
            </Card>

            <Card>
              <CardHeader>
                <CardTitle>Model</CardTitle>
                <CardDescription>选择模型预设或手动填写结构参数。Attention type determines KV cache estimation formula.</CardDescription>
              </CardHeader>
              <CardContent className="grid gap-3 md:grid-cols-2 xl:grid-cols-1">
                <Field label="Base Model">
                  <Select value={model.selectedBaseModelId ?? ""} onChange={(event) => applyModelPreset(event.target.value)}>
                    <option value="">Manual model</option>
                    {modelPresets.map((preset) => (
                      <option value={preset.id} key={preset.id}>
                        {preset.displayName}
                      </option>
                    ))}
                  </Select>
                </Field>
                <Field label="Weight Source">
                  <Select value={weightSource} onChange={(event) => setWeightSourceValue(event.target.value as WeightSource)}>
                    <option value="original">original</option>
                    <option value="eco-tech">eco-tech</option>
                    <option value="custom">custom</option>
                  </Select>
                </Field>
                {weightSource === "eco-tech" && (
                  <Field label="Quantized Variant">
                    <Select value={model.selectedVariantId ?? ""} onChange={(event) => applyEcoTechVariant(event.target.value)}>
                      <option value="">Select Eco-Tech variant</option>
                      {ecoTechWeightVariants.map((variant) => (
                        <option value={variant.id} key={variant.id}>
                          {variant.name}
                        </option>
                      ))}
                    </Select>
                  </Field>
                )}
                {weightSource === "eco-tech" && selectedEcoTechVariant && (
                  <div className="grid gap-2 rounded-md border border-cyan-200 bg-cyan-50 p-3 text-sm text-cyan-900 md:col-span-2 xl:col-span-1">
                    <div className="flex flex-wrap gap-2">
                      <Badge className="border-cyan-200 bg-white text-cyan-800">Eco-Tech Quantized Weight</Badge>
                      {selectedEcoTechVariant.inheritsStructureFromBase && (
                        <Badge className="border-cyan-200 bg-white text-cyan-800">inherits base structure</Badge>
                      )}
                    </div>
                    <p>结构参数继承自 base model，当前条目只覆盖量化权重形态。</p>
                  </div>
                )}
                <Field label="Architecture">
                  <Select value={model.architecture} onChange={(event) => setModelField("architecture", event.target.value as ModelArchitecture)}>
                    <option value="dense">Dense</option>
                    <option value="moe">MoE</option>
                    <option value="mla-moe">MLA MoE</option>
                  </Select>
                </Field>
                <Field label="Attention type">
                  <Select value={model.attentionType ?? "gqa"} onChange={(event) => setAttentionType(event.target.value as AttentionType)}>
                    <option value="mha">MHA</option>
                    <option value="gqa">GQA</option>
                    <option value="mqa">MQA</option>
                    <option value="mla">MLA</option>
                  </Select>
                </Field>
                <Field label="Total params B">
                  <NumberInput value={model.totalParamsB} step={0.1} onChange={(value) => setModelField("totalParamsB", value ?? 0)} />
                </Field>
                <Field label="Layers">
                  <NumberInput value={model.layers} onChange={(value) => setModelField("layers", value)} />
                </Field>
                <Field label="Hidden size">
                  <NumberInput value={model.hiddenSize} onChange={(value) => setModelField("hiddenSize", value)} />
                </Field>
                <Field label="Attention heads">
                  <NumberInput value={model.attentionHeads} onChange={setAttentionHeads} />
                </Field>
                {(model.attentionType ?? "gqa") !== "mla" ? (
                  <>
                    <Field label="KV heads">
                      <NumberInput
                        value={model.attentionType === "mha" ? model.attentionHeads : model.attentionType === "mqa" ? 1 : model.kvHeads}
                        disabled={model.attentionType === "mha" || model.attentionType === "mqa"}
                        onChange={(value) => setModelField("kvHeads", value)}
                      />
                    </Field>
                    <Field label="Head dim">
                      <NumberInput value={model.headDim} onChange={(value) => setModelField("headDim", value)} />
                    </Field>
                  </>
                ) : (
                  <>
                    <Field label="KV LoRA rank">
                      <NumberInput value={model.kvLoraRank ?? null} onChange={(value) => setModelField("kvLoraRank", value)} />
                    </Field>
                    <Field label="QK rope head dim">
                      <NumberInput value={model.qkRopeHeadDim ?? null} onChange={(value) => setModelField("qkRopeHeadDim", value)} />
                    </Field>
                    <Field label="QK nope head dim">
                      <NumberInput value={model.qkNopeHeadDim ?? null} onChange={(value) => setModelField("qkNopeHeadDim", value)} />
                    </Field>
                    <Field label="V head dim">
                      <NumberInput value={model.vHeadDim ?? null} onChange={(value) => setModelField("vHeadDim", value)} />
                    </Field>
                    <Field label="MLA overhead factor">
                      <NumberInput
                        value={model.mlaOverheadFactor ?? 1}
                        min={0}
                        step={0.05}
                        onChange={(value) => setModelField("mlaOverheadFactor", value ?? 1)}
                      />
                    </Field>
                  </>
                )}
                <Field label="Weight dtype">
                  <Select value={model.weightDtype} onChange={(event) => setWeightDtype(event.target.value as NumericDtype)}>
                    {weightDtypes.map((dtype) => (
                      <option value={dtype} key={dtype}>
                        {dtype.toUpperCase()}
                      </option>
                    ))}
                  </Select>
                </Field>
                <Field label="Activation dtype">
                  <Select
                    value={model.activationDtype ?? inferActivationDtype(model.weightDtype)}
                    onChange={(event) => setModelField("activationDtype", event.target.value as ActivationDtype)}
                  >
                    {activationDtypes.map((dtype) => (
                      <option value={dtype} key={dtype}>
                        {dtype.toUpperCase()}
                      </option>
                    ))}
                  </Select>
                </Field>
                <Field label="KV cache dtype">
                  <Select value={model.kvCacheDtype} onChange={(event) => setModelField("kvCacheDtype", event.target.value as NumericDtype)}>
                    {kvCacheDtypes.map((dtype) => (
                      <option value={dtype} key={dtype}>
                        {dtype.toUpperCase()}
                      </option>
                    ))}
                  </Select>
                </Field>
                <Field label="Quantization method">
                  <Input
                    value={model.quantizationMethod ?? ""}
                    onChange={(event) => setModelField("quantizationMethod", event.target.value)}
                    placeholder="W8A8 / W4A8 / W4A4"
                  />
                </Field>
                <Field label="Source repo">
                  <Input value={model.sourceRepo ?? ""} onChange={(event) => setModelField("sourceRepo", event.target.value)} />
                </Field>
                <Field label="Target framework">
                  <Input value={model.targetFramework ?? ""} onChange={(event) => setModelField("targetFramework", event.target.value)} />
                </Field>
                <Field label="Target hardware">
                  <Input value={model.targetHardware ?? ""} onChange={(event) => setModelField("targetHardware", event.target.value)} />
                </Field>
                <Field label="Activation reserve mode">
                  <Select value={activationReserveMode} onChange={(event) => setActivationReserveMode(event.target.value as ActivationReserveMode)}>
                    <option value="auto">auto</option>
                    <option value="manual">manual</option>
                  </Select>
                </Field>
                {activationReserveMode === "auto" && (
                  <Field label="Activation reserve ratio">
                    <NumberInput value={activationReserveRatio} min={0} step={0.01} onChange={(value) => setActivationReserveRatio(value ?? 0)} />
                  </Field>
                )}
                <Field label="Activation reserve GB">
                  <NumberInput
                    value={effectiveActivationReserveGB}
                    disabled={activationReserveMode === "auto"}
                    onChange={(value) => setActivationReserveGB(value ?? 0)}
                  />
                </Field>
                <div className="rounded-md border border-border bg-muted/30 p-3 text-sm text-muted-foreground md:col-span-2 xl:col-span-1">
                  Activation reserve is an approximate temporary memory buffer for runtime activations, framework workspace, and communication buffers.
                </div>
                {(model.attentionType === "mla" || model.architecture === "mla-moe") && (
                  <div className="rounded-md border border-amber-200 bg-amber-50 p-3 text-sm text-amber-900 md:col-span-2 xl:col-span-1">
                    MLA KV cache estimation is approximate.
                  </div>
                )}
              </CardContent>
            </Card>
          </div>

          <div className="flex min-w-0 flex-col gap-4">
            <Card>
              <CardHeader>
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <CardTitle>Parallel Strategy List</CardTitle>
                    <CardDescription>多组 TP / PP / DP / EP 并行策略对比</CardDescription>
                  </div>
                  <div className="flex flex-wrap gap-2">
                    <Button variant="outline" onClick={() => setStrategies(commonParallelStrategies)}>
                      <Wand2 className="h-4 w-4" />
                      常见组合
                    </Button>
                    <Button onClick={addStrategy}>
                      <Plus className="h-4 w-4" />
                      添加策略
                    </Button>
                  </div>
                </div>
              </CardHeader>
              <CardContent className="grid gap-3">
                {strategies.map((strategy) => (
                  <div key={strategy.id} className="grid min-w-0 gap-3 rounded-md border border-border bg-white p-3 sm:grid-cols-2 lg:grid-cols-[repeat(4,minmax(72px,1fr))_auto]">
                    <Field label="TP">
                      <NumberInput value={strategy.tp} onChange={(value) => updateStrategy(strategy.id, "tp", value ?? 1)} />
                    </Field>
                    <Field label="PP">
                      <NumberInput value={strategy.pp} onChange={(value) => updateStrategy(strategy.id, "pp", value ?? 1)} />
                    </Field>
                    <Field label="DP">
                      <NumberInput value={strategy.dp} onChange={(value) => updateStrategy(strategy.id, "dp", value ?? 1)} />
                    </Field>
                    <Field label="EP">
                      <NumberInput value={strategy.ep ?? 1} onChange={(value) => updateStrategy(strategy.id, "ep", value ?? 1)} />
                    </Field>
                    <Button
                      variant="outline"
                      className="self-end"
                      onClick={() => setStrategies((current) => current.filter((item) => item.id !== strategy.id))}
                    >
                      <Trash2 className="h-4 w-4" />
                    </Button>
                  </div>
                ))}
              </CardContent>
            </Card>

            <Card>
              <CardHeader>
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <CardTitle>Advanced Assumptions</CardTitle>
                    <CardDescription>KV cache 分片口径和手动覆盖值</CardDescription>
                  </div>
                  <Button variant="outline" onClick={() => setAdvancedOpen((current) => !current)}>
                    {advancedOpen ? "收起" : "展开"}
                  </Button>
                </div>
              </CardHeader>
              {advancedOpen && (
                <CardContent className="grid gap-3 md:grid-cols-2">
                  <Field label="KV sharding assumption">
                    <Select value={kvShardingAssumption} onChange={(event) => setKvShardingAssumption(event.target.value as KvShardingAssumption)}>
                      <option value="auto">auto</option>
                      <option value="conservative">conservative</option>
                      <option value="optimistic">optimistic</option>
                    </Select>
                  </Field>
                  <Field label="Manual KV bytes/token override">
                    <NumberInput
                      value={manualKvBytesPerTokenOverride}
                      onChange={setManualKvBytesPerTokenOverride}
                      placeholder="optional"
                    />
                  </Field>
                  <div className="rounded-md border border-border bg-muted/30 p-3 text-xs leading-5 text-muted-foreground md:col-span-2">
                    auto: MHA/GQA/MQA 与 MLA 都按 PP 切分 layer；TP 默认不切分 KV cache。optimistic 仅对 MHA/GQA/MQA 额外按 TP 切分。
                    手动 KV bytes/token override 存在时优先使用该值。
                  </div>
                </CardContent>
              )}
            </Card>

            <Card>
              <CardHeader>
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <CardTitle>Max Context Mode</CardTitle>
                    <CardDescription>Max Context assumes one active sequence per DP replica.</CardDescription>
                  </div>
                  <Badge>single request</Badge>
                </div>
              </CardHeader>
              <CardContent>
                <div className="overflow-x-auto">
                  <table className="w-full min-w-[760px] border-collapse text-sm">
                    <thead>
                      <tr className="border-b border-border text-left text-xs text-muted-foreground">
                        <th className="py-2 pr-3 font-medium">Strategy</th>
                        <th className="py-2 pr-3 font-medium">Fit Status</th>
                        <th className="py-2 pr-3 font-medium">Weight / Device</th>
                        <th className="py-2 pr-3 font-medium">Available KV Memory / Device</th>
                        <th className="py-2 pr-3 font-medium">KV Bytes / Token / Device</th>
                        <th className="py-2 pr-3 font-medium">Max Context</th>
                      </tr>
                    </thead>
                    <tbody>
                      {results.map((row) => (
                        <tr key={row.id} className="border-b border-border/70 align-top">
                          <td className="py-3 pr-3 font-medium">{row.strategyLabel}</td>
                          <td className="py-3 pr-3">
                            <Badge className={statusTone(row.fitStatus)}>
                              {fitStatusLabel[row.fitStatus]}
                            </Badge>
                            {row.mlaApproximation && <div className="mt-1 text-xs text-amber-700">approximate MLA KV</div>}
                            {row.usedKvOverride && <div className="mt-1 text-xs text-muted-foreground">KV override</div>}
                          </td>
                          <td className="py-3 pr-3">{formatNumber(row.weightMemoryPerDeviceGB, 1)} GB</td>
                          <td className="py-3 pr-3">{formatNumber(row.availableKvMemoryPerDeviceGB, 1)} GB</td>
                          <td className="py-3 pr-3">{formatMaybe(row.kvBytesPerTokenPerDevice, 0)}</td>
                          <td className="py-3 pr-3">{formatMaybe(row.maxContextTokensSingleRequest, 0)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </CardContent>
            </Card>

            <Card>
              <CardHeader>
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <CardTitle>Estimate Max Concurrency by Workload</CardTitle>
                    <CardDescription>
                      Workload capacity estimates max concurrency based on average or P95 total tokens per request.
                    </CardDescription>
                  </div>
                  <Button variant="outline" onClick={() => setWorkloadOpen((current) => !current)}>
                    {workloadOpen ? "收起" : "展开"}
                  </Button>
                </div>
              </CardHeader>
              {workloadOpen && (
                <CardContent className="grid gap-4">
                  <div className="grid gap-3 md:grid-cols-5">
                    <Field label="Token mode">
                      <Select
                        value={workloadTokens.mode}
                        onChange={(event) => setWorkloadToken("mode", event.target.value as "average" | "p95")}
                      >
                        <option value="average">average</option>
                        <option value="p95">p95</option>
                      </Select>
                    </Field>
                    <Field label="Avg input tokens">
                      <NumberInput
                        value={workloadTokens.avgInputTokens}
                        onChange={(value) => setWorkloadToken("avgInputTokens", value ?? 0)}
                      />
                    </Field>
                    <Field label="Avg output tokens">
                      <NumberInput
                        value={workloadTokens.avgOutputTokens}
                        onChange={(value) => setWorkloadToken("avgOutputTokens", value ?? 0)}
                      />
                    </Field>
                    <Field label="P95 input tokens">
                      <NumberInput
                        value={workloadTokens.p95InputTokens}
                        onChange={(value) => setWorkloadToken("p95InputTokens", value ?? 0)}
                      />
                    </Field>
                    <Field label="P95 output tokens">
                      <NumberInput
                        value={workloadTokens.p95OutputTokens}
                        onChange={(value) => setWorkloadToken("p95OutputTokens", value ?? 0)}
                      />
                    </Field>
                  </div>

                  <div className="overflow-x-auto">
                    <table className="w-full min-w-[760px] border-collapse text-sm">
                      <thead>
                        <tr className="border-b border-border text-left text-xs text-muted-foreground">
                          <th className="py-2 pr-3 font-medium">Strategy</th>
                          <th className="py-2 pr-3 font-medium">Tokens / Request</th>
                          <th className="py-2 pr-3 font-medium">Max Concurrency / Replica</th>
                          <th className="py-2 pr-3 font-medium">DP</th>
                          <th className="py-2 pr-3 font-medium">Max Total Concurrency</th>
                        </tr>
                      </thead>
                      <tbody>
                        {workloadCapacityResults.map((row) => (
                          <tr key={row.strategyId} className="border-b border-border/70">
                            <td className="py-3 pr-3 font-medium">{row.strategyLabel}</td>
                            <td className="py-3 pr-3">{formatNumber(row.tokensPerRequest, 0)}</td>
                            <td className="py-3 pr-3">{formatNumber(row.maxConcurrencyPerReplica, 0)}</td>
                            <td className="py-3 pr-3">{formatNumber(row.dp, 0)}</td>
                            <td className="py-3 pr-3">{formatNumber(row.maxTotalConcurrency, 0)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </CardContent>
              )}
            </Card>

            <Card>
              <CardHeader>
                <CardTitle>Formula</CardTitle>
              </CardHeader>
              <CardContent className="grid gap-1 text-xs leading-5 text-muted-foreground">
                <p>usable_memory_per_device = device_memory × memory_utilization - runtime_reserve</p>
                <p>weight_memory_total = total_params × bytes_per_weight × weight_overhead_factor</p>
                <p>weight_memory_per_device = weight_memory_total / (TP × PP)</p>
                <p>auto_activation_reserve = device_memory × activation_reserve_ratio</p>
                <p>MHA/GQA/MQA KV: kv_bytes_per_token_total = 2 × num_layers × num_kv_heads × head_dim × bytes_per_kv</p>
                <p>MLA KV: kv_bytes_per_token_total = num_layers × (kv_lora_rank + qk_rope_head_dim) × bytes_per_kv × mla_overhead_factor</p>
                <p>auto/conservative: kv_bytes_per_token_per_device = kv_bytes_per_token_total / PP</p>
                <p>optimistic for MHA/GQA/MQA: kv_bytes_per_token_per_device = kv_bytes_per_token_total / (PP × TP)</p>
                <p>MLA: kv_bytes_per_token_per_device = kv_bytes_per_token_total / PP</p>
                <p>available_kv_memory_per_device = usable_memory_per_device - weight_memory_per_device - activation_reserve</p>
                <p>max_context_single_request = available_kv_memory_bytes / kv_bytes_per_token_per_device</p>
                <p>workload tokens_per_request = input_tokens + output_tokens</p>
                <p>workload max_total_concurrency = floor(available_kv_memory_bytes / (tokens_per_request × kv_bytes_per_token_per_device)) × DP</p>
              </CardContent>
            </Card>

          </div>
        </section>
      </div>
    </main>
  );
}
