"use client";

import Link from "next/link";
import { useMemo, useState } from "react";
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis
} from "recharts";
import { AlertTriangle, Download, MoveRight, RotateCcw, Server } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Select } from "@/components/ui/select";
import { MetricCard } from "@/components/planner/metric-card";
import { calculateCapacity } from "@/lib/calculator";
import { formatNumber } from "@/lib/utils";
import type { EstimationTier, ModelArchitecture, NumericDtype, PlannerInput } from "@/lib/types";
import { hardwarePresetById, hardwarePresets } from "@/src/data/hardwarePresets";
import { modelPresetById, modelPresets } from "@/src/data/modelPresets";
import { quantizedVariantById, quantizedVariants } from "@/src/data/quantizedVariants";
import {
  resolveModelConfig,
  type ModelConfigResolveStatus,
  type ModelConfigSource
} from "@/src/lib/modelConfigResolver";
import type { BaseModelPreset, QuantizedModelVariant } from "@/src/types/model";
import type { HardwarePreset } from "@/src/types/hardware";
import defaults from "@/data/defaults.json";

const tierLabels: Record<EstimationTier, string> = {
  theoretical: "Theoretical",
  optimistic: "Optimistic",
  conservative: "Conservative"
};

const tierColors: Record<EstimationTier, string> = {
  theoretical: "#0891b2",
  optimistic: "#f59e0b",
  conservative: "#64748b"
};

function modelFromPreset(base: BaseModelPreset, variant?: QuantizedModelVariant): PlannerInput["model"] {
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

function hardwareFromPreset(preset: HardwarePreset): PlannerInput["hardware"] {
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

function asPlannerInput(): PlannerInput {
  const fallbackBase = modelPresetById.get("qwen3-8b");
  const fallbackHardware = hardwarePresetById.get("nvidia-h100-sxm-80gb");
  return {
    ...(defaults as PlannerInput),
    hardware: fallbackHardware ? hardwareFromPreset(fallbackHardware) : (defaults as PlannerInput).hardware,
    model: fallbackBase ? modelFromPreset(fallbackBase) : (defaults as PlannerInput).model
  };
}

function Field({
  label,
  children
}: {
  label: string;
  children: React.ReactNode;
}) {
  return (
    <div className="grid gap-1.5">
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
  placeholder
}: {
  value: number | null;
  onChange: (value: number | null) => void;
  min?: number;
  step?: number;
  placeholder?: string;
}) {
  return (
    <Input
      type="number"
      min={min}
      step={step}
      value={value ?? ""}
      placeholder={placeholder}
      onChange={(event) => onChange(event.target.value === "" ? null : Number(event.target.value))}
    />
  );
}

function formatMaybe(value: number | null, digits = 1, suffix = "") {
  return value === null ? "需要补充结构参数" : `${formatNumber(value, digits)}${suffix}`;
}

export default function Home() {
  const [input, setInput] = useState<PlannerInput>(asPlannerInput());
  const [configSource, setConfigSource] = useState<ModelConfigSource>("local-preset");
  const [repoId, setRepoId] = useState("");
  const [resolveStatus, setResolveStatus] = useState<ModelConfigResolveStatus | "idle" | "resolving">("idle");
  const [resolveMessage, setResolveMessage] = useState("尚未解析 config。");
  const results = useMemo(() => calculateCapacity(input), [input]);
  const optimistic = results.tiers.optimistic;
  const selectedHardware = input.hardware.selectedHardwarePresetId
    ? hardwarePresetById.get(input.hardware.selectedHardwarePresetId)
    : undefined;
  const selectedBase = input.model.selectedBaseModelId ? modelPresetById.get(input.model.selectedBaseModelId) : undefined;
  const selectedVariant = input.model.selectedVariantId
    ? quantizedVariantById.get(input.model.selectedVariantId)
    : undefined;

  const setHardware = <K extends keyof PlannerInput["hardware"]>(key: K, value: PlannerInput["hardware"][K]) =>
    setInput((current) => ({ ...current, hardware: { ...current.hardware, [key]: value } }));
  const setModel = <K extends keyof PlannerInput["model"]>(key: K, value: PlannerInput["model"][K]) =>
    setInput((current) => ({ ...current, model: { ...current.model, [key]: value } }));
  const setWorkload = <K extends keyof PlannerInput["workload"]>(key: K, value: PlannerInput["workload"][K]) =>
    setInput((current) => ({ ...current, workload: { ...current.workload, [key]: value } }));
  const setParallel = <K extends keyof PlannerInput["parallel"]>(key: K, value: PlannerInput["parallel"][K]) =>
    setInput((current) => ({ ...current, parallel: { ...current.parallel, [key]: value } }));

  const applyHardwarePreset = (presetId: string) => {
    if (!presetId) {
      setInput((current) => ({
        ...current,
        hardware: {
          ...current.hardware,
          selectedHardwarePresetId: undefined,
          sourceConfidence: "user-provided",
          notes: ""
        }
      }));
      return;
    }
    const preset = hardwarePresetById.get(presetId);
    if (!preset) {
      return;
    }
    setInput((current) => ({
      ...current,
      hardware: hardwareFromPreset(preset)
    }));
  };

  const applyBaseModel = (baseId: string) => {
    if (!baseId) {
      setInput((current) => ({
        ...current,
        model: {
          ...current.model,
          selectedBaseModelId: undefined,
          selectedVariantId: undefined,
          presetConfidence: undefined
        }
      }));
      return;
    }
    const base = modelPresetById.get(baseId);
    if (!base) {
      return;
    }
    setInput((current) => ({
      ...current,
      model: modelFromPreset(base)
    }));
    setResolveStatus(base.confidence === "partial" ? "partial" : "auto-resolved");
    setResolveMessage("已从本地 preset 填充。");
  };

  const applyQuantizedVariant = (variantId: string) => {
    if (!variantId) {
      if (selectedBase) {
        setInput((current) => ({
          ...current,
          model: modelFromPreset(selectedBase)
        }));
      } else {
        setModel("selectedVariantId", undefined);
      }
      return;
    }
    const variant = quantizedVariantById.get(variantId);
    const base = variant ? modelPresetById.get(variant.baseModelId) : undefined;
    if (!variant || !base) {
      return;
    }
    setInput((current) => ({
      ...current,
      model: modelFromPreset(base, variant)
    }));
    setResolveStatus(base.confidence === "partial" || variant.confidence === "partial" ? "partial" : "auto-resolved");
    setResolveMessage("已从本地量化变体继承基础模型结构。");
  };

  const resolveConfig = async () => {
    setResolveStatus("resolving");
    const result = await resolveModelConfig({
      source: configSource,
      repoId,
      baseModelId: input.model.selectedBaseModelId,
      variantId: input.model.selectedVariantId,
      currentModel: input.model
    });
    setInput((current) => ({
      ...current,
      model: result.model
    }));
    setResolveStatus(result.status);
    setResolveMessage(result.message);
  };

  return (
    <main className="min-h-screen px-4 py-5 md:px-8">
      <div className="mx-auto flex max-w-[1500px] flex-col gap-5">
        <section className="flex flex-col gap-4 border-b border-border pb-5 lg:flex-row lg:items-end lg:justify-between">
          <div className="max-w-4xl">
            <div className="mb-3 flex items-center gap-2">
              <span className="inline-flex h-9 w-9 items-center justify-center rounded-md bg-primary text-primary-foreground">
                <Server className="h-5 w-5" />
              </span>
              <Badge>Local MVP</Badge>
              {selectedVariant && <Badge>{selectedVariant.quantizationMethod}</Badge>}
            </div>
            <h1 className="text-3xl font-semibold tracking-normal md:text-4xl">LLM Inference Capacity Planner</h1>
            <p className="mt-3 max-w-3xl text-sm leading-6 text-muted-foreground">
              根据模型、硬件、workload 和并行策略估算推理容量、显存占用、理论吞吐和瓶颈。预设模型可自动填充，所有字段仍可手动修改。
            </p>
          </div>
          <div className="flex flex-wrap gap-2">
            <Link
              href="/model-fit"
              className="inline-flex h-9 items-center justify-center gap-2 rounded-md bg-primary px-3 text-sm font-medium text-primary-foreground shadow-sm transition hover:bg-primary/90 focus:outline-none focus:ring-2 focus:ring-ring/25"
            >
              Model Fit & Max Context
              <MoveRight className="h-4 w-4" />
            </Link>
            <Button variant="outline" onClick={() => setInput(asPlannerInput())}>
              <RotateCcw className="h-4 w-4" />
              Reset
            </Button>
          </div>
        </section>

        <section className="grid gap-4 lg:grid-cols-[420px_1fr]">
          <div className="flex flex-col gap-4">
            <Card>
              <CardHeader>
                <CardTitle>硬件配置</CardTitle>
                <CardDescription>选择 NVIDIA / Huawei Ascend 预设或手动填写</CardDescription>
              </CardHeader>
              <CardContent className="grid gap-3 md:grid-cols-2 lg:grid-cols-1 xl:grid-cols-2">
                <Field label="Hardware preset">
                  <Select
                    value={input.hardware.selectedHardwarePresetId ?? ""}
                    onChange={(event) => applyHardwarePreset(event.target.value)}
                  >
                    <option value="">手动填写</option>
                    {hardwarePresets.map((preset) => (
                      <option value={preset.id} key={preset.id}>
                        {preset.name}
                      </option>
                    ))}
                  </Select>
                </Field>
                <Field label="GPU/NPU 名称">
                  <Input value={input.hardware.name} onChange={(event) => setHardware("name", event.target.value)} />
                </Field>
                {input.hardware.sourceConfidence && input.hardware.sourceConfidence !== "official" && (
                  <div className="flex gap-2 rounded-md border border-amber-200 bg-amber-50 p-3 text-sm text-amber-900 md:col-span-2 lg:col-span-1 xl:col-span-2">
                    <AlertTriangle className="mt-0.5 h-4 w-4 flex-none" />
                    <span>
                      {input.hardware.sourceConfidence === "public-report"
                        ? "该硬件参数来自公开资料，可能与不同厂商服务器版本存在差异。"
                        : "该硬件参数来自公开报道、伙伴资料、路线图或用户提供，可能与实际设备版本存在差异。"}
                    </span>
                  </div>
                )}
                {input.hardware.sourceConfidence === "roadmap" && (
                  <div className="flex gap-2 rounded-md border border-red-200 bg-red-50 p-3 text-sm text-red-900 md:col-span-2 lg:col-span-1 xl:col-span-2">
                    <AlertTriangle className="mt-0.5 h-4 w-4 flex-none" />
                    <span>规划中硬件，仅用于前瞻估算，不应用于正式 sizing。</span>
                  </div>
                )}
                <Field label="卡数">
                  <NumberInput value={input.hardware.acceleratorCount} onChange={(value) => setHardware("acceleratorCount", value ?? 1)} />
                </Field>
                <Field label="显存 GB/卡">
                  <NumberInput value={input.hardware.memoryGb} onChange={(value) => setHardware("memoryGb", value ?? 0)} />
                </Field>
                <Field label="内存带宽 GB/s">
                  <NumberInput value={input.hardware.memoryBandwidthGbps} onChange={(value) => setHardware("memoryBandwidthGbps", value ?? 0)} />
                </Field>
                <Field label="BF16 TFLOPS/卡">
                  <NumberInput value={input.hardware.peakTflopsBf16} onChange={(value) => setHardware("peakTflopsBf16", value ?? 0)} />
                </Field>
                <Field label="FP16 TFLOPS/卡">
                  <NumberInput value={input.hardware.peakTflopsFp16} onChange={(value) => setHardware("peakTflopsFp16", value ?? 0)} />
                </Field>
                <Field label="FP8 TFLOPS/卡">
                  <NumberInput value={input.hardware.peakTflopsFp8} onChange={(value) => setHardware("peakTflopsFp8", value ?? 0)} />
                </Field>
                <Field label="Memory type">
                  <Input
                    value={input.hardware.memoryType ?? ""}
                    onChange={(event) => setHardware("memoryType", event.target.value)}
                  />
                </Field>
                <Field label="Interconnect">
                  <Input
                    value={input.hardware.interconnect ?? ""}
                    onChange={(event) => setHardware("interconnect", event.target.value)}
                  />
                </Field>
                {selectedHardware?.notes && (
                  <div className="rounded-md border border-border bg-muted/40 p-3 text-xs leading-5 text-muted-foreground md:col-span-2 lg:col-span-1 xl:col-span-2">
                    {selectedHardware.notes}
                  </div>
                )}
              </CardContent>
            </Card>

            <Card>
              <CardHeader>
                <CardTitle>模型配置</CardTitle>
                <CardDescription>选择预设或手动填写模型参数</CardDescription>
              </CardHeader>
              <CardContent className="grid gap-3 md:grid-cols-2 lg:grid-cols-1 xl:grid-cols-2">
                <Field label="Base model preset">
                  <Select value={input.model.selectedBaseModelId ?? ""} onChange={(event) => applyBaseModel(event.target.value)}>
                    <option value="">手动填写</option>
                    {modelPresets.map((preset) => (
                      <option value={preset.id} key={preset.id}>
                        {preset.displayName}
                      </option>
                    ))}
                  </Select>
                </Field>
                <Field label="Quantized variant">
                  <Select value={input.model.selectedVariantId ?? ""} onChange={(event) => applyQuantizedVariant(event.target.value)}>
                    <option value="">不使用量化变体</option>
                    {quantizedVariants.map((variant) => (
                      <option value={variant.id} key={variant.id}>
                        {variant.displayName}
                      </option>
                    ))}
                  </Select>
                </Field>
                <Field label="Config source">
                  <Select value={configSource} onChange={(event) => setConfigSource(event.target.value as ModelConfigSource)}>
                    <option value="local-preset">Local preset</option>
                    <option value="hugging-face">Hugging Face repo id</option>
                    <option value="modelscope">ModelScope repo id</option>
                  </Select>
                </Field>
                <Field label="Repo id">
                  <Input
                    value={repoId}
                    onChange={(event) => setRepoId(event.target.value)}
                    placeholder="Qwen/Qwen3-8B or Eco-Tech/Qwen3-8B-w8a8s-310"
                  />
                </Field>
                <div className="flex flex-wrap items-center gap-2 md:col-span-2 lg:col-span-1 xl:col-span-2">
                  <Button onClick={resolveConfig} disabled={resolveStatus === "resolving"}>
                    <Download className="h-4 w-4" />
                    从 config 自动填充
                  </Button>
                  <Badge
                    className={
                      resolveStatus === "auto-resolved"
                        ? "border-emerald-200 bg-emerald-50 text-emerald-700"
                        : resolveStatus === "manual-required"
                          ? "border-red-200 bg-red-50 text-red-700"
                          : resolveStatus === "partial"
                            ? "border-amber-200 bg-amber-50 text-amber-700"
                            : ""
                    }
                  >
                    {resolveStatus === "resolving" ? "resolving" : resolveStatus}
                  </Badge>
                  <span className="text-xs leading-5 text-muted-foreground">{resolveMessage}</span>
                </div>

                {input.model.presetConfidence === "partial" && (
                  <div className="flex gap-2 rounded-md border border-amber-200 bg-amber-50 p-3 text-sm text-amber-900 md:col-span-2 lg:col-span-1 xl:col-span-2">
                    <AlertTriangle className="mt-0.5 h-4 w-4 flex-none" />
                    <span>部分结构参数未验证，估算结果仅供粗略参考。</span>
                  </div>
                )}
                {!results.kvCachePrecise && (
                  <div className="flex gap-2 rounded-md border border-border bg-muted p-3 text-sm text-muted-foreground md:col-span-2 lg:col-span-1 xl:col-span-2">
                    <AlertTriangle className="mt-0.5 h-4 w-4 flex-none" />
                    <span>
                      {input.model.architecture === "mla-moe"
                        ? "MLA 模型 KV cache 估算需要专门公式，当前结果为近似估算。"
                        : "需要补充结构参数：numLayers、numKVHeads、headDim，才能启用 KV cache 精确估算。"}
                    </span>
                  </div>
                )}

                <Field label="架构">
                  <Select value={input.model.architecture} onChange={(event) => setModel("architecture", event.target.value as ModelArchitecture)}>
                    <option value="dense">Dense</option>
                    <option value="moe">MoE</option>
                    <option value="mla-moe">MLA MoE</option>
                  </Select>
                </Field>
                <Field label="总参数量 B">
                  <NumberInput value={input.model.totalParamsB} onChange={(value) => setModel("totalParamsB", value ?? 0)} step={0.1} />
                </Field>
                <Field label="Active 参数量 B">
                  <NumberInput value={input.model.activeParamsB} onChange={(value) => setModel("activeParamsB", value ?? 0)} step={0.1} />
                </Field>
                <Field label="numLayers">
                  <NumberInput value={input.model.layers} onChange={(value) => setModel("layers", value)} placeholder="required for KV" />
                </Field>
                <Field label="Hidden size">
                  <NumberInput value={input.model.hiddenSize} onChange={(value) => setModel("hiddenSize", value)} />
                </Field>
                <Field label="Attention heads">
                  <NumberInput value={input.model.attentionHeads} onChange={(value) => setModel("attentionHeads", value)} />
                </Field>
                <Field label="numKVHeads">
                  <NumberInput value={input.model.kvHeads} onChange={(value) => setModel("kvHeads", value)} placeholder="required for KV" />
                </Field>
                <Field label="headDim">
                  <NumberInput value={input.model.headDim} onChange={(value) => setModel("headDim", value)} placeholder="required for KV" />
                </Field>
                <Field label="Max context length">
                  <NumberInput value={input.model.maxContextLength ?? null} onChange={(value) => setModel("maxContextLength", value)} />
                </Field>
                <Field label="Weight dtype">
                  <Select value={input.model.weightDtype} onChange={(event) => setModel("weightDtype", event.target.value as NumericDtype)}>
                    {["bf16", "fp16", "fp8", "int8", "int4", "fp32"].map((dtype) => (
                      <option value={dtype} key={dtype}>
                        {dtype.toUpperCase()}
                      </option>
                    ))}
                  </Select>
                </Field>
                <Field label="KV cache dtype">
                  <Select value={input.model.kvCacheDtype} onChange={(event) => setModel("kvCacheDtype", event.target.value as NumericDtype)}>
                    {["fp16", "bf16", "fp8", "int8"].map((dtype) => (
                      <option value={dtype} key={dtype}>
                        {dtype.toUpperCase()}
                      </option>
                    ))}
                  </Select>
                </Field>
                <Field label="Quantization method">
                  <Input
                    value={input.model.quantizationMethod ?? ""}
                    onChange={(event) => setModel("quantizationMethod", event.target.value)}
                    placeholder="manual / W8A8 / W4A8"
                  />
                </Field>
                <Field label="Source repo">
                  <Input value={input.model.sourceRepo ?? ""} onChange={(event) => setModel("sourceRepo", event.target.value)} />
                </Field>
                <Field label="Target hardware">
                  <Input value={input.model.targetHardware ?? ""} onChange={(event) => setModel("targetHardware", event.target.value)} />
                </Field>
                <Field label="Target framework">
                  <Input value={input.model.targetFramework ?? ""} onChange={(event) => setModel("targetFramework", event.target.value)} />
                </Field>
              </CardContent>
            </Card>

            <Card>
              <CardHeader>
                <CardTitle>Workload 与并行</CardTitle>
                <CardDescription>目标 SLA 和部署策略</CardDescription>
              </CardHeader>
              <CardContent className="grid gap-3 md:grid-cols-2 lg:grid-cols-1 xl:grid-cols-2">
                <Field label="平均输入 tokens">
                  <NumberInput value={input.workload.avgInputTokens} onChange={(value) => setWorkload("avgInputTokens", value ?? 0)} />
                </Field>
                <Field label="平均输出 tokens">
                  <NumberInput value={input.workload.avgOutputTokens} onChange={(value) => setWorkload("avgOutputTokens", value ?? 0)} />
                </Field>
                <Field label="P95 输入 tokens">
                  <NumberInput value={input.workload.p95InputTokens} onChange={(value) => setWorkload("p95InputTokens", value ?? 0)} />
                </Field>
                <Field label="P95 输出 tokens">
                  <NumberInput value={input.workload.p95OutputTokens} onChange={(value) => setWorkload("p95OutputTokens", value ?? 0)} />
                </Field>
                <Field label="目标并发">
                  <NumberInput value={input.workload.targetConcurrency} onChange={(value) => setWorkload("targetConcurrency", value ?? 0)} />
                </Field>
                <Field label="目标 TTFT ms">
                  <NumberInput value={input.workload.targetTtftMs} onChange={(value) => setWorkload("targetTtftMs", value ?? 0)} />
                </Field>
                <Field label="目标 TPOT ms">
                  <NumberInput value={input.workload.targetTpotMs} onChange={(value) => setWorkload("targetTpotMs", value ?? 0)} />
                </Field>
                <Field label="TP">
                  <NumberInput value={input.parallel.tp} onChange={(value) => setParallel("tp", value ?? 1)} />
                </Field>
                <Field label="DP">
                  <NumberInput value={input.parallel.dp} onChange={(value) => setParallel("dp", value ?? 1)} />
                </Field>
                <Field label="PP">
                  <NumberInput value={input.parallel.pp} onChange={(value) => setParallel("pp", value ?? 1)} />
                </Field>
                <Field label="EP">
                  <NumberInput value={input.parallel.ep} onChange={(value) => setParallel("ep", value ?? 1)} />
                </Field>
                <label className="flex h-9 items-center gap-2 self-end rounded-md border border-border bg-white px-3 text-sm shadow-sm">
                  <input
                    type="checkbox"
                    checked={input.parallel.pdSeparated}
                    onChange={(event) => setParallel("pdSeparated", event.target.checked)}
                  />
                  PD 分离
                </label>
              </CardContent>
            </Card>
          </div>

          <div className="flex flex-col gap-4">
            <section className="grid gap-4 md:grid-cols-2 xl:grid-cols-4">
              <MetricCard
                label="最大并发"
                value={formatMaybe(optimistic.maxConcurrency, 0)}
                hint={
                  results.kvCachePrecise
                    ? `目标 ${formatNumber(input.workload.targetConcurrency, 0)}，KV headroom ${formatMaybe(optimistic.memoryHeadroomGb, 1, " GB/GPU")}`
                    : "KV cache 精确估算未启用"
                }
                tone={
                  optimistic.maxConcurrency !== null && optimistic.maxConcurrency >= input.workload.targetConcurrency
                    ? "good"
                    : "warn"
                }
              />
              <MetricCard
                label="Weight 显存"
                value={`${formatNumber(optimistic.weightMemoryGbPerGpu, 1)} GB`}
                hint="按 TP/PP/EP 切分后的单卡权重"
              />
              <MetricCard
                label="P95 TTFT"
                value={`${formatNumber(optimistic.prefillTimeMsP95, 0)} ms`}
                hint={`${optimistic.prefillBound}，目标 ${formatNumber(input.workload.targetTtftMs, 0)} ms`}
                tone={optimistic.ttftMeetsTarget ? "good" : "warn"}
              />
              <MetricCard
                label="TPOT"
                value={`${formatNumber(optimistic.tpotMs, 1)} ms`}
                hint={`${optimistic.decodeBound}，目标 ${formatNumber(input.workload.targetTpotMs, 0)} ms`}
                tone={optimistic.tpotMeetsTarget ? "good" : "warn"}
              />
            </section>

            <Card>
              <CardHeader>
                <CardTitle>三档估算结果</CardTitle>
                <CardDescription>容量、吞吐和延迟均按同一公式使用不同效率假设计算</CardDescription>
              </CardHeader>
              <CardContent>
                <div className="overflow-x-auto">
                  <table className="w-full min-w-[900px] border-collapse text-sm">
                    <thead>
                      <tr className="border-b border-border text-left text-xs text-muted-foreground">
                        <th className="py-2 pr-3 font-medium">档位</th>
                        <th className="py-2 pr-3 font-medium">Weight GB/GPU</th>
                        <th className="py-2 pr-3 font-medium">KV GB/GPU</th>
                        <th className="py-2 pr-3 font-medium">最大并发</th>
                        <th className="py-2 pr-3 font-medium">Prefill tok/s</th>
                        <th className="py-2 pr-3 font-medium">Decode tok/s</th>
                        <th className="py-2 pr-3 font-medium">P95 TTFT</th>
                        <th className="py-2 pr-3 font-medium">P95 Decode</th>
                        <th className="py-2 pr-3 font-medium">瓶颈</th>
                      </tr>
                    </thead>
                    <tbody>
                      {(Object.keys(tierLabels) as EstimationTier[]).map((tier) => {
                        const row = results.tiers[tier];
                        return (
                          <tr key={tier} className="border-b border-border/70">
                            <td className="py-3 pr-3 font-medium">{tierLabels[tier]}</td>
                            <td className="py-3 pr-3">{formatNumber(row.weightMemoryGbPerGpu, 1)}</td>
                            <td className="py-3 pr-3">{formatMaybe(row.kvCacheMemoryGbAtTargetPerGpu, 1)}</td>
                            <td className="py-3 pr-3">{formatMaybe(row.maxConcurrency, 0)}</td>
                            <td className="py-3 pr-3">{formatNumber(row.prefillTokensPerSecond, 0)}</td>
                            <td className="py-3 pr-3">{formatNumber(row.decodeTokensPerSecond, 0)}</td>
                            <td className="py-3 pr-3">{formatNumber(row.prefillTimeMsP95, 0)} ms</td>
                            <td className="py-3 pr-3">{formatNumber(row.decodeTimeMsP95, 0)} ms</td>
                            <td className="py-3 pr-3">{row.decodeBound}</td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              </CardContent>
            </Card>

            {results.warnings.length > 0 && (
              <Card className="border-amber-200 bg-amber-50">
                <CardHeader>
                  <CardTitle>估算提示</CardTitle>
                </CardHeader>
                <CardContent className="grid gap-2 text-sm text-amber-900">
                  {results.warnings.map((warning) => (
                    <p key={warning}>{warning}</p>
                  ))}
                </CardContent>
              </Card>
            )}

            <section className="grid gap-4 xl:grid-cols-2">
              <ChartCard title="并发 vs KV cache 显存" description="单卡 KV cache 占用，按平均输入输出长度计算">
                {results.charts.concurrencyKv.length > 0 ? (
                  <ResponsiveContainer width="100%" height={260}>
                    <AreaChart data={results.charts.concurrencyKv}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#d8dee6" />
                      <XAxis dataKey="name" />
                      <YAxis />
                      <Tooltip />
                      <Area type="monotone" dataKey="KV cache GB/GPU" stroke="#0891b2" fill="#bae6fd" />
                    </AreaChart>
                  </ResponsiveContainer>
                ) : (
                  <EmptyChartMessage />
                )}
              </ChartCard>

              <ChartCard title="输入长度 vs prefill time" description="P95 prefill time，单位 ms">
                <ResponsiveContainer width="100%" height={260}>
                  <LineChart data={results.charts.inputPrefill}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#d8dee6" />
                    <XAxis dataKey="name" />
                    <YAxis />
                    <Tooltip />
                    <Legend />
                    {(Object.keys(tierColors) as EstimationTier[]).map((tier) => (
                      <Line key={tier} type="monotone" dataKey={tier} stroke={tierColors[tier]} strokeWidth={2} dot={false} />
                    ))}
                  </LineChart>
                </ResponsiveContainer>
              </ChartCard>

              <ChartCard title="输出长度 vs decode time" description="P95 decode time，单位 ms">
                <ResponsiveContainer width="100%" height={260}>
                  <LineChart data={results.charts.outputDecode}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#d8dee6" />
                    <XAxis dataKey="name" />
                    <YAxis />
                    <Tooltip />
                    <Legend />
                    {(Object.keys(tierColors) as EstimationTier[]).map((tier) => (
                      <Line key={tier} type="monotone" dataKey={tier} stroke={tierColors[tier]} strokeWidth={2} dot={false} />
                    ))}
                  </LineChart>
                </ResponsiveContainer>
              </ChartCard>

              <ChartCard title="不同 TP/DP 配置对比" description="Optimistic 档：最大并发与 decode 吞吐">
                <ResponsiveContainer width="100%" height={260}>
                  <BarChart data={results.charts.parallelComparison}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#d8dee6" />
                    <XAxis dataKey="name" />
                    <YAxis />
                    <Tooltip />
                    <Legend />
                    <Bar dataKey="maxConcurrency" name="最大并发" fill="#0891b2" />
                    <Bar dataKey="decodeTokensPerSecond" name="decode tok/s" fill="#f59e0b" />
                  </BarChart>
                </ResponsiveContainer>
              </ChartCard>
            </section>
          </div>
        </section>
      </div>
    </main>
  );
}

function EmptyChartMessage() {
  return (
    <div className="flex h-[260px] items-center justify-center rounded-md border border-dashed border-border bg-muted/50 px-4 text-center text-sm text-muted-foreground">
      需要补充结构参数
    </div>
  );
}

function ChartCard({
  title,
  description,
  children
}: {
  title: string;
  description: string;
  children: React.ReactNode;
}) {
  return (
    <Card>
      <CardHeader>
        <CardTitle>{title}</CardTitle>
        <CardDescription>{description}</CardDescription>
      </CardHeader>
      <CardContent>{children}</CardContent>
    </Card>
  );
}
