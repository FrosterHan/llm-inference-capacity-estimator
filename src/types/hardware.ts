export type HardwareVendor = "NVIDIA" | "Huawei Ascend";
export type HardwareCategory =
  | "datacenter"
  | "datacenter-gpu"
  | "inference-gpu"
  | "consumer-gpu"
  | "ai-accelerator"
  | "roadmap";
export type HardwareSourceConfidence = "official" | "partner" | "public-report" | "user-provided" | "roadmap";

export interface HardwarePreset {
  id: string;
  vendor: HardwareVendor;
  name: string;
  category: HardwareCategory;
  defaultCardCount: number;
  defaultMemoryUtilization?: number;
  defaultRuntimeReserveGB?: number;
  memoryGB: number;
  memoryBandwidthGBs: number;
  bf16Tflops: number;
  fp8Tflops: number;
  fp16Tflops: number;
  bf16TflopsDense?: number;
  bf16TflopsSparse?: number;
  fp16TflopsDense?: number;
  fp16TflopsSparse?: number;
  fp8TflopsDense?: number;
  fp8TflopsSparse?: number;
  memoryType?: string;
  interconnect?: string;
  sourceConfidence: HardwareSourceConfidence;
  notes: string;
}
