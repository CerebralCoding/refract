pub const c_abi = @import("c_abi.zig");
pub const device = @import("device.zig");
pub const buffer = @import("buffer.zig");
pub const pipeline = @import("pipeline.zig");
pub const profiler = @import("profiler.zig");
pub const photon_kernels = @import("photon_kernels.zig");
pub const gdn_kernels = @import("gdn_kernels.zig");
pub const int8_kernels = @import("int8_kernels.zig");
pub const train_kernels = @import("train_kernels.zig");
pub const vision_kernels = @import("vision_kernels.zig");
pub const vision_weights = @import("vision_weights.zig");
pub const photon_weights = @import("photon_weights.zig");
pub const photon_runtime = @import("photon_runtime.zig");
pub const photon_router_p5 = @import("photon_router_p5.zig");
pub const photon_cache_policy_p5 = @import("photon_cache_policy_p5.zig");
pub const photon_router_p6 = @import("photon_router_p6.zig");
pub const photon_cache_p6 = @import("photon_cache_p6.zig");
pub const memory_telemetry = @import("memory_telemetry.zig");

pub const Device = device.Device;
pub const DeviceInfo = device.DeviceInfo;
pub const MemoryAccounting = device.MemoryAccounting;

pub const ThermalState = memory_telemetry.ThermalState;
pub const OsLifetimePeakSource = memory_telemetry.OsLifetimePeakSource;
pub const PeakBoundKind = memory_telemetry.PeakBoundKind;
pub const PhasePoint = memory_telemetry.PhasePoint;
pub const OsMemorySample = memory_telemetry.OsMemorySample;
pub const MetalMemorySample = memory_telemetry.MetalMemorySample;
pub const GpuBytePair = memory_telemetry.GpuBytePair;
pub const HostAllocatorBreakdown = memory_telemetry.HostAllocatorBreakdown;
pub const HandleDeduper = memory_telemetry.HandleDeduper;
pub const SubsystemBreakdown = memory_telemetry.SubsystemBreakdown;
pub const PhaseRecord = memory_telemetry.PhaseRecord;
pub const HighWaterMonitor = memory_telemetry.HighWaterMonitor;
pub const MemorySummary = memory_telemetry.MemorySummary;
pub const MemoryPhaseHook = memory_telemetry.MemoryPhaseHook;
pub const MemoryTelemetryRecorder = memory_telemetry.MemoryTelemetryRecorder;
pub const capturePhotonBreakdown = memory_telemetry.capturePhotonBreakdown;

pub const StorageMode = buffer.StorageMode;
pub const Buffer = buffer.Buffer;

pub const Library = pipeline.Library;
pub const Pipeline = pipeline.Pipeline;
pub const CommandQueue = pipeline.CommandQueue;
pub const CommandBuffer = pipeline.CommandBuffer;
pub const ComputeEncoder = pipeline.ComputeEncoder;
pub const BlitEncoder = pipeline.BlitEncoder;
pub const BufferBinding = pipeline.BufferBinding;
pub const BytesBinding = pipeline.BytesBinding;

pub const Profiler = profiler.Profiler;
pub const TimingSample = profiler.TimingSample;
pub const ProfileSummary = profiler.ProfileSummary;

pub const BufferSlice = photon_kernels.BufferSlice;
pub const PhotonKernelLib = photon_kernels.PhotonKernelLib;
pub const GdnKernelLib = gdn_kernels.GdnKernelLib;
pub const TrainKernelLib = train_kernels.TrainKernelLib;
pub const VisionKernelLib = vision_kernels.VisionKernelLib;
pub const VisionMetalError = vision_weights.VisionMetalError;
pub const MetalVisionReleaseReport = vision_weights.MetalVisionReleaseReport;
pub const MetalVisionWeights = vision_weights.MetalVisionWeights;
pub const VisionEncodeStats = vision_weights.VisionEncodeStats;
pub const encodeTileMetal = vision_weights.encodeTileMetal;
pub const encodeTilesMetal = vision_weights.encodeTilesMetal;
pub const TransformerLayerConfig = photon_kernels.TransformerLayerConfig;
pub const TransformerLayerBuffers = photon_kernels.TransformerLayerBuffers;
pub const SplitKScratchBuffers = photon_kernels.SplitKScratchBuffers;
pub const SPLITK_MIN_KV_LEN = photon_kernels.SPLITK_MIN_KV_LEN;
pub const SPLITK_MAX_SPLITS = photon_kernels.SPLITK_MAX_SPLITS;
pub const TransformerScratchBuffers = photon_kernels.TransformerScratchBuffers;
pub const KvCacheBuffers = photon_kernels.KvCacheBuffers;
pub const KvPrecision = photon_kernels.KvPrecision;

pub const UploadOptions = photon_weights.UploadOptions;
pub const MetalWeightsReleaseReport = photon_weights.MetalWeightsReleaseReport;
pub const MetalChunkerSlices = photon_weights.MetalChunkerSlices;
pub const MetalConverterSlices = photon_weights.MetalConverterSlices;
pub const MetalStackSlices = photon_weights.MetalStackSlices;
pub const MetalPhotonWeights = photon_weights.MetalPhotonWeights;

pub const RuntimeError = photon_runtime.RuntimeError;
pub const MetalKvCache = photon_runtime.MetalKvCache;
pub const MetalGpuStats = photon_runtime.MetalGpuStats;
pub const MetalMemoryReport = photon_runtime.MetalMemoryReport;
pub const MetalSessionReleaseReport = photon_runtime.MetalSessionReleaseReport;
pub const MetalFullReleaseReport = photon_runtime.MetalFullReleaseReport;
pub const MetalDualReleaseReport = photon_runtime.MetalDualReleaseReport;
pub const MetalPrefixLevelSnapshot = photon_runtime.MetalPrefixLevelSnapshot;
pub const MetalPrefixSnapshot = photon_runtime.MetalPrefixSnapshot;
pub const MetalSession = photon_runtime.MetalSession;
pub const MetalBatchedRecGenExecutor = photon_runtime.MetalBatchedRecGenExecutor;
pub const PreparedDecodeStep = photon_runtime.MetalSession.PreparedDecodeStep;
pub const ChunkedPrefillState = photon_runtime.MetalSession.ChunkedPrefillState;
pub const MetalLevelTrace = photon_runtime.MetalLevelTrace;
pub const MetalForwardTrace = photon_runtime.MetalForwardTrace;
pub const MetalForwardOptions = photon_runtime.MetalForwardOptions;
pub const forwardTraceMetal = photon_runtime.forwardTraceMetal;
pub const forwardTraceMetalWithOptions = photon_runtime.forwardTraceMetalWithOptions;

/// Precompiled Metal library bytes for `kernels/probe.metal`, built by `build.zig`.
pub const probe_metallib_bytes: []const u8 = @embedFile("probe_metallib");
/// Precompiled Metal library bytes for `kernels/photon_ops.metal`, built by `build.zig`.
pub const photon_ops_metallib_bytes: []const u8 = photon_kernels.photon_ops_metallib_bytes;
/// Precompiled Metal library bytes for `kernels/vision_ops.metal`, built by `build.zig`.
pub const vision_ops_metallib_bytes: []const u8 = vision_kernels.vision_ops_metallib_bytes;
/// Precompiled Metal library bytes for `kernels/qwen38_gdn.metal`, built by `build.zig`.
pub const qwen38_gdn_metallib_bytes: []const u8 = gdn_kernels.qwen38_gdn_metallib_bytes;
