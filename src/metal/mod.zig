pub const c_abi = @import("c_abi.zig");
pub const device = @import("device.zig");
pub const buffer = @import("buffer.zig");
pub const pipeline = @import("pipeline.zig");
pub const profiler = @import("profiler.zig");
pub const photon_kernels = @import("photon_kernels.zig");

pub const Device = device.Device;
pub const DeviceInfo = device.DeviceInfo;
pub const MemoryAccounting = device.MemoryAccounting;

pub const StorageMode = buffer.StorageMode;
pub const Buffer = buffer.Buffer;

pub const Library = pipeline.Library;
pub const Pipeline = pipeline.Pipeline;
pub const CommandBuffer = pipeline.CommandBuffer;
pub const ComputeEncoder = pipeline.ComputeEncoder;
pub const BufferBinding = pipeline.BufferBinding;
pub const BytesBinding = pipeline.BytesBinding;

pub const Profiler = profiler.Profiler;
pub const TimingSample = profiler.TimingSample;
pub const ProfileSummary = profiler.ProfileSummary;

pub const BufferSlice = photon_kernels.BufferSlice;
pub const PhotonKernelLib = photon_kernels.PhotonKernelLib;
pub const TransformerLayerConfig = photon_kernels.TransformerLayerConfig;
pub const TransformerLayerBuffers = photon_kernels.TransformerLayerBuffers;
pub const TransformerScratchBuffers = photon_kernels.TransformerScratchBuffers;
pub const KvCacheBuffers = photon_kernels.KvCacheBuffers;

/// Precompiled Metal library bytes for `kernels/probe.metal`, built by `build.zig`.
pub const probe_metallib_bytes: []const u8 = @embedFile("probe_metallib");
/// Precompiled Metal library bytes for `kernels/photon_ops.metal`, built by `build.zig`.
pub const photon_ops_metallib_bytes: []const u8 = photon_kernels.photon_ops_metallib_bytes;
