#ifndef REFRACT_METAL_BRIDGE_H
#define REFRACT_METAL_BRIDGE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef void *RefractMetalDevice;
typedef void *RefractMetalQueue;
typedef void *RefractMetalBuffer;
typedef void *RefractMetalLibrary;
typedef void *RefractMetalPipeline;
typedef void *RefractMetalArchive;
typedef void *RefractMetalCapturingCompiler;
typedef void *RefractMetalCommandBuffer;
typedef void *RefractMetalComputeEncoder;
typedef void *RefractMetalBlitEncoder;

typedef enum RefractMetalStorageMode {
    REFRACT_METAL_STORAGE_SHARED = 0,
    REFRACT_METAL_STORAGE_PRIVATE = 1,
} RefractMetalStorageMode;

typedef enum RefractMetalResidencyTier {
    REFRACT_METAL_RESIDENCY_AUTO = 0,
    REFRACT_METAL_RESIDENCY_LONG_LIVED = 1,
    REFRACT_METAL_RESIDENCY_TRANSIENT = 2,
} RefractMetalResidencyTier;

typedef struct RefractMetalResidencyStats {
    uint64_t long_lived_alloc_count;
    uint64_t long_lived_allocated_bytes;
    uint64_t long_lived_commit_count;
    uint64_t transient_alloc_count;
    uint64_t transient_allocated_bytes;
    uint64_t transient_commit_count;
    uint64_t keepalive_renew_count;
    uint64_t wired_limit_bytes;
    uint64_t overflow_alloc_count;
    uint64_t overflow_allocated_bytes;
} RefractMetalResidencyStats;

typedef struct RefractMetalHostMemoryInfo {
    uint64_t total_ram_bytes;
    uint64_t available_ram_bytes;
    uint64_t os_reserve_bytes;
    uint64_t recommended_working_set_bytes;
    uint64_t default_wired_limit_bytes;
} RefractMetalHostMemoryInfo;

typedef struct RefractMetalFnConstantU32 {
    uint32_t index;
    uint32_t value;
} RefractMetalFnConstantU32;

typedef struct RefractMetalPipelineOptions {
    uint64_t required_tg_x;
    uint64_t required_tg_y;
    uint64_t required_tg_z;
    uint64_t max_total_threads_per_threadgroup;
    bool tg_size_multiple_of_simd;
    bool specialize_fn_constants;
    uint8_t _pad[6];
    RefractMetalArchive lookup_archive;
    const RefractMetalFnConstantU32 *fn_constants_u32;
    uint32_t fn_constant_u32_count;
    uint32_t _pad2;
} RefractMetalPipelineOptions;

typedef struct RefractMetalDeviceInfo {
    char name[256];
    uint64_t registry_id;
    uint64_t recommended_max_working_set_size;
    uint64_t max_buffer_length;
    uint64_t max_threadgroup_memory_length;
    uint64_t current_allocated_size;
    uint64_t max_threads_per_threadgroup_x;
    uint64_t max_threads_per_threadgroup_y;
    uint64_t max_threads_per_threadgroup_z;
    uint64_t timestamp_frequency_hz;
    uint32_t device_count;
    uint32_t highest_apple_family;
    bool has_unified_memory;
    bool supports_apple7;
    bool supports_apple8;
    bool supports_apple9;
    bool supports_apple10;
    bool supports_apple11;
    bool supports_metal3;
    bool supports_metal4;
    bool supports_mtl4_command_queue;
    bool supports_mtl4_compiler;
    bool supports_mtl4_tensor;
    bool supports_mtl4_tensor_attachments;
    bool supports_bfloat16;
} RefractMetalDeviceInfo;

typedef struct RefractMetalPipelineInfo {
    uint64_t max_total_threads_per_threadgroup;
    uint64_t thread_execution_width;
    uint64_t static_threadgroup_memory_length;
} RefractMetalPipelineInfo;

typedef struct RefractMetalBufferBinding {
    RefractMetalBuffer buffer;
    uint64_t gpu_address;
    uint64_t offset;
    uint32_t index;
    uint32_t _pad;
} RefractMetalBufferBinding;

typedef struct RefractMetalAddressBinding {
    uint64_t gpu_address;
    uint32_t index;
    uint32_t _pad;
} RefractMetalAddressBinding;

typedef struct RefractMetalBytesBinding {
    const void *data;
    uint64_t length;
    uint32_t index;
    uint32_t _pad;
} RefractMetalBytesBinding;

typedef struct RefractMetalCommandTiming {
    double kernel_start_s;
    double kernel_end_s;
    double gpu_start_s;
    double gpu_end_s;
    int32_t status;
    uint32_t _pad;
} RefractMetalCommandTiming;

/* Monotonic host clock in nanoseconds (CLOCK_UPTIME_RAW, same timebase as Metal GPU timestamps). */
uint64_t refract_metal_host_time_ns(void);

/* macOS OS build string (sysctl kern.osversion, e.g. "26C91") for binary archive cache keys. */
size_t refract_metal_os_build_version(char *buf, size_t buf_len);

/* Device discovery & capabilities */
RefractMetalDevice refract_metal_device_create_default(void);
void refract_metal_device_release(RefractMetalDevice device);
bool refract_metal_device_query_info(RefractMetalDevice device, RefractMetalDeviceInfo *out_info);
uint64_t refract_metal_device_current_allocated_size(RefractMetalDevice device);
bool refract_metal_device_query_residency_stats(
    RefractMetalDevice device,
    RefractMetalResidencyStats *out_stats
);
bool refract_metal_device_query_host_memory(
    RefractMetalDevice device,
    RefractMetalHostMemoryInfo *out_info
);
uint64_t refract_metal_device_get_wired_limit(RefractMetalDevice device);
uint64_t refract_metal_device_set_wired_limit(RefractMetalDevice device, uint64_t limit_bytes);
void refract_metal_device_flush_residency(RefractMetalDevice device);

/* Command queue */
RefractMetalQueue refract_metal_queue_create(RefractMetalDevice device);
void refract_metal_queue_release(RefractMetalQueue queue);

/* Buffers */
RefractMetalBuffer refract_metal_buffer_create(
    RefractMetalDevice device,
    uint64_t length,
    RefractMetalStorageMode storage_mode
);
RefractMetalBuffer refract_metal_buffer_create_with_tier(
    RefractMetalDevice device,
    uint64_t length,
    RefractMetalStorageMode storage_mode,
    RefractMetalResidencyTier tier
);
RefractMetalBuffer refract_metal_buffer_create_no_copy(
    RefractMetalDevice device,
    void *pointer,
    uint64_t length
);
void refract_metal_buffer_release(RefractMetalBuffer buffer);
void refract_metal_buffer_release_on_device(RefractMetalDevice device, RefractMetalBuffer buffer);
void *refract_metal_buffer_contents(RefractMetalBuffer buffer);
uint64_t refract_metal_buffer_length(RefractMetalBuffer buffer);
uint64_t refract_metal_buffer_allocated_size(RefractMetalBuffer buffer);
uint64_t refract_metal_buffer_gpu_address(RefractMetalBuffer buffer);

/* Libraries & compute pipelines */
RefractMetalLibrary refract_metal_library_create_from_data(
    RefractMetalDevice device,
    const void *bytes,
    size_t length,
    char *err_buf,
    size_t err_buf_len
);
RefractMetalLibrary refract_metal_library_create_from_file(
    RefractMetalDevice device,
    const char *path,
    char *err_buf,
    size_t err_buf_len
);
void refract_metal_library_release(RefractMetalLibrary library);

RefractMetalPipeline refract_metal_pipeline_create(
    RefractMetalDevice device,
    RefractMetalLibrary library,
    const char *function_name,
    char *err_buf,
    size_t err_buf_len
);
RefractMetalPipeline refract_metal_pipeline_create_with_options(
    RefractMetalDevice device,
    RefractMetalLibrary library,
    const char *function_name,
    const RefractMetalPipelineOptions *options,
    char *err_buf,
    size_t err_buf_len
);
void refract_metal_pipeline_release(RefractMetalPipeline pipeline);
bool refract_metal_pipeline_query_info(
    RefractMetalPipeline pipeline,
    RefractMetalPipelineInfo *out_info
);

/* Metal 4 binary archives & compiler capture */
RefractMetalArchive refract_metal_archive_load_from_file(
    RefractMetalDevice device,
    const char *path,
    char *err_buf,
    size_t err_buf_len
);
void refract_metal_archive_release(RefractMetalArchive archive);
bool refract_metal_device_enable_pipeline_archive_capture(
    RefractMetalDevice device,
    char *err_buf,
    size_t err_buf_len
);
bool refract_metal_device_save_pipeline_archive(
    RefractMetalDevice device,
    const char *path,
    char *err_buf,
    size_t err_buf_len
);
void refract_metal_device_set_lookup_archive(
    RefractMetalDevice device,
    RefractMetalArchive archive
);
bool refract_metal_device_has_explicit_archive_config(RefractMetalDevice device);

/* Per-batch capturing MTL4Compiler for atomic persistent MTL4Archive caching */
RefractMetalCapturingCompiler refract_metal_capturing_compiler_create(
    RefractMetalDevice device
);
void refract_metal_capturing_compiler_release(RefractMetalCapturingCompiler compiler);
RefractMetalPipeline refract_metal_capturing_compiler_create_pipeline(
    RefractMetalCapturingCompiler compiler,
    RefractMetalLibrary library,
    const char *function_name,
    const RefractMetalPipelineOptions *options,
    char *err_buf,
    size_t err_buf_len
);
bool refract_metal_capturing_compiler_save_archive_atomic(
    RefractMetalCapturingCompiler compiler,
    const char *final_path,
    char *err_buf,
    size_t err_buf_len
);

/* Command buffers, compute & blit encoders */
RefractMetalCommandBuffer refract_metal_cmd_create(RefractMetalQueue queue);
void refract_metal_cmd_release(RefractMetalCommandBuffer cmd);
RefractMetalCommandBuffer refract_metal_cmd_create_reusable(RefractMetalQueue queue);
bool refract_metal_cmd_replay_and_wait(
    RefractMetalCommandBuffer cmd,
    RefractMetalCommandTiming *out_timing,
    char *err_buf,
    size_t err_buf_len
);
void refract_metal_cmd_destroy_reusable(RefractMetalCommandBuffer cmd);

RefractMetalComputeEncoder refract_metal_cmd_begin_compute(RefractMetalCommandBuffer cmd);
RefractMetalComputeEncoder refract_metal_cmd_begin_compute_concurrent(RefractMetalCommandBuffer cmd);
void refract_metal_compute_memory_barrier(RefractMetalComputeEncoder encoder);
void refract_metal_compute_execution_barrier(RefractMetalComputeEncoder encoder);
void refract_metal_compute_blit_barrier(RefractMetalComputeEncoder encoder);
bool refract_metal_compute_copy_buffer(
    RefractMetalComputeEncoder encoder,
    RefractMetalBuffer src,
    uint64_t src_offset,
    RefractMetalBuffer dst,
    uint64_t dst_offset,
    uint64_t size
);
bool refract_metal_compute_fill_buffer(
    RefractMetalComputeEncoder encoder,
    RefractMetalBuffer dst,
    uint64_t dst_offset,
    uint64_t size,
    uint8_t value
);
void refract_metal_compute_dispatch_threads(
    RefractMetalComputeEncoder encoder,
    RefractMetalPipeline pipeline,
    uint64_t grid_x,
    uint64_t grid_y,
    uint64_t grid_z,
    uint64_t tg_x,
    uint64_t tg_y,
    uint64_t tg_z,
    const RefractMetalBufferBinding *buffers,
    size_t buffer_count,
    const RefractMetalBytesBinding *bytes_bindings,
    size_t bytes_count
);
void refract_metal_compute_dispatch_threadgroups(
    RefractMetalComputeEncoder encoder,
    RefractMetalPipeline pipeline,
    uint64_t tg_grid_x,
    uint64_t tg_grid_y,
    uint64_t tg_grid_z,
    uint64_t tg_x,
    uint64_t tg_y,
    uint64_t tg_z,
    const RefractMetalBufferBinding *buffers,
    size_t buffer_count,
    const RefractMetalBytesBinding *bytes_bindings,
    size_t bytes_count
);
void refract_metal_compute_dispatch_threadgroups_indirect(
    RefractMetalComputeEncoder encoder,
    RefractMetalPipeline pipeline,
    RefractMetalBuffer indirect_buffer,
    uint64_t indirect_gpu_address,
    uint64_t indirect_offset,
    uint64_t tg_x,
    uint64_t tg_y,
    uint64_t tg_z,
    const RefractMetalBufferBinding *buffers,
    size_t buffer_count,
    const RefractMetalBytesBinding *bytes_bindings,
    size_t bytes_count
);
void refract_metal_compute_dispatch_threads_addr(
    RefractMetalComputeEncoder encoder,
    RefractMetalPipeline pipeline,
    uint64_t grid_x,
    uint64_t grid_y,
    uint64_t grid_z,
    uint64_t tg_x,
    uint64_t tg_y,
    uint64_t tg_z,
    const RefractMetalAddressBinding *buffers,
    size_t buffer_count,
    const RefractMetalBytesBinding *bytes_bindings,
    size_t bytes_count
);
void refract_metal_compute_dispatch_threadgroups_addr(
    RefractMetalComputeEncoder encoder,
    RefractMetalPipeline pipeline,
    uint64_t tg_grid_x,
    uint64_t tg_grid_y,
    uint64_t tg_grid_z,
    uint64_t tg_x,
    uint64_t tg_y,
    uint64_t tg_z,
    const RefractMetalAddressBinding *buffers,
    size_t buffer_count,
    const RefractMetalBytesBinding *bytes_bindings,
    size_t bytes_count
);
void refract_metal_compute_dispatch_threadgroups_indirect_addr(
    RefractMetalComputeEncoder encoder,
    RefractMetalPipeline pipeline,
    uint64_t indirect_gpu_address,
    uint64_t tg_x,
    uint64_t tg_y,
    uint64_t tg_z,
    const RefractMetalAddressBinding *buffers,
    size_t buffer_count,
    const RefractMetalBytesBinding *bytes_bindings,
    size_t bytes_count
);
void refract_metal_compute_end(RefractMetalComputeEncoder encoder);

RefractMetalBlitEncoder refract_metal_cmd_begin_blit(RefractMetalCommandBuffer cmd);
bool refract_metal_blit_copy(
    RefractMetalBlitEncoder encoder,
    RefractMetalBuffer src,
    uint64_t src_offset,
    RefractMetalBuffer dst,
    uint64_t dst_offset,
    uint64_t size
);
void refract_metal_blit_end(RefractMetalBlitEncoder encoder);

bool refract_metal_cmd_encode_blit_copy(
    RefractMetalCommandBuffer cmd,
    RefractMetalBuffer src,
    uint64_t src_offset,
    RefractMetalBuffer dst,
    uint64_t dst_offset,
    uint64_t size
);

bool refract_metal_cmd_commit(RefractMetalCommandBuffer cmd);
bool refract_metal_cmd_commit_with_timing(RefractMetalCommandBuffer cmd);

bool refract_metal_cmd_wait(
    RefractMetalCommandBuffer cmd,
    RefractMetalCommandTiming *out_timing,
    char *err_buf,
    size_t err_buf_len
);

bool refract_metal_cmd_commit_and_wait(
    RefractMetalCommandBuffer cmd,
    RefractMetalCommandTiming *out_timing,
    char *err_buf,
    size_t err_buf_len
);

void *refract_metal_autorelease_pool_push(void);
void refract_metal_autorelease_pool_pop(void *pool);

#ifdef __cplusplus
}
#endif

#endif /* REFRACT_METAL_BRIDGE_H */
