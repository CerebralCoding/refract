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
typedef void *RefractMetalCommandBuffer;
typedef void *RefractMetalComputeEncoder;
typedef void *RefractMetalBlitEncoder;

typedef enum RefractMetalStorageMode {
    REFRACT_METAL_STORAGE_SHARED = 0,
    REFRACT_METAL_STORAGE_PRIVATE = 1,
} RefractMetalStorageMode;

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

typedef struct RefractHostMemorySnapshot {
    uint64_t timestamp_ns;
    /* Process-scoped Mach TASK_VM_INFO */
    uint64_t proc_phys_footprint_bytes;
    uint64_t proc_resident_bytes;
    uint64_t proc_resident_peak_bytes;
    uint64_t proc_internal_bytes;
    uint64_t proc_external_bytes;
    uint64_t proc_reusable_bytes;
    uint64_t proc_compressed_bytes;
    uint64_t proc_compressed_peak_bytes;
    uint64_t proc_compressed_lifetime_bytes;
    uint64_t proc_ledger_phys_footprint_peak_bytes;
    uint64_t proc_graphics_footprint_bytes;
    uint64_t proc_graphics_footprint_compressed_bytes;
    uint64_t proc_swapins_bytes;
    uint64_t proc_decompressions;
    /* Process-scoped proc_pid_rusage(RUSAGE_INFO_V4) */
    uint64_t proc_rusage_phys_footprint_bytes;
    uint64_t proc_rusage_lifetime_max_phys_footprint_bytes;
    uint64_t proc_rusage_interval_max_phys_footprint_bytes;
    uint64_t proc_rusage_resident_bytes;
    uint64_t proc_rusage_wired_bytes;
    uint64_t proc_rusage_pageins;
    /* System-wide Mach HOST_VM_INFO64 */
    uint64_t host_page_size_bytes;
    uint64_t host_swapin_pages;
    uint64_t host_swapout_pages;
    uint64_t host_compressions_pages;
    uint64_t host_decompressions_pages;
    uint64_t host_compressor_pages_current;
    uint64_t host_uncompressed_in_compressor_pages_current;
    uint64_t host_swapped_pages_current;
    uint64_t host_free_pages_current;
    uint64_t host_wired_pages_current;
    /* NSProcessInfo system state */
    uint64_t system_physical_memory_bytes;
    uint8_t thermal_state; /* 0=nominal, 1=fair, 2=serious, 3=critical, 255=unknown */
    bool low_power_mode;
    bool task_vm_valid;
    bool ledger_phys_footprint_peak_valid;
    bool ledger_swapins_valid;
    bool rusage_valid;
    bool host_vm_valid;
    uint8_t _pad;
} RefractHostMemorySnapshot;

/* Monotonic host clock in nanoseconds (CLOCK_UPTIME_RAW, same timebase as Metal GPU timestamps). */
uint64_t refract_metal_host_time_ns(void);

/* Process physical memory footprint & resident size from macOS Mach task_vm_info. */
uint64_t refract_metal_host_phys_footprint_bytes(void);
uint64_t refract_metal_host_resident_bytes(void);

/* Full process + host VM + thermal snapshot via TASK_VM_INFO, proc_pid_rusage(V4), HOST_VM_INFO64, NSProcessInfo. */
bool refract_metal_host_memory_snapshot(RefractHostMemorySnapshot *out_snapshot);

/* Device discovery & capabilities */
RefractMetalDevice refract_metal_device_create_default(void);
void refract_metal_device_release(RefractMetalDevice device);
bool refract_metal_device_query_info(RefractMetalDevice device, RefractMetalDeviceInfo *out_info);
uint64_t refract_metal_device_current_allocated_size(RefractMetalDevice device);
/* Lock-free read-only [MTLDevice currentAllocatedSize] safe for background polling threads. */
uint64_t refract_metal_device_current_allocated_size_raw(RefractMetalDevice device);
/* Explicitly reap completed command buffers, drain deferred buffer releases, and flush residency set. */
void refract_metal_device_drain_deferred(RefractMetalDevice device);

/* Command queue */
RefractMetalQueue refract_metal_queue_create(RefractMetalDevice device);
void refract_metal_queue_release(RefractMetalQueue queue);

/* Buffers */
RefractMetalBuffer refract_metal_buffer_create(
    RefractMetalDevice device,
    uint64_t length,
    RefractMetalStorageMode storage_mode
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
void refract_metal_pipeline_release(RefractMetalPipeline pipeline);
bool refract_metal_pipeline_query_info(
    RefractMetalPipeline pipeline,
    RefractMetalPipelineInfo *out_info
);

/* Command buffers, compute & blit encoders */
RefractMetalCommandBuffer refract_metal_cmd_create(RefractMetalQueue queue);
void refract_metal_cmd_release(RefractMetalCommandBuffer cmd);

RefractMetalComputeEncoder refract_metal_cmd_begin_compute(RefractMetalCommandBuffer cmd);
RefractMetalComputeEncoder refract_metal_cmd_begin_compute_concurrent(RefractMetalCommandBuffer cmd);
void refract_metal_compute_memory_barrier(RefractMetalComputeEncoder encoder);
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
