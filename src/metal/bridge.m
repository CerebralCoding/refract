#import "bridge.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <dispatch/dispatch.h>
#include <string.h>
#include <time.h>

static void write_error_string(NSError *error, char *err_buf, size_t err_buf_len) {
    if (err_buf == NULL || err_buf_len == 0) {
        return;
    }
    if (error == nil) {
        err_buf[0] = '\0';
        return;
    }
    const char *msg = [[error localizedDescription] UTF8String];
    if (msg == NULL) {
        err_buf[0] = '\0';
        return;
    }
    strlcpy(err_buf, msg, err_buf_len);
}

uint64_t refract_metal_host_time_ns(void) {
    return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
}

RefractMetalDevice refract_metal_device_create_default(void) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (dev == nil) {
            return NULL;
        }
        return (RefractMetalDevice)CFBridgingRetain(dev);
    }
}

void refract_metal_device_release(RefractMetalDevice device) {
    if (device == NULL) {
        return;
    }
    @autoreleasepool {
        id<MTLDevice> dev = (id<MTLDevice>)CFBridgingRelease(device);
        (void)dev;
    }
}

bool refract_metal_device_query_info(RefractMetalDevice device, RefractMetalDeviceInfo *out_info) {
    if (device == NULL || out_info == NULL) {
        return false;
    }
    @autoreleasepool {
        memset(out_info, 0, sizeof(*out_info));
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device;

        const char *name_utf8 = [[dev name] UTF8String];
        if (name_utf8 != NULL) {
            strlcpy(out_info->name, name_utf8, sizeof(out_info->name));
        }

        out_info->registry_id = [dev registryID];
        out_info->recommended_max_working_set_size = [dev recommendedMaxWorkingSetSize];
        out_info->max_buffer_length = [dev maxBufferLength];
        out_info->max_threadgroup_memory_length = [dev maxThreadgroupMemoryLength];
        out_info->current_allocated_size = [dev currentAllocatedSize];

        MTLSize max_tg = [dev maxThreadsPerThreadgroup];
        out_info->max_threads_per_threadgroup_x = (uint64_t)max_tg.width;
        out_info->max_threads_per_threadgroup_y = (uint64_t)max_tg.height;
        out_info->max_threads_per_threadgroup_z = (uint64_t)max_tg.depth;

        out_info->has_unified_memory = [dev hasUnifiedMemory];

        NSArray<id<MTLDevice>> *all_devices = MTLCopyAllDevices();
        out_info->device_count = (uint32_t)[all_devices count];

        out_info->supports_apple7 = [dev supportsFamily:MTLGPUFamilyApple7];
        out_info->supports_apple8 = [dev supportsFamily:MTLGPUFamilyApple8];
        out_info->supports_apple9 = [dev supportsFamily:MTLGPUFamilyApple9];
        out_info->supports_apple10 = [dev supportsFamily:MTLGPUFamilyApple10];
        out_info->supports_apple11 = [dev supportsFamily:MTLGPUFamilyApple11];

        uint32_t highest = 0;
        const MTLGPUFamily apple_families[11] = {
            MTLGPUFamilyApple1,  MTLGPUFamilyApple2,  MTLGPUFamilyApple3,
            MTLGPUFamilyApple4,  MTLGPUFamilyApple5,  MTLGPUFamilyApple6,
            MTLGPUFamilyApple7,  MTLGPUFamilyApple8,  MTLGPUFamilyApple9,
            MTLGPUFamilyApple10, MTLGPUFamilyApple11,
        };
        for (uint32_t i = 0; i < 11; i++) {
            if ([dev supportsFamily:apple_families[i]]) {
                highest = i + 1;
            }
        }
        out_info->highest_apple_family = highest;

        out_info->supports_metal3 = [dev supportsFamily:MTLGPUFamilyMetal3];
        out_info->supports_metal4 = [dev supportsFamily:MTLGPUFamilyMetal4];

        /* Native bfloat16 arithmetic/storage is available in MSL 3.1+ on Apple9+ / Metal 3+ GPUs. */
        out_info->supports_bfloat16 = out_info->supports_apple9 || out_info->supports_metal4;

        if (@available(macOS 26.0, *)) {
            if ([dev respondsToSelector:@selector(queryTimestampFrequency)]) {
                out_info->timestamp_frequency_hz = [dev queryTimestampFrequency];
            }
            if ([dev respondsToSelector:@selector(newMTL4CommandQueue)]) {
                id<MTL4CommandQueue> q4 = [dev newMTL4CommandQueue];
                out_info->supports_mtl4_command_queue = (q4 != nil);
                q4 = nil;
            }
            if ([dev respondsToSelector:@selector(newCompilerWithDescriptor:error:)]) {
                MTL4CompilerDescriptor *cd = [[MTL4CompilerDescriptor alloc] init];
                NSError *comp_err = nil;
                id<MTL4Compiler> compiler = [dev newCompilerWithDescriptor:cd error:&comp_err];
                out_info->supports_mtl4_compiler = (compiler != nil && comp_err == nil);
                compiler = nil;
            }
            out_info->supports_mtl4_tensor =
                [dev respondsToSelector:@selector(newTensorWithDescriptor:error:)];
        }
        if (@available(macOS 27.0, *)) {
            out_info->supports_mtl4_tensor_attachments =
                [dev respondsToSelector:@selector(newTensorWithDescriptor:attachments:error:)];
        }

        return true;
    }
}

uint64_t refract_metal_device_current_allocated_size(RefractMetalDevice device) {
    if (device == NULL) {
        return 0;
    }
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
        return (uint64_t)[dev currentAllocatedSize];
    }
}

RefractMetalQueue refract_metal_queue_create(RefractMetalDevice device) {
    if (device == NULL) {
        return NULL;
    }
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        if (queue == nil) {
            return NULL;
        }
        return (RefractMetalQueue)CFBridgingRetain(queue);
    }
}

void refract_metal_queue_release(RefractMetalQueue queue) {
    if (queue == NULL) {
        return;
    }
    @autoreleasepool {
        id<MTLCommandQueue> q = (id<MTLCommandQueue>)CFBridgingRelease(queue);
        (void)q;
    }
}

RefractMetalBuffer refract_metal_buffer_create(
    RefractMetalDevice device,
    uint64_t length,
    RefractMetalStorageMode storage_mode
) {
    if (device == NULL || length == 0) {
        return NULL;
    }
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
        MTLResourceOptions opts = MTLResourceHazardTrackingModeDefault;
        switch (storage_mode) {
            case REFRACT_METAL_STORAGE_SHARED:
                opts |= MTLResourceStorageModeShared;
                break;
            case REFRACT_METAL_STORAGE_PRIVATE:
                opts |= MTLResourceStorageModePrivate;
                break;
            default:
                return NULL;
        }
        id<MTLBuffer> buf = [dev newBufferWithLength:(NSUInteger)length options:opts];
        if (buf == nil) {
            return NULL;
        }
        return (RefractMetalBuffer)CFBridgingRetain(buf);
    }
}

void refract_metal_buffer_release(RefractMetalBuffer buffer) {
    if (buffer == NULL) {
        return;
    }
    @autoreleasepool {
        id<MTLBuffer> buf = (id<MTLBuffer>)CFBridgingRelease(buffer);
        (void)buf;
    }
}

void *refract_metal_buffer_contents(RefractMetalBuffer buffer) {
    if (buffer == NULL) {
        return NULL;
    }
    @autoreleasepool {
        id<MTLBuffer> buf = (__bridge id<MTLBuffer>)buffer;
        if ([buf storageMode] != MTLStorageModeShared) {
            return NULL;
        }
        return [buf contents];
    }
}

uint64_t refract_metal_buffer_length(RefractMetalBuffer buffer) {
    if (buffer == NULL) {
        return 0;
    }
    @autoreleasepool {
        id<MTLBuffer> buf = (__bridge id<MTLBuffer>)buffer;
        return (uint64_t)[buf length];
    }
}

uint64_t refract_metal_buffer_allocated_size(RefractMetalBuffer buffer) {
    if (buffer == NULL) {
        return 0;
    }
    @autoreleasepool {
        id<MTLBuffer> buf = (__bridge id<MTLBuffer>)buffer;
        return (uint64_t)[buf allocatedSize];
    }
}

uint64_t refract_metal_buffer_gpu_address(RefractMetalBuffer buffer) {
    if (buffer == NULL) {
        return 0;
    }
    @autoreleasepool {
        id<MTLBuffer> buf = (__bridge id<MTLBuffer>)buffer;
        return [buf gpuAddress];
    }
}

RefractMetalLibrary refract_metal_library_create_from_data(
    RefractMetalDevice device,
    const void *bytes,
    size_t length,
    char *err_buf,
    size_t err_buf_len
) {
    if (device == NULL || bytes == NULL || length == 0) {
        return NULL;
    }
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
        dispatch_data_t data = dispatch_data_create(
            bytes,
            length,
            dispatch_get_global_queue(QOS_CLASS_DEFAULT, 0),
            DISPATCH_DATA_DESTRUCTOR_DEFAULT
        );
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithData:data error:&err];
        if (lib == nil) {
            write_error_string(err, err_buf, err_buf_len);
            return NULL;
        }
        return (RefractMetalLibrary)CFBridgingRetain(lib);
    }
}

RefractMetalLibrary refract_metal_library_create_from_file(
    RefractMetalDevice device,
    const char *path,
    char *err_buf,
    size_t err_buf_len
) {
    if (device == NULL || path == NULL) {
        return NULL;
    }
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
        NSString *ns_path = [NSString stringWithUTF8String:path];
        if (ns_path == nil) {
            return NULL;
        }
        NSURL *url = [NSURL fileURLWithPath:ns_path];
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithURL:url error:&err];
        if (lib == nil) {
            write_error_string(err, err_buf, err_buf_len);
            return NULL;
        }
        return (RefractMetalLibrary)CFBridgingRetain(lib);
    }
}

void refract_metal_library_release(RefractMetalLibrary library) {
    if (library == NULL) {
        return;
    }
    @autoreleasepool {
        id<MTLLibrary> lib = (id<MTLLibrary>)CFBridgingRelease(library);
        (void)lib;
    }
}

RefractMetalPipeline refract_metal_pipeline_create(
    RefractMetalDevice device,
    RefractMetalLibrary library,
    const char *function_name,
    char *err_buf,
    size_t err_buf_len
) {
    if (device == NULL || library == NULL || function_name == NULL) {
        return NULL;
    }
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
        id<MTLLibrary> lib = (__bridge id<MTLLibrary>)library;
        NSString *fn_str = [NSString stringWithUTF8String:function_name];
        if (fn_str == nil) {
            return NULL;
        }
        id<MTLFunction> fn = [lib newFunctionWithName:fn_str];
        if (fn == nil) {
            if (err_buf != NULL && err_buf_len > 0) {
                strlcpy(err_buf, "Metal function not found in library", err_buf_len);
            }
            return NULL;
        }
        NSError *err = nil;
        id<MTLComputePipelineState> pipe = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (pipe == nil) {
            write_error_string(err, err_buf, err_buf_len);
            return NULL;
        }
        return (RefractMetalPipeline)CFBridgingRetain(pipe);
    }
}

void refract_metal_pipeline_release(RefractMetalPipeline pipeline) {
    if (pipeline == NULL) {
        return;
    }
    @autoreleasepool {
        id<MTLComputePipelineState> pipe = (id<MTLComputePipelineState>)CFBridgingRelease(pipeline);
        (void)pipe;
    }
}

bool refract_metal_pipeline_query_info(
    RefractMetalPipeline pipeline,
    RefractMetalPipelineInfo *out_info
) {
    if (pipeline == NULL || out_info == NULL) {
        return false;
    }
    @autoreleasepool {
        id<MTLComputePipelineState> pipe = (__bridge id<MTLComputePipelineState>)pipeline;
        out_info->max_total_threads_per_threadgroup = (uint64_t)[pipe maxTotalThreadsPerThreadgroup];
        out_info->thread_execution_width = (uint64_t)[pipe threadExecutionWidth];
        out_info->static_threadgroup_memory_length = (uint64_t)[pipe staticThreadgroupMemoryLength];
        return true;
    }
}

RefractMetalCommandBuffer refract_metal_cmd_create(RefractMetalQueue queue) {
    if (queue == NULL) {
        return NULL;
    }
    @autoreleasepool {
        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)queue;
        id<MTLCommandBuffer> cmd = [q commandBuffer];
        if (cmd == nil) {
            return NULL;
        }
        return (RefractMetalCommandBuffer)CFBridgingRetain(cmd);
    }
}

void refract_metal_cmd_release(RefractMetalCommandBuffer cmd) {
    if (cmd == NULL) {
        return;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)CFBridgingRelease(cmd);
        (void)cb;
    }
}

RefractMetalComputeEncoder refract_metal_cmd_begin_compute(RefractMetalCommandBuffer cmd) {
    if (cmd == NULL) {
        return NULL;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cmd;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            return NULL;
        }
        return (RefractMetalComputeEncoder)CFBridgingRetain(enc);
    }
}

RefractMetalComputeEncoder refract_metal_cmd_begin_compute_concurrent(RefractMetalCommandBuffer cmd) {
    if (cmd == NULL) {
        return NULL;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cmd;
        id<MTLComputeCommandEncoder> enc =
            [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        if (enc == nil) {
            return NULL;
        }
        return (RefractMetalComputeEncoder)CFBridgingRetain(enc);
    }
}

void refract_metal_compute_memory_barrier(RefractMetalComputeEncoder encoder) {
    if (encoder == NULL) {
        return;
    }
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)encoder;
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

static void bind_compute_args(
    id<MTLComputeCommandEncoder> enc,
    id<MTLComputePipelineState> pipe,
    const RefractMetalBufferBinding *buffers,
    size_t buffer_count,
    const RefractMetalBytesBinding *bytes_bindings,
    size_t bytes_count
) {
    [enc setComputePipelineState:pipe];
    for (size_t i = 0; i < buffer_count; i++) {
        id<MTLBuffer> buf = (__bridge id<MTLBuffer>)buffers[i].buffer;
        [enc setBuffer:buf offset:(NSUInteger)buffers[i].offset atIndex:(NSUInteger)buffers[i].index];
    }
    for (size_t i = 0; i < bytes_count; i++) {
        [enc setBytes:bytes_bindings[i].data
               length:(NSUInteger)bytes_bindings[i].length
              atIndex:(NSUInteger)bytes_bindings[i].index];
    }
}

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
) {
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)encoder;
    id<MTLComputePipelineState> pipe = (__bridge id<MTLComputePipelineState>)pipeline;
    bind_compute_args(enc, pipe, buffers, buffer_count, bytes_bindings, bytes_count);
    MTLSize grid = MTLSizeMake((NSUInteger)grid_x, (NSUInteger)grid_y, (NSUInteger)grid_z);
    MTLSize tg = MTLSizeMake((NSUInteger)tg_x, (NSUInteger)tg_y, (NSUInteger)tg_z);
    [enc dispatchThreads:grid threadsPerThreadgroup:tg];
}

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
) {
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)encoder;
    id<MTLComputePipelineState> pipe = (__bridge id<MTLComputePipelineState>)pipeline;
    bind_compute_args(enc, pipe, buffers, buffer_count, bytes_bindings, bytes_count);
    MTLSize grid = MTLSizeMake((NSUInteger)tg_grid_x, (NSUInteger)tg_grid_y, (NSUInteger)tg_grid_z);
    MTLSize tg = MTLSizeMake((NSUInteger)tg_x, (NSUInteger)tg_y, (NSUInteger)tg_z);
    [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
}

void refract_metal_compute_dispatch_threadgroups_indirect(
    RefractMetalComputeEncoder encoder,
    RefractMetalPipeline pipeline,
    RefractMetalBuffer indirect_buffer,
    uint64_t indirect_offset,
    uint64_t tg_x,
    uint64_t tg_y,
    uint64_t tg_z,
    const RefractMetalBufferBinding *buffers,
    size_t buffer_count,
    const RefractMetalBytesBinding *bytes_bindings,
    size_t bytes_count
) {
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)encoder;
    id<MTLComputePipelineState> pipe = (__bridge id<MTLComputePipelineState>)pipeline;
    id<MTLBuffer> ibuf = (__bridge id<MTLBuffer>)indirect_buffer;
    bind_compute_args(enc, pipe, buffers, buffer_count, bytes_bindings, bytes_count);
    MTLSize tg = MTLSizeMake((NSUInteger)tg_x, (NSUInteger)tg_y, (NSUInteger)tg_z);
    [enc dispatchThreadgroupsWithIndirectBuffer:ibuf indirectBufferOffset:(NSUInteger)indirect_offset threadsPerThreadgroup:tg];
}

void refract_metal_compute_end(RefractMetalComputeEncoder encoder) {
    if (encoder == NULL) {
        return;
    }
    @autoreleasepool {
        id<MTLComputeCommandEncoder> enc =
            (id<MTLComputeCommandEncoder>)CFBridgingRelease(encoder);
        [enc endEncoding];
    }
}

static void encode_blit_copy_chunks(
    id<MTLBlitCommandEncoder> blit,
    id<MTLBuffer> src,
    uint64_t src_offset,
    id<MTLBuffer> dst,
    uint64_t dst_offset,
    uint64_t size
) {
    const uint64_t max_chunk = 256ULL * 1024ULL * 1024ULL;
    uint64_t copied = 0;
    while (copied < size) {
        uint64_t rem = size - copied;
        uint64_t chunk = rem > max_chunk ? max_chunk : rem;
        [blit copyFromBuffer:src
                sourceOffset:(NSUInteger)(src_offset + copied)
                    toBuffer:dst
           destinationOffset:(NSUInteger)(dst_offset + copied)
                        size:(NSUInteger)chunk];
        copied += chunk;
    }
}

RefractMetalBlitEncoder refract_metal_cmd_begin_blit(RefractMetalCommandBuffer cmd) {
    if (cmd == NULL) {
        return NULL;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cmd;
        id<MTLBlitCommandEncoder> enc = [cb blitCommandEncoder];
        if (enc == nil) {
            return NULL;
        }
        return (RefractMetalBlitEncoder)CFBridgingRetain(enc);
    }
}

bool refract_metal_blit_copy(
    RefractMetalBlitEncoder encoder,
    RefractMetalBuffer src,
    uint64_t src_offset,
    RefractMetalBuffer dst,
    uint64_t dst_offset,
    uint64_t size
) {
    if (encoder == NULL || src == NULL || dst == NULL || size == 0) {
        return false;
    }
    id<MTLBlitCommandEncoder> blit = (__bridge id<MTLBlitCommandEncoder>)encoder;
    id<MTLBuffer> s = (__bridge id<MTLBuffer>)src;
    id<MTLBuffer> d = (__bridge id<MTLBuffer>)dst;
    encode_blit_copy_chunks(blit, s, src_offset, d, dst_offset, size);
    return true;
}

void refract_metal_blit_end(RefractMetalBlitEncoder encoder) {
    if (encoder == NULL) {
        return;
    }
    @autoreleasepool {
        id<MTLBlitCommandEncoder> enc =
            (id<MTLBlitCommandEncoder>)CFBridgingRelease(encoder);
        [enc endEncoding];
    }
}

bool refract_metal_cmd_encode_blit_copy(
    RefractMetalCommandBuffer cmd,
    RefractMetalBuffer src,
    uint64_t src_offset,
    RefractMetalBuffer dst,
    uint64_t dst_offset,
    uint64_t size
) {
    if (cmd == NULL || src == NULL || dst == NULL || size == 0) {
        return false;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cmd;
        id<MTLBuffer> s = (__bridge id<MTLBuffer>)src;
        id<MTLBuffer> d = (__bridge id<MTLBuffer>)dst;
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        if (blit == nil) {
            return false;
        }
        encode_blit_copy_chunks(blit, s, src_offset, d, dst_offset, size);
        [blit endEncoding];
        return true;
    }
}

bool refract_metal_cmd_commit(RefractMetalCommandBuffer cmd) {
    if (cmd == NULL) {
        return false;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cmd;
        [cb commit];
        return true;
    }
}

bool refract_metal_cmd_wait(
    RefractMetalCommandBuffer cmd,
    RefractMetalCommandTiming *out_timing,
    char *err_buf,
    size_t err_buf_len
) {
    if (cmd == NULL) {
        return false;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cmd;
        [cb waitUntilCompleted];

        MTLCommandBufferStatus status = [cb status];
        if (out_timing != NULL) {
            out_timing->kernel_start_s = [cb kernelStartTime];
            out_timing->kernel_end_s = [cb kernelEndTime];
            out_timing->gpu_start_s = [cb GPUStartTime];
            out_timing->gpu_end_s = [cb GPUEndTime];
            out_timing->status = (int32_t)status;
        }
        if (status != MTLCommandBufferStatusCompleted) {
            write_error_string([cb error], err_buf, err_buf_len);
            return false;
        }
        return true;
    }
}

bool refract_metal_cmd_commit_and_wait(
    RefractMetalCommandBuffer cmd,
    RefractMetalCommandTiming *out_timing,
    char *err_buf,
    size_t err_buf_len
) {
    if (!refract_metal_cmd_commit(cmd)) {
        return false;
    }
    return refract_metal_cmd_wait(cmd, out_timing, err_buf, err_buf_len);
}
