#import "bridge.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <dispatch/dispatch.h>
#import <os/lock.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define REFRACT_MTL4_CONST_INIT_CAP (256ULL * 1024ULL)

typedef void (*RefractSetAddressFn)(id, SEL, MTLGPUAddress, NSUInteger);
typedef void (*RefractSetPipeFn)(id, SEL, id<MTLComputePipelineState>);
typedef void (*RefractDispatchSizeFn)(id, SEL, MTLSize, MTLSize);
typedef void (*RefractEncoderBarrierFn)(id, SEL, MTLStages, MTLStages, MTL4VisibilityOptions);

typedef struct RefractDeviceBox {
    void *dev_ref;
    __unsafe_unretained id<MTLDevice> dev;
    void *rset_ref;
    __unsafe_unretained id<MTLResidencySet> rset;
    os_unfair_lock lock;
    bool residency_dirty;
    uint32_t pending_removes;
    uint32_t active_cmd_count;
    void **deferred_bufs;
    size_t deferred_count;
    size_t deferred_cap;
} RefractDeviceBox;

typedef struct RefractQueueBox RefractQueueBox;

typedef struct RefractMTL4Slot {
    RefractQueueBox *queue_box;
    void *allocator_ref;
    __unsafe_unretained id<MTL4CommandAllocator> allocator;
    void *cb_ref;
    __unsafe_unretained id<MTL4CommandBuffer> cb;
    void *arg_table_ref;
    __unsafe_unretained id<MTL4ArgumentTable> arg_table;
    RefractSetAddressFn set_address_fn;

    // Bump-allocated shared constants buffer for setBytes:
    void *const_buf_ref;
    __unsafe_unretained id<MTLBuffer> const_buf;
    uint8_t *const_cpu_ptr;
    uint64_t const_gpu_addr;
    size_t const_cap;
    size_t const_offset;

    // Rare overflow const buffers if a single CB exceeds const_cap
    void **overflow_bufs;
    size_t overflow_count;
    size_t overflow_cap;

    // Active compute encoder state (at most one active encoder per CB)
    void *enc_ref;
    __unsafe_unretained id<MTL4ComputeCommandEncoder> enc;
    RefractSetPipeFn set_pipe_fn;
    RefractDispatchSizeFn dispatch_threads_fn;
    RefractDispatchSizeFn dispatch_tg_fn;
    RefractEncoderBarrierFn barrier_fn;
    RefractMetalPipeline last_pipe;
    uint64_t bound_addr[31];
    uint32_t bound_mask;
    uint32_t dispatch_count;
    bool is_concurrent;

    // Synchronization & feedback state
    pthread_mutex_t fb_mutex;
    pthread_cond_t fb_cond;
    uint64_t signal_value;
    double gpu_start_s;
    double gpu_end_s;
    void *feedback_err_ref;
    _Atomic bool feedback_done;
    bool in_use_by_caller;
    bool begun;
    bool ended;
    bool committed;
} RefractMTL4Slot;

struct RefractQueueBox {
    RefractDeviceBox *dev_box;
    void *q4_ref;
    __unsafe_unretained id<MTL4CommandQueue> q4;
    void *event_ref;
    __unsafe_unretained id<MTLSharedEvent> event;
    os_unfair_lock lock;
    uint64_t next_event_val;
    RefractMTL4Slot **slots;
    size_t slot_count;
    size_t slot_cap;
};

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

static void dev_box_flush_residency_locked(RefractDeviceBox *dev_box) {
    if (dev_box->rset != nil && dev_box->residency_dirty) {
        [dev_box->rset commit];
        dev_box->residency_dirty = false;
        dev_box->pending_removes = 0;
    }
}

static void dev_box_drain_deferred_locked(RefractDeviceBox *dev_box) {
    if (dev_box->deferred_count == 0) {
        return;
    }
    void **to_free = dev_box->deferred_bufs;
    size_t count = dev_box->deferred_count;
    dev_box->deferred_bufs = NULL;
    dev_box->deferred_count = 0;
    dev_box->deferred_cap = 0;

    if (dev_box->rset != nil) {
        for (size_t i = 0; i < count; i++) {
            id<MTLBuffer> b = (__bridge id<MTLBuffer>)to_free[i];
            [dev_box->rset removeAllocation:b];
        }
        [dev_box->rset commit];
        dev_box->residency_dirty = false;
        dev_box->pending_removes = 0;
    }

    os_unfair_lock_unlock(&dev_box->lock);
    @autoreleasepool {
        for (size_t i = 0; i < count; i++) {
            id<MTLBuffer> b = (id<MTLBuffer>)CFBridgingRelease(to_free[i]);
            (void)b;
        }
    }
    free(to_free);
    os_unfair_lock_lock(&dev_box->lock);
}

static void dev_box_add_residency(RefractDeviceBox *dev_box, id<MTLAllocation> alloc) {
    if (dev_box->rset == nil || alloc == nil) {
        return;
    }
    os_unfair_lock_lock(&dev_box->lock);
    [dev_box->rset addAllocation:alloc];
    dev_box->residency_dirty = true;
    os_unfair_lock_unlock(&dev_box->lock);
}

static void dev_box_remove_residency_immediate(RefractDeviceBox *dev_box, id<MTLAllocation> alloc) {
    if (dev_box->rset == nil || alloc == nil) {
        return;
    }
    os_unfair_lock_lock(&dev_box->lock);
    [dev_box->rset removeAllocation:alloc];
    dev_box->residency_dirty = true;
    dev_box->pending_removes++;
    os_unfair_lock_unlock(&dev_box->lock);
}

static void dev_box_decrement_active_cmd(RefractDeviceBox *dev_box) {
    os_unfair_lock_lock(&dev_box->lock);
    if (dev_box->active_cmd_count > 0) {
        dev_box->active_cmd_count--;
    }
    if (dev_box->active_cmd_count == 0) {
        dev_box_drain_deferred_locked(dev_box);
    }
    os_unfair_lock_unlock(&dev_box->lock);
}

static bool slot_alloc_const_buffer(RefractMTL4Slot *slot, size_t cap) {
    RefractDeviceBox *dev_box = slot->queue_box->dev_box;
    MTLResourceOptions opts = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
    id<MTLBuffer> buf = [dev_box->dev newBufferWithLength:(NSUInteger)cap options:opts];
    if (buf == nil) {
        return false;
    }
    dev_box_add_residency(dev_box, buf);
    slot->const_buf_ref = (void *)CFBridgingRetain(buf);
    slot->const_buf = buf;
    slot->const_cpu_ptr = (uint8_t *)[buf contents];
    slot->const_gpu_addr = [buf gpuAddress];
    slot->const_cap = cap;
    slot->const_offset = 0;
    return true;
}

static void slot_free_overflows(RefractMTL4Slot *slot) {
    if (slot->overflow_count == 0) {
        return;
    }
    RefractDeviceBox *dev_box = slot->queue_box->dev_box;
    for (size_t i = 0; i < slot->overflow_count; i++) {
        id<MTLBuffer> b = (id<MTLBuffer>)CFBridgingRelease(slot->overflow_bufs[i]);
        dev_box_remove_residency_immediate(dev_box, b);
    }
    slot->overflow_count = 0;
}

static RefractMTL4Slot *slot_create(RefractQueueBox *qbox) {
    @autoreleasepool {
        RefractDeviceBox *dev_box = qbox->dev_box;
        id<MTL4CommandAllocator> allocator = [dev_box->dev newCommandAllocator];
        if (allocator == nil) {
            return NULL;
        }
        id<MTL4CommandBuffer> cb = [dev_box->dev newCommandBuffer];
        if (cb == nil) {
            return NULL;
        }
        MTL4ArgumentTableDescriptor *at_desc = [[MTL4ArgumentTableDescriptor alloc] init];
        at_desc.maxBufferBindCount = 31;
        at_desc.maxTextureBindCount = 0;
        at_desc.maxSamplerStateBindCount = 0;
        at_desc.initializeBindings = NO;
        NSError *at_err = nil;
        id<MTL4ArgumentTable> arg_table =
            [dev_box->dev newArgumentTableWithDescriptor:at_desc error:&at_err];
        if (arg_table == nil || at_err != nil) {
            return NULL;
        }
        RefractMTL4Slot *slot = (RefractMTL4Slot *)calloc(1, sizeof(RefractMTL4Slot));
        if (slot == NULL) {
            return NULL;
        }
        pthread_mutex_init(&slot->fb_mutex, NULL);
        pthread_cond_init(&slot->fb_cond, NULL);
        slot->queue_box = qbox;
        slot->allocator_ref = (void *)CFBridgingRetain(allocator);
        slot->allocator = allocator;
        slot->cb_ref = (void *)CFBridgingRetain(cb);
        slot->cb = cb;
        slot->arg_table_ref = (void *)CFBridgingRetain(arg_table);
        slot->arg_table = arg_table;
        slot->set_address_fn = (RefractSetAddressFn)[(NSObject *)arg_table
            methodForSelector:@selector(setAddress:atIndex:)];
        atomic_init(&slot->feedback_done, true);

        if (!slot_alloc_const_buffer(slot, REFRACT_MTL4_CONST_INIT_CAP)) {
            CFBridgingRelease(slot->arg_table_ref);
            CFBridgingRelease(slot->cb_ref);
            CFBridgingRelease(slot->allocator_ref);
            pthread_cond_destroy(&slot->fb_cond);
            pthread_mutex_destroy(&slot->fb_mutex);
            free(slot);
            return NULL;
        }
        return slot;
    }
}

static void slot_wait_feedback(RefractMTL4Slot *slot) {
    if (!slot->committed) {
        return;
    }
    if (atomic_load_explicit(&slot->feedback_done, memory_order_acquire)) {
        // Acquire/release fb_mutex once to ensure feedback block has completely exited unlock.
        pthread_mutex_lock(&slot->fb_mutex);
        pthread_mutex_unlock(&slot->fb_mutex);
        return;
    }
    pthread_mutex_lock(&slot->fb_mutex);
    while (!atomic_load_explicit(&slot->feedback_done, memory_order_acquire)) {
        pthread_cond_wait(&slot->fb_cond, &slot->fb_mutex);
    }
    pthread_mutex_unlock(&slot->fb_mutex);
}

static void slot_destroy(RefractMTL4Slot *slot) {
    if (slot == NULL) {
        return;
    }
    RefractDeviceBox *dev_box = slot->queue_box->dev_box;
    @autoreleasepool {
        slot_wait_feedback(slot);
        if (slot->begun && !slot->ended) {
            [slot->cb endCommandBuffer];
            slot->ended = true;
        }
        slot_free_overflows(slot);
        free(slot->overflow_bufs);
        if (slot->const_buf_ref != NULL) {
            id<MTLBuffer> cb = (id<MTLBuffer>)CFBridgingRelease(slot->const_buf_ref);
            dev_box_remove_residency_immediate(dev_box, cb);
        }
        if (slot->feedback_err_ref != NULL) {
            NSError *e = (NSError *)CFBridgingRelease(slot->feedback_err_ref);
            (void)e;
        }
        if (slot->enc_ref != NULL) {
            id<MTL4ComputeCommandEncoder> enc =
                (id<MTL4ComputeCommandEncoder>)CFBridgingRelease(slot->enc_ref);
            [enc endEncoding];
        }
        if (slot->arg_table_ref != NULL) {
            id<MTL4ArgumentTable> at = (id<MTL4ArgumentTable>)CFBridgingRelease(slot->arg_table_ref);
            (void)at;
        }
        if (slot->cb_ref != NULL) {
            id<MTL4CommandBuffer> c = (id<MTL4CommandBuffer>)CFBridgingRelease(slot->cb_ref);
            (void)c;
        }
        if (slot->allocator_ref != NULL) {
            id<MTL4CommandAllocator> a = (id<MTL4CommandAllocator>)CFBridgingRelease(slot->allocator_ref);
            (void)a;
        }
    }
    pthread_cond_destroy(&slot->fb_cond);
    pthread_mutex_destroy(&slot->fb_mutex);
    free(slot);
}

static void slot_reset_for_reuse(RefractMTL4Slot *slot) {
    slot_wait_feedback(slot);
    if (slot->feedback_err_ref != NULL) {
        NSError *e = (NSError *)CFBridgingRelease(slot->feedback_err_ref);
        (void)e;
        slot->feedback_err_ref = NULL;
    }
    if (slot->overflow_count > 0) {
        slot_free_overflows(slot);
    }
    [slot->allocator reset];
    slot->const_offset = 0;
    slot->signal_value = 0;
    slot->gpu_start_s = 0.0;
    slot->gpu_end_s = 0.0;
    slot->begun = false;
    slot->ended = false;
    slot->committed = false;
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
        MTLResidencySetDescriptor *rdesc = [[MTLResidencySetDescriptor alloc] init];
        rdesc.initialCapacity = 4096;
        NSError *rerr = nil;
        id<MTLResidencySet> rset = [dev newResidencySetWithDescriptor:rdesc error:&rerr];
        if (rset == nil || rerr != nil) {
            return NULL;
        }
        [rset requestResidency];

        RefractDeviceBox *box = (RefractDeviceBox *)calloc(1, sizeof(RefractDeviceBox));
        if (box == NULL) {
            [rset endResidency];
            return NULL;
        }
        box->lock = OS_UNFAIR_LOCK_INIT;
        box->dev_ref = (void *)CFBridgingRetain(dev);
        box->dev = dev;
        box->rset_ref = (void *)CFBridgingRetain(rset);
        box->rset = rset;
        return (RefractMetalDevice)box;
    }
}

void refract_metal_device_release(RefractMetalDevice device) {
    if (device == NULL) {
        return;
    }
    RefractDeviceBox *box = (RefractDeviceBox *)device;
    @autoreleasepool {
        os_unfair_lock_lock(&box->lock);
        dev_box_drain_deferred_locked(box);
        os_unfair_lock_unlock(&box->lock);

        if (box->rset_ref != NULL) {
            @autoreleasepool {
                id<MTLResidencySet> rset = (id<MTLResidencySet>)CFBridgingRelease(box->rset_ref);
                [rset removeAllAllocations];
                [rset commit];
                [rset endResidency];
                rset = nil;
            }
            box->rset_ref = NULL;
            box->rset = nil;
        }
        if (box->dev_ref != NULL) {
            @autoreleasepool {
                id<MTLDevice> dev = (id<MTLDevice>)CFBridgingRelease(box->dev_ref);
                (void)dev;
            }
            box->dev_ref = NULL;
            box->dev = nil;
        }
    }
    free(box);
}

bool refract_metal_device_query_info(RefractMetalDevice device, RefractMetalDeviceInfo *out_info) {
    if (device == NULL || out_info == NULL) {
        return false;
    }
    @autoreleasepool {
        memset(out_info, 0, sizeof(*out_info));
        RefractDeviceBox *box = (RefractDeviceBox *)device;
        id<MTLDevice> dev = box->dev;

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

        /* MTLGPUFamilyApple11 = 1011 (macOS 27+ SDK); literal keeps macOS 26 SDK builds working. */
        const MTLGPUFamily apple11_family = (MTLGPUFamily)1011;

        out_info->supports_apple7 = [dev supportsFamily:MTLGPUFamilyApple7];
        out_info->supports_apple8 = [dev supportsFamily:MTLGPUFamilyApple8];
        out_info->supports_apple9 = [dev supportsFamily:MTLGPUFamilyApple9];
        out_info->supports_apple10 = [dev supportsFamily:MTLGPUFamilyApple10];
        out_info->supports_apple11 = [dev supportsFamily:apple11_family];

        uint32_t highest = 0;
        const MTLGPUFamily apple_families[11] = {
            MTLGPUFamilyApple1,  MTLGPUFamilyApple2,  MTLGPUFamilyApple3,
            MTLGPUFamilyApple4,  MTLGPUFamilyApple5,  MTLGPUFamilyApple6,
            MTLGPUFamilyApple7,  MTLGPUFamilyApple8,  MTLGPUFamilyApple9,
            MTLGPUFamilyApple10, apple11_family,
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
    RefractDeviceBox *box = (RefractDeviceBox *)device;
    os_unfair_lock_lock(&box->lock);
    if (box->active_cmd_count == 0) {
        dev_box_drain_deferred_locked(box);
        dev_box_flush_residency_locked(box);
    }
    os_unfair_lock_unlock(&box->lock);
    return (uint64_t)[box->dev currentAllocatedSize];
}

RefractMetalQueue refract_metal_queue_create(RefractMetalDevice device) {
    if (device == NULL) {
        return NULL;
    }
    @autoreleasepool {
        RefractDeviceBox *dev_box = (RefractDeviceBox *)device;
        id<MTL4CommandQueue> q4 = [dev_box->dev newMTL4CommandQueue];
        if (q4 == nil) {
            return NULL;
        }
        id<MTLSharedEvent> event = [dev_box->dev newSharedEvent];
        if (event == nil) {
            return NULL;
        }
        [q4 addResidencySet:dev_box->rset];

        RefractQueueBox *qbox = (RefractQueueBox *)calloc(1, sizeof(RefractQueueBox));
        if (qbox == NULL) {
            [q4 removeResidencySet:dev_box->rset];
            return NULL;
        }
        qbox->dev_box = dev_box;
        qbox->lock = OS_UNFAIR_LOCK_INIT;
        qbox->q4_ref = (void *)CFBridgingRetain(q4);
        qbox->q4 = q4;
        qbox->event_ref = (void *)CFBridgingRetain(event);
        qbox->event = event;

        // Pre-warm 1 slot so driverCurrentAllocatedBytes() baseline includes the pooled constants buffer.
        RefractMTL4Slot *init_slot = slot_create(qbox);
        if (init_slot != NULL) {
            qbox->slots = (RefractMTL4Slot **)malloc(4 * sizeof(RefractMTL4Slot *));
            if (qbox->slots != NULL) {
                qbox->slot_cap = 4;
                qbox->slots[0] = init_slot;
                qbox->slot_count = 1;
            } else {
                slot_destroy(init_slot);
            }
        }
        os_unfair_lock_lock(&dev_box->lock);
        dev_box_flush_residency_locked(dev_box);
        os_unfair_lock_unlock(&dev_box->lock);
        return (RefractMetalQueue)qbox;
    }
}

void refract_metal_queue_release(RefractMetalQueue queue) {
    if (queue == NULL) {
        return;
    }
    RefractQueueBox *qbox = (RefractQueueBox *)queue;
    RefractDeviceBox *dev_box = qbox->dev_box;
    @autoreleasepool {
        for (size_t i = 0; i < qbox->slot_count; i++) {
            slot_destroy(qbox->slots[i]);
        }
        free(qbox->slots);
        qbox->slots = NULL;
        qbox->slot_count = 0;
        qbox->slot_cap = 0;

        if (qbox->q4_ref != NULL) {
            @autoreleasepool {
                id<MTL4CommandQueue> q4 = (id<MTL4CommandQueue>)CFBridgingRelease(qbox->q4_ref);
                if (dev_box != NULL && dev_box->rset != nil) {
                    [q4 removeResidencySet:dev_box->rset];
                }
                q4 = nil;
            }
            qbox->q4_ref = NULL;
            qbox->q4 = nil;
        }
        if (qbox->event_ref != NULL) {
            @autoreleasepool {
                id<MTLSharedEvent> ev = (id<MTLSharedEvent>)CFBridgingRelease(qbox->event_ref);
                (void)ev;
            }
            qbox->event_ref = NULL;
            qbox->event = nil;
        }
    }
    if (dev_box != NULL) {
        os_unfair_lock_lock(&dev_box->lock);
        dev_box_flush_residency_locked(dev_box);
        os_unfair_lock_unlock(&dev_box->lock);
    }
    free(qbox);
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
        RefractDeviceBox *dev_box = (RefractDeviceBox *)device;
        MTLResourceOptions opts = MTLResourceHazardTrackingModeUntracked;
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
        id<MTLBuffer> buf = [dev_box->dev newBufferWithLength:(NSUInteger)length options:opts];
        if (buf == nil) {
            return NULL;
        }
        dev_box_add_residency(dev_box, buf);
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

void refract_metal_buffer_release_on_device(RefractMetalDevice device, RefractMetalBuffer buffer) {
    if (buffer == NULL) {
        return;
    }
    if (device == NULL) {
        refract_metal_buffer_release(buffer);
        return;
    }
    RefractDeviceBox *dev_box = (RefractDeviceBox *)device;
    os_unfair_lock_lock(&dev_box->lock);
    if (dev_box->active_cmd_count > 0) {
        if (dev_box->deferred_count == dev_box->deferred_cap) {
            size_t new_cap = dev_box->deferred_cap == 0 ? 16 : dev_box->deferred_cap * 2;
            void **grown = (void **)realloc(dev_box->deferred_bufs, new_cap * sizeof(void *));
            if (grown != NULL) {
                dev_box->deferred_bufs = grown;
                dev_box->deferred_cap = new_cap;
            }
        }
        if (dev_box->deferred_count < dev_box->deferred_cap) {
            dev_box->deferred_bufs[dev_box->deferred_count++] = buffer;
            os_unfair_lock_unlock(&dev_box->lock);
            return;
        }
    }
    id<MTLBuffer> b = (__bridge id<MTLBuffer>)buffer;
    NSUInteger alloc_sz = [b allocatedSize];
    [dev_box->rset removeAllocation:b];
    dev_box->residency_dirty = true;
    dev_box->pending_removes++;
    if (dev_box->pending_removes >= 64 || alloc_sz >= (1ULL << 20)) {
        dev_box_flush_residency_locked(dev_box);
    }
    os_unfair_lock_unlock(&dev_box->lock);

    @autoreleasepool {
        id<MTLBuffer> buf = (id<MTLBuffer>)CFBridgingRelease(buffer);
        (void)buf;
    }
}

void *refract_metal_buffer_contents(RefractMetalBuffer buffer) {
    if (buffer == NULL) {
        return NULL;
    }
    id<MTLBuffer> buf = (__bridge id<MTLBuffer>)buffer;
    if ([buf storageMode] != MTLStorageModeShared) {
        return NULL;
    }
    return [buf contents];
}

uint64_t refract_metal_buffer_length(RefractMetalBuffer buffer) {
    if (buffer == NULL) {
        return 0;
    }
    id<MTLBuffer> buf = (__bridge id<MTLBuffer>)buffer;
    return (uint64_t)[buf length];
}

uint64_t refract_metal_buffer_allocated_size(RefractMetalBuffer buffer) {
    if (buffer == NULL) {
        return 0;
    }
    id<MTLBuffer> buf = (__bridge id<MTLBuffer>)buffer;
    return (uint64_t)[buf allocatedSize];
}

uint64_t refract_metal_buffer_gpu_address(RefractMetalBuffer buffer) {
    if (buffer == NULL) {
        return 0;
    }
    id<MTLBuffer> buf = (__bridge id<MTLBuffer>)buffer;
    return [buf gpuAddress];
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
        RefractDeviceBox *dev_box = (RefractDeviceBox *)device;
        dispatch_data_t data = dispatch_data_create(
            bytes,
            length,
            dispatch_get_global_queue(QOS_CLASS_DEFAULT, 0),
            DISPATCH_DATA_DESTRUCTOR_DEFAULT
        );
        NSError *err = nil;
        id<MTLLibrary> lib = [dev_box->dev newLibraryWithData:data error:&err];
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
        RefractDeviceBox *dev_box = (RefractDeviceBox *)device;
        NSString *ns_path = [NSString stringWithUTF8String:path];
        if (ns_path == nil) {
            return NULL;
        }
        NSURL *url = [NSURL fileURLWithPath:ns_path];
        NSError *err = nil;
        id<MTLLibrary> lib = [dev_box->dev newLibraryWithURL:url error:&err];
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
        RefractDeviceBox *dev_box = (RefractDeviceBox *)device;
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
        id<MTLComputePipelineState> pipe = [dev_box->dev newComputePipelineStateWithFunction:fn error:&err];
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
    id<MTLComputePipelineState> pipe = (__bridge id<MTLComputePipelineState>)pipeline;
    out_info->max_total_threads_per_threadgroup = (uint64_t)[pipe maxTotalThreadsPerThreadgroup];
    out_info->thread_execution_width = (uint64_t)[pipe threadExecutionWidth];
    out_info->static_threadgroup_memory_length = (uint64_t)[pipe staticThreadgroupMemoryLength];
    return true;
}

RefractMetalCommandBuffer refract_metal_cmd_create(RefractMetalQueue queue) {
    if (queue == NULL) {
        return NULL;
    }
    RefractQueueBox *qbox = (RefractQueueBox *)queue;
    RefractDeviceBox *dev_box = qbox->dev_box;

    os_unfair_lock_lock(&qbox->lock);
    uint64_t completed_val = [qbox->event signaledValue];
    RefractMTL4Slot *chosen = NULL;
    for (size_t i = 0; i < qbox->slot_count; i++) {
        RefractMTL4Slot *s = qbox->slots[i];
        if (!s->in_use_by_caller) {
            if (!s->committed ||
                (atomic_load_explicit(&s->feedback_done, memory_order_acquire) &&
                 completed_val >= s->signal_value)) {
                chosen = s;
                chosen->in_use_by_caller = true;
                break;
            }
        }
    }
    os_unfair_lock_unlock(&qbox->lock);

    if (chosen != NULL) {
        slot_reset_for_reuse(chosen);
    } else {
        chosen = slot_create(qbox);
        if (chosen == NULL) {
            return NULL;
        }
        chosen->in_use_by_caller = true;
        os_unfair_lock_lock(&qbox->lock);
        if (qbox->slot_count == qbox->slot_cap) {
            size_t new_cap = qbox->slot_cap == 0 ? 4 : qbox->slot_cap * 2;
            RefractMTL4Slot **grown =
                (RefractMTL4Slot **)realloc(qbox->slots, new_cap * sizeof(RefractMTL4Slot *));
            if (grown == NULL) {
                os_unfair_lock_unlock(&qbox->lock);
                slot_destroy(chosen);
                return NULL;
            }
            qbox->slots = grown;
            qbox->slot_cap = new_cap;
        }
        qbox->slots[qbox->slot_count++] = chosen;
        os_unfair_lock_unlock(&qbox->lock);
    }

    os_unfair_lock_lock(&dev_box->lock);
    dev_box->active_cmd_count++;
    os_unfair_lock_unlock(&dev_box->lock);

    [chosen->cb beginCommandBufferWithAllocator:chosen->allocator];
    chosen->begun = true;
    chosen->ended = false;
    return (RefractMetalCommandBuffer)chosen;
}

void refract_metal_cmd_release(RefractMetalCommandBuffer cmd) {
    if (cmd == NULL) {
        return;
    }
    RefractMTL4Slot *slot = (RefractMTL4Slot *)cmd;
    RefractQueueBox *qbox = slot->queue_box;
    RefractDeviceBox *dev_box = qbox->dev_box;

    bool decrement_here = false;
    if (slot->begun && !slot->ended) {
        [slot->cb endCommandBuffer];
        slot->ended = true;
    }
    if (!slot->committed) {
        decrement_here = true;
    }

    os_unfair_lock_lock(&qbox->lock);
    slot->in_use_by_caller = false;
    os_unfair_lock_unlock(&qbox->lock);

    if (decrement_here) {
        dev_box_decrement_active_cmd(dev_box);
    }
}

static RefractMetalComputeEncoder begin_compute_internal(RefractMetalCommandBuffer cmd, bool concurrent) {
    if (cmd == NULL) {
        return NULL;
    }
    @autoreleasepool {
        RefractMTL4Slot *slot = (RefractMTL4Slot *)cmd;
        id<MTL4ComputeCommandEncoder> enc = [slot->cb computeCommandEncoder];
        if (enc == nil) {
            return NULL;
        }
        [enc barrierAfterQueueStages:(MTLStageDispatch | MTLStageBlit)
                        beforeStages:MTLStageDispatch
                   visibilityOptions:MTL4VisibilityOptionDevice];
        [enc setArgumentTable:slot->arg_table];

        slot->enc_ref = (void *)CFBridgingRetain(enc);
        slot->enc = enc;
        if (slot->set_pipe_fn == NULL) {
            NSObject *enc_obj = (NSObject *)enc;
            slot->set_pipe_fn = (RefractSetPipeFn)[enc_obj
                methodForSelector:@selector(setComputePipelineState:)];
            slot->dispatch_threads_fn = (RefractDispatchSizeFn)[enc_obj
                methodForSelector:@selector(dispatchThreads:threadsPerThreadgroup:)];
            slot->dispatch_tg_fn = (RefractDispatchSizeFn)[enc_obj
                methodForSelector:@selector(dispatchThreadgroups:threadsPerThreadgroup:)];
            slot->barrier_fn = (RefractEncoderBarrierFn)[enc_obj
                methodForSelector:@selector(barrierAfterEncoderStages:beforeEncoderStages:visibilityOptions:)];
        }
        slot->last_pipe = NULL;
        slot->bound_mask = 0;
        slot->dispatch_count = 0;
        slot->is_concurrent = concurrent;
        return (RefractMetalComputeEncoder)slot;
    }
}

RefractMetalComputeEncoder refract_metal_cmd_begin_compute(RefractMetalCommandBuffer cmd) {
    return begin_compute_internal(cmd, false);
}

RefractMetalComputeEncoder refract_metal_cmd_begin_compute_concurrent(RefractMetalCommandBuffer cmd) {
    return begin_compute_internal(cmd, true);
}

void refract_metal_compute_memory_barrier(RefractMetalComputeEncoder encoder) {
    if (encoder == NULL) {
        return;
    }
    RefractMTL4Slot *slot = (RefractMTL4Slot *)encoder;
    slot->barrier_fn(
        slot->enc,
        @selector(barrierAfterEncoderStages:beforeEncoderStages:visibilityOptions:),
        MTLStageDispatch,
        MTLStageDispatch,
        MTL4VisibilityOptionDevice
    );
}

static uint64_t slot_stage_bytes(RefractMTL4Slot *slot, const void *data, size_t len) {
    size_t aligned = (len + 15ULL) & ~15ULL;
    if (slot->const_offset + aligned > slot->const_cap) {
        // Move current buffer to overflow list (kept resident until CB completes) and allocate larger buffer.
        if (slot->overflow_count == slot->overflow_cap) {
            size_t new_cap = slot->overflow_cap == 0 ? 4 : slot->overflow_cap * 2;
            void **grown = (void **)realloc(slot->overflow_bufs, new_cap * sizeof(void *));
            if (grown == NULL) {
                return 0;
            }
            slot->overflow_bufs = grown;
            slot->overflow_cap = new_cap;
        }
        if (slot->const_buf_ref != NULL) {
            slot->overflow_bufs[slot->overflow_count++] = slot->const_buf_ref;
            slot->const_buf_ref = NULL;
            slot->const_buf = nil;
        }
        size_t next_cap = slot->const_cap * 2;
        if (next_cap < aligned) {
            next_cap = aligned;
        }
        if (!slot_alloc_const_buffer(slot, next_cap)) {
            return 0;
        }
    }
    size_t off = slot->const_offset;
    memcpy(slot->const_cpu_ptr + off, data, len);
    slot->const_offset = off + aligned;
    return slot->const_gpu_addr + (uint64_t)off;
}

static inline void bind_compute_args(
    RefractMTL4Slot *slot,
    RefractMetalPipeline pipeline,
    const RefractMetalBufferBinding *buffers,
    size_t buffer_count,
    const RefractMetalBytesBinding *bytes_bindings,
    size_t bytes_count
) {
    id<MTL4ComputeCommandEncoder> enc = slot->enc;
    id<MTL4ArgumentTable> arg_table = slot->arg_table;

    if (!slot->is_concurrent && slot->dispatch_count > 0) {
        slot->barrier_fn(
            enc,
            @selector(barrierAfterEncoderStages:beforeEncoderStages:visibilityOptions:),
            MTLStageDispatch,
            MTLStageDispatch,
            MTL4VisibilityOptionDevice
        );
    }
    if (slot->last_pipe != pipeline) {
        id<MTLComputePipelineState> pipe = (__bridge id<MTLComputePipelineState>)pipeline;
        slot->set_pipe_fn(enc, @selector(setComputePipelineState:), pipe);
        slot->last_pipe = pipeline;
    }

    RefractSetAddressFn set_addr = slot->set_address_fn;
    for (size_t i = 0; i < buffer_count; i++) {
        uint32_t idx = buffers[i].index;
        uint64_t addr = buffers[i].gpu_address;
        uint32_t bit = 1u << idx;
        if ((slot->bound_mask & bit) == 0 || slot->bound_addr[idx] != addr) {
            set_addr(arg_table, @selector(setAddress:atIndex:), (MTLGPUAddress)addr, (NSUInteger)idx);
            slot->bound_addr[idx] = addr;
            slot->bound_mask |= bit;
        }
    }

    for (size_t i = 0; i < bytes_count; i++) {
        uint32_t idx = bytes_bindings[i].index;
        uint64_t addr = slot_stage_bytes(slot, bytes_bindings[i].data, (size_t)bytes_bindings[i].length);
        set_addr(arg_table, @selector(setAddress:atIndex:), (MTLGPUAddress)addr, (NSUInteger)idx);
        slot->bound_addr[idx] = addr;
        slot->bound_mask |= (1u << idx);
    }

    slot->dispatch_count++;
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
    RefractMTL4Slot *slot = (RefractMTL4Slot *)encoder;
    bind_compute_args(slot, pipeline, buffers, buffer_count, bytes_bindings, bytes_count);
    MTLSize grid = MTLSizeMake((NSUInteger)grid_x, (NSUInteger)grid_y, (NSUInteger)grid_z);
    MTLSize tg = MTLSizeMake((NSUInteger)tg_x, (NSUInteger)tg_y, (NSUInteger)tg_z);
    slot->dispatch_threads_fn(
        slot->enc,
        @selector(dispatchThreads:threadsPerThreadgroup:),
        grid,
        tg
    );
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
    RefractMTL4Slot *slot = (RefractMTL4Slot *)encoder;
    bind_compute_args(slot, pipeline, buffers, buffer_count, bytes_bindings, bytes_count);
    MTLSize grid = MTLSizeMake((NSUInteger)tg_grid_x, (NSUInteger)tg_grid_y, (NSUInteger)tg_grid_z);
    MTLSize tg = MTLSizeMake((NSUInteger)tg_x, (NSUInteger)tg_y, (NSUInteger)tg_z);
    slot->dispatch_tg_fn(
        slot->enc,
        @selector(dispatchThreadgroups:threadsPerThreadgroup:),
        grid,
        tg
    );
}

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
) {
    (void)indirect_buffer;
    (void)indirect_offset;
    RefractMTL4Slot *slot = (RefractMTL4Slot *)encoder;
    bind_compute_args(slot, pipeline, buffers, buffer_count, bytes_bindings, bytes_count);
    MTLSize tg = MTLSizeMake((NSUInteger)tg_x, (NSUInteger)tg_y, (NSUInteger)tg_z);
    [slot->enc dispatchThreadgroupsWithIndirectBuffer:(MTLGPUAddress)indirect_gpu_address
                                threadsPerThreadgroup:tg];
}

void refract_metal_compute_end(RefractMetalComputeEncoder encoder) {
    if (encoder == NULL) {
        return;
    }
    RefractMTL4Slot *slot = (RefractMTL4Slot *)encoder;
    @autoreleasepool {
        if (slot->enc_ref != NULL) {
            id<MTL4ComputeCommandEncoder> enc =
                (id<MTL4ComputeCommandEncoder>)CFBridgingRelease(slot->enc_ref);
            [enc endEncoding];
            slot->enc_ref = NULL;
            slot->enc = nil;
        }
    }
}

static void encode_blit_copy_chunks(
    id<MTL4ComputeCommandEncoder> enc,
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
        [enc copyFromBuffer:src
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
        RefractMTL4Slot *slot = (RefractMTL4Slot *)cmd;
        id<MTL4ComputeCommandEncoder> enc = [slot->cb computeCommandEncoder];
        if (enc == nil) {
            return NULL;
        }
        [enc barrierAfterQueueStages:(MTLStageDispatch | MTLStageBlit)
                        beforeStages:MTLStageBlit
                   visibilityOptions:MTL4VisibilityOptionDevice];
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
    id<MTL4ComputeCommandEncoder> enc = (__bridge id<MTL4ComputeCommandEncoder>)encoder;
    id<MTLBuffer> s = (__bridge id<MTLBuffer>)src;
    id<MTLBuffer> d = (__bridge id<MTLBuffer>)dst;
    encode_blit_copy_chunks(enc, s, src_offset, d, dst_offset, size);
    return true;
}

void refract_metal_blit_end(RefractMetalBlitEncoder encoder) {
    if (encoder == NULL) {
        return;
    }
    @autoreleasepool {
        id<MTL4ComputeCommandEncoder> enc =
            (id<MTL4ComputeCommandEncoder>)CFBridgingRelease(encoder);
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
        RefractMTL4Slot *slot = (RefractMTL4Slot *)cmd;
        id<MTLBuffer> s = (__bridge id<MTLBuffer>)src;
        id<MTLBuffer> d = (__bridge id<MTLBuffer>)dst;
        id<MTL4ComputeCommandEncoder> enc = [slot->cb computeCommandEncoder];
        if (enc == nil) {
            return false;
        }
        [enc barrierAfterQueueStages:(MTLStageDispatch | MTLStageBlit)
                        beforeStages:MTLStageBlit
                   visibilityOptions:MTL4VisibilityOptionDevice];
        encode_blit_copy_chunks(enc, s, src_offset, d, dst_offset, size);
        [enc endEncoding];
        return true;
    }
}

bool refract_metal_cmd_commit(RefractMetalCommandBuffer cmd) {
    if (cmd == NULL) {
        return false;
    }
    @autoreleasepool {
        RefractMTL4Slot *slot = (RefractMTL4Slot *)cmd;
        RefractQueueBox *qbox = slot->queue_box;
        RefractDeviceBox *dev_box = qbox->dev_box;

        if (slot->begun && !slot->ended) {
            [slot->cb endCommandBuffer];
            slot->ended = true;
        }

        os_unfair_lock_lock(&dev_box->lock);
        dev_box_flush_residency_locked(dev_box);
        os_unfair_lock_unlock(&dev_box->lock);

        os_unfair_lock_lock(&qbox->lock);
        uint64_t sig_val = ++qbox->next_event_val;
        slot->signal_value = sig_val;
        slot->gpu_start_s = 0.0;
        slot->gpu_end_s = 0.0;
        if (slot->feedback_err_ref != NULL) {
            NSError *old_e = (NSError *)CFBridgingRelease(slot->feedback_err_ref);
            (void)old_e;
            slot->feedback_err_ref = NULL;
        }
        atomic_store_explicit(&slot->feedback_done, false, memory_order_release);

        MTL4CommitOptions *opts = [[MTL4CommitOptions alloc] init];
        [opts addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
            dev_box_decrement_active_cmd(dev_box);
            pthread_mutex_lock(&slot->fb_mutex);
            slot->gpu_start_s = fb.GPUStartTime;
            slot->gpu_end_s = fb.GPUEndTime;
            NSError *err = fb.error;
            if (err != nil) {
                slot->feedback_err_ref = (void *)CFBridgingRetain(err);
            }
            atomic_store_explicit(&slot->feedback_done, true, memory_order_release);
            pthread_cond_broadcast(&slot->fb_cond);
            pthread_mutex_unlock(&slot->fb_mutex);
        }];

        id<MTL4CommandBuffer> cb = slot->cb;
        [qbox->q4 commit:&cb count:1 options:opts];
        [qbox->q4 signalEvent:qbox->event value:sig_val];
        slot->committed = true;
        os_unfair_lock_unlock(&qbox->lock);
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
        RefractMTL4Slot *slot = (RefractMTL4Slot *)cmd;
        slot_wait_feedback(slot);

        NSError *err = (slot->feedback_err_ref != NULL)
            ? (__bridge NSError *)slot->feedback_err_ref
            : nil;
        if (out_timing != NULL) {
            out_timing->kernel_start_s = 0.0;
            out_timing->kernel_end_s = 0.0;
            out_timing->gpu_start_s = slot->gpu_start_s;
            out_timing->gpu_end_s = slot->gpu_end_s;
            out_timing->status = (err == nil)
                ? (int32_t)MTLCommandBufferStatusCompleted
                : (int32_t)MTLCommandBufferStatusError;
        }
        if (err != nil) {
            write_error_string(err, err_buf, err_buf_len);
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
