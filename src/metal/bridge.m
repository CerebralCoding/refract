#import "bridge.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <dispatch/dispatch.h>
#import <mach/mach.h>
#import <mach/mach_host.h>
#import <os/lock.h>
#include <errno.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <time.h>
#include <unistd.h>

#define REFRACT_MTL4_CONST_INIT_CAP (1024ULL * 1024ULL)
#define REFRACT_RESIDENCY_LONG_LIVED_MIN_BYTES (1024ULL * 1024ULL)
#define REFRACT_RESIDENCY_FLUSH_REMOVE_COUNT 64U
#define REFRACT_RESIDENCY_FLUSH_REMOVE_BYTES (64ULL * 1024ULL * 1024ULL)
#define REFRACT_RESIDENCY_KEEPALIVE_SEC 1
#define REFRACT_GIB (1024ULL * 1024ULL * 1024ULL)
#define REFRACT_MIB (1024ULL * 1024ULL)

typedef void (*RefractSetAddressFn)(__unsafe_unretained id, SEL, MTLGPUAddress, NSUInteger);
typedef void (*RefractSetPipeFn)(__unsafe_unretained id, SEL, __unsafe_unretained id<MTLComputePipelineState>);
typedef void (*RefractDispatchSizeFn)(__unsafe_unretained id, SEL, MTLSize, MTLSize);
typedef void (*RefractDispatchIndirectFn)(__unsafe_unretained id, SEL, MTLGPUAddress, MTLSize);
typedef void (*RefractEncoderBarrierFn)(__unsafe_unretained id, SEL, MTLStages, MTLStages, MTL4VisibilityOptions);
typedef void (*RefractVoidFn)(__unsafe_unretained id, SEL);
typedef void (*RefractBeginCbFn)(__unsafe_unretained id, SEL, __unsafe_unretained id<MTL4CommandAllocator>);
typedef void (*RefractSetArgTableFn)(__unsafe_unretained id, SEL, __unsafe_unretained id<MTL4ArgumentTable>);
typedef void (*RefractQueueCommitFn)(__unsafe_unretained id, SEL, const id<MTL4CommandBuffer> __unsafe_unretained *, NSUInteger);
typedef void (*RefractQueueSignalEventFn)(__unsafe_unretained id, SEL, __unsafe_unretained id<MTLEvent>, uint64_t);
typedef id<MTL4ComputeCommandEncoder> (*RefractBeginComputeEncFn)(__unsafe_unretained id, SEL);
typedef BOOL (*RefractWaitEventFn)(__unsafe_unretained id, SEL, uint64_t, uint64_t);
typedef uint64_t (*RefractSignaledValueFn)(__unsafe_unretained id, SEL);

typedef struct RefractQueueBox RefractQueueBox;

typedef enum RefractTapeOpKind {
    REFRACT_TAPE_MEM_BARRIER = 0,
    REFRACT_TAPE_EXEC_BARRIER = 1,
    REFRACT_TAPE_BLIT_BARRIER = 2,
    REFRACT_TAPE_DISPATCH_THREADS = 3,
    REFRACT_TAPE_DISPATCH_TG = 4,
    REFRACT_TAPE_DISPATCH_INDIRECT = 5,
    REFRACT_TAPE_FILL_BUFFER = 6,
    REFRACT_TAPE_COPY_BUFFER = 7,
} RefractTapeOpKind;

typedef struct RefractTapeBind {
    uint64_t gpu_addr;
    uint32_t index;
    uint32_t _pad;
} RefractTapeBind;

typedef struct RefractTapeOp {
    RefractMetalPipeline pipe; // NULL if unchanged from previous op; src/dst buf for COPY/FILL
    void *aux_buf;             // dst buf for COPY_BUFFER
    uint64_t gx;               // grid_x / tg_grid_x / indirect_gpu_addr / offset
    uint64_t gy;
    uint64_t gz;
    uint32_t tx;
    uint32_t ty;
    uint32_t tz;
    uint32_t bind_off;
    uint16_t bind_cnt;
    uint8_t kind;
    uint8_t _pad;
} RefractTapeOp;

typedef struct RefractLibraryBox {
    void *lib_ref;
    __unsafe_unretained id<MTLLibrary> lib;
    void *fn_names_ref;
    __unsafe_unretained NSSet<NSString *> *fn_names;
} RefractLibraryBox;

static RefractMetalLibrary library_box_create(id<MTLLibrary> lib) {
    if (lib == nil) {
        return NULL;
    }
    RefractLibraryBox *lbox = (RefractLibraryBox *)calloc(1, sizeof(RefractLibraryBox));
    if (lbox == NULL) {
        return NULL;
    }
    NSSet<NSString *> *fn_names = [NSSet setWithArray:[lib functionNames]];
    lbox->lib_ref = (void *)CFBridgingRetain(lib);
    lbox->lib = lib;
    if (fn_names != nil) {
        lbox->fn_names_ref = (void *)CFBridgingRetain(fn_names);
        lbox->fn_names = fn_names;
    }
    return (RefractMetalLibrary)lbox;
}

typedef struct RefractLongAllocEntry {
    __unsafe_unretained id<MTLAllocation> alloc;
    uint64_t alloc_bytes;
} RefractLongAllocEntry;

typedef struct RefractDeviceBox {
    void *dev_ref;
    __unsafe_unretained id<MTLDevice> dev;

    // Three-tier residency sets:
    // - long_rset: wired long-lived allocations (model weights & early allocations) capped at
    //   `wired_limit_bytes`, kept wired by periodic 1s requestResidency keepalive; never
    //   re-committed on transient churn.
    // - overflow_rset: unwired long-lived allocations beyond `wired_limit_bytes`; attached to
    //   every MTL4 queue for valid GPU addresses on demand, never calls requestResidency, and
    //   never re-committed on transient churn.
    // - transient_rset: small/scratch/staging/shared/slot-const allocations; attached to every
    //   MTL4 queue for on-demand residency without permanent OS wiring.
    void *long_rset_ref;
    __unsafe_unretained id<MTLResidencySet> long_rset;
    void *overflow_rset_ref;
    __unsafe_unretained id<MTLResidencySet> overflow_rset;
    os_unfair_lock long_lock;
    _Atomic bool long_dirty;
    bool long_rset_dirty;
    bool overflow_rset_dirty;
    bool long_has_pending_adds;
    bool long_residency_requested;
    uint32_t long_pending_removes;
    uint64_t long_pending_remove_bytes;
    uint64_t long_committed_count;
    uint64_t wired_limit_bytes;
    uint64_t long_tracked_bytes;
    uint64_t overflow_tracked_bytes;
    RefractLongAllocEntry *long_entries;
    size_t long_entry_count;
    size_t long_entry_cap;
    RefractLongAllocEntry *overflow_entries;
    size_t overflow_entry_count;
    size_t overflow_entry_cap;
    _Atomic uint64_t long_commit_count;

    void *transient_rset_ref;
    __unsafe_unretained id<MTLResidencySet> transient_rset;
    os_unfair_lock transient_lock;
    _Atomic bool transient_dirty;
    uint32_t transient_pending_removes;
    uint64_t transient_pending_remove_bytes;
    _Atomic uint64_t transient_commit_count;

    // 1-second background residency keepalive thread for long_rset.
    pthread_t keepalive_thread;
    pthread_mutex_t keepalive_mutex;
    pthread_cond_t keepalive_cond;
    bool keepalive_running;
    bool keepalive_stop;
    _Atomic uint64_t keepalive_renew_count;

    // Native Metal 4 compiler + optional binary archive capture/lookup.
    os_unfair_lock compiler_lock;
    void *compiler_ref;
    __unsafe_unretained id<MTL4Compiler> compiler;
    void *serializer_ref;
    __unsafe_unretained id<MTL4PipelineDataSetSerializer> serializer;
    void *lookup_archive_ref;
    __unsafe_unretained id<MTL4Archive> lookup_archive;

    // Queue registry & deferred buffer release list.
    // Strict lock order: lock -> qbox->lock; lock -> transient_lock; lock -> long_lock.
    os_unfair_lock lock;
    _Atomic bool has_deferred_bufs;
    _Atomic uint32_t active_cmd_count;
    void **deferred_bufs;
    size_t deferred_count;
    size_t deferred_cap;
    RefractQueueBox **queues;
    size_t queue_count;
    size_t queue_cap;
} RefractDeviceBox;

typedef struct RefractMTL4Slot {
    RefractQueueBox *queue_box;
    void *allocator_ref;
    __unsafe_unretained id<MTL4CommandAllocator> allocator;
    RefractVoidFn allocator_reset_fn;
    void *cb_ref;
    __unsafe_unretained id<MTL4CommandBuffer> cb;
    RefractBeginCbFn cb_begin_fn;
    RefractVoidFn cb_end_fn;
    RefractBeginComputeEncFn cb_compute_enc_fn;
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
    RefractDispatchIndirectFn dispatch_tg_indirect_fn;
    RefractEncoderBarrierFn barrier_fn;
    RefractEncoderBarrierFn queue_barrier_fn;
    RefractSetArgTableFn set_arg_table_fn;
    RefractVoidFn enc_end_fn;
    RefractMetalPipeline last_pipe;
    uint64_t bound_addr[31];
    uint32_t bound_const_len[31];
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
    _Atomic bool active_counted;
    bool has_feedback;
    bool in_use_by_caller;
    bool begun;
    bool ended;
    bool committed;
    bool is_reusable;

    // Flat pre-deduplicated dispatch tape for reusable command buffers
    RefractTapeOp *tape;
    size_t tape_count;
    size_t tape_cap;
    RefractTapeBind *tape_binds;
    size_t tape_bind_count;
    size_t tape_bind_cap;
} RefractMTL4Slot;

struct RefractQueueBox {
    RefractDeviceBox *dev_box;
    void *q4_ref;
    __unsafe_unretained id<MTL4CommandQueue> q4;
    RefractQueueCommitFn commit_fn;
    RefractQueueSignalEventFn signal_event_fn;
    RefractQueueSignalEventFn wait_q_event_fn;
    void *event_ref;
    __unsafe_unretained id<MTLSharedEvent> event;
    RefractSignaledValueFn signaled_value_fn;
    RefractWaitEventFn wait_event_fn;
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
    if (msg == NULL || msg[0] == '\0') {
        msg = [[error description] UTF8String];
    }
    if (msg == NULL) {
        err_buf[0] = '\0';
        return;
    }
    strlcpy(err_buf, msg, err_buf_len);
}

static void query_host_memory_for_device(id<MTLDevice> dev, RefractMetalHostMemoryInfo *out_info) {
    memset(out_info, 0, sizeof(*out_info));
    uint64_t total_ram = 0;
    size_t sz = sizeof(total_ram);
    if (sysctlbyname("hw.memsize", &total_ram, &sz, NULL, 0) != 0) {
        total_ram = 0;
    }

    uint64_t available_ram = 0;
    vm_size_t page_size = 0;
    host_page_size(mach_host_self(), &page_size);
    vm_statistics64_data_t vm_stat;
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t)&vm_stat, &count) == KERN_SUCCESS &&
        page_size > 0) {
        uint64_t ps = (uint64_t)page_size;
        uint64_t wired = (uint64_t)vm_stat.wire_count * ps;
        uint64_t anon_pages = (vm_stat.internal_page_count > vm_stat.purgeable_count)
            ? (vm_stat.internal_page_count - vm_stat.purgeable_count)
            : 0;
        uint64_t anon = anon_pages * ps;
        uint64_t compressed = (uint64_t)vm_stat.compressor_page_count * ps;
        uint64_t used = wired + anon + compressed;
        if (total_ram > used) {
            available_ram = total_ram - used;
        }
    }

    uint64_t os_reserve = 4ULL * REFRACT_GIB;
    if (total_ram > 0) {
        if (total_ram <= 24ULL * REFRACT_GIB) {
            uint64_t quarter = total_ram / 4ULL;
            os_reserve = (quarter > 4ULL * REFRACT_GIB) ? quarter : (4ULL * REFRACT_GIB);
        } else {
            uint64_t eighth = total_ram / 8ULL;
            if (eighth < 4ULL * REFRACT_GIB) {
                os_reserve = 4ULL * REFRACT_GIB;
            } else if (eighth > 16ULL * REFRACT_GIB) {
                os_reserve = 16ULL * REFRACT_GIB;
            } else {
                os_reserve = eighth;
            }
        }
    }

    uint64_t rec_ws = (dev != nil) ? (uint64_t)[dev recommendedMaxWorkingSetSize] : 0;
    uint64_t default_wired = (rec_ws * 85ULL) / 100ULL;
    if (total_ram > os_reserve) {
        uint64_t ram_cap = total_ram - os_reserve;
        if (default_wired == 0 || ram_cap < default_wired) {
            default_wired = ram_cap;
        }
    }
    if (rec_ws > 0 && default_wired > rec_ws) {
        default_wired = rec_ws;
    }

    out_info->total_ram_bytes = total_ram;
    out_info->available_ram_bytes = available_ram;
    out_info->os_reserve_bytes = os_reserve;
    out_info->recommended_working_set_bytes = rec_ws;
    out_info->default_wired_limit_bytes = default_wired;
}

static uint64_t parse_initial_wired_limit(id<MTLDevice> dev) {
    RefractMetalHostMemoryInfo info;
    query_host_memory_for_device(dev, &info);
    // Default to 0 (unwired on-demand residency via `refract.long_unwired` attached to every
    // MTL4CommandQueue) so models stay pageable under macOS memory pressure like mlx-serve.
    // Callers can opt into hard wired pinning via `REFRACT_WIRED_LIMIT_MB` or `--wired-limit-mb`.
    uint64_t limit = 0;

    const char *env_val = getenv("REFRACT_WIRED_LIMIT_MB");
    if (env_val != NULL && env_val[0] != '\0') {
        char *end = NULL;
        errno = 0;
        unsigned long long mb = strtoull(env_val, &end, 10);
        if (errno == 0 && end != env_val) {
            if (mb == 0) {
                return 0;
            }
            uint64_t bytes = (uint64_t)mb * REFRACT_MIB;
            if (info.recommended_working_set_bytes > 0 && bytes > info.recommended_working_set_bytes) {
                bytes = info.recommended_working_set_bytes;
            }
            return bytes;
        }
    }
    return limit;
}

static bool alloc_list_push(
    RefractLongAllocEntry **list,
    size_t *count,
    size_t *cap,
    id<MTLAllocation> alloc,
    uint64_t alloc_bytes
) {
    if (*count == *cap) {
        size_t new_cap = (*cap == 0) ? 256 : (*cap * 2);
        RefractLongAllocEntry *grown =
            (RefractLongAllocEntry *)realloc(*list, new_cap * sizeof(RefractLongAllocEntry));
        if (grown == NULL) {
            return false;
        }
        *list = grown;
        *cap = new_cap;
    }
    (*list)[(*count)++] = (RefractLongAllocEntry){ .alloc = alloc, .alloc_bytes = alloc_bytes };
    return true;
}

static bool alloc_list_remove(
    RefractLongAllocEntry *list,
    size_t *count,
    id<MTLAllocation> alloc,
    uint64_t *out_bytes
) {
    for (size_t i = *count; i > 0; i--) {
        if (list[i - 1].alloc == alloc) {
            if (out_bytes != NULL) {
                *out_bytes = list[i - 1].alloc_bytes;
            }
            // Preserve insertion order so oldest allocations (weights) stay at the front.
            size_t tail = *count - i;
            if (tail > 0) {
                memmove(&list[i - 1], &list[i], tail * sizeof(RefractLongAllocEntry));
            }
            (*count)--;
            return true;
        }
    }
    return false;
}

static void dev_box_flush_long_residency_locked(RefractDeviceBox *dev_box) {
    if (!atomic_load_explicit(&dev_box->long_dirty, memory_order_relaxed)) {
        return;
    }
    bool did_long_commit = false;
    @autoreleasepool {
        if (dev_box->long_rset != nil && dev_box->long_rset_dirty) {
            bool had_adds = dev_box->long_has_pending_adds;
            [dev_box->long_rset commit];
            dev_box->long_committed_count = (uint64_t)[dev_box->long_rset allocationCount];
            if (dev_box->wired_limit_bytes == 0 || dev_box->long_committed_count == 0) {
                if (dev_box->long_residency_requested) {
                    [dev_box->long_rset endResidency];
                    dev_box->long_residency_requested = false;
                }
            } else if (had_adds || !dev_box->long_residency_requested) {
                [dev_box->long_rset requestResidency];
                dev_box->long_residency_requested = true;
            }
            dev_box->long_rset_dirty = false;
            did_long_commit = true;
        }
        if (dev_box->overflow_rset != nil && dev_box->overflow_rset_dirty) {
            [dev_box->overflow_rset commit];
            dev_box->overflow_rset_dirty = false;
            did_long_commit = true;
        }
    }
    atomic_store_explicit(&dev_box->long_dirty, false, memory_order_release);
    dev_box->long_has_pending_adds = false;
    dev_box->long_pending_removes = 0;
    dev_box->long_pending_remove_bytes = 0;
    if (did_long_commit) {
        atomic_fetch_add_explicit(&dev_box->long_commit_count, 1, memory_order_relaxed);
    }
}

static void dev_box_flush_transient_residency_locked(RefractDeviceBox *dev_box) {
    if (dev_box->transient_rset != nil && atomic_load_explicit(&dev_box->transient_dirty, memory_order_relaxed)) {
        @autoreleasepool {
            [dev_box->transient_rset commit];
        }
        atomic_store_explicit(&dev_box->transient_dirty, false, memory_order_release);
        dev_box->transient_pending_removes = 0;
        dev_box->transient_pending_remove_bytes = 0;
        atomic_fetch_add_explicit(&dev_box->transient_commit_count, 1, memory_order_relaxed);
    }
}

static void *refract_residency_keepalive_main(void *arg) {
    RefractDeviceBox *box = (RefractDeviceBox *)arg;
    pthread_mutex_lock(&box->keepalive_mutex);
    while (!box->keepalive_stop) {
        os_unfair_lock_lock(&box->long_lock);
        uint64_t wired_lim = box->wired_limit_bytes;
        os_unfair_lock_unlock(&box->long_lock);

        if (wired_lim == 0) {
            (void)pthread_cond_wait(&box->keepalive_cond, &box->keepalive_mutex);
            continue;
        }

        struct timespec rel_ts;
        rel_ts.tv_sec = REFRACT_RESIDENCY_KEEPALIVE_SEC;
        rel_ts.tv_nsec = 0;
        (void)pthread_cond_timedwait_relative_np(&box->keepalive_cond, &box->keepalive_mutex, &rel_ts);
        if (box->keepalive_stop) {
            break;
        }
        pthread_mutex_unlock(&box->keepalive_mutex);

        os_unfair_lock_lock(&box->long_lock);
        if (box->long_rset != nil && box->long_committed_count > 0 && box->wired_limit_bytes > 0) {
            @autoreleasepool {
                [box->long_rset requestResidency];
            }
            box->long_residency_requested = true;
            atomic_fetch_add_explicit(&box->keepalive_renew_count, 1, memory_order_relaxed);
        }
        os_unfair_lock_unlock(&box->long_lock);

        pthread_mutex_lock(&box->keepalive_mutex);
    }
    pthread_mutex_unlock(&box->keepalive_mutex);
    return NULL;
}

static void dev_box_drain_deferred_locked(RefractDeviceBox *dev_box) {
    if (dev_box->deferred_count == 0) {
        atomic_store_explicit(&dev_box->has_deferred_bufs, false, memory_order_release);
        return;
    }
    void **to_free = dev_box->deferred_bufs;
    size_t count = dev_box->deferred_count;
    dev_box->deferred_bufs = NULL;
    dev_box->deferred_count = 0;
    dev_box->deferred_cap = 0;
    atomic_store_explicit(&dev_box->has_deferred_bufs, false, memory_order_release);

    void *stack_rem[64];
    void **long_rem = (count <= 64) ? stack_rem : (void **)malloc(count * sizeof(void *));
    size_t long_rem_count = 0;
    bool check_all_in_long = false;

    if (dev_box->transient_rset != nil) {
        os_unfair_lock_lock(&dev_box->transient_lock);
        bool removed_transient = false;
        for (size_t i = 0; i < count; i++) {
            __unsafe_unretained id<MTLBuffer> b = (__bridge id<MTLBuffer>)to_free[i];
            if ([dev_box->transient_rset containsAllocation:b]) {
                [dev_box->transient_rset removeAllocation:b];
                removed_transient = true;
            } else if (long_rem != NULL) {
                long_rem[long_rem_count++] = to_free[i];
            } else {
                check_all_in_long = true;
            }
        }
        if (removed_transient) {
            @autoreleasepool {
                [dev_box->transient_rset commit];
            }
            atomic_store_explicit(&dev_box->transient_dirty, false, memory_order_release);
            dev_box->transient_pending_removes = 0;
            dev_box->transient_pending_remove_bytes = 0;
            atomic_fetch_add_explicit(&dev_box->transient_commit_count, 1, memory_order_relaxed);
        }
        os_unfair_lock_unlock(&dev_box->transient_lock);
    } else {
        check_all_in_long = true;
    }

    if ((long_rem_count > 0 || check_all_in_long) &&
        (dev_box->long_rset != nil || dev_box->overflow_rset != nil)) {
        void **src_arr = check_all_in_long ? to_free : long_rem;
        size_t src_cnt = check_all_in_long ? count : long_rem_count;
        os_unfair_lock_lock(&dev_box->long_lock);
        bool removed_long = false;
        bool removed_overflow = false;
        for (size_t i = 0; i < src_cnt; i++) {
            __unsafe_unretained id<MTLBuffer> b = (__bridge id<MTLBuffer>)src_arr[i];
            if (dev_box->long_rset != nil && [dev_box->long_rset containsAllocation:b]) {
                [dev_box->long_rset removeAllocation:b];
                uint64_t rem_bytes = (uint64_t)[b allocatedSize];
                (void)alloc_list_remove(dev_box->long_entries, &dev_box->long_entry_count, b, &rem_bytes);
                if (dev_box->long_tracked_bytes >= rem_bytes) {
                    dev_box->long_tracked_bytes -= rem_bytes;
                } else {
                    dev_box->long_tracked_bytes = 0;
                }
                removed_long = true;
            } else if (dev_box->overflow_rset != nil && [dev_box->overflow_rset containsAllocation:b]) {
                [dev_box->overflow_rset removeAllocation:b];
                uint64_t rem_bytes = (uint64_t)[b allocatedSize];
                (void)alloc_list_remove(dev_box->overflow_entries, &dev_box->overflow_entry_count, b, &rem_bytes);
                if (dev_box->overflow_tracked_bytes >= rem_bytes) {
                    dev_box->overflow_tracked_bytes -= rem_bytes;
                } else {
                    dev_box->overflow_tracked_bytes = 0;
                }
                removed_overflow = true;
            }
        }
        if (removed_long || removed_overflow) {
            if (removed_long) {
                dev_box->long_rset_dirty = true;
            }
            if (removed_overflow) {
                dev_box->overflow_rset_dirty = true;
            }
            atomic_store_explicit(&dev_box->long_dirty, true, memory_order_release);
            dev_box_flush_long_residency_locked(dev_box);
        }
        os_unfair_lock_unlock(&dev_box->long_lock);
    }
    if (long_rem != stack_rem) {
        free(long_rem);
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

static void dev_box_add_residency_tier(
    RefractDeviceBox *dev_box,
    id<MTLAllocation> alloc,
    bool is_long_lived
) {
    if (alloc == nil) {
        return;
    }
    if (is_long_lived) {
        if (dev_box->long_rset == nil && dev_box->overflow_rset == nil) {
            return;
        }
        uint64_t alloc_sz = (uint64_t)[alloc allocatedSize];
        os_unfair_lock_lock(&dev_box->long_lock);
        bool fits_wired = (dev_box->long_rset != nil) &&
                          (dev_box->wired_limit_bytes > 0) &&
                          (alloc_sz <= dev_box->wired_limit_bytes) &&
                          (dev_box->long_tracked_bytes <= dev_box->wired_limit_bytes - alloc_sz);
        if (fits_wired) {
            [dev_box->long_rset addAllocation:alloc];
            (void)alloc_list_push(
                &dev_box->long_entries,
                &dev_box->long_entry_count,
                &dev_box->long_entry_cap,
                alloc,
                alloc_sz
            );
            dev_box->long_tracked_bytes += alloc_sz;
            dev_box->long_has_pending_adds = true;
            dev_box->long_rset_dirty = true;
            atomic_store_explicit(&dev_box->long_dirty, true, memory_order_release);
        } else if (dev_box->overflow_rset != nil) {
            [dev_box->overflow_rset addAllocation:alloc];
            (void)alloc_list_push(
                &dev_box->overflow_entries,
                &dev_box->overflow_entry_count,
                &dev_box->overflow_entry_cap,
                alloc,
                alloc_sz
            );
            dev_box->overflow_tracked_bytes += alloc_sz;
            dev_box->overflow_rset_dirty = true;
            atomic_store_explicit(&dev_box->long_dirty, true, memory_order_release);
        }
        os_unfair_lock_unlock(&dev_box->long_lock);
    } else {
        if (dev_box->transient_rset == nil) {
            return;
        }
        os_unfair_lock_lock(&dev_box->transient_lock);
        [dev_box->transient_rset addAllocation:alloc];
        atomic_store_explicit(&dev_box->transient_dirty, true, memory_order_release);
        os_unfair_lock_unlock(&dev_box->transient_lock);
    }
}

static void dev_box_remove_transient_residency_immediate(RefractDeviceBox *dev_box, id<MTLAllocation> alloc) {
    if (dev_box->transient_rset == nil || alloc == nil) {
        return;
    }
    os_unfair_lock_lock(&dev_box->transient_lock);
    [dev_box->transient_rset removeAllocation:alloc];
    atomic_store_explicit(&dev_box->transient_dirty, true, memory_order_release);
    dev_box->transient_pending_removes++;
    os_unfair_lock_unlock(&dev_box->transient_lock);
}

static uint32_t dev_box_sub_active_cmd_atomic(RefractDeviceBox *dev_box, uint32_t count) {
    uint32_t cur = atomic_load_explicit(&dev_box->active_cmd_count, memory_order_acquire);
    while (cur > 0) {
        uint32_t next = (cur > count) ? (cur - count) : 0;
        if (atomic_compare_exchange_weak_explicit(
                &dev_box->active_cmd_count, &cur, next, memory_order_acq_rel, memory_order_acquire)) {
            return next;
        }
    }
    return 0;
}

static void dev_box_decrement_active_cmd_n(RefractDeviceBox *dev_box, uint32_t count) {
    if (count == 0) {
        return;
    }
    uint32_t remaining = dev_box_sub_active_cmd_atomic(dev_box, count);
    if (__builtin_expect(
            remaining == 0 && atomic_load_explicit(&dev_box->has_deferred_bufs, memory_order_acquire), 0)) {
        os_unfair_lock_lock(&dev_box->lock);
        if (atomic_load_explicit(&dev_box->active_cmd_count, memory_order_acquire) == 0) {
            dev_box_drain_deferred_locked(dev_box);
        }
        os_unfair_lock_unlock(&dev_box->lock);
    }
}

// Strict lock order: dev_box->lock -> qbox->lock.
static void dev_box_reap_completed_locked(RefractDeviceBox *dev_box) {
    if (atomic_load_explicit(&dev_box->active_cmd_count, memory_order_acquire) == 0) {
        return;
    }
    uint32_t retired = 0;
    for (size_t qi = 0; qi < dev_box->queue_count; qi++) {
        RefractQueueBox *qbox = dev_box->queues[qi];
        os_unfair_lock_lock(&qbox->lock);
        uint64_t completed_val = qbox->signaled_value_fn(qbox->event, @selector(signaledValue));
        for (size_t si = 0; si < qbox->slot_count; si++) {
            RefractMTL4Slot *s = qbox->slots[si];
            if (s->committed && !s->has_feedback && completed_val >= s->signal_value) {
                if (atomic_exchange_explicit(&s->active_counted, false, memory_order_acq_rel)) {
                    retired++;
                }
            }
        }
        os_unfair_lock_unlock(&qbox->lock);
    }
    if (retired > 0) {
        if (dev_box_sub_active_cmd_atomic(dev_box, retired) == 0) {
            dev_box_drain_deferred_locked(dev_box);
        }
    }
}

static bool slot_alloc_const_buffer(RefractMTL4Slot *slot, size_t cap) {
    @autoreleasepool {
        RefractDeviceBox *dev_box = slot->queue_box->dev_box;
        MTLResourceOptions opts = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
        id<MTLBuffer> buf = [dev_box->dev newBufferWithLength:(NSUInteger)cap options:opts];
        if (buf == nil) {
            return false;
        }
        dev_box_add_residency_tier(dev_box, buf, false);
        slot->const_buf_ref = (void *)CFBridgingRetain(buf);
        slot->const_buf = buf;
        slot->const_cpu_ptr = (uint8_t *)[buf contents];
        slot->const_gpu_addr = [buf gpuAddress];
        slot->const_cap = cap;
        slot->const_offset = 0;
        return true;
    }
}

static void slot_free_overflows(RefractMTL4Slot *slot) {
    if (slot->overflow_count == 0) {
        return;
    }
    RefractDeviceBox *dev_box = slot->queue_box->dev_box;
    for (size_t i = 0; i < slot->overflow_count; i++) {
        id<MTLBuffer> b = (id<MTLBuffer>)CFBridgingRelease(slot->overflow_bufs[i]);
        dev_box_remove_transient_residency_immediate(dev_box, b);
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
        slot->allocator_reset_fn = (RefractVoidFn)[(NSObject *)allocator
            methodForSelector:@selector(reset)];
        slot->cb_ref = (void *)CFBridgingRetain(cb);
        slot->cb = cb;
        slot->cb_begin_fn = (RefractBeginCbFn)[(NSObject *)cb
            methodForSelector:@selector(beginCommandBufferWithAllocator:)];
        slot->cb_end_fn = (RefractVoidFn)[(NSObject *)cb
            methodForSelector:@selector(endCommandBuffer)];
        slot->cb_compute_enc_fn = (RefractBeginComputeEncFn)[(NSObject *)cb
            methodForSelector:@selector(computeCommandEncoder)];
        slot->arg_table_ref = (void *)CFBridgingRetain(arg_table);
        slot->arg_table = arg_table;
        slot->set_address_fn = (RefractSetAddressFn)[(NSObject *)arg_table
            methodForSelector:@selector(setAddress:atIndex:)];
        atomic_init(&slot->feedback_done, true);
        atomic_init(&slot->active_counted, false);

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

static void slot_wait_event(RefractMTL4Slot *slot) {
    if (!slot->committed) {
        return;
    }
    RefractQueueBox *qbox = slot->queue_box;
    uint64_t target = slot->signal_value;
    __unsafe_unretained id<MTLSharedEvent> ev = qbox->event;
    RefractSignaledValueFn get_val = qbox->signaled_value_fn;

    uint64_t cur = get_val(ev, @selector(signaledValue));
    if (cur < target) {
        for (uint32_t spin = 0; spin < 64; spin++) {
#if defined(__aarch64__)
            __asm__ volatile("yield" ::: "memory");
#endif
            cur = get_val(ev, @selector(signaledValue));
            if (cur >= target) {
                break;
            }
        }
        RefractWaitEventFn wait_val = qbox->wait_event_fn;
        while (cur < target) {
            (void)wait_val(ev, @selector(waitUntilSignaledValue:timeoutMS:), target, 10000ULL);
            cur = get_val(ev, @selector(signaledValue));
        }
    }

    if (atomic_load_explicit(&slot->active_counted, memory_order_acquire)) {
        uint32_t retired = 0;
        if (slot->is_reusable) {
            if (atomic_exchange_explicit(&slot->active_counted, false, memory_order_acq_rel)) {
                retired++;
            }
        }
        os_unfair_lock_lock(&qbox->lock);
        for (size_t i = 0; i < qbox->slot_count; i++) {
            RefractMTL4Slot *s = qbox->slots[i];
            if (s->committed && !s->has_feedback && cur >= s->signal_value) {
                if (atomic_exchange_explicit(&s->active_counted, false, memory_order_acq_rel)) {
                    retired++;
                }
            }
        }
        os_unfair_lock_unlock(&qbox->lock);
        if (retired > 0) {
            dev_box_decrement_active_cmd_n(qbox->dev_box, retired);
        }
    }
}

static void slot_destroy(RefractMTL4Slot *slot) {
    if (slot == NULL) {
        return;
    }
    RefractDeviceBox *dev_box = slot->queue_box->dev_box;
    @autoreleasepool {
        if (slot->committed) {
            if (slot->has_feedback) {
                slot_wait_feedback(slot);
            } else {
                slot_wait_event(slot);
            }
        }
        if (atomic_exchange_explicit(&slot->active_counted, false, memory_order_acq_rel)) {
            dev_box_decrement_active_cmd_n(dev_box, 1);
        }
        if (slot->begun && !slot->ended) {
            [slot->cb endCommandBuffer];
            slot->ended = true;
        }
        slot_free_overflows(slot);
        free(slot->overflow_bufs);
        if (slot->const_buf_ref != NULL) {
            id<MTLBuffer> cb = (id<MTLBuffer>)CFBridgingRelease(slot->const_buf_ref);
            dev_box_remove_transient_residency_immediate(dev_box, cb);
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
    free(slot->tape);
    free(slot->tape_binds);
    free(slot);
}

static void slot_reset_for_reuse(RefractMTL4Slot *slot, bool was_committed, bool was_feedback) {
    if (was_committed && was_feedback) {
        // feedback_done was already observed true; acquire/release fb_mutex once
        // to ensure the feedback block has completely exited pthread_mutex_unlock.
        pthread_mutex_lock(&slot->fb_mutex);
        pthread_mutex_unlock(&slot->fb_mutex);
    }
    if (__builtin_expect(slot->feedback_err_ref != NULL || slot->overflow_count > 0, 0)) {
        @autoreleasepool {
            if (slot->feedback_err_ref != NULL) {
                NSError *e = (NSError *)CFBridgingRelease(slot->feedback_err_ref);
                (void)e;
                slot->feedback_err_ref = NULL;
            }
            if (slot->overflow_count > 0) {
                slot_free_overflows(slot);
            }
        }
    }
    slot->allocator_reset_fn(slot->allocator, @selector(reset));
    slot->const_offset = 0;
    slot->gpu_start_s = 0.0;
    slot->gpu_end_s = 0.0;
    slot->begun = false;
    slot->ended = false;
}

uint64_t refract_metal_host_time_ns(void) {
    return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
}

size_t refract_metal_os_build_version(char *buf, size_t buf_len) {
    if (buf == NULL || buf_len == 0) {
        return 0;
    }
    size_t sz = buf_len;
    if (sysctlbyname("kern.osversion", buf, &sz, NULL, 0) != 0 || sz == 0) {
        buf[0] = '\0';
        return 0;
    }
    buf[buf_len - 1] = '\0';
    return strlen(buf);
}

RefractMetalDevice refract_metal_device_create_default(void) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (dev == nil) {
            return NULL;
        }
        uint64_t wired_limit = parse_initial_wired_limit(dev);

        MTLResidencySetDescriptor *long_desc = [[MTLResidencySetDescriptor alloc] init];
        long_desc.label = @"refract.long_lived";
        long_desc.initialCapacity = 4096;
        NSError *rerr = nil;
        id<MTLResidencySet> long_rset = [dev newResidencySetWithDescriptor:long_desc error:&rerr];
        if (long_rset == nil || rerr != nil) {
            return NULL;
        }

        MTLResidencySetDescriptor *overflow_desc = [[MTLResidencySetDescriptor alloc] init];
        overflow_desc.label = @"refract.long_unwired";
        overflow_desc.initialCapacity = 512;
        rerr = nil;
        id<MTLResidencySet> overflow_rset = [dev newResidencySetWithDescriptor:overflow_desc error:&rerr];
        if (overflow_rset == nil || rerr != nil) {
            return NULL;
        }

        MTLResidencySetDescriptor *trans_desc = [[MTLResidencySetDescriptor alloc] init];
        trans_desc.label = @"refract.transient";
        trans_desc.initialCapacity = 512;
        rerr = nil;
        id<MTLResidencySet> transient_rset = [dev newResidencySetWithDescriptor:trans_desc error:&rerr];
        if (transient_rset == nil || rerr != nil) {
            return NULL;
        }

        MTL4CompilerDescriptor *comp_desc = [[MTL4CompilerDescriptor alloc] init];
        comp_desc.label = @"refract.mtl4_compiler";
        NSError *comp_err = nil;
        id<MTL4Compiler> compiler = [dev newCompilerWithDescriptor:comp_desc error:&comp_err];
        if (compiler == nil || comp_err != nil) {
            return NULL;
        }

        RefractDeviceBox *box = (RefractDeviceBox *)calloc(1, sizeof(RefractDeviceBox));
        if (box == NULL) {
            return NULL;
        }
        box->lock = OS_UNFAIR_LOCK_INIT;
        box->long_lock = OS_UNFAIR_LOCK_INIT;
        box->transient_lock = OS_UNFAIR_LOCK_INIT;
        box->compiler_lock = OS_UNFAIR_LOCK_INIT;
        atomic_init(&box->long_dirty, false);
        atomic_init(&box->transient_dirty, false);
        atomic_init(&box->long_commit_count, 0);
        atomic_init(&box->transient_commit_count, 0);
        atomic_init(&box->keepalive_renew_count, 0);
        box->wired_limit_bytes = wired_limit;

        box->dev_ref = (void *)CFBridgingRetain(dev);
        box->dev = dev;
        box->long_rset_ref = (void *)CFBridgingRetain(long_rset);
        box->long_rset = long_rset;
        box->overflow_rset_ref = (void *)CFBridgingRetain(overflow_rset);
        box->overflow_rset = overflow_rset;
        box->transient_rset_ref = (void *)CFBridgingRetain(transient_rset);
        box->transient_rset = transient_rset;
        box->compiler_ref = (void *)CFBridgingRetain(compiler);
        box->compiler = compiler;

        pthread_mutex_init(&box->keepalive_mutex, NULL);
        pthread_cond_init(&box->keepalive_cond, NULL);
        box->keepalive_stop = false;
        if (pthread_create(&box->keepalive_thread, NULL, refract_residency_keepalive_main, box) == 0) {
            box->keepalive_running = true;
        }
        return (RefractMetalDevice)box;
    }
}

void refract_metal_device_release(RefractMetalDevice device) {
    if (device == NULL) {
        return;
    }
    RefractDeviceBox *box = (RefractDeviceBox *)device;
    if (box->keepalive_running) {
        pthread_mutex_lock(&box->keepalive_mutex);
        box->keepalive_stop = true;
        pthread_cond_signal(&box->keepalive_cond);
        pthread_mutex_unlock(&box->keepalive_mutex);
        pthread_join(box->keepalive_thread, NULL);
        box->keepalive_running = false;
    }
    pthread_cond_destroy(&box->keepalive_cond);
    pthread_mutex_destroy(&box->keepalive_mutex);

    @autoreleasepool {
        os_unfair_lock_lock(&box->lock);
        dev_box_drain_deferred_locked(box);
        os_unfair_lock_unlock(&box->lock);

        if (box->lookup_archive_ref != NULL) {
            @autoreleasepool {
                id<MTL4Archive> a = (id<MTL4Archive>)CFBridgingRelease(box->lookup_archive_ref);
                (void)a;
            }
            box->lookup_archive_ref = NULL;
            box->lookup_archive = nil;
        }
        if (box->compiler_ref != NULL) {
            @autoreleasepool {
                id<MTL4Compiler> c = (id<MTL4Compiler>)CFBridgingRelease(box->compiler_ref);
                (void)c;
            }
            box->compiler_ref = NULL;
            box->compiler = nil;
        }
        if (box->serializer_ref != NULL) {
            @autoreleasepool {
                id<MTL4PipelineDataSetSerializer> s =
                    (id<MTL4PipelineDataSetSerializer>)CFBridgingRelease(box->serializer_ref);
                (void)s;
            }
            box->serializer_ref = NULL;
            box->serializer = nil;
        }
        if (box->transient_rset_ref != NULL) {
            @autoreleasepool {
                id<MTLResidencySet> rset = (id<MTLResidencySet>)CFBridgingRelease(box->transient_rset_ref);
                [rset removeAllAllocations];
                [rset commit];
                rset = nil;
            }
            box->transient_rset_ref = NULL;
            box->transient_rset = nil;
        }
        if (box->overflow_rset_ref != NULL) {
            @autoreleasepool {
                id<MTLResidencySet> rset = (id<MTLResidencySet>)CFBridgingRelease(box->overflow_rset_ref);
                [rset removeAllAllocations];
                [rset commit];
                rset = nil;
            }
            box->overflow_rset_ref = NULL;
            box->overflow_rset = nil;
        }
        if (box->long_rset_ref != NULL) {
            @autoreleasepool {
                id<MTLResidencySet> rset = (id<MTLResidencySet>)CFBridgingRelease(box->long_rset_ref);
                [rset removeAllAllocations];
                [rset commit];
                if (box->long_residency_requested) {
                    [rset endResidency];
                    box->long_residency_requested = false;
                }
                rset = nil;
            }
            box->long_rset_ref = NULL;
            box->long_rset = nil;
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
    free(box->long_entries);
    box->long_entries = NULL;
    box->long_entry_count = 0;
    box->long_entry_cap = 0;
    free(box->overflow_entries);
    box->overflow_entries = NULL;
    box->overflow_entry_count = 0;
    box->overflow_entry_cap = 0;
    free(box->queues);
    box->queues = NULL;
    box->queue_count = 0;
    box->queue_cap = 0;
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
            out_info->supports_mtl4_compiler = (box->compiler != nil);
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
        RefractDeviceBox *box = (RefractDeviceBox *)device;
        os_unfair_lock_lock(&box->lock);
        dev_box_reap_completed_locked(box);
        if (atomic_load_explicit(&box->active_cmd_count, memory_order_acquire) == 0) {
            dev_box_drain_deferred_locked(box);
            os_unfair_lock_lock(&box->transient_lock);
            if (box->transient_pending_removes > 0) {
                dev_box_flush_transient_residency_locked(box);
            }
            os_unfair_lock_unlock(&box->transient_lock);
            os_unfair_lock_lock(&box->long_lock);
            if (box->long_pending_removes > 0) {
                dev_box_flush_long_residency_locked(box);
            }
            os_unfair_lock_unlock(&box->long_lock);
        }
        os_unfair_lock_unlock(&box->lock);
        return (uint64_t)[box->dev currentAllocatedSize];
    }
}

bool refract_metal_device_query_residency_stats(
    RefractMetalDevice device,
    RefractMetalResidencyStats *out_stats
) {
    if (device == NULL || out_stats == NULL) {
        return false;
    }
    RefractDeviceBox *box = (RefractDeviceBox *)device;
    memset(out_stats, 0, sizeof(*out_stats));

    os_unfair_lock_lock(&box->long_lock);
    if (box->long_rset != nil) {
        out_stats->long_lived_alloc_count = (uint64_t)[box->long_rset allocationCount];
        out_stats->long_lived_allocated_bytes = [box->long_rset allocatedSize];
    }
    if (box->overflow_rset != nil) {
        out_stats->overflow_alloc_count = (uint64_t)[box->overflow_rset allocationCount];
        out_stats->overflow_allocated_bytes = [box->overflow_rset allocatedSize];
    }
    out_stats->wired_limit_bytes = box->wired_limit_bytes;
    os_unfair_lock_unlock(&box->long_lock);

    os_unfair_lock_lock(&box->transient_lock);
    if (box->transient_rset != nil) {
        out_stats->transient_alloc_count = (uint64_t)[box->transient_rset allocationCount];
        out_stats->transient_allocated_bytes = [box->transient_rset allocatedSize];
    }
    os_unfair_lock_unlock(&box->transient_lock);

    out_stats->long_lived_commit_count = atomic_load_explicit(&box->long_commit_count, memory_order_relaxed);
    out_stats->transient_commit_count = atomic_load_explicit(&box->transient_commit_count, memory_order_relaxed);
    out_stats->keepalive_renew_count = atomic_load_explicit(&box->keepalive_renew_count, memory_order_relaxed);
    return true;
}

bool refract_metal_device_query_host_memory(
    RefractMetalDevice device,
    RefractMetalHostMemoryInfo *out_info
) {
    if (device == NULL || out_info == NULL) {
        return false;
    }
    RefractDeviceBox *box = (RefractDeviceBox *)device;
    query_host_memory_for_device(box->dev, out_info);
    return true;
}

uint64_t refract_metal_device_get_wired_limit(RefractMetalDevice device) {
    if (device == NULL) {
        return 0;
    }
    RefractDeviceBox *box = (RefractDeviceBox *)device;
    os_unfair_lock_lock(&box->long_lock);
    uint64_t lim = box->wired_limit_bytes;
    os_unfair_lock_unlock(&box->long_lock);
    return lim;
}

uint64_t refract_metal_device_set_wired_limit(RefractMetalDevice device, uint64_t limit_bytes) {
    if (device == NULL) {
        return 0;
    }
    RefractDeviceBox *box = (RefractDeviceBox *)device;
    uint64_t rec_ws = (uint64_t)[box->dev recommendedMaxWorkingSetSize];
    uint64_t clamped = (rec_ws > 0 && limit_bytes > rec_ws) ? rec_ws : limit_bytes;

    os_unfair_lock_lock(&box->long_lock);
    uint64_t prev = box->wired_limit_bytes;
    box->wired_limit_bytes = clamped;

    bool changed_long = false;
    bool changed_overflow = false;

    // Trim newest allocations first (caches/KV/scratch) so earliest-loaded weights remain wired.
    while (box->long_tracked_bytes > clamped && box->long_entry_count > 0) {
        RefractLongAllocEntry ent = box->long_entries[box->long_entry_count - 1];
        box->long_entry_count--;
        if (box->long_tracked_bytes >= ent.alloc_bytes) {
            box->long_tracked_bytes -= ent.alloc_bytes;
        } else {
            box->long_tracked_bytes = 0;
        }
        if (box->long_rset != nil) {
            [box->long_rset removeAllocation:ent.alloc];
            changed_long = true;
        }
        if (box->overflow_rset != nil) {
            [box->overflow_rset addAllocation:ent.alloc];
            (void)alloc_list_push(
                &box->overflow_entries,
                &box->overflow_entry_count,
                &box->overflow_entry_cap,
                ent.alloc,
                ent.alloc_bytes
            );
            box->overflow_tracked_bytes += ent.alloc_bytes;
            changed_overflow = true;
        }
    }

    // Promote oldest overflow allocations back into long_rset when limit increases.
    if (clamped > box->long_tracked_bytes && box->overflow_entry_count > 0 && box->long_rset != nil) {
        size_t i = 0;
        while (i < box->overflow_entry_count) {
            RefractLongAllocEntry ent = box->overflow_entries[i];
            if (ent.alloc_bytes <= clamped && box->long_tracked_bytes <= clamped - ent.alloc_bytes) {
                if (box->overflow_rset != nil) {
                    [box->overflow_rset removeAllocation:ent.alloc];
                    changed_overflow = true;
                }
                [box->long_rset addAllocation:ent.alloc];
                (void)alloc_list_push(
                    &box->long_entries,
                    &box->long_entry_count,
                    &box->long_entry_cap,
                    ent.alloc,
                    ent.alloc_bytes
                );
                box->long_tracked_bytes += ent.alloc_bytes;
                if (box->overflow_tracked_bytes >= ent.alloc_bytes) {
                    box->overflow_tracked_bytes -= ent.alloc_bytes;
                } else {
                    box->overflow_tracked_bytes = 0;
                }
                size_t tail = box->overflow_entry_count - i - 1;
                if (tail > 0) {
                    memmove(&box->overflow_entries[i], &box->overflow_entries[i + 1], tail * sizeof(RefractLongAllocEntry));
                }
                box->overflow_entry_count--;
                box->long_has_pending_adds = true;
                changed_long = true;
            } else {
                i++;
            }
        }
    }

    if (changed_long || changed_overflow || (clamped == 0 && box->long_residency_requested)) {
        if (changed_long || (clamped == 0 && box->long_residency_requested)) {
            box->long_rset_dirty = true;
        }
        if (changed_overflow) {
            box->overflow_rset_dirty = true;
        }
        atomic_store_explicit(&box->long_dirty, true, memory_order_release);
        dev_box_flush_long_residency_locked(box);
    }
    os_unfair_lock_unlock(&box->long_lock);
    if (clamped > 0 && prev == 0 && box->keepalive_running) {
        pthread_mutex_lock(&box->keepalive_mutex);
        pthread_cond_signal(&box->keepalive_cond);
        pthread_mutex_unlock(&box->keepalive_mutex);
    }
    return prev;
}

void refract_metal_device_flush_residency(RefractMetalDevice device) {
    if (device == NULL) {
        return;
    }
    RefractDeviceBox *box = (RefractDeviceBox *)device;
    if (atomic_load_explicit(&box->long_dirty, memory_order_acquire)) {
        os_unfair_lock_lock(&box->long_lock);
        dev_box_flush_long_residency_locked(box);
        os_unfair_lock_unlock(&box->long_lock);
    }
    if (atomic_load_explicit(&box->transient_dirty, memory_order_acquire)) {
        os_unfair_lock_lock(&box->transient_lock);
        dev_box_flush_transient_residency_locked(box);
        os_unfair_lock_unlock(&box->transient_lock);
    }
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
        id<MTLResidencySet> sets[3] = { dev_box->long_rset, dev_box->overflow_rset, dev_box->transient_rset };
        [q4 addResidencySets:sets count:3];

        RefractQueueBox *qbox = (RefractQueueBox *)calloc(1, sizeof(RefractQueueBox));
        if (qbox == NULL) {
            [q4 removeResidencySets:sets count:3];
            return NULL;
        }
        qbox->dev_box = dev_box;
        qbox->lock = OS_UNFAIR_LOCK_INIT;
        qbox->q4_ref = (void *)CFBridgingRetain(q4);
        qbox->q4 = q4;
        qbox->commit_fn = (RefractQueueCommitFn)[(NSObject *)q4
            methodForSelector:@selector(commit:count:)];
        qbox->signal_event_fn = (RefractQueueSignalEventFn)[(NSObject *)q4
            methodForSelector:@selector(signalEvent:value:)];
        qbox->wait_q_event_fn = (RefractQueueSignalEventFn)[(NSObject *)q4
            methodForSelector:@selector(waitForEvent:value:)];
        qbox->event_ref = (void *)CFBridgingRetain(event);
        qbox->event = event;
        qbox->signaled_value_fn = (RefractSignaledValueFn)[(NSObject *)event
            methodForSelector:@selector(signaledValue)];
        qbox->wait_event_fn = (RefractWaitEventFn)[(NSObject *)event
            methodForSelector:@selector(waitUntilSignaledValue:timeoutMS:)];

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
        if (dev_box->queue_count == dev_box->queue_cap) {
            size_t new_cap = dev_box->queue_cap == 0 ? 4 : dev_box->queue_cap * 2;
            RefractQueueBox **grown =
                (RefractQueueBox **)realloc(dev_box->queues, new_cap * sizeof(RefractQueueBox *));
            if (grown == NULL) {
                os_unfair_lock_unlock(&dev_box->lock);
                refract_metal_queue_release((RefractMetalQueue)qbox);
                return NULL;
            }
            dev_box->queues = grown;
            dev_box->queue_cap = new_cap;
        }
        dev_box->queues[dev_box->queue_count++] = qbox;
        os_unfair_lock_lock(&dev_box->transient_lock);
        dev_box_flush_transient_residency_locked(dev_box);
        os_unfair_lock_unlock(&dev_box->transient_lock);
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
    if (dev_box != NULL) {
        os_unfair_lock_lock(&dev_box->lock);
        for (size_t i = 0; i < dev_box->queue_count; i++) {
            if (dev_box->queues[i] == qbox) {
                dev_box->queues[i] = dev_box->queues[dev_box->queue_count - 1];
                dev_box->queue_count--;
                break;
            }
        }
        os_unfair_lock_unlock(&dev_box->lock);
    }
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
                if (dev_box != NULL && dev_box->long_rset != nil && dev_box->overflow_rset != nil &&
                    dev_box->transient_rset != nil) {
                    id<MTLResidencySet> sets[3] = {
                        dev_box->long_rset,
                        dev_box->overflow_rset,
                        dev_box->transient_rset,
                    };
                    [q4 removeResidencySets:sets count:3];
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
        os_unfair_lock_lock(&dev_box->transient_lock);
        dev_box_flush_transient_residency_locked(dev_box);
        os_unfair_lock_unlock(&dev_box->transient_lock);
    }
    free(qbox);
}

RefractMetalBuffer refract_metal_buffer_create_with_tier(
    RefractMetalDevice device,
    uint64_t length,
    RefractMetalStorageMode storage_mode,
    RefractMetalResidencyTier tier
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
        bool is_long = false;
        switch (tier) {
            case REFRACT_METAL_RESIDENCY_LONG_LIVED:
                is_long = true;
                break;
            case REFRACT_METAL_RESIDENCY_TRANSIENT:
                is_long = false;
                break;
            case REFRACT_METAL_RESIDENCY_AUTO:
            default:
                is_long = (storage_mode == REFRACT_METAL_STORAGE_PRIVATE &&
                           length >= REFRACT_RESIDENCY_LONG_LIVED_MIN_BYTES);
                break;
        }
        dev_box_add_residency_tier(dev_box, buf, is_long);
        return (RefractMetalBuffer)CFBridgingRetain(buf);
    }
}

RefractMetalBuffer refract_metal_buffer_create(
    RefractMetalDevice device,
    uint64_t length,
    RefractMetalStorageMode storage_mode
) {
    return refract_metal_buffer_create_with_tier(
        device,
        length,
        storage_mode,
        REFRACT_METAL_RESIDENCY_AUTO
    );
}

RefractMetalBuffer refract_metal_buffer_create_no_copy(
    RefractMetalDevice device,
    void *pointer,
    uint64_t length
) {
    if (device == NULL || pointer == NULL || length == 0) {
        return NULL;
    }
    @autoreleasepool {
        RefractDeviceBox *dev_box = (RefractDeviceBox *)device;
        MTLResourceOptions opts = MTLResourceHazardTrackingModeUntracked | MTLResourceStorageModeShared;
        id<MTLBuffer> buf = [dev_box->dev newBufferWithBytesNoCopy:pointer
                                                            length:(NSUInteger)length
                                                           options:opts
                                                       deallocator:nil];
        if (buf == nil) {
            return NULL;
        }
        // mmap'd no-copy weights/tables are long-lived.
        dev_box_add_residency_tier(dev_box, buf, true);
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
    @autoreleasepool {
        if (buffer == NULL) {
            return;
        }
        if (device == NULL) {
            refract_metal_buffer_release(buffer);
            return;
        }
        RefractDeviceBox *dev_box = (RefractDeviceBox *)device;
        os_unfair_lock_lock(&dev_box->lock);
        if (atomic_load_explicit(&dev_box->active_cmd_count, memory_order_acquire) > 0) {
            dev_box_reap_completed_locked(dev_box);
        }
        if (atomic_load_explicit(&dev_box->active_cmd_count, memory_order_acquire) > 0) {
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
                atomic_store_explicit(&dev_box->has_deferred_bufs, true, memory_order_release);
                os_unfair_lock_unlock(&dev_box->lock);
                return;
            }
        }
        __unsafe_unretained id<MTLBuffer> b = (__bridge id<MTLBuffer>)buffer;
        NSUInteger alloc_sz = [b allocatedSize];
        bool removed_transient = false;
        if (dev_box->transient_rset != nil) {
            os_unfair_lock_lock(&dev_box->transient_lock);
            if ([dev_box->transient_rset containsAllocation:b]) {
                [dev_box->transient_rset removeAllocation:b];
                atomic_store_explicit(&dev_box->transient_dirty, true, memory_order_release);
                dev_box->transient_pending_removes++;
                dev_box->transient_pending_remove_bytes += (uint64_t)alloc_sz;
                if (dev_box->transient_pending_removes >= REFRACT_RESIDENCY_FLUSH_REMOVE_COUNT ||
                    dev_box->transient_pending_remove_bytes >= REFRACT_RESIDENCY_FLUSH_REMOVE_BYTES) {
                    dev_box_flush_transient_residency_locked(dev_box);
                }
                removed_transient = true;
            }
            os_unfair_lock_unlock(&dev_box->transient_lock);
        }
        if (!removed_transient && (dev_box->long_rset != nil || dev_box->overflow_rset != nil)) {
            os_unfair_lock_lock(&dev_box->long_lock);
            bool removed_any = false;
            if (dev_box->long_rset != nil && [dev_box->long_rset containsAllocation:b]) {
                [dev_box->long_rset removeAllocation:b];
                uint64_t rem_bytes = (uint64_t)alloc_sz;
                (void)alloc_list_remove(dev_box->long_entries, &dev_box->long_entry_count, b, &rem_bytes);
                if (dev_box->long_tracked_bytes >= rem_bytes) {
                    dev_box->long_tracked_bytes -= rem_bytes;
                } else {
                    dev_box->long_tracked_bytes = 0;
                }
                dev_box->long_rset_dirty = true;
                removed_any = true;
            } else if (dev_box->overflow_rset != nil && [dev_box->overflow_rset containsAllocation:b]) {
                [dev_box->overflow_rset removeAllocation:b];
                uint64_t rem_bytes = (uint64_t)alloc_sz;
                (void)alloc_list_remove(dev_box->overflow_entries, &dev_box->overflow_entry_count, b, &rem_bytes);
                if (dev_box->overflow_tracked_bytes >= rem_bytes) {
                    dev_box->overflow_tracked_bytes -= rem_bytes;
                } else {
                    dev_box->overflow_tracked_bytes = 0;
                }
                dev_box->overflow_rset_dirty = true;
                removed_any = true;
            }
            if (removed_any) {
                atomic_store_explicit(&dev_box->long_dirty, true, memory_order_release);
                dev_box->long_pending_removes++;
                dev_box->long_pending_remove_bytes += (uint64_t)alloc_sz;
                if (dev_box->long_pending_removes >= REFRACT_RESIDENCY_FLUSH_REMOVE_COUNT ||
                    dev_box->long_pending_remove_bytes >= REFRACT_RESIDENCY_FLUSH_REMOVE_BYTES) {
                    dev_box_flush_long_residency_locked(dev_box);
                }
            }
            os_unfair_lock_unlock(&dev_box->long_lock);
        }
        os_unfair_lock_unlock(&dev_box->lock);

        id<MTLBuffer> buf = (id<MTLBuffer>)CFBridgingRelease(buffer);
        (void)buf;
    }
}

void *refract_metal_buffer_contents(RefractMetalBuffer buffer) {
    if (buffer == NULL) {
        return NULL;
    }
    @autoreleasepool {
        __unsafe_unretained id<MTLBuffer> buf = (__bridge id<MTLBuffer>)buffer;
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
        __unsafe_unretained id<MTLBuffer> buf = (__bridge id<MTLBuffer>)buffer;
        return (uint64_t)[buf length];
    }
}

uint64_t refract_metal_buffer_allocated_size(RefractMetalBuffer buffer) {
    if (buffer == NULL) {
        return 0;
    }
    @autoreleasepool {
        __unsafe_unretained id<MTLBuffer> buf = (__bridge id<MTLBuffer>)buffer;
        return (uint64_t)[buf allocatedSize];
    }
}

uint64_t refract_metal_buffer_gpu_address(RefractMetalBuffer buffer) {
    if (buffer == NULL) {
        return 0;
    }
    @autoreleasepool {
        __unsafe_unretained id<MTLBuffer> buf = (__bridge id<MTLBuffer>)buffer;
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
        return library_box_create(lib);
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
        return library_box_create(lib);
    }
}

void refract_metal_library_release(RefractMetalLibrary library) {
    if (library == NULL) {
        return;
    }
    RefractLibraryBox *lbox = (RefractLibraryBox *)library;
    @autoreleasepool {
        if (lbox->fn_names_ref != NULL) {
            NSSet<NSString *> *s = (NSSet<NSString *> *)CFBridgingRelease(lbox->fn_names_ref);
            (void)s;
            lbox->fn_names_ref = NULL;
            lbox->fn_names = nil;
        }
        if (lbox->lib_ref != NULL) {
            id<MTLLibrary> lib = (id<MTLLibrary>)CFBridgingRelease(lbox->lib_ref);
            (void)lib;
            lbox->lib_ref = NULL;
            lbox->lib = nil;
        }
    }
    free(lbox);
}

typedef struct RefractCapturingCompilerBox {
    void *compiler_ref;
    __unsafe_unretained id<MTL4Compiler> compiler;
    void *serializer_ref;
    __unsafe_unretained id<MTL4PipelineDataSetSerializer> serializer;
} RefractCapturingCompilerBox;

static _Atomic uint64_t g_archive_tmp_seq = 0;

static RefractMetalPipeline compile_pipeline_with_compiler(
    id<MTL4Compiler> compiler,
    id<MTL4Archive> dev_archive,
    RefractLibraryBox *lbox,
    const char *function_name,
    const RefractMetalPipelineOptions *options,
    char *err_buf,
    size_t err_buf_len
) {
    if (compiler == nil || lbox == NULL || function_name == NULL) {
        return NULL;
    }
    id<MTLLibrary> lib = lbox->lib;
    NSString *fn_str = [NSString stringWithUTF8String:function_name];
    if (fn_str == nil) {
        return NULL;
    }
    // MTL4Compiler asserts internally if MTL4LibraryFunctionDescriptor names a missing symbol;
    // check the O(1) cached function-name set up front to return FunctionNotFound cleanly.
    if (lbox->fn_names != nil && ![lbox->fn_names containsObject:fn_str]) {
        if (err_buf != NULL && err_buf_len > 0) {
            strlcpy(err_buf, "Metal function not found in library", err_buf_len);
        }
        return NULL;
    }

    MTL4LibraryFunctionDescriptor *fn_desc = [[MTL4LibraryFunctionDescriptor alloc] init];
    fn_desc.library = lib;
    fn_desc.name = fn_str;

    MTL4FunctionDescriptor *compute_fn_desc = fn_desc;
    if (options != NULL &&
        (options->specialize_fn_constants ||
         (options->fn_constant_u32_count > 0 && options->fn_constants_u32 != NULL))) {
        MTLFunctionConstantValues *fcv = [[MTLFunctionConstantValues alloc] init];
        if (options->fn_constants_u32 != NULL) {
            for (uint32_t i = 0; i < options->fn_constant_u32_count; ++i) {
                const uint32_t val = options->fn_constants_u32[i].value;
                [fcv setConstantValue:&val
                                 type:MTLDataTypeUInt
                              atIndex:(NSUInteger)options->fn_constants_u32[i].index];
            }
        }
        MTL4SpecializedFunctionDescriptor *spec_desc = [[MTL4SpecializedFunctionDescriptor alloc] init];
        spec_desc.functionDescriptor = fn_desc;
        spec_desc.constantValues = fcv;
        compute_fn_desc = spec_desc;
    }

    MTL4ComputePipelineDescriptor *pipe_desc = [[MTL4ComputePipelineDescriptor alloc] init];
    pipe_desc.computeFunctionDescriptor = compute_fn_desc;
    pipe_desc.label = fn_str;

    id<MTL4Archive> explicit_archive = nil;
    if (options != NULL) {
        if (options->required_tg_x > 0 && options->required_tg_y > 0 && options->required_tg_z > 0) {
            pipe_desc.requiredThreadsPerThreadgroup = MTLSizeMake(
                (NSUInteger)options->required_tg_x,
                (NSUInteger)options->required_tg_y,
                (NSUInteger)options->required_tg_z
            );
        }
        if (options->max_total_threads_per_threadgroup > 0) {
            pipe_desc.maxTotalThreadsPerThreadgroup =
                (NSUInteger)options->max_total_threads_per_threadgroup;
        }
        if (options->tg_size_multiple_of_simd) {
            pipe_desc.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;
        }
        if (options->lookup_archive != NULL) {
            explicit_archive = (__bridge id<MTL4Archive>)options->lookup_archive;
        }
    }

    MTL4CompilerTaskOptions *task_opts = nil;
    if (explicit_archive != nil && dev_archive != nil && explicit_archive != dev_archive) {
        task_opts = [[MTL4CompilerTaskOptions alloc] init];
        task_opts.lookupArchives = @[ explicit_archive, dev_archive ];
    } else if (explicit_archive != nil) {
        task_opts = [[MTL4CompilerTaskOptions alloc] init];
        task_opts.lookupArchives = @[ explicit_archive ];
    } else if (dev_archive != nil) {
        task_opts = [[MTL4CompilerTaskOptions alloc] init];
        task_opts.lookupArchives = @[ dev_archive ];
    }

    NSError *err = nil;
    id<MTLComputePipelineState> pipe =
        [compiler newComputePipelineStateWithDescriptor:pipe_desc
                                    compilerTaskOptions:task_opts
                                                  error:&err];
    if (pipe == nil) {
        id<MTLFunction> check_fn = [lib newFunctionWithName:fn_str];
        if (check_fn == nil) {
            if (err_buf != NULL && err_buf_len > 0) {
                strlcpy(err_buf, "Metal function not found in library", err_buf_len);
            }
        } else {
            write_error_string(err, err_buf, err_buf_len);
        }
        return NULL;
    }
    return (RefractMetalPipeline)CFBridgingRetain(pipe);
}

RefractMetalPipeline refract_metal_pipeline_create_with_options(
    RefractMetalDevice device,
    RefractMetalLibrary library,
    const char *function_name,
    const RefractMetalPipelineOptions *options,
    char *err_buf,
    size_t err_buf_len
) {
    if (device == NULL || library == NULL || function_name == NULL) {
        return NULL;
    }
    @autoreleasepool {
        RefractDeviceBox *dev_box = (RefractDeviceBox *)device;
        RefractLibraryBox *lbox = (RefractLibraryBox *)library;

        os_unfair_lock_lock(&dev_box->compiler_lock);
        id<MTL4Compiler> compiler = dev_box->compiler;
        id<MTL4Archive> dev_archive = dev_box->lookup_archive;
        os_unfair_lock_unlock(&dev_box->compiler_lock);

        if (compiler == nil) {
            if (err_buf != NULL && err_buf_len > 0) {
                strlcpy(err_buf, "MTL4Compiler unavailable on device", err_buf_len);
            }
            return NULL;
        }
        return compile_pipeline_with_compiler(
            compiler,
            dev_archive,
            lbox,
            function_name,
            options,
            err_buf,
            err_buf_len
        );
    }
}

RefractMetalPipeline refract_metal_pipeline_create(
    RefractMetalDevice device,
    RefractMetalLibrary library,
    const char *function_name,
    char *err_buf,
    size_t err_buf_len
) {
    return refract_metal_pipeline_create_with_options(
        device,
        library,
        function_name,
        NULL,
        err_buf,
        err_buf_len
    );
}

static uint32_t read_be32(const uint8_t *p) {
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | (uint32_t)p[3];
}

static uint64_t read_le64(const uint8_t *p) {
    uint64_t v = 0;
    memcpy(&v, p, sizeof(v));
    return v;
}

// Pre-validate archive container structure before calling -[MTLDevice newArchiveWithURL:error:]
// because Apple's Metal 4 archive loader can abort/fault on truncated or non-archive files.
static bool validate_archive_file_header(const char *path) {
    struct stat st;
    if (stat(path, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 48) {
        return false;
    }
    uint64_t file_size = (uint64_t)st.st_size;
    FILE *f = fopen(path, "rb");
    if (f == NULL) {
        return false;
    }
    uint8_t hdr[8 + 64 * 20];
    size_t to_read = (file_size < sizeof(hdr)) ? (size_t)file_size : sizeof(hdr);
    size_t n = fread(hdr, 1, to_read, f);
    fclose(f);
    if (n < 32) {
        return false;
    }

    // 1. Apple Metal universal binary archive (0xCBFEBABE big-endian fat container).
    if (hdr[0] == 0xCB && hdr[1] == 0xFE && hdr[2] == 0xBA && hdr[3] == 0xBE) {
        uint32_t nfat = read_be32(hdr + 4);
        if (nfat == 0 || nfat > 64) {
            return false;
        }
        uint64_t table_end = 8ULL + (uint64_t)nfat * 20ULL;
        if (n < table_end || file_size < table_end) {
            return false;
        }
        for (uint32_t i = 0; i < nfat; i++) {
            const uint8_t *ent = hdr + 8 + (size_t)i * 20;
            uint64_t off = (uint64_t)read_be32(ent + 8);
            uint64_t sz = (uint64_t)read_be32(ent + 12);
            if (sz == 0 || off < table_end || off > file_size || sz > file_size - off) {
                return false;
            }
        }
        return true;
    }

    // 2. Standard Metal library container ("MTLB").
    if (hdr[0] == 'M' && hdr[1] == 'T' && hdr[2] == 'L' && hdr[3] == 'B') {
        if (file_size < 88 || n < 24) {
            return false;
        }
        uint64_t declared_sz = read_le64(hdr + 16);
        return (declared_sz == file_size);
    }

    // 3. 64-bit Mach-O single-slice binary archive (MH_MAGIC_64 = 0xFEEDFACF LE).
    if (hdr[0] == 0xCF && hdr[1] == 0xFA && hdr[2] == 0xED && hdr[3] == 0xFE) {
        return (file_size >= 64);
    }

    return false;
}

RefractMetalArchive refract_metal_archive_load_from_file(
    RefractMetalDevice device,
    const char *path,
    char *err_buf,
    size_t err_buf_len
) {
    if (device == NULL || path == NULL) {
        return NULL;
    }
    if (!validate_archive_file_header(path)) {
        if (err_buf != NULL && err_buf_len > 0) {
            strlcpy(err_buf, "Invalid or corrupt MTL4Archive file", err_buf_len);
        }
        return NULL;
    }
    @autoreleasepool {
        RefractDeviceBox *dev_box = (RefractDeviceBox *)device;
        NSString *ns_path = [NSString stringWithUTF8String:path];
        if (ns_path == nil) {
            return NULL;
        }
        NSURL *url = [[NSURL fileURLWithPath:ns_path] standardizedURL];
        NSError *err = nil;
        id<MTL4Archive> archive = [dev_box->dev newArchiveWithURL:url error:&err];
        if (archive == nil) {
            write_error_string(err, err_buf, err_buf_len);
            return NULL;
        }
        return (RefractMetalArchive)CFBridgingRetain(archive);
    }
}

void refract_metal_archive_release(RefractMetalArchive archive) {
    if (archive == NULL) {
        return;
    }
    @autoreleasepool {
        id<MTL4Archive> a = (id<MTL4Archive>)CFBridgingRelease(archive);
        (void)a;
    }
}

bool refract_metal_device_enable_pipeline_archive_capture(
    RefractMetalDevice device,
    char *err_buf,
    size_t err_buf_len
) {
    if (device == NULL) {
        return false;
    }
    @autoreleasepool {
        RefractDeviceBox *dev_box = (RefractDeviceBox *)device;
        os_unfair_lock_lock(&dev_box->compiler_lock);
        if (dev_box->serializer != nil) {
            os_unfair_lock_unlock(&dev_box->compiler_lock);
            return true;
        }
        MTL4PipelineDataSetSerializerDescriptor *sdesc =
            [[MTL4PipelineDataSetSerializerDescriptor alloc] init];
        sdesc.configuration = MTL4PipelineDataSetSerializerConfigurationCaptureBinaries;
        id<MTL4PipelineDataSetSerializer> serializer =
            [dev_box->dev newPipelineDataSetSerializerWithDescriptor:sdesc];
        if (serializer == nil) {
            os_unfair_lock_unlock(&dev_box->compiler_lock);
            if (err_buf != NULL && err_buf_len > 0) {
                strlcpy(err_buf, "Failed to create MTL4PipelineDataSetSerializer", err_buf_len);
            }
            return false;
        }
        MTL4CompilerDescriptor *cdesc = [[MTL4CompilerDescriptor alloc] init];
        cdesc.label = @"refract.mtl4_compiler.archiving";
        cdesc.pipelineDataSetSerializer = serializer;
        NSError *err = nil;
        id<MTL4Compiler> new_compiler = [dev_box->dev newCompilerWithDescriptor:cdesc error:&err];
        if (new_compiler == nil || err != nil) {
            os_unfair_lock_unlock(&dev_box->compiler_lock);
            write_error_string(err, err_buf, err_buf_len);
            return false;
        }
        void *old_compiler_ref = dev_box->compiler_ref;
        dev_box->serializer_ref = (void *)CFBridgingRetain(serializer);
        dev_box->serializer = serializer;
        dev_box->compiler_ref = (void *)CFBridgingRetain(new_compiler);
        dev_box->compiler = new_compiler;
        os_unfair_lock_unlock(&dev_box->compiler_lock);

        if (old_compiler_ref != NULL) {
            id<MTL4Compiler> old_c = (id<MTL4Compiler>)CFBridgingRelease(old_compiler_ref);
            (void)old_c;
        }
        return true;
    }
}

bool refract_metal_device_save_pipeline_archive(
    RefractMetalDevice device,
    const char *path,
    char *err_buf,
    size_t err_buf_len
) {
    if (device == NULL || path == NULL) {
        return false;
    }
    @autoreleasepool {
        RefractDeviceBox *dev_box = (RefractDeviceBox *)device;
        os_unfair_lock_lock(&dev_box->compiler_lock);
        id<MTL4PipelineDataSetSerializer> serializer = dev_box->serializer;
        os_unfair_lock_unlock(&dev_box->compiler_lock);
        if (serializer == nil) {
            if (err_buf != NULL && err_buf_len > 0) {
                strlcpy(err_buf, "Pipeline archive capture is not enabled on device", err_buf_len);
            }
            return false;
        }
        NSString *ns_path = [NSString stringWithUTF8String:path];
        if (ns_path == nil) {
            return false;
        }
        NSURL *url = [[NSURL fileURLWithPath:ns_path] standardizedURL];
        NSError *err = nil;
        BOOL ok = [serializer serializeAsArchiveAndFlushToURL:url error:&err];
        if (!ok) {
            if (err != nil) {
                write_error_string(err, err_buf, err_buf_len);
            } else if (err_buf != NULL && err_buf_len > 0) {
                strlcpy(err_buf, "serializeAsArchiveAndFlushToURL returned NO with nil NSError", err_buf_len);
            }
            return false;
        }
        return true;
    }
}

void refract_metal_device_set_lookup_archive(
    RefractMetalDevice device,
    RefractMetalArchive archive
) {
    if (device == NULL) {
        return;
    }
    @autoreleasepool {
        RefractDeviceBox *dev_box = (RefractDeviceBox *)device;
        id<MTL4Archive> new_archive = (archive != NULL) ? (__bridge id<MTL4Archive>)archive : nil;
        void *new_ref = (new_archive != nil) ? (void *)CFBridgingRetain(new_archive) : NULL;

        os_unfair_lock_lock(&dev_box->compiler_lock);
        void *old_ref = dev_box->lookup_archive_ref;
        dev_box->lookup_archive_ref = new_ref;
        dev_box->lookup_archive = new_archive;
        os_unfair_lock_unlock(&dev_box->compiler_lock);

        if (old_ref != NULL) {
            id<MTL4Archive> old_a = (id<MTL4Archive>)CFBridgingRelease(old_ref);
            (void)old_a;
        }
    }
}

bool refract_metal_device_has_explicit_archive_config(RefractMetalDevice device) {
    if (device == NULL) {
        return false;
    }
    RefractDeviceBox *dev_box = (RefractDeviceBox *)device;
    os_unfair_lock_lock(&dev_box->compiler_lock);
    bool has_explicit = (dev_box->serializer != nil || dev_box->lookup_archive != nil);
    os_unfair_lock_unlock(&dev_box->compiler_lock);
    return has_explicit;
}

RefractMetalCapturingCompiler refract_metal_capturing_compiler_create(
    RefractMetalDevice device
) {
    if (device == NULL) {
        return NULL;
    }
    @autoreleasepool {
        RefractDeviceBox *dev_box = (RefractDeviceBox *)device;
        MTL4PipelineDataSetSerializerDescriptor *sdesc =
            [[MTL4PipelineDataSetSerializerDescriptor alloc] init];
        sdesc.configuration = MTL4PipelineDataSetSerializerConfigurationCaptureBinaries;
        id<MTL4PipelineDataSetSerializer> serializer =
            [dev_box->dev newPipelineDataSetSerializerWithDescriptor:sdesc];
        if (serializer == nil) {
            return NULL;
        }
        MTL4CompilerDescriptor *cdesc = [[MTL4CompilerDescriptor alloc] init];
        cdesc.label = @"refract.mtl4_compiler.batch_cache";
        cdesc.pipelineDataSetSerializer = serializer;
        NSError *err = nil;
        id<MTL4Compiler> compiler = [dev_box->dev newCompilerWithDescriptor:cdesc error:&err];
        if (compiler == nil || err != nil) {
            return NULL;
        }
        RefractCapturingCompilerBox *cbox =
            (RefractCapturingCompilerBox *)calloc(1, sizeof(RefractCapturingCompilerBox));
        if (cbox == NULL) {
            return NULL;
        }
        cbox->serializer_ref = (void *)CFBridgingRetain(serializer);
        cbox->serializer = serializer;
        cbox->compiler_ref = (void *)CFBridgingRetain(compiler);
        cbox->compiler = compiler;
        return (RefractMetalCapturingCompiler)cbox;
    }
}

void refract_metal_capturing_compiler_release(RefractMetalCapturingCompiler compiler) {
    if (compiler == NULL) {
        return;
    }
    RefractCapturingCompilerBox *cbox = (RefractCapturingCompilerBox *)compiler;
    @autoreleasepool {
        if (cbox->compiler_ref != NULL) {
            id<MTL4Compiler> c = (id<MTL4Compiler>)CFBridgingRelease(cbox->compiler_ref);
            (void)c;
            cbox->compiler_ref = NULL;
            cbox->compiler = nil;
        }
        if (cbox->serializer_ref != NULL) {
            id<MTL4PipelineDataSetSerializer> s =
                (id<MTL4PipelineDataSetSerializer>)CFBridgingRelease(cbox->serializer_ref);
            (void)s;
            cbox->serializer_ref = NULL;
            cbox->serializer = nil;
        }
    }
    free(cbox);
}

RefractMetalPipeline refract_metal_capturing_compiler_create_pipeline(
    RefractMetalCapturingCompiler compiler,
    RefractMetalLibrary library,
    const char *function_name,
    const RefractMetalPipelineOptions *options,
    char *err_buf,
    size_t err_buf_len
) {
    if (compiler == NULL || library == NULL || function_name == NULL) {
        return NULL;
    }
    @autoreleasepool {
        RefractCapturingCompilerBox *cbox = (RefractCapturingCompilerBox *)compiler;
        RefractLibraryBox *lbox = (RefractLibraryBox *)library;
        return compile_pipeline_with_compiler(
            cbox->compiler,
            nil,
            lbox,
            function_name,
            options,
            err_buf,
            err_buf_len
        );
    }
}

bool refract_metal_capturing_compiler_save_archive_atomic(
    RefractMetalCapturingCompiler compiler,
    const char *final_path,
    char *err_buf,
    size_t err_buf_len
) {
    if (compiler == NULL || final_path == NULL || final_path[0] == '\0') {
        return false;
    }
    @autoreleasepool {
        RefractCapturingCompilerBox *cbox = (RefractCapturingCompilerBox *)compiler;
        if (cbox->serializer == nil) {
            return false;
        }
        NSString *ns_final = [NSString stringWithUTF8String:final_path];
        if (ns_final == nil) {
            return false;
        }
        NSString *parent_dir = [ns_final stringByDeletingLastPathComponent];
        if (parent_dir != nil && [parent_dir length] > 0) {
            NSError *dir_err = nil;
            BOOL dir_ok = [[NSFileManager defaultManager]
                createDirectoryAtPath:parent_dir
          withIntermediateDirectories:YES
                           attributes:nil
                                error:&dir_err];
            if (!dir_ok) {
                write_error_string(dir_err, err_buf, err_buf_len);
                return false;
            }
        }

        uint64_t seq = atomic_fetch_add_explicit(&g_archive_tmp_seq, 1, memory_order_relaxed);
        NSString *base_name = [ns_final lastPathComponent];
        NSString *tmp_name = [NSString stringWithFormat:@".%@.%d.%llu.tmp.metallib",
                                                        base_name,
                                                        (int)getpid(),
                                                        (unsigned long long)seq];
        NSString *tmp_path = (parent_dir != nil && [parent_dir length] > 0)
            ? [parent_dir stringByAppendingPathComponent:tmp_name]
            : tmp_name;
        const char *tmp_cstr = [tmp_path fileSystemRepresentation];
        const char *final_cstr = [ns_final fileSystemRepresentation];
        if (tmp_cstr == NULL || final_cstr == NULL) {
            return false;
        }

        NSURL *tmp_url = [[NSURL fileURLWithPath:tmp_path] standardizedURL];
        NSError *ser_err = nil;
        BOOL ok = [cbox->serializer serializeAsArchiveAndFlushToURL:tmp_url error:&ser_err];
        if (!ok) {
            (void)unlink(tmp_cstr);
            write_error_string(ser_err, err_buf, err_buf_len);
            return false;
        }
        if (rename(tmp_cstr, final_cstr) != 0) {
            (void)unlink(tmp_cstr);
            if (err_buf != NULL && err_buf_len > 0) {
                strlcpy(err_buf, "Atomic rename of MTL4Archive failed", err_buf_len);
            }
            return false;
        }
        return true;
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
    __unsafe_unretained id<MTLComputePipelineState> pipe = (__bridge id<MTLComputePipelineState>)pipeline;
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
    uint64_t completed_val = qbox->signaled_value_fn(qbox->event, @selector(signaledValue));
    uint32_t retired = 0;
    RefractMTL4Slot *chosen = NULL;
    bool was_committed = false;
    bool was_feedback = false;
    for (size_t i = 0; i < qbox->slot_count; i++) {
        RefractMTL4Slot *s = qbox->slots[i];
        if (s->committed && !s->has_feedback && completed_val >= s->signal_value) {
            if (atomic_exchange_explicit(&s->active_counted, false, memory_order_acq_rel)) {
                retired++;
            }
        }
        if (chosen == NULL && !s->in_use_by_caller) {
            bool ready = !s->committed ||
                (s->has_feedback
                    ? (atomic_load_explicit(&s->feedback_done, memory_order_acquire) &&
                       completed_val >= s->signal_value)
                    : (completed_val >= s->signal_value));
            if (ready) {
                chosen = s;
                was_committed = s->committed;
                was_feedback = s->has_feedback;
                chosen->in_use_by_caller = true;
                chosen->committed = false;
                chosen->has_feedback = false;
                chosen->signal_value = 0;
            }
        }
    }
    os_unfair_lock_unlock(&qbox->lock);

    if (retired > 0) {
        dev_box_decrement_active_cmd_n(dev_box, retired);
    }

    if (__builtin_expect(chosen != NULL, 1)) {
        slot_reset_for_reuse(chosen, was_committed, was_feedback);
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

    atomic_store_explicit(&chosen->active_counted, true, memory_order_release);
    atomic_fetch_add_explicit(&dev_box->active_cmd_count, 1, memory_order_acq_rel);

    chosen->cb_begin_fn(chosen->cb, @selector(beginCommandBufferWithAllocator:), chosen->allocator);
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
        slot->cb_end_fn(slot->cb, @selector(endCommandBuffer));
        slot->ended = true;
    }
    if (!slot->committed) {
        decrement_here = atomic_exchange_explicit(&slot->active_counted, false, memory_order_acq_rel);
    }

    os_unfair_lock_lock(&qbox->lock);
    slot->in_use_by_caller = false;
    os_unfair_lock_unlock(&qbox->lock);

    if (decrement_here) {
        dev_box_decrement_active_cmd_n(dev_box, 1);
    }
}

RefractMetalCommandBuffer refract_metal_cmd_create_reusable(RefractMetalQueue queue) {
    if (queue == NULL) {
        return NULL;
    }
    RefractQueueBox *qbox = (RefractQueueBox *)queue;
    RefractMTL4Slot *slot = slot_create(qbox);
    if (slot == NULL) {
        return NULL;
    }
    slot->is_reusable = true;
    slot->in_use_by_caller = true;
    slot->begun = false;
    slot->ended = false;
    return (RefractMetalCommandBuffer)slot;
}

void refract_metal_cmd_destroy_reusable(RefractMetalCommandBuffer cmd) {
    if (cmd == NULL) {
        return;
    }
    slot_destroy((RefractMTL4Slot *)cmd);
}

static bool tape_push_op(RefractMTL4Slot *slot, const RefractTapeOp *op) {
    if (slot->tape_count == slot->tape_cap) {
        size_t next = slot->tape_cap == 0 ? 1024 : slot->tape_cap * 2;
        RefractTapeOp *grown = (RefractTapeOp *)realloc(slot->tape, next * sizeof(RefractTapeOp));
        if (grown == NULL) {
            return false;
        }
        slot->tape = grown;
        slot->tape_cap = next;
    }
    slot->tape[slot->tape_count++] = *op;
    return true;
}

static bool tape_push_bind(RefractMTL4Slot *slot, uint64_t gpu_addr, uint32_t index) {
    if (slot->tape_bind_count == slot->tape_bind_cap) {
        size_t next = slot->tape_bind_cap == 0 ? 4096 : slot->tape_bind_cap * 2;
        RefractTapeBind *grown =
            (RefractTapeBind *)realloc(slot->tape_binds, next * sizeof(RefractTapeBind));
        if (grown == NULL) {
            return false;
        }
        slot->tape_binds = grown;
        slot->tape_bind_cap = next;
    }
    slot->tape_binds[slot->tape_bind_count++] = (RefractTapeBind){
        .gpu_addr = gpu_addr,
        .index = index,
        ._pad = 0,
    };
    return true;
}

static uint64_t slot_stage_bytes(RefractMTL4Slot *slot, const void *data, size_t len);
static bool bytes_equal_fast(const uint8_t *a, const uint8_t *b, size_t len);

static void tape_record_dispatch(
    RefractMTL4Slot *slot,
    uint8_t kind,
    RefractMetalPipeline pipeline,
    uint64_t gx,
    uint64_t gy,
    uint64_t gz,
    uint64_t tx,
    uint64_t ty,
    uint64_t tz,
    const RefractMetalAddressBinding *addrs,
    size_t addr_count,
    const RefractMetalBufferBinding *bufs,
    size_t buf_count,
    const RefractMetalBytesBinding *bytes_bindings,
    size_t bytes_count
) {
    if (!slot->is_concurrent && slot->dispatch_count > 0) {
        RefractTapeOp bar = { .kind = REFRACT_TAPE_MEM_BARRIER };
        (void)tape_push_op(slot, &bar);
    }

    RefractMetalPipeline emit_pipe = NULL;
    if (slot->last_pipe != pipeline) {
        emit_pipe = pipeline;
        slot->last_pipe = pipeline;
    }

    uint32_t bind_off = (uint32_t)slot->tape_bind_count;
    for (size_t i = 0; i < addr_count; i++) {
        uint32_t idx = addrs[i].index;
        uint64_t addr = addrs[i].gpu_address;
        uint32_t bit = 1u << idx;
        if ((slot->bound_mask & bit) == 0 || slot->bound_addr[idx] != addr) {
            (void)tape_push_bind(slot, addr, idx);
            slot->bound_addr[idx] = addr;
            slot->bound_const_len[idx] = 0;
            slot->bound_mask |= bit;
        }
    }
    for (size_t i = 0; i < buf_count; i++) {
        uint32_t idx = bufs[i].index;
        uint64_t addr = bufs[i].gpu_address;
        uint32_t bit = 1u << idx;
        if ((slot->bound_mask & bit) == 0 || slot->bound_addr[idx] != addr) {
            (void)tape_push_bind(slot, addr, idx);
            slot->bound_addr[idx] = addr;
            slot->bound_const_len[idx] = 0;
            slot->bound_mask |= bit;
        }
    }
    uint64_t const_base = slot->const_gpu_addr;
    for (size_t i = 0; i < bytes_count; i++) {
        uint32_t idx = bytes_bindings[i].index;
        size_t len = (size_t)bytes_bindings[i].length;
        uint32_t bit = 1u << idx;
        if ((slot->bound_mask & bit) != 0 && slot->bound_const_len[idx] == len) {
            uint64_t prev_addr = slot->bound_addr[idx];
            if (prev_addr >= const_base && prev_addr + len <= const_base + slot->const_offset) {
                if (bytes_equal_fast(slot->const_cpu_ptr + (prev_addr - const_base), (const uint8_t *)bytes_bindings[i].data, len)) {
                    continue;
                }
            }
        }
        uint64_t addr = slot_stage_bytes(slot, bytes_bindings[i].data, len);
        const_base = slot->const_gpu_addr;
        (void)tape_push_bind(slot, addr, idx);
        slot->bound_addr[idx] = addr;
        slot->bound_const_len[idx] = (uint32_t)len;
        slot->bound_mask |= bit;
    }

    uint16_t bind_cnt = (uint16_t)(slot->tape_bind_count - bind_off);
    RefractTapeOp op = {
        .pipe = emit_pipe,
        .gx = gx,
        .gy = gy,
        .gz = gz,
        .tx = (uint32_t)tx,
        .ty = (uint32_t)ty,
        .tz = (uint32_t)tz,
        .bind_off = bind_off,
        .bind_cnt = bind_cnt,
        .kind = kind,
        ._pad = 0,
    };
    (void)tape_push_op(slot, &op);
    slot->dispatch_count++;
}

static bool slot_replay_tape(RefractMTL4Slot *slot) {
    slot->allocator_reset_fn(slot->allocator, @selector(reset));
    slot->cb_begin_fn(slot->cb, @selector(beginCommandBufferWithAllocator:), slot->allocator);
    slot->begun = true;
    slot->ended = false;

    @autoreleasepool {
        id<MTL4ComputeCommandEncoder> enc =
            slot->cb_compute_enc_fn(slot->cb, @selector(computeCommandEncoder));
        if (enc == nil) {
            return false;
        }
        if (__builtin_expect(slot->set_pipe_fn == NULL, 0)) {
            NSObject *enc_obj = (NSObject *)enc;
            slot->set_pipe_fn = (RefractSetPipeFn)[enc_obj
                methodForSelector:@selector(setComputePipelineState:)];
            slot->dispatch_threads_fn = (RefractDispatchSizeFn)[enc_obj
                methodForSelector:@selector(dispatchThreads:threadsPerThreadgroup:)];
            slot->dispatch_tg_fn = (RefractDispatchSizeFn)[enc_obj
                methodForSelector:@selector(dispatchThreadgroups:threadsPerThreadgroup:)];
            slot->dispatch_tg_indirect_fn = (RefractDispatchIndirectFn)[enc_obj
                methodForSelector:@selector(dispatchThreadgroupsWithIndirectBuffer:threadsPerThreadgroup:)];
            slot->barrier_fn = (RefractEncoderBarrierFn)[enc_obj
                methodForSelector:@selector(barrierAfterEncoderStages:beforeEncoderStages:visibilityOptions:)];
            slot->queue_barrier_fn = (RefractEncoderBarrierFn)[enc_obj
                methodForSelector:@selector(barrierAfterQueueStages:beforeStages:visibilityOptions:)];
            slot->set_arg_table_fn = (RefractSetArgTableFn)[enc_obj
                methodForSelector:@selector(setArgumentTable:)];
            slot->enc_end_fn = (RefractVoidFn)[enc_obj
                methodForSelector:@selector(endEncoding)];
        }
        RefractQueueBox *qbox = slot->queue_box;
        if (qbox->next_event_val > 0) {
            slot->queue_barrier_fn(
                enc,
                @selector(barrierAfterQueueStages:beforeStages:visibilityOptions:),
                (MTLStageDispatch | MTLStageBlit),
                (MTLStageDispatch | MTLStageBlit),
                MTL4VisibilityOptionDevice
            );
        }
        __unsafe_unretained id<MTL4ArgumentTable> arg_table = slot->arg_table;
        slot->set_arg_table_fn(enc, @selector(setArgumentTable:), arg_table);

        RefractSetPipeFn set_pipe = slot->set_pipe_fn;
        RefractSetAddressFn set_addr = slot->set_address_fn;
        RefractDispatchSizeFn disp_threads = slot->dispatch_threads_fn;
        RefractDispatchSizeFn disp_tg = slot->dispatch_tg_fn;
        RefractDispatchIndirectFn disp_ind = slot->dispatch_tg_indirect_fn;
        RefractEncoderBarrierFn barrier = slot->barrier_fn;

        const RefractTapeOp *ops = slot->tape;
        const size_t n_ops = slot->tape_count;
        const RefractTapeBind *binds = slot->tape_binds;

        for (size_t i = 0; i < n_ops; i++) {
            const RefractTapeOp *op = &ops[i];
            switch (op->kind) {
                case REFRACT_TAPE_MEM_BARRIER:
                    barrier(
                        enc,
                        @selector(barrierAfterEncoderStages:beforeEncoderStages:visibilityOptions:),
                        MTLStageDispatch,
                        MTLStageDispatch,
                        MTL4VisibilityOptionDevice
                    );
                    break;
                case REFRACT_TAPE_EXEC_BARRIER:
                    barrier(
                        enc,
                        @selector(barrierAfterEncoderStages:beforeEncoderStages:visibilityOptions:),
                        MTLStageDispatch,
                        MTLStageDispatch,
                        MTL4VisibilityOptionNone
                    );
                    break;
                case REFRACT_TAPE_BLIT_BARRIER:
                    barrier(
                        enc,
                        @selector(barrierAfterEncoderStages:beforeEncoderStages:visibilityOptions:),
                        (MTLStageDispatch | MTLStageBlit),
                        (MTLStageDispatch | MTLStageBlit),
                        MTL4VisibilityOptionDevice
                    );
                    break;
                case REFRACT_TAPE_DISPATCH_TG: {
                    if (op->pipe != NULL) {
                        __unsafe_unretained id<MTLComputePipelineState> p =
                            (__bridge id<MTLComputePipelineState>)op->pipe;
                        set_pipe(enc, @selector(setComputePipelineState:), p);
                    }
                    const RefractTapeBind *b = binds + op->bind_off;
                    for (uint32_t bi = 0; bi < op->bind_cnt; bi++) {
                        set_addr(arg_table, @selector(setAddress:atIndex:),
                            (MTLGPUAddress)b[bi].gpu_addr, (NSUInteger)b[bi].index);
                    }
                    disp_tg(
                        enc,
                        @selector(dispatchThreadgroups:threadsPerThreadgroup:),
                        MTLSizeMake((NSUInteger)op->gx, (NSUInteger)op->gy, (NSUInteger)op->gz),
                        MTLSizeMake((NSUInteger)op->tx, (NSUInteger)op->ty, (NSUInteger)op->tz)
                    );
                    break;
                }
                case REFRACT_TAPE_DISPATCH_THREADS: {
                    if (op->pipe != NULL) {
                        __unsafe_unretained id<MTLComputePipelineState> p =
                            (__bridge id<MTLComputePipelineState>)op->pipe;
                        set_pipe(enc, @selector(setComputePipelineState:), p);
                    }
                    const RefractTapeBind *b = binds + op->bind_off;
                    for (uint32_t bi = 0; bi < op->bind_cnt; bi++) {
                        set_addr(arg_table, @selector(setAddress:atIndex:),
                            (MTLGPUAddress)b[bi].gpu_addr, (NSUInteger)b[bi].index);
                    }
                    disp_threads(
                        enc,
                        @selector(dispatchThreads:threadsPerThreadgroup:),
                        MTLSizeMake((NSUInteger)op->gx, (NSUInteger)op->gy, (NSUInteger)op->gz),
                        MTLSizeMake((NSUInteger)op->tx, (NSUInteger)op->ty, (NSUInteger)op->tz)
                    );
                    break;
                }
                case REFRACT_TAPE_DISPATCH_INDIRECT: {
                    if (op->pipe != NULL) {
                        __unsafe_unretained id<MTLComputePipelineState> p =
                            (__bridge id<MTLComputePipelineState>)op->pipe;
                        set_pipe(enc, @selector(setComputePipelineState:), p);
                    }
                    const RefractTapeBind *b = binds + op->bind_off;
                    for (uint32_t bi = 0; bi < op->bind_cnt; bi++) {
                        set_addr(arg_table, @selector(setAddress:atIndex:),
                            (MTLGPUAddress)b[bi].gpu_addr, (NSUInteger)b[bi].index);
                    }
                    disp_ind(
                        enc,
                        @selector(dispatchThreadgroupsWithIndirectBuffer:threadsPerThreadgroup:),
                        (MTLGPUAddress)op->gx,
                        MTLSizeMake((NSUInteger)op->tx, (NSUInteger)op->ty, (NSUInteger)op->tz)
                    );
                    break;
                }
                case REFRACT_TAPE_FILL_BUFFER: {
                    __unsafe_unretained id<MTLBuffer> d = (__bridge id<MTLBuffer>)op->pipe;
                    [enc fillBuffer:d
                              range:NSMakeRange((NSUInteger)op->gx, (NSUInteger)op->gy)
                              value:(uint8_t)op->gz];
                    break;
                }
                case REFRACT_TAPE_COPY_BUFFER: {
                    __unsafe_unretained id<MTLBuffer> s = (__bridge id<MTLBuffer>)op->pipe;
                    __unsafe_unretained id<MTLBuffer> d = (__bridge id<MTLBuffer>)op->aux_buf;
                    const uint64_t max_chunk = 256ULL * 1024ULL * 1024ULL;
                    uint64_t copied = 0;
                    while (copied < op->gz) {
                        uint64_t rem = op->gz - copied;
                        uint64_t chunk = rem > max_chunk ? max_chunk : rem;
                        [enc copyFromBuffer:s
                               sourceOffset:(NSUInteger)(op->gx + copied)
                                   toBuffer:d
                          destinationOffset:(NSUInteger)(op->gy + copied)
                                       size:(NSUInteger)chunk];
                        copied += chunk;
                    }
                    break;
                }
            }
        }

        slot->enc_end_fn(enc, @selector(endEncoding));
    }
    slot->cb_end_fn(slot->cb, @selector(endCommandBuffer));
    slot->ended = true;
    return true;
}

static RefractMetalComputeEncoder begin_compute_internal(RefractMetalCommandBuffer cmd, bool concurrent) {
    if (cmd == NULL) {
        return NULL;
    }
    RefractMTL4Slot *slot = (RefractMTL4Slot *)cmd;
    if (__builtin_expect(slot->is_reusable, 0)) {
        slot->last_pipe = NULL;
        slot->bound_mask = 0;
        slot->dispatch_count = 0;
        slot->is_concurrent = concurrent;
        return (RefractMetalComputeEncoder)slot;
    }
    @autoreleasepool {
        id<MTL4ComputeCommandEncoder> enc =
            slot->cb_compute_enc_fn(slot->cb, @selector(computeCommandEncoder));
        if (enc == nil) {
            return NULL;
        }
        if (__builtin_expect(slot->set_pipe_fn == NULL, 0)) {
            NSObject *enc_obj = (NSObject *)enc;
            slot->set_pipe_fn = (RefractSetPipeFn)[enc_obj
                methodForSelector:@selector(setComputePipelineState:)];
            slot->dispatch_threads_fn = (RefractDispatchSizeFn)[enc_obj
                methodForSelector:@selector(dispatchThreads:threadsPerThreadgroup:)];
            slot->dispatch_tg_fn = (RefractDispatchSizeFn)[enc_obj
                methodForSelector:@selector(dispatchThreadgroups:threadsPerThreadgroup:)];
            slot->dispatch_tg_indirect_fn = (RefractDispatchIndirectFn)[enc_obj
                methodForSelector:@selector(dispatchThreadgroupsWithIndirectBuffer:threadsPerThreadgroup:)];
            slot->barrier_fn = (RefractEncoderBarrierFn)[enc_obj
                methodForSelector:@selector(barrierAfterEncoderStages:beforeEncoderStages:visibilityOptions:)];
            slot->queue_barrier_fn = (RefractEncoderBarrierFn)[enc_obj
                methodForSelector:@selector(barrierAfterQueueStages:beforeStages:visibilityOptions:)];
            slot->set_arg_table_fn = (RefractSetArgTableFn)[enc_obj
                methodForSelector:@selector(setArgumentTable:)];
            slot->enc_end_fn = (RefractVoidFn)[enc_obj
                methodForSelector:@selector(endEncoding)];
        }
        slot->queue_barrier_fn(
            enc,
            @selector(barrierAfterQueueStages:beforeStages:visibilityOptions:),
            (MTLStageDispatch | MTLStageBlit),
            (MTLStageDispatch | MTLStageBlit),
            MTL4VisibilityOptionDevice
        );
        slot->set_arg_table_fn(enc, @selector(setArgumentTable:), slot->arg_table);

        slot->enc_ref = (void *)CFBridgingRetain(enc);
        slot->enc = enc;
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
    if (__builtin_expect(slot->is_reusable, 0)) {
        RefractTapeOp op = { .kind = REFRACT_TAPE_MEM_BARRIER };
        (void)tape_push_op(slot, &op);
        return;
    }
    slot->barrier_fn(
        slot->enc,
        @selector(barrierAfterEncoderStages:beforeEncoderStages:visibilityOptions:),
        MTLStageDispatch,
        MTLStageDispatch,
        MTL4VisibilityOptionDevice
    );
}

void refract_metal_compute_execution_barrier(RefractMetalComputeEncoder encoder) {
    if (encoder == NULL) {
        return;
    }
    RefractMTL4Slot *slot = (RefractMTL4Slot *)encoder;
    if (__builtin_expect(slot->is_reusable, 0)) {
        RefractTapeOp op = { .kind = REFRACT_TAPE_EXEC_BARRIER };
        (void)tape_push_op(slot, &op);
        return;
    }
    slot->barrier_fn(
        slot->enc,
        @selector(barrierAfterEncoderStages:beforeEncoderStages:visibilityOptions:),
        MTLStageDispatch,
        MTLStageDispatch,
        MTL4VisibilityOptionNone
    );
}

void refract_metal_compute_blit_barrier(RefractMetalComputeEncoder encoder) {
    if (encoder == NULL) {
        return;
    }
    RefractMTL4Slot *slot = (RefractMTL4Slot *)encoder;
    if (__builtin_expect(slot->is_reusable, 0)) {
        RefractTapeOp op = { .kind = REFRACT_TAPE_BLIT_BARRIER };
        (void)tape_push_op(slot, &op);
        return;
    }
    slot->barrier_fn(
        slot->enc,
        @selector(barrierAfterEncoderStages:beforeEncoderStages:visibilityOptions:),
        (MTLStageDispatch | MTLStageBlit),
        (MTLStageDispatch | MTLStageBlit),
        MTL4VisibilityOptionDevice
    );
}

bool refract_metal_compute_copy_buffer(
    RefractMetalComputeEncoder encoder,
    RefractMetalBuffer src,
    uint64_t src_offset,
    RefractMetalBuffer dst,
    uint64_t dst_offset,
    uint64_t size
) {
    if (encoder == NULL || src == NULL || dst == NULL || size == 0) {
        return false;
    }
    RefractMTL4Slot *slot = (RefractMTL4Slot *)encoder;
    if (__builtin_expect(slot->is_reusable, 0)) {
        RefractTapeOp op = {
            .pipe = src,
            .aux_buf = dst,
            .gx = src_offset,
            .gy = dst_offset,
            .gz = size,
            .kind = REFRACT_TAPE_COPY_BUFFER,
        };
        return tape_push_op(slot, &op);
    }
    __unsafe_unretained id<MTLBuffer> s = (__bridge id<MTLBuffer>)src;
    __unsafe_unretained id<MTLBuffer> d = (__bridge id<MTLBuffer>)dst;
    const uint64_t max_chunk = 256ULL * 1024ULL * 1024ULL;
    uint64_t copied = 0;
    while (copied < size) {
        uint64_t rem = size - copied;
        uint64_t chunk = rem > max_chunk ? max_chunk : rem;
        [slot->enc copyFromBuffer:s
                     sourceOffset:(NSUInteger)(src_offset + copied)
                         toBuffer:d
                destinationOffset:(NSUInteger)(dst_offset + copied)
                             size:(NSUInteger)chunk];
        copied += chunk;
    }
    return true;
}

bool refract_metal_compute_fill_buffer(
    RefractMetalComputeEncoder encoder,
    RefractMetalBuffer dst,
    uint64_t dst_offset,
    uint64_t size,
    uint8_t value
) {
    if (encoder == NULL || dst == NULL || size == 0) {
        return false;
    }
    RefractMTL4Slot *slot = (RefractMTL4Slot *)encoder;
    if (__builtin_expect(slot->is_reusable, 0)) {
        RefractTapeOp op = {
            .pipe = dst,
            .gx = dst_offset,
            .gy = size,
            .gz = (uint64_t)value,
            .kind = REFRACT_TAPE_FILL_BUFFER,
        };
        return tape_push_op(slot, &op);
    }
    __unsafe_unretained id<MTLBuffer> d = (__bridge id<MTLBuffer>)dst;
    [slot->enc fillBuffer:d
                    range:NSMakeRange((NSUInteger)dst_offset, (NSUInteger)size)
                    value:value];
    return true;
}

__attribute__((noinline))
static uint64_t slot_stage_bytes_overflow(RefractMTL4Slot *slot, const void *data, size_t len, size_t aligned) {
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
    size_t off = slot->const_offset;
    memcpy(slot->const_cpu_ptr + off, data, len);
    slot->const_offset = off + aligned;
    return slot->const_gpu_addr + (uint64_t)off;
}

static inline uint64_t slot_stage_bytes(RefractMTL4Slot *slot, const void *data, size_t len) {
    size_t aligned = (len + 15ULL) & ~15ULL;
    size_t off = slot->const_offset;
    if (__builtin_expect(off + aligned <= slot->const_cap, 1)) {
        memcpy(slot->const_cpu_ptr + off, data, len);
        slot->const_offset = off + aligned;
        return slot->const_gpu_addr + (uint64_t)off;
    }
    return slot_stage_bytes_overflow(slot, data, len, aligned);
}

static inline bool bytes_equal_fast(const uint8_t *a, const uint8_t *b, size_t len) {
    if (len == 32) {
        uint64_t a0, a1, a2, a3, b0, b1, b2, b3;
        memcpy(&a0, a, 8);
        memcpy(&a1, a + 8, 8);
        memcpy(&a2, a + 16, 8);
        memcpy(&a3, a + 24, 8);
        memcpy(&b0, b, 8);
        memcpy(&b1, b + 8, 8);
        memcpy(&b2, b + 16, 8);
        memcpy(&b3, b + 24, 8);
        return ((a0 ^ b0) | (a1 ^ b1) | (a2 ^ b2) | (a3 ^ b3)) == 0;
    }
    if (len == 16) {
        uint64_t a0, a1, b0, b1;
        memcpy(&a0, a, 8);
        memcpy(&a1, a + 8, 8);
        memcpy(&b0, b, 8);
        memcpy(&b1, b + 8, 8);
        return ((a0 ^ b0) | (a1 ^ b1)) == 0;
    }
    if (len == 4) {
        uint32_t a0, b0;
        memcpy(&a0, a, 4);
        memcpy(&b0, b, 4);
        return a0 == b0;
    }
    if (len == 8) {
        uint64_t a0, b0;
        memcpy(&a0, a, 8);
        memcpy(&b0, b, 8);
        return a0 == b0;
    }
    return memcmp(a, b, len) == 0;
}

static inline void bind_bytes_args(
    RefractMTL4Slot *slot,
    __unsafe_unretained id<MTL4ArgumentTable> arg_table,
    RefractSetAddressFn set_addr,
    const RefractMetalBytesBinding *bytes_bindings,
    size_t bytes_count
) {
    uint64_t const_base = slot->const_gpu_addr;
    for (size_t i = 0; i < bytes_count; i++) {
        uint32_t idx = bytes_bindings[i].index;
        size_t len = (size_t)bytes_bindings[i].length;
        uint32_t bit = 1u << idx;
        if ((slot->bound_mask & bit) != 0 && slot->bound_const_len[idx] == len) {
            uint64_t prev_addr = slot->bound_addr[idx];
            if (prev_addr >= const_base && prev_addr + len <= const_base + slot->const_offset) {
                if (bytes_equal_fast(slot->const_cpu_ptr + (prev_addr - const_base), (const uint8_t *)bytes_bindings[i].data, len)) {
                    continue;
                }
            }
        }
        uint64_t addr = slot_stage_bytes(slot, bytes_bindings[i].data, len);
        const_base = slot->const_gpu_addr;
        set_addr(arg_table, @selector(setAddress:atIndex:), (MTLGPUAddress)addr, (NSUInteger)idx);
        slot->bound_addr[idx] = addr;
        slot->bound_const_len[idx] = (uint32_t)len;
        slot->bound_mask |= bit;
    }
}

static inline void bind_compute_args(
    RefractMTL4Slot *slot,
    RefractMetalPipeline pipeline,
    const RefractMetalBufferBinding *buffers,
    size_t buffer_count,
    const RefractMetalBytesBinding *bytes_bindings,
    size_t bytes_count
) {
    __unsafe_unretained id<MTL4ComputeCommandEncoder> enc = slot->enc;
    __unsafe_unretained id<MTL4ArgumentTable> arg_table = slot->arg_table;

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
        __unsafe_unretained id<MTLComputePipelineState> pipe = (__bridge id<MTLComputePipelineState>)pipeline;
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
            slot->bound_const_len[idx] = 0;
            slot->bound_mask |= bit;
        }
    }

    if (bytes_count > 0) {
        bind_bytes_args(slot, arg_table, set_addr, bytes_bindings, bytes_count);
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
    if (__builtin_expect(slot->is_reusable, 0)) {
        tape_record_dispatch(slot, REFRACT_TAPE_DISPATCH_THREADS, pipeline,
            grid_x, grid_y, grid_z, tg_x, tg_y, tg_z,
            NULL, 0, buffers, buffer_count, bytes_bindings, bytes_count);
        return;
    }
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
    if (__builtin_expect(slot->is_reusable, 0)) {
        tape_record_dispatch(slot, REFRACT_TAPE_DISPATCH_TG, pipeline,
            tg_grid_x, tg_grid_y, tg_grid_z, tg_x, tg_y, tg_z,
            NULL, 0, buffers, buffer_count, bytes_bindings, bytes_count);
        return;
    }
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

static inline void bind_compute_args_addr(
    RefractMTL4Slot *slot,
    RefractMetalPipeline pipeline,
    const RefractMetalAddressBinding *buffers,
    size_t buffer_count,
    const RefractMetalBytesBinding *bytes_bindings,
    size_t bytes_count
) {
    __unsafe_unretained id<MTL4ComputeCommandEncoder> enc = slot->enc;
    __unsafe_unretained id<MTL4ArgumentTable> arg_table = slot->arg_table;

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
        __unsafe_unretained id<MTLComputePipelineState> pipe = (__bridge id<MTLComputePipelineState>)pipeline;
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
            slot->bound_const_len[idx] = 0;
            slot->bound_mask |= bit;
        }
    }

    if (bytes_count > 0) {
        bind_bytes_args(slot, arg_table, set_addr, bytes_bindings, bytes_count);
    }

    slot->dispatch_count++;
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
    if (__builtin_expect(slot->is_reusable, 0)) {
        tape_record_dispatch(slot, REFRACT_TAPE_DISPATCH_INDIRECT, pipeline,
            indirect_gpu_address, 0, 0, tg_x, tg_y, tg_z,
            NULL, 0, buffers, buffer_count, bytes_bindings, bytes_count);
        return;
    }
    bind_compute_args(slot, pipeline, buffers, buffer_count, bytes_bindings, bytes_count);
    MTLSize tg = MTLSizeMake((NSUInteger)tg_x, (NSUInteger)tg_y, (NSUInteger)tg_z);
    slot->dispatch_tg_indirect_fn(
        slot->enc,
        @selector(dispatchThreadgroupsWithIndirectBuffer:threadsPerThreadgroup:),
        (MTLGPUAddress)indirect_gpu_address,
        tg
    );
}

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
) {
    RefractMTL4Slot *slot = (RefractMTL4Slot *)encoder;
    if (__builtin_expect(slot->is_reusable, 0)) {
        tape_record_dispatch(slot, REFRACT_TAPE_DISPATCH_THREADS, pipeline,
            grid_x, grid_y, grid_z, tg_x, tg_y, tg_z,
            buffers, buffer_count, NULL, 0, bytes_bindings, bytes_count);
        return;
    }
    bind_compute_args_addr(slot, pipeline, buffers, buffer_count, bytes_bindings, bytes_count);
    MTLSize grid = MTLSizeMake((NSUInteger)grid_x, (NSUInteger)grid_y, (NSUInteger)grid_z);
    MTLSize tg = MTLSizeMake((NSUInteger)tg_x, (NSUInteger)tg_y, (NSUInteger)tg_z);
    slot->dispatch_threads_fn(
        slot->enc,
        @selector(dispatchThreads:threadsPerThreadgroup:),
        grid,
        tg
    );
}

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
) {
    RefractMTL4Slot *slot = (RefractMTL4Slot *)encoder;
    if (__builtin_expect(slot->is_reusable, 0)) {
        tape_record_dispatch(slot, REFRACT_TAPE_DISPATCH_TG, pipeline,
            tg_grid_x, tg_grid_y, tg_grid_z, tg_x, tg_y, tg_z,
            buffers, buffer_count, NULL, 0, bytes_bindings, bytes_count);
        return;
    }
    bind_compute_args_addr(slot, pipeline, buffers, buffer_count, bytes_bindings, bytes_count);
    MTLSize grid = MTLSizeMake((NSUInteger)tg_grid_x, (NSUInteger)tg_grid_y, (NSUInteger)tg_grid_z);
    MTLSize tg = MTLSizeMake((NSUInteger)tg_x, (NSUInteger)tg_y, (NSUInteger)tg_z);
    slot->dispatch_tg_fn(
        slot->enc,
        @selector(dispatchThreadgroups:threadsPerThreadgroup:),
        grid,
        tg
    );
}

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
) {
    RefractMTL4Slot *slot = (RefractMTL4Slot *)encoder;
    if (__builtin_expect(slot->is_reusable, 0)) {
        tape_record_dispatch(slot, REFRACT_TAPE_DISPATCH_INDIRECT, pipeline,
            indirect_gpu_address, 0, 0, tg_x, tg_y, tg_z,
            buffers, buffer_count, NULL, 0, bytes_bindings, bytes_count);
        return;
    }
    bind_compute_args_addr(slot, pipeline, buffers, buffer_count, bytes_bindings, bytes_count);
    MTLSize tg = MTLSizeMake((NSUInteger)tg_x, (NSUInteger)tg_y, (NSUInteger)tg_z);
    slot->dispatch_tg_indirect_fn(
        slot->enc,
        @selector(dispatchThreadgroupsWithIndirectBuffer:threadsPerThreadgroup:),
        (MTLGPUAddress)indirect_gpu_address,
        tg
    );
}

void refract_metal_compute_end(RefractMetalComputeEncoder encoder) {
    if (encoder == NULL) {
        return;
    }
    RefractMTL4Slot *slot = (RefractMTL4Slot *)encoder;
    if (slot->enc_ref != NULL) {
        @autoreleasepool {
            slot->enc_end_fn(slot->enc, @selector(endEncoding));
            void *ref = slot->enc_ref;
            slot->enc_ref = NULL;
            slot->enc = nil;
            id<MTL4ComputeCommandEncoder> enc = (id<MTL4ComputeCommandEncoder>)CFBridgingRelease(ref);
            (void)enc;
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
        id<MTL4ComputeCommandEncoder> enc =
            slot->cb_compute_enc_fn(slot->cb, @selector(computeCommandEncoder));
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
    __unsafe_unretained id<MTL4ComputeCommandEncoder> enc = (__bridge id<MTL4ComputeCommandEncoder>)encoder;
    __unsafe_unretained id<MTLBuffer> s = (__bridge id<MTLBuffer>)src;
    __unsafe_unretained id<MTLBuffer> d = (__bridge id<MTLBuffer>)dst;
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
        __unsafe_unretained id<MTLBuffer> s = (__bridge id<MTLBuffer>)src;
        __unsafe_unretained id<MTLBuffer> d = (__bridge id<MTLBuffer>)dst;
        id<MTL4ComputeCommandEncoder> enc =
            slot->cb_compute_enc_fn(slot->cb, @selector(computeCommandEncoder));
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

static bool slot_commit_internal(RefractMTL4Slot *slot, bool want_timing) {
    RefractQueueBox *qbox = slot->queue_box;
    RefractDeviceBox *dev_box = qbox->dev_box;

    if (slot->begun && !slot->ended) {
        slot->cb_end_fn(slot->cb, @selector(endCommandBuffer));
        slot->ended = true;
    }

    if (__builtin_expect(atomic_load_explicit(&dev_box->long_dirty, memory_order_acquire), 0)) {
        os_unfair_lock_lock(&dev_box->long_lock);
        dev_box_flush_long_residency_locked(dev_box);
        os_unfair_lock_unlock(&dev_box->long_lock);
    }
    if (__builtin_expect(atomic_load_explicit(&dev_box->transient_dirty, memory_order_acquire), 0)) {
        os_unfair_lock_lock(&dev_box->transient_lock);
        dev_box_flush_transient_residency_locked(dev_box);
        os_unfair_lock_unlock(&dev_box->transient_lock);
    }

    if (__builtin_expect(!want_timing, 1)) {
        os_unfair_lock_lock(&qbox->lock);
        uint64_t prev_val = qbox->next_event_val;
        uint64_t sig_val = ++qbox->next_event_val;
        slot->signal_value = sig_val;
        slot->gpu_start_s = 0.0;
        slot->gpu_end_s = 0.0;
        slot->has_feedback = false;
        atomic_store_explicit(&slot->feedback_done, true, memory_order_release);

        if (prev_val > 0 && qbox->signaled_value_fn(qbox->event, @selector(signaledValue)) < prev_val) {
            qbox->wait_q_event_fn(qbox->q4, @selector(waitForEvent:value:), qbox->event, prev_val);
        }
        __unsafe_unretained id<MTL4CommandBuffer> cb = slot->cb;
        qbox->commit_fn(qbox->q4, @selector(commit:count:), &cb, 1);
        qbox->signal_event_fn(qbox->q4, @selector(signalEvent:value:), qbox->event, sig_val);
        slot->committed = true;
        os_unfair_lock_unlock(&qbox->lock);
        return true;
    }

    @autoreleasepool {
        os_unfair_lock_lock(&qbox->lock);
        uint64_t prev_val = qbox->next_event_val;
        uint64_t sig_val = ++qbox->next_event_val;
        slot->signal_value = sig_val;
        slot->gpu_start_s = 0.0;
        slot->gpu_end_s = 0.0;
        if (slot->feedback_err_ref != NULL) {
            NSError *old_e = (NSError *)CFBridgingRelease(slot->feedback_err_ref);
            (void)old_e;
            slot->feedback_err_ref = NULL;
        }
        slot->has_feedback = true;
        atomic_store_explicit(&slot->feedback_done, false, memory_order_release);

        MTL4CommitOptions *opts = [[MTL4CommitOptions alloc] init];
        [opts addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
            if (atomic_exchange_explicit(&slot->active_counted, false, memory_order_acq_rel)) {
                dev_box_decrement_active_cmd_n(dev_box, 1);
            }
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

        if (prev_val > 0 && qbox->signaled_value_fn(qbox->event, @selector(signaledValue)) < prev_val) {
            qbox->wait_q_event_fn(qbox->q4, @selector(waitForEvent:value:), qbox->event, prev_val);
        }
        __unsafe_unretained id<MTL4CommandBuffer> cb = slot->cb;
        [qbox->q4 commit:&cb count:1 options:opts];
        qbox->signal_event_fn(qbox->q4, @selector(signalEvent:value:), qbox->event, sig_val);
        slot->committed = true;
        os_unfair_lock_unlock(&qbox->lock);
        return true;
    }
}

bool refract_metal_cmd_commit(RefractMetalCommandBuffer cmd) {
    if (cmd == NULL) {
        return false;
    }
    return slot_commit_internal((RefractMTL4Slot *)cmd, false);
}

bool refract_metal_cmd_commit_with_timing(RefractMetalCommandBuffer cmd) {
    if (cmd == NULL) {
        return false;
    }
    return slot_commit_internal((RefractMTL4Slot *)cmd, true);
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
    RefractMTL4Slot *slot = (RefractMTL4Slot *)cmd;
    if (!slot->has_feedback) {
        slot_wait_event(slot);
        if (out_timing != NULL) {
            out_timing->kernel_start_s = 0.0;
            out_timing->kernel_end_s = 0.0;
            out_timing->gpu_start_s = 0.0;
            out_timing->gpu_end_s = 0.0;
            out_timing->status = (int32_t)MTLCommandBufferStatusCompleted;
        }
        return true;
    }

    @autoreleasepool {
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
    if (cmd == NULL) {
        return false;
    }
    if (!slot_commit_internal((RefractMTL4Slot *)cmd, out_timing != NULL)) {
        return false;
    }
    return refract_metal_cmd_wait(cmd, out_timing, err_buf, err_buf_len);
}

bool refract_metal_cmd_replay_and_wait(
    RefractMetalCommandBuffer cmd,
    RefractMetalCommandTiming *out_timing,
    char *err_buf,
    size_t err_buf_len
) {
    if (cmd == NULL) {
        return false;
    }
    RefractMTL4Slot *slot = (RefractMTL4Slot *)cmd;
    RefractDeviceBox *dev_box = slot->queue_box->dev_box;
    if (!slot_replay_tape(slot)) {
        return false;
    }
    atomic_store_explicit(&slot->active_counted, true, memory_order_release);
    atomic_fetch_add_explicit(&dev_box->active_cmd_count, 1, memory_order_acq_rel);
    if (!slot_commit_internal(slot, out_timing != NULL)) {
        if (atomic_exchange_explicit(&slot->active_counted, false, memory_order_acq_rel)) {
            dev_box_decrement_active_cmd_n(dev_box, 1);
        }
        return false;
    }
    return refract_metal_cmd_wait(cmd, out_timing, err_buf, err_buf_len);
}

extern void *objc_autoreleasePoolPush(void);
extern void objc_autoreleasePoolPop(void *pool);

void *refract_metal_autorelease_pool_push(void) {
    return objc_autoreleasePoolPush();
}

void refract_metal_autorelease_pool_pop(void *pool) {
    if (pool != NULL) {
        objc_autoreleasePoolPop(pool);
    }
}
