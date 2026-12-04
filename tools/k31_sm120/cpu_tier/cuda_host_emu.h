// cuda_host_emu.h — what cpu_tier_cuda.cu uses of CUDA, for a build of that file by the host compiler
// (cuda_host_emu.py rewrites its launch syntax and PTX statements; everything else compiles as it is). For tests
// without a GPU: the kernels' logic - indexing, the mailbox layout, the protocol with the host dispatcher, the
// argument checks - runs on CPU tensors. It does not model a GPU: no streams or graphs (a launch runs to its end
// before it returns), no device memory, and the kernels are the host compiler's code, not ptxas's.
//
// A launch runs the grid's blocks one after another, in the calling thread. A kernel without __syncthreads() runs
// its threads one after another; a kernel with barriers gets one fiber per GPU thread of the block: every fiber
// runs to its next __syncthreads() (or to its end) before any of them goes on, in thread order - one of the orders
// a GPU may take, always the same one. __shared__ variables are function statics: shared by a block's threads, and
// safe across blocks only because the blocks do not overlap in time and every block writes them before it reads
// them.
#pragma once
#include <atomic>
#include <functional>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <ucontext.h>
#include <vector>

struct alignas(16) uint4 {   // CUDA's 16-byte vector: the same alignment, so a misaligned copy faults here too
    unsigned int x, y, z, w;
};
struct dim3 {
    unsigned int x, y, z;
    dim3(unsigned int x_ = 1, unsigned int y_ = 1, unsigned int z_ = 1) : x(x_), y(y_), z(z_) {}
};

typedef int cudaError_t;
typedef void* cudaStream_t;
enum { cudaSuccess = 0, cudaErrorMemoryAllocation = 2 };
enum { cudaMemcpyHostToDevice = 1 };
enum { cudaHostAllocPortable = 1, cudaHostAllocMapped = 2, cudaHostRegisterPortable = 1 };

namespace k31_emu {

struct Ctx {
    dim3 thread, block, block_dim, grid_dim;
};
inline thread_local Ctx* cur = nullptr;

struct Block {   // the block whose threads are running as fibers
    ucontext_t scheduler;
    std::vector<ucontext_t> fibers;
    std::vector<Ctx> ctx;
    std::vector<char> done;
    const std::function<void()>* body = nullptr;
    unsigned running = 0;
};
inline thread_local Block* block_running = nullptr;
inline thread_local std::vector<char> fiber_stacks;
constexpr size_t FIBER_STACK = 128 * 1024;

inline void fiber_entry() {
    Block* const b = block_running;
    (*b->body)();
    b->done[b->running] = 1;   // the fiber's uc_link takes it back to the scheduler
}

inline unsigned long long globaltimer() {
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (unsigned long long)ts.tv_sec * 1000000000ull + (unsigned long long)ts.tv_nsec;
}
inline uint32_t load_acquire(const volatile uint32_t* p) { return __atomic_load_n(p, __ATOMIC_ACQUIRE); }
inline void store_release(volatile uint32_t* p, uint32_t v) { __atomic_store_n(p, v, __ATOMIC_RELEASE); }

template <class K>
struct Launcher {
    dim3 grid, block;
    bool barriers;
    K kernel;

    template <class... A>
    void operator()(A... args) const {   // by value, as a launch passes its arguments
        const unsigned nt = block.x * block.y * block.z;
        const auto index = [&](unsigned t) { return dim3(t % block.x, (t / block.x) % block.y, t / (block.x * block.y)); };
        const std::function<void()> body = [&] { kernel(args...); };
        Ctx* const saved = cur;
        for (unsigned bz = 0; bz < grid.z; ++bz)
            for (unsigned by = 0; by < grid.y; ++by)
                for (unsigned bx = 0; bx < grid.x; ++bx) {
                    const dim3 b(bx, by, bz);
                    if (!barriers) {
                        Ctx c{dim3(), b, block, grid};
                        cur = &c;
                        for (unsigned t = 0; t < nt; ++t) {
                            c.thread = index(t);
                            kernel(args...);
                        }
                        continue;
                    }
                    Block blk;
                    blk.fibers.resize(nt);
                    blk.ctx.resize(nt);
                    blk.done.assign(nt, 0);
                    blk.body = &body;
                    if (fiber_stacks.size() < (size_t)nt * FIBER_STACK) fiber_stacks.resize((size_t)nt * FIBER_STACK);
                    for (unsigned t = 0; t < nt; ++t) {
                        getcontext(&blk.fibers[t]);
                        blk.fibers[t].uc_stack.ss_sp = fiber_stacks.data() + (size_t)t * FIBER_STACK;
                        blk.fibers[t].uc_stack.ss_size = FIBER_STACK;
                        blk.fibers[t].uc_link = &blk.scheduler;
                        makecontext(&blk.fibers[t], fiber_entry, 0);
                        blk.ctx[t] = Ctx{index(t), b, block, grid};
                    }
                    block_running = &blk;
                    for (unsigned left = nt; left;)   // one pass = every live thread up to its next barrier
                        for (unsigned t = 0; t < nt; ++t) {
                            if (blk.done[t]) continue;
                            blk.running = t;
                            cur = &blk.ctx[t];
                            swapcontext(&blk.scheduler, &blk.fibers[t]);
                            if (blk.done[t]) --left;
                        }
                    block_running = nullptr;
                }
        cur = saved;
    }
};

template <class K>
Launcher<K> launch(dim3 grid, dim3 block, bool barriers, K kernel) {
    return Launcher<K>{grid, block, barriers, kernel};
}

}  // namespace k31_emu

#define threadIdx (::k31_emu::cur->thread)
#define blockIdx (::k31_emu::cur->block)
#define blockDim (::k31_emu::cur->block_dim)
#define gridDim (::k31_emu::cur->grid_dim)
#define __global__
#define __device__
#define __forceinline__ inline
#define __shared__ static

inline void __syncthreads() {
    ::k31_emu::Block* const b = ::k31_emu::block_running;
    if (b == nullptr) {   // cuda_host_emu.py decides from the kernel's text; this would be its mistake
        fprintf(stderr, "cuda_host_emu: __syncthreads() in a kernel that was launched without barriers\n");
        abort();
    }
    swapcontext(&b->fibers[b->running], &b->scheduler);
}
inline void __threadfence_system() { std::atomic_thread_fence(std::memory_order_seq_cst); }

// the runtime calls of the file: host memory is "device" memory here
inline cudaError_t cudaGetLastError() { return cudaSuccess; }
inline cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t n, int, cudaStream_t) {
    memcpy(dst, src, n);
    return cudaSuccess;
}
inline cudaError_t cudaHostAlloc(void** p, size_t n, unsigned) {
    return posix_memalign(p, 4096, (n + 4095) / 4096 * 4096) == 0 ? cudaSuccess : cudaErrorMemoryAllocation;
}
inline cudaError_t cudaFreeHost(void* p) {
    free(p);
    return cudaSuccess;
}
inline cudaError_t cudaHostRegister(void*, size_t, unsigned) { return cudaSuccess; }
inline cudaError_t cudaHostUnregister(void*) { return cudaSuccess; }
inline cudaError_t cudaHostGetDevicePointer(void** device, void* host, unsigned) {
    *device = host;
    return cudaSuccess;
}
typedef void* cudaEvent_t;
enum { cudaEventDisableTiming = 2 };
inline cudaError_t cudaEventCreateWithFlags(cudaEvent_t* ev, unsigned) { *ev = nullptr; return cudaSuccess; }
inline cudaError_t cudaEventDestroy(cudaEvent_t) { return cudaSuccess; }
inline cudaError_t cudaEventRecord(cudaEvent_t, cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaStreamWaitEvent(cudaStream_t, cudaEvent_t, unsigned) { return cudaSuccess; }
