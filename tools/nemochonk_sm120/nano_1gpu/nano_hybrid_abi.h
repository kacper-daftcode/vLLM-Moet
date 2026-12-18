// SPDX-License-Identifier: Apache-2.0
// Shared host/device ABI for NemoChonk-Nano 1x RTX 5090 MoET Hybrid (GPU+CPU MXFP4 inside CUDA graphs).
#pragma once
#include <stdint.h>

#define NANO_MAX_LAYERS 32
#define NANO_H 768
#define NANO_N 4096
#define NANO_E 512
#define NANO_TOPK 10
#define NANO_MAX_M 32
#define NANO_MAX_PAIRS (NANO_MAX_M * NANO_TOPK)  // 320

#define NANO_W1_BYTES (NANO_N * (NANO_H / 2))     // 1,572,864
#define NANO_W1S_BYTES (NANO_N * (NANO_H / 32))   //    98,304
#define NANO_W2_BYTES (NANO_H * (NANO_N / 2))     // 1,572,864
#define NANO_W2S_BYTES (NANO_H * (NANO_N / 32))   //    98,304
#define NANO_REC_BYTES (NANO_W1_BYTES + NANO_W1S_BYTES + NANO_W2_BYTES + NANO_W2S_BYTES)  // 3,342,336

// Pinned device-mapped request mailbox (one per MoE layer)
struct alignas(64) NanoRequest {
    volatile uint32_t seq;             // bumped by GPU publish() with release.sys
    int32_t num_tokens;                // M (1..NANO_MAX_M)
    int32_t num_misses;                // count of missing pairs (0..NANO_MAX_PAIRS)
    int32_t num_all_pairs;             // total routed pairs (M * topk)
    uint64_t t_pub_gpu_ns;             // %globaltimer at publish
    int16_t miss_tok[NANO_MAX_PAIRS];  // token index per missing pair
    int16_t miss_exp[NANO_MAX_PAIRS];  // global expert id (0..511) per missing pair
    float miss_wt[NANO_MAX_PAIRS];     // router weight per missing pair
    int16_t all_ids[NANO_MAX_PAIRS];   // all routed global ids (for lock-free host LRU!)
    alignas(16) uint16_t x_bf16[NANO_MAX_M * NANO_H];  // latent inputs [M, 768] in BF16 (16B aligned for uint4)
};

// Pinned device-mapped ack + fp32 staging output (one per MoE layer)
struct alignas(64) NanoAck {
    volatile uint32_t seq;             // set to req->seq by CPU dispatcher after staging written
    int32_t status;                    // 0 = OK, non-zero = error
    uint64_t t_wait_begin_gpu_ns;      // %globaltimer at wait_inject start (from previous step)
    uint64_t t_wait_end_gpu_ns;        // %globaltimer at wait_inject ack
    alignas(16) float staging[NANO_MAX_M * NANO_H]; // accumulated CPU weighted outputs [M, 768] in fp32
};
