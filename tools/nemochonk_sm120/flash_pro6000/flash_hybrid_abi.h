// SPDX-License-Identifier: Apache-2.0
// Shared host/device ABI for NemoChonk-Flash-422B (1x / 2x RTX PRO 6000) MoET Hybrid
// (GPU+CPU MXFP4 inside CUDA graphs, H_latent=1536, N_inter=7168, E=512, topk=10, 37 MoE layers).
#pragma once
#include <stdint.h>

#define FLASH_MAX_LAYERS 40
#define FLASH_H 1536
#define FLASH_N 7168
#define FLASH_E 512
#define FLASH_TOPK 10
#define FLASH_MAX_M 32
#define FLASH_MAX_PAIRS (FLASH_MAX_M * FLASH_TOPK)  // 320

#define FLASH_W1_BYTES (FLASH_N * (FLASH_H / 2))     // 5,505,024
#define FLASH_W1S_BYTES (FLASH_N * (FLASH_H / 32))   //   344,064
#define FLASH_W2_BYTES (FLASH_H * (FLASH_N / 2))     // 5,505,024
#define FLASH_W2S_BYTES (FLASH_H * (FLASH_N / 32))   //   344,064
#define FLASH_REC_BYTES (FLASH_W1_BYTES + FLASH_W1S_BYTES + FLASH_W2_BYTES + FLASH_W2S_BYTES)  // 11,698,176

// Pinned device-mapped request mailbox (one per MoE layer on rank 0)
struct alignas(64) FlashRequest {
    volatile uint32_t seq;             // bumped by GPU publish() with release.sys
    int32_t num_tokens;                // M (1..FLASH_MAX_M)
    int32_t num_misses;                // count of missing pairs (0..FLASH_MAX_PAIRS)
    int32_t num_all_pairs;             // total routed pairs (M * topk)
    uint64_t t_pub_gpu_ns;             // %globaltimer at publish
    int16_t miss_tok[FLASH_MAX_PAIRS]; // token index per missing pair
    int16_t miss_exp[FLASH_MAX_PAIRS]; // global expert id (0..511) per missing pair
    float miss_wt[FLASH_MAX_PAIRS];    // router weight per missing pair
    int16_t all_ids[FLASH_MAX_PAIRS];  // all routed global ids (for lock-free host LRU!)
    alignas(16) uint16_t x_bf16[FLASH_MAX_M * FLASH_H];  // latent inputs [M, 1536] in BF16 (16B aligned for uint4)
};

// Pinned device-mapped ack + fp32 staging output (one per MoE layer on rank 0)
struct alignas(64) FlashAck {
    volatile uint32_t seq;             // set to req->seq by CPU dispatcher after staging written
    int32_t status;                    // 0 = OK, non-zero = error
    uint64_t t_wait_begin_gpu_ns;      // %globaltimer at wait_inject start (from previous step)
    uint64_t t_wait_end_gpu_ns;        // %globaltimer at wait_inject ack
    alignas(16) float staging[FLASH_MAX_M * FLASH_H]; // accumulated CPU weighted outputs [M, 1536] in fp32
};
