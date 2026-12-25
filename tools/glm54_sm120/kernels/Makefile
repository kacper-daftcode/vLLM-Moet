# SPDX-License-Identifier: Apache-2.0
# Makefile — 100% CPU-Only CUDA 13.0.3 SM120 (`sm_120a`) Build & Fail-Closed Certification
# for GLM-5.4 Blackwell Kernel Suite (tools/glm54_sm120/kernels/).
#
# STRICT SAFETY:
#   - NEVER touches any GPU or running container.
#   - Runs exclusively under `--runtime runc --cpus 16 -e CUDA_VISIBLE_DEVICES= -e NVIDIA_VISIBLE_DEVICES=void`
#     using cached `nvidia/cuda:13.0.3-devel-ubuntu24.04`.

SHELL        := /bin/bash
CUDA_IMAGE   ?= nvidia/cuda:13.0.3-devel-ubuntu24.04
DOCKER       ?= $(shell docker info >/dev/null 2>&1 && echo docker || echo "sudo -n docker")
UID_GID      := $(shell id -u):$(shell id -g)
KERNELS_DIR  := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
BUILD_DIR    := $(KERNELS_DIR)/build
EXL3_DIR     := $(BUILD_DIR)/exl3_sass

DOCKER_RUN   := $(DOCKER) run --rm --runtime runc --cpus 16 \
                  -u $(UID_GID) \
                  -e CUDA_VISIBLE_DEVICES= \
                  -e NVIDIA_VISIBLE_DEVICES=void \
                  -v $(KERNELS_DIR):/work -w /work \
                  $(CUDA_IMAGE)

NVCC_FLAGS   := -std=c++20 \
                -gencode arch=compute_120a,code=sm_120a \
                -O3 --use_fast_math \
                -Xfatbin=--compress-mode=none \
                --ptxas-options=-v

MODULES      := glm54_dualbank_mla_sm120 \
                glm54_loop_boundary_sm120 \
                glm54_dsa_indexer_topk_sm120 \
                glm54_router_topk_sm120

CUBINS       := $(addprefix $(BUILD_DIR)/,$(addsuffix .cubin,$(MODULES)))
FATBINS      := $(addprefix $(BUILD_DIR)/,$(addsuffix .fatbin,$(MODULES)))
OBJS         := $(addprefix $(BUILD_DIR)/,$(addsuffix .o,$(MODULES)))
SOS          := $(addprefix $(BUILD_DIR)/lib,$(addsuffix .so,$(MODULES)))
SASS_DUMPS   := $(addprefix $(BUILD_DIR)/,$(addsuffix .sass,$(MODULES)))

.PHONY: all cuda shared exl3 sass verify clean

all: cuda shared exl3 sass verify

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

cuda: $(BUILD_DIR) $(CUBINS) $(FATBINS) $(OBJS)

shared: $(BUILD_DIR) $(SOS)

$(BUILD_DIR)/%.cubin: %.cu | $(BUILD_DIR)
	@echo "[NVCC sm_120a CUBIN] $< -> $@"
	$(DOCKER_RUN) bash -c "nvcc $(NVCC_FLAGS) -cubin $< -o build/$*.cubin 2>&1 | tee build/$*.ptxas.log; exit \$${PIPESTATUS[0]}"

$(BUILD_DIR)/%.fatbin: %.cu | $(BUILD_DIR)
	@echo "[NVCC sm_120a FATBIN] $< -> $@"
	$(DOCKER_RUN) nvcc $(NVCC_FLAGS) -fatbin $< -o build/$*.fatbin

$(BUILD_DIR)/%.o: %.cu | $(BUILD_DIR)
	@echo "[NVCC sm_120a OBJ] $< -> $@"
	$(DOCKER_RUN) nvcc $(NVCC_FLAGS) -Xcompiler -fPIC -c $< -o build/$*.o

$(BUILD_DIR)/lib%.so: %.cu | $(BUILD_DIR)
	@echo "[NVCC sm_120a SHARED] $< -> $@"
	$(DOCKER_RUN) nvcc $(NVCC_FLAGS) -Xcompiler -fPIC -shared $< -o build/lib$*.so

exl3: | $(BUILD_DIR)
	@echo "[CUBIT SM120 EXL3 SASS] Generating & CUBIT_VERIFY all 28 GLM-5.4 canons"
	python3 $(KERNELS_DIR)/gen_glm54_exl3_sass.py --preset all --assemble --out-dir $(EXL3_DIR)

sass: cuda shared exl3
	@echo "[CUOBJDUMP -SASS] Disassembling all CUDA cubins, .so shared libs & Cubit EXL3 SM120 cubins"
	$(DOCKER_RUN) bash -c '\
	  set -euo pipefail; \
	  for m in $(MODULES); do \
	    cuobjdump -sass build/$$m.cubin > build/$$m.sass; \
	    cuobjdump -sass build/lib$$m.so > build/lib$$m.so.sass; \
	    nm -D --defined-only build/lib$$m.so > build/lib$$m.so.nm; \
	  done; \
	  for c in build/exl3_sass/*.cubin; do \
	    cuobjdump -sass "$$c" > "$${c%.cubin}.cuobjdump.sass"; \
	  done'

verify: sass
	@echo "[VERIFY] Running fail-closed SASS audit + CPU numerical reference tests"
	python3 $(KERNELS_DIR)/verify_glm54_kernels_cpu.py --build-dir $(BUILD_DIR)

clean:
	rm -rf $(BUILD_DIR)
