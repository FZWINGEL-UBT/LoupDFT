# LoupDFT build (run in WSL or on a Linux workstation).
#
#   make -j8 BUILD=$HOME/build/loupdft CUDA_ARCH=sm_120
#
# Objects go to $(BUILD)/$(CUDA_ARCH)/ so two architectures never share object files.
# The library is $(BUILD)/$(CUDA_ARCH)/libloupdft.so; nothing is copied into the source tree.
#
# AMD ROCm (HIP) build of the same sources, PLAN.md section 13 (tools/build_hip.sh):
#
#   make -j8 GPU=hip BUILD=$HOME/build/loupdft HIP_ARCH=gfx90a,gfx942,gfx1100
#
# One fat library for every listed target, in $(BUILD)/<targets joined by '-'>/libloupdft.so.
GPU ?= cuda

CUDA_HOME ?= /usr/local/cuda
# headers and libraries, where they are not under CUDA_HOME/include and CUDA_HOME/lib64 (conda toolchains)
CUDA_INC  ?= $(CUDA_HOME)/include
CUDA_LIB  ?= $(CUDA_HOME)/lib64
NVCC      ?= $(CUDA_HOME)/bin/nvcc
CXX       ?= g++
CUDA_ARCH ?= sm_120
BUILD     ?= build
OPT       ?= -O3

ifeq ($(GPU),hip)
ROCM_PATH ?= /opt/rocm
HIPCC     ?= $(ROCM_PATH)/bin/hipcc
HIP_ARCH  ?= gfx90a,gfx942,gfx1100
comma     := ,
OBJDIR    := $(BUILD)/$(subst $(comma),-,$(HIP_ARCH))
INC      := -Iinclude -Isrc
# -x hip: the .cu files are HIP sources. Device lambdas need no flag under HIP-Clang. -Wno-unused-value:
# hipError_t is nodiscard, and cleanup paths ignore it on purpose (as the CUDA build does).
NVFLAGS  := -x hip -std=c++20 $(OPT) $(foreach a,$(subst $(comma), ,$(HIP_ARCH)),--offload-arch=$(a)) \
            -DLDFT_HIP -D__HIP_PLATFORM_AMD__ $(INC) -fPIC -Wall -Wno-unknown-pragmas -Wno-unused-value $(EXTRA_HIPFLAGS)
CXXFLAGS := -std=c++20 $(OPT) -fPIC -fopenmp -Wall -Wextra -Wno-unknown-pragmas $(INC) \
            -DLDFT_HIP -D__HIP_PLATFORM_AMD__ -I$(ROCM_PATH)/include
LDLIBS   := -L$(ROCM_PATH)/lib -Wl,-rpath,$(ROCM_PATH)/lib \
            -lhipfft -lhipblas -lrocsolver -lrocblas -lamdhip64 -lgomp -lpthread -ldl $(EXTRA_LDLIBS)
NVCC     := $(HIPCC)
else
OBJDIR    := $(BUILD)/$(CUDA_ARCH)
INC      := -Iinclude -Isrc
# cross-execution-space-call: a host-only function called from host+device code is an error, not
# silent garbage on the device (28 Nov 2026: integer-argument sqrt/pow in generated XC code).
NVFLAGS  := -std=c++20 $(OPT) -arch=$(CUDA_ARCH) --extended-lambda -Werror cross-execution-space-call $(INC) \
            -Xcompiler -fPIC -Xcompiler -fopenmp -Xcompiler -Wall -Xcompiler -Wno-unknown-pragmas
CXXFLAGS := -std=c++20 $(OPT) -fPIC -fopenmp -Wall -Wextra -Wno-unknown-pragmas $(INC) -I$(CUDA_INC)
LDLIBS   := -L$(CUDA_LIB) -Wl,-rpath,$(CUDA_LIB) \
            -lcufft -lcublas -lcublasLt -lcusolver -lcudart -lgomp -lpthread -ldl $(EXTRA_LDLIBS)

endif
LIB       := $(OBJDIR)/libloupdft.so

CU_SRC  := $(shell find src -name '*.cu' | sort)
CPP_SRC := $(shell find src -name '*.cpp' | sort)
OBJ     := $(patsubst src/%.cu,$(OBJDIR)/%.cu.o,$(CU_SRC)) $(patsubst src/%.cpp,$(OBJDIR)/%.cpp.o,$(CPP_SRC))
DEP     := $(OBJ:.o=.d)

.PHONY: all clean layers
all: $(LIB)

$(LIB): $(OBJ)
	$(CXX) -shared -o $@ $(OBJ) $(LDLIBS) $(EXTRA_LDFLAGS)

$(OBJDIR)/%.cu.o: src/%.cu
	@mkdir -p $(dir $@)
	$(NVCC) $(NVFLAGS) -MMD -MP -MF $(@:.o=.d) -c $< -o $@

$(OBJDIR)/%.cpp.o: src/%.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -MMD -MP -MF $(@:.o=.d) -c $< -o $@

layers:
	python3 tools/check_layers.py

clean:
	rm -rf $(OBJDIR)

-include $(DEP)
