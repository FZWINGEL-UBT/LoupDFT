# LoupDFT build (run in WSL or on a Linux workstation).
#
#   make -j8 BUILD=$HOME/build/loupdft CUDA_ARCH=sm_120
#
# Objects go to $(BUILD)/$(CUDA_ARCH)/ so two architectures never share object files.
# The library is $(BUILD)/$(CUDA_ARCH)/libloupdft.so; nothing is copied into the source tree.

CUDA_HOME ?= /usr/local/cuda
# headers and libraries, where they are not under CUDA_HOME/include and CUDA_HOME/lib64 (conda toolchains)
CUDA_INC  ?= $(CUDA_HOME)/include
CUDA_LIB  ?= $(CUDA_HOME)/lib64
NVCC      ?= $(CUDA_HOME)/bin/nvcc
CXX       ?= g++
CUDA_ARCH ?= sm_120
BUILD     ?= build
OPT       ?= -O3
OBJDIR    := $(BUILD)/$(CUDA_ARCH)
LIB       := $(OBJDIR)/libloupdft.so

INC      := -Iinclude -Isrc
# cross-execution-space-call: a host-only function called from host+device code is an error, not
# silent garbage on the device (28 Nov 2026: integer-argument sqrt/pow in generated XC code).
NVFLAGS  := -std=c++20 $(OPT) -arch=$(CUDA_ARCH) --extended-lambda -Werror cross-execution-space-call $(INC) \
            -Xcompiler -fPIC -Xcompiler -fopenmp -Xcompiler -Wall -Xcompiler -Wno-unknown-pragmas
CXXFLAGS := -std=c++20 $(OPT) -fPIC -fopenmp -Wall -Wextra -Wno-unknown-pragmas $(INC) -I$(CUDA_INC)
LDLIBS   := -L$(CUDA_LIB) -Wl,-rpath,$(CUDA_LIB) \
            -lcufft -lcublas -lcublasLt -lcusolver -lcudart -lgomp -lpthread -ldl $(EXTRA_LDLIBS)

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
