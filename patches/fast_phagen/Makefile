CUDA ?= 0

ifeq ($(CUDA),1)
  CUDA_BUILD = gpu
else
  CUDA_BUILD = cpu
endif

#SRCS   = phagen_scf_2.1_dp.f
SRCS   = phagen_scf.f
MAIN_F = main.f
SO     = libphagen.so

include ../../../options.mk

# PHAGEN Fortran is serial: -fopenmp would move its large local arrays to the stack
FFLAGS := $(filter-out -fopenmp,$(FFLAGS))

GPU_OBJECTS = $(BUILDDIR)/phagen_fast.o

ifeq ($(CUDA),1)
  GPU_OBJECTS += $(BUILDDIR)/gpu/phagen_gpu.o
  GPU_CXX_LINK_FLAGS = $(CUDA_LIBDIR)/libcudart.so -Wl,-rpath,$(CUDA_LIBDIR) -lstdc++
else
  GPU_OBJECTS += $(BUILDDIR)/phagen_gpu_stub.o
  GPU_CXX_LINK_FLAGS = -lstdc++
endif

$(SO_BUILD): $(GPU_OBJECTS)

$(BUILDDIR)/phagen_fast.o: phagen_fast.cpp phagen_gpu_api.h
	mkdir -p $(dir $@)
	$(CXX) -std=c++17 -O3 -march=native -fno-math-errno -fopenmp -fPIC -I. -c $< -o $@

$(BUILDDIR)/phagen_gpu_stub.o: phagen_gpu_stub.cpp phagen_gpu_api.h
	mkdir -p $(dir $@)
	$(CXX) -std=c++17 -O3 -fPIC -I. -c $< -o $@

$(BUILDDIR)/gpu/phagen_gpu.o: gpu/phagen_gpu.cu phagen_gpu_api.h
	mkdir -p $(dir $@)
	$(NVCC) -ccbin $(NVCC_CCBIN) -std=c++17 -O3 -arch=$(CUDA_ARCH) -extra-device-vectorization -Xptxas -dlcm=ca -Xcompiler=-fPIC -I. -c $< -o $@
