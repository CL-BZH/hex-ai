#
# 'make depend' uses makedepend to automatically generate dependencies 
#               (dependencies are added to end of Makefile)
# 'make'        build executable file 'hex'
# 'make clean'  removes all .o and executable files
# 'make TORCH=1' builds with LibTorch, to run AlphaZero on a GPU (see below)
#

# C++ compiler
CXX = g++

# define any compile-time flags
CXXFLAGS = -O2 -Wall -pthread -Wno-reorder -std=c++20
#CXXFLAGS = -O0 -g -Wall -pthread -Wno-reorder -std=c++20

# For debug code (cross-checks Union-Find against Dijkstra on every move:
# very slow, use only when debugging the board logic)
#CPPFLAGS += -D_DEBUG

# For printing the connections between nodes (when _PRINT_MATRIX is not defined)
#CPPFLAGS += -D_SHOW_EDGES

# For printing the connectivity matrix (if Eigen is installed)
# this will automatically define _SHOW_EDGES
#CPPFLAGS += -D_PRINT_MATRIX

# For using the ncurses
#CPPFLAGS += -D_NCURSES

# Flag to enable/disable part of the code in main.cpp
CPPFLAGS += -D_TEST_HEX

# Value for starting brute force algorithm in the Monte-Carlo engine
#CPPFLAGS += -D_BF_SUP=20

INCLUDES =

# If you installed Eigen and want to use it for showing the connectivity matrix
# add the line below where "path_to_eigen" is where to find Eigen
#INCLUDES += -I/path_to_eigen/
#INCLUDES += -I../../eigen/

# define library paths in addition to /usr/lib
LFLAGS =

# define any libraries to link into executable
LIBS =

# For using ncurses
# Make sure you installed it before
# e.g. on Ubuntu: sudo apt-get install libncurses5-dev libncursesw5-dev
# on Fedora: sudo dnf install ncurses-devel ncurses
#LIBS += -lncurses

# ---------------------------------------------------------------- LibTorch
# 'make TORCH=1' compiles the LibTorch version of the AlphaZero network
# (hex_torch_network.h): alphazero_train --device cuda and
# AZ{...,device:cuda} then run the network on the GPU.
# LibTorch is taken from the installed PyTorch (pip install torch, as on
# Kaggle or Colab), or from LIBTORCH=/path/to/libtorch (the unzipped C++
# distribution from pytorch.org). The CUDA libraries are linked when LibTorch
# has them (TORCH_CUDA=0 to link the CPU part only).
# Switching between TORCH=0 and TORCH=1 rebuilds everything (see .build_flags).
TORCH ?= 0
PYTHON ?= python3
ifeq ($(TORCH),1)
  ifeq ($(origin LIBTORCH),undefined)
    LIBTORCH := $(shell $(PYTHON) -c 'import torch, os; print(os.path.dirname(torch.__file__))' 2>/dev/null)
    TORCH_ABI := $(shell $(PYTHON) -c 'import torch; print(int(torch._C._GLIBCXX_USE_CXX11_ABI))' 2>/dev/null)
  endif
  ifeq ($(LIBTORCH),)
    $(error LibTorch not found: install PyTorch (pip install torch) or set LIBTORCH=/path/to/libtorch)
  endif
  TORCH_ABI ?= 1
  TORCH_CUDA ?= $(if $(wildcard $(LIBTORCH)/lib/libtorch_cuda.so),1,0)
  TORCH_CPPFLAGS = -DHEX_USE_TORCH -D_GLIBCXX_USE_CXX11_ABI=$(TORCH_ABI) \
                   -isystem $(LIBTORCH)/include \
                   -isystem $(LIBTORCH)/include/torch/csrc/api/include
  TORCH_LIBS = -L$(LIBTORCH)/lib -Wl,-rpath,$(LIBTORCH)/lib
  ifeq ($(TORCH_CUDA),1)
    # --no-as-needed: nothing refers to libtorch_cuda directly, but it must be
    # loaded for LibTorch to register its CUDA backend
    TORCH_LIBS += -Wl,--no-as-needed -ltorch -ltorch_cuda -lc10_cuda \
                  -Wl,--as-needed
  endif
  TORCH_LIBS += -ltorch_cpu -lc10
endif

# define the C++ source files
SRCS = main.cpp

# define the C++ object files 
OBJS = $(SRCS:.cpp=.o)

# define the executable file 
MAIN = hex

# AlphaZero training program and test programs (see Tests/)
AZ_TRAIN = alphazero_train
AZ_TEST = Tests/test_alphazero
AZ_ORACLE = alphazero_oracle

#
# The following part of the makefile is generic

.PHONY: depend clean test web web-test FORCE

all:    $(MAIN) $(AZ_TRAIN)

$(MAIN): $(OBJS) 
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) $(INCLUDES) -o $(MAIN) $(OBJS) $(LFLAGS) $(LIBS) $(TORCH_LIBS)

$(AZ_TRAIN): alphazero_train.cpp .build_flags
	$(CXX) $(CXXFLAGS) $(TORCH_CPPFLAGS) $(INCLUDES) -MMD -o $@ $< $(LFLAGS) $(TORCH_LIBS)

$(AZ_ORACLE): Tests/alphazero_oracle.cpp
	$(CXX) $(CXXFLAGS) $(INCLUDES) -I. -MMD -o $@ $< $(LFLAGS)

$(AZ_TEST): Tests/test_alphazero.cpp .build_flags
	$(CXX) $(CXXFLAGS) $(TORCH_CPPFLAGS) $(INCLUDES) -I. -MMD -o $@ $< $(LFLAGS) $(TORCH_LIBS)

# Network gradients, board encoding, tree search and solver checks (and, in
# the LibTorch build, the LibTorch network against the C++ one)
test: $(AZ_TEST)
	./$(AZ_TEST)

# The web version (Web/site/, needs Zig: pip install ziglang) and its tests:
# the browser glue in C++ (Web/test_web.cpp) and the WebAssembly engines in
# Node (Web/test_wasm.mjs)
web:
	Web/build.sh

web-test: web
	$(CXX) $(CXXFLAGS) -I. -IWeb -o Web/test_web Web/test_web.cpp $(LFLAGS)
	./Web/test_web
	node Web/test_wasm.mjs Web/site/hex.wasm Models
	for f in Web/*.mjs; do node --check $$f || exit 1; done

$(OBJS): .build_flags

.cpp.o:
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) $(TORCH_CPPFLAGS) $(CFLAGS) $(INCLUDES) -c -MMD $<  -o $@ 

# Rewritten (so that everything is rebuilt) when the LibTorch settings change
BUILD_FLAGS = TORCH=$(TORCH) $(LIBTORCH) $(TORCH_CUDA)
.build_flags: FORCE
	@echo '$(BUILD_FLAGS)' | cmp -s - $@ || echo '$(BUILD_FLAGS)' > $@

FORCE:

clean:
	$(RM) *.o *.d Tests/*.d *~ $(MAIN) $(AZ_TRAIN) $(AZ_TEST) $(AZ_ORACLE) .build_flags
	$(RM) -r Web/site Web/test_web

depend: $(SRCS)
	makedepend $(INCLUDES) $^

-include *.d Tests/*.d
