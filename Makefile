#
# 'make depend' uses makedepend to automatically generate dependencies 
#               (dependencies are added to end of Makefile)
# 'make'        build executable file 'hex'
# 'make clean'  removes all .o and executable files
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

.PHONY: depend clean test

all:    $(MAIN) $(AZ_TRAIN)

$(MAIN): $(OBJS) 
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) $(INCLUDES) -o $(MAIN) $(OBJS) $(LFLAGS) $(LIBS)

$(AZ_TRAIN): alphazero_train.cpp
	$(CXX) $(CXXFLAGS) $(INCLUDES) -MMD -o $@ $< $(LFLAGS)

$(AZ_ORACLE): Tests/alphazero_oracle.cpp
	$(CXX) $(CXXFLAGS) $(INCLUDES) -I. -MMD -o $@ $< $(LFLAGS)

$(AZ_TEST): Tests/test_alphazero.cpp
	$(CXX) $(CXXFLAGS) $(INCLUDES) -I. -MMD -o $@ $< $(LFLAGS)

# Network gradients, board encoding, tree search and solver checks
test: $(AZ_TEST)
	./$(AZ_TEST)

.cpp.o:
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) $(CFLAGS) $(INCLUDES) -c -MMD $<  -o $@ 

clean:
	$(RM) *.o *.d Tests/*.d *~ $(MAIN) $(AZ_TRAIN) $(AZ_TEST) $(AZ_ORACLE)

depend: $(SRCS)
	makedepend $(INCLUDES) $^

-include *.d Tests/*.d
