CXX := g++
CXXFLAGS := -O3 -std=c++17 -Wall -Wextra -pthread

ifeq ($(OS),Windows_NT)
	MKDIR_DIRS = if not exist build mkdir build && if not exist results mkdir results
	RM_BUILD = if exist build\*.exe del /Q build\*.exe
	RUN_TEST = build\correctness_test.exe
	RUN_BENCH = build\benchmark.exe
else
	MKDIR_DIRS = mkdir -p build results
	RM_BUILD = rm -f build/*.exe
	RUN_TEST = ./build/correctness_test.exe
	RUN_BENCH = ./build/benchmark.exe
endif

all: build/correctness_test.exe build/benchmark.exe

build/correctness_test.exe: src/correctness_test.cpp src/counters.hpp
	@$(MKDIR_DIRS)
	$(CXX) $(CXXFLAGS) src/correctness_test.cpp -o build/correctness_test.exe

build/benchmark.exe: src/benchmark.cpp src/counters.hpp
	@$(MKDIR_DIRS)
	$(CXX) $(CXXFLAGS) src/benchmark.cpp -o build/benchmark.exe

test: build/correctness_test.exe
	$(RUN_TEST)

bench: build/benchmark.exe
	$(RUN_BENCH)

plots:
	python scripts/plot_results.py

clean:
	$(RM_BUILD)

.PHONY: all test bench plots clean
