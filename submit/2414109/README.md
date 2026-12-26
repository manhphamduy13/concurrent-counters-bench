# Operating Systems (Extended Part) — Assignment 1: Concurrent Counters

- **Student:** Phạm Duy Mạnh (`2414109`)
- **Report:** `report.pdf`

## Contents
- `src/counters.hpp`: 12 C++17 counter implementations (`UnsafeCounter`, `MutexCounter`, `TASSpinlockCounter`, `TTASSpinlockCounter`, `TicketLockCounter`, `CASStrongCounter`, `CASWeakCounter`, `CASBackoffPauseCounter`, `CASBackoffSleepCounter`, `FAASeqCstCounter`, `FAARelaxedCounter`, `ShardedCounter`) and cache-line-separated `SpinBarrier`.
- `src/correctness_test.cpp`: 5-test verification suite (`T1` single-thread, `T2` exact increment, `T3` asymmetric mixed inc/dec, `T4` linearizable ticket uniqueness, `T5` oversubscription stress).
- `src/benchmark.cpp`: Performance and scalability benchmark suite (weak scaling, strong scaling, exponential backoff tuning, and `sleep_for` comparison).
- `scripts/plot_results.py`: Python script (`matplotlib`/`pandas`) that generates all figures in `figures/` from `results/*.csv`.
- `results/`: Recorded benchmark CSV outputs (`benchmark_scalability.csv`, `benchmark_strong_scaling.csv`, `benchmark_backoff.csv`, `benchmark_sleep_backoff.csv`).
- `figures/`: Generated scalability and backoff plots (`fig1_*.png`–`fig4_*.png`).
- `Makefile`: Build and run targets.

## Build & Run

### Using `g++` directly (Windows / Linux)
```bash
mkdir -p build results
g++ -O3 -std=c++17 -Wall -Wextra -pthread src/correctness_test.cpp -o build/correctness_test
g++ -O3 -std=c++17 -Wall -Wextra -pthread src/benchmark.cpp -o build/benchmark

./build/correctness_test
./build/benchmark
# Optional: run only Exp 2 (Strong Scaling)
./build/benchmark --strong-only
```

### Using `make`
*(On Windows with MinGW/Strawberry Perl, use `gmake` or `mingw32-make` instead of `make`.)*
```bash
make all
make test
make bench
make plots
```

*Note:* `benchmark` writes CSV outputs (`benchmark_scalability.csv`, `benchmark_strong_scaling.csv`, `benchmark_backoff.csv`, `benchmark_sleep_backoff.csv`) into the `results/` directory.
