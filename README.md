# Concurrent Counters (C++17)

Implementations, correctness tests, and scalability benchmarks for concurrent counters using mutexes, spinlocks (TAS, TTAS, Ticket), CAS (strong, weak, exponential backoff), hardware Fetch-And-Add, and cache-line padded sharding.

## Layout
- `src/counters.hpp`: counter implementations (`UnsafeCounter` through `ShardedCounter`) and `SpinBarrier`
- `src/correctness_test.cpp`: 5-part verification suite (`T1`–`T5`)
- `src/benchmark.cpp`: weak scaling, strong scaling (`--strong-only`), and backoff sensitivity benchmarks
- `scripts/plot_results.py`: generates figures in `figures/` from `results/*.csv`
- `report/report.tex`, `report/report.pdf`: assignment report

## Build & Run
```bash
make all
make test
make bench
make plots
```
