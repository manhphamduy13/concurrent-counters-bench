#include "counters.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

struct BenchStats {
    double mean_ms = 0.0;
    double median_ms = 0.0;
    double min_ms = 0.0;
    double max_ms = 0.0;
    double stddev_ms = 0.0;
    double throughput_mops = 0.0;
};

static BenchStats compute_stats(std::vector<double>& samples_ms, int64_t total_ops) {
    BenchStats st;
    if (samples_ms.empty()) return st;
    std::sort(samples_ms.begin(), samples_ms.end());
    const size_t n = samples_ms.size();
    st.min_ms = samples_ms.front();
    st.max_ms = samples_ms.back();
    st.median_ms = (n % 2 == 1)
                       ? samples_ms[n / 2]
                       : 0.5 * (samples_ms[n / 2 - 1] + samples_ms[n / 2]);
    double sum = std::accumulate(samples_ms.begin(), samples_ms.end(), 0.0);
    st.mean_ms = sum / static_cast<double>(n);
    double sq_sum = 0.0;
    for (double x : samples_ms) {
        sq_sum += (x - st.mean_ms) * (x - st.mean_ms);
    }
    st.stddev_ms = std::sqrt(sq_sum / static_cast<double>(n));
    if (st.median_ms > 0.0) {
        st.throughput_mops = (static_cast<double>(total_ops) / (st.median_ms * 1e-3)) / 1e6;
    }
    return st;
}

template <typename Counter>
static double run_single_trial(Counter& counter, int num_threads, int64_t ops_per_thread) {
    counter.reset();
    SpinBarrier barrier(num_threads);
    std::vector<std::thread> threads;
    threads.reserve(num_threads);

    std::chrono::steady_clock::time_point t_start;
    std::atomic<bool> start_recorded{false};

    for (int t = 0; t < num_threads; ++t) {
        threads.emplace_back([&, t]() {
            barrier.arrive_and_wait();
            if (t == 0) {
                t_start = std::chrono::steady_clock::now();
                start_recorded.store(true, std::memory_order_release);
            }
            while (!start_recorded.load(std::memory_order_acquire)) {
                cpu_relax();
            }
            for (int64_t i = 0; i < ops_per_thread; ++i) {
                counter.fetch_inc(t);
            }
        });
    }
    for (auto& th : threads) {
        th.join();
    }
    auto t_end = std::chrono::steady_clock::now();

    const int64_t expected = static_cast<int64_t>(num_threads) * ops_per_thread;
    if (counter.get() != expected) {
        std::cerr << "[ERROR] Verification failed for " << counter.name()
                  << ": got " << counter.get() << ", expected " << expected << "\n";
    }
    return std::chrono::duration<double, std::milli>(t_end - t_start).count();
}

template <typename Counter>
static BenchStats benchmark_counter(Counter& counter, int num_threads,
                                      int64_t ops_per_thread, int warmup, int trials) {
    for (int w = 0; w < warmup; ++w) {
        run_single_trial(counter, num_threads, ops_per_thread);
    }
    std::vector<double> samples;
    samples.reserve(trials);
    for (int r = 0; r < trials; ++r) {
        samples.push_back(run_single_trial(counter, num_threads, ops_per_thread));
    }
    return compute_stats(samples, static_cast<int64_t>(num_threads) * ops_per_thread);
}

template <typename Counter>
static void run_scalability_for(Counter&& counter,
                                const std::vector<int>& thread_counts,
                                int64_t ops_per_thread,
                                int warmup, int trials,
                                unsigned hw_threads,
                                std::ofstream& csv_scale) {
    for (int nt : thread_counts) {
        if (counter.name() == "Spinlock_Ticket" && nt > static_cast<int>(hw_threads)) {
            std::cout << std::left << std::setw(20) << counter.name()
                      << std::setw(9) << nt
                      << "SKIPPED (oversubscription lock-holder preemption)\n";
            continue;
        }
        BenchStats st = benchmark_counter(counter, nt, ops_per_thread, warmup, trials);
        int64_t total_ops = static_cast<int64_t>(nt) * ops_per_thread;
        csv_scale << counter.name() << "," << nt << "," << ops_per_thread << ","
                  << total_ops << "," << std::fixed << std::setprecision(4)
                  << st.median_ms << "," << st.mean_ms << "," << st.stddev_ms << ","
                  << st.min_ms << "," << st.max_ms << "," << st.throughput_mops << "\n";

        std::cout << std::left << std::setw(20) << counter.name()
                  << std::setw(9) << nt
                  << std::setw(14) << std::fixed << std::setprecision(3) << st.median_ms
                  << std::setw(14) << st.mean_ms
                  << std::setw(14) << st.stddev_ms
                  << st.throughput_mops << std::endl;
    }
}

template <typename Counter>
static void run_strong_scaling_for(Counter&& counter,
                                   const std::vector<int>& thread_counts,
                                   int64_t total_ops_strong,
                                   int warmup, int trials,
                                   unsigned hw_threads,
                                   std::ofstream& csv_strong) {
    for (int nt : thread_counts) {
        if (counter.name() == "Spinlock_Ticket" && nt > static_cast<int>(hw_threads)) {
            continue;
        }
        int64_t per_th = total_ops_strong / nt;
        BenchStats st = benchmark_counter(counter, nt, per_th, warmup, trials);
        csv_strong << counter.name() << "," << nt << "," << per_th << ","
                   << (per_th * nt) << "," << std::fixed << std::setprecision(4)
                   << st.median_ms << "," << st.mean_ms << "," << st.stddev_ms << ","
                   << st.throughput_mops << "\n";
    }
}

int main(int argc, char* argv[]) {
    bool strong_only = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--strong-only") {
            strong_only = true;
        }
    }

    const unsigned hw_threads = std::thread::hardware_concurrency();
    std::cout << "=== Benchmark (hw=" << hw_threads << ") ===\n\n";

    const std::vector<int> thread_counts = {1, 2, 4, 8, 16};
    const int64_t ops_per_thread_fast = 250000;
    const int warmup_fast = 2;
    const int trials_fast = 7;

    if (!strong_only) {
        // Experiment 1: Weak-scaling / Contention study
        std::ofstream csv_scale("results/benchmark_scalability.csv");
        csv_scale << "counter,threads,ops_per_thread,total_ops,median_ms,mean_ms,stddev_ms,min_ms,max_ms,throughput_mops\n";

        std::cout << "[Exp 1] Contention Scalability (250,000 ops/thread, median of 7 trials)\n";
        std::cout << std::left << std::setw(20) << "Counter"
                  << std::setw(9) << "Threads"
                  << std::setw(14) << "Median(ms)"
                  << std::setw(14) << "Mean(ms)"
                  << std::setw(14) << "StdDev(ms)"
                  << "Throughput(Mops/s)\n";
        std::cout << std::string(84, '-') << "\n";

        run_scalability_for(MutexCounter{}, thread_counts, ops_per_thread_fast, warmup_fast, trials_fast, hw_threads, csv_scale);
        run_scalability_for(TASSpinlockCounter{}, thread_counts, ops_per_thread_fast, warmup_fast, trials_fast, hw_threads, csv_scale);
        run_scalability_for(TTASSpinlockCounter{}, thread_counts, ops_per_thread_fast, warmup_fast, trials_fast, hw_threads, csv_scale);
        run_scalability_for(TicketLockCounter{}, thread_counts, ops_per_thread_fast, warmup_fast, trials_fast, hw_threads, csv_scale);
        run_scalability_for(CASStrongCounter{}, thread_counts, ops_per_thread_fast, warmup_fast, trials_fast, hw_threads, csv_scale);
        run_scalability_for(CASWeakCounter{}, thread_counts, ops_per_thread_fast, warmup_fast, trials_fast, hw_threads, csv_scale);
        run_scalability_for(CASBackoffPauseCounter(4, 1024, "CAS_Backoff_Pause"), thread_counts, ops_per_thread_fast, warmup_fast, trials_fast, hw_threads, csv_scale);
        run_scalability_for(FAASeqCstCounter{}, thread_counts, ops_per_thread_fast, warmup_fast, trials_fast, hw_threads, csv_scale);
        run_scalability_for(FAARelaxedCounter{}, thread_counts, ops_per_thread_fast, warmup_fast, trials_fast, hw_threads, csv_scale);
        run_scalability_for(ShardedCounter{}, thread_counts, ops_per_thread_fast, warmup_fast, trials_fast, hw_threads, csv_scale);
        csv_scale.close();
    }

    // Brief ~100ms CPU frequency warm-up so Turbo Boost / DVFS settles before Exp 2 T=1
    {
        volatile uint64_t dvfs_sink = 0;
        auto warmup_start = std::chrono::steady_clock::now();
        while (std::chrono::steady_clock::now() - warmup_start < std::chrono::milliseconds(100)) {
            for (int k = 0; k < 10000; ++k) {
                dvfs_sink = dvfs_sink + 1;
            }
        }
    }

    // Experiment 2: Strong-scaling study
    const int64_t total_ops_strong = 2000000;
    const int warmup_strong = 4;
    const int trials_strong = 9;
    std::ofstream csv_strong("results/benchmark_strong_scaling.csv");
    csv_strong << "counter,threads,ops_per_thread,total_ops,median_ms,mean_ms,stddev_ms,throughput_mops\n";

    std::cout << "\n[Exp 2] Strong Scaling (2,000,000 total ops, median of " << trials_strong << " trials)\n";
    run_strong_scaling_for(MutexCounter{}, thread_counts, total_ops_strong, warmup_strong, trials_strong, hw_threads, csv_strong);
    run_strong_scaling_for(TASSpinlockCounter{}, thread_counts, total_ops_strong, warmup_strong, trials_strong, hw_threads, csv_strong);
    run_strong_scaling_for(TTASSpinlockCounter{}, thread_counts, total_ops_strong, warmup_strong, trials_strong, hw_threads, csv_strong);
    run_strong_scaling_for(TicketLockCounter{}, thread_counts, total_ops_strong, warmup_strong, trials_strong, hw_threads, csv_strong);
    run_strong_scaling_for(CASStrongCounter{}, thread_counts, total_ops_strong, warmup_strong, trials_strong, hw_threads, csv_strong);
    run_strong_scaling_for(CASWeakCounter{}, thread_counts, total_ops_strong, warmup_strong, trials_strong, hw_threads, csv_strong);
    run_strong_scaling_for(CASBackoffPauseCounter(4, 1024, "CAS_Backoff_Pause"), thread_counts, total_ops_strong, warmup_strong, trials_strong, hw_threads, csv_strong);
    run_strong_scaling_for(FAASeqCstCounter{}, thread_counts, total_ops_strong, warmup_strong, trials_strong, hw_threads, csv_strong);
    run_strong_scaling_for(FAARelaxedCounter{}, thread_counts, total_ops_strong, warmup_strong, trials_strong, hw_threads, csv_strong);
    run_strong_scaling_for(ShardedCounter{}, thread_counts, total_ops_strong, warmup_strong, trials_strong, hw_threads, csv_strong);
    csv_strong.close();

    if (!strong_only) {
        // Experiment 3a: Backoff Parameter Sensitivity
        std::ofstream csv_backoff("results/benchmark_backoff.csv");
        csv_backoff << "variant,threads,ops_per_thread,median_ms,mean_ms,stddev_ms,throughput_mops\n";

        auto run_backoff_case = [&](auto&& counter) {
            BenchStats st = benchmark_counter(counter, 8, 500000, warmup_fast, trials_fast);
            csv_backoff << counter.name() << ",8,500000,"
                        << std::fixed << std::setprecision(4)
                        << st.median_ms << "," << st.mean_ms << "," << st.stddev_ms << ","
                        << st.throughput_mops << "\n";
            std::cout << "  " << std::left << std::setw(22) << counter.name()
                      << " median = " << std::setprecision(3) << st.median_ms
                      << " ms, throughput = " << st.throughput_mops << " Mops/s\n";
        };

        std::cout << "\n[Exp 3a] CAS Backoff (cpu_relax) Sensitivity (8 threads, 500k ops/thread)\n";
        run_backoff_case(CASWeakCounter{});
        run_backoff_case(CASBackoffPauseCounter(1, 64, "CAS_Pause_1_64"));
        run_backoff_case(CASBackoffPauseCounter(4, 256, "CAS_Pause_4_256"));
        run_backoff_case(CASBackoffPauseCounter(4, 1024, "CAS_Pause_4_1024"));
        run_backoff_case(CASBackoffPauseCounter(16, 4096, "CAS_Pause_16_4096"));
        run_backoff_case(CASBackoffPauseCounter(32, 8192, "CAS_Pause_32_8192"));
        run_backoff_case(CASBackoffPauseCounter(64, 16384, "CAS_Pause_64_16384"));
        run_backoff_case(CASBackoffPauseCounter(128, 32768, "CAS_Pause_128_32768"));
        csv_backoff.close();

        // Experiment 3b: Sleep-based Backoff Comparison
        std::cout << "\n[Exp 3b] CAS Backoff (sleep_for) Comparison (1000 ops/thread, 3 trials)\n";
        std::ofstream csv_sleep("results/benchmark_sleep_backoff.csv");
        csv_sleep << "variant,threads,ops_per_thread,median_ms,mean_ms,stddev_ms,throughput_kops\n";

        auto run_sleep_case = [&](auto&& counter) {
            const int64_t sleep_ops = 1000;
            for (int nt : {1, 2, 4, 8}) {
                BenchStats st = benchmark_counter(counter, nt, sleep_ops, 1, 3);
                double kops = st.throughput_mops * 1000.0;
                csv_sleep << counter.name() << "," << nt << "," << sleep_ops << ","
                          << std::fixed << std::setprecision(4)
                          << st.median_ms << "," << st.mean_ms << "," << st.stddev_ms << ","
                          << kops << "\n";
                std::cout << "  " << std::left << std::setw(20) << counter.name()
                          << " T=" << nt << " median = " << std::setprecision(3) << st.median_ms << " ms\n";
            }
        };

        run_sleep_case(CASWeakCounter{});
        run_sleep_case(CASBackoffPauseCounter(4, 1024, "CAS_Backoff_Pause"));
        run_sleep_case(CASBackoffSleepCounter(10, 10240, "CAS_Backoff_Sleep"));
        csv_sleep.close();
    }

    std::cout << "\nDone.\n";
    return 0;
}
