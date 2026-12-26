#include "counters.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

struct TestSummary {
    std::string name;
    bool t1_single = false;
    bool t2_exact_inc = false;
    int64_t t2_got = 0;
    int64_t t2_expected = 0;
    bool t3_mixed_ops = false;
    bool t4_uniqueness = false;
    bool t4_skipped = false;
    bool t5_oversub = false;
};

template <typename Counter>
bool test_single_thread(Counter& c) {
    c.reset();
    if (c.get() != 0) return false;
    for (int i = 0; i < 1000; ++i) c.fetch_inc(0);
    if (c.get() != 1000) return false;
    for (int i = 0; i < 400; ++i) c.fetch_dec(0);
    if (c.get() != 600) return false;
    c.fetch_add(250, 0);
    c.fetch_add(-50, 0);
    if (c.get() != 800) return false;
    c.reset();
    return c.get() == 0;
}

template <typename Counter>
bool test_exact_increment(Counter& c, int num_threads, int ops_per_thread,
                          int64_t& out_got, int64_t& out_expected) {
    c.reset();
    SpinBarrier barrier(num_threads);
    std::vector<std::thread> threads;
    threads.reserve(num_threads);

    for (int t = 0; t < num_threads; ++t) {
        threads.emplace_back([&, t]() {
            barrier.arrive_and_wait();
            for (int i = 0; i < ops_per_thread; ++i) {
                c.fetch_inc(t);
            }
        });
    }
    for (auto& th : threads) th.join();

    out_expected = static_cast<int64_t>(num_threads) * ops_per_thread;
    out_got = c.get();
    return out_got == out_expected;
}

template <typename Counter>
bool test_mixed_ops(Counter& c, int num_pairs, int inc_ops, int dec_ops) {
    c.reset();
    const int total_workers = num_pairs * 2;
    const int64_t max_inc_bound = static_cast<int64_t>(num_pairs) * inc_ops;
    const int64_t max_dec_bound = static_cast<int64_t>(num_pairs) * dec_ops;
    const int64_t expected_final = max_inc_bound - max_dec_bound;
    std::atomic<bool> done{false};
    std::atomic<bool> out_of_bounds{false};

    SpinBarrier barrier(total_workers);
    std::vector<std::thread> workers;
    workers.reserve(total_workers);

    std::thread reader([&]() {
        while (!done.load(std::memory_order_acquire)) {
            int64_t v = c.get();
            if (v < -max_dec_bound || v > max_inc_bound) {
                out_of_bounds.store(true, std::memory_order_relaxed);
            }
            cpu_relax();
        }
    });

    for (int p = 0; p < num_pairs; ++p) {
        int tid_inc = p * 2;
        int tid_dec = p * 2 + 1;
        workers.emplace_back([&, tid_inc]() {
            barrier.arrive_and_wait();
            for (int i = 0; i < inc_ops; ++i) c.fetch_inc(tid_inc);
        });
        workers.emplace_back([&, tid_dec]() {
            barrier.arrive_and_wait();
            for (int i = 0; i < dec_ops; ++i) c.fetch_dec(tid_dec);
        });
    }
    for (auto& th : workers) th.join();
    done.store(true, std::memory_order_release);
    reader.join();

    return (!out_of_bounds.load()) && (c.get() == expected_final);
}

template <typename Counter>
bool test_ticket_uniqueness(Counter& c, int num_threads, int ops_per_thread) {
    c.reset();
    SpinBarrier barrier(num_threads);
    std::vector<std::vector<int64_t>> logs(num_threads, std::vector<int64_t>(ops_per_thread));
    std::vector<std::thread> threads;
    threads.reserve(num_threads);

    for (int t = 0; t < num_threads; ++t) {
        threads.emplace_back([&, t]() {
            auto& local = logs[t];
            barrier.arrive_and_wait();
            for (int i = 0; i < ops_per_thread; ++i) {
                local[i] = c.fetch_inc(t);
            }
        });
    }
    for (auto& th : threads) th.join();

    const int64_t total = static_cast<int64_t>(num_threads) * ops_per_thread;
    std::vector<uint8_t> seen(static_cast<size_t>(total), 0);

    for (int t = 0; t < num_threads; ++t) {
        int64_t prev = -1;
        for (int64_t id : logs[t]) {
            if (id <= prev) return false;
            if (id < 0 || id >= total) return false;
            if (seen[static_cast<size_t>(id)]) return false;
            seen[static_cast<size_t>(id)] = 1;
            prev = id;
        }
    }
    for (uint8_t s : seen) {
        if (!s) return false;
    }
    return c.get() == total;
}

template <typename Counter>
bool test_oversubscription(Counter& c, int rounds, int num_threads, int ops_per_thread) {
    for (int r = 0; r < rounds; ++r) {
        int64_t got = 0, exp = 0;
        if (!test_exact_increment(c, num_threads, ops_per_thread, got, exp)) {
            return false;
        }
    }
    return true;
}

template <typename Counter>
void run_suite(Counter&& c, int idx, int total_counters,
               std::vector<TestSummary>& summaries, bool& all_safe_passed) {
    using CounterT = std::decay_t<Counter>;
    TestSummary s;
    s.name = c.name();

    const bool is_sleep = (s.name.find("Sleep") != std::string::npos);
    const bool is_ticket = (s.name.find("Ticket") != std::string::npos);
    const int t2_ops = is_sleep ? 200 : 100000;
    const int t3_ops = is_sleep ? 80  : 50000;
    const int t4_ops = is_sleep ? 80  : 25000;
    const int t5_ops = is_sleep ? 40  : (is_ticket ? 1000 : 20000);
    const int t5_rounds = is_sleep ? 2 : (is_ticket ? 2 : 5);

    std::cerr << "[" << std::right << std::setw(2) << idx << "/" << total_counters << "] "
              << std::left << std::setw(18) << s.name << " " << std::flush;

    std::cerr << "T1 " << std::flush;
    s.t1_single = test_single_thread(c);
    std::cerr << "T2 " << std::flush;
    s.t2_exact_inc = test_exact_increment(c, 8, t2_ops, s.t2_got, s.t2_expected);
    std::cerr << "T3 " << std::flush;
    s.t3_mixed_ops = test_mixed_ops(c, 4, t3_ops, t3_ops / 2);
    if constexpr (CounterT::linearizable || !CounterT::thread_safe) {
        std::cerr << "T4 " << std::flush;
        s.t4_uniqueness = test_ticket_uniqueness(c, 8, t4_ops);
    } else {
        std::cerr << "T4(skip) " << std::flush;
        s.t4_skipped = true;
        s.t4_uniqueness = true;
    }
    std::cerr << "T5 " << std::flush;
    s.t5_oversub = test_oversubscription(c, t5_rounds, 16, t5_ops);
    std::cerr << "done\n" << std::flush;

    if constexpr (CounterT::thread_safe) {
        if (!(s.t1_single && s.t2_exact_inc && s.t3_mixed_ops && s.t4_uniqueness && s.t5_oversub)) {
            all_safe_passed = false;
        }
    }
    summaries.push_back(s);
}

int main() {
    std::cout << "=== Correctness test (hw=" << std::thread::hardware_concurrency() << ") ===\n\n";

    std::vector<TestSummary> summaries;
    bool all_safe_passed = true;

    constexpr int total_counters = 12;
    int idx = 0;
    run_suite(UnsafeCounter{}, ++idx, total_counters, summaries, all_safe_passed);
    run_suite(MutexCounter{}, ++idx, total_counters, summaries, all_safe_passed);
    run_suite(TASSpinlockCounter{}, ++idx, total_counters, summaries, all_safe_passed);
    run_suite(TTASSpinlockCounter{}, ++idx, total_counters, summaries, all_safe_passed);
    run_suite(TicketLockCounter{}, ++idx, total_counters, summaries, all_safe_passed);
    run_suite(CASStrongCounter{}, ++idx, total_counters, summaries, all_safe_passed);
    run_suite(CASWeakCounter{}, ++idx, total_counters, summaries, all_safe_passed);
    run_suite(CASBackoffPauseCounter(4, 1024, "CAS_Backoff_Pause"), ++idx, total_counters, summaries, all_safe_passed);
    run_suite(CASBackoffSleepCounter(10, 10240, "CAS_Backoff_Sleep"), ++idx, total_counters, summaries, all_safe_passed);
    run_suite(FAASeqCstCounter{}, ++idx, total_counters, summaries, all_safe_passed);
    run_suite(FAARelaxedCounter{}, ++idx, total_counters, summaries, all_safe_passed);
    run_suite(ShardedCounter{}, ++idx, total_counters, summaries, all_safe_passed);
    std::cerr << "\n";

    auto fmt = [](bool ok) { return ok ? "PASS" : "FAIL"; };
    std::cout << std::left
              << std::setw(20) << "Implementation"
              << std::setw(10) << "T1:Single"
              << std::setw(10) << "T2:Exact"
              << std::setw(10) << "T3:Mixed"
              << std::setw(12) << "T4:Lineariz"
              << std::setw(10) << "T5:Stress"
              << "T2 Result (got/expected)\n";
    std::cout << std::string(96, '-') << "\n";

    for (const auto& s : summaries) {
        std::cout << std::left
                  << std::setw(20) << s.name
                  << std::setw(10) << fmt(s.t1_single)
                  << std::setw(10) << fmt(s.t2_exact_inc)
                  << std::setw(10) << fmt(s.t3_mixed_ops)
                  << std::setw(12) << (s.t4_skipped ? "N/A(Shard)" : fmt(s.t4_uniqueness))
                  << std::setw(10) << fmt(s.t5_oversub)
                  << s.t2_got << " / " << s.t2_expected << "\n";
    }
    std::cout << std::string(96, '-') << "\n";
    std::cout << "Result: " << (all_safe_passed ? "ALL PASSED" : "FAILED") << "\n";

    return all_safe_passed ? 0 : 1;
}
