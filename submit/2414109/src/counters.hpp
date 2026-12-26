#ifndef CONCURRENT_COUNTERS_HPP
#define CONCURRENT_COUNTERS_HPP

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <utility>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
inline void cpu_relax() noexcept { _mm_pause(); }
#else
inline void cpu_relax() noexcept { std::this_thread::yield(); }
#endif

// Reusable spin-barrier for synchronized thread start.
// count_ and generation_ sit on separate cache lines so spinning readers
// do not bounce the cache line modified by arriving threads.
class SpinBarrier {
    const int total_;
    alignas(64) std::atomic<int> count_{0};
    alignas(64) std::atomic<int> generation_{0};

public:
    explicit SpinBarrier(int total) : total_(total) {}

    void arrive_and_wait() {
        int gen = generation_.load(std::memory_order_acquire);
        if (count_.fetch_add(1, std::memory_order_acq_rel) + 1 == total_) {
            count_.store(0, std::memory_order_relaxed);
            generation_.fetch_add(1, std::memory_order_release);
        } else {
            while (generation_.load(std::memory_order_acquire) == gen) {
                cpu_relax();
            }
        }
    }
};

class UnsafeCounter {
    alignas(64) int64_t value_{0};

public:
    static constexpr bool thread_safe = false;
    static constexpr bool linearizable = false;

    std::string name() const { return "Unsafe_NoSync"; }
    int64_t fetch_add(int64_t delta, int = 0) {
        int64_t old = value_;
        value_ += delta;
        return old;
    }
    int64_t fetch_inc(int tid = 0) { return fetch_add(1, tid); }
    int64_t fetch_dec(int tid = 0) { return fetch_add(-1, tid); }
    int64_t get() const { return value_; }
    void reset() { value_ = 0; }
};

class MutexCounter {
    alignas(64) mutable std::mutex mtx_;
    int64_t value_{0};

public:
    static constexpr bool thread_safe = true;
    static constexpr bool linearizable = true;

    std::string name() const { return "Mutex_Lock"; }
    int64_t fetch_add(int64_t delta, int = 0) {
        std::lock_guard<std::mutex> lock(mtx_);
        int64_t old = value_;
        value_ += delta;
        return old;
    }
    int64_t fetch_inc(int tid = 0) { return fetch_add(1, tid); }
    int64_t fetch_dec(int tid = 0) { return fetch_add(-1, tid); }
    int64_t get() const {
        std::lock_guard<std::mutex> lock(mtx_);
        return value_;
    }
    void reset() {
        std::lock_guard<std::mutex> lock(mtx_);
        value_ = 0;
    }
};

class TASSpinlockCounter {
    alignas(64) mutable std::atomic_flag flag_ = ATOMIC_FLAG_INIT;
    int64_t value_{0};

    void lock() const noexcept {
        while (flag_.test_and_set(std::memory_order_acquire)) {
            cpu_relax();
        }
    }
    void unlock() const noexcept {
        flag_.clear(std::memory_order_release);
    }

public:
    static constexpr bool thread_safe = true;
    static constexpr bool linearizable = true;

    std::string name() const { return "Spinlock_TAS"; }
    int64_t fetch_add(int64_t delta, int = 0) {
        lock();
        int64_t old = value_;
        value_ += delta;
        unlock();
        return old;
    }
    int64_t fetch_inc(int tid = 0) { return fetch_add(1, tid); }
    int64_t fetch_dec(int tid = 0) { return fetch_add(-1, tid); }
    int64_t get() const {
        lock();
        int64_t v = value_;
        unlock();
        return v;
    }
    void reset() {
        lock();
        value_ = 0;
        unlock();
    }
};

class TTASSpinlockCounter {
    alignas(64) mutable std::atomic<bool> locked_{false};
    int64_t value_{0};

    void lock() const noexcept {
        for (;;) {
            if (!locked_.exchange(true, std::memory_order_acquire)) {
                return;
            }
            while (locked_.load(std::memory_order_relaxed)) {
                cpu_relax();
            }
        }
    }
    void unlock() const noexcept {
        locked_.store(false, std::memory_order_release);
    }

public:
    static constexpr bool thread_safe = true;
    static constexpr bool linearizable = true;

    std::string name() const { return "Spinlock_TTAS"; }
    int64_t fetch_add(int64_t delta, int = 0) {
        lock();
        int64_t old = value_;
        value_ += delta;
        unlock();
        return old;
    }
    int64_t fetch_inc(int tid = 0) { return fetch_add(1, tid); }
    int64_t fetch_dec(int tid = 0) { return fetch_add(-1, tid); }
    int64_t get() const {
        lock();
        int64_t v = value_;
        unlock();
        return v;
    }
    void reset() {
        lock();
        value_ = 0;
        unlock();
    }
};

class TicketLockCounter {
    // Separate ticket acquisition from the spinning line to avoid false sharing
    // between arriving threads (next_ticket_) and waiters (now_serving_).
    alignas(64) mutable std::atomic<uint64_t> next_ticket_{0};
    alignas(64) mutable std::atomic<uint64_t> now_serving_{0};
    alignas(64) int64_t value_{0};

    void lock() const noexcept {
        const uint64_t my_ticket = next_ticket_.fetch_add(1, std::memory_order_relaxed);
        while (now_serving_.load(std::memory_order_acquire) != my_ticket) {
            cpu_relax();
        }
    }
    void unlock() const noexcept {
        const uint64_t cur = now_serving_.load(std::memory_order_relaxed);
        now_serving_.store(cur + 1, std::memory_order_release);
    }

public:
    static constexpr bool thread_safe = true;
    static constexpr bool linearizable = true;

    std::string name() const { return "Spinlock_Ticket"; }
    int64_t fetch_add(int64_t delta, int = 0) {
        lock();
        int64_t old = value_;
        value_ += delta;
        unlock();
        return old;
    }
    int64_t fetch_inc(int tid = 0) { return fetch_add(1, tid); }
    int64_t fetch_dec(int tid = 0) { return fetch_add(-1, tid); }
    int64_t get() const {
        lock();
        int64_t v = value_;
        unlock();
        return v;
    }
    void reset() {
        lock();
        value_ = 0;
        unlock();
    }
};

class CASStrongCounter {
    alignas(64) std::atomic<int64_t> value_{0};

public:
    static constexpr bool thread_safe = true;
    static constexpr bool linearizable = true;

    std::string name() const { return "CAS_Strong"; }
    int64_t fetch_add(int64_t delta, int = 0) {
        int64_t old_val = value_.load(std::memory_order_relaxed);
        while (!value_.compare_exchange_strong(
            old_val, old_val + delta, std::memory_order_acq_rel, std::memory_order_relaxed)) {}
        return old_val;
    }
    int64_t fetch_inc(int tid = 0) { return fetch_add(1, tid); }
    int64_t fetch_dec(int tid = 0) { return fetch_add(-1, tid); }
    int64_t get() const { return value_.load(std::memory_order_acquire); }
    void reset() { value_.store(0, std::memory_order_release); }
};

class CASWeakCounter {
    alignas(64) std::atomic<int64_t> value_{0};

public:
    static constexpr bool thread_safe = true;
    static constexpr bool linearizable = true;

    std::string name() const { return "CAS_Weak"; }
    int64_t fetch_add(int64_t delta, int = 0) {
        int64_t old_val = value_.load(std::memory_order_relaxed);
        while (!value_.compare_exchange_weak(
            old_val, old_val + delta, std::memory_order_acq_rel, std::memory_order_relaxed)) {}
        return old_val;
    }
    int64_t fetch_inc(int tid = 0) { return fetch_add(1, tid); }
    int64_t fetch_dec(int tid = 0) { return fetch_add(-1, tid); }
    int64_t get() const { return value_.load(std::memory_order_acquire); }
    void reset() { value_.store(0, std::memory_order_release); }
};

class CASBackoffPauseCounter {
    alignas(64) std::atomic<int64_t> value_{0};
    unsigned initial_delay_;
    unsigned max_delay_;
    std::string label_;

public:
    static constexpr bool thread_safe = true;
    static constexpr bool linearizable = true;

    explicit CASBackoffPauseCounter(unsigned init_d = 4, unsigned max_d = 1024,
                                    std::string label = "CAS_Backoff_Pause")
        : initial_delay_(init_d), max_delay_(max_d), label_(std::move(label)) {}

    std::string name() const { return label_; }

    int64_t fetch_add(int64_t delta, int = 0) {
        unsigned delay = initial_delay_;
        int64_t old_val = value_.load(std::memory_order_relaxed);
        while (!value_.compare_exchange_weak(
            old_val, old_val + delta, std::memory_order_acq_rel, std::memory_order_relaxed)) {
            for (unsigned i = 0; i < delay; ++i) {
                cpu_relax();
            }
            if (delay < max_delay_) {
                delay *= 2;
                if (delay > max_delay_) delay = max_delay_;
            }
            old_val = value_.load(std::memory_order_relaxed);
        }
        return old_val;
    }
    int64_t fetch_inc(int tid = 0) { return fetch_add(1, tid); }
    int64_t fetch_dec(int tid = 0) { return fetch_add(-1, tid); }
    int64_t get() const { return value_.load(std::memory_order_acquire); }
    void reset() { value_.store(0, std::memory_order_release); }
};

class CASBackoffSleepCounter {
    alignas(64) std::atomic<int64_t> value_{0};
    unsigned initial_delay_ns_;
    unsigned max_delay_ns_;
    std::string label_;

public:
    static constexpr bool thread_safe = true;
    static constexpr bool linearizable = true;

    explicit CASBackoffSleepCounter(unsigned init_ns = 10, unsigned max_ns = 10240,
                                    std::string label = "CAS_Backoff_Sleep")
        : initial_delay_ns_(init_ns), max_delay_ns_(max_ns), label_(std::move(label)) {}

    std::string name() const { return label_; }

    int64_t fetch_add(int64_t delta, int = 0) {
        unsigned delay = initial_delay_ns_;
        int64_t old_val = value_.load(std::memory_order_relaxed);
        while (!value_.compare_exchange_weak(
            old_val, old_val + delta, std::memory_order_acq_rel, std::memory_order_relaxed)) {
            // OS timer resolution usually floors ns sleeps to us/ms.
            std::this_thread::sleep_for(std::chrono::nanoseconds(delay));
            if (delay < max_delay_ns_) {
                delay *= 2;
                if (delay > max_delay_ns_) delay = max_delay_ns_;
            }
            old_val = value_.load(std::memory_order_relaxed);
        }
        return old_val;
    }
    int64_t fetch_inc(int tid = 0) { return fetch_add(1, tid); }
    int64_t fetch_dec(int tid = 0) { return fetch_add(-1, tid); }
    int64_t get() const { return value_.load(std::memory_order_acquire); }
    void reset() { value_.store(0, std::memory_order_release); }
};

class FAASeqCstCounter {
    alignas(64) std::atomic<int64_t> value_{0};

public:
    static constexpr bool thread_safe = true;
    static constexpr bool linearizable = true;

    std::string name() const { return "FAA_SeqCst"; }
    int64_t fetch_add(int64_t delta, int = 0) {
        return value_.fetch_add(delta, std::memory_order_seq_cst);
    }
    int64_t fetch_inc(int tid = 0) { return fetch_add(1, tid); }
    int64_t fetch_dec(int tid = 0) { return fetch_add(-1, tid); }
    int64_t get() const { return value_.load(std::memory_order_seq_cst); }
    void reset() { value_.store(0, std::memory_order_seq_cst); }
};

class FAARelaxedCounter {
    alignas(64) std::atomic<int64_t> value_{0};

public:
    static constexpr bool thread_safe = true;
    static constexpr bool linearizable = true;

    std::string name() const { return "FAA_Relaxed"; }
    int64_t fetch_add(int64_t delta, int = 0) {
        return value_.fetch_add(delta, std::memory_order_relaxed);
    }
    int64_t fetch_inc(int tid = 0) { return fetch_add(1, tid); }
    int64_t fetch_dec(int tid = 0) { return fetch_add(-1, tid); }
    int64_t get() const { return value_.load(std::memory_order_acquire); }
    void reset() { value_.store(0, std::memory_order_release); }
};

class ShardedCounter {
    struct alignas(64) PaddedSlot {
        std::atomic<int64_t> count{0};
    };
    static constexpr size_t NUM_SHARDS = 64;
    PaddedSlot shards_[NUM_SHARDS];

public:
    static constexpr bool thread_safe = true;
    static constexpr bool linearizable = false;

    std::string name() const { return "Sharded_Padded"; }
    int64_t fetch_add(int64_t delta, int tid = 0) {
        return shards_[static_cast<size_t>(tid) % NUM_SHARDS].count.fetch_add(
            delta, std::memory_order_relaxed);
    }
    int64_t fetch_inc(int tid = 0) { return fetch_add(1, tid); }
    int64_t fetch_dec(int tid = 0) { return fetch_add(-1, tid); }
    int64_t get() const {
        int64_t sum = 0;
        for (size_t i = 0; i < NUM_SHARDS; ++i) {
            sum += shards_[i].count.load(std::memory_order_acquire);
        }
        return sum;
    }
    void reset() {
        for (size_t i = 0; i < NUM_SHARDS; ++i) {
            shards_[i].count.store(0, std::memory_order_release);
        }
    }
};

#endif // CONCURRENT_COUNTERS_HPP
