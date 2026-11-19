// ============================================================================
//  tool.sync —— 运行期同步原语（从旧 tool.h 拆出）
//
//  Spinlock            : 单字节原子自旋锁
//  exclusive_lock      : binary_semaphore / mutex 统一 RAII 锁
//  atomic_mutex        : 基于 std::atomic::wait 的互斥量
//  atomic_shared_mutex : 读写锁（支持 update 锁降级）
//
//  断言统一使用 aver::verify（Release 下同样生效）。
//  文件名保持 .h，本文件是模块接口单元；_mm_pause/__yield 依赖 intrin.h，
//  因此该头文件放在 `module;` 全局模块片段（旧头文件原料区）。
// ============================================================================
module;

#if defined(_MSC_VER)
#include <intrin.h>
#endif

export module tool.sync;

export import std;
import utils.aver;

export class Spinlock {
	std::atomic<bool> lock_ = { 0 };

public:
	void lock() noexcept {
		for (;;) {
			// 先乐观假设锁空闲
			if (!lock_.exchange(true, std::memory_order_acquire)) {
				return;
			}
			// 自旋等待，避免制造 cache miss
			while (lock_.load(std::memory_order_relaxed)) {
#if defined(__arm__)
#else
				_mm_pause();
#endif
			}
		}
	}

	bool try_lock() noexcept {
		return !lock_.load(std::memory_order_relaxed) &&
			!lock_.exchange(true, std::memory_order_acquire);
	}

	void unlock() noexcept {
		lock_.store(false, std::memory_order_release);
	}
};

export template<class T>
struct exclusive_lock {
	T& mtx;
	exclusive_lock(T& _mtx) :mtx(_mtx)
	{
		if constexpr (std::is_same_v<T, std::binary_semaphore>)
			mtx.acquire();
		else if constexpr (std::is_same_v<T, std::mutex>)
			mtx.lock();
	}

	~exclusive_lock() {
		if constexpr (std::is_same_v<T, std::binary_semaphore>)
			mtx.release();
		else if constexpr (std::is_same_v<T, std::mutex>)
			mtx.unlock();
	}
};

export template<class Storage>
class atomic_mutex;

export inline void spin_pause() noexcept {
	for (int rounds = 5; rounds--;) {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#if defined(_MSC_VER)
		_mm_pause();
#elif defined(__GNUC__) || defined(__clang__)
		__builtin_ia32_pause();
#endif
#elif defined(__arm__) || defined(__aarch64__) || defined(_M_ARM) || defined(_M_ARM64)
#if defined(_MSC_VER)
		__yield();
#elif defined(__GNUC__) || defined(__clang__)
		__asm__ __volatile__("yield" ::: "memory");
#endif
#endif
	}
}

export template<class T = std::uint32_t>
class mutex_storage {
public:
	using type = T;

private:
	std::atomic<type> m{ 0 };

	static constexpr type HOLDER = type(~(type(~type(0)) >> 1));
	static constexpr type WAITER = 1;

public:
	constexpr mutex_storage() noexcept = default;

	bool is_locked() const noexcept {
		return (m.load(std::memory_order_acquire) & HOLDER) != 0;
	}

	bool is_locked_or_waiting() const noexcept {
		return m.load(std::memory_order_acquire) != 0;
	}

	bool is_locked_not_waiting() const noexcept {
		return m.load(std::memory_order_acquire) == (HOLDER + WAITER);
	}

private:
	friend class atomic_mutex<mutex_storage>;

	static constexpr unsigned default_spin_rounds() noexcept {
		return 5;
	}

	bool lock_impl() noexcept {
		type lk = 0;
		return m.compare_exchange_strong(lk, HOLDER + WAITER, std::memory_order_acquire, std::memory_order_relaxed);
	}

	void lock_wait() noexcept {
		type lk = WAITER + m.fetch_add(WAITER, std::memory_order_relaxed);
		for (;;) {
			if (lk & HOLDER) {
				m.wait(lk);
				lk = m.load(std::memory_order_relaxed);
			}
			else if (!((lk = m.fetch_or(HOLDER, std::memory_order_relaxed)) & HOLDER)) {
				aver::verify(lk != 0, "mutex_storage::lock_wait: waiter count vanished");
				std::atomic_thread_fence(std::memory_order_acquire);
				return;
			}
			else {
				aver::verify((~HOLDER & lk) != 0, "mutex_storage::lock_wait: unexpected holder bit");
			}
		}
	}

	void spin_lock_wait(unsigned spin_rounds) noexcept {
		type lk = WAITER + m.fetch_add(WAITER, std::memory_order_relaxed);

		for (auto spin = spin_rounds; spin > 0; --spin) {
			aver::verify((~HOLDER & lk) != 0, "mutex_storage::spin_lock_wait: unexpected holder bit");
			lk = m.load(std::memory_order_relaxed);
			if (!(lk & HOLDER)) {
				if (!((lk = m.fetch_or(HOLDER, std::memory_order_relaxed)) & HOLDER))
					goto acquired;
			}
			spin_pause();
		}

		for (;;) {
			aver::verify((~HOLDER & lk) != 0, "mutex_storage::spin_lock_wait: unexpected holder bit");
			if (lk & HOLDER) {
				m.wait(lk);
				lk = m.load(std::memory_order_relaxed);
			}
			else {
				if ((lk = m.fetch_or(HOLDER, std::memory_order_relaxed)) & HOLDER)
					continue;
				else
					aver::verify(lk != 0, "mutex_storage::spin_lock_wait: waiter count vanished");
			acquired:
				std::atomic_thread_fence(std::memory_order_acquire);
				return;
			}
		}
	}

	bool unlock_impl() noexcept {
		type lk = m.fetch_sub(HOLDER + WAITER, std::memory_order_release);
		aver::verify((lk & HOLDER) != 0, "mutex_storage::unlock_impl: unlock without lock");
		return lk != HOLDER + WAITER;
	}

	void unlock_notify() noexcept {
		m.notify_one();
	}
};

export template<class Storage = mutex_storage<>>
class atomic_mutex {
	Storage storage;
public:
	constexpr atomic_mutex() = default;
	atomic_mutex(const atomic_mutex&) = delete;
	atomic_mutex& operator=(const atomic_mutex&) = delete;

	const Storage& get_storage() const noexcept {
		return storage;
	}

	bool try_lock() noexcept {
		return storage.lock_impl();
	}

	void lock() noexcept {
		if (!storage.lock_impl())
			storage.lock_wait();
	}

	void spin_lock(unsigned spin_rounds) noexcept {
		if (!storage.lock_impl())
			storage.spin_lock_wait(spin_rounds);
	}

	void spin_lock() noexcept {
		spin_lock(Storage::default_spin_rounds());
	}

	void unlock() noexcept {
		if (storage.unlock_impl()) {
			storage.unlock_notify();
		}
	}
};

export template<class Storage>
class atomic_shared_mutex;

export template<class T = std::uint32_t>
class shared_mutex_storage {
public:
	using type = T;

private:
	std::atomic<type> inner{ 0 };
	atomic_mutex<mutex_storage<type>> outer;

	static constexpr type X = type(~(type(~type(0)) >> 1));
	static constexpr type WAITER = 1;

public:
	constexpr shared_mutex_storage() noexcept = default;

	bool is_locked() const noexcept {
		return inner.load(std::memory_order_acquire) == X;
	}

	bool is_locked_or_waiting() const noexcept {
		return outer.get_storage().is_locked_or_waiting() || is_locked();
	}

private:
	friend class atomic_shared_mutex<shared_mutex_storage>;

	static constexpr unsigned default_spin_rounds() noexcept {
		return 5;
	}

	void lock_outer() noexcept {
		outer.lock();
	}

	bool try_lock_outer() noexcept {
		return outer.try_lock();
	}

	void spin_lock_outer(unsigned spin_rounds) noexcept {
		outer.spin_lock(spin_rounds);
	}

	void unlock_outer() noexcept {
		outer.unlock();
	}

	void shared_lock_wait() noexcept {
		lock_outer();
		type lk = inner.fetch_add(WAITER, std::memory_order_acquire);
		unlock_outer();
		aver::verify(!(lk & X), "shared_mutex_storage: shared lock while exclusively locked");
	}

	void spin_shared_lock_wait(unsigned spin_rounds) noexcept {
		for (auto spin = spin_rounds; spin > 0; --spin) {
			if (shared_lock_inner())
				return;
			spin_pause();
		}
		shared_lock_wait();
	}

	bool shared_lock_inner() noexcept {
		type lk = 0;
		while (!inner.compare_exchange_weak(lk, lk + WAITER, std::memory_order_acquire, std::memory_order_relaxed)) {
			if (lk & X)
				return false;
		}
		return true;
	}

	bool shared_unlock_inner() noexcept {
		type lk = inner.fetch_sub(WAITER, std::memory_order_release);
		aver::verify((~X & lk) != 0, "shared_mutex_storage: shared unlock without lock");
		return lk == X + WAITER;
	}

	type lock_inner() noexcept {
		return inner.fetch_or(X, std::memory_order_acquire);
	}

	void lock_inner_wait(type lk) noexcept {
		aver::verify(lk < X, "shared_mutex_storage: invalid lock state");
		lk |= X;
		do {
			aver::verify(lk > X, "shared_mutex_storage: waiting on invalid state");
			inner.wait(lk);
			lk = inner.load(std::memory_order_acquire);
		} while (lk != X);
	}

	void unlock_inner() noexcept {
		aver::verify(this->is_locked(), "shared_mutex_storage: unlock without lock");
		inner.store(0, std::memory_order_release);
	}

	void shared_unlock_inner_notify() noexcept {
		inner.notify_one();
	}
};

export template<class Storage = shared_mutex_storage<>>
class atomic_shared_mutex {
	Storage storage;

	void lock_inner() noexcept {
		if (auto lk = storage.lock_inner()) {
			storage.lock_inner_wait(lk);
		}
	}

public:
	constexpr atomic_shared_mutex() = default;
	atomic_shared_mutex(const atomic_shared_mutex&) = delete;
	atomic_shared_mutex& operator=(const atomic_shared_mutex&) = delete;

	const Storage& get_storage() const noexcept {
		return storage;
	}

	bool try_lock_shared() noexcept {
		return storage.shared_lock_inner();
	}

	bool try_lock_update() noexcept {
		return storage.try_lock_outer();
	}

	bool try_lock() noexcept {
		if (!storage.try_lock_outer())
			return false;

		typename Storage::type expected = 0;
		if (storage.inner.compare_exchange_strong(expected, Storage::X, std::memory_order_acquire, std::memory_order_relaxed)) {
			return true;
		}
		storage.unlock_outer();
		return false;
	}

	void lock_shared() noexcept {
		if (!storage.shared_lock_inner())
			storage.shared_lock_wait();
	}

	void spin_lock_shared(unsigned spin_rounds) noexcept {
		if (!storage.shared_lock_inner())
			storage.spin_shared_lock_wait(spin_rounds);
	}

	void spin_lock_shared() noexcept {
		spin_lock_shared(Storage::default_spin_rounds());
	}

	void lock_update() noexcept {
		storage.lock_outer();
	}

	void spin_lock_update(unsigned spin_rounds) noexcept {
		storage.spin_lock_outer(spin_rounds);
	}

	void spin_lock_update() noexcept {
		spin_lock_update(Storage::default_spin_rounds());
	}

	void lock() noexcept {
		storage.lock_outer();
		lock_inner();
	}

	void spin_lock(unsigned spin_rounds) noexcept {
		storage.spin_lock_outer(spin_rounds);
		lock_inner();
	}

	void spin_lock() noexcept {
		spin_lock(Storage::default_spin_rounds());
	}

	void update_lock_upgrade() noexcept {
		auto lk = storage.lock_inner();
		if (lk)
			storage.lock_inner_wait(lk);
	}

	void update_lock_downgrade() noexcept {
		storage.unlock_inner();
	}

	void unlock_shared() noexcept {
		if (storage.shared_unlock_inner()) {
			storage.shared_unlock_inner_notify();
		}
	}

	void unlock_update() noexcept {
		storage.unlock_outer();
	}

	void unlock() noexcept {
		storage.unlock_inner();
		storage.unlock_outer();
	}
};