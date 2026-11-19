// ============================================================================
//  utils.timer —— 线程级定时器（从旧 timer.hpp 模块化）
//
//  文件名保持 .hpp，本文件是模块接口单元。
//  Windows 定时器精度 API 依赖 <windows.h> 与 NOMINMAX 宏，故放入
//  `module;` 全局模块片段（旧头文件原料区）。
// ============================================================================
module;

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

export module utils.timer;

export import std;
import utils.console;

export enum class TryPopStatus {
	Empty,
	ConditionFalse,
	Success
};

export class WakeEvent {
	std::binary_semaphore sem{ 0 };
	std::atomic<bool> signaled{ false };
public:
	void wake() {
		// TTAS 快速路径：若已被标记唤醒则直接返回，减少无谓的原子 CAS
		if (signaled.load(std::memory_order_relaxed)) {
			return;
		}
		bool expected = false;
		if (signaled.compare_exchange_strong(expected, true, std::memory_order_release, std::memory_order_relaxed)) {
			sem.release();
		}
	}

	template<class Rep, class Per>
	bool wait_until(const std::chrono::time_point<std::chrono::steady_clock, std::chrono::duration<Rep, Per>>& tp) {
		if (sem.try_acquire_until(tp)) {
			signaled.store(false, std::memory_order_relaxed);
			return true;
		}
		return false;
	}

	void wait() {
		sem.acquire();
		signaled.store(false, std::memory_order_relaxed);
	}
};

export struct TimeoutTag {};
export struct IntervalTag {};

export struct TimerEvent {
	std::function<void()> fn;
	std::chrono::steady_clock::duration interval;
	std::chrono::steady_clock::time_point tp;
	bool is_interval;
	std::atomic<bool> cancelled{ false };

	template <typename F>
	TimerEvent(F&& _fn, std::chrono::steady_clock::duration _interval,
		std::chrono::steady_clock::time_point _tp, bool _is_interval)
		: fn(std::forward<F>(_fn)), interval(_interval), tp(_tp), is_interval(_is_interval) {
	}
};

// 严格全序比较器：按触发时间升序；时间相同时按指针内存物理地址升序（无回环风险、零额外字段）
export struct TimerEventCompare {
	using is_transparent = void;
	bool operator()(const std::shared_ptr<TimerEvent>& lhs, const std::shared_ptr<TimerEvent>& rhs) const noexcept {
		if (lhs->tp != rhs->tp) {
			return lhs->tp < rhs->tp;
		}
		return std::less<const TimerEvent*>{}(lhs.get(), rhs.get());
	}
};

export template <class Mutex = std::shared_mutex>
class ConcurrentTimerQueue {
public:
	using value_type = std::shared_ptr<TimerEvent>;
	using size_type = typename std::set<value_type, TimerEventCompare>::size_type;

	ConcurrentTimerQueue() = default;
	~ConcurrentTimerQueue() = default;

	// 写操作：独占锁。返回新插入节点是否成为了最早到期项
	bool push(value_type val) {
		std::unique_lock lock(mtx_);
		bool is_new_earliest = tree_.empty() || comp_(val, *tree_.begin());
		tree_.insert(std::move(val));
		return is_new_earliest;
	}

	// 写操作：独占锁。精准就地物理抹除，若删除的是最早项返回 true
	bool erase(const value_type& val) {
		std::unique_lock lock(mtx_);
		if (tree_.empty() || !val) {
			return false;
		}
		auto it = tree_.find(val);
		if (it != tree_.end()) {
			bool was_earliest = (it == tree_.begin());
			tree_.erase(it); // 立即从红黑树拔除，内部 shared_ptr 当场析构
			return was_earliest;
		}
		return false;
	}

	// 写操作：独占锁。条件出队，到期则通过 extract 拔除并移出所有权，0 次拷贝
	template <typename Pred, typename OnConditionFalse>
	TryPopStatus try_pop_if(Pred&& pred, value_type& out_result, OnConditionFalse&& on_cond_false) {
		std::unique_lock lock(mtx_);
		if (tree_.empty()) {
			return TryPopStatus::Empty;
		}

		auto it = tree_.begin();
		const auto& earliest = *it;
		if (pred(earliest)) {
			// C++17/20 节点提取技术：避免内存重分配，直接接管节点所有权
			auto node = tree_.extract(it);
			out_result = std::move(node.value());
			return TryPopStatus::Success;
		}

		on_cond_false(earliest);
		return TryPopStatus::ConditionFalse;
	}

	void clear() {
		std::unique_lock lock(mtx_);
		tree_.clear();
	}

	// 读操作：共享锁
	bool peek_front(value_type& result) const {
		std::shared_lock lock(mtx_);
		if (tree_.empty()) {
			return false;
		}
		result = *tree_.begin();
		return true;
	}

	[[nodiscard]] bool empty() const {
		std::shared_lock lock(mtx_);
		return tree_.empty();
	}

	[[nodiscard]] size_type size() const {
		std::shared_lock lock(mtx_);
		return tree_.size();
	}

private:
	std::set<value_type, TimerEventCompare> tree_;
	[[no_unique_address]] TimerEventCompare comp_{};
	mutable Mutex mtx_;
};

export template<typename Tag>
struct TimerHandle {
	std::shared_ptr<TimerEvent> event;
	[[nodiscard]] bool valid() const noexcept { return event != nullptr; }
};

export using TimeoutHandle = TimerHandle<TimeoutTag>;
export using IntervalHandle = TimerHandle<IntervalTag>;

export class ThreadTimer {
private:
	struct Prop {
		ConcurrentTimerQueue<std::shared_mutex> timer_queue;
		WakeEvent worker_event;
		std::function<void()> initial;
	};

	std::shared_ptr<Prop> prop;
	std::jthread worker_thread;

	template<class DefaultDur = std::chrono::milliseconds, class TimeType, class F, class... Args>
	std::shared_ptr<TimerEvent> create_timer(bool is_interval, F&& f, TimeType time, Args&&... args) {
		auto resolved_time = [&]() {
			if constexpr (std::is_arithmetic_v<std::decay_t<TimeType>>) {
				return DefaultDur(static_cast<std::size_t>(time));
			}
			else {
				return time;
			}
			}();

		auto tp = std::chrono::steady_clock::now() + resolved_time;

		// C++20 pack expansion 完美转发闭包
		auto fn = [f = std::forward<F>(f), ...args = std::forward<Args>(args)]() mutable {
			std::invoke(f, args...);
			};

		auto ev = std::make_shared<TimerEvent>(std::move(fn), resolved_time, tp, is_interval);
		auto ev_ret = ev;

		// 若该事件成为堆顶最早项，唤醒工作线程重新校准睡眠时间
		if (prop->timer_queue.push(std::move(ev))) {
			prop->worker_event.wake();
		}

		return ev_ret;
	}

	template<typename HandleType>
	void cancel_timer(HandleType& handle) {
		if (handle.valid()) {
			// 1. 标记取消（原子屏障防并发执行）
			handle.event->cancelled.store(true, std::memory_order_release);

			// 2. 立即从红黑树中物理抹除节点，其捕获的 lambda 闭包和大对象内存当场析构！
			if (prop->timer_queue.erase(handle.event)) {
				// 若删除的是堆顶最早项，唤醒工作线程以重新调整休眠时长
				prop->worker_event.wake();
			}

			// 3. 句柄放弃所有权，杜绝悬挂
			handle.event.reset();
		}
	}

	inline static void initial_settle() {
#if defined(_WIN32)
		using ZwSetTimerResolutionFn = NTSTATUS(__stdcall*)(
			IN  ULONG    DesiredResolution,
			IN  BOOLEAN  SetResolution,
			OUT PULONG   CurrentResolution
			);

		static const auto ZwSetTimerResolution =
			reinterpret_cast<ZwSetTimerResolutionFn>(
				GetProcAddress(GetModuleHandleW(L"ntdll.dll"), "ZwSetTimerResolution")
				);

		struct TimerResolutionGuard {
			ULONG resolution_100ns = 0;
			bool active = false;

			explicit TimerResolutionGuard(float milliseconds) noexcept {
				if (ZwSetTimerResolution) {
					resolution_100ns = static_cast<ULONG>(milliseconds * 10000.0f);
					ULONG current = 0;
					if (ZwSetTimerResolution(resolution_100ns, TRUE, &current) >= 0) {
						active = true;
					}
				}
			}

			~TimerResolutionGuard() noexcept {
				if (active && ZwSetTimerResolution) {
					ULONG current = 0;
					ZwSetTimerResolution(resolution_100ns, FALSE, &current);
				}
			}

			TimerResolutionGuard(const TimerResolutionGuard&) = delete;
			TimerResolutionGuard& operator=(const TimerResolutionGuard&) = delete;
			TimerResolutionGuard(TimerResolutionGuard&&) = delete;
			TimerResolutionGuard& operator=(TimerResolutionGuard&&) = delete;
		};

		auto SetTimerResolutionAuto = [](float milliseconds = 1.0f) {
			[[maybe_unused]] static const TimerResolutionGuard guard(milliseconds);
			};

		auto SetProcessInformationAuto = []() {
			std::int64_t affinity_mask = 1;
			affinity_mask = ~affinity_mask;
			SetThreadAffinityMask(GetCurrentThread(), affinity_mask);
			SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);

#ifndef PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION
#define PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION 0x4 
#endif
			PROCESS_POWER_THROTTLING_STATE state{};
			state.Version = PROCESS_POWER_THROTTLING_CURRENT_VERSION;
			state.ControlMask = PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION;
			state.StateMask = 0;
			SetProcessInformation(GetCurrentProcess(), ProcessPowerThrottling, &state, sizeof(state));
			};

		SetTimerResolutionAuto();
		SetProcessInformationAuto();
#endif
	}

public:
	template<class F>
	explicit ThreadTimer(F&& f) {
		prop = std::make_shared<Prop>();
		prop->initial = std::forward<F>(f);

		worker_thread = std::jthread([p = prop](std::stop_token st) {
			p->initial();

			while (!st.stop_requested()) {
				auto now = std::chrono::steady_clock::now();
				std::chrono::steady_clock::time_point next_tp{};
				std::shared_ptr<TimerEvent> item;

				auto status = p->timer_queue.try_pop_if(
					[now](const std::shared_ptr<TimerEvent>& elem) noexcept {
						return elem->tp <= now;
					},
					item,
					[&next_tp](const std::shared_ptr<TimerEvent>& elem) noexcept {
						next_tp = elem->tp;
					}
				);

				if (status == TryPopStatus::Empty) {
					p->worker_event.wait();
					continue;
				}

				if (status == TryPopStatus::ConditionFalse) {
					p->worker_event.wait_until(next_tp);
					continue;
				}

				if (st.stop_requested()) {
					break;
				}

				// 并发防御：出队前若刚好被 cancel 则跳过
				if (item->cancelled.load(std::memory_order_acquire)) {
					continue;
				}

				utils::console("passed time: {}    expected: {}\n",
					std::chrono::duration_cast<std::chrono::milliseconds>(now - (item->tp - item->interval)),
					std::chrono::duration_cast<std::chrono::milliseconds>(item->interval)
				);

				// item 生命周期由当前栈严格持有，执行期间外部即使 cancel 也不可能发生 UAF
				item->fn();

				// 周期定时器：更新时间重新插入红黑树
				if (item->is_interval && !item->cancelled.load(std::memory_order_acquire)) {
					item->tp = std::chrono::steady_clock::now() + item->interval;
					p->timer_queue.push(std::move(item));
				}
			}

			p->timer_queue.clear();
			});
	}

	ThreadTimer() : ThreadTimer(initial_settle) { utils::log().cout_color = ""; }

	~ThreadTimer() {
		if (prop) {
			worker_thread.request_stop();
			prop->worker_event.wake();
		}
	}

	template<class DefaultDur = std::chrono::milliseconds, class TimeType, class F, class... Args>
	TimeoutHandle setTimeout(F&& f, TimeType time, Args&&... args) {
		return TimeoutHandle{ create_timer<DefaultDur>(false, std::forward<F>(f), time, std::forward<Args>(args)...) };
	}

	template<class DefaultDur = std::chrono::milliseconds, class TimeType, class F, class... Args>
	IntervalHandle setInterval(F&& f, TimeType time, Args&&... args) {
		return IntervalHandle{ create_timer<DefaultDur>(true, std::forward<F>(f), time, std::forward<Args>(args)...) };
	}

	void clearTimeout(TimeoutHandle& handle) { cancel_timer(handle); }
	void clearInterval(IntervalHandle& handle) { cancel_timer(handle); }
};