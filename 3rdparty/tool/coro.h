// ============================================================================
//  tool.coro —— 协程基础件（从旧 tool.h 拆出）
//
//  coro::async_manual_reset_event : 可等待的手动复位事件
//  coro::task                     : void 返回型协程的最小 task
//
//  文件名保持 .h，本文件是模块接口单元。
// ============================================================================
export module tool.coro;

export import std;

export namespace coro {
	class async_manual_reset_event
	{
	public:
		struct awaiter
		{
			awaiter(const async_manual_reset_event& event) noexcept
				: m_event(event)
			{
			}

			bool await_ready() const noexcept {
				return m_event.is_set();
			}

			bool await_suspend(std::coroutine_handle<> awaitingCoroutine) noexcept {
				// 特殊 m_state 值：表示事件已经处于 set 状态
				const void* const setState = &m_event;

				// 记住等待协程的句柄
				m_awaitingCoroutine = awaitingCoroutine;

				// 尝试原子地把本 awaiter 压入链表头
				void* oldValue = m_event.m_state.load(std::memory_order_acquire);
				do
				{
					// 已是 set 状态则立即恢复
					if (oldValue == setState) return false;

					// 让当前节点指向旧的链表头
					m_next = static_cast<awaiter*>(oldValue);

					// 把本 awaiter 换到链表头
				} while (!m_event.m_state.compare_exchange_weak(
					oldValue,
					this,
					std::memory_order_release,
					std::memory_order_acquire));

				// 入链成功，保持挂起
				return true;
			}

			void await_resume() noexcept {}

		private:
			friend struct async_manual_reset_event;

			const async_manual_reset_event& m_event;
			std::coroutine_handle<> m_awaitingCoroutine;
			awaiter* m_next;
		};

		async_manual_reset_event(bool initiallySet = false) noexcept
			: m_state(initiallySet ? this : nullptr)
		{
		}

		// 禁止拷贝 / 移动
		async_manual_reset_event(const async_manual_reset_event&) = delete;
		async_manual_reset_event(async_manual_reset_event&&) = delete;
		async_manual_reset_event& operator=(const async_manual_reset_event&) = delete;
		async_manual_reset_event& operator=(async_manual_reset_event&&) = delete;

		bool is_set() const noexcept {
			return m_state.load(std::memory_order_acquire) == this;
		}

		awaiter operator co_await() const noexcept {
			return awaiter{ *this };
		}

		void set() noexcept {
			// release：让后续 co_await 看到之前的写入
			// acquire：让我们看到等待者之前的写入
			void* oldValue = m_state.exchange(this, std::memory_order_acq_rel);
			if (oldValue != this)
			{
				// 之前不是 set 状态：oldValue 是等待者链表头
				auto* waiters = static_cast<awaiter*>(oldValue);
				while (waiters != nullptr)
				{
					// 恢复协程可能销毁 awaiter，先读出 m_next
					auto* next = waiters->m_next;
					waiters->m_awaitingCoroutine.resume();
					waiters = next;
				}
			}
		}

		void reset() noexcept {
			void* oldValue = this;
			m_state.compare_exchange_strong(oldValue, nullptr, std::memory_order_acquire);
		}

	private:

		friend struct awaiter;

		// this   => set 状态
		// 其它   => 未 set，指向 awaiter* 链表头
		mutable std::atomic<void*> m_state;

	};

	// void 返回型协程的最小 task。
	struct task
	{
		struct promise_type
		{
			task get_return_object() { return {}; }
			std::suspend_never initial_suspend() { return {}; }
			std::suspend_always final_suspend() noexcept { return {}; }
			void return_void() {}
			void unhandled_exception() {}
		};
	};
}