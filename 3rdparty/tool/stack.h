// ============================================================================
//  tool.stack —— 无锁栈（从旧 tool.h 拆出）
//
//  文件名保持 .h，本文件是模块接口单元。
// ============================================================================
export module tool.stack;

export import std;

export template<class T>
class lock_free_stack
{
private:
	struct node;

	struct counted_node_ptr
	{
		int external_count;
		node* ptr;
	};

	struct node
	{
		std::shared_ptr<T> data;
		std::atomic<int> internal_count;
		counted_node_ptr next;

		node(T const& data_) :
			data(std::make_shared<T>(data_)),
			internal_count(0)
		{
			next.ptr = nullptr;
			next.external_count = 0;
		}
	};

	std::atomic<counted_node_ptr> head;
	std::atomic<std::size_t> active_nodes;

	void increase_head_count(counted_node_ptr& old_counter)
	{
		counted_node_ptr new_counter;
		do
		{
			new_counter = old_counter;
			++new_counter.external_count;
		} while (!head.compare_exchange_strong(old_counter, new_counter,
			std::memory_order_acquire,
			std::memory_order_relaxed));
		old_counter.external_count = new_counter.external_count;
	}

public:
	lock_free_stack() noexcept
		: head(counted_node_ptr{ 0, nullptr }), active_nodes(0)
	{
	}

	lock_free_stack(std::initializer_list<T> init)
		: head(counted_node_ptr{ 0, nullptr }), active_nodes(0)
	{
		for (auto it = init.end(); it != init.begin(); )
		{
			--it;
			push(*it);
		}
	}

	~lock_free_stack()
	{
		while (pop());
	}

	lock_free_stack(const lock_free_stack&) = delete;
	lock_free_stack& operator=(const lock_free_stack&) = delete;
	lock_free_stack(lock_free_stack&&) = delete;
	lock_free_stack& operator=(lock_free_stack&&) = delete;

	void push(T const& data)
	{
		counted_node_ptr new_node;
		new_node.ptr = new node(data);
		new_node.external_count = 1;
		new_node.ptr->next = head.load(std::memory_order_relaxed);
		while (!head.compare_exchange_weak(new_node.ptr->next, new_node,
			std::memory_order_release,
			std::memory_order_relaxed));
		active_nodes.fetch_add(1, std::memory_order_relaxed);
	}

	std::shared_ptr<T> pop()
	{
		counted_node_ptr old_head = head.load(std::memory_order_relaxed);
		for (;;)
		{
			increase_head_count(old_head);
			node* const ptr = old_head.ptr;
			if (!ptr)
			{
				return std::shared_ptr<T>();
			}
			if (head.compare_exchange_strong(old_head, ptr->next,
				std::memory_order_relaxed))
			{
				std::shared_ptr<T> res;
				res.swap(ptr->data);
				int const count_increase = old_head.external_count - 2;
				if (ptr->internal_count.fetch_add(count_increase,
					std::memory_order_release) == -count_increase)
				{
					delete ptr;
				}
				active_nodes.fetch_sub(1, std::memory_order_relaxed);
				return res;
			}
			else if (ptr->internal_count.fetch_add(-1,
				std::memory_order_relaxed) == 1)
			{
				(void)ptr->internal_count.load(std::memory_order_acquire);
				delete ptr;
			}
		}
	}

	std::size_t size() const noexcept
	{
		return active_nodes.load(std::memory_order_relaxed);
	}

	bool empty() const noexcept
	{
		return active_nodes.load(std::memory_order_relaxed) == 0;
	}
};