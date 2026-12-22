// ============================================================================
//  Tetris:NNUE —— 可选神经网络后端（Pimpl）
//  模型/样本二进制格式与 ref/train-nnue.py 一致。
// ============================================================================
export module Tetris:NNUE;

export import std;

export struct NNUEOut {
	float value = 0.0f;
	float policy_logit = 0.0f;
};

export struct NNUEAcc {
	alignas(32) std::array<std::int16_t, 256> v{};
};

export class NNUEEngine {
public:
	NNUEEngine();
	~NNUEEngine();
	NNUEEngine(NNUEEngine&&) noexcept;
	NNUEEngine& operator=(NNUEEngine&&) noexcept;
	NNUEEngine(const NNUEEngine&) = delete;
	NNUEEngine& operator=(const NNUEEngine&) = delete;

	[[nodiscard]] bool load(std::string_view path);
	[[nodiscard]] bool is_ready() const noexcept;
	void refresh_board(NNUEAcc& acc, const std::uint16_t rows[20], int mh) const noexcept;
	void apply_row_delta(NNUEAcc& acc, int row, std::uint16_t old_mask, std::uint16_t new_mask) const noexcept;
	[[nodiscard]] NNUEOut eval(const NNUEAcc& acc, std::uint8_t cur, std::uint8_t hold,
		const std::uint8_t next_q[5], std::uint8_t b2b, std::uint8_t combo,
		std::uint8_t pending, std::uint8_t max_h, std::uint8_t meta) const noexcept;

	bool open_writer(std::string_view path);
	void write_sample(const std::uint16_t rows[20], std::uint8_t cur, std::uint8_t hold,
		const std::uint8_t next_q[5], std::uint8_t b2b, std::uint8_t combo,
		std::uint8_t pending, std::uint8_t max_h, std::uint8_t meta,
		float value_tgt, float policy_tgt, std::uint32_t group_id);
	std::uint64_t close_writer();

private:
	struct Impl;
	std::unique_ptr<Impl> p_;
};

struct NNUEEngine::Impl {
	static constexpr std::uint32_t kModelMagic = 0x45554E4EU;
	static constexpr std::uint32_t kDataMagic = 0x54414454U;
	static constexpr std::uint32_t kVersion = 1U;
	static constexpr int kRows = 20, kBands = 4, kMasks = 1024, kCtx = 128;
	static constexpr int kH1 = 256, kH2 = 32, kH3 = 32;

	bool ok = false;
	std::vector<std::int16_t> row_emb, ctx_emb;
	alignas(32) std::array<std::int16_t, kH1> bias0{};
	alignas(32) std::array<std::array<std::int8_t, kH1>, kH2> w1{};
	alignas(32) std::array<std::int32_t, kH2> b1{};
	alignas(32) std::array<std::array<std::int8_t, kH2>, kH3> w2{};
	alignas(32) std::array<std::int32_t, kH3> b2{};
	alignas(32) std::array<std::int8_t, kH3> vw{}, pw{};
	std::int32_t vb = 0, pb = 0;

#pragma pack(push, 1)
	struct DataHeader {
		std::uint32_t magic = kDataMagic;
		std::uint32_t version = kVersion;
		std::uint64_t count = 0;
	};
	struct Sample {
		std::uint16_t rows[kRows]{};
		std::uint8_t cur = 0, hold = 7;
		std::uint8_t next_q[5]{};
		std::uint8_t b2b = 0, combo = 0, pending = 0, max_h = 0, meta = 0;
		float value_tgt = 0.0f, policy_tgt = 0.0f;
		std::uint32_t group_id = 0;
	};
#pragma pack(pop)
	static_assert(sizeof(Sample) == 64);

	std::ofstream writer;
	std::vector<Sample> buffer;
	std::uint64_t written = 0;

	const std::int16_t* row_ptr(int row, std::uint16_t mask) const noexcept {
		const int band = (std::min)(kBands - 1, row >> 2);
		return row_emb.data() + (static_cast<std::size_t>(band) * kMasks + (mask & 0x3FFU)) * kH1;
	}
	void flush() {
		if (!buffer.empty() && writer) {
			writer.write(reinterpret_cast<const char*>(buffer.data()),
				static_cast<std::streamsize>(buffer.size() * sizeof(Sample)));
			written += buffer.size();
			buffer.clear();
		}
	}
};

inline NNUEEngine::NNUEEngine() : p_(std::make_unique<Impl>()) {}
inline NNUEEngine::~NNUEEngine() { if (p_) (void)close_writer(); }
inline NNUEEngine::NNUEEngine(NNUEEngine&&) noexcept = default;
inline NNUEEngine& NNUEEngine::operator=(NNUEEngine&&) noexcept = default;

inline bool NNUEEngine::is_ready() const noexcept { return p_ && p_->ok; }

inline bool NNUEEngine::load(std::string_view path) {
	auto& d = *p_;
	std::ifstream file(std::string(path), std::ios::binary);
	if (!file) return false;
	std::uint32_t header[5]{};
	file.read(reinterpret_cast<char*>(header), sizeof(header));
	if (!file || header[0] != Impl::kModelMagic || header[1] != Impl::kVersion
		|| header[2] != Impl::kH1 || header[3] != Impl::kH2 || header[4] != Impl::kH3) return false;
	d.row_emb.resize(static_cast<std::size_t>(Impl::kBands) * Impl::kMasks * Impl::kH1);
	d.ctx_emb.resize(static_cast<std::size_t>(Impl::kCtx) * Impl::kH1);
	file.read(reinterpret_cast<char*>(d.row_emb.data()), d.row_emb.size() * 2);
	file.read(reinterpret_cast<char*>(d.ctx_emb.data()), d.ctx_emb.size() * 2);
	file.read(reinterpret_cast<char*>(d.bias0.data()), sizeof(d.bias0));
	file.read(reinterpret_cast<char*>(d.w1.data()), sizeof(d.w1));
	file.read(reinterpret_cast<char*>(d.b1.data()), sizeof(d.b1));
	file.read(reinterpret_cast<char*>(d.w2.data()), sizeof(d.w2));
	file.read(reinterpret_cast<char*>(d.b2.data()), sizeof(d.b2));
	file.read(reinterpret_cast<char*>(d.vw.data()), sizeof(d.vw));
	file.read(reinterpret_cast<char*>(&d.vb), sizeof(d.vb));
	file.read(reinterpret_cast<char*>(d.pw.data()), sizeof(d.pw));
	file.read(reinterpret_cast<char*>(&d.pb), sizeof(d.pb));
	d.ok = static_cast<bool>(file);
	return d.ok;
}

inline void NNUEEngine::refresh_board(NNUEAcc& acc, const std::uint16_t rows[20], int mh) const noexcept {
	const auto& d = *p_;
	acc.v = d.bias0;
	const int limit = (std::min)(Impl::kRows, mh);
	for (int r = 0; r < limit; ++r) {
		if (rows[r] == 0) continue;
		const auto* src = d.row_ptr(r, rows[r]);
		for (int i = 0; i < Impl::kH1; ++i) acc.v[i] = static_cast<std::int16_t>(acc.v[i] + src[i]);
	}
}

inline void NNUEEngine::apply_row_delta(NNUEAcc& acc, int row, std::uint16_t old_mask, std::uint16_t new_mask) const noexcept {
	if (row < 0 || row >= Impl::kRows || old_mask == new_mask) return;
	const auto& d = *p_;
	const auto* a = old_mask ? d.row_ptr(row, old_mask) : nullptr;
	const auto* b = new_mask ? d.row_ptr(row, new_mask) : nullptr;
	for (int i = 0; i < Impl::kH1; ++i) {
		std::int32_t v = acc.v[i];
		if (a) v -= a[i];
		if (b) v += b[i];
		acc.v[i] = static_cast<std::int16_t>(v);
	}
}

inline NNUEOut NNUEEngine::eval(const NNUEAcc& base, std::uint8_t cur, std::uint8_t hold,
	const std::uint8_t next_q[5], std::uint8_t b2b, std::uint8_t combo,
	std::uint8_t pending, std::uint8_t max_h, std::uint8_t meta) const noexcept {
	const auto& d = *p_;
	alignas(32) auto acc = base.v;
	int ctx[15]{}, n = 0;
	ctx[n++] = cur % 7;
	ctx[n++] = 7 + (std::min)(7, static_cast<int>(hold));
	for (int i = 0; i < 5; ++i) ctx[n++] = 15 + i * 7 + (next_q[i] % 7);
	ctx[n++] = 50 + (b2b ? 1 : 0);
	ctx[n++] = 52 + (std::min)(7, static_cast<int>(combo));
	ctx[n++] = 60 + (std::min)(9, static_cast<int>(pending));
	ctx[n++] = 70 + (std::min)(19, static_cast<int>(max_h));
	ctx[n++] = 90 + (std::min)(4, static_cast<int>(meta & 7));
	ctx[n++] = 95 + (std::min)(2, static_cast<int>((meta >> 3) & 3));
	if (meta & 32) ctx[n++] = 98;
	if (meta & 64) ctx[n++] = 99;
	for (int k = 0; k < n; ++k) {
		const auto* src = d.ctx_emb.data() + static_cast<std::size_t>(ctx[k]) * Impl::kH1;
		for (int i = 0; i < Impl::kH1; ++i) acc[i] = static_cast<std::int16_t>(acc[i] + src[i]);
	}
	alignas(32) std::array<std::uint8_t, Impl::kH1> a1{};
	for (int i = 0; i < Impl::kH1; ++i) {
		const auto c = std::clamp<std::int32_t>(acc[i], 0, 127);
		a1[i] = static_cast<std::uint8_t>((c * c) >> 7);
	}
	alignas(32) std::array<std::uint8_t, Impl::kH2> a2{};
	for (int o = 0; o < Impl::kH2; ++o) {
		std::int32_t sum = d.b1[o];
		for (int i = 0; i < Impl::kH1; ++i) sum += static_cast<std::int32_t>(a1[i]) * d.w1[o][i];
		a2[o] = static_cast<std::uint8_t>(std::clamp<std::int32_t>(sum >> 6, 0, 127));
	}
	alignas(32) std::array<std::uint8_t, Impl::kH3> a3{};
	for (int o = 0; o < Impl::kH3; ++o) {
		std::int32_t sum = d.b2[o];
		for (int i = 0; i < Impl::kH2; ++i) sum += static_cast<std::int32_t>(a2[i]) * d.w2[o][i];
		a3[o] = static_cast<std::uint8_t>(std::clamp<std::int32_t>(sum >> 6, 0, 127));
	}
	std::int32_t value = d.vb, policy = d.pb;
	for (int i = 0; i < Impl::kH3; ++i) {
		value += static_cast<std::int32_t>(a3[i]) * d.vw[i];
		policy += static_cast<std::int32_t>(a3[i]) * d.pw[i];
	}
	constexpr float kScale = 1.0f / (127.0f * 64.0f);
	return { float(value) * kScale, float(policy) * kScale };
}

inline bool NNUEEngine::open_writer(std::string_view path) {
	auto& d = *p_;
	d.writer.open(std::string(path), std::ios::binary);
	if (!d.writer) return false;
	Impl::DataHeader header{};
	d.writer.write(reinterpret_cast<const char*>(&header), sizeof(header));
	d.written = 0;
	d.buffer.reserve(4096);
	return true;
}

inline void NNUEEngine::write_sample(const std::uint16_t rows[20], std::uint8_t cur, std::uint8_t hold,
	const std::uint8_t next_q[5], std::uint8_t b2b, std::uint8_t combo,
	std::uint8_t pending, std::uint8_t max_h, std::uint8_t meta,
	float value_tgt, float policy_tgt, std::uint32_t group_id) {
	auto& d = *p_;
	Impl::Sample s{};
	std::memcpy(s.rows, rows, sizeof(s.rows));
	s.cur = cur;
	s.hold = hold;
	std::memcpy(s.next_q, next_q, sizeof(s.next_q));
	s.b2b = b2b;
	s.combo = combo;
	s.pending = pending;
	s.max_h = max_h;
	s.meta = meta;
	s.value_tgt = value_tgt;
	s.policy_tgt = policy_tgt;
	s.group_id = group_id;
	d.buffer.push_back(s);
	if (d.buffer.size() >= 4096) d.flush();
}

inline std::uint64_t NNUEEngine::close_writer() {
	auto& d = *p_;
	if (!d.writer.is_open()) return d.written;
	d.flush();
	d.writer.seekp(0);
	Impl::DataHeader header{};
	header.count = d.written;
	d.writer.write(reinterpret_cast<const char*>(&header), sizeof(header));
	d.writer.close();
	return d.written;
}
