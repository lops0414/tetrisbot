// ============================================================================
//  Tetris:NNUE —— AVX2 SIMD 向量化神经网络推理引擎（v3 544维战术特征 / v2 / v1 全向后兼容）
//  20 逐行 + 32 纵向结构 + 15 对局上下文；128-32-32 版全表仅 5.4MB，常驻 L1/L2/L3 缓存！
// ============================================================================
module;
#if defined(_MSC_VER) || defined(__AVX2__)
#include <immintrin.h>
#endif
export module Tetris:NNUE;

export import std;

export struct NNUEOut {
	float value = 0.0f;
	float policy_logit = 0.0f;
};

export struct NNUEAcc {
	alignas(32) std::array<std::int16_t, 512> v{};
};

// 精确 DP 预计算的 10-bit 缺格掩码最小横向覆盖块数表（镜像严格不变：lut[m] == lut[bitrev10(m)]）
export inline constexpr std::array<std::uint8_t, 1024> kGeoPtcLut = []() noexcept {
	std::array<std::uint8_t, 1024> lut{};
	for (int mask = 1; mask < 1024; ++mask) {
		int dp[11]{};
		for (int i = 1; i <= 10; ++i) dp[i] = 99;
		for (int i = 0; i < 10; ++i) {
			if (dp[i] >= 99) continue;
			if (((mask >> i) & 1) == 0) {
				if (dp[i] < dp[i + 1]) dp[i + 1] = dp[i];
			}
			const int n3 = (i + 3 < 10) ? (i + 3) : 10;
			if (dp[i] + 1 < dp[n3]) dp[n3] = dp[i] + 1;
			if (i <= 6 && ((mask >> i) & 0xF) == 0xF) {
				if (dp[i] + 1 < dp[i + 4]) dp[i + 4] = dp[i] + 1;
			}
		}
		lut[static_cast<std::size_t>(mask)] = static_cast<std::uint8_t>(dp[10]);
	}
	return lut;
}();

// 估算当前盘面“还需要放几块才能产生至少一次消行”（clear_dist，1..6；空盘返回 3；与 train-nnue.py 100% 比特精确一致）
export [[nodiscard]] inline int compute_clear_dist_raw(const std::uint64_t cols[10], const int h[10],
	int roof, std::uint8_t cur_id, std::uint8_t hold_id) noexcept {
	const int lim = (std::min)(20, roof);
	if (lim <= 0) return 3;
	std::uint64_t blocked_rows = 0ULL;
	std::uint64_t z1 = 0ULL, z2 = 0ULL, reach1 = 0ULL;
	for (int x = 0; x < 10; ++x) {
		const int hx = (std::min)(20, h[x]);
		const std::uint64_t col20 = cols[x] & 0xFFFFFULL;
		const std::uint64_t e = (~col20) & 0xFFFFFULL;
		z2 |= (z1 & e);
		z1 |= e;
		if (hx < 20) reach1 |= (0xFULL << hx);
		if (hx <= 0) continue;
		std::uint64_t buried = (~col20) & ((1ULL << hx) - 1ULL);
		if (hx >= 2) {
			const int y_ov = hx - 2;
			if (((col20 >> y_ov) & 1ULL) == 0ULL
				&& ((x > 0 && h[x - 1] <= y_ov) || (x < 9 && h[x + 1] <= y_ov))) {
				buried &= ~(1ULL << y_ov);
			}
		}
		blocked_rows |= buried;
	}
	const std::uint64_t lim_mask = (1ULL << lim) - 1ULL;
	if (((z1 & ~z2) & reach1 & lim_mask) != 0ULL) return 1;
	const std::uint64_t unblocked = lim_mask & ~blocked_rows;
	const bool has_i = (cur_id == 0U || hold_id == 0U);
	const bool has_t = (cur_id == 2U || hold_id == 2U);
	int best = 6;
	for (std::uint64_t um = unblocked; um; um &= um - 1ULL) {
		const int y = std::countr_zero(um);
		std::uint32_t miss = 0U;
		int e_cnt = 0, overhangs = 0, tot_cells = 0;
		for (int x = 0; x < 10; ++x) {
			if (((cols[x] >> y) & 1ULL) == 0ULL) {
				miss |= (1U << x);
				++e_cnt;
				const int hx = (std::min)(20, h[x]);
				if (hx > y) {
					++overhangs;
					tot_cells += 2;
				}
				else {
					tot_cells += (y - hx) + 1;
				}
			}
		}
		if (miss == 0U) return 1;
		if (overhangs > 1) continue;
		const int geo = static_cast<int>(kGeoPtcLut[miss]);
		int ptc = (std::max)((tot_cells + 3) / 4, geo);
		if (overhangs == 1) ptc = (std::max)(ptc, has_t ? 1 : 2);
		else if (e_cnt == 4 && geo == 1 && tot_cells == 4 && !has_i) ptc = (std::max)(ptc, 2);
		if (ptc < best) {
			best = ptc;
			if (best == 1) break;
		}
	}
	return std::clamp(best, 1, 6);
}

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
	[[nodiscard]] std::uint32_t version() const noexcept;
	[[nodiscard]] int hidden1() const noexcept;
	[[nodiscard]] int hidden2() const noexcept;
	[[nodiscard]] int hidden3() const noexcept;

	void copy_acc(NNUEAcc& dst, const NNUEAcc& src) const noexcept;
	void add_queue_ctx(NNUEAcc& acc, std::uint8_t cur, std::uint8_t hold, const std::uint8_t next_q[5]) const noexcept;
	void refresh_board(NNUEAcc& acc, const std::uint16_t rows[20], int mh) const noexcept;
	void apply_row_delta(NNUEAcc& acc, int row, std::uint16_t old_mask, std::uint16_t new_mask) const noexcept;

	// v2 推荐接口：传入 cols[10]（可从 TetrisMap::data 直接传）以零开销提取纵向列高/洞/高差/井深特征；
	// pre_queue=true 时跳过 cur/hold/next_q[0..4] 7 维查表（已预先合入 acc，100% 比特精确等价）
	[[nodiscard]] NNUEOut eval(const NNUEAcc& acc, const std::uint64_t* cols10,
		std::uint8_t cur, std::uint8_t hold, const std::uint8_t next_q[5],
		std::uint8_t b2b, std::uint8_t combo, std::uint8_t pending,
		std::uint8_t max_h, std::uint8_t meta, bool pre_queue = false) const noexcept;

	// 兼容旧调用（不传 cols 时跳过纵向附加特征或仅用于 v1）
	[[nodiscard]] NNUEOut eval(const NNUEAcc& acc, std::uint8_t cur, std::uint8_t hold,
		const std::uint8_t next_q[5], std::uint8_t b2b, std::uint8_t combo,
		std::uint8_t pending, std::uint8_t max_h, std::uint8_t meta) const noexcept {
		return eval(acc, nullptr, cur, hold, next_q, b2b, combo, pending, max_h, meta);
	}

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
	static constexpr int kRows = 20, kMasks = 1024;
	static constexpr int kMaxH1 = 512, kMaxH2 = 64, kMaxH3 = 64;

	bool ok = false;
	std::uint32_t ver = 2;
	int bands = 20, ctx_feats = 512;
	int h1 = 512, h2 = 64, h3 = 64;

	std::vector<std::int16_t> row_emb, ctx_emb;
	alignas(32) std::array<std::int16_t, kMaxH1> bias0{};
	alignas(32) std::array<std::array<std::int8_t, kMaxH1>, kMaxH2> w1{};
	alignas(32) std::array<std::array<std::int8_t, kMaxH2 * 4>, kMaxH1 / 4> w1_p{};
	alignas(32) std::array<std::int32_t, kMaxH2> b1{};
	alignas(32) std::array<std::array<std::int8_t, kMaxH2>, kMaxH3> w2{};
	alignas(32) std::array<std::array<std::int8_t, kMaxH3 * 4>, kMaxH2 / 4> w2_p{};
	alignas(32) std::array<std::int32_t, kMaxH3> b2{};
	alignas(32) std::array<std::int8_t, kMaxH3> vw{}, pw{};
	std::int32_t vb = 0, pb = 0;

#pragma pack(push, 1)
	struct DataHeader { std::uint32_t magic = kDataMagic, version = 1U; std::uint64_t count = 0; };
	struct Sample {
		std::uint16_t rows[kRows]{};
		std::uint8_t cur = 0, hold = 7, next_q[5]{}, b2b = 0, combo = 0, pending = 0, max_h = 0, meta = 0;
		float value_tgt = 0.0f, policy_tgt = 0.0f;
		std::uint32_t group_id = 0;
	};
#pragma pack(pop)
	static_assert(sizeof(Sample) == 64);

	std::mutex write_mtx;
	std::ofstream writer;
	std::vector<Sample> buffer;
	std::uint64_t written = 0;

	const std::int16_t* row_ptr(int row, std::uint16_t mask) const noexcept {
		const int band = (bands == kRows) ? row : (std::min)(bands - 1, row >> 2);
		return row_emb.data() + (static_cast<std::size_t>(band) * kMasks + (mask & 0x3FFU)) * static_cast<std::size_t>(h1);
	}
	void flush_unlocked() {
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
inline std::uint32_t NNUEEngine::version() const noexcept { return p_ ? p_->ver : 0U; }
inline int NNUEEngine::hidden1() const noexcept { return p_ ? p_->h1 : 0; }
inline int NNUEEngine::hidden2() const noexcept { return p_ ? p_->h2 : 0; }
inline int NNUEEngine::hidden3() const noexcept { return p_ ? p_->h3 : 0; }

inline bool NNUEEngine::load(std::string_view path) {
	auto& d = *p_;
	d.ok = false;
	std::ifstream f(std::string(path), std::ios::binary);
	if (!f) return false;
	std::uint32_t h[5]{};
	f.read(reinterpret_cast<char*>(h), sizeof(h));
	if (!f || h[0] != Impl::kModelMagic) return false;

	if (h[1] == 1U && h[2] == 256U && h[3] == 32U && h[4] == 32U) {
		d.ver = 1U; d.bands = 4; d.ctx_feats = 128; d.h1 = 256; d.h2 = 32; d.h3 = 32;
	}
	else if ((h[1] == 2U || h[1] == 3U)
		&& (h[2] == 128U || h[2] == 256U || h[2] == 512U)
		&& (h[3] == 32U || h[3] == 64U)
		&& (h[4] == 32U || h[4] == 64U)) {
		d.ver = h[1]; d.bands = 20; d.ctx_feats = (h[1] >= 3U) ? 544 : 512;
		d.h1 = static_cast<int>(h[2]);
		d.h2 = static_cast<int>(h[3]);
		d.h3 = static_cast<int>(h[4]);
	}
	else return false;

	d.row_emb.resize(static_cast<std::size_t>(d.bands) * Impl::kMasks * d.h1);
	d.ctx_emb.resize(static_cast<std::size_t>(d.ctx_feats) * d.h1);
	d.bias0.fill(0); d.b1.fill(0); d.b2.fill(0); d.vw.fill(0); d.pw.fill(0);
	for (auto& r : d.w1) r.fill(0);
	for (auto& r : d.w1_p) r.fill(0);
	for (auto& r : d.w2) r.fill(0);
	for (auto& r : d.w2_p) r.fill(0);

	auto rd = [&](void* ptr, std::size_t sz) { f.read(static_cast<char*>(ptr), static_cast<std::streamsize>(sz)); };
	rd(d.row_emb.data(), d.row_emb.size() * 2);
	rd(d.ctx_emb.data(), d.ctx_emb.size() * 2);
	rd(d.bias0.data(), static_cast<std::size_t>(d.h1) * 2);
	for (int o = 0; o < d.h2; ++o) rd(d.w1[o].data(), static_cast<std::size_t>(d.h1));
	rd(d.b1.data(), static_cast<std::size_t>(d.h2) * 4);
	for (int o = 0; o < d.h3; ++o) rd(d.w2[o].data(), static_cast<std::size_t>(d.h2));
	rd(d.b2.data(), static_cast<std::size_t>(d.h3) * 4);
	rd(d.vw.data(), static_cast<std::size_t>(d.h3));
	rd(&d.vb, 4);
	rd(d.pw.data(), static_cast<std::size_t>(d.h3));
	rd(&d.pb, 4);
	if (static_cast<bool>(f)) {
		// 预打包为 4-byte 块转置布局 w_p[j][o*4 + k] = w[o][j*4 + k]，支持 AVX2 零水平归约 + 稀疏块跳过（100% 比特精确等价）
		for (int j = 0; j < d.h1 / 4; ++j)
			for (int o = 0; o < d.h2; ++o)
				for (int k = 0; k < 4; ++k)
					d.w1_p[j][o * 4 + k] = d.w1[o][j * 4 + k];
		for (int j = 0; j < d.h2 / 4; ++j)
			for (int o = 0; o < d.h3; ++o)
				for (int k = 0; k < 4; ++k)
					d.w2_p[j][o * 4 + k] = d.w2[o][j * 4 + k];
		d.ok = true;
	}
	return d.ok;
}

namespace nnue_simd {
inline void add_i16(std::int16_t* dst, const std::int16_t* src, int n) noexcept {
#if defined(__AVX2__)
	for (int i = 0; i < n; i += 16) {
		__m256i a = _mm256_load_si256(reinterpret_cast<const __m256i*>(dst + i));
		__m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
		_mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_add_epi16(a, b));
	}
#else
	for (int i = 0; i < n; ++i) dst[i] = static_cast<std::int16_t>(dst[i] + src[i]);
#endif
}

inline void sub_i16(std::int16_t* dst, const std::int16_t* src, int n) noexcept {
#if defined(__AVX2__)
	for (int i = 0; i < n; i += 16) {
		__m256i a = _mm256_load_si256(reinterpret_cast<const __m256i*>(dst + i));
		__m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
		_mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_sub_epi16(a, b));
	}
#else
	for (int i = 0; i < n; ++i) dst[i] = static_cast<std::int16_t>(dst[i] - src[i]);
#endif
}

inline void delta_i16(std::int16_t* dst, const std::int16_t* sub_p, const std::int16_t* add_p, int n) noexcept {
#if defined(__AVX2__)
	for (int i = 0; i < n; i += 16) {
		__m256i a = _mm256_load_si256(reinterpret_cast<const __m256i*>(dst + i));
		__m256i s = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sub_p + i));
		__m256i p = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(add_p + i));
		_mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_add_epi16(_mm256_sub_epi16(a, s), p));
	}
#else
	for (int i = 0; i < n; ++i) dst[i] = static_cast<std::int16_t>(dst[i] - sub_p[i] + add_p[i]);
#endif
}

#if defined(__AVX2__)
inline std::int32_t hsum_epi32(__m256i v) noexcept {
	__m128i lo = _mm256_castsi256_si128(v);
	__m128i hi = _mm256_extracti128_si256(v, 1);
	__m128i s = _mm_add_epi32(lo, hi);
	s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
	s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
	return _mm_cvtsi128_si32(s);
}

inline std::int32_t dot_u8_i8(const std::uint8_t* a, const std::int8_t* w, int n) noexcept {
	const __m256i ones = _mm256_set1_epi16(1);
	__m256i sum = _mm256_setzero_si256();
	for (int i = 0; i < n; i += 32) {
		__m256i p = _mm256_maddubs_epi16(
			_mm256_load_si256(reinterpret_cast<const __m256i*>(a + i)),
			_mm256_load_si256(reinterpret_cast<const __m256i*>(w + i)));
		sum = _mm256_add_epi32(sum, _mm256_madd_epi16(p, ones));
	}
	return hsum_epi32(sum);
}

// 稀疏块跳过的 AVX2 线性层（4-byte 块广播 + 寄存器常驻 32/64 输出累加器，零水平归约，100% 比特精确等价）
template <int Stride>
inline void sparse_linear_crelu(const std::uint8_t* in_u8, int in_len,
	const std::array<std::int8_t, Stride>* w_p, const std::int32_t* bias,
	std::uint8_t* out_u8, int out_len) noexcept {
	const __m256i ones = _mm256_set1_epi16(1);
	const __m256i vzero = _mm256_setzero_si256();
	const __m256i v127 = _mm256_set1_epi32(127);
	const int groups = out_len >> 3; // 4 (h=32) 或 8 (h=64)
	__m256i acc[8];
	for (int g = 0; g < groups; ++g)
		acc[g] = _mm256_load_si256(reinterpret_cast<const __m256i*>(bias + g * 8));

	const auto* in32 = reinterpret_cast<const std::uint32_t*>(in_u8);
	const int chunks = in_len >> 2;
	if (groups == 8) {
		__m256i a0 = acc[0], a1 = acc[1], a2 = acc[2], a3 = acc[3];
		__m256i a4 = acc[4], a5 = acc[5], a6 = acc[6], a7 = acc[7];
		for (int j = 0; j < chunks; ++j) {
			const std::uint32_t c = in32[j];
			if (!c) continue;
			const __m256i va = _mm256_set1_epi32(static_cast<int>(c));
			const std::int8_t* wp = w_p[j].data();
			a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(va, _mm256_load_si256(reinterpret_cast<const __m256i*>(wp + 0))), ones));
			a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_maddubs_epi16(va, _mm256_load_si256(reinterpret_cast<const __m256i*>(wp + 32))), ones));
			a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_maddubs_epi16(va, _mm256_load_si256(reinterpret_cast<const __m256i*>(wp + 64))), ones));
			a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(_mm256_maddubs_epi16(va, _mm256_load_si256(reinterpret_cast<const __m256i*>(wp + 96))), ones));
			a4 = _mm256_add_epi32(a4, _mm256_madd_epi16(_mm256_maddubs_epi16(va, _mm256_load_si256(reinterpret_cast<const __m256i*>(wp + 128))), ones));
			a5 = _mm256_add_epi32(a5, _mm256_madd_epi16(_mm256_maddubs_epi16(va, _mm256_load_si256(reinterpret_cast<const __m256i*>(wp + 160))), ones));
			a6 = _mm256_add_epi32(a6, _mm256_madd_epi16(_mm256_maddubs_epi16(va, _mm256_load_si256(reinterpret_cast<const __m256i*>(wp + 192))), ones));
			a7 = _mm256_add_epi32(a7, _mm256_madd_epi16(_mm256_maddubs_epi16(va, _mm256_load_si256(reinterpret_cast<const __m256i*>(wp + 224))), ones));
		}
		acc[0] = a0; acc[1] = a1; acc[2] = a2; acc[3] = a3;
		acc[4] = a4; acc[5] = a5; acc[6] = a6; acc[7] = a7;
	}
	else if (groups == 4) {
		__m256i a0 = acc[0], a1 = acc[1], a2 = acc[2], a3 = acc[3];
		for (int j = 0; j < chunks; ++j) {
			const std::uint32_t c = in32[j];
			if (!c) continue;
			const __m256i va = _mm256_set1_epi32(static_cast<int>(c));
			const std::int8_t* wp = w_p[j].data();
			a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(va, _mm256_load_si256(reinterpret_cast<const __m256i*>(wp + 0))), ones));
			a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_maddubs_epi16(va, _mm256_load_si256(reinterpret_cast<const __m256i*>(wp + 32))), ones));
			a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_maddubs_epi16(va, _mm256_load_si256(reinterpret_cast<const __m256i*>(wp + 64))), ones));
			a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(_mm256_maddubs_epi16(va, _mm256_load_si256(reinterpret_cast<const __m256i*>(wp + 96))), ones));
		}
		acc[0] = a0; acc[1] = a1; acc[2] = a2; acc[3] = a3;
	}
	else {
		for (int j = 0; j < chunks; ++j) {
			const std::uint32_t c = in32[j];
			if (!c) continue;
			const __m256i va = _mm256_set1_epi32(static_cast<int>(c));
			const std::int8_t* wp = w_p[j].data();
			for (int g = 0; g < groups; ++g) {
				__m256i p = _mm256_maddubs_epi16(va, _mm256_load_si256(reinterpret_cast<const __m256i*>(wp + g * 32)));
				acc[g] = _mm256_add_epi32(acc[g], _mm256_madd_epi16(p, ones));
			}
		}
	}

	for (int g = 0; g < groups; g += 4) {
		__m256i c0 = _mm256_min_epi32(_mm256_max_epi32(_mm256_srai_epi32(acc[g + 0], 6), vzero), v127);
		__m256i c1 = _mm256_min_epi32(_mm256_max_epi32(_mm256_srai_epi32(acc[g + 1], 6), vzero), v127);
		__m256i c2 = _mm256_min_epi32(_mm256_max_epi32(_mm256_srai_epi32(acc[g + 2], 6), vzero), v127);
		__m256i c3 = _mm256_min_epi32(_mm256_max_epi32(_mm256_srai_epi32(acc[g + 3], 6), vzero), v127);
		__m256i p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(c0, c1), _MM_SHUFFLE(3, 1, 2, 0));
		__m256i p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(c2, c3), _MM_SHUFFLE(3, 1, 2, 0));
		__m256i packed = _mm256_permute4x64_epi64(_mm256_packus_epi16(p01, p23), _MM_SHUFFLE(3, 1, 2, 0));
		_mm256_store_si256(reinterpret_cast<__m256i*>(out_u8 + g * 8), packed);
	}
}
#endif
}  // namespace nnue_simd

inline void NNUEEngine::copy_acc(NNUEAcc& dst, const NNUEAcc& src) const noexcept {
	std::memcpy(dst.v.data(), src.v.data(), static_cast<std::size_t>(p_->h1) * sizeof(std::int16_t));
}

inline void NNUEEngine::add_queue_ctx(NNUEAcc& acc, std::uint8_t cur, std::uint8_t hold, const std::uint8_t next_q[5]) const noexcept {
	const auto& d = *p_;
	if (cur < 7U)
		nnue_simd::add_i16(acc.v.data(), d.ctx_emb.data() + static_cast<std::size_t>(cur) * d.h1, d.h1);
	nnue_simd::add_i16(acc.v.data(), d.ctx_emb.data() + static_cast<std::size_t>(7 + (std::min)(7, static_cast<int>(hold))) * d.h1, d.h1);
	for (int i = 0; i < 5; ++i) {
		if (next_q[i] < 7U)
			nnue_simd::add_i16(acc.v.data(), d.ctx_emb.data() + static_cast<std::size_t>(15 + i * 7 + next_q[i]) * d.h1, d.h1);
	}
}

inline void NNUEEngine::refresh_board(NNUEAcc& acc, const std::uint16_t rows[20], int mh) const noexcept {
	const auto& d = *p_;
	std::memcpy(acc.v.data(), d.bias0.data(), static_cast<std::size_t>(d.h1) * 2);
	const int limit = (std::min)(Impl::kRows, mh);
	for (int r = 0; r < limit; ++r)
		if (rows[r]) nnue_simd::add_i16(acc.v.data(), d.row_ptr(r, rows[r]), d.h1);
}

inline void NNUEEngine::apply_row_delta(NNUEAcc& acc, int row, std::uint16_t old_mask, std::uint16_t new_mask) const noexcept {
	if (static_cast<unsigned>(row) >= Impl::kRows || old_mask == new_mask) return;
	const auto& d = *p_;
	const auto* a = old_mask ? d.row_ptr(row, old_mask) : nullptr;
	const auto* b = new_mask ? d.row_ptr(row, new_mask) : nullptr;
	if (a && b) nnue_simd::delta_i16(acc.v.data(), a, b, d.h1);
	else if (b) nnue_simd::add_i16(acc.v.data(), b, d.h1);
	else if (a) nnue_simd::sub_i16(acc.v.data(), a, d.h1);
}

inline NNUEOut NNUEEngine::eval(const NNUEAcc& base, const std::uint64_t* cols10,
	std::uint8_t cur, std::uint8_t hold, const std::uint8_t next_q[5],
	std::uint8_t b2b, std::uint8_t combo, std::uint8_t pending,
	std::uint8_t max_h, std::uint8_t meta, bool pre_queue) const noexcept {
	const auto& d = *p_;

	int ctx[72]{}, n = 0;
	if (!pre_queue) {
		if (cur < 7U) ctx[n++] = static_cast<int>(cur);
		ctx[n++] = 7 + (std::min)(7, static_cast<int>(hold));
		for (int i = 0; i < 5; ++i) {
			if (next_q[i] < 7U) ctx[n++] = 15 + i * 7 + static_cast<int>(next_q[i]);
		}
	}
	ctx[n++] = 50 + (b2b ? 1 : 0);
	ctx[n++] = 52 + (std::min)(7, static_cast<int>(combo));
	ctx[n++] = 60 + (std::min)(9, static_cast<int>(pending));
	ctx[n++] = 70 + (std::min)(19, static_cast<int>(max_h));
	ctx[n++] = 90 + (std::min)(4, static_cast<int>(meta & 7));
	ctx[n++] = 95 + (std::min)(2, static_cast<int>((meta >> 3) & 3));
	if (meta & 32) ctx[n++] = 98;
	if (meta & 64) ctx[n++] = 99;

	// v2 纵向结构特征（与 tools/train-nnue.py 的 GPU 向量化提取 100% 比特级一致；融合遍历减少 3× 列扫描）
	if (d.ver >= 2U && cols10 != nullptr) {
		std::uint64_t col20_arr[10]{};
		int ch[10]{}, tot_holes = 0, roofed_holes = 0, wx = 0, max_ch = 0, max_blk = 0, spawn_ch = 0;
		std::uint64_t z1 = 0ULL, z2 = 0ULL, reach1 = 0ULL;
		for (int x = 0; x < 10; ++x) {
			const std::uint64_t col20 = cols10[x] & 0xFFFFFULL;
			col20_arr[x] = col20;
			const std::uint64_t e = (~col20) & 0xFFFFFULL;
			z2 |= (z1 & e);
			z1 |= e;
			const int h = col20 ? (64 - std::countl_zero(col20)) : 0;
			ch[x] = h;
			if (h < 20) reach1 |= (0xFULL << h);
			if (h > max_ch) max_ch = h;
			if (h < ch[wx]) wx = x;
			if (x >= 3 && x <= 6 && h > spawn_ch) spawn_ch = h;
			ctx[n++] = 100 + x * 16 + (std::min)(15, h); // 100..259
			int holes_x = 0;
			if (h > 1) {
				const std::uint64_t empty = (~col20) & ((1ULL << h) - 1ULL);
				holes_x = std::popcount(empty);
				tot_holes += holes_x;
				const std::uint64_t rh = empty & (col20 >> 1);
				if (rh) {
					roofed_holes += std::popcount(rh);
					const int hy = 63 - std::countl_zero(rh);
					const int blk = h - 1 - hy;
					if (blk > max_blk) max_blk = blk;
				}
			}
			ctx[n++] = 260 + x * 4 + (std::min)(3, holes_x); // 260..299
		}
		ctx[n++] = 300 + (std::min)(15, tot_holes); // 300..315
		int abs_bump = 0, inner_trans = 0;
		for (int x = 0; x < 9; ++x) {
			const int diff = ch[x + 1] - ch[x];
			abs_bump += (diff < 0) ? -diff : diff;
			inner_trans += std::popcount(col20_arr[x] ^ col20_arr[x + 1]);
			ctx[n++] = 316 + x * 9 + (std::clamp(diff, -4, 4) + 4); // 316..396
		}
		const std::uint64_t clean9 = z1 & ~z2;
		const std::uint64_t lim_mask = (max_ch > 0) ? ((1ULL << max_ch) - 1ULL) : 0ULL;
		// 槽 397..399：clear_dist（fast-path 直接复用已算 clean9/reach1，100% 比特精确等价）
		const int cd = (max_ch <= 0) ? 3
			: (((clean9 & reach1 & lim_mask) != 0ULL) ? 1 : compute_clear_dist_raw(col20_arr, ch, max_ch, cur, hold));
		ctx[n++] = 397 + std::clamp(cd - 1, 0, 2); // 397..399
		std::uint64_t wmask = 0xFFFFFULL;
		int self_holes = 0, overhang_cnt = 0;
		for (int x = 0; x < 10; ++x) {
			if (x != wx) wmask &= col20_arr[x];
			const int h = ch[x];
			if (h > 1) {
				const std::uint64_t empty = (~col20_arr[x]) & ((1ULL << h) - 1ULL);
				self_holes += std::popcount(empty & ~clean9);
				const int y_ov = h - 2;
				if (((col20_arr[x] >> y_ov) & 1ULL) == 0ULL) {
					if ((x > 0 && ch[x - 1] <= y_ov) || (x < 9 && ch[x + 1] <= y_ov)) ++overhang_cnt;
				}
			}
		}
		const int wdepth = std::countr_one(wmask >> ch[wx]);
		ctx[n++] = 400 + wx; // 400..409
		ctx[n++] = 410 + (std::min)(7, wdepth); // 410..417
		ctx[n++] = 418 + (std::min)(15, roofed_holes); // 418..433
		ctx[n++] = 434 + (std::min)(15, self_holes); // 434..449
		ctx[n++] = 450 + (std::min)(9, std::popcount(clean9)); // 450..459
		ctx[n++] = 460 + (std::min)(9, overhang_cnt); // 460..469
		ctx[n++] = 470 + (std::min)(15, abs_bump / 2); // 470..485
		ctx[n++] = 486 + (std::min)(15, inner_trans / 4); // 486..501
		ctx[n++] = 502 + (std::min)(7, max_blk); // 502..509
		if (wdepth >= 3) ctx[n++] = 510; // 510
		if (spawn_ch >= 14) ctx[n++] = 511; // 511

		// v3 战术特征槽 512..543（与 tools/train-nnue.py GPU 向量化提取 100% 比特精确一致且镜像不变）
		if (d.ver >= 3U) {
			// 512..519: t_dist (0=cur/hold 为 T, 1..5=next_q 位置, 6=含未知槽, 7=已知 6 块全无 T)
			int t_dist = 7;
			if (cur == 2U || hold == 2U) {
				t_dist = 0;
			}
			else {
				bool any_unk = (cur >= 7U);
				for (int i = 0; i < 5; ++i) {
					if (next_q[i] == 2U) { t_dist = i + 1; break; }
					if (next_q[i] >= 7U) any_unk = true;
				}
				if (t_dist == 7 && any_unk) t_dist = 6;
			}
			ctx[n++] = 512 + t_dist;

			// 520..527: garb_blk（最高洁净 9/10 垃圾洞行上方被压格数 0..7）
			int garb_blk = 0;
			if (clean9 != 0ULL) {
				const int top_g = 63 - std::countl_zero(clean9);
				for (int x = 0; x < 10; ++x) {
					if (((col20_arr[x] >> top_g) & 1ULL) == 0ULL) {
						if (ch[x] > top_g + 1) garb_blk = (std::min)(7, ch[x] - 1 - top_g);
						break;
					}
				}
			}
			ctx[n++] = 520 + garb_blk;

			// 528..535: sec_well_bucket（非主井 wx 孤立次级井深度二次方和 // 2，0..7）
			int sec_well_sum = 0;
			if (max_ch > 1) {
				for (int x = 0; x < 10; ++x) {
					if (x == wx || ch[x] >= max_ch) continue;
					const std::uint64_t l = (x > 0) ? col20_arr[x - 1] : lim_mask;
					const std::uint64_t r = (x < 9) ? col20_arr[x + 1] : lim_mask;
					const int sw_d = (std::min)(6, std::countr_one((((~col20_arr[x]) & l & r & lim_mask) >> ch[x])));
					sec_well_sum += sw_d * (sw_d + 1) / 2;
				}
			}
			ctx[n++] = 528 + (std::min)(7, sec_well_sum / 2);

			// 536..539: t2_bucket（接地且天空畅通 T2 槽就绪度：0=无, 1=半成型悬檐, 2=单行就绪, 3=双行现成 TSD）
			int t2_bucket = 0;
			for (int x = 0; x <= 7; ++x) {
				const int y = ch[x + 1];
				if (y > 17) continue;
				const bool s_ok = (((col20_arr[x] >> y) & 1ULL) != 0ULL) && (((col20_arr[x + 2] >> y) & 1ULL) != 0ULL);
				if (!s_ok) continue;
				const bool b_ok = (((col20_arr[x] >> (y + 1)) & 1ULL) == 0ULL) && (((col20_arr[x + 2] >> (y + 1)) & 1ULL) == 0ULL);
				if (!b_ok) continue;
				const bool ov_l = ((col20_arr[x] >> (y + 2)) & 1ULL) != 0ULL;
				const bool ov_r = ((col20_arr[x + 2] >> (y + 2)) & 1ULL) != 0ULL;
				if (ov_l == ov_r) continue;
				int r0_cnt = 0, r1_cnt = 0;
				for (int c = 0; c < 10; ++c) {
					r0_cnt += static_cast<int>((col20_arr[c] >> y) & 1ULL);
					r1_cnt += static_cast<int>((col20_arr[c] >> (y + 1)) & 1ULL);
				}
				const int sc = 1 + (r0_cnt == 9 ? 1 : 0) + (r1_cnt == 7 ? 1 : 0);
				if (sc > t2_bucket) t2_bucket = sc;
			}
			ctx[n++] = 536 + t2_bucket;

			// 540..543: 战术交互布尔特征（B2B×T2、T槽×供T、垃圾井畅通、深干枯 cd>=4）
			if (t2_bucket >= 3 && b2b != 0U) ctx[n++] = 540;
			if (t2_bucket >= 2 && t_dist <= 2) ctx[n++] = 541;
			if (clean9 != 0ULL && garb_blk == 0) ctx[n++] = 542;
			if (cd >= 4) ctx[n++] = 543;
		}
	}

	alignas(32) std::uint8_t a1[Impl::kMaxH1]{};
	alignas(32) std::uint8_t a2[Impl::kMaxH2]{};
	alignas(32) std::uint8_t a3[Impl::kMaxH3]{};

#if defined(__AVX2__)
	// 寄存器融合：base + sum(ctx_emb) -> SCReLU -> a1（消除 65 轮 acc[512] L1 读写往返 + memcpy！）
	const std::int16_t* ctx_ptrs[72];
	for (int k = 0; k < n; ++k)
		ctx_ptrs[k] = d.ctx_emb.data() + static_cast<std::size_t>(ctx[k]) * d.h1;
	const __m256i vzero = _mm256_setzero_si256();
	const __m256i v127 = _mm256_set1_epi16(127);
	if (d.h1 == 128) {
		// H1=128 极速全寄存器常驻路径：全部 128 维 int16 一次装入 8 个 YMM 寄存器，单趟流式累加 ctx_emb，零外层循环与零溢出！
		__m256i v0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(base.v.data() + 0));
		__m256i v1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(base.v.data() + 16));
		__m256i v2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(base.v.data() + 32));
		__m256i v3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(base.v.data() + 48));
		__m256i v4 = _mm256_load_si256(reinterpret_cast<const __m256i*>(base.v.data() + 64));
		__m256i v5 = _mm256_load_si256(reinterpret_cast<const __m256i*>(base.v.data() + 80));
		__m256i v6 = _mm256_load_si256(reinterpret_cast<const __m256i*>(base.v.data() + 96));
		__m256i v7 = _mm256_load_si256(reinterpret_cast<const __m256i*>(base.v.data() + 112));
		for (int k = 0; k < n; ++k) {
			const auto* p = ctx_ptrs[k];
			v0 = _mm256_add_epi16(v0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 0)));
			v1 = _mm256_add_epi16(v1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 16)));
			v2 = _mm256_add_epi16(v2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 32)));
			v3 = _mm256_add_epi16(v3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 48)));
			v4 = _mm256_add_epi16(v4, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 64)));
			v5 = _mm256_add_epi16(v5, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 80)));
			v6 = _mm256_add_epi16(v6, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 96)));
			v7 = _mm256_add_epi16(v7, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 112)));
		}
		auto screlu = [&](__m256i v) noexcept {
			v = _mm256_min_epi16(_mm256_max_epi16(v, vzero), v127);
			return _mm256_srli_epi16(_mm256_mullo_epi16(v, v), 7);
		};
		v0 = screlu(v0); v1 = screlu(v1); v2 = screlu(v2); v3 = screlu(v3);
		v4 = screlu(v4); v5 = screlu(v5); v6 = screlu(v6); v7 = screlu(v7);
		_mm256_store_si256(reinterpret_cast<__m256i*>(a1 + 0),
			_mm256_permute4x64_epi64(_mm256_packus_epi16(v0, v1), _MM_SHUFFLE(3, 1, 2, 0)));
		_mm256_store_si256(reinterpret_cast<__m256i*>(a1 + 32),
			_mm256_permute4x64_epi64(_mm256_packus_epi16(v2, v3), _MM_SHUFFLE(3, 1, 2, 0)));
		_mm256_store_si256(reinterpret_cast<__m256i*>(a1 + 64),
			_mm256_permute4x64_epi64(_mm256_packus_epi16(v4, v5), _MM_SHUFFLE(3, 1, 2, 0)));
		_mm256_store_si256(reinterpret_cast<__m256i*>(a1 + 96),
			_mm256_permute4x64_epi64(_mm256_packus_epi16(v6, v7), _MM_SHUFFLE(3, 1, 2, 0)));
	}
	else {
		for (int i = 0; i < d.h1; i += 64) {
			__m256i v0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(base.v.data() + i));
			__m256i v1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(base.v.data() + i + 16));
			__m256i v2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(base.v.data() + i + 32));
			__m256i v3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(base.v.data() + i + 48));
			for (int k = 0; k < n; ++k) {
				const auto* p = ctx_ptrs[k] + i;
				v0 = _mm256_add_epi16(v0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)));
				v1 = _mm256_add_epi16(v1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 16)));
				v2 = _mm256_add_epi16(v2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 32)));
				v3 = _mm256_add_epi16(v3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 48)));
			}
			v0 = _mm256_min_epi16(_mm256_max_epi16(v0, vzero), v127);
			v1 = _mm256_min_epi16(_mm256_max_epi16(v1, vzero), v127);
			v2 = _mm256_min_epi16(_mm256_max_epi16(v2, vzero), v127);
			v3 = _mm256_min_epi16(_mm256_max_epi16(v3, vzero), v127);
			v0 = _mm256_srli_epi16(_mm256_mullo_epi16(v0, v0), 7);
			v1 = _mm256_srli_epi16(_mm256_mullo_epi16(v1, v1), 7);
			v2 = _mm256_srli_epi16(_mm256_mullo_epi16(v2, v2), 7);
			v3 = _mm256_srli_epi16(_mm256_mullo_epi16(v3, v3), 7);
			_mm256_store_si256(reinterpret_cast<__m256i*>(a1 + i),
				_mm256_permute4x64_epi64(_mm256_packus_epi16(v0, v1), _MM_SHUFFLE(3, 1, 2, 0)));
			_mm256_store_si256(reinterpret_cast<__m256i*>(a1 + i + 32),
				_mm256_permute4x64_epi64(_mm256_packus_epi16(v2, v3), _MM_SHUFFLE(3, 1, 2, 0)));
		}
	}
	nnue_simd::sparse_linear_crelu(a1, d.h1, d.w1_p.data(), d.b1.data(), a2, d.h2);
	nnue_simd::sparse_linear_crelu(a2, d.h2, d.w2_p.data(), d.b2.data(), a3, d.h3);
	const std::int32_t value = d.vb + nnue_simd::dot_u8_i8(a3, d.vw.data(), d.h3);
	const std::int32_t policy = d.pb + nnue_simd::dot_u8_i8(a3, d.pw.data(), d.h3);
#else
	alignas(32) std::int16_t acc[Impl::kMaxH1];
	std::memcpy(acc, base.v.data(), static_cast<std::size_t>(d.h1) * 2);
	for (int k = 0; k < n; ++k)
		nnue_simd::add_i16(acc, d.ctx_emb.data() + static_cast<std::size_t>(ctx[k]) * d.h1, d.h1);
	for (int i = 0; i < d.h1; ++i) {
		const auto c = std::clamp<std::int32_t>(acc[i], 0, 127);
		a1[i] = static_cast<std::uint8_t>((c * c) >> 7);
	}
	for (int o = 0; o < d.h2; ++o) {
		std::int32_t s = d.b1[o];
		for (int i = 0; i < d.h1; ++i) s += static_cast<std::int32_t>(a1[i]) * d.w1[o][i];
		a2[o] = static_cast<std::uint8_t>(std::clamp<std::int32_t>(s >> 6, 0, 127));
	}
	for (int o = 0; o < d.h3; ++o) {
		std::int32_t s = d.b2[o];
		for (int i = 0; i < d.h2; ++i) s += static_cast<std::int32_t>(a2[i]) * d.w2[o][i];
		a3[o] = static_cast<std::uint8_t>(std::clamp<std::int32_t>(s >> 6, 0, 127));
	}
	std::int32_t value = d.vb, policy = d.pb;
	for (int i = 0; i < d.h3; ++i) {
		value += static_cast<std::int32_t>(a3[i]) * d.vw[i];
		policy += static_cast<std::int32_t>(a3[i]) * d.pw[i];
	}
#endif
	constexpr float kScale = 1.0f / (127.0f * 64.0f);
	return { float(value) * kScale, float(policy) * kScale };
}

inline bool NNUEEngine::open_writer(std::string_view path) {
	auto& d = *p_;
	std::lock_guard lk(d.write_mtx);
	d.writer.open(std::string(path), std::ios::binary);
	if (!d.writer) return false;
	Impl::DataHeader h{};
	d.writer.write(reinterpret_cast<const char*>(&h), sizeof(h));
	d.written = 0;
	d.buffer.clear();
	d.buffer.reserve(8192);
	return true;
}

inline void NNUEEngine::write_sample(const std::uint16_t rows[20], std::uint8_t cur, std::uint8_t hold,
	const std::uint8_t next_q[5], std::uint8_t b2b, std::uint8_t combo,
	std::uint8_t pending, std::uint8_t max_h, std::uint8_t meta,
	float value_tgt, float policy_tgt, std::uint32_t group_id) {
	auto& d = *p_;
	Impl::Sample s{};
	std::memcpy(s.rows, rows, sizeof(s.rows));
	s.cur = cur; s.hold = hold; std::memcpy(s.next_q, next_q, 5);
	s.b2b = b2b; s.combo = combo; s.pending = pending; s.max_h = max_h; s.meta = meta;
	s.value_tgt = value_tgt; s.policy_tgt = policy_tgt; s.group_id = group_id;
	std::lock_guard lk(d.write_mtx);
	d.buffer.push_back(s);
	if (d.buffer.size() >= 8192) d.flush_unlocked();
}

inline std::uint64_t NNUEEngine::close_writer() {
	auto& d = *p_;
	std::lock_guard lk(d.write_mtx);
	if (!d.writer.is_open()) return d.written;
	d.flush_unlocked();
	d.writer.seekp(0);
	Impl::DataHeader h{};
	h.count = d.written;
	d.writer.write(reinterpret_cast<const char*>(&h), sizeof(h));
	d.writer.close();
	return d.written;
}
