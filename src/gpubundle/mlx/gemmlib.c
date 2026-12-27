/*
 * gemmlib.c
 * AMDRadeonRDNA4
 *
 * Matrix multiplies for the kernels that air2amdgpu.cpp knows by name (knownGemm): MLX's steel_gemm_fused_* of half and bfloat, on gfx12's
 * matrix units, and of float (at the end). Compiled to gfx1201 bitcode by src/gpubundle/helpers/air2amdgpu/build.sh (gemmlib.h) and linked in like rtlib.c; plain C, no libraries.
 *
 * MLX's kernel has each group of 4 waves compute a 64x64 block of D, 16 of depth at a time through threadgroup memory, two barriers a
 * step. Translated as it is, it reaches a fifth of what the card can do. Here one group in four computes a 128x128 block (the others end
 * at once), each wave 64x64 of it, 32 of depth a step, and fetches a step while it multiplies the one before. 4096^3 on an RX 9070 XT:
 * 28 -> 130 TFLOP/s, all of it in the card's memory (2026-12-23).
 *
 * The matrix units' layout (RDNA4 ISA 7.12.2, a wave of 32), as used here: lane l holds as 8 16-bit values row l % 16 of A, or column
 * l % 16 of B, at depths (l / 16) * 8 + 0..7, and as 8 floats rows (l / 16) * 8 + 0..7 of column l % 16 of D. (The depths in another
 * order than the ISA's, the same for A and B, which the sum does not see.)
 */

typedef unsigned short ushort;
typedef unsigned int uint;
typedef unsigned long ulong_t;
typedef short short8 __attribute__((ext_vector_type(8)));
typedef _Float16 half8 __attribute__((ext_vector_type(8)));
typedef float float8 __attribute__((ext_vector_type(8)));
typedef uint uint4 __attribute__((ext_vector_type(4)));
#define GLOBAL __attribute__((address_space(1)))
#define LDS __attribute__((address_space(3)))
typedef struct { short8 v; } __attribute__((packed, aligned(2))) anywhere8;   // eight values at any even address

// MLX's GEMMParams and GEMMAddMMParams (steel/gemm/params.h)
typedef struct {
	int M, N, K, lda, ldb, ldd, tilesN, tilesM;
	long strideA, strideB, strideD;
	int swizzleLog, kIterations, batchNdim;
} Params;
typedef struct {
	int ldc, fdc;
	long strideC;
	float alpha, beta;
} AddParams;

#define INLINE static inline __attribute__((always_inline))
#define UNROLL _Pragma("clang loop unroll(full)")   // (the sums and tiles in registers, not in an array of scratch memory)
#define BARRIER() do { __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup"); } while (0)

enum { kDepth = 32, kPitch = 40 };   // depth of a step; values from one row of a step's slice to the next in LDS (80 bytes)

INLINE uint least(uint a, uint b) { return a < b ? a : b; }

INLINE float8 multiply(short8 a, short8 b, float8 c, int bf16)
{
	return bf16 ? __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c)
	            : __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(__builtin_bit_cast(half8, a), __builtin_bit_cast(half8, b), c);
}

// The lane's part of a 16x16 tile in the units' layout: lines first + line .. + 15 (rows of A, columns of B) at depths k + d .. + 15 of a
// matrix of `lines` x `depth`. `across`: the matrix has a depth a row (A transposed, B not), else a line a row. Past its ends: zeros.
// `first` and k are the same in the whole wave: a scalar base, and one 32-bit offset a lane.
INLINE short8 tile(GLOBAL const short *m, uint pitch, uint first, uint line, uint k, uint d, uint lines, uint depth, uint lane, int across, int inside)
{
	const uint l = line + lane % 16u, half = (lane / 16u) * 8u;
	short8 r = 0;

	if (inside) {
		GLOBAL const char *base = (GLOBAL const char *)(across ? m + (ulong_t)k * pitch + first : m + (ulong_t)first * pitch + k);
		if (across)   // 8 values of one depth each, turned within 8 lanes by the load (ISA 11.6)
			return __builtin_amdgcn_global_load_tr_b128_v8i16((GLOBAL short8 *)(base + (ulong_t)(((d + half + lane % 8u) * pitch + line + (lane & 8u)) * 2u)));
		return ((GLOBAL const anywhere8 *)(base + (ulong_t)((least(l, lines - 1 - first) * pitch + d + half) * 2u)))->v;
	}
	UNROLL
	for (uint e = 0; e < 8; e++)
		if (first + l < lines && k + d + half + e < depth) {
			const ulong_t a = first + l, b = k + d + half + e;
			r[e] = across ? m[b * pitch + a] : m[a * pitch + b];
		}
	return r;
}

INLINE short narrow(float x, int bf16)
{
	return bf16 ? __builtin_bit_cast(short, (__bf16)x) : __builtin_bit_cast(short, (_Float16)x);
}

INLINE float widen(short x, int bf16)
{
	return bf16 ? (float)__builtin_bit_cast(__bf16, x) : (float)__builtin_bit_cast(_Float16, x);
}

// One of A and B: where its lines and depths are, and the part of each step's slice of it that this wave fetches
typedef struct {
	GLOBAL const short *at;
	LDS short *slice;               // blockLines x kDepth values, kPitch apart
	uint pitch, first, lines;       // its first line in the matrix, the matrix's lines
	int across, inside;             // (tile)
	GLOBAL const short *scales, *biases;   // a quantized matrix (`bits`, 4 or 8, not 0; its values at `at`): one of each for `group` depths
	int bits, group, bf16;
	uint tile, tiles;               // the wave's first tile of the slice (two of depth to 16 lines) and how many
} Side;

INLINE void fetch(short8 *to, const Side *s, uint k, uint depth, uint lane, int inside)
{
	UNROLL
	for (uint e = 0; e < s->tiles; e++) {
		const uint t = s->tile + e;
		to[e] = tile(s->at, s->pitch, s->first, t / 2 * 16, k, t % 2 * 16, s->lines, depth, lane, s->across, inside && s->inside);
	}
}

INLINE void stage(const short8 *from, const Side *s, uint lane)
{
	UNROLL
	for (uint e = 0; e < s->tiles; e++) {
		const uint t = s->tile + e;
		*(LDS short8 *)&s->slice[(t / 2 * 16 + lane % 16u) * kPitch + t % 2 * 16 + (lane / 16u) * 8u] = from[e];
	}
}

INLINE short8 staged(const Side *s, uint line, uint d, uint lane)
{
	return *(LDS const short8 *)&s->slice[(line + lane % 16u) * kPitch + d + (lane / 16u) * 8u];
}

// The lane's one or two lines of a quantized matrix: 64 bytes of each, whole cache lines, which last for 4 steps of 4 bits or 2 of 8 (rows
// lie a power of two apart: a line read a part at a time was gone from the caches before the next). And the step's scales and biases.
typedef struct {
	uint word[2][16];
	float scale[2], bias[2];
} Packed;

INLINE uint packedLine(const Side *s, int r, uint lane) { return s->tile * 8 + r * 32 + lane; }

INLINE void fetchPacked(Packed *q, const Side *s, uint k, uint depth, uint lane)
{
	const int lines = s->tiles / 4, each = 128 / s->bits;   // depths to 16 bytes

	UNROLL
	for (int r = 0; r < lines; r++) {
		const ulong_t l = least(s->first + packedLine(s, r, lane), s->lines - 1);

		if (k / kDepth % (512 / s->bits / kDepth) == 0) {
			GLOBAL const uint *w = (GLOBAL const uint *)s->at + (l * s->pitch + k) / (32 / s->bits);
			const uint last = (depth - 1 - k) / each;

			UNROLL
			for (int u = 0; u < 4; u++) {   // (not past the line's end)
				const uint4 v = *(GLOBAL const uint4 *)&w[4 * least(u, last)];
				UNROLL
				for (int e = 0; e < 4; e++)
					q->word[r][4 * u + e] = v[e];
			}
		} else {
			UNROLL
			for (int e = 0; e + s->bits < 16; e++)
				q->word[r][e] = q->word[r][e + s->bits];
		}
		const ulong_t g = l * (s->pitch / s->group) + k / s->group;
		q->scale[r] = widen(s->scales[g], s->bf16), q->bias[r] = widen(s->biases[g], s->bf16);
	}
}

// A step's 32 values of each line into LDS, scaled and shifted in 32 bits and rounded to the type
INLINE void stagePacked(const Packed *q, const Side *s, uint lane)
{
	UNROLL
	for (int r = 0; r < (int)s->tiles / 4; r++)
		UNROLL
		for (int d = 0; d < kDepth; d += 8) {
			short8 v;

			UNROLL
			for (int e = 0; e < 8; e++) {
				const uint at = (d + e) * s->bits;
				v[e] = narrow(q->scale[r] * (float)(q->word[r][at / 32] >> at % 32 & ((1u << s->bits) - 1)) + q->bias[r], s->bf16);
			}
			*(LDS short8 *)&s->slice[packedLine(s, r, lane) * kPitch + d] = v;
		}
}

// Every step: the one fetched before into LDS, the next fetched, this one's products summed (the barriers: the step before is used up)
INLINE void steps(float8 sum[8][8], const Side *A, const Side *B, uint K, uint lane, uint wr, uint wc, int rows, int cols, int bf16, int whole)
{
	short8 a[16], b[16];
	Packed q;

	fetch(a, A, 0, K, lane, whole || kDepth <= K);
	if (B->bits)
		fetchPacked(&q, B, 0, K, lane);
	else
		fetch(b, B, 0, K, lane, whole || kDepth <= K);
	for (uint k = 0; k < K; k += kDepth) {
		BARRIER();
		stage(a, A, lane);
		if (B->bits)
			stagePacked(&q, B, lane);
		else
			stage(b, B, lane);
		BARRIER();
		if (k + kDepth < K) {
			fetch(a, A, k + kDepth, K, lane, whole || k + 2 * kDepth <= K);
			if (B->bits)
				fetchPacked(&q, B, k + kDepth, K, lane);
			else
				fetch(b, B, k + kDepth, K, lane, whole || k + 2 * kDepth <= K);
		}
		UNROLL
		for (uint d = 0; d < kDepth; d += 16) {
			short8 u[8], v[8];

			UNROLL
			for (int i = 0; i < rows; i++)
				u[i] = staged(A, wr + 16 * i, d, lane);
			UNROLL
			for (int j = 0; j < cols; j++)
				v[j] = staged(B, wc + 16 * j, d, lane);
			UNROLL
			for (int i = 0; i < rows; i++)
				UNROLL
				for (int j = 0; j < cols; j++)
					sum[i][j] = multiply(u[i], v[j], sum[i][j], bf16);
		}
	}
}

// The block of D, stepM x stepN of MLX's, that the group computes, if any is left for it. Groups start in the order of gx, on one shader
// engine after the other: the first of them get the work, not one in every stepM x stepN. And along D's shorter side, so that those with
// the same part of the larger matrix run together and find it in the L2 (512 x 14336 x 4096 in floats: 10 TFLOP/s along the longer, 27 so)
INLINE int groupAt(const Params *p, uint gx, uint gy, uint stepM, uint stepN, uint *x, uint *y)
{
	const uint n = gy * ((uint)p->tilesN << p->swizzleLog) + gx, down = (p->tilesM + stepM - 1) / stepM, across = (p->tilesN + stepN - 1) / stepN;
	const int byColumn = down < across;

	*x = (byColumn ? n / down : n % across) * stepN, *y = (byColumn ? n % down : n / across) * stepM;
	return n < down * across;
}

// D = A x B (+ C): the group's part. Each of its waves computes rows x cols tiles of 16x16, waveRows x waveCols waves side by side: a
// block of 16 * rows * waveRows by 16 * cols * waveCols, made of MLX's blocks of BM x BN, whose other groups end at once.
// quantized: how B is (its scales, biases, bits, group). partial: D is 32-bit floats, a sum to go on from.
INLINE void gemm(GLOBAL const short *A, GLOBAL const short *B, GLOBAL const short *C, GLOBAL short *D, const Params *p,
                 GLOBAL const AddParams *q, const Side *quantized, int partial, uint gx, uint gy, uint gz, uint lane, uint wave, LDS short *As, LDS short *Bs, int ta, int tb, int bf16,
                 int rows, int cols, int waveRows, int waveCols, int BM, int BN)
{
	const uint blockM = 16 * rows * waveRows, blockN = 16 * cols * waveCols, waves = waveRows * waveCols;
	const uint M = p->M, N = p->N, K = p->K;
	uint x, y;

	if (!groupAt(p, gx, gy, blockM / BM, blockN / BN, &x, &y))
		return;

	const uint row0 = y * BM, col0 = x * BN, wr = wave / waveCols * rows * 16, wc = wave % waveCols * cols * 16;
	const uint partA = blockM / 8 / waves, partB = blockN / 8 / waves;
	// (a line past the end is only a problem where the transposing load would read it: the other form reads the last line instead)
	const Side a = { A + p->strideA * gz, As, p->lda, row0, M, ta, !ta || row0 + blockM <= M, .tile = wave * partA, .tiles = partA };
	Side b = { B + p->strideB * gz, Bs, p->ldb, col0, N, !tb, tb || col0 + blockN <= N };
	if (quantized)
		b.scales = quantized->scales, b.biases = quantized->biases, b.bits = quantized->bits, b.group = quantized->group, b.bf16 = bf16;
	b.tile = wave * partB, b.tiles = partB;
	float8 sum[8][8];

	UNROLL
	for (int i = 0; i < rows; i++)
		UNROLL
		for (int j = 0; j < cols; j++)
			sum[i][j] = 0;
	// Nothing past an end, by far the most of a large product: a loop without a look at them
	if (a.inside && b.inside && K % kDepth == 0) {
		Side fa = a, fb = b;
		fa.inside = fb.inside = 1;
		steps(sum, &fa, &fb, K, lane, wr, wc, rows, cols, bf16, 1);
	} else {
		steps(sum, &a, &b, K, lane, wr, wc, rows, cols, bf16, 0);
	}
	D += p->strideD * gz;
	if (q)
		C += q->strideC * gz;
	UNROLL
	for (int i = 0; i < rows; i++)
		UNROLL
		for (int j = 0; j < cols; j++)
			UNROLL
			for (int e = 0; e < 8; e++) {
				const uint r = row0 + wr + 16 * i + (lane / 16u) * 8u + e, c = col0 + wc + 16 * j + lane % 16u;

				if (r >= M || c >= N)
					continue;
				float s = sum[i][j][e];
				if (q)
					s = s * q->alpha + widen(C[(long)r * q->ldc + (long)c * q->fdc], bf16) * q->beta;
				if (partial)
					((GLOBAL float *)D)[(ulong_t)r * p->ldd + c] = s;
				else
					D[(ulong_t)r * p->ldd + c] = narrow(s, bf16);
			}
}

// ---- 32-bit floats
//
// The card has no matrix unit for them: plain FMAs, two an instruction where the registers allow. MLX's own kernel spends a shuffle through
// the LDS on every four of them and waits for each. Here a wave computes 16 rows of D, each lane 2 columns: A's values are in scalar
// registers, which every lane multiplies with, B's in the lane's own. The four waves of a group fetch a quarter each of its part of B and
// share it in LDS, a row a depth: read by each for itself, columns a power of two apart threw each other out of the CU's cache.
// RX 9070 XT, TFLOP/s before and after (2026-12-27), 2048^3: nn 13 -> 28, nt 16 -> 29, tn 14 -> 30, tt 17 -> 30; 4096^3: nn 16 -> 30,
// nt 12 -> 25, tn 14 -> 29, tt 14 -> 23. The FMAs alone, nothing loaded: 30.
enum { kRows32 = 16, kCols32 = 2, kDepth32 = 32 };
#define CONSTANT __attribute__((address_space(4)))
typedef float float2 __attribute__((ext_vector_type(2)));
typedef float float4 __attribute__((ext_vector_type(4)));
typedef float float16 __attribute__((ext_vector_type(16)));
typedef struct { float2 v; } __attribute__((packed, aligned(4))) any2;
typedef struct { float4 v; } __attribute__((packed, aligned(4))) any4;
typedef struct { float16 v; } __attribute__((packed, aligned(4))) any16;

typedef struct {
	CONSTANT const float *a;        // A at the wave's first row, B at its first column
	GLOBAL const float *b;
	uint lda, ldb, rowsLeft, colsLeft, lane;   // (left: to the matrix's end)
	int ta, tb, whole;              // whole: a matrix at least a tile large where a load takes several rows or columns at once
} Wave32;

// B's values for the lane's columns at depths k .. + count - 1
INLINE void columns32(float y[][kCols32], const Wave32 *w, uint k, int count)
{
	UNROLL
	for (int d = 0; d < count; d++) {
		if (!w->tb && w->whole) {
			const float2 r = ((GLOBAL const any2 *)((GLOBAL const char *)(w->b + (ulong_t)(k + d) * w->ldb) + (ulong_t)(w->lane * kCols32 * 4)))->v;
			y[d][0] = r[0], y[d][1] = r[1];
			continue;
		}
		UNROLL
		for (int j = 0; j < kCols32; j++) {
			const ulong_t c = least(w->lane * kCols32 + j, w->colsLeft - 1), at = k + d;
			y[d][j] = w->tb ? w->b[c * w->ldb + at] : w->b[at * w->ldb + c];
		}
	}
}

INLINE float16 line16(CONSTANT const float *at) { return ((CONSTANT const any16 *)at)->v; }

// The products at depths k .. + count - 1 (a multiple of 16, or 1) added. A's cache lines are read whole and once, four of them in 64
// scalar registers: 16 depths of 4 rows, or where A is transposed 16 rows at 4 depths, the next one read as one is used up. (HERE: the
// compiler puts a load right before its use, and the wave waits for each)
#define HERE() __builtin_amdgcn_sched_barrier(0)
INLINE void products32(float sum[kRows32][kCols32], const Wave32 *w, const float y[][kCols32], uint k, int count)
{
	const uint lda = w->lda;

	if (w->ta && w->whole) {
		CONSTANT const float *line = w->a + (ulong_t)k * lda;
		float16 x[4];

		UNROLL
		for (int d = 0; d < 4 && d < count; d++, line += lda)
			x[d] = line16(line);
		HERE();
		UNROLL
		for (int d = 0; d < count; d++) {
			const float16 now = x[d % 4];

			UNROLL
			for (int j = 0; j < kCols32; j++)
				UNROLL
				for (int i = 0; i < kRows32; i++)
					sum[i][j] = __builtin_fmaf(now[i], y[d][j], sum[i][j]);
			HERE();
			if (d + 4 < count) {
				x[d % 4] = line16(line);
				line += lda;
			}
		}
		return;
	}
	if (count == 1 || w->ta) {   // (in the lanes' registers: 16 addresses are too many scalars)
		UNROLL
		for (int e = 0; e < count * kRows32; e++) {
			const int d = e / kRows32, i = e % kRows32;
			const ulong_t r = least(i, w->rowsLeft - 1);
			const float x = ((GLOBAL const float *)w->a)[w->ta ? (ulong_t)(k + d) * lda + r : r * lda + k];

			UNROLL
			for (int j = 0; j < kCols32; j++)
				sum[i][j] = __builtin_fmaf(x, y[d][j], sum[i][j]);
		}
		return;
	}
	UNROLL
	for (int d0 = 0; d0 < count; d0 += 16) {
		CONSTANT const float *line = w->a + k + d0;

		UNROLL
		for (int g = 0; g < kRows32; g += 4) {
			float16 x[4];

			UNROLL
			for (int i = 0; i < 4; i++) {
				x[i] = line16(line);
				if (g + i + 1 < w->rowsLeft)   // (one row after the other: an address each would take 32 scalars; past the end the last again)
					line += lda;
			}
			HERE();
			UNROLL
			for (int d = 0; d < 16; d++)
				UNROLL
				for (int j = 0; j < kCols32; j++)
					UNROLL
					for (int i = 0; i < 4; i++)
						sum[g + i][j] = __builtin_fmaf(x[i][d], y[d0 + d][j], sum[g + i][j]);
			HERE();
		}
	}
}

// The wave's quarter of the group's part of B at kDepth32 depths from k on, fetched into `to` or put from there into `slice`, which has a
// row for each depth. Two lanes fetch a column where B is transposed (its depths together), else they fetch its rows
INLINE void quarter32(float4 *to, LDS float *slice, const Wave32 *w, GLOBAL const float *b, uint colsLeft, uint k, uint wave, int cols)
{
	const uint lane = w->lane, across = cols / 4;   // lanes to a row of B

	UNROLL
	for (int e = 0; e < cols / 16; e++) {
		const uint c = w->tb ? wave * (cols / 4) + e / 4 * 16 + lane % 16u : lane % across * 4;
		const uint d = w->tb ? lane / 16u * 16 + e % 4 * 4 : wave * 8 + e * (32 / across) + lane / across;

		if (!slice)
			to[e] = ((GLOBAL const any4 *)((GLOBAL const char *)(w->tb ? b + k : b + (ulong_t)k * w->ldb) +
			                               (w->tb ? (ulong_t)least(c, colsLeft - 1) * w->ldb + d : (ulong_t)d * w->ldb + c) * 4))->v;
		else if (!w->tb)
			*(LDS float4 *)&slice[d * cols + c] = to[e];
		else
			UNROLL
			for (int n = 0; n < 4; n++)
				slice[(d + n) * cols + c] = to[e][n];
	}
}

// Whole steps from the step `first` on and around, then what is left of K. (Every group at the same depth at once: with B's columns, or A's
// rows, 16 KiB apart that is one memory channel at a time, nt 4096^3 13 instead of 25 TFLOP/s)
INLINE void sums32(float sum[kRows32][kCols32], const Wave32 *w, GLOBAL const float *from, LDS float *slice, uint colsLeft, uint wave, uint wc, uint K, uint first, int cols)
{
	float v[kDepth32][kCols32];
	float4 mine[8];
	uint k = 0;

	if (w->whole && K >= kDepth32) {
		const uint end = K / kDepth32 * kDepth32;
		uint at = first * kDepth32 % end;   // the depth of the step under way; past the end from 0 on

		quarter32(mine, 0, w, from, colsLeft, at, wave, cols);
		for (; k < end; k += kDepth32) {
			const uint now = at;

			at = at + kDepth32 < end ? at + kDepth32 : 0;
			BARRIER();
			quarter32(mine, slice, w, 0, 0, 0, wave, cols);
			BARRIER();
			if (k + kDepth32 < end)
				quarter32(mine, 0, w, from, colsLeft, at, wave, cols);
			UNROLL
			for (int d = 0; d < kDepth32; d++) {
				const float2 r = *(LDS const float2 *)&slice[d * cols + wc + w->lane * kCols32];
				v[d][0] = r[0], v[d][1] = r[1];
			}
			HERE();
			products32(sum, w, v, now, kDepth32);
		}
	}
	for (; k + 16 <= K; k += 16) {
		columns32(v, w, k, 16);
		HERE();
		products32(sum, w, v, k, 16);
	}
	for (; k < K; k++) {
		columns32(v, w, k, 1);
		products32(sum, w, v, k, 1);
	}
}

// D = A x B (+ C): the group's part, waveRows x waveCols waves of kRows32 rows and 32 * kCols32 columns, made of MLX's blocks as in gemm()
INLINE void gemm32(GLOBAL const float *A, GLOBAL const float *B, GLOBAL const float *C, GLOBAL float *D, const Params *p, GLOBAL const AddParams *q,
                   uint gx, uint gy, uint gz, uint lane, uint wave, LDS float *slice, int ta, int tb, int waveRows, int waveCols, int BM, int BN)
{
	const uint rows = kRows32, blockM = rows * waveRows, wide = 32 * kCols32, cols = wide * waveCols;
	const uint M = p->M, N = p->N;
	uint x, y;

	if (!groupAt(p, gx, gy, blockM / BM, cols / BN, &x, &y))
		return;
	wave = __builtin_amdgcn_readfirstlane(wave);   // (the same in all its lanes, which the compiler does not know: a scalar)

	// A tile across an end is moved back to end there, and stores what is its own. A matrix of less than a tile: value by value. (A wave with
	// nothing of D to compute still has its quarter of B to fetch: it computes something, and stores nothing)
	const uint group0 = x * BN, row0 = y * BM + wave / waveCols * rows, left = !tb && N >= cols ? least(group0, N - cols) : group0;
	const uint wc = wave % waveCols * wide, row = M >= rows ? least(row0, M - rows) : 0, col = left + wc < N ? left + wc : 0;
	GLOBAL const float *const b = B + p->strideB * gz;
	const int whole = (!ta || M >= rows) && (tb || N >= cols);
	Wave32 w = { (CONSTANT const float *)(A + p->strideA * gz) + (ta ? (ulong_t)row : (ulong_t)row * p->lda), b + (tb ? (ulong_t)col * p->ldb : (ulong_t)col),
		         p->lda, p->ldb, M - row, N - col, lane, ta, tb, 1 };
	GLOBAL const float *const from = b + (tb ? (ulong_t)left * p->ldb : (ulong_t)left);
	float sum[kRows32][kCols32];

	UNROLL
	for (int i = 0; i < kRows32; i++)
		UNROLL
		for (int j = 0; j < kCols32; j++)
			sum[i][j] = 0;
	if (whole) {   // (two copies of the walk, each with w.whole a constant)
		sums32(sum, &w, from, slice, N - left, wave, wc, p->K, (x + y) % 32, cols);
	} else {
		w.whole = 0;
		sums32(sum, &w, from, slice, N - left, wave, wc, p->K, (x + y) % 32, cols);
	}
	D += p->strideD * gz;
	if (q)
		C += q->strideC * gz;
	UNROLL
	for (int i = 0; i < kRows32; i++)
		UNROLL
		for (int j = 0; j < kCols32; j++) {
			const uint r = row + i, c = col + lane * kCols32 + j;

			if (r >= row0 && r < M && c >= group0 && c >= left + wc && c < N)
				D[(ulong_t)r * p->ldd + c] = q ? sum[i][j] * q->alpha + C[(long)r * q->ldc + (long)c * q->fdc] * q->beta : sum[i][j];
		}
}

// Whole kernels for air2amdgpu.cpp: ta, tb, bf16 constants, q null without a C. MLX's blocks of 64x64, and of 32x32 (32 rows at most) by
// groups of four waves.
#ifndef ENTRY   // (a prototype's kernels include this file)
#define ENTRY __attribute__((always_inline)) void
#endif
static __attribute__((address_space(3), loader_uninitialized, aligned(16))) short gA64[128 * kPitch], gB64[128 * kPitch], gA32[32 * kPitch], gB32[256 * kPitch];

ENTRY rdna4_gemm16_64(GLOBAL const short *A, GLOBAL const short *B, GLOBAL const short *C, GLOBAL short *D, GLOBAL const Params *p, GLOBAL const AddParams *q,
                      uint gx, uint gy, uint gz, uint lane, uint wave, int ta, int tb, int bf16)
{
	const Params own = *p;
	gemm(A, B, C, D, &own, q, 0, 0, gx, gy, gz, lane, wave, gA64, gB64, ta, tb, bf16, 4, 4, 2, 2, 64, 64);
}

ENTRY rdna4_gemm16_32(GLOBAL const short *A, GLOBAL const short *B, GLOBAL const short *C, GLOBAL short *D, GLOBAL const Params *p, GLOBAL const AddParams *q,
                      uint gx, uint gy, uint gz, uint lane, uint wave, int ta, int tb, int bf16)
{
	const Params own = *p;
	gemm(A, B, C, D, &own, q, 0, 0, gx, gy, gz, lane, wave, gA32, gB32, ta, tb, bf16, 2, 4, 1, 4, 32, 32);
}

// MLX's affine_qmm_t_*: y = x W^T, W quantized (a row a line). Blocks of 128x128 where x has the rows for them, else of 32x256.
// part: 0, or that many depths a group in z (affine_qmm_t_splitk_*), whose sums, 32-bit floats `stride` apart, another kernel adds up.
static __attribute__((address_space(3), loader_uninitialized, aligned(16))) short gQ[(32 + 256) * kPitch];   // (either shape's)

ENTRY rdna4_qmm(GLOBAL const short *w, GLOBAL const short *scales, GLOBAL const short *biases, GLOBAL const short *x, GLOBAL short *y, int K, int N, int M,
                int part, int stride, uint gx, uint gy, uint gz, uint lane, uint wave, int split, int group, int bits, int bf16)
{
	const int from = split ? (int)gz * part : 0, depth = split ? part : K;
	const Params p = { M, N, depth, K, K, N, (N + 31) / 32, (M + 31) / 32 };
	const Side quantized = { .scales = scales + from / group, .biases = biases + from / group, .bits = bits, .group = group };

	__builtin_assume(depth % kDepth == 0);   // (whole groups)
	x += from, w += from / (16 / bits), y += split ? 2 * (ulong_t)gz * stride : 0;
	if (M > 64)
		gemm(x, w, 0, y, &p, 0, &quantized, split, gx, gy, 0, lane, wave, gQ, gQ + 128 * kPitch, 0, 1, bf16, 4, 4, 2, 2, 32, 32);
	else
		gemm(x, w, 0, y, &p, 0, &quantized, split, gx, gy, 0, lane, wave, gQ, gQ + 32 * kPitch, 0, 1, bf16, 2, 4, 1, 4, 32, 32);
}

static __attribute__((address_space(3), loader_uninitialized, aligned(16))) float gF64[64 * kDepth32], gF32[128 * kDepth32];

ENTRY rdna4_gemm32_64(GLOBAL const float *A, GLOBAL const float *B, GLOBAL const float *C, GLOBAL float *D, GLOBAL const Params *p, GLOBAL const AddParams *q,
                      uint gx, uint gy, uint gz, uint lane, uint wave, int ta, int tb)
{
	const Params own = *p;
	gemm32(A, B, C, D, &own, q, gx, gy, gz, lane, wave, gF64, ta, tb, 4, 1, 64, 64);
}

ENTRY rdna4_gemm32_32(GLOBAL const float *A, GLOBAL const float *B, GLOBAL const float *C, GLOBAL float *D, GLOBAL const Params *p, GLOBAL const AddParams *q,
                      uint gx, uint gy, uint gz, uint lane, uint wave, int ta, int tb)
{
	const Params own = *p;
	gemm32(A, B, C, D, &own, q, gx, gy, gz, lane, wave, gF32, ta, tb, 2, 2, 32, 32);
}
