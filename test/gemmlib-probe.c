// gemmlib-probe <k.hsaco> [quick | h | b | f]: gemmlib.c's kernels (gemmlib-kernels.c) as MLX calls them: products of small whole numbers checked
// exactly at many sizes and strides, nothing written past a row's end; then their speed with others (not with `quick`; a letter: that
// type's alone). Exit 1 when one is wrong.
//
//   clang -arch x86_64 -mmacosx-version-min=13.0 -O2 -mf16c -Isrc/kext/include -Isrc/gpubundle/include test/gemmlib-probe.c src/gpubundle/lib/librdna4.c
//         -framework IOKit -framework CoreFoundation -o gemmlib-probe
#include "librdna4.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef struct { int M, N, K, lda, ldb, ldd, tilesN, tilesM; long strideA, strideB, strideD; int swizzleLog, kIterations, batchNdim; } Params;
typedef struct { int ldc, fdc; long strideC; float alpha, beta; } AddParams;
static rdna4_t g; static void *elf; static size_t elfn; static int bad, checks;
// type: 'h' half, 'b' bfloat, 'f' float; a value's bits
static uint32_t enc(float f, int bf) { if (bf == 'f') { uint32_t u; memcpy(&u, &f, 4); return u; } if (bf == 'b') { uint32_t u; memcpy(&u, &f, 4); return u >> 16; } _Float16 h = f; uint16_t r; memcpy(&r, &h, 2); return r; }
static float dec(uint32_t v, int bf) { if (bf != 'h') { uint32_t u = bf == 'f' ? v : v << 16; float f; memcpy(&f, &u, 4); return f; } _Float16 h; memcpy(&h, &v, 2); return h; }
static void put(void *to, size_t i, uint32_t v, int size) { memcpy((char *)to + i * size, &v, size); }
static uint32_t at(const void *from, size_t i, int size) { uint32_t v = 0; memcpy(&v, (const char *)from + i * size, size); return v; }
static int cmp(const void *a, const void *b) { uint64_t x = *(uint64_t *)a, y = *(uint64_t *)b; return x < y ? -1 : x > y; }
static double run(const char *name, int M, int N, int K, int padA, int padB, int padD, int check, int rounds) {
	const int ta = name[4] == 't', tb = name[5] == 't', bf = name[7], size1 = bf == 'f' ? 4 : 2, add = strstr(name, "add") != 0, bm = name[1] == '6' ? 64 : 32;
	static rdna4_program_t p; static const char *loaded; kern_return_t kr = 0;
	if (loaded != name) {   // (once a kernel)
		if (loaded) rdna4_unload(&g, &p);
		kr = rdna4_load(&g, elf, elfn, name, &p), loaded = kr ? 0 : name;
	}
	if (kr) { printf("%s: load %s\n", name, rdna4_error(kr)); bad++; return 0; }
	const int lda = (ta ? M : K) + padA, ldb = (tb ? K : N) + padB, ldd = N + padD; const size_t na = (size_t)lda * (ta ? K : M), nb = (size_t)ldb * (tb ? N : K), nd = (size_t)ldd * M;
	char *a = malloc(na * size1), *b = malloc(nb * size1), *d = malloc(nd * size1), *c = malloc(nd * size1); int8_t *ia = malloc(na), *ib = malloc(nb), *ic = malloc(nd);
	for (size_t i = 0; i < na; i++) ia[i] = arc4random_uniform(3) - 1, put(a, i, enc(check ? ia[i] : (float)rand() / (float)RAND_MAX - 0.5f, bf), size1); for (size_t i = 0; i < nb; i++) ib[i] = arc4random_uniform(3) - 1, put(b, i, enc(check ? ib[i] : (float)rand() / (float)RAND_MAX - 0.5f, bf), size1);
	for (size_t i = 0; i < nd; i++) ic[i] = arc4random_uniform(5), put(c, i, enc(ic[i], bf), size1), put(d, i, 0x1234, size1);
	rdna4_buffer_t A, B, C, D, P; if (rdna4_alloc(&g, na * size1, &A) || rdna4_alloc(&g, nb * size1, &B) || rdna4_alloc(&g, nd * size1, &C) || rdna4_alloc(&g, nd * size1, &D) || rdna4_alloc(&g, 4096, &P)) { printf("alloc\n"); exit(1); }
	rdna4_write(&g, &A, 0, a, na * size1); rdna4_write(&g, &B, 0, b, nb * size1); rdna4_write(&g, &C, 0, c, nd * size1); rdna4_write(&g, &D, 0, d, nd * size1);
	struct { Params p; AddParams q; } ps = { { M, N, K, lda, ldb, ldd, (N + bm - 1) / bm, (M + bm - 1) / bm, 0, 0, 0, 0, K / 16, 1 }, { ldd, 1, 0, 2, 3 } }; rdna4_write(&g, &P, 0, &ps, sizeof ps);
	uint64_t args[6] = { A.gpu, B.gpu, C.gpu, D.gpu, P.gpu, P.gpu + offsetof(__typeof__(ps), q) }, us, t[200]; uint32_t groups[3] = { ps.p.tilesN, ps.p.tilesM, 1 }, size[3] = { 128, 1, 1 };
	for (int r = 0; r < rounds; r++) { kr = rdna4_dispatch(&g, &p, groups, size, args, sizeof args, 4000, &us); t[r] = us; if (kr) { printf("%s %dx%dx%d: %s\n", name, M, N, K, rdna4_error(kr)); bad++; break; } }
	if (check && !kr) { rdna4_read(&g, &D, 0, d, nd * size1); int wrong = 0, wr = 0, wc = 0; float got = 0, want = 0; checks++;
		for (int r = 0; r < M; r++) for (int x = 0; x < ldd; x++) { uint32_t v = at(d, (size_t)r * ldd + x, size1); if (x >= N) { if (r + 1 < M || 1) { if (v != 0x1234 && !wrong++) wr = r, wc = x, got = dec(v, bf), want = -999; } continue; }
			int s = 0; for (int k = 0; k < K; k++) s += ia[ta ? (size_t)k * lda + r : (size_t)r * lda + k] * ib[tb ? (size_t)x * ldb + k : (size_t)k * ldb + x]; float w = add ? 2 * s + 3 * ic[(size_t)r * ldd + x] : s; if (dec(v, bf) != dec(enc(w, bf), bf) && !wrong++) wr = r, wc = x, got = dec(v, bf), want = w; }
		if (wrong) printf("WRONG %s %dx%dx%d pads %d %d %d: %d of %d, first D[%d][%d] = %g not %g\n", name, M, N, K, padA, padB, padD, wrong, M * N, wr, wc, got, want), bad++; }
	rdna4_free(&g, &A); rdna4_free(&g, &B); rdna4_free(&g, &C); rdna4_free(&g, &D); rdna4_free(&g, &P); free(a); free(b); free(c); free(d); free(ia); free(ib); free(ic); qsort(t, rounds, 8, cmp); return 2.0 * M * N * (double)K / t[rounds / 2] / 1e6; }
int main(int c, char **v) {
	FILE *f = fopen(v[1], "rb"); fseek(f, 0, SEEK_END); elfn = ftell(f); rewind(f); elf = malloc(elfn); fread(elf, 1, elfn, f); fclose(f); kern_return_t kr = rdna4_open(&g); if (kr) { printf("open %s\n", rdna4_error(kr)); return 1; }
	static const char *const names[] = { "g64_nn_h", "g64_nt_h", "g64_tn_h", "g64_tt_h", "g64_nn_b", "g64_nt_b", "g64_nt_h_add", "g32_nn_h", "g32_nt_h", "g32_nt_b",
		"g64_nn_f", "g64_nt_f", "g64_tn_f", "g64_tt_f", "g64_nn_f_add", "g64_tt_f_add", "g32_nn_f", "g32_nt_f", "g32_tn_f", "g32_tt_f" };
	enum { kNames = sizeof names / sizeof names[0], kSizes = 16 };
	static const int sizes[][3] = { { 128, 128, 128 }, { 64, 64, 16 }, { 64, 192, 48 }, { 256, 128, 64 }, { 100, 77, 33 }, { 1, 300, 129 }, { 129, 1, 7 }, { 200, 200, 200 }, { 31, 260, 96 }, { 130, 250, 31 },
		{ 32, 64, 32 }, { 33, 65, 47 }, { 31, 63, 65 }, { 127, 129, 95 }, { 161, 193, 16 }, { 7, 5, 200 } };
	for (int i = 0; i < kNames; i++) for (int s = 0; s < kSizes; s++) { int M = sizes[s][0]; if (names[i][1] == '3' && M > 32) M = 1 + M % 32; run(names[i], M, sizes[s][1], sizes[s][2], 0, 0, 0, 1, 1); run(names[i], M, sizes[s][1], sizes[s][2], 3, 5, 1, 1, 1); }
	printf("%d of %d products wrong\n", bad, checks); if (bad) return 1;
	if (c > 2 && !strcmp(v[2], "quick")) return 0;
	static const int speed[] = { 512, 1024, 2048, 3072, 4000, 4096 };
	for (int i = 0; i < kNames; i++) { if (names[i][1] == '3' || strstr(names[i], "add") || (c > 2 && names[i][7] != v[2][0])) continue; printf("%-9s", names[i]); for (int s = 0; s < 6; s++) printf("  %d: %6.1f", speed[s], run(names[i], speed[s], speed[s], speed[s], 0, 0, 0, 0, 40)); printf("  TFLOP/s\n"); }
	for (int i = 0; i < kNames; i++) if (names[i][1] == '3' && (c < 3 || names[i][7] == v[2][0])) printf("%-9s 32 x 4096 x 4096: %6.1f TFLOP/s\n", names[i], run(names[i], 32, 4096, 4096, 0, 0, 0, 0, 60));
	return 0; }
