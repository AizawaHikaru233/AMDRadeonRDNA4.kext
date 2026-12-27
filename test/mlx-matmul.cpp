// MLX's product of two n x n matrices in TFLOP/s, the median of 7 after 3 to warm up: plain (nn), the second transposed (nt), the first
// (tn), both (tt), in float32 and float16. Built as test/mlx-ops.cpp is.
//   mlx-matmul 1024 2048 4096
#include "mlx/mlx.h"
#include <chrono>
#include <cstdio>
#include <algorithm>
#include <vector>
namespace mx = mlx::core;
int main(int argc, char **argv) {
	for (int k = 1; k < argc; k++) {
		const int n = atoi(argv[k]);
		for (auto t : { mx::float32, mx::float16 }) {
			auto m = mx::astype(mx::sin(mx::arange((double)n * n, mx::float32)), t);
			auto a = mx::copy(mx::reshape(m, { n, n })), b = mx::copy(mx::cos(a));
			mx::eval(a, b);
			printf("%d %s:", n, t == mx::float32 ? "f32" : "f16");
			for (int same = 0; same < 4; same++) {
				double s[7];
				for (int r = -3; r < 7; r++) {
					auto t0 = std::chrono::steady_clock::now();
					auto c = mx::matmul(same & 2 ? mx::transpose(a) : a, same & 1 ? mx::transpose(b) : b);
					mx::eval(c);
					if (r >= 0) s[r] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
				}
				std::sort(s, s + 7);
				printf("  %s %5.1f", same == 0 ? "nn" : same == 1 ? "nt" : same == 2 ? "tn" : "tt", 2.0 * n * n * n / s[3] / 1e12);
			}
			printf("\n");
		}
	}
}
