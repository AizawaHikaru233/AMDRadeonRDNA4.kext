// mlx-quantized: MLX's products with quantized matrices (x W^T, what a quantized language model is made of) against the plain product with
// the same matrix dequantized, on the CPU in float32: the largest difference, in units of what 16-bit sums may be off by. "0 wrong".
//
//   clang++ -std=c++20 -arch x86_64 -mmacosx-version-min=26.0 -I<mlx> -L<mlx>/build-x64 -lmlx test/mlx-quantized.cpp -o mlx-quantized
#include "mlx/mlx.h"

#include <cmath>
#include <cstdio>
#include <vector>

namespace mx = mlx::core;

static mx::array noise(int rows, int cols, double step, mx::Dtype t)
{
	auto a = mx::astype(mx::reshape(mx::sin(mx::arange(1.0, 1.0 + step * (double)rows * cols - step / 2, step, mx::float32)), { rows, cols }), t);
	mx::eval(a);
	return a;
}

static std::vector<float> values(const mx::array &a)
{
	auto f = mx::contiguous(mx::astype(a, mx::float32));
	mx::eval(f);
	return std::vector<float>(f.data<float>(), f.data<float>() + f.size());
}

int main()
{
	static const int sizes[][3] = { { 1, 64, 128 }, { 2, 512, 256 }, { 31, 100, 128 }, { 32, 33, 640 }, { 33, 257, 384 }, { 64, 300, 128 },
		                            { 65, 31, 256 }, { 128, 128, 1024 }, { 129, 385, 256 }, { 200, 1000, 512 }, { 512, 512, 512 } };   // M, N, K
	int wrong = 0, runs = 0;

	for (auto t : { mx::float16, mx::bfloat16 })
		for (int bits : { 4, 8 })
			for (int group : { 32, 64, 128 })
				for (const auto &s : sizes) {
					const int M = s[0], N = s[1], K = s[2];
					auto x = noise(M, K, 0.7, t), w = noise(N, K, 1.3, t);
					auto q = mx::quantize(w, group, bits);
					mx::eval(q);
					auto y = values(mx::quantized_matmul(x, q[0], q[1], q[2], true, group, bits));
					auto full = values(mx::dequantize(q[0], q[1], q[2], group, bits)), xs = values(x);
					double worst = 0;
					for (int r = 0; r < M; r++)
						for (int c = 0; c < N; c++) {
							double sum = 0, size = 0;
							for (int k = 0; k < K; k++)
								sum += (double)xs[r * K + k] * full[c * K + k], size += std::fabs((double)xs[r * K + k] * full[c * K + k]);
							// (the result's rounding, and each of W's values' own when it was unpacked in 16 bits)
							const double unit = (t == mx::float16 ? 1.0 / 2048 : 1.0 / 256) * (std::fabs(sum) + 4 * size / std::sqrt((double)K)) + 1e-6;
							worst = std::fmax(worst, std::fabs(y[r * N + c] - sum) / unit);
						}
					runs++;
					if (!(worst <= 1.5))
						printf("%s, %d bits, groups of %d, %d x %d x %d: off by %.2f\n", t == mx::float16 ? "float16" : "bfloat16", bits, group, M, N, K, worst), wrong++;
				}
	printf("mlx-quantized: %d wrong of %d\n", wrong, runs);
	return wrong != 0;
}
