// mlx-chain: products whose A the kernel before has just written, in buffers MLX hands out again and again within one eval: a cache that
// is not invalidated between two kernels gives old values. A <- (A x W) mod m, 24 times, in small whole numbers
// (exact in float16 too), against the CPU. "0 wrong".
//
//   clang++ -std=c++20 -arch x86_64 -mmacosx-version-min=26.0 -I<mlx> -L<mlx>/build-x64 -lmlx test/mlx-chain.cpp -o mlx-chain
#include "mlx/mlx.h"

#include <cstdio>
#include <vector>

namespace mx = mlx::core;

// (one value; not mx::array(v), whose constructor differs between MLX's versions)
static mx::array value(double v) { return mx::arange(v, v + 0.5, 1.0, mx::float32); }

int main()
{
	int wrong = 0, runs = 0;

	for (auto t : { mx::float32, mx::float16 })
		for (int n : { 64, 200, 256, 512 })
			for (int turned = 0; turned < 4; turned++, runs++) {
				const int steps = 24, m = t == mx::float32 ? 7 : 3, mw = t == mx::float32 ? 5 : 2;
				std::vector<int> a(n * n), w(n * n), next(n * n);
				auto grid = [&](double step, float mod) { return mx::remainder(mx::floor(mx::reshape(mx::arange(0.0, (double)n * n, 1.0, mx::float32), { n, n }) * value(step)), value(mod)); };
				auto x = grid(0.37, m), y = grid(0.21, mw);
				mx::eval(x, y);
				for (int i = 0; i < n * n; i++)
					a[i] = (int)x.data<float>()[i], w[i] = (int)y.data<float>()[i];
				auto g = mx::astype(x, t), v = mx::astype(y, t);
				for (int s = 0; s < steps; s++) {
					auto p = mx::matmul(turned & 1 ? mx::transpose(g) : g, turned & 2 ? mx::transpose(v) : v);
					g = mx::astype(mx::remainder(mx::astype(p, mx::float32), value(m)), t);
					for (int i = 0; i < n; i++) {
						std::vector<int> row(n);
						for (int k = 0; k < n; k++)
							for (int j = 0, f = turned & 1 ? a[k * n + i] : a[i * n + k]; j < n; j++)
								row[j] += f * (turned & 2 ? w[j * n + k] : w[k * n + j]);
						for (int j = 0; j < n; j++)
							next[i * n + j] = row[j] % m;
					}
					a.swap(next);
				}
				auto r = mx::astype(g, mx::float32);
				mx::eval(r);
				int bad = 0;
				for (int i = 0; i < n * n; i++)
					bad += (int)r.data<float>()[i] != a[i];
				if (bad)
					printf("%s %d, transposed %d: %d of %d values wrong\n", t == mx::float32 ? "float32" : "float16", n, turned, bad, n * n), wrong++;
			}
	printf("mlx-chain: %d wrong of %d\n", wrong, runs);
	return wrong != 0;
}
