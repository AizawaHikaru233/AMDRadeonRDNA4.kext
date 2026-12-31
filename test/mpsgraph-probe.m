// MPSGraph's sorts, vector products and attention against the CPU. On an AMD card Metal Performance Shaders builds these from kernels of
// their own kind: a sort's prefix sum links functions that call each other, and the other two count on SIMD groups of 64 lanes.
//   clang -arch x86_64 -arch arm64 -mmacosx-version-min=15.0 -fobjc-arc -Wall -framework Metal -framework Foundation \
//         -framework MetalPerformanceShadersGraph test/mpsgraph-probe.m -o mpsgraph-probe
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

static uint32_t seed = 1;
static float rnd(void) { seed = seed * 1664525u + 1013904223u; return (seed >> 8) / 8388608.f - 1; }   // -1 .. 1

static id<MTLDevice> device;
static id<MTLCommandQueue> queue;
static int bad, cases;

static MPSGraphTensorData *floats(const float *p, NSArray<NSNumber *> *shape, size_t n)
{
	return [[MPSGraphTensorData alloc] initWithDevice:[MPSGraphDevice deviceWithMTLDevice:device] data:[NSData dataWithBytes:p length:4 * n]
	                                            shape:shape dataType:MPSDataTypeFloat32];
}

static void check(NSString *what, MPSGraph *g, NSDictionary *feeds, MPSGraphTensor *out, const float *want, size_t n, float tolerance)
{
	float *got = calloc(n, 4);
	[[g runWithMTLCommandQueue:queue feeds:feeds targetTensors:@[ out ] targetOperations:nil][out].mpsndarray readBytes:got strideBytes:nil];
	size_t off = 0;
	for (size_t i = 0; i < n; i++)
		off += !(fabsf(got[i] - want[i]) <= tolerance);
	cases++, bad += off != 0;
	if (off)
		printf("  WRONG %s: %zu of %zu values\n", what.UTF8String, off, n);
	free(got);
}

static int less(const void *a, const void *b) { const float x = *(const float *)a, y = *(const float *)b; return (x > y) - (x < y); }

static void sorts(int n)
{
	MPSGraph *g = [MPSGraph new];
	NSArray *shape = @[ @(n) ];
	float *v = malloc(4 * n);
	for (int i = 0; i < n; i++)
		v[i] = rnd();
	MPSGraphTensor *x = [g placeholderWithShape:shape dataType:MPSDataTypeFloat32 name:nil];
	NSDictionary *feeds = @{x : floats(v, shape, n)};
	qsort(v, n, 4, less);
	check([NSString stringWithFormat:@"sort of %d", n], g, feeds, [g sortWithTensor:x axis:0 name:nil], v, n, 0);
	free(v);
}

static void vectorProduct(int k, int n)   // 1 x k by k x n, the matrix as it is or handed over transposed
{
	for (int transposed = 0; transposed < 2; transposed++) {
		MPSGraph *g = [MPSGraph new];
		float *a = malloc(4 * k), *b = malloc(4 * k * n), *want = calloc(n, 4);
		for (int i = 0; i < k; i++)
			a[i] = rnd();
		for (int i = 0; i < k * n; i++)
			b[i] = rnd();
		for (int j = 0; j < n; j++)
			for (int i = 0; i < k; i++)
				want[j] += a[i] * (transposed ? b[j * k + i] : b[i * n + j]);
		NSArray *shape = transposed ? @[ @(n), @(k) ] : @[ @(k), @(n) ];
		MPSGraphTensor *x = [g placeholderWithShape:@[ @1, @(k) ] dataType:MPSDataTypeFloat32 name:nil];
		MPSGraphTensor *y = [g placeholderWithShape:shape dataType:MPSDataTypeFloat32 name:nil];
		MPSGraphTensor *m = transposed ? [g transposeTensor:y dimension:0 withDimension:1 name:nil] : y;
		check([NSString stringWithFormat:@"1x%d by %dx%d%s", k, k, n, transposed ? " transposed" : ""], g,
		      @{x : floats(a, @[ @1, @(k) ], k), y : floats(b, shape, k * n)},
		      [g matrixMultiplicationWithPrimaryTensor:x secondaryTensor:m name:nil], want, n, 1e-3f);
		free(a), free(b), free(want);
	}
}

static void attention(int queries, int keys, int wide) API_AVAILABLE(macos(15.0))
{
	MPSGraph *g = [MPSGraph new];
	float *q = malloc(4 * queries * wide), *k = malloc(4 * keys * wide), *v = malloc(4 * keys * wide), *want = calloc(queries * wide, 4);
	for (int i = 0; i < queries * wide; i++)
		q[i] = rnd();
	for (int i = 0; i < keys * wide; i++)
		k[i] = rnd(), v[i] = rnd();
	const float scale = 1 / sqrtf(wide);
	for (int i = 0; i < queries; i++) {
		double sum = 0;
		double *w = calloc(keys, sizeof *w);
		for (int j = 0; j < keys; j++) {
			for (int c = 0; c < wide; c++)
				w[j] += q[i * wide + c] * k[j * wide + c];
			sum += w[j] = exp(w[j] * scale);
		}
		for (int j = 0; j < keys; j++)
			for (int c = 0; c < wide; c++)
				want[i * wide + c] += w[j] / sum * v[j * wide + c];
		free(w);
	}
	NSArray *qs = @[ @1, @1, @(queries), @(wide) ], *ks = @[ @1, @1, @(keys), @(wide) ];
	MPSGraphTensor *tq = [g placeholderWithShape:qs dataType:MPSDataTypeFloat32 name:nil];
	MPSGraphTensor *tk = [g placeholderWithShape:ks dataType:MPSDataTypeFloat32 name:nil];
	MPSGraphTensor *tv = [g placeholderWithShape:ks dataType:MPSDataTypeFloat32 name:nil];
	check([NSString stringWithFormat:@"attention, %d queries, %d keys, %d wide", queries, keys, wide], g,
	      @{tq : floats(q, qs, queries * wide), tk : floats(k, ks, keys * wide), tv : floats(v, ks, keys * wide)},
	      [g scaledDotProductAttentionWithQueryTensor:tq keyTensor:tk valueTensor:tv scale:scale name:nil], want, queries * wide, 1e-4f);
	free(q), free(k), free(v), free(want);
}

int main(void)
{
	@autoreleasepool {
		device = MTLCreateSystemDefaultDevice();
		queue = [device newCommandQueue];
		printf("%s\n", device.name.UTF8String);
		for (int n = 100; n < 200000; n *= 6)
			sorts(n);
		for (int k = 1; k < 700; k += 53)
			vectorProduct(k, 1 + k * 7 % 90);
		if (@available(macOS 15, *))
			for (int keys = 1; keys < 900; keys = keys * 2 + 5)
				for (int wide = 8; wide <= 64; wide *= 2)
					attention(1 + keys % 37, keys, wide);
		printf("%d of %d wrong\n", bad, cases);
	}
	return bad != 0;
}
