// What shaders do with infinities and NaNs, with fast maths and without: `best < INFINITY` after a search that found nothing, 1 / 0, isnan,
// comparisons with a NaN, clamp and min of them. Each answer against an M5's (macOS 26), which keeps infinities in fast maths too.
//
//   clang -arch x86_64 -arch arm64 -mmacosx-version-min=14.0 -fobjc-arc -w -framework Metal -framework Foundation test/infinities-probe.m -o infinities-probe
#import <Metal/Metal.h>

// v: 1, 2, 3, 0.5, infinity, NaN, 0, 7; n: 4
static const struct { const char *code; float fast, precise; } kCases[] = {
	{ "float b = INFINITY; for (uint i = 0; i < n; i++) if (v[i] < b) b = v[i]; r = b < INFINITY;", 1, 1 },
	{ "float b = INFINITY; for (uint i = 0; i < n; i++) if (v[i] > 100) b = min(b, v[i]); r = b < INFINITY;", 0, 0 },
	{ "float b = INFINITY; for (uint i = 0; i < n; i++) if (v[i] > 100) b = min(b, v[i]); r = b == INFINITY;", 1, 1 },
	{ "float b = INFINITY; for (uint i = 0; i < n; i++) if (v[i] > 100) b = min(b, v[i]); r = b != INFINITY;", 0, 0 },
	{ "float b = -INFINITY; for (uint i = 0; i < n; i++) b = max(b, v[i]); r = b;", 3, 3 },
	{ "float b = -INFINITY; for (uint i = 0; i < n; i++) if (v[i] > 100) b = max(b, v[i]); r = b > -INFINITY;", 0, 0 },
	{ "float b = INFINITY; for (uint i = 0; i < n; i++) if (v[i] > 100) b = min(b, v[i]); r = as_type<uint>(b) == 0x7f800000;", 1, 1 },
	{ "r = isinf(v[4]);", 1, 1 },
	{ "r = isinf(v[0]);", 0, 0 },
	{ "r = isnan(v[5]);", 1, 1 },
	{ "r = isnan(v[0]);", 0, 0 },
	{ "r = isfinite(v[4]);", 0, 0 },
	{ "r = isfinite(v[5]);", 0, 0 },
	{ "r = isfinite(v[0]);", 1, 1 },
	{ "r = v[4] == INFINITY;", 1, 1 },
	{ "r = v[5] != v[5];", 0, 1 },
	{ "r = v[5] == v[5];", 1, 0 },
	{ "r = v[4] > 1e30;", 1, 1 },
	{ "r = v[4] < INFINITY;", 0, 0 },
	{ "r = v[0] < INFINITY;", 1, 1 },
	{ "r = v[0] <= INFINITY;", 1, 1 },
	{ "r = v[4] >= INFINITY;", 1, 1 },
	{ "r = 1 / v[6] == INFINITY;", 1, 1 },
	{ "r = as_type<uint>(1 / v[6]) == 0x7f800000;", 1, 1 },
	{ "r = min(1 / v[6], 5.0f);", 5, 5 },
	{ "r = max(-1 / v[6], 5.0f);", 5, 5 },
	{ "r = v[5] < 1;", 0, 0 },
	{ "r = !(v[5] < 1);", 1, 1 },
	{ "r = v[5] >= 1;", 0, 0 },
	{ "r = !(v[5] >= 1);", 1, 1 },
	{ "r = min(v[5], 3.0f);", 3, 3 },
	{ "r = max(v[5], 3.0f);", 3, 3 },
	{ "r = clamp(v[5], 0.0f, 1.0f);", 0, 0 },
	{ "r = saturate(v[5]);", 0, 0 },
	{ "r = clamp(v[4], 0.0f, 1.0f);", 1, 1 },
	{ "r = saturate(v[4]);", 1, 1 },
	{ "r = saturate(-v[4]);", 0, 0 },
	{ "r = as_type<uint>(v[4] * 0) != 0;", 0, 1 },
	{ "r = v[4] - v[4] == 0;", 1, 0 },
	{ "r = exp(v[4]) == INFINITY;", 1, 1 },
	{ "r = exp(-v[4]);", 0, 0 },
	{ "r = log(v[6]) == -INFINITY;", 1, 1 },
	{ "r = sqrt(v[4]) > 1e30;", 1, 1 },
	{ "r = as_type<uint>(sqrt(v[4])) == 0x7f800000;", 1, 1 },
	{ "r = v[1] > 0 ? INFINITY : 3; r = r > 1e20;", 1, 1 },
	{ "r = select(INFINITY, 2.0f, v[1] > 100) > 1e20;", 1, 1 },
	{ "float3 t = float3(INFINITY); if (v[0] > 100) t.x = v[0]; r = all(t < INFINITY);", 0, 0 },
	{ "r = isnormal(v[0]) + 2 * isnormal(v[4]) + 4 * isnormal(v[6]);", 1, 1 },
	{ "half h = half(v[4]); r = isinf(h);", 1, 1 },
	{ "half h = half(v[4]); r = h < half(INFINITY);", 0, 0 },
	{ "half h = half(v[5]); r = isnan(h);", 1, 1 },
	{ "half h = HALF_MAX; h *= half(v[1]); r = isinf(h);", 1, 1 },
	{ "r = int(v[4]) == INT_MAX;", 1, 1 },
	{ "r = int(v[5]);", 0, 0 },
	{ "r = uint(v[4]) == UINT_MAX;", 1, 1 },
	{ "float b = MAXFLOAT; for (uint i = 0; i < n; i++) if (v[i] > 100) b = min(b, v[i]); r = b < MAXFLOAT;", 0, 0 },
	{ "float b = INFINITY; for (uint i = 0; i < n; i++) if (v[i] > 100) b = min(b, v[i]); r = b < MAXFLOAT;", 0, 0 },
	{ "r = fract(v[4]);", NAN, 0 },
	{ "r = sign(v[5]);", 0, 0 },
	{ "r = step(v[5], 1.0f);", 0, 0 },
	{ "r = as_type<uint>(length(float2(v[4], 1))) == 0x7f800000;", 1, 1 },
	{ "r = as_type<uint>(normalize(float3(v[6])).x) & 0x7fffffff;", 2.14328934e+09, 0 },
	{ "r = any(isnan(normalize(float3(v[6]))));", 1, 0 },
	{ "r = any(isnan(float3(v[0], v[5], v[1])));", 1, 1 },
	{ "r = pow(v[6], v[6]);", 1, 1 },
	{ "r = as_type<uint>(v[6] / v[6]) & 0x7f800000;", 1.06535322e+09, 2.13909504e+09 },
	{ "r = isnan(v[6] / v[6]);", 0, 1 },
	{ "r = (v[6] / v[6]) != (v[6] / v[6]);", 0, 1 },
	{ "r = v[5] != 1;", 1, 1 },
	{ "r = v[5] == 1;", 0, 0 },
	{ "r = !(v[5] == 1);", 1, 1 },
	{ "r = !(v[5] != 1);", 0, 0 },
	{ "r = v[5] != v[n + 1];", 1, 1 },
	{ "r = v[5] == v[n + 1];", 0, 0 },
	{ "r = !(v[5] == v[n + 1]);", 1, 1 },
	{ "float a = v[n + 1]; r = a != a;", 0, 1 },
	{ "float a = v[n + 1]; r = a == a;", 1, 0 },
	{ "float a[2] = { v[5], v[0] }; float b = a[n / 8]; r = b != v[5];", 1, 1 },
	{ "float3 a = float3(v[5], v[0], v[1]); thread float3 *p = &a; r = any(*p != float3(v[5], v[0], v[1]));", 0, 1 },
	{ "float a = v[5] * 2; r = a != a;", 0, 1 },
	{ "float a = v[4] - v[4]; r = a != a;", 0, 1 },
	{ "float a = v[6] / v[6]; r = a != a;", 0, 1 },
	{ "float a = v[5]; r = a < a || a > a || a == a;", 1, 0 },
	{ "r = v[5] == 1 ? 2 : 3;", 3, 3 },
	{ "r = v[5] != 1 ? 2 : 3;", 2, 2 },
	{ "r = v[5] < v[0] ? v[5] : v[0];", 1, 1 },
	{ "r = v[0] < v[5] ? v[0] : v[5];", 1, NAN },
	{ "r = v[5] > v[0] ? v[5] : v[0];", 1, 1 },
	{ "r = v[5] <= 1 || v[5] > 1;", 1, 0 },
	{ "r = v[5] < 1 && v[5] >= 1;", 0, 0 },
	{ "bool a = v[5] < 1; r = a == (v[5] >= 1);", 1, 1 },
	{ "r = !(v[5] > 1) && !(v[5] < 1);", 1, 1 },
	{ "r = v[5] == v[5] && v[5] < 1;", 0, 0 },
};
enum { kCount = sizeof(kCases) / sizeof(kCases[0]) };

int main(void)
{
	@autoreleasepool {
		id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
		id<MTLCommandQueue> queue = [dev newCommandQueue];
		const float v[8] = { 1, 2, 3, 0.5, INFINITY, NAN, 0, 7 };
		id<MTLBuffer> in = [dev newBufferWithBytes:v length:sizeof(v) options:0], out = [dev newBufferWithLength:4 * kCount options:0];
		int wrong = 0;
		for (int fast = 0; fast < 2; fast++) {
			NSMutableString *source = [@"#include <metal_stdlib>\nusing namespace metal;\n" mutableCopy];
			for (int i = 0; i < kCount; i++)
				[source appendFormat:@"kernel void k%d(const device float *v [[buffer(0)]], device float *o [[buffer(1)]], constant uint &n [[buffer(2)]]) { float r; %s o[%d] = r; }\n", i, kCases[i].code, i];
			MTLCompileOptions *options = [MTLCompileOptions new];
			options.fastMathEnabled = fast;
			NSError *err = nil;
			id<MTLLibrary> library = [dev newLibraryWithSource:source options:options error:&err];
			if (!library)
				return printf("%s\n", err.localizedDescription.UTF8String), 1;
			id<MTLCommandBuffer> c = [queue commandBuffer];
			id<MTLComputeCommandEncoder> e = [c computeCommandEncoder];
			for (int i = 0; i < kCount; i++) {
				id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:[library newFunctionWithName:[NSString stringWithFormat:@"k%d", i]] error:&err];
				if (!ps)
					return printf("%s: %s\n", kCases[i].code, err.localizedDescription.UTF8String), 1;
				[e setComputePipelineState:ps];
				[e setBuffer:in offset:0 atIndex:0];
				[e setBuffer:out offset:0 atIndex:1];
				[e setBytes:&(uint32_t){ 4 } length:4 atIndex:2];
				[e dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
			}
			[e endEncoding];
			[c commit];
			[c waitUntilCompleted];
			for (int i = 0; i < kCount; i++) {
				const float got = ((float *)out.contents)[i], want = fast ? kCases[i].fast : kCases[i].precise;
				if (got != want && !(isnan(got) && isnan(want)))
					wrong++, printf("%s maths, %s: %.9g, not %.9g\n", fast ? "fast" : "precise", kCases[i].code, got, want);
			}
		}
		printf("infinities-probe: %d of %d wrong on %s\n", wrong, 2 * kCount, dev.name.UTF8String);
		return wrong != 0;
	}
}
