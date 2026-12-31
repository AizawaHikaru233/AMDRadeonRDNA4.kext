// What a sweep of Metal's shader library on an M5 and on the card found wrong or missing (2026-12-28): the math functions' accuracy, votes,
// frexp and ilogb, run-time sample offsets on a smaller level, the texel texture atomics return, bicubic and reducing samplers, their LOD
// bias, and texture buffers the device makes. Each against what the CPU works out.
//   clang -fobjc-arc -framework Foundation -framework Metal test/shader-library-probe.m -o /tmp/p && /tmp/p     (-arch x86_64 for the rig)
#import <Metal/Metal.h>
#include <math.h>

static int bad;
#define CHECK(ok, ...) do { const int k = (ok); bad += !k; printf("%s  ", k ? "ok  " : "BAD "); printf(__VA_ARGS__); puts(""); } while (0)
static id<MTLDevice> d;
static id<MTLCommandQueue> q;
static NSString *const kHead = @"#include <metal_stdlib>\nusing namespace metal;\n";
enum { N = 256 };

// One kernel over N threads: buffers 0 (out), 1 and 2 (in), a texture and a sampler
static const float *run(NSString *source, const float *a, const float *b, id<MTLTexture> t, id<MTLSamplerState> s)
{
	NSError *error = nil;
	MTLCompileOptions *o = [MTLCompileOptions new];
	if (@available(macOS 15.0, *))
		o.languageVersion = MTLLanguageVersion3_2;
	id<MTLLibrary> l = [d newLibraryWithSource:[kHead stringByAppendingString:source] options:o error:&error];
	id<MTLComputePipelineState> p = l ? [d newComputePipelineStateWithFunction:[l newFunctionWithName:@"k"] error:&error] : nil;
	if (!p) {
		printf("%s\n%s\n", source.UTF8String, error.localizedDescription.UTF8String);
		return NULL;
	}
	static id<MTLBuffer> out;
	out = [d newBufferWithLength:N * 16 options:0];
	id<MTLCommandBuffer> cb = [q commandBuffer];
	id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
	[e setComputePipelineState:p];
	[e setBuffer:out offset:0 atIndex:0];
	if (a) [e setBytes:a length:N * 4 atIndex:1];
	if (b) [e setBytes:b length:N * 4 atIndex:2];
	if (t) [e setTexture:t atIndex:0];
	if (s) [e setSamplerState:s atIndex:0];
	[e dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
	[e endEncoding];
	[cb commit];
	[cb waitUntilCompleted];
	return cb.error ? NULL : out.contents;
}

static double ulps(double got, double want, BOOL half)
{
	int e;
	if (isnan(want) || isinf(want))
		return (isnan(want) && isnan(got)) || got == want ? 0 : INFINITY;
	frexp(want, &e);
	return isnan(got) ? INFINITY : fabs(got - want) / ldexp(1, MAX(e, half ? -13 : -125) - (half ? 11 : 24));
}

typedef double (*One)(double);
typedef double (*Two)(double, double);
static void math(const char *call, One one, Two two, double most, float lo, float hi, BOOL half)
{
	float a[N], b[N];
	for (int i = 0; i < N; i++)
		a[i] = lo + (hi - lo) * i / (N - 1), b[i] = lo + (hi - lo) * ((i * 97 + 13) % N) / (N - 1);
	if (half)
		for (int i = 0; i < N; i++)
			a[i] = (__fp16)a[i], b[i] = (__fp16)b[i];
	const float *r = run([NSString stringWithFormat:@"kernel void k(device float *o [[buffer(0)]], constant float *a [[buffer(1)]], constant float *b [[buffer(2)]], uint g [[thread_position_in_grid]]) { %s x = %s(a[g]), y = %s(b[g]); o[g] = %s; }",
	                      half ? "half" : "float", half ? "half" : "float", half ? "half" : "float", call], a, b, nil, nil);
	double worst = 0;
	int at = 0;
	for (int i = 0; r && i < N; i++) {
		const double u = ulps(r[i], one ? one(a[i]) : two(a[i], b[i]), half);
		if (u > worst)
			worst = u, at = i;
	}
	CHECK(r && worst <= most, "%s%s from %g to %g: %.1f units in the last place at most, at %g (%g allowed)", half ? "half " : "", call, lo, hi, worst, a[at], most);
}

static id<MTLTexture> texture(MTLPixelFormat f, NSUInteger size, BOOL mips, MTLTextureUsage usage, float (^at)(NSUInteger level, NSUInteger x, NSUInteger y))
{
	MTLTextureDescriptor *x = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:f width:size height:size mipmapped:mips];
	x.usage = usage;
	x.storageMode = MTLStorageModeShared;
	id<MTLTexture> t = [d newTextureWithDescriptor:x];
	for (NSUInteger l = 0; l < t.mipmapLevelCount; l++) {
		const NSUInteger n = size >> l;
		__fp16 texels[64 * 64];
		uint32_t words[64 * 64];
		for (NSUInteger i = 0; i < n * n; i++)
			texels[i] = at(l, i % n, i / n), words[i] = at(l, i % n, i / n);
		const BOOL ints = f == MTLPixelFormatR32Uint;
		[t replaceRegion:MTLRegionMake2D(0, 0, n, n) mipmapLevel:l withBytes:ints ? (void *)words : texels bytesPerRow:n * (ints ? 4 : 2)];
	}
	return t;
}

static double powr(double x, double y) { return x < 0 ? NAN : pow(x, y); }

int main(void)
{
	@autoreleasepool {
		setvbuf(stdout, NULL, _IOLBF, 0);
		d = MTLCreateSystemDefaultDevice();
		q = [d newCommandQueue];

		// Metal's own limits, but for sine and cosine of large angles in fast math, which it leaves open
		math("precise::sin(x)", sin, 0, 4, -1000, 1000, NO), math("precise::cos(x)", cos, 0, 4, -1000, 1000, NO), math("precise::tan(x)", tan, 0, 6, -1000, 1000, NO);
		math("atan(x)", atan, 0, 5, -8, 8, NO), math("precise::atan(x)", atan, 0, 5, -8, 8, NO), math("atan2(x, y)", 0, atan2, 6, -8, 8, NO), math("precise::atan2(x, y)", 0, atan2, 6, -8, 8, NO);
		math("asin(x)", asin, 0, 5, -1, 1, NO), math("acos(x)", acos, 0, 5, -1, 1, NO), math("precise::asin(x)", asin, 0, 4, -1, 1, NO), math("precise::acos(x)", acos, 0, 4, -1, 1, NO);
		math("precise::pow(x, y)", 0, pow, 64, -3, 3, NO), math("precise::powr(x, y)", 0, powr, 64, -3, 3, NO), math("precise::fmod(x, y)", 0, fmod, 1, -900, 1000, NO);
		math("sin(x)", sin, 0, 2, -1000, 1000, YES), math("cos(x)", cos, 0, 2, -1000, 1000, YES), math("exp(x)", exp, 0, 2, -8, 8, YES), math("asin(x)", asin, 0, 3, -1, 1, YES);
		{
			float x[N], y[N];
			for (int i = 0; i < N; i++)
				x[i] = -1 - i * 0.03125f, y[i] = i % 9 - 4;
			const float *r = run(@"kernel void k(device float *o [[buffer(0)]], constant float *a [[buffer(1)]], constant float *b [[buffer(2)]], uint g [[thread_position_in_grid]]) { o[g] = pow(a[g], b[g]); }", x, y, nil, nil);
			int wrong = 0;
			for (int i = 0; r && i < N; i++)
				wrong += fabs(r[i] - pow(x[i], y[i])) > 1e-4 * fabs(pow(x[i], y[i]));
			CHECK(r && !wrong, "a negative number to a whole power known at run time: %d of %d wrong", wrong, N);
			const float in[8] = {INFINITY, -INFINITY, NAN, -0.f, 0.f, INFINITY, 2, NAN}, of[8] = {INFINITY, INFINITY, 1, -1, -1, 3, INFINITY, NAN};
			memcpy(x, in, sizeof in), memcpy(y, of, sizeof of);
			r = run(@"kernel void k(device float *o [[buffer(0)]], constant float *a [[buffer(1)]], constant float *b [[buffer(2)]], uint g [[thread_position_in_grid]]) { o[g] = precise::atan2(a[g], b[g]); }", x, y, nil, nil);
			wrong = 0;
			for (int i = 0; r && i < 8; i++)
				wrong += ulps(r[i], atan2(x[i], y[i]), NO) > 6;
			CHECK(r && !wrong, "precise::atan2 of infinities, NaN and zeroes: %d of 8 wrong", wrong);
		}
		{
			float x[N];
			for (int i = 0; i < N; i++)
				x[i] = ldexpf(1 + i / 256.f, i % 61 - 30) * (i & 1 ? -1 : 1);
			const float *r = run(@"kernel void k(device float4 *o [[buffer(0)]], constant float *a [[buffer(1)]], uint g [[thread_position_in_grid]]) { int e; float m = frexp(a[g], e); o[g] = float4(m, e, ilogb(a[g]), 0); }", x, NULL, nil, nil);
			int wrong = 0;
			for (int i = 0; r && i < N; i++) {
				int e;
				const float m = frexpf(x[i], &e);
				wrong += r[4 * i] != m || r[4 * i + 1] != e || r[4 * i + 2] != ilogbf(x[i]);
			}
			CHECK(r && !wrong, "frexp and ilogb: %d of %d wrong", wrong, N);
			for (int i = 0; i < N; i++)
				x[i] = ldexpf(1 + i % 128 / 128.f, i % 63) * (i & 1 ? -1 : 1);
			const uint64_t *l = (const uint64_t *)run(@"kernel void k(device ulong2 *o [[buffer(0)]], constant float *a [[buffer(1)]], uint g [[thread_position_in_grid]]) { const bfloat b = bfloat(a[g]); o[g] = ulong2(long(b), ulong(b < 0 ? -b : b)); }", x, NULL, nil, nil);
			wrong = 0;
			for (int i = 0; l && i < N; i++)
				wrong += l[2 * i] != (uint64_t)(int64_t)x[i] || l[2 * i + 1] != (uint64_t)fabsf(x[i]);
			CHECK(l && !wrong, "bfloat to long and ulong: %d of %d wrong", wrong, N);
			const uint32_t *v = (const uint32_t *)run(@"kernel void k(device uint4 *o [[buffer(0)]], uint g [[thread_position_in_grid]], uint s [[thread_index_in_simdgroup]], uint n [[threads_per_simdgroup]]) { const uint group = g / n; o[g] = uint4(simd_any(group == 2 && s == 5), simd_all(group != 1 || s != 3), quad_any(g % 16 == 6), quad_all(g % 16 != 9)); }", NULL, NULL, nil, nil);
			uint32_t kept[N * 4] = {};   // (the next run gives the buffer back)
			if (v)
				v = memcpy(kept, v, sizeof kept);
			const float *w = run(@"kernel void k(device float *o [[buffer(0)]], uint n [[threads_per_simdgroup]]) { o[0] = n; }", NULL, NULL, nil, nil);
			(void)w;
			wrong = 0;
			for (int i = 0; v && i < N; i++) {
				const int group = i / 32, four = i / 4 % 4;
				wrong += v[4 * i] != (group == 2) || v[4 * i + 1] != (group != 1) || v[4 * i + 2] != (four == 1) || v[4 * i + 3] != (four != 2);
			}
			CHECK(v && !wrong, "votes of a SIMD group and a quad: %d of %d wrong", wrong, N);
		}
		{
			id<MTLTexture> t = texture(MTLPixelFormatR16Float, 64, YES, MTLTextureUsageShaderRead, ^(NSUInteger l, NSUInteger x, NSUInteger y) { return (float)(l * 1024 + (x & 31) + (y & 31) * 32) / 1; });
			MTLSamplerDescriptor *sd = [MTLSamplerDescriptor new];
			sd.mipFilter = MTLSamplerMipFilterNearest;
			sd.sAddressMode = sd.tAddressMode = MTLSamplerAddressModeRepeat;
			const float *r = run(@"kernel void k(texture2d<float> t [[texture(0)]], sampler s [[sampler(0)]], device float *o [[buffer(0)]], uint g [[thread_position_in_grid]]) { int2 by(int(g % 16) - 8, int(g / 16) - 8); o[g] = t.sample(s, float2(16.5 / 32), level(1), by).x; }", NULL, NULL, t, [d newSamplerStateWithDescriptor:sd]);
			int wrong = 0;
			for (int i = 0; r && i < N; i++)
				wrong += r[i] != 1024 + (16 + i % 16 - 8) + (16 + i / 16 - 8) * 32;
			CHECK(r && !wrong, "a run-time offset on level 1: %d of %d wrong", wrong, N);
			if (@available(macOS 26.0, *)) {
				sd.lodBias = 2;
				r = run(@"kernel void k(texture2d<float> t [[texture(0)]], sampler s [[sampler(0)]], device float *o [[buffer(0)]], uint g [[thread_position_in_grid]]) { o[g] = t.sample(s, float2(0.5), gradient2d(float2(1.0 / 64, 0), float2(0, 1.0 / 64))).x; }", NULL, NULL, t, [d newSamplerStateWithDescriptor:sd]);
				CHECK(r && floorf(r[0] / 1024) == 2, "a sampler's LOD bias of 2: level %g", r ? floorf(r[0] / 1024) : -1);
				sd.lodBias = 0;
				sd.minFilter = sd.magFilter = MTLSamplerMinMagFilterLinear;
				float least = 0, most = 0;
				for (int m = 1; m < 3; m++) {
					sd.reductionMode = (MTLSamplerReductionMode)m;
					r = run(@"kernel void k(texture2d<float> t [[texture(0)]], sampler s [[sampler(0)]], device float *o [[buffer(0)]], uint g [[thread_position_in_grid]]) { o[g] = t.sample(s, float2(9.75, 5.25) / 64).x; }", NULL, NULL, t, [d newSamplerStateWithDescriptor:sd]);
					*(m == 1 ? &least : &most) = r ? r[0] : -1;
				}
				CHECK(least == 4 * 32 + 9 && most == 5 * 32 + 10, "a sampler state that reduces: least %g, greatest %g (137, 170)", least, most);
			}
			r = run(@"kernel void k(texture2d<float> t [[texture(0)]], device float2 *o [[buffer(0)]], uint g [[thread_position_in_grid]]) { constexpr sampler a(filter::linear, reduction::minimum), b(filter::linear, reduction::maximum); o[g] = float2(t.sample(a, float2(9.75, 5.25) / 64).x, t.sample(b, float2(9.75, 5.25) / 64).x); }", NULL, NULL, t, nil);
			CHECK(r && r[0] == 137 && r[1] == 170, "constexpr samplers that reduce: least %g, greatest %g (137, 170)", r ? r[0] : -1, r ? r[1] : -1);
			// just inside a texel, by less than the hardware's 256ths
			r = run(@"kernel void k(texture2d<float> t [[texture(0)]], device float *o [[buffer(0)]], uint g [[thread_position_in_grid]]) { constexpr sampler s; o[g] = t.sample(s, float2(g % 32 + 0.9995, 0.5) / 64).x; }", NULL, NULL, t, nil);
			wrong = 0;
			for (int i = 0; r && i < N; i++)
				wrong += r[i] != i % 32;
			CHECK(r && !wrong, "the nearest texel just before the next one: %d of %d wrong", wrong, N);
		}
		{
			__block unsigned seed = 7;
			static float img[16][16];
			for (int y = 0; y < 16; y++)
				for (int x = 0; x < 16; x++)
					img[y][x] = (seed = seed * 1103515245 + 12345) >> 16 & 1023, img[y][x] /= 1024;
			id<MTLTexture> t = texture(MTLPixelFormatR16Float, 16, NO, MTLTextureUsageShaderRead, ^(NSUInteger l, NSUInteger x, NSUInteger y) { return img[y][x]; });
			float x[N], y[N];
			for (int i = 0; i < N; i++)
				x[i] = (i * 37 % N) * 18.f / N - 1, y[i] = (i * 91 % N) * 18.f / N - 1;
			const float *r = run(@"kernel void k(texture2d<float> t [[texture(0)]], device float2 *o [[buffer(0)]], constant float *a [[buffer(1)]], constant float *b [[buffer(2)]], uint g [[thread_position_in_grid]]) { constexpr sampler s(filter::bicubic), p(filter::bicubic, coord::pixel); o[g] = float2(t.sample(s, float2(a[g], b[g]) / 16).x, t.sample(p, float2(a[g], b[g]), int2(1, 0)).x); }", x, y, t, nil);
			double worst = 0;
			for (int i = 0; r && i < N; i++)
				for (int k = 0; k < 2; k++) {
					const double u = x[i] + k - 0.5, v = y[i] - 0.5;
					double sum = 0;
					for (int n = 0; n < 16; n++) {
						const int cx = floor(u) + n % 4 - 1, cy = floor(v) + n / 4 - 1;
						double w = 1;
						for (int axis = 0; axis < 2; axis++) {
							const double s = fabs(axis ? v - cy : u - cx);
							w *= s < 1 ? (1.5 * s - 2.5) * s * s + 1 : s < 2 ? ((-0.5 * s + 2.5) * s - 4) * s + 2 : 0;
						}
						sum += w * img[MAX(0, MIN(15, cy))][MAX(0, MIN(15, cx))];
					}
					worst = fmax(worst, fabs(sum - r[2 * i + k]));
				}
			CHECK(r && worst < 2e-3, "a bicubic sampler: %.5f off at most", worst);
		}
		{
			id<MTLTexture> t = texture(MTLPixelFormatR32Uint, 16, NO, MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | MTLTextureUsageShaderAtomic, ^(NSUInteger l, NSUInteger x, NSUInteger y) { return (float)(x + 16 * y); });
			const uint32_t *r = (const uint32_t *)run(@"kernel void k(texture2d<uint, access::read_write> t [[texture(0)]], device uint4 *o [[buffer(0)]], uint g [[thread_position_in_grid]]) { uint2 at(g % 16, g / 16); uint4 e = t.atomic_fetch_add(at, uint4(1000)), f = uint4(9); t.atomic_compare_exchange_weak(at, &f, uint4(1)); o[g] = all(e.yzw == uint3(0, 0, 1)) ? f : uint4(77); }", NULL, NULL, t, nil);
			int wrong = 0;
			for (int i = 0; r && i < N; i++)
				wrong += r[4 * i] != i + 1000 || r[4 * i + 1] || r[4 * i + 2] || r[4 * i + 3] != 1;
			CHECK(r && !wrong, "the texel texture atomics return: %d of %d wrong", wrong, N);
		}
		{
			MTLTextureDescriptor *x = [MTLTextureDescriptor textureBufferDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float width:N resourceOptions:MTLResourceStorageModePrivate usage:MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite];
			id<MTLTexture> t = [d newTextureWithDescriptor:x];
			const float *r = t ? run(@"kernel void k(texture_buffer<float, access::read_write> t [[texture(0)]], device float4 *o [[buffer(0)]], uint g [[thread_position_in_grid]]) { t.write(float4(g, 1, 2, 3), g); t.fence(); o[g] = t.read(g); }", NULL, NULL, t, nil) : NULL;
			int wrong = 0;
			for (int i = 0; r && i < N; i++)
				wrong += r[4 * i] != i || r[4 * i + 3] != 3;
			CHECK(r && !wrong && t.textureType == MTLTextureTypeTextureBuffer, "a texture buffer the device makes: type %lu, %d of %d wrong", (unsigned long)t.textureType, wrong, N);
		}
		printf("%s: %d wrong\n", d.name.UTF8String, bad);
		return bad != 0;
	}
}
