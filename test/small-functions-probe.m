// Metal functions that few programs use: pixels of 11, 11 and 10 bits and with a shared exponent in buffers, gathers at a run-time offset,
// constant tables and samplers chosen at run time in fragment functions. What the CPU computes is the measure.
//
//   clang -fobjc-arc -O2 test/small-functions-probe.m -framework Foundation -framework Metal -framework IOKit -o small-functions-probe
//   RDNA4_TEST_DRIVER=<bundle>/Contents/MacOS/AMDRadeonRDNA4MTLDriver ./small-functions-probe [first [last]]
// RDNA4_TEST_DRIVER names the driver executable to load by path, without it the probe runs on Metal's default device. One line a case, exit
// code 0 only when none is wrong.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <IOKit/IOKitLib.h>
#include <dlfcn.h>
#include <math.h>
#include <objc/runtime.h>
#include <sys/stat.h>
#include <unistd.h>

enum { N = 16, kWords = 4096, kSize = 64 };

static NSString *const kSource = @"#include <metal_stdlib>\nusing namespace metal;\n"
	// pixels in buffers
	"#define UNPACK(name, format, T) kernel void name(device const format<T> *a [[buffer(0)]], device packed_float3 *r [[buffer(1)]], \\\n"
	"	uint i [[thread_position_in_grid]]) { T v = a[i]; r[i] = float3(v); }\n"
	"UNPACK(small_floats, rg11b10f, float3) UNPACK(small_floats_half, rg11b10f, half3)\n"
	"UNPACK(shared_exponent, rgb9e5, float3) UNPACK(shared_exponent_half, rgb9e5, half3)\n"
	// gathers: a = {x, y, offset x, offset y}, the four texels around the corner at the lower right of texel (x, y)
	"constexpr sampler nearest_edge(filter::nearest, address::clamp_to_edge);\n"
	"constexpr sampler at_least(filter::nearest, address::clamp_to_edge, compare_func::less_equal);\n"
	"static float2 corner(int4 a) { return float2(a.xy + 1) / 16.0; }\n"
	"kernel void gather_plain(device const int4 *a [[buffer(0)]], device float4 *r [[buffer(1)]], texture2d<float> t [[texture(0)]], uint i [[thread_position_in_grid]]) {\n"
	"	r[i] = i & 1 ? t.gather(nearest_edge, corner(a[i]), a[i].zw, component::y) : t.gather(nearest_edge, corner(a[i]), a[i].zw); }\n"
	"kernel void gather_array(device const int4 *a [[buffer(0)]], device float4 *r [[buffer(1)]], texture2d_array<float> t [[texture(0)]], uint i [[thread_position_in_grid]]) {\n"
	"	r[i] = t.gather(nearest_edge, corner(a[i]), i % 3, a[i].zw, component::x); }\n"
	"kernel void gather_depth(device const int4 *a [[buffer(0)]], device float4 *r [[buffer(1)]], depth2d<float> t [[texture(0)]], uint i [[thread_position_in_grid]]) {\n"
	"	r[i] = t.gather(nearest_edge, corner(a[i]), a[i].zw); }\n"
	"kernel void gather_compare(device const int4 *a [[buffer(0)]], device float4 *r [[buffer(1)]], depth2d<float> t [[texture(0)]], uint i [[thread_position_in_grid]]) {\n"
	"	r[i] = t.gather_compare(at_least, corner(a[i]), 0.5, a[i].zw); }\n"
	// constant data in fragment functions
	"struct Out { float4 p [[position]]; };\n"
	"vertex Out whole(uint i [[vertex_id]]) { Out o; o.p = float4(i & 1 ? 1 : -1, i & 2 ? 1 : -1, 0.5, 1); return o; }\n"
	"constant float4 kTable[3][4] = { { 1, 2, 3, 4 }, { float4(5, 6, 7, 8), 9, 10, 11 }, { 12, 13, float4(14, 15, 16, 17), 18 } };\n"
	"fragment float4 two_indices(Out in [[stage_in]]) { uint2 p = uint2(in.p.xy); return kTable[p.y % 3][p.x % 4]; }\n"
	"constant int4 kDefault = int4(7, -8, 9, -10);\n"
	"fragment float4 default_or_buffer(Out in [[stage_in]], constant int4 *set [[buffer(0)]], constant uint &wide [[buffer(1)]]) {\n"
	"	uint2 p = uint2(in.p.xy); constant int4 *from = (p.x / wide) % 2 ? &kDefault : set + p.y % 8; return float4(*from); }\n"
	"fragment float4 one_of_two_samplers(Out in [[stage_in]], texture2d<float> t [[texture(0)]], constant uint &smooth [[buffer(0)]]) {\n"
	"	constexpr sampler a(coord::pixel, filter::linear, address::clamp_to_edge), b(coord::pixel, filter::nearest, address::clamp_to_edge);\n"
	"	return t.sample(smooth ? a : b, in.p.xy / 4); }\n";

@protocol ProbeDevice <MTLDevice>
- (instancetype)initNativeWithAcceleratorPort:(io_service_t)service;
@end

static id<MTLDevice> openDevice(void)
{
	const char *path = getenv("RDNA4_TEST_DRIVER");
	if (!path)
		return MTLCreateSystemDefaultDevice();
	if (!dlopen(path, RTLD_NOW | RTLD_LOCAL)) {
		fprintf(stderr, "load: %s\n", dlerror());
		return nil;
	}
	Class cls = NSClassFromString(@"RDNA4MTLDevice");
	const char *loadedImage = cls ? class_getImageName(cls) : NULL;
	struct stat requested, loaded;
	if (!loadedImage || stat(path, &requested) || stat(loadedImage, &loaded) || requested.st_dev != loaded.st_dev ||
	    requested.st_ino != loaded.st_ino) {
		fprintf(stderr, "the device class did not come from the requested executable\n");
		return nil;
	}
	io_service_t service = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("RDNA4Accelerator"));
	if (!service) {
		fprintf(stderr, "no RDNA4 accelerator service\n");
		return nil;
	}
	id<MTLDevice> device = [(id<ProbeDevice>)[cls alloc] initNativeWithAcceleratorPort:service];
	IOObjectRelease(service);
	return device;
}

static id<MTLDevice> gDevice;
static id<MTLCommandQueue> gQueue;
static id<MTLLibrary> gLibrary;
static uint32_t gSeed = 72;

static uint32_t next(void) { return gSeed = gSeed * 1664525 + 1013904223, gSeed ^ gSeed >> 15; }
static id<MTLBuffer> buffer(NSUInteger bytes) { return [gDevice newBufferWithLength:bytes options:MTLResourceStorageModeShared]; }
static NSString *say(NSString *format, ...)
{
	va_list list;
	va_start(list, format);
	NSString *s = [[NSString alloc] initWithFormat:format arguments:list];
	va_end(list);
	return s;
}
static NSString *finish(id<MTLCommandBuffer> commands)
{
	[commands commit];
	[commands waitUntilCompleted];
	return commands.status == MTLCommandBufferStatusCompleted ? nil : say(@"%@", commands.error.localizedDescription);
}

// A texture filled from `texels` (rows of `row` bytes, slices after each other)
static id<MTLTexture> texture(MTLPixelFormat format, MTLTextureUsage usage, NSUInteger width, NSUInteger height, NSUInteger slices, const void *texels, NSUInteger row)
{
	MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:width height:height mipmapped:NO];
	d.storageMode = MTLStorageModePrivate, d.usage = usage;
	if (slices)
		d.textureType = MTLTextureType2DArray, d.arrayLength = slices;
	id<MTLTexture> t = [gDevice newTextureWithDescriptor:d];
	if (!t || !texels)
		return t;
	const NSUInteger n = slices ?: 1;
	id<MTLBuffer> from = [gDevice newBufferWithBytes:texels length:row * height * n options:MTLResourceStorageModeShared];
	id<MTLCommandBuffer> commands = [gQueue commandBuffer];
	id<MTLBlitCommandEncoder> blit = [commands blitCommandEncoder];
	for (NSUInteger s = 0; s < n; s++)
		[blit copyFromBuffer:from sourceOffset:s * row * height sourceBytesPerRow:row sourceBytesPerImage:row * height sourceSize:MTLSizeMake(width, height, 1)
		           toTexture:t destinationSlice:s destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
	[blit endEncoding];
	return finish(commands) ? nil : t;
}

static NSString *run(NSString *name, NSArray<id<MTLBuffer>> *buffers, id<MTLTexture> t, NSUInteger threads, NSUInteger group, void (^after)(id<MTLBlitCommandEncoder>))
{
	NSError *error = nil;
	id<MTLComputePipelineState> state = [gDevice newComputePipelineStateWithFunction:[gLibrary newFunctionWithName:name] error:&error];
	if (!state)
		return say(@"no pipeline: %@", error.localizedDescription);
	id<MTLCommandBuffer> commands = [gQueue commandBuffer];
	id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
	[encoder setComputePipelineState:state];
	for (NSUInteger i = 0; i < buffers.count; i++)
		[encoder setBuffer:buffers[i] offset:0 atIndex:i];
	if (t)
		[encoder setTexture:t atIndex:0];
	[encoder dispatchThreads:MTLSizeMake(threads, 1, 1) threadsPerThreadgroup:MTLSizeMake(group, 1, 1)];
	[encoder endEncoding];
	if (after) {
		id<MTLBlitCommandEncoder> blit = [commands blitCommandEncoder];
		after(blit);
		[blit endEncoding];
	}
	return finish(commands);
}

// kSize x kSize pixels of the draws, on a clear target of zeros
static NSString *drawn(id<MTLRenderPipelineState> state, void (^draws)(id<MTLRenderCommandEncoder>), float (*out)[4])
{
	id<MTLTexture> t = texture(MTLPixelFormatRGBA32Float, MTLTextureUsageRenderTarget, kSize, kSize, 0, NULL, 0);
	id<MTLBuffer> back = buffer(kSize * kSize * 16);
	MTLRenderPassDescriptor *p = [MTLRenderPassDescriptor new];
	p.colorAttachments[0].texture = t, p.colorAttachments[0].loadAction = MTLLoadActionClear, p.colorAttachments[0].storeAction = MTLStoreActionStore;
	p.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 0);
	id<MTLCommandBuffer> commands = [gQueue commandBuffer];
	id<MTLRenderCommandEncoder> encoder = [commands renderCommandEncoderWithDescriptor:p];
	[encoder setRenderPipelineState:state];
	draws(encoder);
	[encoder endEncoding];
	id<MTLBlitCommandEncoder> blit = [commands blitCommandEncoder];
	[blit copyFromTexture:t sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(kSize, kSize, 1) toBuffer:back
	    destinationOffset:0 destinationBytesPerRow:kSize * 16 destinationBytesPerImage:kSize * kSize * 16];
	[blit endEncoding];
	NSString *why = finish(commands);
	memcpy(out, back.contents, kSize * kSize * 16);
	return why;
}

static id<MTLRenderPipelineState> quadPipeline(NSString *fragment, NSString **why)
{
	NSError *error = nil;
	MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
	d.vertexFunction = [gLibrary newFunctionWithName:@"whole"], d.fragmentFunction = [gLibrary newFunctionWithName:fragment];
	d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA32Float;
	id<MTLRenderPipelineState> state = [gDevice newRenderPipelineStateWithDescriptor:d error:&error];
	*why = state ? nil : say(@"no pipeline: %@", error.localizedDescription);
	return state;
}

// ---- the cases ----

// The value of `bits` as a float of 5 bits of exponent and `mantissa` bits, without a sign
static double small(uint32_t bits, int mantissa)
{
	const uint32_t e = bits >> mantissa, m = bits & ((1u << mantissa) - 1);
	return e == 31 ? (m ? NAN : INFINITY) : e ? ldexp((1u << mantissa) + m, (int)e - 15 - mantissa) : ldexp(m, -14 - mantissa);
}

static NSString *unpack(NSString *name, bool shared)
{
	id<MTLBuffer> a = buffer(kWords * 4), r = buffer(kWords * 12);
	uint32_t *w = a.contents;
	for (uint32_t i = 0; i < kWords; i++)   // every value of 11 bits and of 10 at least once
		w[i] = shared ? next() : (i & 2047) | ((i * 5 + 3) & 2047) << 11 | ((i * 3 + 1) & 1023) << 22;
	for (uint32_t i = 0; shared && i < 32; i++)
		w[i] = i << 27 | 0x1ff | 1u << 9;   // each exponent with the largest and the smallest colour, and none
	NSString *why = run(name, @[ a, r ], nil, kWords, 64, nil);
	const float *got = r.contents;
	for (uint32_t i = 0; i < kWords && !why; i++)
		for (int k = 0; k < 3; k++) {
			const double want = shared ? ldexp((w[i] >> 9 * k) & 511, (int)(w[i] >> 27) - 24) : k < 2 ? small((w[i] >> 11 * k) & 2047, 6) : small(w[i] >> 22, 5);
			if (isnan(want) ? !isnan(got[3 * i + k]) : got[3 * i + k] != want)
				return say(@"0x%08x component %d is %.9g, expected %.9g", w[i], k, got[3 * i + k], want);
		}
	return why;
}

static int clampTo(int v) { return v < 0 ? 0 : v > N - 1 ? N - 1 : v; }

static NSString *gather(NSString *name, int kind)   // 0 colour, 1 an array, 2 depth, 3 depth compared
{
	static float texels[3][N][N][2], depths[N][N];
	for (int s = 0; s < 3; s++)
		for (int y = 0; y < N; y++)
			for (int x = 0; x < N; x++)
				texels[s][y][x][0] = 1000 * s + 16 * y + x, texels[s][y][x][1] = -1 - (1000 * s + 16 * y + x), depths[y][x] = (16 * y + x) / 256.0f;
	id<MTLTexture> t = kind < 2 ? texture(MTLPixelFormatRG32Float, MTLTextureUsageShaderRead, N, N, kind ? 3 : 0, texels, N * 8)
	                            : texture(MTLPixelFormatDepth32Float, MTLTextureUsageShaderRead, N, N, 0, depths, N * 4);
	if (!t)
		return @"no texture";
	id<MTLBuffer> a = buffer(1024 * 16), r = buffer(1024 * 16);
	int (*in)[4] = a.contents;
	for (int i = 0; i < 1024; i++)   // (offsets from -8 to 7, as Metal allows)
		in[i][0] = (int)(next() % (N - 1)), in[i][1] = (int)(next() % (N - 1)), in[i][2] = (int)(next() % 16) - 8, in[i][3] = (int)(next() % 16) - 8;
	NSString *why = run(name, @[ a, r ], t, 1024, 64, nil);
	const float (*got)[4] = r.contents;
	for (int i = 0; i < 1024 && !why; i++)
		for (int k = 0; k < 4; k++) {   // counter-clockwise from the lower left
			const int x = clampTo(in[i][0] + in[i][2] + (k == 1 || k == 2)), y = clampTo(in[i][1] + in[i][3] + (k < 2));
			const float want = kind == 0 ? texels[0][y][x][i & 1] : kind == 1 ? texels[i % 3][y][x][0] : kind == 2 ? depths[y][x] : 0.5f <= depths[y][x];
			if (got[i][k] != want)
				return say(@"at %d, %d with offset %d, %d texel %d is %g, expected %g", in[i][0], in[i][1], in[i][2], in[i][3], k, got[i][k], want);
		}
	return why;
}

static NSString *compare(const float (*got)[4], bool (^want)(int x, int y, float *w))   // false: an edge, not looked at
{
	for (int y = 0; y < kSize; y++)
		for (int x = 0; x < kSize; x++) {
			float w[4] = {};
			const float *g = got[y * kSize + x];
			if (want(x, y, w) && memcmp(g, w, 16) && !(g[0] == w[0] && g[1] == w[1] && g[2] == w[2] && g[3] == w[3]))
				return say(@"pixel %d, %d is %g %g %g %g, expected %g %g %g %g", x, y, g[0], g[1], g[2], g[3], w[0], w[1], w[2], w[3]);
		}
	return nil;
}
static float gOut[kSize * kSize][4];

static NSString *twoIndices(void)
{
	NSString *why;
	id<MTLRenderPipelineState> state = quadPipeline(@"two_indices", &why);
	why = why ?: drawn(state, ^(id<MTLRenderCommandEncoder> e) { [e drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4]; }, gOut);
	return why ?: compare(gOut, ^bool(int x, int y, float *w) {
		static const float table[3][4][4] = { { { 1, 1, 1, 1 }, { 2, 2, 2, 2 }, { 3, 3, 3, 3 }, { 4, 4, 4, 4 } },
			{ { 5, 6, 7, 8 }, { 9, 9, 9, 9 }, { 10, 10, 10, 10 }, { 11, 11, 11, 11 } }, { { 12, 12, 12, 12 }, { 13, 13, 13, 13 }, { 14, 15, 16, 17 }, { 18, 18, 18, 18 } } };
		return memcpy(w, table[y % 3][x % 4], 16), true;
	});
}

static NSString *defaultOrBuffer(uint32_t wide)
{
	NSString *why;
	id<MTLRenderPipelineState> state = quadPipeline(@"default_or_buffer", &why);
	int32_t set[8][4];
	for (int i = 0; i < 32; i++)
		set[i / 4][i % 4] = 100 - 7 * i;
	const int32_t(*sets)[4] = set;
	why = why ?: drawn(state, ^(id<MTLRenderCommandEncoder> e) {
		[e setFragmentBytes:sets length:128 atIndex:0];
		[e setFragmentBytes:&wide length:4 atIndex:1];
		[e drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
	}, gOut);
	return why ?: compare(gOut, ^bool(int x, int y, float *w) {
		static const float standard[4] = { 7, -8, 9, -10 };
		for (int k = 0; k < 4; k++)
			w[k] = (x / wide) % 2 ? standard[k] : 100 - 7 * (y % 8 * 4 + k);
		return true;
	});
}

static NSString *oneOfTwoSamplers(uint32_t smooth)
{
	static float texels[N][N][4];
	for (int y = 0; y < N; y++)
		for (int x = 0; x < N; x++)
			texels[y][x][0] = 64 * x, texels[y][x][1] = 64 * y, texels[y][x][2] = 1, texels[y][x][3] = (x + y) & 1 ? 64 : 0;
	NSString *why;
	id<MTLRenderPipelineState> state = quadPipeline(@"one_of_two_samplers", &why);
	id<MTLTexture> t = texture(MTLPixelFormatRGBA32Float, MTLTextureUsageShaderRead, N, N, 0, texels, N * 16);
	if (smooth && !gDevice.supports32BitFloatFiltering)
		return @"skipped: no filtering of 32-bit floats";
	why = why ?: drawn(state, ^(id<MTLRenderCommandEncoder> e) {
		[e setFragmentTexture:t atIndex:0];
		[e setFragmentBytes:&smooth length:4 atIndex:0];
		[e drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
	}, gOut);
	return why ?: compare(gOut, ^bool(int px, int py, float *w) {   // (weights in eighths: exact in the hardware's 8 bits)
		const float x = (px + 0.5f) / 4, y = (py + 0.5f) / 4, fx = x - 0.5f - floorf(x - 0.5f), fy = y - 0.5f - floorf(y - 0.5f);
		for (int k = 0; k < 4; k++) {
			const int x0 = (int)floorf(x - 0.5f), y0 = (int)floorf(y - 0.5f);
			w[k] = !smooth ? texels[(int)y][(int)x][k]
			               : (texels[clampTo(y0)][clampTo(x0)][k] * (1 - fx) + texels[clampTo(y0)][clampTo(x0 + 1)][k] * fx) * (1 - fy) +
			                 (texels[clampTo(y0 + 1)][clampTo(x0)][k] * (1 - fx) + texels[clampTo(y0 + 1)][clampTo(x0 + 1)][k] * fx) * fy;
		}
		return true;
	});
}

static const struct { const char *name; NSString *(^run)(void); } kCases[] = {
	{ "rg11b10f in a buffer", ^{ return unpack(@"small_floats", false); } },
	{ "rg11b10f as halves", ^{ return unpack(@"small_floats_half", false); } },
	{ "rgb9e5 in a buffer", ^{ return unpack(@"shared_exponent", true); } },
	{ "rgb9e5 as halves", ^{ return unpack(@"shared_exponent_half", true); } },
	{ "gather, run-time offset", ^{ return gather(@"gather_plain", 0); } },
	{ "gather from an array, run-time offset", ^{ return gather(@"gather_array", 1); } },
	{ "depth gather, run-time offset", ^{ return gather(@"gather_depth", 2); } },
	{ "depth gather_compare, run-time offset", ^{ return gather(@"gather_compare", 3); } },
	{ "constant table at two indices", ^{ return twoIndices(); } },
	{ "constant or buffer, by halves of the target", ^{ return defaultOrBuffer(kSize / 2); } },
	{ "constant or buffer, by pixel", ^{ return defaultOrBuffer(1); } },
	{ "one of two samplers: nearest", ^{ return oneOfTwoSamplers(0); } },
	{ "one of two samplers: linear", ^{ return oneOfTwoSamplers(1); } },
};

static void tooLong(int s)
{
	(void)s;
	static const char what[] = "not done after 35 s, stopped here\n";
	write(1, what, sizeof what - 1);
	_exit(2);
}

int main(int argc, const char **argv)
{
	@autoreleasepool {
		setvbuf(stdout, NULL, _IOLBF, 0);
		if (argc > 1 && !strcmp(argv[1], "-source")) {   // (to translate the functions without a card)
			printf("%s", kSource.UTF8String);
			return 0;
		}
		const int count = sizeof kCases / sizeof *kCases;
		const int from = argc > 1 ? MAX(atoi(argv[1]), 0) : 0, to = MIN(argc > 2 ? atoi(argv[2]) : argc > 1 ? from : count - 1, count - 1);
		NSError *error = nil;
		signal(SIGALRM, tooLong);
		alarm(35);
		gDevice = openDevice();
		gQueue = [gDevice newCommandQueue];
		MTLCompileOptions *options = [MTLCompileOptions new];
		options.languageVersion = MTLLanguageVersion3_2;
		gLibrary = [gDevice newLibraryWithSource:kSource options:options error:&error];
		if (!gQueue || !gLibrary) {
			printf("no Metal device or no library: %s\n", error.localizedDescription.UTF8String);
			return 1;
		}
		int bad = 0, ran = 0;
		for (int c = from; c <= to; c++) @autoreleasepool {
			NSString *why = kCases[c].run();
			const bool skipped = [why hasPrefix:@"skipped"];
			printf("%2d %s: %s%s\n", c, kCases[c].name, !why ? "ok" : skipped ? "" : "WRONG, ", why ? why.UTF8String : "");
			ran++, bad += why && !skipped;
		}
		printf("%d of %d cases wrong\n", bad, ran);
		return bad != 0;
	}
}