/*
 * precise-math-probe.mm
 * AMDRadeonRDNA4
 *
 * The precise maths functions and a half's, in vectors, against the CPU's doubles: none further off than Metal's specification allows
 * without fast maths. Exit status 0 if all are. Build:
 *   clang++ -std=c++17 -mmacosx-version-min=13.0 -fobjc-arc -framework Metal -framework Foundation precise-math-probe.mm -o precise-math-probe
 */
#import <Metal/Metal.h>
#include <cfloat>
#include <cmath>

static double sinpiOf(double x) { return __sinpi(fmod(x, 2)); }
static double cospiOf(double x) { return __cospi(fmod(x, 2)); }
static double tanpiOf(double x) { return __tanpi(fmod(x, 1)); }
static double overRoot(double x) { return 1 / sqrt(x); }
struct Function { const char *name; double (*one)(double); double (*two)(double, double); double from, to, limit; };
static const Function functions[] = {
	{ "acos", acos, 0, -1, 1, 4 }, { "acosh", acosh, 0, 1, 30, 4 }, { "asin", asin, 0, -1, 1, 4 }, { "asinh", asinh, 0, -30, 30, 4 }, { "atan", atan, 0, -30, 30, 5 },
	{ "atanh", atanh, 0, -1, 1, 5 }, { "cos", cos, 0, -1e9, 1e9, 4 }, { "cosh", cosh, 0, -89, 89, 4 }, { "cospi", cospiOf, 0, -100, 100, 4 }, { "exp", exp, 0, -80, 88, 4 },
	{ "exp2", exp2, 0, -120, 127, 4 }, { "exp10", __exp10, 0, -37, 38, 4 }, { "log", log, 0, 0, 100, 4 }, { "log2", log2, 0, 0, 100, 4 }, { "log10", log10, 0, 0, 100, 4 },
	{ "sin", sin, 0, -1e9, 1e9, 4 }, { "sin", sin, 0, -100, 100, 4 }, { "sinh", sinh, 0, -89, 89, 4 }, { "sinpi", sinpiOf, 0, -100, 100, 4 }, { "tan", tan, 0, -1e6, 1e6, 6 },
	{ "tanh", tanh, 0, -10, 10, 5 }, { "tanpi", tanpiOf, 0, -100, 100, 6 }, { "sqrt", sqrt, 0, 0, 1e30, 0.5 }, { "rsqrt", overRoot, 0, 0, 1e30, 0.5 },
	{ "atan2", 0, atan2, -10, 10, 6 }, { "pow", 0, pow, 0, 60, 16 }, { "powr", 0, pow, 0, 60, 16 }, { "fmod", 0, fmod, -1e20, 1e20, 0 },
};

int main(void)
{
	@autoreleasepool {
		id<MTLDevice> device = MTLCreateSystemDefaultDevice();
		id<MTLCommandQueue> queue = [device newCommandQueue];
		const int count = 1 << 16;
		int wrong = 0, ran = 0;
		uint32_t seed = 9;
		auto random = [&] { seed ^= seed << 13, seed ^= seed >> 17, seed ^= seed << 5; return (seed >> 8) * 0x1p-24; };
		for (const Function &f : functions)
			for (int half = 0; half < 2; half++) @autoreleasepool {
				if (half && f.to > 60000)
					continue;
				id<MTLBuffer> in = [device newBufferWithLength:count * 8 options:0], out = [device newBufferWithLength:count * 4 options:0];
				float *x = (float *)in.contents, *y = x + count;
				for (int i = 0; i < count; i++) {   // (a second operand also small, as a quotient of any size takes)
					x[i] = float(f.from + (f.to - f.from) * random()), y[i] = float(ldexp(random() + 0.5, int(random() * 12) - 6));
					if (half)
						x[i] = float(__fp16(x[i])), y[i] = float(__fp16(y[i]));
				}
				NSString *type = half ? @"half" : @"float", *space = half ? @"" : @"precise::";
				NSString *source = [NSString stringWithFormat:@"#include <metal_stdlib>\nusing namespace metal;\nkernel void k(device const float4 *x [[buffer(0)]], device const float4 *y [[buffer(1)]],"
				                                              " device float4 *o [[buffer(2)]], uint i [[thread_position_in_grid]]) { %@4 a = %@4(x[i]), b = %@4(y[i]); o[i] = float4(%@%s(a%s)); }",
				                                              type, type, type, space, f.name, f.two ? ", b" : ""];
				MTLCompileOptions *options = [MTLCompileOptions new];
				options.fastMathEnabled = NO;
				NSError *error;
				id<MTLLibrary> library = [device newLibraryWithSource:source options:options error:&error];
				id<MTLComputePipelineState> state = library ? [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"k"] error:&error] : nil;
				if (!state)
					return printf("%s: %s\n", f.name, error.localizedDescription.UTF8String), 2;
				id<MTLCommandBuffer> commands = [queue commandBuffer];
				id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
				[encoder setComputePipelineState:state];
				[encoder setBuffer:in offset:0 atIndex:0], [encoder setBuffer:in offset:count * 4 atIndex:1], [encoder setBuffer:out offset:0 atIndex:2];
				[encoder dispatchThreads:MTLSizeMake(count / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
				[encoder endEncoding], [commands commit], [commands waitUntilCompleted];
				const double least = half ? 0x1p-14 : FLT_MIN, most = half ? 65504 : FLT_MAX;
				double worst = 0;
				int at = 0;
				for (int i = 0; i < count; i++) {
					const double want = f.one ? f.one(x[i]) : f.two(x[i], y[i]), got = ((float *)out.contents)[i];
					if (!(fabs(want) >= least && fabs(want) < most) || (x[i] != 0 && fabs(x[i]) < least))
						continue;
					int exponent;
					frexp(want, &exponent);
					const double off = std::isfinite(got) ? fabs(got - want) / ldexp(1, exponent - (half ? 11 : 24)) : INFINITY;
					if (off > worst)
						worst = off, at = i;
				}
				const double limit = half ? fmin(f.limit, 1) : f.limit;   // (a half's: the M5's stay below 1)
				ran++;
				if (worst > limit + 0.001)
					wrong++, printf("%s4 %s: %g units in the last place off at %.9g, %.9g; %g allowed\n", type.UTF8String, f.name, worst, x[at], y[at], limit);
			}
		const float special[][3] = { { 1, INFINITY, 1 }, { -1, INFINITY, 1 }, { 0, 0, 1 }, { -2, 3, -8 }, { -2, -INFINITY, 0 }, { 0, -1, INFINITY }, { 2, 200, INFINITY }, { -0.f, 0.5f, 0 } };
		id<MTLLibrary> library = [device newLibraryWithSource:@"#include <metal_stdlib>\nusing namespace metal;\nkernel void k(device float *x [[buffer(0)]], uint i [[thread_position_in_grid]])"
		                                                       " { x[i * 3 + 2] = precise::pow(x[i * 3], x[i * 3 + 1]); }" options:nil error:nil];
		id<MTLBuffer> values = [device newBufferWithBytes:special length:sizeof special options:0];
		id<MTLCommandBuffer> commands = [queue commandBuffer];
		id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
		[encoder setComputePipelineState:[device newComputePipelineStateWithFunction:[library newFunctionWithName:@"k"] error:nil]];
		[encoder setBuffer:values offset:0 atIndex:0];
		[encoder dispatchThreads:MTLSizeMake(8, 1, 1) threadsPerThreadgroup:MTLSizeMake(8, 1, 1)];
		[encoder endEncoding], [commands commit], [commands waitUntilCompleted];
		for (int i = 0; i < 8; i++, ran++)
			if (const float got = ((float *)values.contents)[i * 3 + 2]; got != special[i][2] || std::signbit(got) != std::signbit(special[i][2]))
				wrong++, printf("pow(%g, %g) = %g, not %g\n", special[i][0], special[i][1], got, special[i][2]);
		printf("%d of %d wrong\n", wrong, ran);
		return wrong != 0;
	}
}
