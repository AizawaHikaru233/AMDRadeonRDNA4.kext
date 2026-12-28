// Shader functions that call themselves or each other without an end the compiler knows, in kernels and a fragment shader, against the CPU.
//   clang -fobjc-arc -framework Metal -framework Foundation test/recursion-probe.m -o recursion-probe
#import <Metal/Metal.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define FUNCTIONS(PTR, NODE) \
int fib(int n) { return n < 2 ? n : fib(n - 1) + fib(n - 2); } \
int ackermann(int m, int n) { return m == 0 ? n + 1 : n == 0 ? ackermann(m - 1, 1) : ackermann(m - 1, ackermann(m, n - 1)); } \
int odd(int n); int even(int n) { if (n == 0) return 1; int r = odd(n - 1); return n % 7 == 3 ? 5 * r + n : r + 1; } int odd(int n) { if (n == 0) return 0; int r = even(n - 1); return 3 * r - n; } \
float tree(PTR a, uint at, uint n) { if (at >= n) return 0; float l = tree(a, 2 * at + 1, n); return a[at] + 0.5f * l + 0.25f * tree(a, 2 * at + 2, n); } \
int nested(int n, int k) { int s = fib(n % 9); for (int i = 0; i < k && n > 0; i++) { if ((n + i) % 3 == 1) { s = s * 2 + 1; continue; } s += (i + 1) * nested(n - 1 - i, k); } return s; } \
int sorted(int seed, int n) { int v[6]; for (int i = 0; i < 6; i++) v[i] = (seed * (i + 3) + n) % 101; if (n > 0) v[seed % 6] = sorted(seed + n, n - 1) % 1000; int s = 0; for (int i = 0; i < 6; i++) s = s * 3 + v[i]; return s & 0xffffff; } \
void hanoi(int n, int from, int to, NODE count) { if (n == 0) return; hanoi(n - 1, from, 3 - from - to, count); *count = *count * 3 + from * 2 + to; hanoi(n - 1, 3 - from - to, to, count); }
#define TEXT_(...) #__VA_ARGS__
#define TEXT(...) TEXT_(__VA_ARGS__)
typedef unsigned uint;
FUNCTIONS(const float *, unsigned *)

int main(void) { @autoreleasepool {
	enum { N = 512, OUT = 8 };
	id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
	NSString *source = [@"#include <metal_stdlib>\nusing namespace metal;\n" TEXT(FUNCTIONS(device const float *, thread uint *)) stringByAppendingString:@"\n"
		"kernel void all(device int *o [[buffer(0)]], device const float *a [[buffer(1)]], uint i [[thread_position_in_grid]]) { const int n = i; device int *r = o + 8 * i;\n"
		"  r[0] = fib(n % 17); r[1] = ackermann(n % 3, n % 5); r[2] = even(n % 41); r[3] = as_type<int>(tree(a, i % 5, 127)); r[4] = nested(n % 6, n % 4); r[5] = sorted(n, n % 9);\n"
		"  uint c = i; hanoi(n % 8, 0, 2, &c); r[6] = int(c); r[7] = 1; }\n"
		"vertex float4 vs(uint v [[vertex_id]]) { return float4(v == 1 ? 3 : -1, v == 2 ? 3 : -1, 0, 1); }\n"
		"fragment void fs(float4 at [[position]], device int *o [[buffer(0)]], device const float *a [[buffer(1)]]) { const uint i = uint(at.x) + 32 * uint(at.y); const int n = i; device int *r = o + 8 * i;\n"
		"  r[0] = fib(n % 17); r[1] = 0; r[2] = even(n % 41); r[3] = as_type<int>(tree(a, i % 5, 127)); r[4] = 0; r[5] = 0; r[6] = 0; r[7] = 1; }\n"];
	NSError *error = nil;
	id<MTLLibrary> lib = [dev newLibraryWithSource:source options:nil error:&error];
	if (!lib)
		return printf("%s\n", error.localizedDescription.UTF8String), 1;
	id<MTLBuffer> out = [dev newBufferWithLength:N * OUT * 4 options:0], in = [dev newBufferWithLength:127 * 4 options:0];
	float *a = in.contents;
	for (int i = 0; i < 127; i++)
		a[i] = i % 13;
	id<MTLCommandQueue> queue = [dev newCommandQueue];
	static const char *const kNames[] = { "fib", "ackermann", "even and odd", "a tree", "a loop of calls", "with an array", "hanoi", "end" };
	int wrong = 0;
	for (int fragment = 0; fragment < 2; fragment++) {
		memset(out.contents, 0, out.length);
		id<MTLCommandBuffer> cb = [queue commandBuffer];
		if (fragment) {
			MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
			d.vertexFunction = [lib newFunctionWithName:@"vs"], d.fragmentFunction = [lib newFunctionWithName:@"fs"], d.colorAttachments[0].pixelFormat = MTLPixelFormatR8Unorm;
			d.maxFragmentCallStackDepth = 64;
			id<MTLRenderPipelineState> p = [dev newRenderPipelineStateWithDescriptor:d error:&error];
			MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR8Unorm width:32 height:N / 32 mipmapped:NO];
			td.usage = MTLTextureUsageRenderTarget, td.storageMode = MTLStorageModePrivate;
			MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
			pass.colorAttachments[0].texture = [dev newTextureWithDescriptor:td], pass.colorAttachments[0].loadAction = MTLLoadActionClear;
			id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:pass];
			if (p)
				[e setRenderPipelineState:p], [e setFragmentBuffer:out offset:0 atIndex:0], [e setFragmentBuffer:in offset:0 atIndex:1], [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
			[e endEncoding];
		} else {
			id<MTLComputePipelineState> p = nil;
			MTLComputePipelineDescriptor *d = [MTLComputePipelineDescriptor new];
			d.computeFunction = [lib newFunctionWithName:@"all"], d.maxCallStackDepth = 64;
			p = [dev newComputePipelineStateWithDescriptor:d options:0 reflection:nil error:&error];
			id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
			if (p)
				[e setComputePipelineState:p], [e setBuffer:out offset:0 atIndex:0], [e setBuffer:in offset:0 atIndex:1], [e dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
			[e endEncoding];
		}
		if (error)
			printf("%s\n", error.localizedDescription.UTF8String);
		[cb commit], [cb waitUntilCompleted];
		int bad[OUT] = {};
		for (int i = 0; i < N; i++) {
			const float t = tree(a, i % 5, 127);
			unsigned c = i;
			hanoi(i % 8, 0, 2, &c);
			int want[OUT] = { fib(i % 17), ackermann(i % 3, i % 5), even(i % 41), 0, nested(i % 6, i % 4), sorted(i, i % 9), (int)c, 1 };
			memcpy(&want[3], &t, 4);
			for (int k = 0; k < OUT; k++)
				if (!fragment || k == 0 || k == 2 || k == 3 || k == 7)
					bad[k] += ((int *)out.contents)[i * OUT + k] != want[k];
		}
		for (int k = 0; k < OUT; k++)
			if (bad[k])
				wrong++, printf("BAD  %s in a %s: %d of %d wrong\n", kNames[k], fragment ? "fragment function" : "kernel", bad[k], N);
	}
	printf("recursion-probe: %d of 12 cases wrong on %s\n", wrong, dev.name.UTF8String);
	return wrong != 0;
} }
