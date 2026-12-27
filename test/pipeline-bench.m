// pipeline-bench: how long a shader never seen before takes from its source to a pipeline that has drawn (a game's stutter when a new effect
// comes on screen), then the same pipelines made again. Medians; every run's shaders are new (a number in them), so no cache knows them.
//
//   clang -arch x86_64 -mmacosx-version-min=13.0 -fobjc-arc -framework Metal -framework Foundation test/pipeline-bench.m -o pipeline-bench
//   pipeline-bench [shaders]        (24 of each kind)
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdlib.h>
#include <libkern/OSAtomic.h>

static double now(void) { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW) / 1e6; }
static int cmp(const void *a, const void *b) { const double x = *(const double *)a, y = *(const double *)b; return x < y ? -1 : x > y; }
static void say(const char *what, double *v, int n) {
	qsort(v, n, sizeof *v, cmp);
	printf("%-34s median %7.2f ms   worst %7.2f ms\n", what, v[n / 2], v[n - 1]);
}
// small: a UI shader. large: lights in a loop, several textures, as a game's material
static NSString *source(int large, unsigned salt) {
	return [NSString stringWithFormat:@"#include <metal_stdlib>\nusing namespace metal;\n"
	"struct V { float4 p [[position]]; float2 uv; float3 n; float3 w; };\n"
	"struct U { float4x4 m; float4 light[16]; float4 tint; };\n"
	"vertex V v(uint i [[vertex_id]], constant U &u [[buffer(0)]]) { V o; float2 q = float2((i << 1) & 2, i & 2); o.p = u.m * float4(q * 2 - 1, 0.5, 1); o.uv = q * %u.0f; o.n = float3(q, 1); o.w = float3(q.yx, 2); return o; }\n"
	"%@"
	"kernel void k(device float4 *b [[buffer(0)]], uint i [[thread_position_in_grid]]) { float4 x = b[i]; for (int n = 0; n < %d; n++) x = fma(x, x.yzwx, float4(%u.0f)) + sin(x) * exp2(-x.w); b[i] = x; }\n",
	salt % 9973 + 1,
	large ? [NSString stringWithFormat:@"fragment float4 f(V i [[stage_in]], constant U &u [[buffer(0)]], texture2d<float> a [[texture(0)]], texture2d<float> nm [[texture(1)]], texture2d<float> r [[texture(2)]]) {\n"
	"constexpr sampler s(filter::linear, address::repeat); float4 c = a.sample(s, i.uv); float3 n = normalize(i.n + nm.sample(s, i.uv).xyz * 2 - 1); float4 m = r.sample(s, i.uv); float3 sum = 0;\n"
	"for (int l = 0; l < 16; l++) { float3 d = u.light[l].xyz - i.w; float at = u.light[l].w / (1 + dot(d, d) * %u.0f); d = normalize(d); float3 h = normalize(d + normalize(-i.w)); float nh = saturate(dot(n, h)), nl = saturate(dot(n, d));\n"
	"float a2 = m.x * m.x + 0.001f, q = nh * nh * (a2 - 1) + 1; float3 fr = mix(float3(0.04f), c.rgb, m.y); fr += (1 - fr) * pow(1 - saturate(dot(h, d)), 5.0f); if (nl > 0) sum += (c.rgb / 3.14159f + fr * a2 / (q * q)) * nl * at; }\n"
	"if (c.a < 0.1f) discard_fragment(); return float4(pow(sum, 1 / 2.2f), c.a) * u.tint; }\n", salt % 7919 + 1]
	      : [NSString stringWithFormat:@"fragment float4 f(V i [[stage_in]], constant U &u [[buffer(0)]]) { return u.tint * float4(i.uv, %u.0f, 1); }\n", salt % 7919 + 1],
	large ? 24 : 1, salt % 9973 + 1];
}
int main(int argc, char **argv) { @autoreleasepool {
	id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
	id<MTLCommandQueue> q = [dev newCommandQueue];
	const int n = argc > 1 ? atoi(argv[1]) : 24;
	unsigned salt = arc4random();
	NSError *why = nil;

	printf("device: %s, %d shaders of each kind\n", dev.name.UTF8String, n);
	MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:256 height:256 mipmapped:NO];
	td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead, td.storageMode = MTLStorageModePrivate;
	id<MTLTexture> target = [dev newTextureWithDescriptor:td], image = [dev newTextureWithDescriptor:td];
	id<MTLBuffer> data = [dev newBufferWithLength:4096 options:0];
	for (int large = 0; large < 2; large++) {
		double lib[256], render[256], draw[256], compute[256], again[256];
		for (int i = 0; i < n && i < 256; i++, salt += 7) {
			double t = now();
			id<MTLLibrary> l = [dev newLibraryWithSource:source(large, salt) options:nil error:&why];
			lib[i] = now() - t;
			if (!l) { printf("no library: %s\n", why.description.UTF8String); return 1; }
			MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
			d.vertexFunction = [l newFunctionWithName:@"v"], d.fragmentFunction = [l newFunctionWithName:@"f"];
			d.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
			t = now();
			id<MTLRenderPipelineState> p = [dev newRenderPipelineStateWithDescriptor:d error:&why];
			render[i] = now() - t;
			t = now();
			id<MTLComputePipelineState> c = [dev newComputePipelineStateWithFunction:[l newFunctionWithName:@"k"] error:&why];
			compute[i] = now() - t;
			if (!p || !c) { printf("no pipeline: %s\n", why.description.UTF8String); return 1; }
			t = now();
			id<MTLCommandBuffer> cb = [q commandBuffer];
			MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
			pass.colorAttachments[0].texture = target, pass.colorAttachments[0].loadAction = MTLLoadActionClear;
			id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:pass];
			[e setRenderPipelineState:p];
			[e setVertexBuffer:data offset:0 atIndex:0], [e setFragmentBuffer:data offset:0 atIndex:0];
			for (int k = 0; k < 3; k++)
				[e setFragmentTexture:image atIndex:k];
			[e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
			[e endEncoding], [cb commit], [cb waitUntilCompleted];
			draw[i] = now() - t;
			if (cb.error) { printf("draw: %s\n", cb.error.description.UTF8String); return 1; }
			t = now();
			p = [dev newRenderPipelineStateWithDescriptor:d error:&why];
			again[i] = now() - t;
		}
		const char *const kind = large ? "large" : "small";
		char what[64];
		snprintf(what, sizeof what, "%s: library from source", kind), say(what, lib, n);
		snprintf(what, sizeof what, "%s: render pipeline", kind), say(what, render, n);
		snprintf(what, sizeof what, "%s: its first draw", kind), say(what, draw, n);
		snprintf(what, sizeof what, "%s: compute pipeline", kind), say(what, compute, n);
		snprintf(what, sizeof what, "%s: render pipeline again", kind), say(what, again, n);
	}
	// A level loads: 64 large pipelines from all threads, and as many asked for with completion handlers from one
	{
		NSMutableArray<MTLRenderPipelineDescriptor *> *all = [NSMutableArray array];
		for (int i = 0; i < 128; i++, salt += 7) {
			id<MTLLibrary> l = [dev newLibraryWithSource:source(1, salt) options:nil error:&why];
			MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
			d.vertexFunction = [l newFunctionWithName:@"v"], d.fragmentFunction = [l newFunctionWithName:@"f"];
			d.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
			[all addObject:d];
		}
		__block int32_t bad = 0;
		double t = now();
		dispatch_apply(64, DISPATCH_APPLY_AUTO, ^(size_t i) {
			if (![dev newRenderPipelineStateWithDescriptor:all[i] error:nil])
				OSAtomicIncrement32(&bad);
		});
		printf("64 pipelines from all threads      %7.1f ms\n", now() - t);
		dispatch_group_t group = dispatch_group_create();
		t = now();
		for (int i = 64; i < 128; i++) {
			dispatch_group_enter(group);
			[dev newRenderPipelineStateWithDescriptor:all[i] completionHandler:^(id<MTLRenderPipelineState> p, NSError *error) {
				if (!p || error)
					OSAtomicIncrement32(&bad);
				dispatch_group_leave(group);
			}];
		}
		const double asked = now() - t;
		dispatch_group_wait(group, DISPATCH_TIME_FOREVER);
		printf("64 with completion handlers        %7.1f ms, the calls %.1f\n", now() - t, asked);
		if (bad) { printf("%d without a pipeline\n", bad); return 1; }
	}
	return 0;
} }
