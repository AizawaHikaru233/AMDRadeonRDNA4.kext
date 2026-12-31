/*
 * shader-validation-probe.m
 * AMDRadeonRDNA4
 *
 * Shader validation (MTL_SHADER_VALIDATION=1, which it starts itself again with): accesses outside of buffers are left out, a load gives 0, and
 * the command buffer's logs say what, by how much and where in the source, as on an M5. So are accesses to null textures.
 *   clang -fobjc-arc -framework Metal -framework Foundation test/shader-validation-probe.m -o shader-validation-probe
 *
 * Without the checks its programs would write where they should not: the first reads just past a buffer's end, in the same page, and the others
 * run only if that was seen.
 */
#import <Metal/Metal.h>
#include <crt_externs.h>
#include <spawn.h>
#include <sys/wait.h>

static NSString *const source = @R"(#include <metal_stdlib>
using namespace metal;
#define ARGS device uint *a [[buffer(0)]], device uint *o [[buffer(1)]], uint i [[thread_position_in_grid]]
struct In { device uint *p; constant uint *c; };
constant uint table[4] = {1, 2, 3, 4};
kernel void near(ARGS) { o[i] = a[16] + 7; }
kernel void store(ARGS) { a[i + 4096] = i; o[i] = 5; }
kernel void load(ARGS) { o[i] = a[i + 4096] + 7; }
kernel void before(ARGS) { o[i] = a[int(i) - 8] + 7; }
kernel void constants(constant uint *a [[buffer(0)]], device uint *o [[buffer(1)]], uint i [[thread_position_in_grid]]) { o[i] = a[i + 4096] + 7; }
kernel void pointer(constant In &a [[buffer(0)]], device uint *o [[buffer(1)]], uint i [[thread_position_in_grid]]) { o[i] = a.p[i + 4096] + 7; }
kernel void atomic(device atomic_uint *a [[buffer(0)]], device uint *o [[buffer(1)]], uint i [[thread_position_in_grid]]) {
	o[i] = atomic_fetch_add_explicit(a + i + 4096, 1, memory_order_relaxed) + 7; }
kernel void group(ARGS, threadgroup uint *t [[threadgroup(0)]]) {
	t[i] = i; threadgroup_barrier(mem_flags::mem_threadgroup);
	o[i] = t[i + 4097] + 7; }
kernel void packed(device packed_uint3 *a [[buffer(0)]], device uint *o [[buffer(1)]], uint i [[thread_position_in_grid]]) {
	uint3 v = a[5]; o[i] = v.x + v.y + v.z + 7; }
kernel void unbound(device uint *a [[buffer(2)]], device uint *o [[buffer(1)]], uint i [[thread_position_in_grid]]) { o[i] = a[i] + 7; }
static void deep(device uint *q, uint i) { q[i + 4096] = 3; }
kernel void inlined(ARGS) { deep(a, i);
	o[i] = 5; }
__attribute__((noinline)) static void far(device uint *q, uint i) { q[i + 4096] = 3; }
kernel void called(ARGS) { far(a, i);
	o[i] = 5; }
kernel void fine(ARGS) { uint n = 0; for (device uint *p = a; p < a + 16; p++) n += *p; o[i] = n + a[15] + table[i & 3] * 0 + 5; }
kernel void half_of(ARGS) { if (i > 1) a[i + 4096] = 1; else a[i] = 9; o[i] = a[i] + 1; }
struct V { float4 p [[position]]; };
vertex V corners(uint i [[vertex_id]], device const float *v [[buffer(0)]], constant uint &n [[buffer(1)]]) {
	return {float4(i == 1 ? 3 : -1, i == 2 ? 3 : -1, 0, 1 + v[i + n])}; }
fragment float4 colour(V in [[stage_in]], device uint *a [[buffer(0)]], constant uint &n [[buffer(1)]]) {
	a[uint(in.p.x) + n] = 1; return float4(0, 1, 0, 1); }
#define OUT device uint *o [[buffer(1)]], uint i [[thread_position_in_grid]]
struct Tex { texture2d<float> t; };
kernel void sampled(texture2d<float> t [[texture(0)]], OUT) { o[i] = t.sample(sampler(), float2(0.5)).x + 7; }
kernel void written(texture2d<float, access::write> t [[texture(0)]], OUT) { t.write(1, uint2(i)); o[i] = 5; }
kernel void sized(texture2d<float> t [[texture(0)]], OUT) { o[i] = t.get_width() + 7; }
kernel void inbuffer(constant Tex &a [[buffer(0)]], OUT) { o[i] = a.t.read(uint2(i)).x + 7; }
kernel void bound(texture2d<float> t [[texture(1)]], OUT) { o[i] = t.read(uint2(i + 99, 0)).x + t.sample(sampler(), 1).x + is_null_texture(t) + 7; }
kernel void past(array<texture2d<float>, 4> t [[texture(1)]], OUT) { o[i] = t[i + 9].read(uint2(0)).x + 7; }
)";

typedef struct { const char *name; int offset; const char *what, *function; int line, column; uint32_t o[4]; } Case;   // offset -1: nothing to report, -2: a null texture
static const Case cases[] = {
	{ "near", 64, "device load", "near", 6, 33, { 7, 7, 7, 7 } },
	{ "store", 16384, "device store", "store", 7, 39, { 5, 5, 5, 5 } },
	{ "load", 16384, "device load", "load", 8, 33, { 7, 7, 7, 7 } },
	{ "before", -32, "device load", "before", 9, 35, { 7, 7, 7, 7 } },
	{ "constants", 16384, "device load", "constants", 10, 130, { 7, 7, 7, 7 } },
	{ "pointer", 16384, "device load", "pointer", 11, 126, { 7, 7, 7, 7 } },
	{ "atomic", 16384, "device store", "atomic", 13, 9, { 7, 7, 7, 7 } },
	{ "group", 16388, "threadgroup load", "group", 16, 9, { 7, 7, 7, 7 } },
	{ "packed", 64, "device load", "packed", 18, 12, { 7, 7, 7, 7 } },
	{ "unbound", 0, "device load", "unbound", 19, 126, { 7, 7, 7, 7 } },
	{ "inlined", 16384, "device store", "deep", 20, 56, { 5, 5, 5, 5 } },
	{ "called", 16384, "device store", "far", 23, 81, { 5, 5, 5, 5 } },
	{ "fine", -1, "", "", 0, 0, { 5, 5, 5, 5 } },
	{ "half_of", 16392, "device store", "half_of", 27, 52, { 10, 10, 1, 1 } },
	{ "sampled", -2, "", "sampled", 35, 72, { 7, 7, 7, 7 } },
	{ "written", -2, "", "written", 36, 80, { 5, 5, 5, 5 } },
	{ "sized", -2, "", "sized", 37, 70, { 7, 7, 7, 7 } },
	{ "inbuffer", -2, "", "inbuffer", 38, 71, { 7, 7, 7, 7 } },
	{ "bound", -1, "", "", 0, 0, { 7, 7, 7, 7 } },
	{ "past", -2, "", "past", 40, 86, { 7, 7, 7, 7 } },
};

// Whether the logs have what the case has. The threads' order is not fixed: any of the first four's offset.
static int check(id<MTLCommandBuffer> b, const Case *c, const char *kernel)
{
	int count = 0, right = 0;
	for (id<MTLFunctionLog> log in b.logs) {
		id<MTLFunctionLogDebugLocation> at = log.debugLocation;
		NSString *text = [log description];
		if (getenv("VERBOSE"))
			printf("    %s\n    enc %s fn %s loc %s %s:%lu:%lu\n", text.UTF8String, log.encoderLabel.UTF8String, log.function.name.UTF8String, at.functionName.UTF8String,
			       at.URL.absoluteString.UTF8String, (unsigned long)at.line, (unsigned long)at.column);
		count++;
		int said = c->offset == -2 && [text hasPrefix:@"Null texture access executing kernel function: "];
		for (int thread = 0; c->offset != -2 && thread < 4; thread++)
			said |= [text hasPrefix:[NSString stringWithFormat:@"Invalid %s at offset %llu, ", c->what, (unsigned long long)(int64_t)(c->offset + 4 * thread)]];
		right += said && log.type == MTLFunctionLogTypeValidation && [log.encoderLabel isEqual:@"the encoder"] && [log.function.name isEqual:@(kernel)] &&
		         [at.functionName isEqual:@(c->function)] && at.line == c->line && (!c->column || at.column == c->column) && [at.URL.path hasSuffix:@"program_source"];
	}
	return c->offset == -1 ? !count : right > 0;
}

int main(int argc, char **argv)
{
	if (!getenv("MTL_SHADER_VALIDATION")) {   // read when Metal is loaded
		setenv("MTL_SHADER_VALIDATION", "1", 1);
		pid_t child;
		int status = 0;
		if (posix_spawnp(&child, argv[0], NULL, NULL, argv, *_NSGetEnviron()) || waitpid(child, &status, 0) < 0)
			return perror(argv[0]), 2;
		return WIFEXITED(status) ? WEXITSTATUS(status) : 2;
	}
	if (!atoi(getenv("MTL_SHADER_VALIDATION")))
		return puts("shader validation is off: nothing run"), 2;
	@autoreleasepool {
		id<MTLDevice> d = MTLCreateSystemDefaultDevice();
		NSError *e = nil;
		id<MTLLibrary> l = [d newLibraryWithSource:source options:nil error:&e];
		if (!l)
			return printf("library: %s\n", e.description.UTF8String), 2;
		id<MTLCommandQueue> q = [d newCommandQueue];
		int wrong = 0, run = 0;
		for (size_t n = 0; n < sizeof cases / sizeof *cases; n++, run++) {
			const Case *c = &cases[n];
			id<MTLComputePipelineState> p = [d newComputePipelineStateWithFunction:[l newFunctionWithName:@(c->name)] error:&e];
			if (!p)
				return printf("%s: %s\n", c->name, e.description.UTF8String), 2;
			id<MTLBuffer> a = [d newBufferWithLength:64 options:0], o = [d newBufferWithLength:64 options:0];
			a.label = @"the buffer";
			id<MTLCommandBuffer> b = [q commandBuffer];
			id<MTLComputeCommandEncoder> x = [b computeCommandEncoder];
			[x setComputePipelineState:p];
			[x setBuffer:a offset:0 atIndex:0], [x setBuffer:o offset:0 atIndex:1];
			if (!strcmp(c->name, "pointer")) {
				const uint64_t in[2] = { a.gpuAddress, a.gpuAddress };
				[x useResource:a usage:MTLResourceUsageRead], [x setBytes:in length:sizeof in atIndex:0];
			}
			for (int slot = 1; slot < 5 && (!strcmp(c->name, "past") || (!strcmp(c->name, "bound") && slot == 1)); slot++)
				[x setTexture:[d newTextureWithDescriptor:[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:4 height:4 mipmapped:NO]] atIndex:slot];
			if (!strcmp(c->name, "group"))
				[x setThreadgroupMemoryLength:64 atIndex:0];
			[x dispatchThreads:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(4, 1, 1)];
			x.label = @"the encoder";
			[x endEncoding], [b commit], [b waitUntilCompleted];
			const uint32_t *got = o.contents;
			const int right = check(b, c, c->name) && !memcmp(got, c->o, sizeof c->o) && b.status == MTLCommandBufferStatusCompleted;
			if (!right)
				wrong++, printf("%s: WRONG: %u %u %u %u, %lu logs, status %ld\n", c->name, got[0], got[1], got[2], got[3], (unsigned long)[(id)b.logs count], (long)b.status);
			if (!n && !right)
				return puts("the checks do not work here: the others are not run"), 1;
		}
		// a draw's two functions
		MTLRenderPipelineDescriptor *pd = [MTLRenderPipelineDescriptor new];
		pd.vertexFunction = [l newFunctionWithName:@"corners"], pd.fragmentFunction = [l newFunctionWithName:@"colour"];
		pd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
		id<MTLRenderPipelineState> rp = [d newRenderPipelineStateWithDescriptor:pd error:&e];
		if (!rp)
			return printf("draw: %s\n", e.description.UTF8String), 2;
		MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:4 height:4 mipmapped:NO];
		td.usage = MTLTextureUsageRenderTarget;
		id<MTLTexture> t = [d newTextureWithDescriptor:td];
		id<MTLBuffer> a = [d newBufferWithLength:4000 options:0], pixels = [d newBufferWithLength:4096 options:0];
		for (uint32_t n = 1000; n <= 100000; n *= 100) {   // just past its end, in the same page; far from it only if that was seen
			id<MTLCommandBuffer> b = [q commandBuffer];
			MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
			pass.colorAttachments[0].texture = t, pass.colorAttachments[0].loadAction = MTLLoadActionClear, pass.colorAttachments[0].storeAction = MTLStoreActionStore;
			id<MTLRenderCommandEncoder> r = [b renderCommandEncoderWithDescriptor:pass];
			r.label = @"the encoder";
			[r setRenderPipelineState:rp], [r setVertexBuffer:a offset:0 atIndex:0], [r setFragmentBuffer:a offset:0 atIndex:0];
			[r setVertexBytes:&n length:4 atIndex:1], [r setFragmentBytes:&n length:4 atIndex:1];
			[r drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3], [r endEncoding];
			id<MTLBlitCommandEncoder> blit = [b blitCommandEncoder];
			[blit copyFromTexture:t sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(4, 4, 1) toBuffer:pixels
			    destinationOffset:0 destinationBytesPerRow:256 destinationBytesPerImage:1024];
			[blit endEncoding], [b commit], [b waitUntilCompleted];
			const Case vertex = { "", (int)n * 4, "device load", "corners", 30, 58 }, fragment = { "", (int)n * 4, "device store", "colour", 32, 22 };
			const uint32_t pixel = *(const uint32_t *)pixels.contents;
			const int v = check(b, &vertex, "corners"), f = check(b, &fragment, "colour");
			run++;
			if (!v || !f || pixel != 0xff00ff00) {
				wrong++, printf("draw past %u: WRONG: vertex %d, fragment %d, pixel %08x\n", n, v, f, pixel);
				if (n == 1000)
					return puts("the checks do not work in a draw: the other is not run"), 1;
			}
		}
		printf("shader-validation-probe: %d of %d wrong on %s\n", wrong, run, d.name.UTF8String);
		return wrong != 0;
	}
}
