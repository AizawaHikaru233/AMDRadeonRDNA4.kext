// async-queue-probe: several command queues at once against the CPU's results: compute and render queues that share memory, events in both
// directions, a queue's own order, threads, uploads between command buffers, command buffers that are never committed. Meant for
// RDNA4_ASYNC=1 and 2 (compute on a queue of the card beside the draws); without it everything runs on the gfx ring and must be as right.
// Every shader's index is below its buffer's size whatever it reads; no dispatch takes more than some milliseconds.
// Arguments: the cases to run (numbers), none: 1 to 16. 20 makes a command buffer fail on purpose. Exit 1 when a case is wrong.
//
//   clang -arch x86_64 -mmacosx-version-min=13.0 -fobjc-arc -framework Metal -framework Foundation test/async-queue-probe.m -o async-queue-probe
#import <Metal/Metal.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static NSString *const kSource = @"#include <metal_stdlib>\n"
"using namespace metal;\n"
"constant uint kWords = 4096;\n"
"struct P { uint seed, rounds; };\n"
"static uint hard(uint v, uint n) { for (uint i = 0; i < n; i++) v = v * 1664525u + 1013904223u; return v; }\n"
"kernel void mixed(uint k [[thread_position_in_grid]], constant P &p [[buffer(0)]], device const uint *x [[buffer(1)]], device uint *y [[buffer(2)]]) {\n"
"  if (k < kWords) y[k] = hard(x[k] + p.seed + k, min(p.rounds, 20000u)); }\n"
"kernel void add(uint k [[thread_position_in_grid]], constant P &p [[buffer(0)]], device uint *y [[buffer(2)]]) { if (k < kWords) y[k] = y[k] * 3 + p.seed; }\n"
"kernel void from_texture(uint2 k [[thread_position_in_grid]], texture2d<float> t [[texture(0)]], device uint *y [[buffer(2)]]) {\n"
"  if (k.x < 64 && k.y < 64) y[k.y * 64 + k.x] = pack_float_to_unorm4x8(t.read(k)); }\n"
"kernel void to_texture(uint2 k [[thread_position_in_grid]], constant P &p [[buffer(0)]], texture2d<float, access::write> t [[texture(0)]]) {\n"
"  if (k.x < 64 && k.y < 64) t.write(unpack_unorm4x8_to_float(hard(p.seed + k.y * 64 + k.x, min(p.rounds, 20000u))), k); }\n"
// 2 KiB and more of threadgroup memory and 2^21 threads: the driver's large kernels
"kernel void large(uint k [[thread_position_in_grid]], uint l [[thread_index_in_threadgroup]], uint g [[threadgroup_position_in_grid]],\n"
"  constant P &p [[buffer(0)]], device uint *y [[buffer(2)]], threadgroup uint *s [[threadgroup(0)]]) {\n"
"  s[l & 63] = hard(p.seed + k, 16); threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"  if (g < kWords && (l & 63) == 0) { uint sum = 0; for (uint i = 0; i < 64; i++) sum += s[i]; y[g] = sum; } }\n"
"vertex float4 cover(uint v [[vertex_id]]) { return float4(float2(v & 1, v >> 1 & 1) * 4 - 1, 0, 1); }\n"
"static uint at(float4 p) { return min(uint(p.y), 63u) * 64 + min(uint(p.x), 63u); }\n"
"fragment float4 from_buffer(float4 p [[position]], constant P &c [[buffer(0)]], device const uint *x [[buffer(1)]]) {\n"
"  return unpack_unorm4x8_to_float(hard(x[at(p)] + c.seed + at(p), min(c.rounds, 20000u))); }\n"
"fragment float4 copy(float4 p [[position]], texture2d<float> t [[texture(0)]]) { return t.read(min(uint2(p.xy), uint2(63))); }\n";

typedef struct { uint32_t seed, rounds; } P;
enum { kWords = 4096, kSide = 64 };
static id<MTLDevice> gDevice;
static NSMutableDictionary *gPipes;
static atomic_int gWrong, gChecks;

static uint32_t hard(uint32_t v, uint32_t n) { for (uint32_t i = 0; i < n; i++) v = v * 1664525u + 1013904223u; return v; }
static id<MTLBuffer> words(MTLResourceOptions options)
{
	id<MTLBuffer> b = [gDevice newBufferWithLength:4 * kWords options:options];
	if (options == MTLResourceStorageModeShared)
		memset(b.contents, 0, b.length);
	return b;
}
static id<MTLTexture> picture(void)
{
	MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:kSide height:kSide mipmapped:NO];
	d.storageMode = MTLStorageModePrivate;
	d.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
	return [gDevice newTextureWithDescriptor:d];
}
static void dispatch(id<MTLComputeCommandEncoder> e, NSString *name, P p, id<MTLBuffer> x, id<MTLBuffer> y, id<MTLTexture> t)
{
	[e setComputePipelineState:gPipes[name]];
	[e setBytes:&p length:sizeof p atIndex:0];
	if (x)
		[e setBuffer:x offset:0 atIndex:1];
	if (y)
		[e setBuffer:y offset:0 atIndex:2];
	if (t)
		[e setTexture:t atIndex:0];
	if ([name isEqual:@"large"]) {
		[e setThreadgroupMemoryLength:4096 atIndex:0];
		[e dispatchThreadgroups:MTLSizeMake(1u << 15, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
	} else {
		[e dispatchThreads:t ? MTLSizeMake(kSide, kSide, 1) : MTLSizeMake(kWords, 1, 1) threadsPerThreadgroup:t ? MTLSizeMake(8, 8, 1) : MTLSizeMake(64, 1, 1)];
	}
}
static void compute(id<MTLCommandBuffer> c, NSString *name, P p, id<MTLBuffer> x, id<MTLBuffer> y, id<MTLTexture> t)
{
	id<MTLComputeCommandEncoder> e = [c computeCommandEncoder];
	dispatch(e, name, p, x, y, t);
	[e endEncoding];
}
static void render(id<MTLCommandBuffer> c, NSString *name, P p, id<MTLBuffer> x, id<MTLTexture> from, id<MTLTexture> into)
{
	MTLRenderPassDescriptor *d = [MTLRenderPassDescriptor new];
	d.colorAttachments[0].texture = into;
	d.colorAttachments[0].loadAction = MTLLoadActionClear;
	d.colorAttachments[0].storeAction = MTLStoreActionStore;
	id<MTLRenderCommandEncoder> e = [c renderCommandEncoderWithDescriptor:d];
	[e setRenderPipelineState:gPipes[name]];
	[e setFragmentBytes:&p length:sizeof p atIndex:0];
	if (x)
		[e setFragmentBuffer:x offset:0 atIndex:1];
	if (from)
		[e setFragmentTexture:from atIndex:0];
	[e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
	[e endEncoding];
}
static void fetch(id<MTLCommandBuffer> c, id<MTLTexture> t, id<MTLBuffer> into)
{
	id<MTLBlitCommandEncoder> b = [c blitCommandEncoder];
	[b copyFromTexture:t sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(kSide, kSide, 1) toBuffer:into
	    destinationOffset:0 destinationBytesPerRow:4 * kSide destinationBytesPerImage:4 * kWords];
	[b endEncoding];
}
static void finish(id<MTLCommandBuffer> c, const char *what)
{
	[c waitUntilCompleted];
	atomic_fetch_add(&gChecks, 1);
	if (c.status != MTLCommandBufferStatusCompleted) {
		atomic_fetch_add(&gWrong, 1);
		printf("  %s: status %lu, %s\n", what, (unsigned long)c.status, c.error.localizedDescription.UTF8String ?: "no error");
	}
}
static void same(id<MTLBuffer> got, uint32_t (^want)(uint32_t), const char *what)
{
	const uint32_t *g = got.contents;
	uint32_t bad = 0, first = 0;
	for (uint32_t k = 0; k < kWords; k++)
		if (g[k] != want(k) && !bad++)
			first = k;
	atomic_fetch_add(&gChecks, 1);
	if (bad) {
		atomic_fetch_add(&gWrong, 1);
		printf("  %s: %u of %d words wrong, the first %u: 0x%08x, not 0x%08x\n", what, bad, kWords, first, g[first], want(first));
	}
}
static void yes(BOOL ok, const char *what)
{
	atomic_fetch_add(&gChecks, 1);
	if (!ok)
		atomic_fetch_add(&gWrong, 1), printf("  %s\n", what);
}
static id<MTLCommandQueue> queue(void) { return [gDevice newCommandQueue]; }

static void oneQueue(void)   // 40 command buffers, each on what the one before left
{
	id<MTLCommandQueue> q = queue();
	id<MTLBuffer> y = words(MTLResourceStorageModeShared);
	id<MTLCommandBuffer> last = nil;
	for (uint32_t i = 0; i < 40; i++) {
		last = [q commandBuffer];
		compute(last, @"add", (P) { i, 0 }, nil, y, nil);
		[last commit];
	}
	finish(last, "the last of 40");
	uint32_t v = 0;
	for (uint32_t i = 0; i < 40; i++)
		v = v * 3 + i;
	same(y, ^(uint32_t k) { return v; }, "40 on one buffer");
}
static void apart(void)   // a render and a compute queue that share nothing
{
	id<MTLCommandQueue> qr = queue(), qc = queue();
	id<MTLBuffer> x = words(MTLResourceStorageModeShared), r[12], y[12];
	id<MTLCommandBuffer> cr[12], cc[12];
	for (int i = 0; i < 12; i++) {
		r[i] = words(MTLResourceStorageModeShared), y[i] = words(MTLResourceStorageModeShared);
		id<MTLTexture> t = picture();
		cr[i] = [qr commandBuffer];
		render(cr[i], @"from_buffer", (P) { 7 + i, 3000 }, x, nil, t);
		fetch(cr[i], t, r[i]);
		[cr[i] commit];
		cc[i] = [qc commandBuffer];
		compute(cc[i], @"mixed", (P) { 70 + i, 20000 }, x, y[i], nil);
		[cc[i] commit];
	}
	for (int i = 0; i < 12; i++) {
		finish(cr[i], "render"), finish(cc[i], "compute");
		same(r[i], ^(uint32_t k) { return hard(7 + i + k, 3000); }, "rendered");
		same(y[i], ^(uint32_t k) { return hard(70 + i + k, 20000); }, "computed");
	}
}
static void computeThenRender(id<MTLEvent> event, BOOL texture)
{
	id<MTLCommandQueue> qr = queue(), qc = queue();
	id<MTLBuffer> x = words(MTLResourceStorageModeShared), y = words(MTLResourceStorageModePrivate), r[10];
	id<MTLTexture> t = picture(), u = picture();
	id<MTLCommandBuffer> last[10];
	for (uint32_t i = 0; i < 10; i++) {
		id<MTLCommandBuffer> c = [qc commandBuffer], d = last[i] = [qr commandBuffer];
		if (i)
			[c encodeWaitForEvent:event value:2 * i];   // (the render before has read it)
		if (texture)
			compute(c, @"to_texture", (P) { 5 * i, 20000 }, nil, nil, u);
		else
			compute(c, @"mixed", (P) { 5 * i, 20000 }, x, y, nil);
		[c encodeSignalEvent:event value:2 * i + 1];
		[d encodeWaitForEvent:event value:2 * i + 1];
		render(d, texture ? @"copy" : @"from_buffer", (P) { i, 10 }, texture ? nil : y, texture ? u : nil, t);
		fetch(d, t, r[i] = words(MTLResourceStorageModeShared));
		[d encodeSignalEvent:event value:2 * i + 2];
		if (i & 1)
			[d commit], [c commit];   // (the one that waits first)
		else
			[c commit], [d commit];
	}
	for (uint32_t i = 0; i < 10; i++) {
		finish(last[i], "the render");
		same(r[i], ^(uint32_t k) { const uint32_t v = hard(5 * i + k, 20000); return texture ? v : hard(v + i + k, 10); }, "rendered of what was computed");
	}
}
static void renderThenCompute(void)
{
	id<MTLCommandQueue> qr = queue(), qc = queue();
	id<MTLEvent> event = [gDevice newEvent];
	id<MTLBuffer> x = words(MTLResourceStorageModeShared), y[10];
	id<MTLCommandBuffer> last[10];
	for (uint32_t i = 0; i < 10; i++) {
		id<MTLTexture> t = picture();
		id<MTLCommandBuffer> d = [qr commandBuffer], c = last[i] = [qc commandBuffer];
		render(d, @"from_buffer", (P) { 9 * i, 20000 }, x, nil, t);
		[d encodeSignalEvent:event value:i + 1];
		[c encodeWaitForEvent:event value:i + 1];
		compute(c, @"from_texture", (P) {}, nil, y[i] = words(MTLResourceStorageModeShared), t);
		if (i & 1)
			[c commit], [d commit];
		else
			[d commit], [c commit];
	}
	for (uint32_t i = 0; i < 10; i++) {
		finish(last[i], "the compute");
		same(y[i], ^(uint32_t k) { return hard(9 * i + k, 20000); }, "computed of what was rendered");
	}
}
static void fromTheCpu(void)   // the CPU signals what a compute queue waits for; another queue goes on meanwhile
{
	id<MTLCommandQueue> qa = queue(), qb = queue();
	id<MTLSharedEvent> event = [gDevice newSharedEvent];
	id<MTLBuffer> y = words(MTLResourceStorageModeShared), z = words(MTLResourceStorageModeShared);
	id<MTLCommandBuffer> a = [qa commandBuffer], b = [qb commandBuffer];
	[a encodeWaitForEvent:event value:1];
	compute(a, @"add", (P) { 3, 0 }, nil, y, nil);
	[a encodeSignalEvent:event value:2];
	[a commit];
	compute(b, @"add", (P) { 4, 0 }, nil, z, nil);
	[b commit];
	finish(b, "beside one that waits");
	yes(a.status < MTLCommandBufferStatusCompleted && event.signaledValue == 0, "it ran before the CPU's signal");
	((uint32_t *)y.contents)[5] = 100;   // (written before the signal: the kernel has to see it)
	event.signaledValue = 1;
	finish(a, "after the CPU's signal");
	yes(event.signaledValue == 2, "its own signal is missing");
	same(y, ^(uint32_t k) { return k == 5 ? 303u : 3u; }, "what the CPU wrote before its signal");
	same(z, ^(uint32_t k) { return 4u; }, "beside");
}
static void threads(void)   // eight threads, four queues, own results of one shared input
{
	enum { kThreads = 8, kEach = 12 };
	id<MTLCommandQueue> __strong *q = (id<MTLCommandQueue> __strong *)calloc(4, sizeof *q);
	for (int i = 0; i < 4; i++)
		q[i] = queue();
	id<MTLBuffer> x = words(MTLResourceStorageModeShared);
	for (uint32_t k = 0; k < kWords; k++)
		((uint32_t *)x.contents)[k] = k * k;
	dispatch_apply(kThreads, dispatch_get_global_queue(0, 0), ^(size_t n) {
		for (uint32_t i = 0; i < kEach; i++) @autoreleasepool {
			const uint32_t seed = (uint32_t)n * 100 + i;
			id<MTLBuffer> y = words(MTLResourceStorageModeShared);
			id<MTLCommandBuffer> c = [q[(n + i) & 3] commandBuffer];
			const BOOL draws = (n ^ i) & 1;
			if (draws) {
				id<MTLTexture> t = picture();
				render(c, @"from_buffer", (P) { seed, 500 }, x, nil, t);
				fetch(c, t, y);
			} else {
				compute(c, @"mixed", (P) { seed, 5000 }, x, y, nil);
			}
			[c commit];
			finish(c, "a thread's");
			same(y, ^(uint32_t k) { return hard(k * k + seed + k, draws ? 500 : 5000); }, draws ? "a thread's draw" : "a thread's kernel");
		}
	});
	for (int i = 0; i < 4; i++)
		q[i] = nil;
	free(q);
}
static void tracked(void)   // two queues on one buffer, in commit order, without an event: more than Metal says, but apps got it here so far
{
	id<MTLCommandQueue> qr = queue(), qc = queue();
	id<MTLBuffer> y = words(MTLResourceStorageModeShared), r[8];
	id<MTLCommandBuffer> c, d[8];
	id<MTLTexture> t = picture();
	for (uint32_t i = 0; i < 8; i++) {
		c = [qc commandBuffer];
		compute(c, @"add", (P) { i + 1, 0 }, nil, y, nil);
		[c commit];
		[c waitUntilScheduled];
		d[i] = [qr commandBuffer];
		render(d[i], @"from_buffer", (P) { 0, 0 }, y, nil, t);
		fetch(d[i], t, r[i] = words(MTLResourceStorageModeShared));
		[d[i] commit];
		[d[i] waitUntilScheduled];
	}
	uint32_t v = 0;
	for (uint32_t i = 0; i < 8; i++) {
		finish(d[i], "render of a shared buffer");
		v = v * 3 + i + 1;
		const uint32_t now = v;
		same(r[i], ^(uint32_t k) { return now + k; }, "a shared buffer in commit order");
	}
}
static void mixedQueue(void)   // one queue: compute, render, compute, ...
{
	id<MTLCommandQueue> q = queue();
	id<MTLBuffer> y = words(MTLResourceStorageModeShared), z = words(MTLResourceStorageModeShared);
	id<MTLTexture> t = picture();
	id<MTLCommandBuffer> c = nil;
	for (uint32_t i = 0; i < 12; i++) {
		c = [q commandBuffer];
		compute(c, @"mixed", (P) { i, 300 }, z, y, nil);
		[c commit];
		c = [q commandBuffer];
		render(c, @"from_buffer", (P) { 1, 3 }, y, nil, t);
		[c commit];
		c = [q commandBuffer];
		compute(c, @"from_texture", (P) {}, nil, z, t);
		[c commit];
	}
	finish(c, "the last");
	same(z, ^(uint32_t k) { uint32_t v = 0; for (uint32_t i = 0; i < 12; i++) v = hard(hard(v + i + k, 300) + 1 + k, 3); return v; }, "a queue of both kinds");
}
static void handlers(void)   // a queue's handlers in its order, whichever way its command buffers went
{
	id<MTLCommandQueue> q = queue();
	NSMutableArray *order = [NSMutableArray array];
	id<MTLBuffer> x = words(MTLResourceStorageModeShared);
	id<MTLCommandBuffer> c = nil;
	for (int i = 0; i < 30; i++) {
		c = [q commandBuffer];
		if (i % 5 == 3)
			render(c, @"from_buffer", (P) { 1, 10 }, x, nil, picture());
		else
			compute(c, @"mixed", (P) { i, i % 5 ? 10 : 20000 }, x, words(MTLResourceStorageModeShared), nil);
		[c addCompletedHandler:^(id<MTLCommandBuffer> done) { @synchronized(order) { [order addObject:@(i)]; } }];
		[c commit];
	}
	finish(c, "the last");
	BOOL ok = order.count == 30;
	for (NSUInteger i = 0; ok && i < 30; i++)
		ok = [order[i] unsignedIntegerValue] == i;
	yes(ok, "handlers out of order");
}
static void uploads(void)   // what the CPU writes before a commit, of memory the other queue's next command buffer reads
{
	id<MTLCommandQueue> qr = queue(), qc = queue();
	for (uint32_t i = 0; i < 24; i++) @autoreleasepool {
		const MTLResourceOptions options = i < 12 ? MTLResourceStorageModeShared : MTLResourceStorageModeManaged;   // (managed: copied into the card's memory)
		id<MTLBuffer> a = words(options), b = words(options), y = words(MTLResourceStorageModeShared),
		              r = words(MTLResourceStorageModeShared);
		id<MTLTexture> t = picture();
		for (uint32_t k = 0; k < kWords; k++)
			((uint32_t *)a.contents)[k] = i * 1000 + k, ((uint32_t *)b.contents)[k] = i * 2000 + k;
		if (options == MTLResourceStorageModeManaged)
			[a didModifyRange:NSMakeRange(0, a.length)], [b didModifyRange:NSMakeRange(0, b.length)];
		id<MTLCommandBuffer> c = [qc commandBuffer], d = [qr commandBuffer];
		compute(c, @"mixed", (P) { 1, 2000 }, a, y, nil);
		render(d, @"from_buffer", (P) { 2, 20 }, b, nil, t);
		fetch(d, t, r);
		if (i & 1)
			[c commit], [d commit];
		else
			[d commit], [c commit];
		finish(c, "compute of an upload"), finish(d, "render of an upload");
		same(y, ^(uint32_t k) { return hard(i * 1000 + k + 1 + k, 2000); }, "compute read what the CPU wrote");
		same(r, ^(uint32_t k) { return hard(i * 2000 + k + 2 + k, 20); }, "render read what the CPU wrote");
	}
}
static void large(void)   // kernels the driver gives a compute queue anyway, and draws of another queue
{
	id<MTLCommandQueue> qr = queue(), qc = queue();
	id<MTLBuffer> x = words(MTLResourceStorageModeShared), y[3], r[20];
	id<MTLCommandBuffer> c[3], d[20];
	id<MTLTexture> t = picture();
	for (uint32_t i = 0; i < 3; i++) {
		c[i] = [qc commandBuffer];
		compute(c[i], @"large", (P) { i, 0 }, nil, y[i] = words(MTLResourceStorageModeShared), nil);
		[c[i] commit];
	}
	for (uint32_t i = 0; i < 20; i++) {
		d[i] = [qr commandBuffer];
		render(d[i], @"from_buffer", (P) { i, 50 }, x, nil, t);
		fetch(d[i], t, r[i] = words(MTLResourceStorageModeShared));
		[d[i] commit];
	}
	for (uint32_t i = 0; i < 20; i++)
		finish(d[i], "a draw"), same(r[i], ^(uint32_t k) { return hard(i + k, 50); }, "a draw beside large kernels");
	for (uint32_t i = 0; i < 3; i++) {
		finish(c[i], "a large kernel");
		same(y[i], ^(uint32_t k) { uint32_t s = 0; for (uint32_t l = 0; l < 64; l++) s += hard(i + k * 64 + l, 16); return s; }, "a large kernel");
	}
}
static void uncommitted(void)   // made, encoded and dropped; and one enqueued first and committed last
{
	id<MTLCommandQueue> q = queue(), other = queue();
	id<MTLEvent> event = [gDevice newEvent];
	id<MTLBuffer> y = words(MTLResourceStorageModeShared);
	for (int i = 0; i < 80; i++) @autoreleasepool {   // (more than a queue has places for)
		id<MTLCommandBuffer> c = [q commandBuffer];
		compute(c, @"add", (P) { 1000, 0 }, nil, y, nil);
		[c encodeSignalEvent:event value:99];
	}
	id<MTLCommandBuffer> first = [q commandBuffer], second = [q commandBuffer], beside = [other commandBuffer];
	[first enqueue];
	compute(second, @"add", (P) { 7, 0 }, nil, y, nil);
	[second commit];
	id<MTLBuffer> z = words(MTLResourceStorageModeShared);
	compute(beside, @"add", (P) { 9, 0 }, nil, z, nil);
	[beside commit];
	finish(beside, "another queue's meanwhile");
	yes(second.status < MTLCommandBufferStatusCompleted, "it overtook one enqueued before it");
	compute(first, @"add", (P) { 5, 0 }, nil, y, nil);
	[first commit];
	finish(second, "the second");
	same(y, ^(uint32_t k) { return 5u * 3 + 7; }, "in the order they were enqueued");
	same(z, ^(uint32_t k) { return 9u; }, "another queue's");
}
static void concurrent(void)   // a concurrent encoder's kernels, and after a barrier one of their results; many command buffers of them
{
	id<MTLCommandQueue> q = queue();
	id<MTLBuffer> x = words(MTLResourceStorageModeShared);
	id<MTLCommandBuffer> c[20];
	id<MTLBuffer> z[20];
	for (uint32_t i = 0; i < 20; i++) {
		id<MTLBuffer> a = words(MTLResourceStorageModePrivate), b = words(MTLResourceStorageModePrivate);
		c[i] = [q commandBuffer];
		id<MTLComputeCommandEncoder> e = [c[i] computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
		dispatch(e, @"mixed", (P) { i, 8000 }, x, a, nil);
		dispatch(e, @"mixed", (P) { i + 1, 80 }, x, b, nil);
		[e memoryBarrierWithScope:MTLBarrierScopeBuffers];
		dispatch(e, @"mixed", (P) { 2, 5 }, i & 1 ? a : b, z[i] = words(MTLResourceStorageModeShared), nil);
		[e endEncoding];
		[c[i] commit];
	}
	for (uint32_t i = 0; i < 20; i++) {
		finish(c[i], "concurrent");
		same(z[i], ^(uint32_t k) { return hard((i & 1 ? hard(i + k, 8000) : hard(i + 1 + k, 80)) + 2 + k, 5); }, "after the barrier");
	}
}
static void indirect(uint32_t groups, BOOL fails)   // counts read by the card, and a blit: these stay on the ring, between two that do not
{
	id<MTLCommandQueue> q = queue(), other = queue();
	id<MTLEvent> event = [gDevice newEvent];
	id<MTLBuffer> x = words(MTLResourceStorageModeShared), a = words(MTLResourceStorageModeShared), b = words(MTLResourceStorageModeShared),
	              z = words(MTLResourceStorageModeShared);
	const uint32_t counts[3] = { groups, fails ? groups : 1, 1 };
	id<MTLBuffer> args = [gDevice newBufferWithBytes:counts length:sizeof counts options:MTLResourceStorageModeShared];
	id<MTLCommandBuffer> c1 = [q commandBuffer], c2 = [q commandBuffer], c3 = [other commandBuffer];
	compute(c1, @"mixed", (P) { 1, 9000 }, x, a, nil);
	[c1 commit];
	id<MTLComputeCommandEncoder> e = [c2 computeCommandEncoder];
	const P p = { 2, 20 };
	[e setComputePipelineState:gPipes[@"mixed"]];
	[e setBytes:&p length:sizeof p atIndex:0];
	[e setBuffer:a offset:0 atIndex:1];
	[e setBuffer:b offset:0 atIndex:2];
	[e dispatchThreadgroupsWithIndirectBuffer:args indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
	[e endEncoding];
	[c2 encodeSignalEvent:event value:1];
	[c2 commit];
	[c3 encodeWaitForEvent:event value:1];
	compute(c3, @"mixed", (P) { 3, 0 }, fails ? a : b, z, nil);
	[c3 commit];
	finish(c1, "before"), finish(c3, "behind the indirect one");
	[c2 waitUntilCompleted];
	yes(c2.status == (fails ? MTLCommandBufferStatusError : MTLCommandBufferStatusCompleted), fails ? "no error" : "an error");
	same(z, ^(uint32_t k) { const uint32_t v = hard(1 + k, 9000); return (fails ? v : hard(v + 2 + k, 20)) + 3 + k; }, "behind an indirect dispatch");
}
static void many(void)   // 60 at once on three queues, more than the card's compute queue takes of a process
{
	id<MTLCommandQueue> q[3] = { queue(), queue(), queue() };
	id<MTLBuffer> x = words(MTLResourceStorageModeShared), y[60];
	id<MTLCommandBuffer> c[60];
	for (uint32_t i = 0; i < 60; i++) {
		c[i] = [q[i % 3] commandBuffer];
		for (uint32_t j = 0; j < 5; j++)
			compute(c[i], j ? @"add" : @"mixed", (P) { i + j, 2000 }, x, j ? y[i] : (y[i] = words(MTLResourceStorageModeShared)), nil);
		[c[i] commit];
	}
	for (uint32_t i = 0; i < 60; i++) {
		finish(c[i], "one of 60");
		same(y[i], ^(uint32_t k) { uint32_t v = hard(i + k, 2000); for (uint32_t j = 1; j < 5; j++) v = v * 3 + i + j; return v; }, "one of 60");
	}
}
static void inTheMiddle(void)   // a command buffer that signals and waits between its encoders, against another queue
{
	id<MTLCommandQueue> qa = queue(), qb = queue();
	id<MTLEvent> event = [gDevice newEvent];
	id<MTLBuffer> y = words(MTLResourceStorageModeShared);
	id<MTLCommandBuffer> a = [qa commandBuffer], b = [qb commandBuffer];
	compute(a, @"add", (P) { 1, 0 }, nil, y, nil);
	[a encodeSignalEvent:event value:1];
	[a encodeWaitForEvent:event value:2];
	compute(a, @"add", (P) { 3, 0 }, nil, y, nil);
	[a commit];
	[b encodeWaitForEvent:event value:1];
	compute(b, @"add", (P) { 2, 0 }, nil, y, nil);
	[b encodeSignalEvent:event value:2];
	[b commit];
	finish(a, "the one in two parts"), finish(b, "the one between");
	same(y, ^(uint32_t k) { return (1u * 3 + 2) * 3 + 3; }, "in turns on one buffer");
}

int main(int argc, char **argv)
{
	setvbuf(stdout, NULL, _IOLBF, 0);
	@autoreleasepool {
		gDevice = MTLCreateSystemDefaultDevice();
		NSError *why = nil;
		id<MTLLibrary> library = [gDevice newLibraryWithSource:kSource options:nil error:&why];
		if (!library)
			return printf("no device or library: %s\n", why.localizedDescription.UTF8String), 1;
		gPipes = [NSMutableDictionary dictionary];
		for (NSString *n in @[ @"mixed", @"add", @"from_texture", @"to_texture", @"large" ])
			gPipes[n] = [gDevice newComputePipelineStateWithFunction:[library newFunctionWithName:n] error:&why];
		for (NSString *n in @[ @"from_buffer", @"copy" ]) {
			MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
			d.vertexFunction = [library newFunctionWithName:@"cover"];
			d.fragmentFunction = [library newFunctionWithName:n];
			d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
			gPipes[n] = [gDevice newRenderPipelineStateWithDescriptor:d error:&why];
		}
		if (gPipes.count != 7)
			return printf("a pipeline is missing: %s\n", why.localizedDescription.UTF8String), 1;
		struct { int number; const char *name; void (^run)(void); } cases[] = {
			{ 1, "one queue", ^{ oneQueue(); } },
			{ 2, "render and compute apart", ^{ apart(); } },
			{ 3, "compute then render, MTLEvent", ^{ computeThenRender([gDevice newEvent], NO); } },
			{ 4, "compute then render, MTLSharedEvent, a texture", ^{ computeThenRender([gDevice newSharedEvent], YES); } },
			{ 5, "render then compute", ^{ renderThenCompute(); } },
			{ 6, "the CPU's signal", ^{ fromTheCpu(); } },
			{ 7, "threads", ^{ threads(); } },
			{ 8, "one buffer, two queues", ^{ tracked(); } },
			{ 9, "both kinds in one queue", ^{ mixedQueue(); } },
			{ 10, "handlers", ^{ handlers(); } },
			{ 11, "uploads", ^{ uploads(); } },
			{ 12, "large kernels", ^{ large(); } },
			{ 13, "never committed", ^{ uncommitted(); } },
			{ 14, "concurrent encoders", ^{ concurrent(); } },
			{ 15, "indirect", ^{ indirect(64, NO); } },
			{ 16, "many", ^{ many(); inTheMiddle(); } },
			{ 20, "one that fails", ^{ indirect(0xffffffffu, YES); } },
		};
		int failed = 0, ran = 0;
		for (size_t i = 0; i < sizeof cases / sizeof *cases; i++) {
			BOOL wanted = argc < 2 && cases[i].number < 20;
			for (int a = 1; a < argc; a++)
				wanted |= atoi(argv[a]) == cases[i].number;
			if (!wanted)
				continue;
			const int before = gWrong;
			@autoreleasepool {
				cases[i].run();
			}
			ran++, failed += gWrong != before;
			printf("%2d %-48s %s\n", cases[i].number, cases[i].name, gWrong == before ? "ok" : "WRONG");
		}
		if ([(id)gDevice respondsToSelector:NSSelectorFromString(@"asyncCounts")])
			printf("async: %s\n", [[[(id)gDevice valueForKey:@"asyncCounts"] description] stringByReplacingOccurrencesOfString:@"\n" withString:@" "].UTF8String ?: "off");
		printf("async-queue-probe: %d of %d cases wrong, %d of %d checks\n", failed, ran, gWrong, gChecks);
		return gWrong != 0;
	}
}
