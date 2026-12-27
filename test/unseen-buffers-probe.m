// Large Shared buffers without hazard tracking (MLX's), in every order an app may use them and ask where they are: the driver keeps one in
// the card's memory until the app asks for its contents or its GPU address (RDNA4MTLDevice.mm, kUnseenMin). Offscreen; any Metal device.
//   clang -arch x86_64 -arch arm64 -mmacosx-version-min=14.0 -fobjc-arc -w -framework Metal -framework Foundation test/unseen-buffers-probe.m -o unseen-buffers-probe
#import <Metal/Metal.h>
#include <stdatomic.h>

enum { kWords = 1 << 20 };
static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static id<MTLComputePipelineState> add, through;
static int cases, wrong;

static id<MTLBuffer> fresh(void) { return [dev newBufferWithLength:kWords * 4 options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked]; }
static void check(NSString *what, const uint32_t *got, uint32_t from, uint32_t step)
{
	uint32_t bad = 0;
	for (uint32_t i = 0; i < kWords; i++)
		bad += got[i] != from + step * i;
	cases++, wrong += bad != 0;
	if (bad)
		printf("%s: %u of %u words wrong, the first is %u\n", what.UTF8String, bad, kWords, got[0]);
}
// to[i] = from[i] + i * step + by
static void encode(id<MTLCommandBuffer> cb, id<MTLBuffer> from, id<MTLBuffer> to, uint32_t step, uint32_t by)
{
	id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
	uint32_t k[2] = { step, by };
	[e setComputePipelineState:add];
	[e setBuffer:from offset:0 atIndex:0], [e setBuffer:to offset:0 atIndex:1], [e setBytes:k length:8 atIndex:2];
	[e dispatchThreads:MTLSizeMake(kWords, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
	[e endEncoding];
}
static void run(id<MTLBuffer> from, id<MTLBuffer> to, uint32_t step, uint32_t by)
{
	id<MTLCommandBuffer> cb = [queue commandBuffer];
	encode(cb, from, to, step, by);
	[cb commit], [cb waitUntilCompleted];
}

int main(void)
{
	@autoreleasepool {
		dev = MTLCreateSystemDefaultDevice(), queue = [dev newCommandQueue];
		NSError *why = nil;
		id<MTLLibrary> lib = [dev newLibraryWithSource:@"#include <metal_stdlib>\nusing namespace metal;\n"
			"kernel void add(device const uint *a [[buffer(0)]], device uint *b [[buffer(1)]], constant uint2 &k [[buffer(2)]], uint i [[thread_position_in_grid]]) { b[i] = a[i] + i * k.x + k.y; }\n"
			"struct At { device uint *p; };\n"
			"kernel void through(constant At &at [[buffer(0)]], uint i [[thread_position_in_grid]]) { at.p[i] += 5; }\n" options:nil error:&why];
		if (!lib)
			return printf("%s\n", why.description.UTF8String), 1;
		add = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"add"] error:&why];
		through = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"through"] error:&why];

		id<MTLBuffer> zero = fresh(), a = fresh(), b = fresh();
		check(@"never used: zeros", fresh().contents, 0, 0);
		run(zero, a, 3, 7), run(a, b, 1, 1);
		check(@"written by a kernel", a.contents, 7, 3);
		check(@"written from another kernel's result", b.contents, 8, 4);
		check(@"only read by a kernel", zero.contents, 0, 0);
		run(a, b, 1, 1);
		check(@"after its contents were asked for", b.contents, 8, 4);

		uint32_t *const w = a.contents;
		for (uint32_t i = 0; i < kWords; i++) w[i] = i;
		id<MTLBuffer> c = fresh();
		run(a, c, 1, 0);
		check(@"from what the CPU wrote", c.contents, 0, 2);

		// contents asked for with the kernel encoded but not committed: the CPU writes what it is to read
		id<MTLBuffer> in = fresh(), out = fresh();
		id<MTLCommandBuffer> cb = [queue commandBuffer];
		encode(cb, in, out, 0, 1);
		uint32_t *late = in.contents, *result = out.contents;
		for (uint32_t i = 0; i < kWords; i++) late[i] = 9 * i;
		[cb commit], [cb waitUntilCompleted];
		check(@"asked for while encoded", result, 1, 9);
		check(@"asked for while encoded, again", out.contents, 1, 9);

		// ... and while the kernel runs: the pointer is good once it is done
		in = fresh(), out = fresh();
		cb = [queue commandBuffer];
		for (int i = 0; i < 20; i++) encode(cb, in, out, 2, i);
		[cb commit];
		result = out.contents;
		[cb waitUntilCompleted];
		check(@"asked for while running", result, 19, 2);

		// ... and as soon as an event says so, before the command buffer has ended
		id<MTLSharedEvent> event = [dev newSharedEvent];
		for (int r = 1; r <= 20; r++) {
			out = fresh(), cb = [queue commandBuffer];
			encode(cb, zero, out, r, r);
			[cb encodeSignalEvent:event value:r], [cb commit];
			while (event.signaledValue < r) usleep(10);
			check(@"asked for at an event", out.contents, r, r);
		}
		// ... in a command buffer that waits for what the CPU does next
		in = fresh(), out = fresh(), cb = [queue commandBuffer];
		[cb encodeWaitForEvent:event value:100];
		encode(cb, in, out, 0, 4);
		[cb commit];
		late = in.contents;
		for (uint32_t i = 0; i < kWords; i++) late[i] = 6 * i;
		event.signaledValue = 100;
		[cb waitUntilCompleted];
		check(@"asked for by the CPU the card waits for", out.contents, 4, 6);

		// a command buffer that is never committed
		in = fresh();
		run(zero, in, 5, 5);
		@autoreleasepool { encode([queue commandBuffer], in, fresh(), 1, 1); }
		check(@"after a command buffer was dropped", in.contents, 5, 5);

		// its GPU address first, kept; then its contents
		in = fresh();
		uint64_t address = in.gpuAddress;
		uint32_t *cpu = in.contents;
		for (uint32_t i = 0; i < kWords; i++) cpu[i] = i;
		cb = [queue commandBuffer];
		id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
		[e setComputePipelineState:through], [e useResource:in usage:MTLResourceUsageRead | MTLResourceUsageWrite], [e setBytes:&address length:8 atIndex:0];
		[e dispatchThreads:MTLSizeMake(kWords, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)], [e endEncoding];
		[cb commit], [cb waitUntilCompleted];
		check(@"through its address", cpu, 5, 1);

		// blits
		in = fresh(), out = fresh(), cb = [queue commandBuffer];
		id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
		run(zero, in, 7, 7);
		[blit copyFromBuffer:in sourceOffset:0 toBuffer:out destinationOffset:0 size:kWords * 4], [blit fillBuffer:in range:NSMakeRange(0, kWords * 4) value:1];
		[blit endEncoding], [cb commit], [cb waitUntilCompleted];
		check(@"copied by a blit", out.contents, 7, 7);
		check(@"filled by a blit", in.contents, 0x01010101, 0);

		// one thread asks for the contents while another encodes kernels that read it
		for (int r = 0; r < 30; r++) {
			id<MTLBuffer> shared = fresh(), sums = fresh();
			run(zero, shared, 3, r);
			dispatch_semaphore_t done = dispatch_semaphore_create(0);
			dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{ run(shared, sums, 1, 1); dispatch_semaphore_signal(done); });
			usleep(r * 7);
			check(@"asked for beside an encoder", shared.contents, r, 3);
			dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER);
			check(@"read beside the CPU", sums.contents, r + 1, 4);
		}
		// more of them than the driver keeps on the card
		NSMutableArray<id<MTLBuffer>> *many = [NSMutableArray array];
		for (int i = 0; i < 20; i++) {
			[many addObject:[dev newBufferWithLength:256 << 20 options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked]];
			run(zero, many[i], 1, i);
		}
		for (int i = 0; i < 20; i++)
			check(@"one of 5 GB", many[i].contents, i, 1);
		printf("unseen-buffers-probe: %d of %d cases wrong on %s\n", wrong, cases, dev.name.UTF8String);
	}
	return wrong != 0;
}
