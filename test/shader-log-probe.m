// Shaders' os_log messages (metal_logging, MTLLogState), which the driver did not take (2026-12-28): each kind of argument, a logger of the
// program's own, levels, a log too small for them, a draw's stages, a command buffer's log state and its queue's.
//   xcrun metal -std=metal3.2 -fmetal-enable-logging test/shader-log-probe.metal -o /tmp/shader-log-probe.metallib
//   clang -fobjc-arc -framework Foundation -framework Metal test/shader-log-probe.m -o /tmp/p && /tmp/p /tmp/shader-log-probe.metallib
#import <Metal/Metal.h>

static int bad;
#define CHECK(ok, ...) do { const int k = (ok); bad += !k; printf("%s  ", k ? "ok  " : "BAD "); printf(__VA_ARGS__); puts(""); } while (0)

API_AVAILABLE(macos(15.0))
static id<MTLLogState> state(id<MTLDevice> d, MTLLogLevel level, NSInteger size, NSMutableArray<NSString *> *into)
{
	MTLLogStateDescriptor *s = [MTLLogStateDescriptor new];
	s.level = level, s.bufferSize = size;
	NSError *e = nil;
	id<MTLLogState> st = [d newLogStateWithDescriptor:s error:&e];
	[st addLogHandler:^(NSString *subsystem, NSString *category, MTLLogLevel l, NSString *message) {
		@synchronized(into) {
			[into addObject:[NSString stringWithFormat:@"%@|%@|%ld|%@", subsystem ?: @"-", category ?: @"-", (long)l, message]];
		}
	}];
	return st;
}

API_AVAILABLE(macos(15.0))
static NSArray<NSString *> *run(id<MTLCommandQueue> q, id<MTLComputePipelineState> p, id<MTLLogState> st, NSUInteger threads, NSMutableArray<NSString *> *into)
{
	id<MTLBuffer> b = [q.device newBufferWithLength:4 * threads options:0];
	MTLCommandBufferDescriptor *cd = [MTLCommandBufferDescriptor new];
	cd.logState = st;
	id<MTLCommandBuffer> cb = [q commandBufferWithDescriptor:cd];
	id<MTLComputeCommandEncoder> x = [cb computeCommandEncoder];
	[x setComputePipelineState:p];
	[x setBuffer:b offset:0 atIndex:0];
	[x dispatchThreads:MTLSizeMake(threads, 1, 1) threadsPerThreadgroup:MTLSizeMake(MIN(threads, 64), 1, 1)];
	[x endEncoding];
	[cb commit];
	[cb waitUntilCompleted];
	BOOL written = cb.status == MTLCommandBufferStatusCompleted;
	for (NSUInteger i = 0; i < threads; i++)
		written &= ((int *)b.contents)[i] == (int)i;
	CHECK(written, "the kernel's own work, %lu threads: %s", threads, cb.error.localizedDescription.UTF8String ?: "done");
	@synchronized(into) {
		NSArray *all = [into sortedArrayUsingSelector:@selector(compare:)];
		[into removeAllObjects];
		return all;
	}
}

API_AVAILABLE(macos(15.0))
static int all(id<MTLDevice> d, id<MTLLibrary> l)
{
	NSError *e = nil;
	id<MTLComputePipelineState> (^kernel)(NSString *) = ^(NSString *name) {
		NSError *why = nil;
		id<MTLComputePipelineState> p = [d newComputePipelineStateWithFunction:[l newFunctionWithName:name] error:&why];
		CHECK(p != nil, "a pipeline of %s: %s", name.UTF8String, why.localizedDescription.UTF8String ?: "made");
		return p;
	};
	NSMutableArray<NSString *> *into = [NSMutableArray array];
	id<MTLCommandQueue> q = [d newCommandQueue];
	id<MTLComputePipelineState> kinds = kernel(@"kinds"), levels = kernel(@"levels"), many = kernel(@"many");
	if (!kinds || !levels || !many)
		return 1;
	NSArray<NSString *> *got = run(q, kinds, state(d, MTLLogLevelDebug, 1 << 16, into), 2, into);
	NSArray<NSString *> *want = @[
		@"-|-|3|all 0 7 -3 ff a 0.500000 1.5 0.250000 8589934592 1", @"-|-|3|all 1 7 -3 ff a 1.500000 1.5 0.250000 8589934593 1",
		@"-|-|3|between", @"-|-|3|between",
		@"org.rdna4.probe|cat|4|floats 0.000000,1.000000,2.000000,3.000000 after 7", @"org.rdna4.probe|cat|4|floats 1.000000,1.000000,2.000000,3.000000 after 7",
		@"org.rdna4.probe|cat|4|halves 9.000000,0.000000", @"org.rdna4.probe|cat|4|halves 9.000000,1.000000",
		@"org.rdna4.probe|cat|4|ints 4,5,0", @"org.rdna4.probe|cat|4|ints 4,5,1" ];
	CHECK(([got isEqual:want]), "every kind of argument: %s", got.description.UTF8String);
	const MTLLogLevel least[] = { MTLLogLevelDebug, MTLLogLevelInfo, MTLLogLevelNotice, MTLLogLevelError, MTLLogLevelFault };
	for (int i = 0; i < 5; i++) {
		got = run(q, levels, state(d, least[i], 4096, into), 1, into);
		CHECK(((int)got.count == 5 - i && [got.firstObject hasPrefix:[NSString stringWithFormat:@"-|-|%ld|", (long)least[i]]]), "from level %ld: %s",
		      (long)least[i], [got componentsJoinedByString:@", "].UTF8String);
	}
	got = run(q, many, state(d, MTLLogLevelDebug, 1 << 20, into), 5000, into);
	CHECK((got.count == 5000 && [NSSet setWithArray:got].count == 5000), "5000 threads: %lu messages, %lu different", got.count, [NSSet setWithArray:got].count);
	got = run(q, many, state(d, MTLLogLevelDebug, 4096, into), 5000, into);
	BOOL whole = got.count > 20 && got.count < 200;
	for (NSString *m in got)
		whole &= [m hasPrefix:@"-|-|3|thread "];
	CHECK(whole, "a small log: %lu messages, whole ones", got.count);
	CHECK(run(q, many, nil, 100, into).count == 0, "without a log state: none");

	MTLCommandQueueDescriptor *qd = [MTLCommandQueueDescriptor new];
	qd.logState = state(d, MTLLogLevelDebug, 1 << 16, into);
	got = run([d newCommandQueueWithDescriptor:qd], many, nil, 100, into);
	CHECK(got.count == 100, "the queue's: %lu messages", got.count);

	MTLRenderPipelineDescriptor *r = [MTLRenderPipelineDescriptor new];
	r.vertexFunction = [l newFunctionWithName:@"corner"], r.fragmentFunction = [l newFunctionWithName:@"pixel"];
	r.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
	id<MTLRenderPipelineState> p = [d newRenderPipelineStateWithDescriptor:r error:&e];
	CHECK(p != nil, "a render pipeline: %s", e.localizedDescription.UTF8String ?: "made");
	MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:8 height:8 mipmapped:NO];
	td.usage = MTLTextureUsageRenderTarget, td.storageMode = MTLStorageModePrivate;
	MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
	pass.colorAttachments[0].texture = [d newTextureWithDescriptor:td], pass.colorAttachments[0].loadAction = MTLLoadActionClear;
	id<MTLCommandBuffer> cb = [[d newCommandQueueWithDescriptor:qd] commandBuffer];
	id<MTLRenderCommandEncoder> x = [cb renderCommandEncoderWithDescriptor:pass];
	[x setRenderPipelineState:p];
	[x drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
	[x endEncoding];
	[cb commit];
	[cb waitUntilCompleted];
	NSUInteger corners = 0, pixels = 0;
	for (NSString *m in into)
		corners += [m hasPrefix:@"-|-|3|corner "], pixels += [m hasPrefix:@"-|-|3|pixel "];
	CHECK(corners == 3 && pixels == 64 && [NSSet setWithArray:into].count == 67, "a draw: %lu corners (3), %lu pixels (64), %s", corners, pixels,
	      cb.error.localizedDescription.UTF8String ?: "done");
	return 0;
}

int main(int c, char **v)
{
	setvbuf(stdout, NULL, _IOLBF, 0);
	@autoreleasepool {
		id<MTLDevice> d = MTLCreateSystemDefaultDevice();
		NSError *e = nil;
		id<MTLLibrary> l = [d newLibraryWithURL:[NSURL fileURLWithPath:@(c > 1 ? v[1] : "shader-log-probe.metallib")] error:&e];
		printf("%s %s\n", d.name.UTF8String, e.localizedDescription.UTF8String ?: "");
		if (@available(macOS 15.0, *))
			bad += !l || all(d, l);
		printf("shader-log-probe: %d wrong\n", bad);
	}
	return bad != 0;
}
