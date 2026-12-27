// async-frame-bench: frames of draws and a load of compute work, each alone, one after the other in one queue, and at once from two queues.
// Reports the frames' times (committed to completed; median, 95 %, 99 %, the mean of the slowest 1 % as frames a second), the compute load's
// dispatches a second, and how much of the compute command buffers' time a frame ran beside them, by the card's clock: timestamps at the
// ends of the encoders (GPUStartTime and GPUEndTime are the CPU's on the gfx ring). A compute command buffer that RDNA4_ASYNC gave the
// compute queue cannot hold timestamps and stay there; its GPUStartTime and GPUEndTime are the card's, on the CPU's clock to some 0.1 ms.
//   async-frame-bench <alu|depth> <frame's rounds> <kernel's rounds> [seconds a part] [large] [hz=N] [share=waves:cus|share=rule]...
//   async-frame-bench fit <alu|depth> <ms>     the frame's rounds for that many ms on the card, for all the runs of a comparison
// The loads are what the arguments say, never set by the run itself: two drivers, or two limits, get the same work. alu: 8 full-screen draws of
// a fragment shader's arithmetic, which fills the card's ALUs: beside it compute work can only take, not gain. depth: triangles into a 4096 x
// 4096 depth buffer without a fragment shader, as a shadow map, which leaves the ALUs idle. large: kernels with 4 KiB of threadgroup memory,
// which the driver gives a compute queue at any rate. hz: a frame that often, its time from its commit on; else one after another. share: at
// once again with this much of the card for the compute work (percent of the wave slots, percent of the compute units; rule: as
// the driver chooses) where RDNA4_ASYNC=1 is on; up the list and down again. A part ends after its time whatever got done, "stuck" if a command
// buffer takes 5 s.
//
//   clang -arch x86_64 -mmacosx-version-min=13.0 -fobjc-arc -framework Metal -framework Foundation test/async-frame-bench.m -o async-frame-bench
#import <Metal/Metal.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static NSString *const kSource = @"#include <metal_stdlib>\n"
"using namespace metal;\n"
"static uint hard(uint v, uint n) { for (uint i = 0; i < n; i++) v = v * 1664525u + 1013904223u; return v; }\n"
"kernel void load(uint k [[thread_position_in_grid]], constant uint &n [[buffer(0)]], device uint *y [[buffer(1)]]) { y[k & 0xfffff] = hard(k, min(n, 60000u)); }\n"
"kernel void large(uint k [[thread_position_in_grid]], uint l [[thread_index_in_threadgroup]], constant uint &n [[buffer(0)]], device uint *y [[buffer(1)]],\n"
"  threadgroup uint *s [[threadgroup(0)]]) { s[l & 63] = hard(k, min(n, 60000u)); threadgroup_barrier(mem_flags::mem_threadgroup); y[k & 0xfffff] = s[(l + 1) & 63]; }\n"
"vertex float4 nearer(uint v [[vertex_id]], uint i [[instance_id]], constant uint &n [[buffer(0)]]) { return float4(float2(v & 1, v >> 1 & 1) * 4 - 1, 1 - float(i + 1) / float(n + 1), 1); }\n"
"vertex float4 cover(uint v [[vertex_id]]) { return float4(float2(v & 1, v >> 1 & 1) * 4 - 1, 0, 1); }\n"
"fragment float4 shade(float4 p [[position]], constant uint &n [[buffer(0)]]) { return unpack_unorm4x8_to_float(hard(uint(p.x) * 7919u + uint(p.y), min(n, 60000u))); }\n";

enum { kWide = 1920, kHigh = 1080, kDraws = 8, kMostFrames = 4000, kDepthSide = 4096 };
static id<MTLDevice> gDevice;
static id<MTLRenderPipelineState> gShade, gNearer;
static id<MTLDepthStencilState> gLess;
static id<MTLTexture> gDepth;
static BOOL gShadow;             // depth
static id<MTLComputePipelineState> gLoad;
static id<MTLTexture> gTarget;
static id<MTLBuffer> gOut;
static BOOL gLarge, gAsync;      // gAsync: compute command buffers have the card's times themselves
static id<MTLCounterSampleBuffer> gFrameStamps, gLoadStamps;
enum { kMostLoads = 1024 };      // (a pair each, taken round: at most 3 are unfinished)
static double gCardToCpu;        // ms to add to a timestamp of the card

static void pair(void)
{
	MTLTimestamp cpu = 0, gpu = 0;
	[gDevice sampleTimestamps:&cpu gpuTimestamp:&gpu];
	gCardToCpu = ((double)cpu - (double)gpu) / 1e6;
}
static BOOL stamps(id<MTLCounterSampleBuffer> of, NSUInteger pairAt, double *start, double *end)
{
	NSData *d = [of resolveCounterRange:NSMakeRange(2 * pairAt, 2)];
	const MTLCounterResultTimestamp *t = d.bytes;
	if (d.length < 2 * sizeof *t || t[0].timestamp == MTLCounterErrorValue || t[1].timestamp == MTLCounterErrorValue || !t[0].timestamp || t[1].timestamp < t[0].timestamp)
		return NO;
	*start = t[0].timestamp / 1e6 + gCardToCpu, *end = t[1].timestamp / 1e6 + gCardToCpu;
	return YES;
}

static double now(void) { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW) / 1e6; }
static void frameAt(id<MTLCommandBuffer> c, uint32_t n, NSInteger stampAt)
{
	MTLRenderPassDescriptor *d = [MTLRenderPassDescriptor new];
	if (gShadow) {
		d.depthAttachment.texture = gDepth, d.depthAttachment.clearDepth = 1;
		d.depthAttachment.loadAction = MTLLoadActionClear, d.depthAttachment.storeAction = MTLStoreActionStore;
	} else {
		d.colorAttachments[0].texture = gTarget;
		d.colorAttachments[0].loadAction = MTLLoadActionClear, d.colorAttachments[0].storeAction = MTLStoreActionStore;
	}
	if (stampAt >= 0 && gFrameStamps) {
		MTLRenderPassSampleBufferAttachmentDescriptor *a = d.sampleBufferAttachments[0];
		a.sampleBuffer = gFrameStamps;
		a.startOfVertexSampleIndex = 2 * (NSUInteger)stampAt, a.endOfFragmentSampleIndex = 2 * (NSUInteger)stampAt + 1;
		a.endOfVertexSampleIndex = a.startOfFragmentSampleIndex = MTLCounterDontSample;
	}
	id<MTLRenderCommandEncoder> e = [c renderCommandEncoderWithDescriptor:d];
	if (gShadow) {
		[e setRenderPipelineState:gNearer], [e setDepthStencilState:gLess];
		[e setVertexBytes:&n length:4 atIndex:0];
		[e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3 instanceCount:n];
	} else {
		[e setRenderPipelineState:gShade];
		[e setFragmentBytes:&n length:4 atIndex:0];
		for (int i = 0; i < kDraws; i++)
			[e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
	}
	[e endEncoding];
}
static void loadAt(id<MTLCommandBuffer> c, uint32_t n, NSInteger stampAt)
{
	MTLComputePassDescriptor *d = [MTLComputePassDescriptor new];
	if (stampAt >= 0 && gLoadStamps && !gAsync) {
		MTLComputePassSampleBufferAttachmentDescriptor *a = d.sampleBufferAttachments[0];
		a.sampleBuffer = gLoadStamps;
		a.startOfEncoderSampleIndex = 2 * (NSUInteger)stampAt, a.endOfEncoderSampleIndex = 2 * (NSUInteger)stampAt + 1;
	}
	id<MTLComputeCommandEncoder> e = [c computeCommandEncoderWithDescriptor:d];
	[e setComputePipelineState:gLoad];
	[e setBytes:&n length:4 atIndex:0];
	[e setBuffer:gOut offset:0 atIndex:1];
	if (gLarge)
		[e setThreadgroupMemoryLength:4096 atIndex:0];
	[e dispatchThreadgroups:MTLSizeMake(1u << 15, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
	[e endEncoding];
}
static void loadInto(id<MTLCommandBuffer> c, uint32_t n) { loadAt(c, n, -1); }
static void finished(id<MTLCommandBuffer> c, const char *what)
{
	dispatch_semaphore_t done = dispatch_semaphore_create(0);
	[c addCompletedHandler:^(id<MTLCommandBuffer> b) { dispatch_semaphore_signal(done); }];
	[c commit];
	if (dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC)) || c.error) {
		printf("stuck: %s %s\n", what, c.error ? c.error.localizedDescription.UTF8String : "did not end in 5 s");
		fflush(stdout);
		_exit(3);
	}
}
// the card's ms for one alone, the least of 6
static double alone(id<MTLCommandQueue> q, uint32_t n, BOOL load)
{
	double best = 1e9;
	for (int i = 0; i < 6; i++) @autoreleasepool {
		id<MTLCommandBuffer> c = [q commandBuffer];
		double from, to;
		load ? loadInto(c, n) : frameAt(c, n, 0);
		const double t = now();
		finished(c, load ? "a kernel alone" : "a frame alone");
		best = MIN(best, !load && stamps(gFrameStamps, 0, &from, &to) ? to - from : now() - t);
	}
	return best;
}
static int byTime(const void *a, const void *b) { const double x = *(const double *)a, y = *(const double *)b; return x < y ? -1 : x > y; }

typedef struct { double start, end; } Span;
typedef struct { double median, p95, p99, low, wall, rate, beside, card; int frames; } Result;
static Span gDone[200000];

// frames: whether there are any; load: the compute command buffers kept going (at most 3 unfinished); apart: from a queue of their own
static Result run(uint32_t draws, uint32_t rounds, BOOL drawing, BOOL load, BOOL apart, double seconds, double hz)
{
	id<MTLCommandQueue> qf = [gDevice newCommandQueue], ql = apart ? [gDevice newCommandQueue] : qf;
	__block atomic_int over = 0, count = 0;
	static double took[kMostFrames];
	static Span shown[kMostFrames];
	dispatch_group_t loads = dispatch_group_create();
	double drawn = 0;
	int frames = 0;
	pair();
	const double from = now();
	void (^feed)(void) = ^{
		dispatch_semaphore_t places = dispatch_semaphore_create(3);
		NSUInteger made = 0;
		while (!atomic_load(&over)) @autoreleasepool {
			dispatch_semaphore_wait(places, DISPATCH_TIME_FOREVER);
			id<MTLCommandBuffer> c = [ql commandBuffer];
			const NSInteger stampAt = (NSInteger)(made++ % kMostLoads);
			loadAt(c, rounds, stampAt);
			dispatch_group_enter(loads);
			[c addCompletedHandler:^(id<MTLCommandBuffer> b) {
				const int i = atomic_fetch_add(&count, 1);
				if (i < 200000)
					if (gAsync || !stamps(gLoadStamps, (NSUInteger)stampAt, &gDone[i].start, &gDone[i].end))
						gDone[i] = (Span) { b.GPUStartTime * 1e3, b.GPUEndTime * 1e3 };
				dispatch_semaphore_signal(places);
				dispatch_group_leave(loads);
			}];
			[c commit];
		}
		for (int i = 0; i < 3; i++)
			dispatch_semaphore_wait(places, DISPATCH_TIME_FOREVER);
		for (int i = 0; i < 3; i++)
			dispatch_semaphore_signal(places);
	};
	if (load && apart)
		dispatch_group_async(loads, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), feed);
	for (int i = 0; drawing && i < kMostFrames && now() - from < seconds * 1e3; i++, frames = i) @autoreleasepool {
		for (double at = from + i * 1e3 / hz; hz > 0 && now() < at;)
			usleep(100);
		const double t = now();
		if (load && !apart) {   // (one after the other: the frame's compute work, then the frame)
			id<MTLCommandBuffer> c = [qf commandBuffer];
			loadInto(c, rounds);
			[c commit];
			atomic_fetch_add(&count, 1);
		}
		id<MTLCommandBuffer> c = [qf commandBuffer];
		frameAt(c, draws, i);
		finished(c, "a frame");
		took[i] = now() - t;
		if (!stamps(gFrameStamps, (NSUInteger)i, &shown[i].start, &shown[i].end))
			shown[i] = (Span) { 0, 0 };   // (not counted)
		else
			drawn += shown[i].end - shown[i].start;
	}
	if (!drawing)
		usleep((useconds_t)(seconds * 1e6));
	atomic_store(&over, 1);
	Result r = { .wall = now() - from };
	const int done = MIN(atomic_load(&count), 200000);
	if (dispatch_group_wait(loads, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC))) {
		printf("stuck: compute work did not end in 5 s\n");
		fflush(stdout);
		_exit(3);
	}
	r.rate = done / r.wall * 1e3;
	double length = 0, both = 0;
	for (int i = 0, f = 0; apart && frames && i < done; i++) {
		length += gDone[i].end - gDone[i].start;
		while (f < frames && shown[f].end < gDone[i].start)
			f++;
		for (int k = f; k < frames && shown[k].start < gDone[i].end; k++)
			both += MAX(0, MIN(shown[k].end, gDone[i].end) - MAX(shown[k].start, gDone[i].start));
	}
	r.beside = length > 0 ? both / length : 0;
	r.card = frames ? drawn / frames : 0, r.frames = frames;
	if (frames) {
		qsort(took, (size_t)frames, sizeof *took, byTime);
		const int slow = MAX(1, frames / 100);
		double sum = 0;
		for (int i = frames - slow; i < frames; i++)
			sum += took[i];
		r.median = took[frames / 2], r.p95 = took[frames * 95 / 100], r.p99 = took[frames * 99 / 100], r.low = 1e3 * slow / sum;
	}
	return r;
}
static void say(const char *name, Result r)
{
	printf("%-30s", name);
	if (r.frames)
		printf(" | %4d frames, ms: median %6.2f  95 %% %6.2f  99 %% %6.2f  1 %% low %6.1f fps, the card %6.2f", r.frames, r.median, r.p95, r.p99, r.low, r.card);
	printf(" | %6.1f dispatches/s", r.rate);
	if (r.beside > 0)
		printf(", %3.0f %% beside a frame", 100 * r.beside);
	printf(" | %.2f s\n", r.wall / 1e3);
}

int main(int argc, char **argv)
{
	setvbuf(stdout, NULL, _IOLBF, 0);
	@autoreleasepool {
		const BOOL fit = argc > 1 && !strcmp(argv[1], "fit");
		if (argc < 4 || (strcmp(argv[1 + fit], "alu") && strcmp(argv[1 + fit], "depth")))
			return printf("async-frame-bench <alu|depth> <frame's rounds> <kernel's rounds> [seconds] [large] [hz=N] [share=waves:cus|share=rule]... | fit <alu|depth> <ms>\n"), 2;
		gShadow = !strcmp(argv[1 + fit], "depth");
		uint32_t draws = fit ? (gShadow ? 20 : 100) : (uint32_t)MIN(MAX(atoi(argv[2]), 1), 60000);
		const uint32_t rounds = fit ? 100 : (uint32_t)MIN(MAX(atoi(argv[3]), 1), 60000);
		double seconds = 2, hz = 0;
		uint32_t shares[8][2];   // waves 0: the driver's rule
		int nShares = 0;
		for (int i = 4; i < argc; i++) {
			uint32_t *const v = shares[MIN(nShares, 7)];
			if (!strcmp(argv[i], "large"))
				gLarge = YES;
			else if (!strncmp(argv[i], "hz=", 3))
				hz = atof(argv[i] + 3);
			else if (!strncmp(argv[i], "share=", 6) && nShares < 8 && (!strcmp(argv[i] + 6, "rule") || sscanf(argv[i] + 6, "%u:%u", v, v + 1) == 2))
				v[0] = strcmp(argv[i] + 6, "rule") ? MAX(v[0], 1u) : 0, nShares++;
			else if (atof(argv[i]) > 0)
				seconds = MIN(atof(argv[i]), 10);
			else
				return printf("not known: %s\n", argv[i]), 2;
		}
		gDevice = MTLCreateSystemDefaultDevice();
		NSError *why = nil;
		id<MTLLibrary> library = [gDevice newLibraryWithSource:kSource options:nil error:&why];
		MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
		d.vertexFunction = [library newFunctionWithName:@"cover"];
		d.fragmentFunction = [library newFunctionWithName:@"shade"];
		d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
		gShade = library ? [gDevice newRenderPipelineStateWithDescriptor:d error:&why] : nil;
		gLoad = library ? [gDevice newComputePipelineStateWithFunction:[library newFunctionWithName:gLarge ? @"large" : @"load"] error:&why] : nil;
		MTLTextureDescriptor *t = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:kWide height:kHigh mipmapped:NO];
		t.storageMode = MTLStorageModePrivate, t.usage = MTLTextureUsageRenderTarget;
		gTarget = [gDevice newTextureWithDescriptor:t];
		gOut = [gDevice newBufferWithLength:4u << 20 options:MTLResourceStorageModePrivate];
		d.vertexFunction = [library newFunctionWithName:@"nearer"], d.fragmentFunction = nil;
		d.colorAttachments[0].pixelFormat = MTLPixelFormatInvalid, d.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
		gNearer = library ? [gDevice newRenderPipelineStateWithDescriptor:d error:&why] : nil;
		MTLDepthStencilDescriptor *ds = [MTLDepthStencilDescriptor new];
		ds.depthCompareFunction = MTLCompareFunctionLess, ds.depthWriteEnabled = YES;
		gLess = [gDevice newDepthStencilStateWithDescriptor:ds];
		t.pixelFormat = MTLPixelFormatDepth32Float, t.width = t.height = kDepthSide;
		gDepth = [gDevice newTextureWithDescriptor:t];
		if (!gShade || !gNearer || !gDepth || !gLoad || !gTarget || !gOut)
			return printf("not set up: %s\n", why.localizedDescription.UTF8String), 1;
		gAsync = [(id)gDevice respondsToSelector:NSSelectorFromString(@"asyncCounts")] && [(id)gDevice valueForKey:@"asyncCounts"];
		MTLCounterSampleBufferDescriptor *s = [MTLCounterSampleBufferDescriptor new];
		s.counterSet = gDevice.counterSets.firstObject, s.storageMode = MTLStorageModeShared;
		s.sampleCount = 2 * kMostFrames;
		gFrameStamps = [gDevice newCounterSampleBufferWithDescriptor:s error:&why];
		s.sampleCount = 2 * kMostLoads;
		gLoadStamps = [gDevice newCounterSampleBufferWithDescriptor:s error:&why];
		if (!gFrameStamps || !gLoadStamps)
			return printf("no timestamps: %s\n", why.localizedDescription.UTF8String), 1;
		id<MTLCommandQueue> q = [gDevice newCommandQueue];
		double frame = alone(q, draws, NO);
		if (fit) {
			const double aim = MIN(MAX(atof(argv[3]), 0.5), 10);
			for (int k = 0; k < 10 && (frame < 0.95 * aim || frame > 1.05 * aim); k++)
				draws = (uint32_t)MIN(60000.0, MAX(1.0, draws * MIN(4.0, aim / frame) + 0.5)), frame = alone(q, draws, NO);
			return printf("fit %u (%.2f ms)\n", draws, frame), frame > 0.8 * aim && frame < 1.25 * aim ? 0 : 1;
		}
		const double kernel = alone([gDevice newCommandQueue], rounds, YES);
		printf("%s frame of %u rounds: %.2f ms on the card; %skernel of %u rounds: %.2f ms with its way there and back; RDNA4_ASYNC=%s\n", argv[1], draws, frame,
		       gLarge ? "large " : "", rounds, kernel, getenv("RDNA4_ASYNC") ?: "-");
		if (frame > 20 || kernel > 20)
			return printf("over 20 ms: ended\n"), 1;
		run(draws, rounds, YES, NO, NO, 0.2, 0);   // (cold)
		const Result first = run(draws, rounds, YES, NO, NO, seconds, hz);
		say("frames alone", first);
		const Result busy = run(draws, rounds, NO, YES, YES, MIN(seconds, 1), 0);
		say("compute alone", busy);
		say("one queue, in turns", run(draws, rounds, YES, YES, NO, seconds, hz));
		NSString *names[8] = { @"two queues, at once" };
		Result all[8][2];
		const BOOL limits = gAsync && nShares && [(id)gDevice respondsToSelector:NSSelectorFromString(@"setAsyncShare:")];
		const int n = limits ? nShares : 1;
		for (int k = 0; k < 2 * n; k++) {   // (up and down)
			const int at = k < n ? k : 2 * n - 1 - k;
			const uint32_t *const v = shares[at];
			if (limits) {
				[(id)gDevice setValue:v[0] ? @[ @(v[0]), @(v[1]) ] : @[] forKey:@"asyncShare"];
				names[at] = v[0] ? [NSString stringWithFormat:@"at once, share %u:%u", v[0], v[1]] : @"at once, the rule";
			}
			all[at][k >= n] = run(draws, rounds, YES, YES, YES, seconds, hz);
			say(names[at].UTF8String, all[at][k >= n]);
		}
		say("frames alone again", run(draws, rounds, YES, NO, NO, seconds, hz));
		// one line each to compare: both runs' median and 1 % low, the dispatches; the card's work done of what each load alone gets done in a
		// second (over 100 %: they ran beside each other to some use)
		for (int k = 0; k < n; k++) {
			const Result a = all[k][0], b = all[k][1];
			const double fps = (a.frames / a.wall + b.frames / b.wall) * 500, alonePs = 1e3 / first.card;
			printf("= %-28s frame %6.2f %6.2f ms, 1 %% low %6.1f %6.1f fps, %6.1f %6.1f dispatches/s, the card's work %3.0f %%\n", names[k].UTF8String, a.median, b.median,
			       a.low, b.low, a.rate, b.rate, first.card > 0 && busy.rate > 0 ? 100 * (fps / alonePs + (a.rate + b.rate) / 2 / busy.rate) : 0);
		}
		if ([(id)gDevice respondsToSelector:NSSelectorFromString(@"asyncCounts")])
			printf("async: %s\n", [[[(id)gDevice valueForKey:@"asyncCounts"] description] stringByReplacingOccurrencesOfString:@"\n" withString:@" "].UTF8String ?: "off");
	}
	return 0;
}
