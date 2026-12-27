// long-dispatch-probe: one client's long compute dispatch must not cost another client its work, nor the card its graphics ring. A kernel that
// only computes (no memory but its result) runs for a set time while a second process draws and presents frames in a small window; the kernel's
// results and every frame are compared with the CPU. The kernel is timed with short runs first and never asked to take longer than 1.5 s.
//
// NOT for a kext without the fix of gfxClientWait (src/kext/compute/gfxwait.hpp) for more than 60 ms: there a dispatch that others wait behind
// for longer than about 0.5 s can halt the graphics ring until a restart, and shorter ones can end the other's work. So without arguments it
// runs 10, 20 and 40 ms only.
//
//   clang -O2 -arch x86_64 -mmacosx-version-min=13.0 -fobjc-arc -framework Metal -framework Foundation -framework AppKit -framework QuartzCore
//         test/long-dispatch-probe.m -o long-dispatch-probe
//   ./long-dispatch-probe [ms ...]     the test of the fix: ./long-dispatch-probe 100 300 500 700 1000 1500
//
// A line a time: what the kernel took, the frames drawn meanwhile and the longest one. Exit 1 when a result or a frame is wrong or fails; it stops there.
#import <AppKit/AppKit.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>
#include <signal.h>
#include <spawn.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

extern char **environ;
enum { kThreads = 4096, kMost = 1500, kSide = 64 };

static NSString *const kSource = @"#include <metal_stdlib>\nusing namespace metal;\n"
"kernel void turn(device uint *o [[buffer(0)]], constant uint &n [[buffer(1)]], uint i [[thread_position_in_grid]]) {\n"
"  uint x = i; for (uint k = 0; k < n; k++) x = x * 1664525u + 1013904223u; o[i] = x; }\n"
"struct V { float4 p [[position]]; float4 c [[flat]]; };\n"
"vertex V vs(uint v [[vertex_id]], constant float4 &c [[buffer(0)]]) { return { float4(float2(v & 1, v >> 1) * 4 - 1, 0, 1), c }; }\n"
"fragment float4 fs(V v [[stage_in]]) { return v.c; }\n";

static double now(void) { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW) / 1e6; }

// x after n turns, by squaring: x -> a x + c done twice is a a x + (a + 1) c
static uint32_t turned(uint32_t x, uint32_t n)
{
	uint32_t a = 1664525u, c = 1013904223u;
	for (; n; n >>= 1) {
		if (n & 1)
			x = a * x + c;
		c = (a + 1) * c, a = a * a;
	}
	return x;
}

static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;

// One dispatch of `turns`: its time on the card in ms, or -1 when it failed or a result is wrong
static double turn(id<MTLComputePipelineState> p, id<MTLBuffer> out, uint32_t turns)
{
	memset(out.contents, 0, out.length);
	id<MTLCommandBuffer> cb = [queue commandBuffer];
	id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
	[e setComputePipelineState:p], [e setBuffer:out offset:0 atIndex:0], [e setBytes:&turns length:4 atIndex:1];
	[e dispatchThreads:MTLSizeMake(kThreads, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
	[e endEncoding];
	[cb commit], [cb waitUntilCompleted];
	if (cb.status != MTLCommandBufferStatusCompleted)
		return printf("the kernel failed: %s\n", cb.error.localizedDescription.UTF8String), -1;
	int wrong = 0;
	for (uint32_t i = 0; i < kThreads; i++)
		wrong += ((const uint32_t *)out.contents)[i] != turned(i, turns);
	if (wrong)
		return printf("the kernel: %d of %d results wrong\n", wrong, kThreads), -1;
	return (cb.GPUEndTime - cb.GPUStartTime) * 1000;
}

// ---- the second process: frames until SIGTERM, a line "<frames> <longest ms> <longest since the last SIGUSR1's>" for each SIGUSR1

static volatile sig_atomic_t gAsked, gStop;
static void asked(int s) { gAsked = 1; }
static void stop(int s) { gStop = 1; }

static int draw(void)
{
	signal(SIGUSR1, asked), signal(SIGTERM, stop);
	[NSApplication sharedApplication];
	[NSApp setActivationPolicy:NSApplicationActivationPolicyAccessory];
	NSWindow *window = [[NSWindow alloc] initWithContentRect:NSMakeRect(80, 80, 160, 160) styleMask:NSWindowStyleMaskBorderless backing:NSBackingStoreBuffered defer:NO];
	CAMetalLayer *layer = [CAMetalLayer layer];
	layer.device = dev, layer.pixelFormat = MTLPixelFormatBGRA8Unorm, layer.drawableSize = CGSizeMake(160, 160), layer.framebufferOnly = YES;
	window.contentView.wantsLayer = YES, window.contentView.layer = layer, window.level = NSFloatingWindowLevel;
	[window orderFrontRegardless];

	id<MTLLibrary> lib = [dev newLibraryWithSource:kSource options:nil error:nil];
	MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
	d.vertexFunction = [lib newFunctionWithName:@"vs"], d.fragmentFunction = [lib newFunctionWithName:@"fs"];
	d.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
	id<MTLRenderPipelineState> p = [dev newRenderPipelineStateWithDescriptor:d error:nil];
	MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:kSide height:kSide mipmapped:NO];
	td.usage = MTLTextureUsageRenderTarget, td.storageMode = MTLStorageModePrivate;
	id<MTLTexture> own = [dev newTextureWithDescriptor:td];
	id<MTLBuffer> back = [dev newBufferWithLength:kSide * 256 options:MTLResourceStorageModeShared];
	if (!p || !own || !back)
		return printf("no pipeline, texture or buffer\n"), 1;

	int frames = 0;
	double longest = 0;
	for (uint32_t n = 1; !gStop; n++) @autoreleasepool {
		const float c[4] = { (n & 255) / 255.f, (n >> 3 & 255) / 255.f, (n * 7 & 255) / 255.f, 1 };
		const double t0 = now();
		id<MTLCommandBuffer> cb = [queue commandBuffer];
		id<CAMetalDrawable> shown = [layer nextDrawable];
		for (int k = 0; k < (shown ? 2 : 1); k++) {
			MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
			rp.colorAttachments[0].texture = k ? shown.texture : own;
			rp.colorAttachments[0].loadAction = MTLLoadActionClear, rp.colorAttachments[0].storeAction = MTLStoreActionStore;
			id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:rp];
			[e setRenderPipelineState:p], [e setVertexBytes:c length:16 atIndex:0];
			[e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
			[e endEncoding];
		}
		id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
		[b copyFromTexture:own sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(kSide, kSide, 1)
		          toBuffer:back destinationOffset:0 destinationBytesPerRow:256 destinationBytesPerImage:256 * kSide];
		[b endEncoding];
		if (shown)
			[cb presentDrawable:shown];
		[cb commit], [cb waitUntilCompleted];
		if (cb.status != MTLCommandBufferStatusCompleted)
			return printf("frame %u failed: %s\n", n, cb.error.localizedDescription.UTF8String), 1;
		const uint32_t want = 0xff000000u | (n & 255) << 16 | (n >> 3 & 255) << 8 | (n * 7 & 255);
		for (int i = 0; i < kSide * kSide; i++)
			if (((const uint32_t *)back.contents)[i] != want)
				return printf("frame %u: pixel %d is %08x, not %08x\n", n, i, ((const uint32_t *)back.contents)[i], want), 1;
		frames++, longest = MAX(longest, now() - t0);
		if (gAsked)
			gAsked = 0, printf("%d %.1f\n", frames, longest), fflush(stdout), frames = 0, longest = 0;
		[[NSRunLoop currentRunLoop] runUntilDate:[NSDate dateWithTimeIntervalSinceNow:0.002]];
	}
	return 0;
}

int main(int argc, char **argv)
{
	setvbuf(stdout, NULL, _IOLBF, 0);
	alarm(50);
	@autoreleasepool {
		dev = MTLCreateSystemDefaultDevice(), queue = [dev newCommandQueue];
		if (argc > 1 && !strcmp(argv[1], "draw"))
			return draw();
		static const int kShort[] = { 10, 20, 40 };
		const int count = argc > 1 ? argc - 1 : 3;
		for (int i = 1; i < argc; i++)
			if (atoi(argv[i]) < 1 || atoi(argv[i]) > kMost)
				return printf("%s: 1 to %d ms\n", argv[i], kMost), 2;
		NSError *error = nil;
		id<MTLLibrary> lib = [dev newLibraryWithSource:kSource options:nil error:&error];
		id<MTLComputePipelineState> p = lib ? [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"turn"] error:&error] : nil;
		id<MTLBuffer> out = [dev newBufferWithLength:kThreads * 4 options:MTLResourceStorageModeShared];
		if (!p || !out)
			return printf("no pipeline or buffer: %s\n", error.localizedDescription.UTF8String), 2;

		// How many turns a millisecond: doubled until a run takes 6 ms, then the fastest of ten such (the card's clock comes up meanwhile)
		uint32_t turns = 1000;
		double took = 0;
		while ((took = turn(p, out, turns)) >= 0 && took < 6 && turns < 1u << 28)
			turns *= 2;
		double best = took;
		for (int i = 0; i < 10 && took >= 0; i++)
			took = turn(p, out, turns), best = MIN(best, took);
		if (took < 0 || best < 1)
			return printf("could not be timed (%.2f ms for %u turns)\n", best, turns), 1;
		const double each = turns / best;
		printf("%s: %.0f turns a ms\n", dev.name.UTF8String, each);

		int line[2];
		pid_t child = 0;
		char *args[] = { argv[0], "draw", NULL };
		posix_spawn_file_actions_t to;
		if (pipe(line) || posix_spawn_file_actions_init(&to) || posix_spawn_file_actions_adddup2(&to, line[1], 1) || posix_spawn(&child, argv[0], &to, NULL, args, environ))
			return printf("no second process\n"), 2;
		close(line[1]);
		FILE *said = fdopen(line[0], "r");
		usleep(1500000);   // (its window, its shaders)
		char text[256];
		int wrong = 0, frames = 0;
		double longest = 0;
		#define ASK() (kill(child, SIGUSR1), fgets(text, sizeof text, said) && sscanf(text, "%d %lf", &frames, &longest) == 2)
		if (!ASK()) {
			printf("the second process: %s\n", text), wrong = 1;
		}
		for (int i = 0; i < count && !wrong; i++) {
			const int ms = argc > 1 ? atoi(argv[i + 1]) : kShort[i];
			double least = 1e9, most = 0;
			for (int k = 0; k < 3 && !wrong; k++) {
				took = turn(p, out, (uint32_t)(ms * each));
				wrong = took < 0, least = MIN(least, took), most = MAX(most, took);
				usleep(30000);
			}
			if (wrong || !ASK()) {
				wrong = 1, printf("%d ms: FAILED%s%s\n", ms, took < 0 ? "" : ", the second process: ", took < 0 ? "" : text);
				break;
			}
			printf("%d ms: three dispatches of %.0f to %.0f ms, %d frames meanwhile, the longest %.0f ms\n", ms, least, most, frames, longest);
		}
		kill(child, SIGTERM);
		int status = 0;
		waitpid(child, &status, 0);
		wrong |= status != 0;
		printf("long-dispatch-probe: %s\n", wrong ? "FAILED" : "ok");
		return wrong;
	}
}
