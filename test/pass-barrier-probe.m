// pass-barrier-probe: a draw that reads what the draws before it in the pass drew, through an argument buffer and behind a memory barrier of the
// render encoder (a Mac GPU's way; MoltenVK's subpass self-dependencies): the pass's own target at the pixel's place, another attachment, the
// depth. Each step moves the channels round by one or adds one, so a step that read what was there before shows. Exit 1 when a case is wrong.
//
//   clang -arch x86_64 -mmacosx-version-min=13.0 -fobjc-arc -framework Metal -framework Foundation test/pass-barrier-probe.m -o pass-barrier-probe
//   ./pass-barrier-probe [first [last]]   (all without)
#import <Metal/Metal.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#pragma clang diagnostic ignored "-Wdeprecated-declarations"   // (textureBarrier)

static NSString *const kSource = @"#include <metal_stdlib>\n"
"using namespace metal;\n"
"vertex float4 full(uint v [[vertex_id]]) { return float4(float2(v & 1, v >> 1) * 4 - 1, 0.5, 1); }\n"
"template <typename T> struct Args { T t; };\n"
"static uint4 pattern(float4 p, uint s) { const uint x = p.x, y = p.y; return uint4(x & 63, y & 63, (x + y) & 63, (x ^ y) & 63) + 1 + 64 * (s & 1); }\n"
"fragment float4 first8(float4 p [[position]]) { return float4(pattern(p, 0)) / 255; }\n"
"fragment float4 firstF(float4 p [[position]]) { return float4(pattern(p, 0)); }\n"
"fragment uint4 firstU(float4 p [[position]]) { return pattern(p, 0); }\n"
"fragment float4 firstS(float4 p [[position]], uint s [[sample_id]]) { return float4(pattern(p, s)) / 255; }\n"
"struct Depth { float4 colour [[color(0)]]; float z [[depth(any)]]; };\n"
"fragment Depth firstZ(float4 p [[position]]) { return { float4(0), float(uint(p.x) + 64 * uint(p.y)) / 4096 }; }\n"
"fragment float4 turnF(float4 p [[position]], constant Args<texture2d<float>> &a [[buffer(0)]]) { return a.t.read(uint2(p.xy)).yzwx; }\n"
"fragment uint4 turnU(float4 p [[position]], constant Args<texture2d<uint>> &a [[buffer(0)]]) { return a.t.read(uint2(p.xy)).yzwx; }\n"
"fragment float4 turnS(float4 p [[position]], uint s [[sample_id]], constant Args<texture2d_ms<float>> &a [[buffer(0)]]) { return a.t.read(uint2(p.xy), s).yzwx; }\n"
"fragment float4 turnZ(float4 p [[position]], constant Args<depth2d<float>> &a [[buffer(0)]]) { return float4(uint4(a.t.read(uint2(p.xy)) * 4096) >> uint4(0, 4, 8, 12) & 15) / 255; }\n"
"struct Other { float4 colour [[color(1)]]; };\n"
"fragment Other turnOther(float4 p [[position]], constant Args<texture2d<float>> &a [[buffer(0)]]) { return { a.t.read(uint2(p.xy)).yzwx }; }\n"
"fragment uint4 zero() { return 0; }\n"
"fragment uint4 more(float4 p [[position]], constant Args<texture2d<uint>> &a [[buffer(0)]]) { return a.t.read(uint2(p.xy)) + 1; }\n"
"kernel void samples(texture2d_ms<float> t [[texture(0)]], device float4 *out [[buffer(0)]], uint2 at [[thread_position_in_grid]]) {\n"
"  for (uint s = 0; s < t.get_num_samples(); s++) out[(at.x + t.get_width() * at.y) * t.get_num_samples() + s] = t.read(at, s); }\n";

enum { kResources, kTextures, kTargets, kOld };   // memoryBarrierWithResources, memoryBarrierWithScope: textures or render targets, textureBarrier
enum { kOwn, kOther, kZ };                        // what is read: the target itself, the other attachment, the depth
typedef struct { const char *name; MTLPixelFormat format; NSString *first, *turn; int side, samples, steps, barrier, reads; BOOL secondPass; } Case;
static id<MTLDevice> gDevice;
static id<MTLCommandQueue> gQueue;
static id<MTLLibrary> gLibrary;
static int gCase, gFrom = 1, gTo = 1 << 30, gRun, gWrong;

static id<MTLTexture> texture(MTLPixelFormat format, int side, int samples) {
	MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:side height:side mipmapped:NO];
	d.textureType = samples > 1 ? MTLTextureType2DMultisample : MTLTextureType2D;
	d.sampleCount = samples, d.storageMode = MTLStorageModePrivate, d.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
	return [gDevice newTextureWithDescriptor:d];
}

static void barrier(id<MTLRenderCommandEncoder> e, int kind, id<MTLResource> r) {
	const MTLRenderStages from = MTLRenderStageFragment, to = MTLRenderStageFragment;
	if (kind == kResources)
		[e memoryBarrierWithResources:&r count:1 afterStages:from beforeStages:to];
	else if (kind == kOld)
		[e textureBarrier];
	else
		[e memoryBarrierWithScope:kind == kTextures ? MTLBarrierScopeTextures : MTLBarrierScopeRenderTargets afterStages:from beforeStages:to];
}

static int bytesOf(MTLPixelFormat f) { return f == MTLPixelFormatRGBA32Float || f == MTLPixelFormatRGBA32Uint ? 16 : f == MTLPixelFormatRGBA16Float ? 8 : 4; }

// Channel c (as the shader names them) of a texel, as the number the pattern has there
static double valueOf(MTLPixelFormat f, const uint8_t *at, int c) {
	switch (f) {
	case MTLPixelFormatRGBA32Float: return ((const float *)at)[c];
	case MTLPixelFormatRGBA32Uint: return ((const uint32_t *)at)[c];
	case MTLPixelFormatRGBA16Float: return ((const _Float16 *)at)[c];
	case MTLPixelFormatBGRA8Unorm: return at[c == 3 ? 3 : 2 - c];
	default: return at[c];
	}
}

static NSString *one(const Case *c) {
	NSError *error = nil;
	const int n = c->samples, side = c->side, bytes = bytesOf(c->format);
	const BOOL two = c->reads == kOther, z = c->reads == kZ;
	id<MTLRenderPipelineState> made[2];
	for (int k = 0; k < 2; k++) {
		MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
		d.vertexFunction = [gLibrary newFunctionWithName:@"full"], d.fragmentFunction = [gLibrary newFunctionWithName:k ? c->turn : c->first];
		d.colorAttachments[0].pixelFormat = c->format, d.rasterSampleCount = n;
		if (two)
			d.colorAttachments[1].pixelFormat = c->format;
		if (z)
			d.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
		if (!(made[k] = [gDevice newRenderPipelineStateWithDescriptor:d error:&error]))
			return [@"no pipeline: " stringByAppendingString:error.localizedDescription ?: @""];
	}
	id<MTLTexture> target = texture(c->format, side, n), other = two ? texture(c->format, side, n) : nil, depth = z ? texture(MTLPixelFormatDepth32Float, side, 1) : nil;
	id<MTLTexture> read = z ? depth : target, result = two ? other : target;
	id<MTLBuffer> args = [gDevice newBufferWithLength:8 options:MTLResourceStorageModeShared];
	*(MTLResourceID *)args.contents = read.gpuResourceID;
	id<MTLBuffer> out = [gDevice newBufferWithLength:(NSUInteger)side * side * (n > 1 ? 16 * n : bytes) options:MTLResourceStorageModeShared];
	MTLDepthStencilDescriptor *dd = [MTLDepthStencilDescriptor new];
	dd.depthCompareFunction = MTLCompareFunctionAlways, dd.depthWriteEnabled = YES;
	id<MTLDepthStencilState> writes = [gDevice newDepthStencilStateWithDescriptor:dd];
	dd.depthWriteEnabled = NO;
	id<MTLDepthStencilState> leaves = [gDevice newDepthStencilStateWithDescriptor:dd];
	id<MTLCommandBuffer> b = [gQueue commandBuffer];
	MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
	pass.colorAttachments[0].texture = target, pass.colorAttachments[0].loadAction = MTLLoadActionClear, pass.colorAttachments[0].storeAction = MTLStoreActionStore;
	if (two)
		pass.colorAttachments[1].texture = other, pass.colorAttachments[1].loadAction = MTLLoadActionClear, pass.colorAttachments[1].storeAction = MTLStoreActionStore;
	if (z)
		pass.depthAttachment.texture = depth, pass.depthAttachment.loadAction = MTLLoadActionClear, pass.depthAttachment.storeAction = MTLStoreActionStore;
	id<MTLRenderCommandEncoder> e = [b renderCommandEncoderWithDescriptor:pass];
	[e setRenderPipelineState:made[0]];
	[e setDepthStencilState:writes];
	[e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
	if (c->secondPass) {   // the next pass keeps the targets, and starts with the barrier
		[e endEncoding];
		pass.colorAttachments[0].loadAction = MTLLoadActionLoad;
		e = [b renderCommandEncoderWithDescriptor:pass];
	}
	[e setRenderPipelineState:made[1]];
	[e setDepthStencilState:leaves];
	[e useResource:read usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
	[e setFragmentBuffer:args offset:0 atIndex:0];
	for (int s = 0; s < c->steps; s++) {
		barrier(e, c->barrier, read);
		[e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
	}
	[e endEncoding];
	if (n > 1) {
		id<MTLComputePipelineState> dump = [gDevice newComputePipelineStateWithFunction:[gLibrary newFunctionWithName:@"samples"] error:&error];
		if (!dump)
			return error.localizedDescription;
		id<MTLComputeCommandEncoder> k = [b computeCommandEncoder];
		[k setComputePipelineState:dump];
		[k setTexture:result atIndex:0];
		[k setBuffer:out offset:0 atIndex:0];
		[k dispatchThreads:MTLSizeMake(side, side, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
		[k endEncoding];
	} else {
		id<MTLBlitCommandEncoder> blit = [b blitCommandEncoder];
		[blit copyFromTexture:result sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(side, side, 1) toBuffer:out
		    destinationOffset:0 destinationBytesPerRow:side * bytes destinationBytesPerImage:(NSUInteger)side * side * bytes];
		[blit endEncoding];
	}
	dispatch_semaphore_t done = dispatch_semaphore_create(0);
	[b addCompletedHandler:^(id<MTLCommandBuffer> x) { dispatch_semaphore_signal(done); }];
	[b commit];
	if (dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 10 * NSEC_PER_SEC)))
		return @"did not finish";
	if (b.status != MTLCommandBufferStatusCompleted)
		return b.error.localizedDescription ?: @"failed";

	int wrong = 0;
	NSString *shown = nil;
	const BOOL adds = [c->turn isEqual:@"more"];
	for (int i = 0; i < side * side * n; i++) {
		const uint32_t x = i / n % side, y = i / n / side, s = i % n & 1;
		const uint32_t start[4] = { (x & 63) + 1 + 64 * s, (y & 63) + 1 + 64 * s, ((x + y) & 63) + 1 + 64 * s, ((x ^ y) & 63) + 1 + 64 * s };
		BOOL bad = NO;
		for (int k = 0; k < 4; k++) {
			const double want = adds ? c->steps : z ? (x + 64 * y) >> 4 * k & 15 : start[(k + c->steps) & 3];
			const double got = n > 1 ? round(((const float *)out.contents)[4 * i + k] * 255) : valueOf(c->format, (const uint8_t *)out.contents + (size_t)i * bytes, k);
			if (got != want && !shown)
				shown = [NSString stringWithFormat:@"first at %u, %u, sample %d, channel %d: %g, not %g", x, y, i % n, k, got, want];
			bad |= got != want;
		}
		wrong += bad;
	}
	return wrong ? [NSString stringWithFormat:@"%d of %d samples wrong, %@", wrong, side * side * n, shown] : nil;
}

static void run(Case c) {
	if (++gCase < gFrom || gCase > gTo)
		return;
	@autoreleasepool {
		static const char *const kinds[] = { "memoryBarrierWithResources", "memoryBarrierWithScope textures", "memoryBarrierWithScope render targets", "textureBarrier" };
		if (![gDevice supportsTextureSampleCount:c.samples]) {
			printf("%3d %s: skipped, no %d samples\n", gCase, c.name, c.samples);
			return;
		}
		NSString *why = one(&c);
		gRun++, gWrong += why != nil;
		printf("%3d %s, %d x %d, %dx, %d step%s, %s: %s%s\n", gCase, c.name, c.side, c.side, c.samples, c.steps, c.steps > 1 ? "s" : "", kinds[c.barrier],
		       why ? "FAIL  " : "ok", why ? why.UTF8String : "");
		fflush(stdout);
	}
}

int main(int argc, char **argv) {
	@autoreleasepool {
		alarm(40);
		if (argc > 1)
			gFrom = atoi(argv[1]), gTo = argc > 2 ? atoi(argv[2]) : gFrom;
		NSError *error = nil;
		gDevice = MTLCreateSystemDefaultDevice(), gQueue = [gDevice newCommandQueue];
		gLibrary = [gDevice newLibraryWithSource:kSource options:nil error:&error];
		printf("%s\n", gDevice.name.UTF8String);
		if (!gLibrary) {
			printf("no library: %s\n", error.localizedDescription.UTF8String);
			return 1;
		}
		const MTLPixelFormat rgba8 = MTLPixelFormatRGBA8Unorm;
		for (int k = 0; k < 4; k++) {
			run((Case) { "its own target", rgba8, @"first8", @"turnF", 64, 1, 1, k, kOwn });
			run((Case) { "its own target, a second pass", rgba8, @"first8", @"turnF", 64, 1, 1, k, kOwn, YES });
			run((Case) { "another attachment", rgba8, @"first8", @"turnOther", 64, 1, 1, k, kOther });
			run((Case) { "the depth", rgba8, @"firstZ", @"turnZ", 64, 1, 1, k, kZ });
		}
		run((Case) { "BGRA8", MTLPixelFormatBGRA8Unorm, @"first8", @"turnF", 64, 1, 3, kResources, kOwn });
		run((Case) { "RGBA16Float", MTLPixelFormatRGBA16Float, @"firstF", @"turnF", 64, 1, 3, kResources, kOwn });
		run((Case) { "RGBA32Float", MTLPixelFormatRGBA32Float, @"firstF", @"turnF", 64, 1, 3, kResources, kOwn });
		run((Case) { "RGBA32Uint", MTLPixelFormatRGBA32Uint, @"firstU", @"turnU", 64, 1, 3, kResources, kOwn });
		for (int n = 2; n <= 8; n *= 2)
			run((Case) { "its own samples", rgba8, @"firstS", @"turnS", 64, n, 3, kResources, kOwn });
		run((Case) { "a large target", rgba8, @"first8", @"turnF", 2048, 1, 7, kResources, kOwn });
		run((Case) { "many steps", MTLPixelFormatRGBA32Uint, @"zero", @"more", 64, 1, 300, kResources, kOwn });
		printf("%d of %d cases wrong\n", gWrong, gRun);
	}
	return gWrong != 0;
}
