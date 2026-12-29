// early-fragment-probe: when the depth and stencil tests run. A fragment function that writes memory runs for the fragments that fail them too,
// and what it discards is not written; one with [[early_fragment_tests]] runs only for those that pass, and their depth, stencil and samples
// are written and counted whatever it then discards. Every pixel and sample against what the CPU works out. Exit 1 when a case is wrong.
//
//   clang -arch x86_64 -mmacosx-version-min=13.0 -fobjc-arc -framework Metal -framework Foundation test/early-fragment-probe.m -o early-fragment-probe
//   ./early-fragment-probe [first [last]]   (all without)
#import <Metal/Metal.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

static NSString *const kSource = @"#include <metal_stdlib>\n"
"using namespace metal;\n"
"vertex float4 full(uint v [[vertex_id]], constant float &z [[buffer(0)]]) { return float4(float2(v & 1, v >> 1) * 2 - 1, z, 1); }\n"
"struct Args { device atomic_uint *ran; };\n"
"struct Masked { float4 colour [[color(0)]]; uint mask [[sample_mask]]; };\n"
"#define AT uint(p.x) + 64 * uint(p.y)\n"
"#define NOTHING float4 p [[position]]\n"
"#define BUFFER float4 p [[position]], device atomic_uint *ran [[buffer(0)]]\n"
"#define ARGUMENT float4 p [[position]], constant Args &args [[buffer(0)]]\n"
"#define TEXTURE float4 p [[position]], texture2d<uint, access::write> ran [[texture(0)]]\n"
"#define COUNT(to) atomic_fetch_add_explicit(&to[AT], 1, memory_order_relaxed);\n"
"#define ODD (uint(p.x) & 1)\n"
"#define KINDS(name, how, store, ...) \\\n"
"  how fragment float4 name##_plain(__VA_ARGS__) { store return float4(1); } \\\n"
"  how fragment float4 name##_discard(__VA_ARGS__) { store if (ODD) discard_fragment(); return float4(1); } \\\n"
"  how fragment Masked name##_mask(__VA_ARGS__) { store return { float4(1), ODD ? 0x55u : 0xffu }; } \\\n"
"  how fragment float4 name##_coverage(__VA_ARGS__) { store return float4(1, 1, 1, ODD ? 0 : 1); } \\\n"
"  how fragment void name##_void(__VA_ARGS__) { store if (ODD) discard_fragment(); }\n"
"#define BOTH(name, store, ...) KINDS(late_##name, , store, __VA_ARGS__) KINDS(early_##name, [[early_fragment_tests]], store, __VA_ARGS__)\n"
"BOTH(nothing, , NOTHING) BOTH(buffer, COUNT(ran), BUFFER) BOTH(argument, COUNT(args.ran), ARGUMENT)\n"
"BOTH(texture, ran.write(uint4(1), uint2(p.xy));, TEXTURE)\n"
"fragment void setup() {}\n"
"kernel void depths(depth2d<float> t [[texture(0)]], device float *out [[buffer(0)]], uint2 at [[thread_position_in_grid]]) { out[at.x + 64 * at.y] = t.read(at); }\n"
"kernel void samples(depth2d_ms<float> t [[texture(0)]], device float *out [[buffer(0)]], uint2 at [[thread_position_in_grid]]) {\n"
"  for (uint s = 0; s < t.get_num_samples(); s++) out[(at.x + 64 * at.y) * t.get_num_samples() + s] = t.read(at, s); }\n";

enum { kSide = 64, kPixels = kSide * kSide };
typedef struct { int samples; BOOL early, stencil; const char *store, *kind; BOOL readOnly, bare, both; } Case;   // readOnly: nothing written but by the shader; bare: no colour attachment; both: the depth
                                                                                                                 // of a Depth32Float_Stencil8, cleared with its stencil
static id<MTLDevice> gDevice;
static id<MTLCommandQueue> gQueue;
static id<MTLLibrary> gLibrary;
static int gCase, gFrom = 1, gTo = 1 << 30, gRun, gWrong;

static id<MTLTexture> texture(MTLPixelFormat format, int samples, MTLTextureUsage usage) {
	MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:kSide height:kSide mipmapped:NO];
	d.textureType = samples > 1 ? MTLTextureType2DMultisample : MTLTextureType2D;
	d.sampleCount = samples, d.storageMode = MTLStorageModePrivate, d.usage = usage;
	return [gDevice newTextureWithDescriptor:d];
}

static id<MTLRenderPipelineState> pipeline(NSString *fragment, const Case *c, BOOL colour, NSError **error) {
	MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
	d.vertexFunction = [gLibrary newFunctionWithName:@"full"], d.fragmentFunction = [gLibrary newFunctionWithName:fragment];
	d.colorAttachments[0].pixelFormat = c->bare ? MTLPixelFormatInvalid : MTLPixelFormatRGBA8Unorm;
	d.colorAttachments[0].writeMask = colour ? MTLColorWriteMaskAll : MTLColorWriteMaskNone;
	d.rasterSampleCount = c->samples;
	d.alphaToCoverageEnabled = !strcmp(c->kind, "coverage");
	if (c->stencil)
		d.stencilAttachmentPixelFormat = MTLPixelFormatStencil8;
	else
		d.depthAttachmentPixelFormat = c->both ? MTLPixelFormatDepth32Float_Stencil8 : MTLPixelFormatDepth32Float;
	if (c->both)
		d.stencilAttachmentPixelFormat = MTLPixelFormatDepth32Float_Stencil8;
	return [gDevice newRenderPipelineStateWithDescriptor:d error:error];
}

static id<MTLDepthStencilState> state(const Case *c, BOOL setup) {
	MTLDepthStencilDescriptor *d = [MTLDepthStencilDescriptor new];
	if (c->stencil) {
		MTLStencilDescriptor *s = [MTLStencilDescriptor new];
		s.stencilCompareFunction = setup ? MTLCompareFunctionAlways : MTLCompareFunctionEqual;
		s.depthStencilPassOperation = setup ? MTLStencilOperationReplace : c->readOnly ? MTLStencilOperationKeep : MTLStencilOperationIncrementClamp;
		d.frontFaceStencil = d.backFaceStencil = s;
	} else {
		d.depthCompareFunction = setup ? MTLCompareFunctionAlways : MTLCompareFunctionLess, d.depthWriteEnabled = setup || !c->readOnly;
	}
	return [gDevice newDepthStencilStateWithDescriptor:d];
}

// The left half fails: a depth of 0.25 there, or a stencil value of 5. Then all of the target at 0.5, or where the stencil is 0.
static NSString *one(const Case *c) {
	NSError *error = nil;
	const int n = c->samples;
	const BOOL isTexture = !strcmp(c->store, "texture"), isArgument = !strcmp(c->store, "argument"), stores = strcmp(c->store, "nothing") != 0;
	const BOOL isVoid = !strcmp(c->kind, "void");
	NSString *name = [NSString stringWithFormat:@"%s_%s_%s", c->early ? "early" : "late", c->store, c->kind];
	id<MTLRenderPipelineState> first = pipeline(@"setup", c, NO, &error), second = first ? pipeline(name, c, !isVoid && !c->readOnly && !c->bare, &error) : nil;
	id<MTLComputePipelineState> dump = [gDevice newComputePipelineStateWithFunction:[gLibrary newFunctionWithName:n > 1 ? @"samples" : @"depths"] error:&error];
	if (!second || !dump)
		return [@"no pipeline: " stringByAppendingString:error.localizedDescription ?: @""];
	const MTLResourceOptions shared = MTLResourceStorageModeShared;
	id<MTLBuffer> ran = [gDevice newBufferWithLength:kPixels * 4 options:shared], counted = [gDevice newBufferWithLength:8 options:shared];
	id<MTLBuffer> tested = [gDevice newBufferWithLength:kPixels * 4 * n options:shared], colours = [gDevice newBufferWithLength:kPixels * 4 options:shared];
	id<MTLBuffer> args = [gDevice newBufferWithLength:8 options:shared];
	*(uint64_t *)args.contents = ran.gpuAddress;
	id<MTLTexture> target = texture(MTLPixelFormatRGBA8Unorm, n, MTLTextureUsageRenderTarget), seen = nil;
	id<MTLTexture> test = texture(c->stencil ? MTLPixelFormatStencil8 : c->both ? MTLPixelFormatDepth32Float_Stencil8 : MTLPixelFormatDepth32Float, n, MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead);
	id<MTLTexture> single = n > 1 ? texture(MTLPixelFormatRGBA8Unorm, 1, MTLTextureUsageRenderTarget) : target;
	id<MTLCommandBuffer> b = [gQueue commandBuffer];
	if (isTexture) {
		seen = texture(MTLPixelFormatR32Uint, 1, MTLTextureUsageShaderWrite);
		id<MTLBlitCommandEncoder> blit = [b blitCommandEncoder];
		[blit copyFromBuffer:ran sourceOffset:0 sourceBytesPerRow:kSide * 4 sourceBytesPerImage:kPixels * 4 sourceSize:MTLSizeMake(kSide, kSide, 1)
		           toTexture:seen destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
		[blit endEncoding];
	}
	MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
	if (!c->bare) {
		pass.colorAttachments[0].texture = target, pass.colorAttachments[0].loadAction = MTLLoadActionClear;
		pass.colorAttachments[0].storeAction = n > 1 ? MTLStoreActionMultisampleResolve : MTLStoreActionStore;
		pass.colorAttachments[0].resolveTexture = n > 1 ? single : nil;
	}
	MTLRenderPassAttachmentDescriptor *a = c->stencil ? (id)pass.stencilAttachment : (id)pass.depthAttachment;
	a.texture = test, a.loadAction = MTLLoadActionClear, a.storeAction = MTLStoreActionStore;
	pass.depthAttachment.clearDepth = 1;
	if (c->both)
		pass.stencilAttachment.texture = test, pass.stencilAttachment.loadAction = MTLLoadActionClear, pass.stencilAttachment.storeAction = MTLStoreActionStore;
	pass.visibilityResultBuffer = counted;
	id<MTLRenderCommandEncoder> e = [b renderCommandEncoderWithDescriptor:pass];
	const float near = 0.25f, middle = 0.5f;
	// One triangle over all of the target, inside a viewport four times as wide: one that leaves the clip volume may be cut in two, and the
	// fragment function then runs twice for the pixels on the cut
	[e setViewport:(MTLViewport) { 0, -3 * kSide, 4 * kSide, 4 * kSide, 0, 1 }];
	[e setRenderPipelineState:first];
	[e setDepthStencilState:state(c, YES)];
	[e setStencilReferenceValue:5];
	[e setScissorRect:(MTLScissorRect) { 0, 0, kSide / 2, kSide }];
	[e setVertexBytes:&near length:4 atIndex:0];
	[e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
	[e setRenderPipelineState:second];
	[e setDepthStencilState:state(c, NO)];
	[e setStencilReferenceValue:0];
	[e setScissorRect:(MTLScissorRect) { 0, 0, kSide, kSide }];
	[e setVertexBytes:&middle length:4 atIndex:0];
	if (isArgument)
		[e useResource:ran usage:MTLResourceUsageRead | MTLResourceUsageWrite stages:MTLRenderStageFragment];
	if (isTexture)
		[e setFragmentTexture:seen atIndex:0];
	else if (stores)
		[e setFragmentBuffer:isArgument ? args : ran offset:0 atIndex:0];
	[e setVisibilityResultMode:MTLVisibilityResultModeCounting offset:0];
	[e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
	[e endEncoding];
	if (!c->stencil) {
		id<MTLComputeCommandEncoder> k = [b computeCommandEncoder];
		[k setComputePipelineState:dump];
		[k setTexture:test atIndex:0];
		[k setBuffer:tested offset:0 atIndex:0];
		[k dispatchThreads:MTLSizeMake(kSide, kSide, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
		[k endEncoding];
	}
	id<MTLBlitCommandEncoder> blit = [b blitCommandEncoder];
	void (^out)(id<MTLTexture>, id<MTLBuffer>, int) = ^(id<MTLTexture> t, id<MTLBuffer> to, int bytes) {
		[blit copyFromTexture:t sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(kSide, kSide, 1) toBuffer:to
		    destinationOffset:0 destinationBytesPerRow:kSide * bytes destinationBytesPerImage:kPixels * bytes];
	};
	out(single, colours, 4);
	if (isTexture)
		out(seen, ran, 4);
	if (c->stencil)
		out(test, tested, 1);
	[blit endEncoding];
	dispatch_semaphore_t done = dispatch_semaphore_create(0);
	[b addCompletedHandler:^(id<MTLCommandBuffer> x) { dispatch_semaphore_signal(done); }];
	[b commit];
	if (dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 10 * NSEC_PER_SEC)))
		return @"did not finish";
	if (b.status != MTLCommandBufferStatusCompleted)
		return b.error.localizedDescription ?: @"failed";

	int ranWrong = 0, testWrong = 0, colourWrong = 0, firstRan = -1;
	uint64_t count = 0;
	for (int i = 0; i < kPixels; i++) {
		const int x = i % kSide;
		const BOOL passes = x >= kSide / 2, odd = x & 1;
		const uint32_t all = (1u << n) - 1, kept = !odd || !strcmp(c->kind, "plain") ? all : !strcmp(c->kind, "mask") ? 0x55 & all : 0;
		const uint32_t tests = !passes ? 0 : c->early ? all : kept;   // the samples whose depth or stencil is written, and that count
		count += __builtin_popcount(tests);
		if (stores && ((const uint32_t *)ran.contents)[i] != (passes || !c->early) && !ranWrong++)
			firstRan = i;
		for (int s = 0; s < n; s++) {
			const BOOL wrote = !c->readOnly && (tests >> s & 1);
			testWrong += c->stencil ? ((const uint8_t *)tested.contents)[i] != (passes ? wrote : 5)
			                        : ((const float *)tested.contents)[i * n + s] != (wrote ? middle : passes ? 1 : near);
		}
		if (c->bare)
			continue;
		const int want = !passes || isVoid || c->readOnly ? 0 : 255 * __builtin_popcount(kept) / n, got = ((const uint8_t *)colours.contents)[4 * i];
		colourWrong += abs(got - want) > 1;
	}
	const uint64_t got = *(const uint64_t *)counted.contents;
	if (!ranWrong && !testWrong && !colourWrong && got == count)
		return nil;
	NSString *at = firstRan < 0 ? @"" : [NSString stringWithFormat:@" (the first at %d, %d: %u times)", firstRan % kSide, firstRan / kSide, ((const uint32_t *)ran.contents)[firstRan]];
	return [NSString stringWithFormat:@"runs: %d pixels%@, %s: %d samples, colour: %d pixels, counted %llu, not %llu", ranWrong, at,
	                                  c->stencil ? "stencil" : "depth", testWrong, colourWrong, got, count];
}

static void run(Case c) {
	if (++gCase < gFrom || gCase > gTo)
		return;
	@autoreleasepool {
		NSString *why = one(&c);
		gRun++, gWrong += why != nil;
		printf("%3d %-5s %dx %-7s writes %-8s %-8s%s %s%s\n", gCase, c.early ? "early" : "late", c.samples, c.stencil ? "stencil" : "depth", c.store, c.kind,
		       c.readOnly ? ", tests only" : c.bare ? ", no colour attachment" : c.both ? ", with a stencil" : "", why ? "FAIL  " : "ok", why ? why.UTF8String : "");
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
		static const char *const stores[] = { "nothing", "buffer", "argument", "texture" };
		for (int early = 0; early < 2; early++)
			for (int stencil = 0; stencil < 2; stencil++)
				for (int s = 0; s < 4; s++)
					for (int k = 0; k < 3; k++)
						run((Case) { 1, early, stencil, stores[s], k == 0 ? "plain" : k == 1 ? "discard" : "void" });
		for (int early = 0; early < 2; early++)
			for (int s = 1; s < 4; s++)
				run((Case) { 1, early, NO, stores[s], "plain", YES });
		for (int n = 2; n <= 8; n *= 2)
			for (int early = 0; early < 2 && [gDevice supportsTextureSampleCount:n]; early++)
				for (int s = 0; s < 3; s++)
					for (int k = 0; k < 3; k++)
						run((Case) { n, early, NO, stores[s], k == 0 ? "mask" : k == 1 ? "coverage" : "discard" });
		for (int early = 0; early < 2; early++)
			for (int stencil = 0; stencil < 2; stencil++)
				for (int k = 0; k < 3; k++)
					run((Case) { 1, early, stencil, "nothing", k == 0 ? "plain" : k == 1 ? "discard" : "void", NO, YES });
		for (int early = 0; early < 2; early++)
			for (int s = 0; s < 4; s++)
				for (int k = 0; k < 3; k++)
					run((Case) { 1, early, NO, stores[s], k == 0 ? "plain" : k == 1 ? "discard" : "void", NO, NO, YES });
		printf("%d of %d cases wrong\n", gWrong, gRun);
	}
	return gWrong != 0;
}
