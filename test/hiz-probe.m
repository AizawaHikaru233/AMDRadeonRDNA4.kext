// Hierarchical depth (RDNA4_HIZ=0: off) against depth buffers without it. The same random passes go into a depth
// texture of its own, which has it, and into one from a heap, which never does: depths and colours must be the same bits. Passes of
// constant depths are also worked out on the CPU, so that a mistake both share is seen. Offscreen; each command buffer is short.
//   clang -arch x86_64 -arch arm64 -mmacosx-version-min=14.0 -fobjc-arc -w -framework Metal -framework Foundation -framework CoreGraphics test/hiz-probe.m -o hiz-probe
//   hiz-probe flat | mixed | stencil | speed      (each stage uses more; none: the first three. speed: the card's rate for hidden pixels, of a
//   depth alone and of one with a stencil that is cleared too)
#import <Metal/Metal.h>
#include <math.h>

static NSString *const kSource = @"#include <metal_stdlib>\nusing namespace metal;\n"
	"struct V { float4 at [[position]]; };\n"
	// one triangle over the viewport; z: the depth at the left bottom, its rise to the right and to the top
	"vertex V v(uint i [[vertex_id]], constant float4 &z [[buffer(0)]]) { float2 p = float2(i == 1 ? 3 : -1, i == 2 ? 3 : -1);\n"
	"  return { float4(p, z.x + z.y * (p.x + 1) / 2 + z.z * (p.y + 1) / 2, 1) }; }\n"
	"fragment float f(constant float &c [[buffer(0)]]) { return c; }\n"
	"fragment float holes(V in [[stage_in]], constant float &c [[buffer(0)]]) { uint2 p = uint2(in.at.xy); if ((p.x / 3 + p.y / 5) & 1) discard_fragment(); return c; }\n"
	"struct O { float c [[color(0)]]; float z [[depth(any)]]; };\n"
	"fragment O gives(V in [[stage_in]], constant float &c [[buffer(0)]]) { uint2 p = uint2(in.at.xy); return { c, float((p.x * 7 + p.y * 13) & 63) / 64 }; }\n"
	"kernel void look(depth2d<float, access::read> z [[texture(0)]], device float *out [[buffer(0)]], uint2 p [[thread_position_in_grid]]) { out[p.y * z.get_width() + p.x] = z.read(p); }\n";

static uint32_t gSeed;
static uint32_t rnd(uint32_t n) { gSeed ^= gSeed << 13, gSeed ^= gSeed >> 17, gSeed ^= gSeed << 5; return gSeed % n; }
static BOOL passes(MTLCompareFunction f, float a, float b)
{
	return f == MTLCompareFunctionAlways || (f == MTLCompareFunctionLess && a < b) || (f == MTLCompareFunctionLessEqual && a <= b) || (f == MTLCompareFunctionGreater && a > b) ||
	       (f == MTLCompareFunctionGreaterEqual && a >= b) || (f == MTLCompareFunctionEqual && a == b) || (f == MTLCompareFunctionNotEqual && a != b);
}

enum { kFlat = 1, kMixed, kStencil };
static id<MTLDevice> gDev;
static id<MTLCommandQueue> gQueue;
static id<MTLRenderPipelineState> gPipe[3][3];   // format, fragment function
static id<MTLComputePipelineState> gLook;
static id<MTLDepthStencilState> gState[8][2][2];   // compare, write, stencil tested
static const MTLPixelFormat kFormats[] = { MTLPixelFormatDepth32Float, MTLPixelFormatDepth16Unorm, MTLPixelFormatDepth32Float_Stencil8 };

static id<MTLTexture> target(MTLPixelFormat format, int w, int h, id<MTLHeap> heap)
{
	MTLTextureDescriptor *t = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:w height:h mipmapped:NO];
	t.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead, t.storageMode = MTLStorageModePrivate;
	return heap ? [heap newTextureWithDescriptor:t] : [gDev newTextureWithDescriptor:t];
}
static id<MTLTexture> inHeap(MTLPixelFormat format, int w, int h)
{
	MTLTextureDescriptor *t = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:w height:h mipmapped:NO];
	t.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead, t.storageMode = MTLStorageModePrivate;
	MTLHeapDescriptor *hd = [MTLHeapDescriptor new];
	const MTLSizeAndAlign need = [gDev heapTextureSizeAndAlignWithDescriptor:t];
	hd.storageMode = MTLStorageModePrivate, hd.size = need.size + need.align;
	return target(format, w, h, [gDev newHeapWithDescriptor:hd]);
}

// The passes of `seed` into `depth` and a colour of its own; the depths and colours in `z` and `c`, what the CPU makes of them in wantZ, wantC
static NSError *run(uint32_t seed, int stage, int f, id<MTLTexture> depth, float *z, float *c, float *wantZ, float *wantC)
{
	const int w = (int)depth.width, h = (int)depth.height, n = w * h;
	gSeed = seed * 2654435761u | 1;
	id<MTLTexture> colour = target(MTLPixelFormatR32Float, w, h, nil);
	id<MTLBuffer> outZ = [gDev newBufferWithLength:n * 4 options:0], outC = [gDev newBufferWithLength:((w * 4 + 255) & ~255) * h options:0], in = [gDev newBufferWithLength:n * 4 options:0];
	id<MTLCommandBuffer> cb = [gQueue commandBuffer];
	float tag = 0;
	const int count = 1 + rnd(4);
	for (int p = 0; p < count; p++) {
		static const float clears[] = { 1, 0, 0.5, 0.3, 0.999999, 1e-6 };
		const BOOL load = p && rnd(2);
		const float clear = clears[rnd(6)];
		if (stage >= kMixed && load && !rnd(3)) {   // depths written by a copy, not by a draw: some of the rows, all their columns
			const BOOL bytes2 = f == 1;
			const int from = rnd(h), rows = 1 + rnd(h - from), pitch = w * (bytes2 ? 2 : 4);
			const float v = rnd(65536) / 65535.0f;
			for (int i = 0; i < w * rows; i++)
				if (bytes2)
					((uint16_t *)in.contents)[i] = (uint16_t)lrintf(v * 65535);
				else
					((float *)in.contents)[i] = v;
			id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
			[blit copyFromBuffer:in sourceOffset:0 sourceBytesPerRow:pitch sourceBytesPerImage:0 sourceSize:MTLSizeMake(w, rows, 1) toTexture:depth destinationSlice:0
			    destinationLevel:0 destinationOrigin:MTLOriginMake(0, from, 0) options:f == 2 ? MTLBlitOptionDepthFromDepthStencil : 0];
			[blit endEncoding];
			[cb commit], [cb waitUntilCompleted];   // (the CPU fills the buffer anew for the next one)
			if (cb.error)
				return cb.error;
			cb = [gQueue commandBuffer];
		}
		MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
		pass.colorAttachments[0].texture = colour, pass.colorAttachments[0].loadAction = p ? MTLLoadActionLoad : MTLLoadActionClear, pass.colorAttachments[0].storeAction = MTLStoreActionStore;
		pass.depthAttachment.texture = depth, pass.depthAttachment.loadAction = load ? MTLLoadActionLoad : MTLLoadActionClear, pass.depthAttachment.clearDepth = clear;
		pass.depthAttachment.storeAction = MTLStoreActionStore;
		if (f == 2)
			pass.stencilAttachment.texture = depth, pass.stencilAttachment.loadAction = p ? MTLLoadActionLoad : MTLLoadActionClear, pass.stencilAttachment.storeAction = MTLStoreActionStore;
		for (int i = 0; i < n; i++) {
			wantZ[i] = load ? wantZ[i] : clear;
			wantC[i] = p ? wantC[i] : 0;
		}
		id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:pass];
		const int draws = 1 + rnd(12);
		for (int d = 0; d < draws; d++) {
			const int kind = stage >= kMixed ? rnd(3) : 0, compare = 1 + rnd(7), write = rnd(3) != 0;
			const BOOL stencil = stage == kStencil && f == 2 && !rnd(3);
			const int x = rnd(w), y = rnd(h), wide = 1 + rnd(w - x), high = 1 + rnd(h - y);
			float at[4] = { rnd(17) / 16.0f, 0, 0, 0 }, near = 0, far = 1;
			tag++;
			[e setRenderPipelineState:gPipe[f][kind]];
			[e setDepthStencilState:gState[compare][write][stencil]];
			[e setStencilReferenceValue:1];
			[e setDepthBias:0 slopeScale:0 clamp:0];
			[e setDepthClipMode:MTLDepthClipModeClip];
			if (stage >= kMixed) {
				if (rnd(2))
					at[1] = rnd(200) / 100.0f - 1, at[2] = rnd(200) / 100.0f - 1;
				if (!rnd(4))
					[e setDepthClipMode:MTLDepthClipModeClamp];
				if (!rnd(4))
					near = 0.25, far = 0.75;
				if (!rnd(4))
					[e setDepthBias:(float)rnd(2000) - 1000 slopeScale:rnd(5) - 2.0f clamp:0];
			}
			[e setViewport:(MTLViewport){ 0, 0, w, h, near, far }];
			[e setScissorRect:(MTLScissorRect){ x, y, wide, high }];
			[e setVertexBytes:at length:16 atIndex:0];
			[e setFragmentBytes:&tag length:4 atIndex:0];
			[e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
			for (int j = y; stage == kFlat && j < y + high; j++)
				for (int i = x; i < x + wide; i++)
					if (passes(compare, at[0], wantZ[j * w + i])) {
						wantC[j * w + i] = tag;
						if (write)
							wantZ[j * w + i] = at[0];
					}
		}
		[e endEncoding];
	}
	id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];   // the depths as a shader reads them
	[e setComputePipelineState:gLook];
	[e setTexture:depth atIndex:0];
	[e setBuffer:outZ offset:0 atIndex:0];
	[e dispatchThreads:MTLSizeMake(w, h, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
	[e endEncoding];
	id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
	const int pitch = (w * 4 + 255) & ~255;
	[blit copyFromTexture:colour sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(w, h, 1) toBuffer:outC destinationOffset:0
	    destinationBytesPerRow:pitch destinationBytesPerImage:0];
	[blit endEncoding];
	[cb commit], [cb waitUntilCompleted];
	memcpy(z, outZ.contents, n * 4);
	for (int y = 0; y < h; y++)
		memcpy(c + y * w, (char *)outC.contents + y * pitch, w * 4);
	return cb.error;
}

// Hidden pixels a second: a near rectangle over all of it, then `quads` behind it. The card's time as the driver gives it, so long enough.
static double hidden(int f, id<MTLTexture> depth, id<MTLTexture> colour, int quads)
{
	id<MTLCommandBuffer> cb = [gQueue commandBuffer];
	MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
	pass.colorAttachments[0].texture = colour, pass.colorAttachments[0].loadAction = MTLLoadActionClear, pass.colorAttachments[0].storeAction = MTLStoreActionStore;
	pass.depthAttachment.texture = depth, pass.depthAttachment.loadAction = MTLLoadActionClear, pass.depthAttachment.clearDepth = 1, pass.depthAttachment.storeAction = MTLStoreActionStore;
	if (f == 2)
		pass.stencilAttachment.texture = depth, pass.stencilAttachment.loadAction = MTLLoadActionClear, pass.stencilAttachment.storeAction = MTLStoreActionStore;
	id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:pass];
	[e setRenderPipelineState:gPipe[f][0]];
	[e setDepthStencilState:gState[MTLCompareFunctionLess][1][0]];
	for (int i = 0; i <= quads; i++) {
		const float at[4] = { i ? 0.75 : 0.25 }, c = i;
		[e setVertexBytes:at length:16 atIndex:0];
		[e setFragmentBytes:&c length:4 atIndex:0];
		[e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
	}
	[e endEncoding];
	[cb commit], [cb waitUntilCompleted];
	return cb.error ? NAN : (double)quads * depth.width * depth.height / (cb.GPUEndTime - cb.GPUStartTime);
}

int main(int argc, char **argv)
{
	@autoreleasepool {
		setvbuf(stdout, NULL, _IOLBF, 0);
		gDev = MTLCreateSystemDefaultDevice(), gQueue = [gDev newCommandQueue];
		const char *env = getenv("RDNA4_HIZ") ?: "unset", *only = argc > 1 ? argv[1] : "";
		NSError *err = nil;
		id<MTLLibrary> lib = [gDev newLibraryWithSource:kSource options:nil error:&err];
		gLook = [gDev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"look"] error:&err];
		for (int f = 0; f < 3; f++)
			for (int k = 0; k < 3; k++) {
				MTLRenderPipelineDescriptor *pd = [MTLRenderPipelineDescriptor new];
				pd.vertexFunction = [lib newFunctionWithName:@"v"], pd.fragmentFunction = [lib newFunctionWithName:@[ @"f", @"holes", @"gives" ][k]];
				pd.colorAttachments[0].pixelFormat = MTLPixelFormatR32Float, pd.depthAttachmentPixelFormat = kFormats[f];
				pd.stencilAttachmentPixelFormat = f == 2 ? kFormats[f] : MTLPixelFormatInvalid;
				if (!(gPipe[f][k] = [gDev newRenderPipelineStateWithDescriptor:pd error:&err]) || !gLook)
					return printf("hiz-probe: no pipeline: %s\n", err.localizedDescription.UTF8String), 2;
			}
		for (int c = 0; c < 8; c++)
			for (int s = 0; s < 4; s++) {
				MTLDepthStencilDescriptor *d = [MTLDepthStencilDescriptor new];
				d.depthCompareFunction = c, d.depthWriteEnabled = s & 1;
				if (s & 2) {   // counts up where drawn, and lets through what was drawn fewer than twice
					MTLStencilDescriptor *st = [MTLStencilDescriptor new];
					st.stencilCompareFunction = MTLCompareFunctionGreaterEqual, st.depthStencilPassOperation = MTLStencilOperationIncrementClamp;
					d.frontFaceStencil = d.backFaceStencil = st;
				}
				gState[c][s & 1][s >> 1] = [gDev newDepthStencilStateWithDescriptor:d];
			}
		if (!strcmp(only, "speed")) {
			id<MTLTexture> colour = target(MTLPixelFormatR32Float, 3840, 2160, nil);
			for (int f = 0; f < 3; f += 2) {
				id<MTLTexture> own = target(kFormats[f], 3840, 2160, nil), plain = inHeap(kFormats[f], 3840, 2160);
				if (!own || !plain.heap)
					return printf("hiz-probe: no texture\n"), 2;
				for (int i = 0; i < 4; i++) {
					const double a = hidden(f, own, colour, 2000), b = hidden(f, plain, colour, 2000);
					printf("speed\tRDNA4_HIZ=%s\t%s\town %.0f\theap %.0f Gpixel/s hidden\n", env, f ? "depth and stencil" : "depth", a / 1e9, b / 1e9);
					if (isnan(a) || isnan(b))
						return printf("hiz-probe: a command buffer failed\n"), 3;
				}
			}
			return 0;
		}
		static const int sizes[][2] = { { 64, 64 }, { 65, 67 }, { 250, 130 }, { 1023, 777 }, { 1920, 1080 } };
		int wrong = 0, cases = 0;
		for (int stage = kFlat; stage <= kStencil; stage++) {
			if (*only && strcmp(only, (const char *[]){ "", "flat", "mixed", "stencil" }[stage]))
				continue;
			for (int s = 0; s < 5; s++)
				for (int f = 0; f < 3; f++) {
					const int w = sizes[s][0], h = sizes[s][1], n = w * h;
					if (stage == kStencil && f != 2)
						continue;
					id<MTLTexture> own = target(kFormats[f], w, h, nil), plain = inHeap(kFormats[f], w, h);
					if (!own || !plain.heap)   // (one that the heap could not hold is a texture as any other)
						return printf("hiz-probe: no texture\n"), 2;
					float *m[6];
					for (int i = 0; i < 6; i++)
						m[i] = calloc(n, 4);
					for (uint32_t seed = 1; seed <= (s < 3 ? 60 : 15); seed++) @autoreleasepool {
						NSError *a = run(seed + 1000 * s, stage, f, own, m[0], m[1], m[4], m[5]), *b = a ? nil : run(seed + 1000 * s, stage, f, plain, m[2], m[3], m[4], m[5]);
						if (a || b)
							return printf("hiz-probe: a command buffer failed (%s): %s\n", a ? "own" : "heap", (a ?: b).localizedDescription.UTF8String), 3;
						int badZ = 0, badC = 0, badCpu = 0, first = -1;
						for (int i = 0; i < n; i++) {
							const BOOL z = memcmp(&m[0][i], &m[2][i], 4) != 0, c = m[1][i] != m[3][i];
							const BOOL cpu = stage == kFlat && (m[0][i] != m[4][i] || m[1][i] != m[5][i]);
							badZ += z, badC += c, badCpu += cpu;
							first = first < 0 && (z || c || cpu) ? i : first;
						}
						cases++;
						if (first >= 0 && wrong++ < 40)
							printf("  WRONG stage %d format %lu %dx%d seed %u: %d depths, %d colours differ from the heap's, %d pixels from the CPU's; first at %d,%d: depth %.9g heap %.9g, colour %g heap %g\n",
							       stage, (unsigned long)kFormats[f], w, h, seed, badZ, badC, badCpu, first % w, first / w, m[0][first], m[2][first], m[1][first], m[3][first]);
					}
					for (int i = 0; i < 6; i++)
						free(m[i]);
				}
		}
		printf("hiz-probe: %d of %d cases wrong on %s, RDNA4_HIZ=%s\n", wrong, cases, gDev.name.UTF8String, env);
		return wrong != 0;
	}
}
