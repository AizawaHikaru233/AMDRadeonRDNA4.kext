// msaa-compressed-probe.m: multisampled colour, depth and stencil kept compressed by the card (a texture of its own, 2 MiB and more) against the
// same drawing into textures of a heap, which are not: every sample of both read by a kernel, and both resolves. Two passes, the second loading what
// the first left; overlapping triangles, blended or not, one or two colours, cut out or a run for each sample; each case twice, so that the second
// is drawn into memory given back by the first.
//
//   clang -fobjc-arc -O2 -arch x86_64 -mmacosx-version-min=13.0 -framework Foundation -framework Metal test/msaa-compressed-probe.m -o p && ./p
#import <Metal/Metal.h>

static const int kSizes[][2] = { { 1000, 700 }, { 1002, 702 }, { 1920, 1080 } };   // the first two end inside one of the card's blocks
static NSString *const kSource =
	@"#include <metal_stdlib>\nusing namespace metal;\n"
	 "struct V { float4 at [[position]]; float4 c; };\n"
	 "uint mix32(uint x) { x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; return x ^ x >> 16; }\n"
	 "float r(uint x) { return float(mix32(x) & 0xffff) / 65535; }\n"
	 "vertex V tri(uint v [[vertex_id]], uint i [[instance_id]], constant uint &seed [[buffer(0)]]) { const uint k = seed + i * 16;\n"
	 "  const float2 at = float2(r(k), r(k + 1)) * 2 - 1, d = float2(r(k + v * 2 + 2), r(k + v * 2 + 3)) - 0.5; const float size = i % 8 ? 0.2 : 2;\n"
	 "  return { float4(at + d * size, r(k + 9 + v), 1), float4(r(k + 12), r(k + 13), r(k + 14 + v % 2), 0.5) }; }\n"
	 "struct Two { float4 a [[color(0)]]; float4 b [[color(1)]]; };\n"
	 "fragment float4 one(V in [[stage_in]]) { return in.c; }\n"
	 "fragment Two two(V in [[stage_in]]) { return { in.c, in.c.zyxw }; }\n"
	 "fragment float4 cut(V in [[stage_in]]) { if ((uint(in.at.x) / 3 + uint(in.at.y) / 5) & 1) discard_fragment(); return in.c; }\n"
	 "fragment float4 each(V in [[stage_in]], uint s [[sample_id]]) { return in.c * float(s + 1) / 8; }\n"
	 "kernel void colours(texture2d_ms<float> a [[texture(0)]], texture2d_ms<float> b [[texture(1)]], device atomic_uint *n [[buffer(0)]], uint2 p [[thread_position_in_grid]])\n"
	 "{ for (uint s = 0; s < a.get_num_samples(); s++) { const float4 x = a.read(p, s); if (any(as_type<uint4>(x) != as_type<uint4>(b.read(p, s)))) atomic_fetch_add_explicit(n, 1, memory_order_relaxed);\n"
	 "  if (any(x != 0)) atomic_fetch_add_explicit(n + 1, 1, memory_order_relaxed); } }\n"
	 "kernel void depths(depth2d_ms<float> a [[texture(0)]], depth2d_ms<float> b [[texture(1)]], device atomic_uint *n [[buffer(0)]], uint2 p [[thread_position_in_grid]])\n"
	 "{ for (uint s = 0; s < a.get_num_samples(); s++) { const float x = a.read(p, s); if (x != b.read(p, s)) atomic_fetch_add_explicit(n, 1, memory_order_relaxed);\n"
	 "  if (x != 1) atomic_fetch_add_explicit(n + 1, 1, memory_order_relaxed); } }\n"
	 "kernel void stencils(texture2d_ms<uint> a [[texture(0)]], texture2d_ms<uint> b [[texture(1)]], device atomic_uint *n [[buffer(0)]], uint2 p [[thread_position_in_grid]])\n"
	 "{ for (uint s = 0; s < a.get_num_samples(); s++) { const uint x = a.read(p, s).x; if (x != b.read(p, s).x) atomic_fetch_add_explicit(n, 1, memory_order_relaxed);\n"
	 "  if (x) atomic_fetch_add_explicit(n + 1, 1, memory_order_relaxed); } }\n"
	 "kernel void resolved(texture2d<float> a [[texture(0)]], texture2d<float> b [[texture(1)]], device atomic_uint *n [[buffer(0)]], uint2 p [[thread_position_in_grid]])\n"
	 "{ const float4 x = a.read(p); if (any(as_type<uint4>(x) != as_type<uint4>(b.read(p)))) atomic_fetch_add_explicit(n, 1, memory_order_relaxed);\n"
	 "  if (any(x != 0)) atomic_fetch_add_explicit(n + 1, 1, memory_order_relaxed); }\n";

typedef struct { const char *name; MTLPixelFormat format; } Format;

int main(void)
{
	@autoreleasepool {
		id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
		id<MTLCommandQueue> queue = [dev newCommandQueue];
		NSError *e = nil;
		id<MTLLibrary> lib = [dev newLibraryWithSource:kSource options:nil error:&e];
		if (!lib)
			return printf("%s\n", e.localizedDescription.UTF8String), 1;
		id<MTLComputePipelineState> compare[4];
		NSArray<NSString *> *kernels = @[ @"colours", @"depths", @"stencils", @"resolved" ];
		for (int i = 0; i < 4; i++)
			compare[i] = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:kernels[i]] error:&e];
		const Format formats[] = { { "RGBA8", MTLPixelFormatRGBA8Unorm }, { "BGRA8 sRGB", MTLPixelFormatBGRA8Unorm_sRGB }, { "RGBA16F", MTLPixelFormatRGBA16Float },
			                       { "RG11B10F", MTLPixelFormatRG11B10Float }, { "RGB10A2", MTLPixelFormatRGB10A2Unorm }, { "R16F", MTLPixelFormatR16Float },
			                       { "R8", MTLPixelFormatR8Unorm }, { "RG32F", MTLPixelFormatRG32Float }, { "RGBA32F", MTLPixelFormatRGBA32Float } };
		int cases = 0, wrong = 0;
		uint32_t seed = 1;
		for (size_t size = 0; size < sizeof kSizes / sizeof *kSizes; size++)
		for (size_t f = 0; f < sizeof formats / sizeof *formats; f++)
			for (int samples = 2; samples <= 8; samples *= 2)
				for (int how = 0; how < 5; how++)
					for (int again = 0; again < 2; again++, cases++) @autoreleasepool {
						NSString *const fragments[] = { @"one", @"one", @"two", @"cut", @"each" }, *const names[] = { @"plain", @"blended", @"two colours", @"cut out", @"each sample" };
						if (![dev supportsTextureSampleCount:samples])
							continue;
						const int colours = how == 2 ? 2 : 1, W = kSizes[size][0], H = kSizes[size][1];
						MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:formats[f].format width:W height:H mipmapped:NO];
						d.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead, d.storageMode = MTLStorageModePrivate;
						MTLTextureDescriptor *z = [d copy];
						z.pixelFormat = MTLPixelFormatDepth32Float_Stencil8, z.usage |= MTLTextureUsagePixelFormatView;
						z.textureType = MTLTextureType2DMultisample, z.sampleCount = samples;
						MTLTextureDescriptor *m = [d copy];
						m.textureType = MTLTextureType2DMultisample, m.sampleCount = samples;
						MTLHeapDescriptor *hd = [MTLHeapDescriptor new];
						hd.storageMode = MTLStorageModePrivate;
						hd.size = [dev heapTextureSizeAndAlignWithDescriptor:m].size * 2 + [dev heapTextureSizeAndAlignWithDescriptor:z].size + (4 << 20);
						id<MTLHeap> heap = [dev newHeapWithDescriptor:hd];
						id<MTLTexture> c[2][2], depth[2], single[2];
						for (int k = 0; k < 2; k++) {
							for (int i = 0; i < colours; i++)
								c[k][i] = k ? [heap newTextureWithDescriptor:m] : [dev newTextureWithDescriptor:m];
							depth[k] = k ? [heap newTextureWithDescriptor:z] : [dev newTextureWithDescriptor:z];
							single[k] = [dev newTextureWithDescriptor:d];
							if (!c[k][0] || !depth[k] || !single[k])
								return printf("no texture\n"), 1;
						}
						MTLRenderPipelineDescriptor *pd = [MTLRenderPipelineDescriptor new];
						pd.vertexFunction = [lib newFunctionWithName:@"tri"], pd.fragmentFunction = [lib newFunctionWithName:fragments[how]];
						for (int i = 0; i < colours; i++) {
							pd.colorAttachments[i].pixelFormat = formats[f].format;
							pd.colorAttachments[i].blendingEnabled = how == 1;
							pd.colorAttachments[i].sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
							pd.colorAttachments[i].destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
						}
						pd.depthAttachmentPixelFormat = pd.stencilAttachmentPixelFormat = z.pixelFormat, pd.rasterSampleCount = samples;
						id<MTLRenderPipelineState> p = [dev newRenderPipelineStateWithDescriptor:pd error:&e];
						if (!p)
							return printf("%s\n", e.localizedDescription.UTF8String), 1;
						MTLDepthStencilDescriptor *dd = [MTLDepthStencilDescriptor new];
						dd.depthCompareFunction = MTLCompareFunctionLess, dd.depthWriteEnabled = YES;
						dd.frontFaceStencil.depthStencilPassOperation = dd.backFaceStencil.depthStencilPassOperation = MTLStencilOperationIncrementWrap;
						id<MTLDepthStencilState> less = [dev newDepthStencilStateWithDescriptor:dd];
						id<MTLCommandBuffer> cb = [queue commandBuffer];
						for (int k = 0; k < 2; k++)
							for (int pass = 0; pass < 2; pass++) {
								MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
								for (int i = 0; i < colours; i++) {
									rp.colorAttachments[i].texture = c[k][i];
									rp.colorAttachments[i].loadAction = pass ? MTLLoadActionLoad : MTLLoadActionClear;
									rp.colorAttachments[i].storeAction = pass && !i ? MTLStoreActionStoreAndMultisampleResolve : MTLStoreActionStore;
									if (pass && !i)
										rp.colorAttachments[i].resolveTexture = single[k];
								}
								rp.depthAttachment.texture = rp.stencilAttachment.texture = depth[k];
								rp.depthAttachment.loadAction = rp.stencilAttachment.loadAction = pass ? MTLLoadActionLoad : MTLLoadActionClear;
								rp.depthAttachment.storeAction = rp.stencilAttachment.storeAction = MTLStoreActionStore;
								id<MTLRenderCommandEncoder> r = [cb renderCommandEncoderWithDescriptor:rp];
								const uint32_t from = seed + 100000 * pass;
								[r setRenderPipelineState:p];
								[r setDepthStencilState:less];
								[r setVertexBytes:&from length:4 atIndex:0];
								[r drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3 instanceCount:400];
								[r endEncoding];
							}
						seed += 7919;
						id<MTLBuffer> n = [dev newBufferWithLength:256 * 5 options:MTLResourceStorageModeShared];
						id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
						for (int i = 0; i < 5; i++) {
							if (i == 1 && colours == 1)
								continue;
							const int kernel = i < 2 ? 0 : i - 1;
							for (int k = 0; k < 2; k++) {
								id<MTLTexture> t = i < 2 ? c[k][i] : i == 2 ? depth[k] : i == 3 ? [depth[k] newTextureViewWithPixelFormat:MTLPixelFormatX32_Stencil8] : single[k];
								[ce setTexture:t atIndex:k];
							}
							[ce setComputePipelineState:compare[kernel]];
							[ce setBuffer:n offset:256 * i atIndex:0];
							[ce dispatchThreads:MTLSizeMake(W, H, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
						}
						[ce endEncoding];
						[cb commit];
						[cb waitUntilCompleted];
						BOOL bad = cb.error != nil;
						for (int i = 0; i < 5; i++) {
							const uint32_t *const u = (const uint32_t *)((const char *)n.contents + 256 * i);
							bad |= u[0] || (!u[1] && !(i == 1 && colours == 1));
						}
						if (bad && wrong++ < 12) {
							const uint32_t *const u = n.contents;
							printf("%dx%d %s, %d samples, %s%s: %u, %u of the colours' samples, %u of the depth's, %u of the stencil's, %u resolved pixels differ (drawn: %u %u %u) %s\n", W, H, formats[f].name,
							       samples, names[how].UTF8String, again ? ", again" : "", u[0], u[64], u[128], u[192], u[256], u[1], u[129], u[193], cb.error ? cb.error.localizedDescription.UTF8String : "");
						}
					}
		printf("%s\nmsaa-compressed-probe: %d of %d wrong\n", dev.name.UTF8String, wrong, cases);
		return wrong != 0;
	}
}
