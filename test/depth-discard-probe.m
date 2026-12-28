// depth-discard-probe.m: a pass of depth alone whose fragment function discards pixels (cut-out leaves in a shadow map or a camera's depth
// texture, issue 135): the depth of a discarded pixel must stay what it was. In every form such a function has, for each depth format,
// with 1 to 8 samples, small and large triangles, both ways of saying that there is no colour, and beside a colour. With
// [[early_fragment_tests]] a discarded pixel's depth is written all the same.
//
//   clang -fobjc-arc -O2 -arch x86_64 -mmacosx-version-min=13.0 -framework Foundation -framework Metal test/depth-discard-probe.m -o p && ./p
#import <Metal/Metal.h>

enum { kSize = 256 };
static NSString *const kSource =
	@"#include <metal_stdlib>\nusing namespace metal;\n"
	 "struct V { float4 at [[position]]; float2 uv; };\n"
	 // `n` quads a side, each at depth 0.5; uv in texels of the target
	 "vertex V quads(uint v [[vertex_id]], constant uint &n [[buffer(0)]]) {\n"
	 "  const uint q = v / 6; const float2 c[6] = { {0,0}, {1,0}, {0,1}, {0,1}, {1,0}, {1,1} };\n"
	 "  const float2 p = (float2(q % n, q / n) + c[v % 6]) / n; return { float4(p.x * 2 - 1, 1 - p.y * 2, 0.5, 1), p }; }\n"
	 "static bool out(float2 p) { return (uint(p.x) / 3 + uint(p.y) / 5) & 1; }\n"
	 "fragment void nothing(V in [[stage_in]]) { if (out(in.at.xy)) discard_fragment(); }\n"
	 "fragment float4 colour(V in [[stage_in]]) { if (out(in.at.xy)) discard_fragment(); return 0; }\n"
	 "fragment float4 textured(V in [[stage_in]], texture2d<float> t [[texture(0)]], sampler s [[sampler(0)]]) {\n"
	 "  if (t.sample(s, in.uv).a - 0.5f < 0) discard_fragment(); return 0; }\n"
	 "struct Out { float4 c [[color(0)]]; };\n"
	 // (as Unity's compiler writes a cut-out caster)
	 "fragment Out unity(V in [[stage_in]], texture2d<half, access::sample> t [[texture(0)]], sampler s [[sampler(0)]], constant float4 &cut [[buffer(1)]]) {\n"
	 "  Out o; float a = float(t.sample(s, in.uv, bias(cut.y)).w); a = a - cut.x; bool b = a < 0; if ((int(b) * int(0xffffffffu)) != 0) discard_fragment(); o.c = 0; return o; }\n"
	 "struct Depth { float4 c [[color(0)]]; float d [[depth(any)]]; };\n"
	 "fragment Depth depth(V in [[stage_in]]) { if (out(in.at.xy)) discard_fragment(); return { 0, in.at.z }; }\n"
	 "fragment float4 all(V in [[stage_in]]) { discard_fragment(); return 0; }\n"
	 "[[early_fragment_tests]] fragment void early(V in [[stage_in]]) { if (out(in.at.xy)) discard_fragment(); }\n"
	 "[[early_fragment_tests]] fragment float4 earlyColour(V in [[stage_in]]) { if (out(in.at.xy)) discard_fragment(); return 1; }\n"
	 "kernel void read(depth2d<float> t [[texture(0)]], device float *o [[buffer(0)]], uint2 p [[thread_position_in_grid]]) { o[p.y * 256 + p.x] = t.read(p); }\n"
	 "kernel void readMs(depth2d_ms<float> t [[texture(0)]], device float *o [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {\n"
	 "  float a = t.read(p, 0); for (uint s = 1; s < t.get_num_samples(); s++) if (t.read(p, s) != a) a = 9; o[p.y * 256 + p.x] = a; }\n";

int main(void)
{
	@autoreleasepool {
		id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
		id<MTLCommandQueue> queue = [dev newCommandQueue];
		NSError *e = nil;
		id<MTLLibrary> lib = [dev newLibraryWithSource:kSource options:nil error:&e];
		if (!lib)
			return printf("%s\n", e.localizedDescription.UTF8String), 1;
		printf("%s\n", dev.name.UTF8String);
		id<MTLComputePipelineState> readers[2] = { [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"read"] error:&e],
			                                   [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"readMs"] error:&e] };
		MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:kSize height:kSize mipmapped:NO];
		id<MTLTexture> leaf = [dev newTextureWithDescriptor:td];
		static uint8_t texels[kSize][kSize][4];
		for (int y = 0; y < kSize; y++)
			for (int x = 0; x < kSize; x++)
				texels[y][x][3] = (x / 3 + y / 5) & 1 ? 0 : 255;
		[leaf replaceRegion:MTLRegionMake2D(0, 0, kSize, kSize) mipmapLevel:0 withBytes:texels bytesPerRow:kSize * 4];
		id<MTLSamplerState> nearest = [dev newSamplerStateWithDescriptor:[MTLSamplerDescriptor new]];
		MTLDepthStencilDescriptor *dd = [MTLDepthStencilDescriptor new];
		dd.depthCompareFunction = MTLCompareFunctionLessEqual, dd.depthWriteEnabled = YES;
		id<MTLDepthStencilState> less = [dev newDepthStencilStateWithDescriptor:dd];
		const MTLPixelFormat formats[] = { MTLPixelFormatDepth32Float, MTLPixelFormatDepth16Unorm, MTLPixelFormatDepth32Float_Stencil8 };
		NSArray *functions = @[ @"nothing", @"colour", @"textured", @"unity", @"depth", @"all", @"early", @"earlyColour" ];
		int wrong = 0, cases = 0;
		for (NSString *f in functions)
			for (int k = 0; k < 3; k++)
				for (int samples = 1; samples <= 8; samples *= 2)
					for (uint32_t n = 1; n <= 64; n *= 8)
						for (int kind = 0; kind < 4; kind++) {
							const BOOL again = kind & 1, beside = kind & 2;   // drawn twice; with a colour attachment
							if (beside && ([f isEqual:@"nothing"] || [f isEqual:@"early"]))
								continue;
							MTLRenderPipelineDescriptor *pd = [MTLRenderPipelineDescriptor new];
							pd.vertexFunction = [lib newFunctionWithName:@"quads"];
							pd.fragmentFunction = [lib newFunctionWithName:f];
							pd.depthAttachmentPixelFormat = formats[k];
							if (k == 2)
								pd.stencilAttachmentPixelFormat = formats[k];
							pd.rasterSampleCount = samples;
							if (beside)
								pd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
							id<MTLRenderPipelineState> p = [dev newRenderPipelineStateWithDescriptor:pd error:&e];
							if (!p)
								return printf("%s: %s\n", f.UTF8String, e.localizedDescription.UTF8String), 1;
							MTLTextureDescriptor *zd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:formats[k] width:kSize height:kSize mipmapped:NO];
							zd.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead, zd.storageMode = MTLStorageModePrivate;
							if (samples > 1)
								zd.textureType = MTLTextureType2DMultisample, zd.sampleCount = samples;
							id<MTLTexture> z = [dev newTextureWithDescriptor:zd];
							zd.pixelFormat = MTLPixelFormatRGBA8Unorm;
							id<MTLTexture> colour = beside ? [dev newTextureWithDescriptor:zd] : nil;
							id<MTLBuffer> seen = [dev newBufferWithLength:kSize * kSize * 4 options:0];
							id<MTLCommandBuffer> cb = [queue commandBuffer];
							MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
							rp.depthAttachment.texture = z, rp.depthAttachment.loadAction = MTLLoadActionClear, rp.depthAttachment.clearDepth = 1;
							rp.depthAttachment.storeAction = MTLStoreActionStore;
							if (k == 2)
								rp.stencilAttachment.texture = z;
							if (beside)
								rp.colorAttachments[0].texture = colour, rp.colorAttachments[0].storeAction = MTLStoreActionStore;
							id<MTLRenderCommandEncoder> r = [cb renderCommandEncoderWithDescriptor:rp];
							const float cut[4] = { 0.5f, 0 };
							[r setRenderPipelineState:p];
							[r setDepthStencilState:less];
							[r setVertexBytes:&n length:4 atIndex:0];
							[r setFragmentTexture:leaf atIndex:0];
							[r setFragmentSamplerState:nearest atIndex:0];
							[r setFragmentBytes:cut length:16 atIndex:1];
							for (int i = 0; i <= again; i++)
								[r drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6 * n * n];
							[r endEncoding];
							id<MTLComputeCommandEncoder> c = [cb computeCommandEncoder];
							[c setComputePipelineState:readers[samples > 1]];
							[c setTexture:z atIndex:0];
							[c setBuffer:seen offset:0 atIndex:0];
							[c dispatchThreads:MTLSizeMake(kSize, kSize, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
							[c endEncoding];
							[cb commit];
							[cb waitUntilCompleted];
							int off = cb.error != nil, first = -1;
							for (int i = 0; i < kSize * kSize; i++) {
								const int x = i % kSize, y = i / kSize;
								const BOOL kept = ![f isEqual:@"all"] && !((x / 3 + y / 5) & 1);
								const float want = kept || [f hasPrefix:@"early"] ? 0.5f : 1;
								if (fabsf(((const float *)seen.contents)[i] - want) > 1e-4f && first++ < 0)
									first = i;
								off += fabsf(((const float *)seen.contents)[i] - want) > 1e-4f;
							}
							cases++;
							if (off) {
								wrong++;
								printf("%s, format %lu, %d samples, %u quads a side%s%s: %d of %d pixels wrong%s\n", f.UTF8String, (unsigned long)formats[k], samples, n,
								       again ? ", twice" : "", beside ? ", beside a colour" : "", off, kSize * kSize, cb.error ? cb.error.localizedDescription.UTF8String : "");
							}
						}
		printf("depth-discard-probe: %d of %d wrong\n", wrong, cases);
		return wrong != 0;
	}
}
