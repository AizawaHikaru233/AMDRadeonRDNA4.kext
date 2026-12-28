// msaa-bench.m: what each part of a multisampled frame costs at 1, 2, 4 and 8 samples, in milliseconds of the GPU's time (the median of
// 7), at 2560x1440 with an HDR colour and depth and stencil, as Unity draws (issue 135).
//
// msaa-bench [samples]: at this count only.
//
//   clang -fobjc-arc -O2 -arch x86_64 -mmacosx-version-min=13.0 -framework Foundation -framework Metal test/msaa-bench.m -o b && ./b
#import <Metal/Metal.h>

enum { W = 2560, H = 1440 };
static NSString *const kSource =
	@"#include <metal_stdlib>\nusing namespace metal;\n"
	 "struct V { float4 at [[position]]; float2 uv; float3 n; };\n"
	 // c: columns, rows, layers, 1: nearest first
	 "vertex V grid(uint v [[vertex_id]], uint i [[instance_id]], constant uint4 &c [[buffer(0)]]) {\n"
	 "  const uint q = v / 6; const float2 k[6] = { {0,0}, {1,0}, {0,1}, {0,1}, {1,0}, {1,1} };\n"
	 "  const float2 p = (float2(q % c.x, q / c.x) + k[v % 6]) / float2(c.xy);\n"
	 "  const float z = (float(i) + 0.5) / c.z; return { float4(p * 2 - 1, c.w ? z : 1 - z, 1), p * 8, float3(p, z) }; }\n"
	 "fragment float4 plain(V in [[stage_in]]) { return float4(in.n, 1); }\n"
	 "fragment float4 lit(V in [[stage_in]], texture2d<float> t [[texture(0)]]) { constexpr sampler s(filter::linear, address::repeat);\n"
	 "  float3 c = 0; for (int i = 0; i < 8; i++) c += t.sample(s, in.uv + i * 0.1f).rgb * dot(normalize(in.n + i), float3(0.5)); return float4(c, 1); }\n"
	 "fragment float4 cut(V in [[stage_in]]) { const float2 p = fract(in.uv * 4) - 0.5; if (dot(p, p) > 0.12) discard_fragment(); return float4(in.n, 1); }\n"
	 "fragment float4 sampled(V in [[stage_in]], uint s [[sample_id]]) { return float4(in.n * s, 1); }\n"
	 "fragment void none(V in [[stage_in]]) { const float2 p = fract(in.uv * 4) - 0.5; if (dot(p, p) > 0.12) discard_fragment(); }\n";

typedef struct { const char *name, *fragment; uint32_t columns, rows, layers; BOOL front, blend, depthOnly, resolve; } Work;

int main(int argc, char **argv)
{
	@autoreleasepool {
		id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
		id<MTLCommandQueue> queue = [dev newCommandQueue];
		NSError *e = nil;
		id<MTLLibrary> lib = [dev newLibraryWithSource:kSource options:nil error:&e];
		if (!lib)
			return printf("%s\n", e.localizedDescription.UTF8String), 1;
		MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:512 height:512 mipmapped:NO];
		id<MTLTexture> image = [dev newTextureWithDescriptor:td];
		const Work works[] = {
			{ "clear and store", NULL }, { "clear and resolve", NULL, .resolve = YES },
			{ "8 full layers, back to front", "plain", 1, 1, 8 }, { "8 full layers, front to back", "plain", 1, 1, 8, YES },
			{ "8 full layers, blended", "plain", 1, 1, 8, NO, YES }, { "8 full layers, a lit shader", "lit", 1, 1, 8 },
			{ "8 layers of 16-pixel quads", "plain", 160, 90, 8 }, { "8 layers of 4-pixel quads", "plain", 640, 360, 8 },
			{ "8 layers cut out", "cut", 1, 1, 8 }, { "8 layers cut out, 16-pixel quads", "cut", 160, 90, 8 },
			{ "8 layers, run for each sample", "sampled", 1, 1, 8 }, { "8 layers of depth alone, cut out", "none", 160, 90, 8, .depthOnly = YES },
			{ "8 layers of depth alone, no shader", "", 160, 90, 8, .depthOnly = YES },
		};
		printf("%s, ms at %s samples\n", dev.name.UTF8String, argc > 1 ? argv[1] : "1, 2, 4, 8");
		for (size_t w = 0; w < sizeof works / sizeof *works; w++) {
			const Work k = works[w];
			printf("%-36s", k.name);
			for (int samples = argc > 1 ? atoi(argv[1]) : 1; samples <= (argc > 1 ? atoi(argv[1]) : 8); samples *= 2) {
				MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float width:W height:H mipmapped:NO];
				d.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead, d.storageMode = MTLStorageModePrivate;
				id<MTLTexture> single = [dev newTextureWithDescriptor:d];
				if (samples > 1)
					d.textureType = MTLTextureType2DMultisample, d.sampleCount = samples;
				id<MTLTexture> colour = [dev newTextureWithDescriptor:d];
				d.pixelFormat = MTLPixelFormatDepth32Float_Stencil8;
				id<MTLTexture> depth = [dev newTextureWithDescriptor:d];
				id<MTLRenderPipelineState> p = nil;
				if (k.fragment) {
					MTLRenderPipelineDescriptor *pd = [MTLRenderPipelineDescriptor new];
					pd.vertexFunction = [lib newFunctionWithName:@"grid"];
					pd.fragmentFunction = k.fragment[0] ? [lib newFunctionWithName:@(k.fragment)] : nil;
					if (!k.depthOnly) {
						pd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA16Float;
						pd.colorAttachments[0].blendingEnabled = k.blend;
						pd.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOne;
					}
					pd.depthAttachmentPixelFormat = pd.stencilAttachmentPixelFormat = MTLPixelFormatDepth32Float_Stencil8;
					pd.rasterSampleCount = samples;
					if (!(p = [dev newRenderPipelineStateWithDescriptor:pd error:&e]))
						return printf("%s\n", e.localizedDescription.UTF8String), 1;
				}
				MTLDepthStencilDescriptor *dd = [MTLDepthStencilDescriptor new];
				dd.depthCompareFunction = MTLCompareFunctionLessEqual, dd.depthWriteEnabled = !k.blend;
				id<MTLDepthStencilState> less = [dev newDepthStencilStateWithDescriptor:dd];
				double times[7];
				for (int run = 0; run < 7; run++) {
					id<MTLCommandBuffer> cb = [queue commandBuffer];
					MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
					if (!k.depthOnly) {
						rp.colorAttachments[0].texture = colour, rp.colorAttachments[0].loadAction = MTLLoadActionClear;
						rp.colorAttachments[0].storeAction = MTLStoreActionStore;
						if (k.resolve && samples > 1)
							rp.colorAttachments[0].resolveTexture = single, rp.colorAttachments[0].storeAction = MTLStoreActionMultisampleResolve;
					}
					rp.depthAttachment.texture = rp.stencilAttachment.texture = depth;
					rp.depthAttachment.loadAction = rp.stencilAttachment.loadAction = MTLLoadActionClear;
					id<MTLRenderCommandEncoder> r = [cb renderCommandEncoderWithDescriptor:rp];
					if (p) {
						const uint32_t c[4] = { k.columns, k.rows, k.layers, k.front };
						[r setRenderPipelineState:p];
						[r setDepthStencilState:less];
						[r setVertexBytes:c length:16 atIndex:0];
						[r setFragmentTexture:image atIndex:0];
						[r drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6 * k.columns * k.rows instanceCount:k.layers];
					}
					[r endEncoding];
					[cb commit];
					[cb waitUntilCompleted];
					times[run] = cb.error ? -1 : (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
				}
				qsort_b(times, 7, sizeof(double), ^(const void *a, const void *b) { return (*(double *)a > *(double *)b) - (*(double *)a < *(double *)b); });
				printf(" %7.2f", times[3]);
				fflush(stdout);
			}
			printf("\n");
		}
	}
	return 0;
}
