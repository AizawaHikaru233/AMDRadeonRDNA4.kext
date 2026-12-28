// depth-rate-probe.m: how long the card takes for a pass that clears depth and draws `n` full-screen layers, each with a costly fragment
// function, nearest first (all but one are hidden) and farthest first (none is), at 2560x1440 and 3840x2160: what a coarse depth test saves.
//
//   clang -fobjc-arc -O2 -arch x86_64 -mmacosx-version-min=13.0 -framework Foundation -framework Metal test/depth-rate-probe.m -o p && ./p
#import <Metal/Metal.h>

static NSString *const kSource =
	@"#include <metal_stdlib>\nusing namespace metal;\n"
	 "struct V { float4 at [[position]]; };\n"
	 "vertex V full(uint v [[vertex_id]], uint i [[instance_id]], constant float2 &z [[buffer(0)]]) {\n"
	 "  const float2 c = float2((v << 1) & 2, v & 2); return { float4(c * 2 - 1, z.x + z.y * i, 1) }; }\n"
	 "fragment float4 costly(V in [[stage_in]]) { float a = in.at.x; for (int k = 0; k < 24; k++) a = sin(a) + in.at.y; return a; }\n"
	 "fragment float4 cheap(V in [[stage_in]]) { return in.at.z; }\n";

int main(void)
{
	@autoreleasepool {
		id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
		id<MTLCommandQueue> queue = [dev newCommandQueue];
		id<MTLLibrary> lib = [dev newLibraryWithSource:kSource options:nil error:nil];
		MTLDepthStencilDescriptor *dd = [MTLDepthStencilDescriptor new];
		dd.depthCompareFunction = MTLCompareFunctionLess, dd.depthWriteEnabled = YES;
		id<MTLDepthStencilState> less = [dev newDepthStencilStateWithDescriptor:dd];
		printf("%s\n", dev.name.UTF8String);
		for (int s = 0; s < 2; s++)
		for (int cheap = 0; cheap < 2; cheap++)
		for (int far = 0; far < 2; far++) {
			const NSUInteger w = s ? 3840 : 2560, h = s ? 2160 : 1440, layers = 32;
			MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:w height:h mipmapped:NO];
			td.storageMode = MTLStorageModePrivate, td.usage = MTLTextureUsageRenderTarget;
			id<MTLTexture> colour = [dev newTextureWithDescriptor:td];
			td.pixelFormat = MTLPixelFormatDepth32Float;
			id<MTLTexture> depth = [dev newTextureWithDescriptor:td];
			MTLRenderPipelineDescriptor *pd = [MTLRenderPipelineDescriptor new];
			pd.vertexFunction = [lib newFunctionWithName:@"full"], pd.fragmentFunction = [lib newFunctionWithName:cheap ? @"cheap" : @"costly"];
			pd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm, pd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
			id<MTLRenderPipelineState> pipe = [dev newRenderPipelineStateWithDescriptor:pd error:nil];
			double times[40];
			for (int f = 0; f < 40; f++) {
				id<MTLCommandBuffer> cb = [queue commandBuffer];
				MTLRenderPassDescriptor *d = [MTLRenderPassDescriptor new];
				d.colorAttachments[0].texture = colour, d.colorAttachments[0].loadAction = MTLLoadActionClear, d.colorAttachments[0].storeAction = MTLStoreActionStore;
				d.depthAttachment.texture = depth, d.depthAttachment.loadAction = MTLLoadActionClear, d.depthAttachment.clearDepth = 1;
				id<MTLRenderCommandEncoder> r = [cb renderCommandEncoderWithDescriptor:d];
				const float z[2] = { far ? 0.9f : 0.1f, far ? -0.02f : 0.02f };
				[r setRenderPipelineState:pipe], [r setDepthStencilState:less], [r setVertexBytes:z length:8 atIndex:0];
				for (NSUInteger l = 0; l < layers; l++)
					[r drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3 instanceCount:1 baseInstance:l];
				[r endEncoding], [cb commit], [cb waitUntilCompleted];
				times[f] = (cb.GPUEndTime - cb.GPUStartTime) * 1000;
			}
			qsort_b(times, 40, sizeof *times, ^(const void *a, const void *b) { return *(double *)a < *(double *)b ? -1 : 1; });
			printf("%lux%lu, %s, %s: %.3f ms (middle of 40, best %.3f)\n", (unsigned long)w, (unsigned long)h, cheap ? "cheap" : "costly",
			       far ? "farthest first" : "nearest first", times[20], times[0]);
		}
	}
	return 0;
}
