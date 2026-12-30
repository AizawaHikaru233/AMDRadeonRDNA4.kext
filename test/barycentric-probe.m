// [[barycentric_coord]] is a triangle's own corners' weights, first corner first: with them the corners' positions must give the pixel, in every
// one of 64 random triangles (perspective and not, clipped by the view or not). A rasterizer may turn the corners round as it draws.
// clang -fobjc-arc test/barycentric-probe.m -framework Metal -framework Foundation -o barycentric-probe && ./barycentric-probe
#import <Metal/Metal.h>

static NSString *const kSource = @"#include <metal_stdlib>\nusing namespace metal;\n"
	"struct V { float4 p [[position]]; };\n"
	"vertex V v(uint i [[vertex_id]], constant float4 *x [[buffer(0)]]) { return { x[i] }; }\n"
	"static float off(float3 b, float4 pixel, uint id, constant float4 *x, bool linear) {\n"
	"  float4 at = 0; for (uint k = 0; k < 3; k++) { float4 c = x[3 * id + k]; at += b[k] * (linear ? float4(c.xyz / c.w, 1) : c); }\n"
	"  return length(at.xy / at.w * float2(32, -32) + 32 - pixel.xy); }\n"
	"fragment float4 perspective(float3 b [[barycentric_coord]], float4 p [[position]], uint id [[primitive_id]], constant float4 *x [[buffer(0)]]) {\n"
	"  return float4(1, off(b, p, id, x, false), id, 0); }\n"
	"fragment float4 linear(float3 b [[barycentric_coord, center_no_perspective]], float4 p [[position]], uint id [[primitive_id]], constant float4 *x [[buffer(0)]]) {\n"
	"  return float4(1, off(b, p, id, x, true), id, 0); }\n";

int main(void)
{
	@autoreleasepool {
		id<MTLDevice> device = MTLCreateSystemDefaultDevice();
		id<MTLCommandQueue> queue = [device newCommandQueue];
		NSError *error = nil;
		id<MTLLibrary> library = [device newLibraryWithSource:kSource options:nil error:&error];
		int wrong = 0, cases = 0;
		srand48(7);
		for (NSString *name in @[ @"perspective", @"linear" ]) {
			MTLRenderPipelineDescriptor *pd = [MTLRenderPipelineDescriptor new];
			pd.vertexFunction = [library newFunctionWithName:@"v"];
			pd.fragmentFunction = [library newFunctionWithName:name];
			pd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA32Float;
			id<MTLRenderPipelineState> pipeline = [device newRenderPipelineStateWithDescriptor:pd error:&error];
			if (!pipeline)
				return printf("%s: no pipeline: %s\n", name.UTF8String, error.localizedDescription.UTF8String), 1;
			for (int n = 0; n < 32; n++, cases++) {
				float x[3][4];
				for (int k = 0; k < 3; k++) {
					const float w = n % 2 ? 0.5f + 2 * (float)drand48() : 1, reach = n % 4 > 1 ? 2.5f : 1;
					x[k][0] = (2 * (float)drand48() - 1) * reach * w, x[k][1] = (2 * (float)drand48() - 1) * reach * w, x[k][2] = w / 2, x[k][3] = w;
				}
				MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float width:64 height:64 mipmapped:NO];
				td.usage = MTLTextureUsageRenderTarget;
				td.storageMode = MTLStorageModePrivate;
				id<MTLTexture> target = [device newTextureWithDescriptor:td];
				id<MTLBuffer> out = [device newBufferWithLength:64 * 64 * 16 options:MTLResourceStorageModeShared];
				MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor new];
				rp.colorAttachments[0].texture = target;
				rp.colorAttachments[0].loadAction = MTLLoadActionClear;
				rp.colorAttachments[0].storeAction = MTLStoreActionStore;
				rp.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 0);
				id<MTLCommandBuffer> cb = [queue commandBuffer];
				id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:rp];
				[e setRenderPipelineState:pipeline];
				[e setVertexBytes:x length:sizeof x atIndex:0];
				[e setFragmentBytes:x length:sizeof x atIndex:0];
				[e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
				[e endEncoding];
				id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
				[blit copyFromTexture:target sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(64, 64, 1) toBuffer:out
				    destinationOffset:0 destinationBytesPerRow:1024 destinationBytesPerImage:65536];
				[blit endEncoding];
				[cb commit];
				[cb waitUntilCompleted];
				const float *p = out.contents;
				float most = 0;
				int drawn = 0;
				for (int i = 0; i < 64 * 64; i++)
					if (p[4 * i] == 1)
						drawn++, most = fmaxf(most, isnan(p[4 * i + 1]) ? INFINITY : p[4 * i + 1]);
				if (cb.error || most > 0.1f)
					wrong++, printf("wrong %s %d: %d pixels, up to %.2f pixels from where the weights say%s\n", name.UTF8String, n, drawn, most, cb.error ? ", failed" : "");
			}
		}
		printf("%d of %d triangles wrong on %s\n", wrong, cases, device.name.UTF8String);
		return wrong != 0;
	}
}
