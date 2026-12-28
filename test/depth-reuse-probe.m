// depth-reuse-probe.m: a depth texture written in every way one can be (a pass's clear, draws, a resolve of a multisampled one, a copy from
// a texture, a copy from a buffer, a pass that also tests the stencil), then loaded by a pass that tests against it: what hierarchical
// depth keeps beside the texture must not outlive what it describes. Each pixel's test is known, for "less" and "greater".
//
//   clang -fobjc-arc -O2 -arch x86_64 -mmacosx-version-min=13.0 -framework Foundation -framework Metal test/depth-reuse-probe.m -o p && ./p
#import <Metal/Metal.h>

static NSString *const kSource =
	@"#include <metal_stdlib>\nusing namespace metal;\n"
	 // the left half at z.x, the right half at z.y
	 "vertex float4 halves(uint v [[vertex_id]], constant float2 &z [[buffer(0)]]) {\n"
	 "  const float2 c[6] = { {0,0}, {1,0}, {0,1}, {0,1}, {1,0}, {1,1} }; const float2 p = c[v % 6];\n"
	 "  return float4(p.x - (v < 6 ? 1 : 0), 1 - p.y * 2, v < 6 ? z.x : z.y, 1); }\n"
	 "fragment float4 white() { return 1; }\n";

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
		const char *ways[] = { "clear", "clear and draw", "resolve", "texture copy", "buffer copy", "drawn with stencil", "late clear" };
		int cases = 0, wrong = 0;
		for (int f = 0; f < 2; f++)
		for (int s = 0; s < 3; s++)
		for (int way = 0; way < 7; way++)
		for (int greater = 0; greater < 2; greater++) {
			const NSUInteger w = (NSUInteger[]){ 256, 1000, 1920 }[s], h = (NSUInteger[]){ 256, 600, 1080 }[s];
			const MTLPixelFormat zf = f ? MTLPixelFormatDepth32Float_Stencil8 : MTLPixelFormatDepth32Float;
			if ((way == 5 && !f) || (way == 4 && f))
				continue;
			id<MTLTexture> (^make)(MTLPixelFormat, NSUInteger) = ^(MTLPixelFormat p, NSUInteger samples) {
				MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:p width:w height:h mipmapped:NO];
				d.storageMode = MTLStorageModePrivate, d.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
				if (samples > 1)
					d.textureType = MTLTextureType2DMultisample, d.sampleCount = samples;
				return [dev newTextureWithDescriptor:d];
			};
			id<MTLRenderPipelineState> (^pipe)(NSUInteger, BOOL) = ^(NSUInteger samples, BOOL colour) {
				MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
				d.vertexFunction = [lib newFunctionWithName:@"halves"];
				d.fragmentFunction = colour ? [lib newFunctionWithName:@"white"] : nil;
				if (colour)
					d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
				d.depthAttachmentPixelFormat = zf, d.stencilAttachmentPixelFormat = f ? zf : MTLPixelFormatInvalid, d.rasterSampleCount = samples;
				return [dev newRenderPipelineStateWithDescriptor:d error:nil];
			};
			id<MTLDepthStencilState> (^state)(MTLCompareFunction, BOOL, BOOL) = ^(MTLCompareFunction c, BOOL write, BOOL stencil) {
				MTLDepthStencilDescriptor *d = [MTLDepthStencilDescriptor new];
				d.depthCompareFunction = c, d.depthWriteEnabled = write;
				if (stencil) {
					MTLStencilDescriptor *st = [MTLStencilDescriptor new];
					st.stencilCompareFunction = MTLCompareFunctionAlways, st.depthStencilPassOperation = MTLStencilOperationReplace;
					d.frontFaceStencil = d.backFaceStencil = st;
				}
				return [dev newDepthStencilStateWithDescriptor:d];
			};
			id<MTLTexture> z = make(zf, 1), other = make(zf, 1), ms = make(zf, 4), colour = make(MTLPixelFormatRGBA8Unorm, 1);
			id<MTLCommandBuffer> cb = [queue commandBuffer];
			// a pass on depth alone: cleared to `clear` (below 0: loaded), then the halves at a and b
			void (^pass)(id<MTLTexture>, NSUInteger, float, float, float, BOOL, id<MTLTexture>) =
			    ^(id<MTLTexture> t, NSUInteger samples, float clear, float a, float b, BOOL stencil, id<MTLTexture> resolve) {
				MTLRenderPassDescriptor *d = [MTLRenderPassDescriptor new];
				d.depthAttachment.texture = t, d.depthAttachment.clearDepth = clear;
				d.depthAttachment.loadAction = clear < 0 ? MTLLoadActionLoad : MTLLoadActionClear;
				d.depthAttachment.resolveTexture = resolve;
				d.depthAttachment.storeAction = resolve ? MTLStoreActionMultisampleResolve : MTLStoreActionStore;
				if (f)
					d.stencilAttachment.texture = t, d.stencilAttachment.loadAction = MTLLoadActionLoad, d.stencilAttachment.storeAction = MTLStoreActionStore;
				id<MTLRenderCommandEncoder> r = [cb renderCommandEncoderWithDescriptor:d];
				if (a >= 0) {
					const float v[2] = { a, b };
					[r setRenderPipelineState:pipe(samples, NO)];
					[r setDepthStencilState:state(MTLCompareFunctionAlways, YES, stencil)];
					[r setVertexBytes:v length:8 atIndex:0];
					[r drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:12];
				}
				[r endEncoding];
			};
			const float first = greater ? 0.0f : 1.0f;   // what the texture is cleared to at first: nothing nearer, for the test below
			float left = 0.25f, right = 0.75f;
			pass(z, 1, first, -1, -1, NO, nil);
			if (way == 0)
				left = right = first;
			else if (way == 1)
				pass(z, 1, -1, left, right, NO, nil);
			else if (way == 2)
				pass(ms, 4, 0.5f, left, right, NO, z);
			else if (way == 3) {
				pass(other, 1, 0.5f, left, right, NO, nil);
				id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
				[b copyFromTexture:other toTexture:z];
				[b endEncoding];
			} else if (way == 4) {
				id<MTLBuffer> data = [dev newBufferWithLength:w * h * 4 options:MTLResourceStorageModeShared];
				for (NSUInteger i = 0; i < w * h; i++)
					((float *)data.contents)[i] = i % w < w / 2 ? left : right;
				id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
				[b copyFromBuffer:data sourceOffset:0 sourceBytesPerRow:w * 4 sourceBytesPerImage:w * h * 4 sourceSize:MTLSizeMake(w, h, 1)
				        toTexture:z destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
				[b endEncoding];
			} else if (way == 5)
				pass(z, 1, -1, left, right, YES, nil);
			else {   // drawn, then cleared again to the middle
				pass(z, 1, -1, left, right, NO, nil);
				pass(z, 1, 0.5f, -1, -1, NO, nil);
				left = right = 0.5f;
			}
			// the test: the halves at 0.4 and 0.6 against it
			MTLRenderPassDescriptor *d = [MTLRenderPassDescriptor new];
			d.colorAttachments[0].texture = colour, d.colorAttachments[0].loadAction = MTLLoadActionClear, d.colorAttachments[0].storeAction = MTLStoreActionStore;
			d.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 1);
			d.depthAttachment.texture = z, d.depthAttachment.loadAction = MTLLoadActionLoad, d.depthAttachment.storeAction = MTLStoreActionStore;
			if (f)
				d.stencilAttachment.texture = z, d.stencilAttachment.loadAction = MTLLoadActionLoad;
			id<MTLRenderCommandEncoder> r = [cb renderCommandEncoderWithDescriptor:d];
			const float v[2] = { 0.4f, 0.6f };
			[r setRenderPipelineState:pipe(1, YES)];
			[r setDepthStencilState:state(greater ? MTLCompareFunctionGreater : MTLCompareFunctionLess, NO, NO)];
			[r setVertexBytes:v length:8 atIndex:0];
			[r drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:12];
			[r endEncoding];
			id<MTLBuffer> out = [dev newBufferWithLength:w * h * 4 options:MTLResourceStorageModeShared];
			id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
			[b copyFromTexture:colour sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(w, h, 1)
			          toBuffer:out destinationOffset:0 destinationBytesPerRow:w * 4 destinationBytesPerImage:w * h * 4];
			[b endEncoding];
			[cb commit], [cb waitUntilCompleted];
			const BOOL want[2] = { greater ? 0.4f > left : 0.4f < left, greater ? 0.6f > right : 0.6f < right };
			NSUInteger bad = 0;
			for (NSUInteger i = 0; i < w * h; i++)
				bad += (((uint8_t *)out.contents)[i * 4] == 255) != want[i % w >= w / 2];
			cases++;
			if (bad || cb.error) {
				wrong++;
				printf("%s, %s, %lux%lu, %s: %lu pixels wrong %s\n", f ? "depth and stencil" : "depth", ways[way], (unsigned long)w, (unsigned long)h,
				       greater ? "greater" : "less", (unsigned long)bad, cb.error.localizedDescription.UTF8String ?: "");
			}
		}
		printf("%d of %d cases wrong\n", wrong, cases);
		return wrong != 0;
	}
}
