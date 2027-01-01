// A draw that reads an attachment it also writes, as SwiftUI's renderer does with its coverage target on cards without programmable blending:
// texture memory barrier, then one draw into two attachments that reads the second as a texture, clears it, and tests a stencil it zeroes.
// (An Apple GPU promises this to Intel programs only: run the reference with arch -x86_64.)
// clang -arch x86_64 -mmacosx-version-min=14.0 -fobjc-arc -framework Metal -framework Foundation test/own-targets-probe.m -o own-targets-probe
#import <Metal/Metal.h>
enum { W = 96, H = 72 };
static NSString *const kSource = @"#include <metal_stdlib>\nusing namespace metal;\n"
	"struct O { half4 c [[color(0)]]; half2 m [[color(1)]]; }; struct C { half2 m [[color(1)]]; }; struct A { half4 c [[color(0)]]; };\n"
	"vertex float4 v(uint i [[vertex_id]], constant float4 &r [[buffer(0)]]) { return float4(i & 1 ? r.z : r.x, i & 2 ? r.w : r.y, .5, 1); }\n"
	"fragment C cover() { return { half2(0, 1) }; }\n"
	"fragment O both(float4 p [[position]], texture2d<half> m [[texture(5)]]) { half k = m.read(uint2(p.xy)).y; return { half4(.25, .5, 1, 1) * k, half2(k, 0) }; }\n"
	"fragment C second(float4 p [[position]], texture2d<half> m [[texture(5)]]) { return { half2(0, m.read(uint2(p.xy)).x * .5h) }; }\n"
	"fragment A show(float4 p [[position]], texture2d<half> m [[texture(5)]]) { return { half4(0, 0, 0, m.read(uint2(p.xy)).y) }; }\n";
int main(void)
{
	@autoreleasepool {
		id<MTLDevice> d = MTLCreateSystemDefaultDevice();
		NSError *e = nil;
		id<MTLLibrary> l = [d newLibraryWithSource:kSource options:nil error:&e];
		if (!l) { printf("no library: %s\n", e.description.UTF8String); return 2; }
		id<MTLRenderPipelineState> (^make)(NSString *, MTLColorWriteMask, MTLColorWriteMask) = ^id(NSString *f, MTLColorWriteMask a, MTLColorWriteMask b) {
			MTLRenderPipelineDescriptor *p = [MTLRenderPipelineDescriptor new];
			p.vertexFunction = [l newFunctionWithName:@"v"], p.fragmentFunction = [l newFunctionWithName:f];
			p.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm, p.colorAttachments[0].writeMask = a;
			p.colorAttachments[1].pixelFormat = MTLPixelFormatRG16Float, p.colorAttachments[1].writeMask = b;
			p.depthAttachmentPixelFormat = p.stencilAttachmentPixelFormat = MTLPixelFormatDepth32Float_Stencil8;
			NSError *why = nil;
			id<MTLRenderPipelineState> s = [d newRenderPipelineStateWithDescriptor:p error:&why];
			if (!s) printf("%s: %s\n", f.UTF8String, why.description.UTF8String), exit(2);
			return s;
		};
		id<MTLDepthStencilState> (^stencil)(MTLCompareFunction, MTLStencilOperation) = ^id(MTLCompareFunction c, MTLStencilOperation op) {
			MTLDepthStencilDescriptor *s = [MTLDepthStencilDescriptor new];
			s.depthCompareFunction = MTLCompareFunctionGreaterEqual;
			MTLStencilDescriptor *f = [MTLStencilDescriptor new];
			f.stencilCompareFunction = c, f.depthStencilPassOperation = op;
			s.frontFaceStencil = s.backFaceStencil = f;
			return [d newDepthStencilStateWithDescriptor:s];
		};
		MTLTextureDescriptor *t = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:W height:H mipmapped:NO];
		t.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead, t.storageMode = MTLStorageModePrivate;
		id<MTLTexture> colour = [d newTextureWithDescriptor:t];
		t.pixelFormat = MTLPixelFormatRG16Float;
		id<MTLTexture> mask = [d newTextureWithDescriptor:t];
		t.pixelFormat = MTLPixelFormatDepth32Float_Stencil8, t.usage = MTLTextureUsageRenderTarget;
		id<MTLTexture> depth = [d newTextureWithDescriptor:t];
		id<MTLCommandQueue> q = [d newCommandQueue];
		int bad = 0;
		for (int zeroes = 0; zeroes < 2; zeroes++) {   // the reading draw leaves the stencil, or zeroes it
			MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor new];
			rp.colorAttachments[0].texture = colour, rp.colorAttachments[0].loadAction = MTLLoadActionClear, rp.colorAttachments[0].storeAction = MTLStoreActionStore;
			rp.colorAttachments[1].texture = mask, rp.colorAttachments[1].loadAction = MTLLoadActionClear, rp.colorAttachments[1].storeAction = MTLStoreActionStore;
			rp.colorAttachments[0].clearColor = rp.colorAttachments[1].clearColor = MTLClearColorMake(0, 0, 0, 0);
			rp.depthAttachment.texture = rp.stencilAttachment.texture = depth;
			rp.depthAttachment.loadAction = rp.stencilAttachment.loadAction = MTLLoadActionClear, rp.depthAttachment.clearDepth = 0;
			id<MTLCommandBuffer> c = [q commandBuffer];
			id<MTLRenderCommandEncoder> r = [c renderCommandEncoderWithDescriptor:rp];
			void (^quad)(float, float, float, float) = ^(float x, float y, float x1, float y1) {
				const float at[4] = { x, y, x1, y1 };
				[r setVertexBytes:at length:16 atIndex:0];
				[r drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
			};
			[r setStencilReferenceValue:1];
			[r setDepthStencilState:stencil(MTLCompareFunctionAlways, MTLStencilOperationReplace)];
			[r setRenderPipelineState:make(@"cover", 0, MTLColorWriteMaskAll)];
			quad(-.5, -.5, .5, .5);
			[r setStencilReferenceValue:0];
			[r memoryBarrierWithScope:MTLBarrierScopeRenderTargets afterStages:MTLRenderStageFragment beforeStages:MTLRenderStageFragment];
			[r setFragmentTexture:mask atIndex:5];
			[r setDepthStencilState:stencil(MTLCompareFunctionNotEqual, zeroes ? MTLStencilOperationZero : MTLStencilOperationKeep)];
			[r setRenderPipelineState:make(@"both", MTLColorWriteMaskAll, MTLColorWriteMaskAll)];
			quad(-1, -1, 1, 1);
			[r memoryBarrierWithScope:MTLBarrierScopeRenderTargets afterStages:MTLRenderStageFragment beforeStages:MTLRenderStageFragment];
			[r setDepthStencilState:stencil(MTLCompareFunctionAlways, MTLStencilOperationKeep)];
			[r setRenderPipelineState:make(@"second", 0, MTLColorWriteMaskAll)];
			quad(-1, -1, 0, 1);
			[r memoryBarrierWithScope:MTLBarrierScopeRenderTargets afterStages:MTLRenderStageFragment beforeStages:MTLRenderStageFragment];
			[r setRenderPipelineState:make(@"show", MTLColorWriteMaskAlpha, 0)];
			quad(-1, -1, 1, 1);
			[r endEncoding];
			id<MTLBuffer> a = [d newBufferWithLength:W * H * 4 options:0], b = [d newBufferWithLength:W * H * 4 options:0];
			id<MTLBlitCommandEncoder> bl = [c blitCommandEncoder];
			[bl copyFromTexture:colour sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(W, H, 1) toBuffer:a destinationOffset:0 destinationBytesPerRow:W * 4 destinationBytesPerImage:W * H * 4];
			[bl copyFromTexture:mask sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(W, H, 1) toBuffer:b destinationOffset:0 destinationBytesPerRow:W * 4 destinationBytesPerImage:W * H * 4];
			[bl endEncoding], [c commit], [c waitUntilCompleted];
			const uint8_t *px = a.contents;
			const uint16_t *m = b.contents;
			int wrong = c.status != MTLCommandBufferStatusCompleted, at = -1;
			for (int y = 0; y < H; y++)
				for (int x = 0; x < W; x++) {
					const bool in = x >= W / 4 && x < W * 3 / 4 && y >= H / 4 && y < H * 3 / 4, left = x < W / 2;
					const int i = y * W + x;
					const bool ok = abs(px[4 * i] - (in ? 64 : 0)) < 2 && abs(px[4 * i + 2] - (in ? 255 : 0)) < 2 && abs(px[4 * i + 3] - (in && left ? 128 : 0)) < 2 &&
					                m[2 * i] == (in && !left ? 0x3c00 : 0) && m[2 * i + 1] == (in && left ? 0x3800 : 0);
					if (!ok && !wrong++)
						at = i;
				}
			if (wrong)
				bad++, printf("stencil %s: %d pixels wrong, the first %d,%d: colour %02x%02x%02x%02x, mask %04x %04x\n", zeroes ? "zeroed" : "kept", wrong, at % W, at / W,
				              px[4 * at], px[4 * at + 1], px[4 * at + 2], px[4 * at + 3], m[2 * at], m[2 * at + 1]);
		}
		printf("own-targets-probe: %d of 2 failed on %s\n", bad, d.name.UTF8String);
		return bad != 0;
	}
}
