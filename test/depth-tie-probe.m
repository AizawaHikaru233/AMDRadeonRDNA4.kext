// Quads all at one depth with MTLCompareFunctionLess, into three colour targets: the first one drawn stays at every pixel. One scene over and
// over, compared with what the CPU says is there; ./depth-tie-probe [rounds].
// clang -fobjc-arc -framework Metal -framework Foundation test/depth-tie-probe.m -o depth-tie-probe
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

enum { S = 256, kColours = 3, kDraws = 40 };

static NSString *const kSource = @"#include <metal_stdlib>\n"
	"using namespace metal;\n"
	"vertex float4 v(uint i [[vertex_id]], constant int4 &r [[buffer(0)]]) {\n"
	"	return float4(float2(i == 1 || i == 2 || i == 4 ? r.z : r.x, i == 2 || i == 4 || i == 5 ? r.w : r.y) / 1000, 0.5, 1);\n"
	"}\n"
	"struct O { float4 a [[color(0)]], b [[color(1)]], c [[color(2)]]; };\n"
	"fragment O f(constant uint &i [[buffer(0)]]) { return { float4(i, 0, 0, 0) / 255, float4(i, 1, 0, 0) / 255, float4(i, 2, 0, 0) / 255 }; }\n";

int main(int argc, char **argv) {
	@autoreleasepool {
		const int rounds = argc > 1 ? atoi(argv[1]) : 10000;
		id<MTLDevice> device = MTLCreateSystemDefaultDevice();
		id<MTLCommandQueue> queue = [device newCommandQueue];
		NSError *error = nil;
		id<MTLLibrary> library = [device newLibraryWithSource:kSource options:nil error:&error];
		MTLRenderPipelineDescriptor *pipeline = [MTLRenderPipelineDescriptor new];
		pipeline.vertexFunction = [library newFunctionWithName:@"v"];
		pipeline.fragmentFunction = [library newFunctionWithName:@"f"];
		pipeline.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
		MTLDepthStencilDescriptor *test = [MTLDepthStencilDescriptor new];
		test.depthCompareFunction = MTLCompareFunctionLess;
		test.depthWriteEnabled = YES;

		MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor new];
		MTLTextureDescriptor *t = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:S height:S mipmapped:NO];
		t.usage = MTLTextureUsageRenderTarget;
		t.storageMode = MTLStorageModePrivate;
		for (int k = 0; k < kColours; k++) {
			pipeline.colorAttachments[k].pixelFormat = t.pixelFormat;
			pass.colorAttachments[k].texture = [device newTextureWithDescriptor:t];
			pass.colorAttachments[k].loadAction = MTLLoadActionClear;
			pass.colorAttachments[k].storeAction = MTLStoreActionStore;
			pass.colorAttachments[k].clearColor = MTLClearColorMake(1, k / 255.0, 0, 0);
		}
		t.pixelFormat = MTLPixelFormatDepth32Float;
		pass.depthAttachment.texture = [device newTextureWithDescriptor:t];
		pass.depthAttachment.loadAction = MTLLoadActionClear;
		pass.depthAttachment.clearDepth = 1;
		pass.depthAttachment.storeAction = MTLStoreActionStore;
		id<MTLRenderPipelineState> state = [device newRenderPipelineStateWithDescriptor:pipeline error:&error];
		id<MTLDepthStencilState> depth = [device newDepthStencilStateWithDescriptor:test];
		id<MTLBuffer> back = [device newBufferWithLength:S * S * 4 * kColours options:MTLResourceStorageModeShared];
		if (!state) { printf("no pipeline: %s\n", error.localizedDescription.UTF8String); return 2; }

		// the quads (thousandths of clip space: edges between pixel centres) and the first of them at each pixel
		int quads[kDraws][4];
		static uint8_t want[kColours][S * S][4];
		srandom(7);
		for (int k = 0; k < kColours; k++)
			for (int i = 0; i < S * S; i++)
				want[k][i][0] = 255, want[k][i][1] = k;
		for (int q = kDraws - 1; q >= 0; q--) {
			int *r = quads[q];
			r[0] = random() % 1601 - 1000, r[1] = random() % 1601 - 1000, r[2] = r[0] + 200 + random() % 801, r[3] = r[1] + 200 + random() % 801;
			for (int i = 0; i < S * S; i++) {
				const double x = (i % S + 0.5) * 2000 / S - 1000, y = 1000 - (i / S + 0.5) * 2000 / S;
				for (int k = 0; k < kColours && x > r[0] && x < r[2] && y > r[1] && y < r[3]; k++)
					want[k][i][0] = q;
			}
		}
		int wrong = 0;
		for (int n = 0; n < rounds; n++) @autoreleasepool {
			id<MTLCommandBuffer> commands = [queue commandBuffer];
			id<MTLRenderCommandEncoder> draw = [commands renderCommandEncoderWithDescriptor:pass];
			[draw setRenderPipelineState:state];
			[draw setDepthStencilState:depth];
			for (uint32_t q = 0; q < kDraws; q++) {
				[draw setVertexBytes:quads[q] length:16 atIndex:0];
				[draw setFragmentBytes:&q length:4 atIndex:0];
				[draw drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
			}
			[draw endEncoding];
			id<MTLBlitCommandEncoder> blit = [commands blitCommandEncoder];
			for (int k = 0; k < kColours; k++)
				[blit copyFromTexture:pass.colorAttachments[k].texture sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
				           sourceSize:MTLSizeMake(S, S, 1) toBuffer:back destinationOffset:S * S * 4 * k destinationBytesPerRow:S * 4 destinationBytesPerImage:0];
			[blit endEncoding];
			[commands commit];
			[commands waitUntilCompleted];
			if (!memcmp(back.contents, want, sizeof want))
				continue;
			const uint8_t (*got)[4] = back.contents;
			int i = 0;
			while (!memcmp(got[i], want[0][i], 4))
				i++;
			if (wrong++ < 5)
				printf("round %d: colour %d at %d,%d is of draw %d, not %d\n", n, i / (S * S), i % S, i / S % S, got[i][0], want[0][i][0]);
		}
		printf("%d of %d rounds wrong\n", wrong, rounds);
		return wrong != 0;
	}
}
