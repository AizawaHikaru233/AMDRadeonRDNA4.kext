// Draws random colours to targets of each format and measures, in steps of the format, how far what is stored lies from what the shader gave
// and to which side. A normalised target has no side: colours cut to 16-bit floats on the way came out up to half a step dark (2026-12-31).
// A target of 16-bit floats takes them cut toward zero, half a step on average, on an M5 too.
// clang -fobjc-arc -framework Metal -framework Foundation colour-rounding-probe.m -o colour-rounding-probe
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <string.h>

static NSString *const kSource = @"#include <metal_stdlib>\nusing namespace metal;\n"
	"float4 colour(uint2 p, float from, float to) { uint h = p.x + 4096 * p.y; float4 c; for (int i = 0; i < 4; i++) { h = h * 747796405u + 2891336453u; uint w = ((h >> ((h >> 28) + 4)) ^ h) * 277803737u; c[i] = from + (to - from) * float(((w >> 22) ^ w) >> 8) / 16777216.f; } return c; }\n"
	"vertex float4 v(uint i [[vertex_id]]) { return float4(i == 1 ? 3 : -1, i == 2 ? 3 : -1, 0, 1); }\n"
	"struct Out { float4 c [[color(0)]]; float4 exact [[color(1)]]; };\n"
	"fragment Out f(float4 p [[position]], constant float2 &r [[buffer(0)]]) { Out o; o.c = o.exact = colour(uint2(p.xy), r.x, r.y); return o; }\n";

static float half(uint16_t h)
{
	const int e = h >> 10 & 31, m = h & 1023;
	const float v = e == 0 ? ldexpf(m, -24) : e == 31 ? INFINITY : ldexpf(1024 + m, e - 25);
	return h & 0x8000 ? -v : v;
}

int main(void)
{
	@autoreleasepool {
		enum { kSide = 256 };
		id<MTLDevice> device = MTLCreateSystemDefaultDevice();
		id<MTLCommandQueue> queue = [device newCommandQueue];
		NSError *error = nil;
		id<MTLLibrary> library = [device newLibraryWithSource:kSource options:nil error:&error];
		if (!library)
			return printf("no library: %s\n", error.localizedDescription.UTF8String), 1;
		// format, bytes a pixel, components, steps to 1 (0: 16-bit floats), the range drawn, the most one may be off, the lean
		const struct { const char *name; MTLPixelFormat format; int bytes, components; float steps, from, to, off, lean; } kinds[] = {
			{"R8Unorm", MTLPixelFormatR8Unorm, 1, 1, 255, 0, 1, .57, 0},
			{"RG8Unorm", MTLPixelFormatRG8Unorm, 2, 2, 255, 0, 1, .57, 0},
			{"RGBA8Unorm", MTLPixelFormatRGBA8Unorm, 4, 4, 255, 0, 1, .57, 0},
			{"RGBA8Snorm", MTLPixelFormatRGBA8Snorm, 4, 4, 127, -1, 1, .54, 0},
			{"RGB10A2Unorm", MTLPixelFormatRGB10A2Unorm, 4, 3, 1023, 0, 1, .76, 0},
			{"RG16Unorm", MTLPixelFormatRG16Unorm, 4, 2, 65535, 0, 1, .51, 0},
			{"R16Float", MTLPixelFormatR16Float, 2, 1, 0, .5, .99, 1, -.5},
			{"RG16Float", MTLPixelFormatRG16Float, 4, 2, 0, .5, .99, 1, -.5},
			{"RGBA16Float", MTLPixelFormatRGBA16Float, 8, 4, 0, .5, .99, 1, -.5},
			{"RGBA16Float below 0", MTLPixelFormatRGBA16Float, 8, 4, 0, -.99, -.5, 1, -.5},
		};
		int wrong = 0;
		for (size_t k = 0; k < sizeof kinds / sizeof *kinds; k++) {
			MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:kinds[k].format width:kSide height:kSide mipmapped:NO];
			td.usage = MTLTextureUsageRenderTarget, td.storageMode = MTLStorageModePrivate;
			id<MTLTexture> target = [device newTextureWithDescriptor:td];
			td.pixelFormat = MTLPixelFormatRGBA32Float;
			id<MTLTexture> exact = [device newTextureWithDescriptor:td];
			MTLRenderPipelineDescriptor *pd = [MTLRenderPipelineDescriptor new];
			pd.vertexFunction = [library newFunctionWithName:@"v"], pd.fragmentFunction = [library newFunctionWithName:@"f"];
			pd.colorAttachments[0].pixelFormat = kinds[k].format, pd.colorAttachments[1].pixelFormat = MTLPixelFormatRGBA32Float;
			id<MTLRenderPipelineState> pipeline = [device newRenderPipelineStateWithDescriptor:pd error:&error];
			MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor new];
			pass.colorAttachments[0].texture = target, pass.colorAttachments[1].texture = exact;
			pass.colorAttachments[0].storeAction = pass.colorAttachments[1].storeAction = MTLStoreActionStore;
			id<MTLBuffer> got = [device newBufferWithLength:kSide * kSide * kinds[k].bytes options:0], want = [device newBufferWithLength:kSide * kSide * 16 options:0];
			id<MTLCommandBuffer> commands = [queue commandBuffer];
			id<MTLRenderCommandEncoder> draw = [commands renderCommandEncoderWithDescriptor:pass];
			[draw setRenderPipelineState:pipeline];
			const float range[2] = {kinds[k].from, kinds[k].to};
			[draw setFragmentBytes:range length:sizeof range atIndex:0];
			[draw drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
			[draw endEncoding];
			id<MTLBlitCommandEncoder> blit = [commands blitCommandEncoder];
			const MTLSize size = MTLSizeMake(kSide, kSide, 1);
			[blit copyFromTexture:target sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:size toBuffer:got
			    destinationOffset:0 destinationBytesPerRow:kSide * kinds[k].bytes destinationBytesPerImage:0];
			[blit copyFromTexture:exact sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:size toBuffer:want
			    destinationOffset:0 destinationBytesPerRow:kSide * 16 destinationBytesPerImage:0];
			[blit endEncoding];
			[commands commit];
			[commands waitUntilCompleted];
			double most = 0, sum = 0;
			for (int i = 0; i < kSide * kSide; i++)
				for (int c = 0; c < kinds[k].components; c++) {
					const uint8_t *p = (const uint8_t *)got.contents + i * kinds[k].bytes;
					const float is = ((const float *)want.contents)[4 * i + c];
					uint16_t w;
					uint32_t d;
					double off;   // away from zero positive, in steps
					if (kinds[k].steps == 0)
						memcpy(&w, p + 2 * c, 2), off = (fabs((double)half(w)) - fabs((double)is)) * 2048;
					else if (kinds[k].steps == 65535)
						memcpy(&w, p + 2 * c, 2), off = w - (double)is * 65535;
					else if (kinds[k].steps == 1023)
						memcpy(&d, p, 4), off = (d >> 10 * c & 1023) - (double)is * 1023;
					else if (kinds[k].steps == 127)
						off = fabs((double)(int8_t)p[c]) - fabs((double)is * 127);
					else
						off = p[c] - (double)is * 255;
					most = fmax(most, fabs(off)), sum += off;
				}
			const double lean = sum / (kSide * kSide * kinds[k].components);
			const BOOL ok = commands.status == MTLCommandBufferStatusCompleted && most <= kinds[k].off && fabs(lean - kinds[k].lean) <= .01;
			wrong += !ok;
			printf("%-20s at most %.3f steps off, %+.4f on average%s\n", kinds[k].name, most, lean, ok ? "" : "  WRONG");
		}
		printf("%d wrong on %s\n", wrong, device.name.UTF8String);
		return wrong != 0;
	}
}
