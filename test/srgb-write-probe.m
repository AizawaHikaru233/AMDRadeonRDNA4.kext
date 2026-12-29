// srgb-write-probe: a kernel's writes into sRGB textures are stored as sRGB, their alpha as it is, and into the plain formats unchanged; by a
// constant and a run-time value, into levels, slices and depths. Apple's GPUs do it; the card's image stores leave the encoding out.
//   clang -arch x86_64 -mmacosx-version-min=14.0 -fobjc-arc test/srgb-write-probe.m -framework Metal -framework Foundation -framework CoreGraphics -o srgb-write-probe
#import <Metal/Metal.h>
#include <math.h>

static NSString *const kSource = @"#include <metal_stdlib>\nusing namespace metal;\n"
	"kernel void w2(texture2d<float, access::write> t [[texture(0)]], device const float4 *v [[buffer(0)]], constant uint &l [[buffer(1)]], uint2 g [[thread_position_in_grid]]) { t.write(v[g.x], g, l); }\n"
	"kernel void h2(texture2d<half, access::write> t [[texture(0)]], device const float4 *v [[buffer(0)]], uint2 g [[thread_position_in_grid]]) { t.write(half4(v[g.x]), g); }\n"
	"kernel void w3(texture3d<float, access::write> t [[texture(0)]], device const float4 *v [[buffer(0)]], uint3 g [[thread_position_in_grid]]) { t.write(v[g.x], g); }\n"
	"kernel void a2(texture2d_array<float, access::write> t [[texture(0)]], device const float4 *v [[buffer(0)]], uint3 g [[thread_position_in_grid]]) { t.write(v[g.x], g.xy, g.z); }\n"
	"kernel void w1(texture1d<float, access::write> t [[texture(0)]], device const float4 *v [[buffer(0)]], uint g [[thread_position_in_grid]]) { t.write(v[g], g); }\n";

static float encoded(float x) {
	x = fminf(fmaxf(x, 0), 1);
	return x < 0.0031308f ? 12.92f * x : 1.055f * powf(x, 1 / 2.4f) - 0.055f;
}

int main(void) {
	@autoreleasepool {
		enum { N = 32 };
		id<MTLDevice> device = MTLCreateSystemDefaultDevice();
		id<MTLCommandQueue> queue = [device newCommandQueue];
		NSError *error = nil;
		id<MTLLibrary> library = [device newLibraryWithSource:kSource options:nil error:&error];
		if (!library)
			return printf("library: %s\n", error.localizedDescription.UTF8String), 2;
		id<MTLBuffer> values = [device newBufferWithLength:N * 16 options:MTLResourceStorageModeShared];
		float *v = values.contents;
		for (int i = 0; i < N; i++)   // (out of 0..1 too, and near the curve's foot)
			v[4 * i] = i / 24.f - 0.1f, v[4 * i + 1] = i * 0.0002f, v[4 * i + 2] = (float)i * i / (N * N), v[4 * i + 3] = i / 31.f;
		static const MTLPixelFormat formats[] = { MTLPixelFormatRGBA8Unorm, MTLPixelFormatRGBA8Unorm_sRGB, MTLPixelFormatBGRA8Unorm, MTLPixelFormatBGRA8Unorm_sRGB };
		static const struct { const char *name, *function; MTLTextureType type; uint32_t levels, slices; } kCases[] = {
			{ "2D", "w2", MTLTextureType2D, 1, 1 }, { "2D, half", "h2", MTLTextureType2D, 1, 1 }, { "2D, level 1", "w2", MTLTextureType2D, 2, 1 },
			{ "3D", "w3", MTLTextureType3D, 1, 3 }, { "2D array", "a2", MTLTextureType2DArray, 1, 3 }, { "1D", "w1", MTLTextureType1D, 1, 1 } };
		int bad = 0, ran = 0;
		for (int f = 0; f < 4; f++)
			for (int k = 0; k < 6; k++)
				for (int s = 0; s < 2; s++) {
					const uint32_t level = kCases[k].levels - 1;
					MTLTextureDescriptor *d = [MTLTextureDescriptor new];
					d.textureType = kCases[k].type, d.pixelFormat = formats[f], d.width = N << level, d.height = 1 << level, d.mipmapLevelCount = kCases[k].levels;
					d.storageMode = s ? MTLStorageModePrivate : MTLStorageModeShared, d.usage = MTLTextureUsageShaderWrite;
					if (d.textureType == MTLTextureType3D)
						d.depth = kCases[k].slices;
					else
						d.arrayLength = kCases[k].slices;
					id<MTLTexture> t = [device newTextureWithDescriptor:d];
					id<MTLComputePipelineState> p = [device newComputePipelineStateWithFunction:[library newFunctionWithName:@(kCases[k].function)] error:&error];
					id<MTLBuffer> back = [device newBufferWithLength:N * 4 options:MTLResourceStorageModeShared];
					id<MTLCommandBuffer> cb = [queue commandBuffer];
					id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
					[e setComputePipelineState:p];
					[e setTexture:t atIndex:0];
					[e setBuffer:values offset:0 atIndex:0];
					[e setBytes:&level length:4 atIndex:1];
					[e dispatchThreads:MTLSizeMake(N, 1, kCases[k].slices) threadsPerThreadgroup:MTLSizeMake(N, 1, 1)];
					[e endEncoding];
					id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];   // (the last slice)
					const uint32_t last = kCases[k].slices - 1;
					[b copyFromTexture:t sourceSlice:d.textureType == MTLTextureType3D ? 0 : last sourceLevel:level
					      sourceOrigin:MTLOriginMake(0, 0, d.textureType == MTLTextureType3D ? last : 0) sourceSize:MTLSizeMake(N, 1, 1) toBuffer:back
					    destinationOffset:0 destinationBytesPerRow:N * 4 destinationBytesPerImage:N * 4];
					[b endEncoding];
					[cb commit];
					[cb waitUntilCompleted];
					ran++;
					const uint8_t *got = back.contents;
					int at = -1;
					for (int i = 0; i < N * 4 && at < 0 && !cb.error; i++) {
						const int c = f >= 2 && i % 4 < 3 ? 2 - i % 4 : i % 4;
						const float x = v[i / 4 * 4 + c], want = 255 * ((f & 1) && c < 3 ? encoded(x) : fminf(fmaxf(x, 0), 1));
						if (fabsf(got[i] - want) > 1.01f)
							at = i, printf("FAIL format %lu %s%s: byte %d is %d, not %.1f\n", formats[f], kCases[k].name, s ? ", private" : "", i, got[i], want);
					}
					bad += at >= 0 || cb.error;
				}
		printf("srgb-write-probe: %d of %d cases wrong on %s\n", bad, ran, device.name.UTF8String);
		return bad != 0;
	}
}
