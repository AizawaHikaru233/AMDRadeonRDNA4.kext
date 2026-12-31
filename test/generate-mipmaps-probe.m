// generateMipmapsForTexture: every level against a linear sample of the level before it, on every colour format that can be filtered, for 2D
// textures of even and odd sides, arrays, cubes and 3D textures, and through a view of some levels and slices. The first level is drawn (RGB9E5,
// which not every GPU draws to: copied from a buffer), the levels are compared by a kernel, so the texture unit decodes both.
//
//   clang -fobjc-arc -O2 test/generate-mipmaps-probe.m -framework Metal -framework Foundation -framework CoreGraphics -o generate-mipmaps-probe
#import <Metal/Metal.h>

static NSString *const kSource = @"#include <metal_stdlib>\n"
"using namespace metal;\n"
"struct V { float4 p [[position]]; };\n"
"vertex V v(uint i [[vertex_id]]) { return { float4(float2((i << 1) & 2, i & 2) * 2 - 1, 0, 1) }; }\n"
"fragment float4 f(V in [[stage_in]], constant uint &slice [[buffer(0)]]) {\n"
"  const uint2 p = uint2(in.p.xy); uint h = p.x * 73856093u ^ p.y * 19349663u ^ (slice + 1) * 83492791u; h ^= h >> 13; h *= 0x5bd1e995u; h ^= h >> 15;\n"
"  return float4(h & 255, h >> 8 & 255, h >> 16 & 255, h >> 24) / 255; }\n"
"template <typename T> float4 off(T t, uint2 p, uint slice, uint l) {\n"
"  constexpr sampler s(filter::linear, mip_filter::nearest, address::clamp_to_edge);\n"
"  const float2 at = (float2(p) + 0.5) / float2(t.get_width(l), t.get_height(l));\n"
"  return abs(t.sample(s, at, slice, level(l - 1)) - t.read(p, slice, l)); }\n"
"kernel void compare3(texture3d<float> t [[texture(0)]], device atomic_uint *worst [[buffer(0)]], constant uint2 &where [[buffer(1)]], uint3 p [[thread_position_in_grid]]) {\n"
"  constexpr sampler s(filter::linear, mip_filter::nearest, address::clamp_to_edge); const uint l = where.y;\n"
"  const float3 at = (float3(p) + 0.5) / float3(t.get_width(l), t.get_height(l), t.get_depth(l));\n"
"  const float4 d = abs(t.sample(s, at, level(l - 1)) - t.read(p, l));\n"
"  for (int c = 0; c < 4; c++) atomic_fetch_max_explicit(worst + c, isfinite(d[c]) ? uint(d[c] * 1e6) : 0xffffffffu, memory_order_relaxed); }\n"
"kernel void compare(texture2d_array<float> t [[texture(0)]], device atomic_uint *worst [[buffer(0)]], constant uint2 &where [[buffer(1)]], uint2 p [[thread_position_in_grid]]) {\n"
"  const float4 d = off(t, p, where.x, where.y);\n"
"  for (int c = 0; c < 4; c++) atomic_fetch_max_explicit(worst + c, isfinite(d[c]) ? uint(d[c] * 1e6) : 0xffffffffu, memory_order_relaxed); }\n";

int main(void)
{
	@autoreleasepool {
		id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
		id<MTLCommandQueue> queue = [dev newCommandQueue];
		NSError *error = nil;
		id<MTLLibrary> lib = [dev newLibraryWithSource:kSource options:nil error:&error];
		id<MTLComputePipelineState> compare = lib ? [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"compare"] error:&error] : nil;
		id<MTLComputePipelineState> compare3 = compare ? [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"compare3"] error:&error] : nil;
		if (!compare3) {
			printf("no kernel: %s\n", error.description.UTF8String);
			return 1;
		}
		// the largest difference of colour and alpha: half a step of the format each for the level and its sample, in linear light for sRGB
		const struct { const char *name; MTLPixelFormat format; float colour, alpha; } formats[] = {
			{ "R8Unorm", MTLPixelFormatR8Unorm, .003f, 0 }, { "RG8Unorm", MTLPixelFormatRG8Unorm, .003f, 0 },
			{ "RGBA8Unorm", MTLPixelFormatRGBA8Unorm, .003f, .003f }, { "BGRA8Unorm", MTLPixelFormatBGRA8Unorm, .003f, .003f },
			{ "RGBA8Unorm_sRGB", MTLPixelFormatRGBA8Unorm_sRGB, .006f, .003f }, { "BGRA8Unorm_sRGB", MTLPixelFormatBGRA8Unorm_sRGB, .006f, .003f },
			{ "RGBA8Snorm", MTLPixelFormatRGBA8Snorm, .006f, .006f }, { "R16Unorm", MTLPixelFormatR16Unorm, .0001f, 0 },
			{ "RG16Unorm", MTLPixelFormatRG16Unorm, .0001f, 0 }, { "RGBA16Unorm", MTLPixelFormatRGBA16Unorm, .0001f, .0001f },
			{ "R16Float", MTLPixelFormatR16Float, .001f, 0 }, { "RG16Float", MTLPixelFormatRG16Float, .001f, 0 },
			{ "RGBA16Float", MTLPixelFormatRGBA16Float, .001f, .001f }, { "R32Float", MTLPixelFormatR32Float, .0001f, 0 },
			{ "RG32Float", MTLPixelFormatRG32Float, .0001f, 0 }, { "RGBA32Float", MTLPixelFormatRGBA32Float, .0001f, .0001f },
			{ "RGB10A2Unorm", MTLPixelFormatRGB10A2Unorm, .001f, .26f }, { "BGR10A2Unorm", MTLPixelFormatBGR10A2Unorm, .001f, .26f },
			{ "RG11B10Float", MTLPixelFormatRG11B10Float, .017f, 0 }, { "RGB9E5Float", MTLPixelFormatRGB9E5Float, .006f, 0 },
		};
		const struct { const char *name; MTLTextureType type; NSUInteger width, height, layers, depth, level, slice; } shapes[] = {
			{ "2D 64x32", MTLTextureType2D, 64, 32, 1, 1 }, { "2D 37x21", MTLTextureType2D, 37, 21, 1, 1 }, { "2D 300x1", MTLTextureType2D, 300, 1, 1, 1 },
			{ "array of 5", MTLTextureType2DArray, 48, 40, 5, 1 }, { "cube", MTLTextureTypeCube, 32, 32, 1, 1 },
			{ "3D 32x16x8", MTLTextureType3D, 32, 16, 1, 8 }, { "3D 21x37x7", MTLTextureType3D, 21, 37, 1, 7 },
			{ "array of 5, a view from level 1 and slice 2", MTLTextureType2DArray, 48, 40, 5, 1, 1, 2 },
		};
		int cases = 0, wrong = 0;
		for (size_t f = 0; f < sizeof formats / sizeof *formats; f++) {
			MTLRenderPipelineDescriptor *pd = [MTLRenderPipelineDescriptor new];
			pd.vertexFunction = [lib newFunctionWithName:@"v"];
			pd.fragmentFunction = [lib newFunctionWithName:@"f"];
			pd.colorAttachments[0].pixelFormat = formats[f].format;
			id<MTLRenderPipelineState> pattern = formats[f].format == MTLPixelFormatRGB9E5Float ? nil : [dev newRenderPipelineStateWithDescriptor:pd error:&error];
			for (size_t s = 0; s < sizeof shapes / sizeof *shapes; s++) @autoreleasepool {
				const BOOL cube = shapes[s].type == MTLTextureTypeCube, volume = shapes[s].type == MTLTextureType3D;
				const BOOL copied = formats[f].format == MTLPixelFormatRGB9E5Float;
				const NSUInteger slices = shapes[s].layers * (cube ? 6 : 1), first = shapes[s].level, from = shapes[s].slice;
				MTLTextureDescriptor *d = [MTLTextureDescriptor new];
				d.textureType = shapes[s].type, d.pixelFormat = formats[f].format, d.width = shapes[s].width, d.height = shapes[s].height;
				d.depth = shapes[s].depth, d.arrayLength = shapes[s].layers, d.storageMode = MTLStorageModePrivate;
				d.mipmapLevelCount = (NSUInteger)log2((double)MAX(d.depth, MAX(d.width, d.height))) + 1;
				d.usage = (copied ? 0 : MTLTextureUsageRenderTarget) | MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView;
				id<MTLTexture> t = [dev newTextureWithDescriptor:d];
				id<MTLTexture> made = !first ? t : [t newTextureViewWithPixelFormat:d.pixelFormat textureType:d.textureType
				                                                             levels:NSMakeRange(first, d.mipmapLevelCount - first) slices:NSMakeRange(from, slices - from)];
				id<MTLTexture> all = volume ? t : [t newTextureViewWithPixelFormat:d.pixelFormat textureType:MTLTextureType2DArray
				                                              levels:NSMakeRange(0, d.mipmapLevelCount) slices:NSMakeRange(0, slices)];
				id<MTLBuffer> worst = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
				memset(worst.contents, 0, 16);
				id<MTLCommandBuffer> cb = [queue commandBuffer];
				const NSUInteger w0 = MAX(d.width >> first, 1ul), h0 = MAX(d.height >> first, 1ul);
				id<MTLBuffer> texels = copied ? [dev newBufferWithLength:w0 * h0 * 4 * slices * d.depth options:MTLResourceStorageModeShared] : nil;
				for (NSUInteger i = 0; i < texels.length / 4; i++)   // (values up to 1)
					((uint32_t *)texels.contents)[i] = (uint32_t)(i * 0x9e3779b1u ^ i << 13) >> 5 | 15u << 27;
				for (uint32_t z = 0; z < slices * d.depth; z++) {
					if (copied) {
						id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
						[b copyFromBuffer:texels sourceOffset:z * w0 * h0 * 4 sourceBytesPerRow:w0 * 4 sourceBytesPerImage:w0 * h0 * 4 sourceSize:MTLSizeMake(w0, h0, 1)
						        toTexture:t destinationSlice:volume ? 0 : z destinationLevel:first destinationOrigin:MTLOriginMake(0, 0, volume ? z : 0)];
						[b endEncoding];
						continue;
					}
					MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor new];
					rp.colorAttachments[0].texture = t, rp.colorAttachments[0].level = first;
					if (volume)
						rp.colorAttachments[0].depthPlane = z;
					else
						rp.colorAttachments[0].slice = z;
					rp.colorAttachments[0].loadAction = MTLLoadActionClear, rp.colorAttachments[0].storeAction = MTLStoreActionStore;
					id<MTLRenderCommandEncoder> r = [cb renderCommandEncoderWithDescriptor:rp];
					[r setRenderPipelineState:pattern];
					[r setFragmentBytes:&z length:4 atIndex:0];
					[r drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
					[r endEncoding];
				}
				id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
				[b generateMipmapsForTexture:made];
				[b endEncoding];
				id<MTLComputeCommandEncoder> c = [cb computeCommandEncoder];
				[c setComputePipelineState:volume ? compare3 : compare];
				[c setTexture:all atIndex:0];
				[c setBuffer:worst offset:0 atIndex:0];
				for (uint32_t z = (uint32_t)from; z < slices; z++)
					for (uint32_t l = (uint32_t)first + 1; l < d.mipmapLevelCount; l++) {
						const uint32_t where[2] = { z, l };
						[c setBytes:where length:8 atIndex:1];
						[c dispatchThreads:MTLSizeMake(MAX(d.width >> l, 1ul), MAX(d.height >> l, 1ul), MAX(d.depth >> l, 1ul)) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
					}
				[c endEncoding];
				[cb commit];
				[cb waitUntilCompleted];
				const uint32_t *w = worst.contents;
				const float colour = MAX(w[0], MAX(w[1], w[2])) / 1e6f, alpha = w[3] / 1e6f;
				// (a 3D texture's, or RGB9E5's, need not come from the sampler: its weights have 8 bits)
				const float near = volume || copied ? .008f : 0;
				const BOOL ok = t && made && all && (pattern || copied) && !cb.error && colour <= formats[f].colour + near && alpha <= formats[f].alpha + near;
				cases++, wrong += !ok;
				if (!ok)
					printf("FAIL %s, %s: off by %g, alpha %g %s\n", formats[f].name, shapes[s].name, colour, alpha, cb.error.localizedDescription.UTF8String ?: t ? "" : "(no texture)");
			}
		}
		printf("generate-mipmaps-probe: %d of %d cases wrong on %s\n", wrong, cases, dev.name.UTF8String);
		return wrong != 0;
	}
}
