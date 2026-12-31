// What a texture view says of itself, and what a shader reads through it: a 2D texture seen as an array of one (RealityKit's tone mapping takes
// its picture that way, and refused a view that called itself 2D), and texture buffers made from the device without a buffer.
// clang -fobjc-arc -framework Metal -framework Foundation test/texture-view-type-probe.m -o texture-view-type-probe
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

static int checks, wrong;
static void check(NSString *what, NSString *got, NSString *want) {
	checks++;
	if (![got isEqual:want])
		wrong++, printf("FAIL %s: %s, not %s\n", what.UTF8String, got.UTF8String, want.UTF8String);
}

static NSString *said(id<MTLTexture> t) {
	return t ? [NSString stringWithFormat:@"type %lu, %lux%lux%lu, %lu slices, %lu levels, %lu samples", t.textureType, t.width, t.height, t.depth,
	                                      t.arrayLength, t.mipmapLevelCount, t.sampleCount] : @"none";
}

static NSString *const kSource = @"#include <metal_stdlib>\nusing namespace metal;\n"
	"kernel void one(texture2d_array<float> t [[texture(0)]], device float4 *o [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {\n"
	"	constexpr sampler s(filter::nearest, coord::pixel);\n"
	"	const uint i = p.y * 8 + p.x;\n"
	"	o[2 * i] = t.read(p, 0);\n"
	"	o[2 * i + 1] = t.sample(s, float2(p) + 0.5, 0) + float4(0, 0, 0, t.get_array_size() + 10 * t.get_num_mip_levels());\n"
	"}\n"
	"kernel void put(texture2d_array<float, access::write> t [[texture(0)]], uint2 p [[thread_position_in_grid]]) { t.write(float4(p.x, p.y, 7, 0) / 255, p, 0); }\n"
	"kernel void fill(texture_buffer<float, access::write> t [[texture(0)]], uint i [[thread_position_in_grid]]) { t.write(float4(i, 2 * i, t.get_width(), 1) / 255, i); }\n"
	"kernel void sum(texture_buffer<float, access::read> t [[texture(0)]], device float4 *o [[buffer(0)]], uint i [[thread_position_in_grid]]) { o[i] = t.read(i) * 255; }\n";

static id<MTLDevice> device;
static id<MTLCommandQueue> queue;
static id<MTLLibrary> library;
static void run(NSString *name, id<MTLTexture> t, id<MTLBuffer> b, MTLSize size) {
	id<MTLCommandBuffer> c = [queue commandBuffer];
	id<MTLComputeCommandEncoder> e = [c computeCommandEncoder];
	[e setComputePipelineState:[device newComputePipelineStateWithFunction:[library newFunctionWithName:name] error:NULL]];
	[e setTexture:t atIndex:0];
	if (b)
		[e setBuffer:b offset:0 atIndex:0];
	[e dispatchThreads:size threadsPerThreadgroup:MTLSizeMake(4, 1, 1)];
	[e endEncoding];
	[c commit];
	[c waitUntilCompleted];
}

int main(void) {
	@autoreleasepool {
		device = MTLCreateSystemDefaultDevice();
		queue = [device newCommandQueue];
		NSError *error = nil;
		library = [device newLibraryWithSource:kSource options:nil error:&error];
		if (!library) { printf("%s\n", error.localizedDescription.UTF8String); return 2; }
		id<MTLBuffer> out = [device newBufferWithLength:4096 options:0];
		const float *f = out.contents;
		uint8_t texels[8 * 8 * 4];
		for (int i = 0; i < 256; i++)
			texels[i] = i * 7;

		for (int storage = 0; storage < 2; storage++)
			for (int levels = 1; levels <= 3; levels += 2) {
				MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:8 height:8 mipmapped:NO];
				d.mipmapLevelCount = levels;
				d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | MTLTextureUsageRenderTarget | MTLTextureUsagePixelFormatView;
				d.storageMode = storage ? MTLStorageModePrivate : MTLStorageModeManaged;
				id<MTLTexture> t = [device newTextureWithDescriptor:d];
				id<MTLBuffer> from = [device newBufferWithBytes:texels length:sizeof texels options:0];
				id<MTLCommandBuffer> c = [queue commandBuffer];
				id<MTLBlitCommandEncoder> b = [c blitCommandEncoder];
				[b copyFromBuffer:from sourceOffset:0 sourceBytesPerRow:32 sourceBytesPerImage:0 sourceSize:MTLSizeMake(8, 8, 1) toTexture:t
				 destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
				[b endEncoding];
				[c commit];
				NSString *here = [NSString stringWithFormat:@"%s, %d levels", storage ? "private" : "managed", levels];
				id<MTLTexture> v = [t newTextureViewWithPixelFormat:t.pixelFormat textureType:MTLTextureType2DArray levels:NSMakeRange(0, levels) slices:NSMakeRange(0, 1)];
				NSString *want = [NSString stringWithFormat:@"type 3, 8x8x1, 1 slices, %d levels, 1 samples", levels];
				check([@"array view of a 2D texture, " stringByAppendingString:here], said(v), want);
				check([@"view of that view, " stringByAppendingString:here], said([v newTextureViewWithPixelFormat:MTLPixelFormatRGBA8Uint]), want);
				check([@"back to 2D, " stringByAppendingString:here],
				      said([v newTextureViewWithPixelFormat:t.pixelFormat textureType:MTLTextureType2D levels:NSMakeRange(0, 1) slices:NSMakeRange(0, 1)]),
				      @"type 2, 8x8x1, 1 slices, 1 levels, 1 samples");
				run(@"one", v, out, MTLSizeMake(8, 8, 1));
				int off = 0;
				for (int i = 0; i < 64; i++)
					for (int k = 0; k < 4; k++) {
						const float x = texels[4 * i + k] / 255.0f, sizes = k == 3 ? 1 + 10 * levels : 0;
						off += fabsf(f[8 * i + k] - x) > 1e-3 || fabsf(f[8 * i + 4 + k] - x - sizes) > 1e-3;
					}
				check([@"read through it, " stringByAppendingString:here], [NSString stringWithFormat:@"%d wrong", off], @"0 wrong");
				run(@"put", v, nil, MTLSizeMake(8, 8, 1));
				run(@"one", v, out, MTLSizeMake(8, 8, 1));
				off = 0;
				for (int i = 0; i < 64; i++)
					off += fabsf(f[8 * i] * 255 - i % 8) > .1 || fabsf(f[8 * i + 1] * 255 - i / 8) > .1 || fabsf(f[8 * i + 2] * 255 - 7) > .1;
				check([@"written through it, " stringByAppendingString:here], [NSString stringWithFormat:@"%d wrong", off], @"0 wrong");
			}

		// a texture buffer from the device: its own memory
		for (int width = 1; width <= 100; width += 99)
			for (int storage = 0; storage < 3; storage++) {
				const MTLResourceOptions options = storage == 0 ? MTLResourceStorageModeShared : storage == 1 ? MTLResourceStorageModeManaged : MTLResourceStorageModePrivate;
				MTLTextureDescriptor *d = [MTLTextureDescriptor textureBufferDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:width
				                                                                      resourceOptions:options usage:MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite];
				id<MTLTexture> t = [device newTextureWithDescriptor:d];
				NSString *here = [NSString stringWithFormat:@"texture buffer of %d, storage %d", width, storage];
				check(here, said(t), [NSString stringWithFormat:@"type 9, %dx1x1, 1 slices, 1 levels, 1 samples", width]);
				check([here stringByAppendingString:@": its buffer"], t.buffer ? @"one" : @"none", @"none");
				check([here stringByAppendingString:@": its storage"], @(t.storageMode).stringValue, @(options >> MTLResourceStorageModeShift).stringValue);
				if (!t)
					continue;
				run(@"fill", t, nil, MTLSizeMake(width, 1, 1));
				run(@"sum", t, out, MTLSizeMake(width, 1, 1));
				int off = 0;
				for (int i = 0; i < width; i++)
					off += fabsf(f[4 * i] - i) > .1 || fabsf(f[4 * i + 1] - 2 * i) > .1 || fabsf(f[4 * i + 2] - width) > .1;
				check([here stringByAppendingString:@": written and read"], [NSString stringWithFormat:@"%d wrong", off], @"0 wrong");
			}
		printf("%d of %d checks failed\n", wrong, checks);
		return wrong != 0;
	}
}
