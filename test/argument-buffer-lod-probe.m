// Explicit LODs of textures read from an argument buffer, in vertex and fragment functions: 2D (float, int and uint) and cubes, their mip
// levels a colour each, the expected one worked out here. Texture handles have no level table (rdna4mtlc.h RDNA4_MTLC_LEVEL_FIRST is of the
// textures bound to a stage), so a shader that looked for one there read a T# in front of the handle pool: another texture's, or no memory.
// A bound texture is sampled beside them, as the control.
//
//   clang -O2 -Wall -fobjc-arc test/argument-buffer-lod-probe.m -framework Metal -framework Foundation -framework IOKit -o /tmp/argument-buffer-lod-probe
//   RDNA4_TEST_DRIVER=<bundle>/Contents/MacOS/AMDRadeonRDNA4MTLDriver /tmp/argument-buffer-lod-probe [case ...]
//
// Do not run it on a driver without the fix: the T# it loads there can hang the GPU. Exit 0: every draw is right. Exit 2: the setup failed.
#import <Metal/Metal.h>
#import <objc/message.h>
#import <IOKit/IOKitLib.h>
#include <dlfcn.h>

enum { SIZE = 64, LEVELS = 7, SPARE = 480 };   // SPARE: textures asked their handles in between, past the 416 slots of the old reach
static NSString *const source = @R"(
#include <metal_stdlib>
using namespace metal;
struct Textures { texture2d<float> f; texture2d<int> i; texture2d<uint> u; texturecube<float> c; sampler s; };
struct V { float4 p [[position]]; float4 c [[flat]]; };
static float4 corner(uint id) { return float4(id == 1 ? 3 : -1, id == 2 ? 3 : -1, 0, 1); }
static float4 at(constant Textures &t, int kind, float lod) {
	const float2 uv(0.5);
	switch (kind) {
	case 0: return t.f.sample(t.s, uv, level(lod));
	case 1: return float4(t.i.sample(t.s, uv, level(lod))) / 255;
	case 2: return float4(t.u.sample(t.s, uv, level(lod))) / 255;
	case 3: return t.c.sample(t.s, float3(0.1, 0.2, 1), level(lod));
	default: return float4(t.f.get_num_mip_levels(), t.c.get_num_mip_levels(), t.f.get_width(1), 255) / 255;
	}
}
vertex V vsPlain(uint id [[vertex_id]]) { return { corner(id), 0 }; }
vertex V vsLod(uint id [[vertex_id]], constant Textures &t [[buffer(0)]], constant float &lod [[buffer(1)]], constant int &kind [[buffer(2)]]) {
	return { corner(id), at(t, kind, lod) }; }
vertex V vsBound(uint id [[vertex_id]], texture2d<float> f [[texture(0)]], constant Textures &t [[buffer(0)]], constant float &lod [[buffer(1)]]) {
	return { corner(id), f.sample(t.s, float2(0.5), level(lod)) }; }
fragment float4 fsPass(V in [[stage_in]]) { return in.c; }
fragment float4 fsLod(V in [[stage_in]], constant Textures &t [[buffer(0)]], constant float &lod [[buffer(1)]], constant int &kind [[buffer(2)]]) {
	return at(t, kind, lod); }
fragment float4 fsBound(V in [[stage_in]], texture2d<float> f [[texture(0)]], constant Textures &t [[buffer(0)]], constant float &lod [[buffer(1)]]) {
	return f.sample(t.s, float2(0.5), level(lod)); }
)";
struct Textures { uint64_t f, i, u, c, s; };
static const float lods[] = { 0, 1, 1.5, 3.25, 6, 9 };
static const char *const kinds[] = { "2D float", "2D int", "2D uint", "cube", "level count", "bound 2D" };
enum { LODS = sizeof lods / sizeof *lods, KINDS = 6 };

static int colour(int level, int c) { return c == 0 ? 20 + 30 * level : c == 1 ? 230 - 30 * level : 7 * level; }

static id<MTLTexture> texture(id<MTLDevice> dev, MTLPixelFormat format, BOOL cube)
{
	MTLTextureDescriptor *d = cube ? [MTLTextureDescriptor textureCubeDescriptorWithPixelFormat:format size:SIZE mipmapped:YES]
	                               : [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:SIZE height:SIZE mipmapped:YES];
	d.usage = MTLTextureUsageShaderRead;
	d.storageMode = MTLStorageModeManaged;
	id<MTLTexture> t = [dev newTextureWithDescriptor:d];
	static unsigned char px[SIZE * SIZE * 4];
	for (int l = 0; l < LEVELS; l++) {
		const int side = SIZE >> l;
		for (int i = 0; i < side * side * 4; i++)
			px[i] = i % 4 == 3 ? 255 : colour(l, i % 4);
		for (int face = 0; face < (cube ? 6 : 1); face++)
			[t replaceRegion:MTLRegionMake2D(0, 0, side, side) mipmapLevel:l slice:face withBytes:px bytesPerRow:side * 4 bytesPerImage:side * side * 4];
	}
	return t;
}

int main(int argc, char **argv)
{
	@autoreleasepool {
		const char *driver = getenv("RDNA4_TEST_DRIVER");
		if (driver && !dlopen(driver, RTLD_NOW | RTLD_LOCAL)) { printf("load: %s\n", dlerror()); return 2; }
		id<MTLDevice> dev = nil;
		if (driver) {   // the loaded executable's own device
			io_service_t service = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("RDNA4Accelerator"));
			dev = ((id (*)(id, SEL, io_service_t))objc_msgSend)([NSClassFromString(@"RDNA4MTLDevice") alloc],
			                                                    NSSelectorFromString(@"initNativeWithAcceleratorPort:"), service);
			IOObjectRelease(service);
		} else
			dev = MTLCreateSystemDefaultDevice();
		if (!dev) { printf("no device\n"); return 2; }
		NSError *e = nil;
		MTLCompileOptions *options = [MTLCompileOptions new];
		options.languageVersion = MTLLanguageVersion3_0;
		id<MTLLibrary> lib = [dev newLibraryWithSource:source options:options error:&e];
		if (!lib) { printf("compile: %s\n", e.localizedDescription.UTF8String); return 2; }
		NSString *const names[4][2] = { { @"vsLod", @"fsPass" }, { @"vsPlain", @"fsLod" }, { @"vsBound", @"fsPass" }, { @"vsPlain", @"fsBound" } };
		id<MTLRenderPipelineState> pipeline[4];
		for (int k = 0; k < 4; k++) {
			MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
			d.vertexFunction = [lib newFunctionWithName:names[k][0]];
			d.fragmentFunction = [lib newFunctionWithName:names[k][1]];
			d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
			pipeline[k] = [dev newRenderPipelineStateWithDescriptor:d error:&e];
			if (!pipeline[k]) { printf("pipeline %d: %s\n", k, e.localizedDescription.UTF8String); return 2; }
		}
		MTLSamplerDescriptor *sd = [MTLSamplerDescriptor new];
		sd.mipFilter = MTLSamplerMipFilterLinear;
		sd.supportArgumentBuffers = YES;
		id<MTLSamplerState> linear = [dev newSamplerStateWithDescriptor:sd];
		sd.mipFilter = MTLSamplerMipFilterNearest;   // (integers are not blended)
		id<MTLSamplerState> nearest = [dev newSamplerStateWithDescriptor:sd];

		// The same four textures at the pool's first slots and at some past SPARE others'
		NSMutableArray<id<MTLTexture>> *all = [NSMutableArray array];
		id<MTLBuffer> args = [dev newBufferWithLength:4 * 256 options:MTLResourceStorageModeShared];
		for (int far = 0; far < 2; far++) {
			id<MTLTexture> t[4] = { texture(dev, MTLPixelFormatRGBA8Unorm, NO), nil, texture(dev, MTLPixelFormatRGBA8Uint, NO),
			                        texture(dev, MTLPixelFormatRGBA8Unorm, YES) };
			MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Sint width:SIZE height:SIZE mipmapped:YES];
			d.storageMode = MTLStorageModeManaged;
			t[1] = [dev newTextureWithDescriptor:d];
			static int wide[SIZE * SIZE * 4];
			for (int l = 0; l < LEVELS; l++) {
				const int side = SIZE >> l;
				for (int i = 0; i < side * side * 4; i++)
					wide[i] = i % 4 == 3 ? 255 : colour(l, i % 4);
				[t[1] replaceRegion:MTLRegionMake2D(0, 0, side, side) mipmapLevel:l withBytes:wide bytesPerRow:side * 16];
			}
			for (int s = 0; s < 2; s++) {
				struct Textures *a = (struct Textures *)((char *)args.contents + 256 * (2 * far + s));
				*a = (struct Textures){ t[0].gpuResourceID._impl, t[1].gpuResourceID._impl, t[2].gpuResourceID._impl, t[3].gpuResourceID._impl,
				                        (s ? nearest : linear).gpuResourceID._impl };
			}
			for (int k = 0; k < 4; k++)
				[all addObject:t[k]];
			for (int k = 0; !far && k < SPARE; k++) {
				MTLTextureDescriptor *one = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:1 height:1 mipmapped:NO];
				id<MTLTexture> spare = [dev newTextureWithDescriptor:one];
				(void)spare.gpuResourceID;
				[all addObject:spare];
			}
		}

		MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:16 height:16 mipmapped:NO];
		td.usage = MTLTextureUsageRenderTarget;
		td.storageMode = MTLStorageModePrivate;
		id<MTLTexture> target = [dev newTextureWithDescriptor:td];
		id<MTLBuffer> back = [dev newBufferWithLength:16 * 256 options:MTLResourceStorageModeShared];
		id<MTLCommandQueue> q = [dev newCommandQueue];
		int wrong = 0, ran = 0;
		for (int n = 0; n < 2 * 2 * KINDS; n++) {   // a case: a kind, in the vertex (0) or the fragment function, of near or far handles
			const int kind = n % KINDS, stage = n / KINDS % 2, far = n / KINDS / 2;
			BOOL chosen = argc < 2;
			for (int a = 1; a < argc; a++)
				chosen |= atoi(argv[a]) == n;
			if (!chosen)
				continue;
			int bad = 0;
			for (int l = 0; l < LODS; l++, ran++) {
				const BOOL whole = kind == 1 || kind == 2;
				id<MTLCommandBuffer> cb = [q commandBuffer];
				MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
				pass.colorAttachments[0].texture = target;
				pass.colorAttachments[0].loadAction = MTLLoadActionClear;
				pass.colorAttachments[0].storeAction = MTLStoreActionStore;
				id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:pass];
				[enc setRenderPipelineState:pipeline[2 * (kind == 5) + stage]];
				for (id<MTLTexture> t in all)
					[enc useResource:t usage:MTLResourceUsageRead stages:MTLRenderStageVertex | MTLRenderStageFragment];
				const float lod = lods[l];
				[enc setVertexBuffer:args offset:256 * (2 * far + whole) atIndex:0];
				[enc setVertexBytes:&lod length:sizeof lod atIndex:1];
				[enc setVertexBytes:&kind length:sizeof kind atIndex:2];
				[enc setVertexTexture:all[0] atIndex:0];
				[enc setFragmentBuffer:args offset:256 * (2 * far + whole) atIndex:0];
				[enc setFragmentBytes:&lod length:sizeof lod atIndex:1];
				[enc setFragmentBytes:&kind length:sizeof kind atIndex:2];
				[enc setFragmentTexture:all[0] atIndex:0];
				[enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
				[enc endEncoding];
				id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
				[blit copyFromTexture:target sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(16, 16, 1)
				             toBuffer:back destinationOffset:0 destinationBytesPerRow:256 destinationBytesPerImage:16 * 256];
				[blit endEncoding];
				[cb commit];
				[cb waitUntilCompleted];
				if (cb.error) { printf("case %d LOD %.2f: %s\n", n, lod, cb.error.localizedDescription.UTF8String); return 1; }
				const float clamped = fminf(whole ? floorf(lod + 0.5f) : lod, LEVELS - 1);
				const int low = (int)clamped, high = low + 1 < LEVELS ? low + 1 : low;
				const int counts[3] = { LEVELS, LEVELS, SIZE / 2 };
				const unsigned char *px = (const unsigned char *)back.contents + 8 * 256 + 4 * 8;
				int want[3];
				for (int c = 0; c < 3; c++)
					want[c] = kind == 4 ? counts[c] : (int)lroundf(colour(low, c) + (colour(high, c) - colour(low, c)) * (clamped - low));
				if (abs(px[0] - want[0]) > 1 || abs(px[1] - want[1]) > 1 || abs(px[2] - want[2]) > 1) {
					bad++;
					printf("  LOD %.2f: %d,%d,%d wanted %d,%d,%d\n", lod, px[0], px[1], px[2], want[0], want[1], want[2]);
				}
			}
			printf("%s case %d: %s, %s function, %s handles\n", bad ? "FAIL" : "ok  ", n, kinds[kind], stage ? "fragment" : "vertex", far ? "far" : "first");
			wrong += bad;
		}
		printf("argument-buffer-lod-probe: %s, %d of %d draws wrong\n", wrong ? "FAILED" : "PASS", wrong, ran);
		return wrong ? 1 : 0;
	}
}
