// Explicit LODs of textures from argument buffers (gpuResourceID) and of bound ones, in vertex and fragment functions: 2D and cube,
// float, int and uint texels, managed and private, and get_num_mip_levels. Each level has a colour of its own.
//
// Without arguments the bound textures' cases, 80-119. The others need a driver that knows a texture from an argument buffer: 0-79 (such
// textures) and 120-159 (bound or not, picked when the shader runs). One that takes the level's T# from before the texture's slot samples
// through whatever is there, and the card can hang.
//
//   clang -fobjc-arc test/argument-lod-probe.m -framework Metal -framework Foundation -o /tmp/argument-lod-probe
//   /tmp/argument-lod-probe [first [last]]
#import <Metal/Metal.h>
#include <math.h>
#include <unistd.h>

enum { LEVELS = 6, SIDE = 32, KINDS = 5 };   // 2D float, int, uint; cube float; 2D float at a run-time offset

static NSString *const source = @R"(
#include <metal_stdlib>
using namespace metal;
constexpr sampler smooth(filter::nearest, mip_filter::linear), whole(filter::nearest, mip_filter::nearest);
struct Args { texture2d<float> f; texture2d<int> i; texture2d<uint> u; texturecube<float> c; };
struct Ask { int kind; float lod; int2 offset; int bound; };
struct V { float4 p [[position]]; float4 c [[flat]]; };
static float4 take(texture2d<float> f, texture2d<int> i, texture2d<uint> u, texturecube<float> c, constant Ask &a) {
	float4 r = 0;
	switch (a.kind) {
	case 0: r = f.sample(smooth, float2(0.4), level(a.lod)); r.a = f.get_num_mip_levels(); break;
	case 1: r = float4(i.sample(whole, float2(0.4), level(a.lod))); r.a = i.get_num_mip_levels(); break;
	case 2: r = float4(u.sample(whole, float2(0.4), level(a.lod))); r.a = u.get_num_mip_levels(); break;
	case 3: r = c.sample(smooth, float3(0.1, 0.2, 1), level(a.lod)); r.a = c.get_num_mip_levels(); break;
	case 4: r = f.sample(smooth, float2(0.4) + float2(a.offset) / 64, level(a.lod)); r.a = f.get_num_mip_levels(); break;
	}
	return r;
}
static V corner(uint id) { V v; v.p = float4(id == 1 ? 3 : -1, id == 2 ? 3 : -1, 0, 1); v.c = 0; return v; }
vertex V vPlain(uint id [[vertex_id]]) { return corner(id); }
vertex V vArgs(uint id [[vertex_id]], constant Args &t [[buffer(0)]], constant Ask &a [[buffer(1)]]) { V v = corner(id); v.c = take(t.f, t.i, t.u, t.c, a); return v; }
vertex V vBound(uint id [[vertex_id]], texture2d<float> f [[texture(0)]], texture2d<int> i [[texture(1)]], texture2d<uint> u [[texture(2)]],
                texturecube<float> c [[texture(3)]], constant Ask &a [[buffer(1)]]) { V v = corner(id); v.c = take(f, i, u, c, a); return v; }
fragment float4 fPass(V v [[stage_in]]) { return v.c; }
fragment float4 fArgs(V v [[stage_in]], constant Args &t [[buffer(0)]], constant Ask &a [[buffer(1)]]) { return take(t.f, t.i, t.u, t.c, a); }
fragment float4 fBound(V v [[stage_in]], texture2d<float> f [[texture(0)]], texture2d<int> i [[texture(1)]], texture2d<uint> u [[texture(2)]],
                       texturecube<float> c [[texture(3)]], constant Ask &a [[buffer(1)]]) { return take(f, i, u, c, a); }
vertex V vEither(uint id [[vertex_id]], constant Args &t [[buffer(0)]], texture2d<float> f [[texture(0)]], texture2d<int> i [[texture(1)]],
                 texture2d<uint> u [[texture(2)]], texturecube<float> c [[texture(3)]], constant Ask &a [[buffer(1)]]) {
	V v = corner(id); v.c = take(a.bound ? f : t.f, a.bound ? i : t.i, a.bound ? u : t.u, a.bound ? c : t.c, a); return v; }
fragment float4 fEither(V v [[stage_in]], constant Args &t [[buffer(0)]], texture2d<float> f [[texture(0)]], texture2d<int> i [[texture(1)]],
                        texture2d<uint> u [[texture(2)]], texturecube<float> c [[texture(3)]], constant Ask &a [[buffer(1)]]) {
	return take(a.bound ? f : t.f, a.bound ? i : t.i, a.bound ? u : t.u, a.bound ? c : t.c, a); }
)";

static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;

// A level's texel: floats in 0-1, small ints on both sides of 0, small uints
static void texel(int kind, int l, double *v) {
	if (kind == 1)
		v[0] = -3 - l, v[1] = 1 + l, v[2] = 100000 * (l + 1);
	else if (kind == 2)
		v[0] = 1 + l, v[1] = 7 * l, v[2] = 4000000 + l;
	else
		v[0] = (20 + 30 * l) / 255.0, v[1] = (200 - 25 * l) / 255.0, v[2] = 1;
}

static id<MTLTexture> make(int kind, bool cube, bool vram) {
	const MTLPixelFormat format = kind == 1 ? MTLPixelFormatRGBA32Sint : kind == 2 ? MTLPixelFormatRGBA32Uint : MTLPixelFormatRGBA8Unorm;
	MTLTextureDescriptor *d = cube ? [MTLTextureDescriptor textureCubeDescriptorWithPixelFormat:format size:SIDE mipmapped:YES]
	                               : [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:SIDE height:SIDE mipmapped:YES];
	d.mipmapLevelCount = LEVELS, d.storageMode = MTLStorageModeManaged, d.usage = MTLTextureUsageShaderRead;
	id<MTLTexture> t = [dev newTextureWithDescriptor:d];
	const int bytes = kind == 1 || kind == 2 ? 16 : 4;
	for (int l = 0; l < LEVELS; l++) {
		const int side = SIDE >> l;
		double v[3];
		texel(kind, l, v);
		NSMutableData *px = [NSMutableData dataWithLength:(NSUInteger)side * side * bytes];
		for (int i = 0; i < side * side; i++)
			for (int c = 0; c < 3; c++)
				if (bytes == 16)
					((int32_t *)px.mutableBytes)[4 * i + c] = (int32_t)v[c];
				else
					((uint8_t *)px.mutableBytes)[4 * i + c] = (uint8_t)lround(v[c] * 255);
		for (int face = 0; face < (cube ? 6 : 1); face++)
			[t replaceRegion:MTLRegionMake2D(0, 0, side, side) mipmapLevel:l slice:face withBytes:px.bytes bytesPerRow:side * bytes bytesPerImage:px.length];
	}
	if (!vram)
		return t;
	d.storageMode = MTLStorageModePrivate;
	id<MTLTexture> p = [dev newTextureWithDescriptor:d];
	id<MTLCommandBuffer> cb = [queue commandBuffer];
	id<MTLBlitCommandEncoder> e = [cb blitCommandEncoder];
	[e copyFromTexture:t toTexture:p];
	[e endEncoding], [cb commit], [cb waitUntilCompleted];
	return cb.error ? nil : p;
}

int main(int argc, char **argv) {
	alarm(35);
	@autoreleasepool {
		dev = MTLCreateSystemDefaultDevice(), queue = [dev newCommandQueue];
		NSError *error = nil;
		id<MTLLibrary> lib = [dev newLibraryWithSource:source options:nil error:&error];
		if (!lib) { printf("compile: %s\n", error.localizedDescription.UTF8String); return 2; }
		id<MTLRenderPipelineState> pipelines[3][2];
		for (int bound = 0; bound < 3; bound++)
			for (int stage = 0; stage < 2; stage++) {
				MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
				d.vertexFunction = [lib newFunctionWithName:stage ? @"vPlain" : bound == 2 ? @"vEither" : bound ? @"vBound" : @"vArgs"];
				d.fragmentFunction = [lib newFunctionWithName:!stage ? @"fPass" : bound == 2 ? @"fEither" : bound ? @"fBound" : @"fArgs"];
				d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA32Float;
				if (!(pipelines[bound][stage] = [dev newRenderPipelineStateWithDescriptor:d error:&error])) {
					printf("pipeline %d %d: %s\n", bound, stage, error.localizedDescription.UTF8String);
					return 2;
				}
			}
		// Sets in managed and private memory, each with its slots among the first and past 416 others (where the wrong T# was another texture's)
		id<MTLTexture> sets[4][4];
		NSMutableArray *others = [NSMutableArray array];
		for (int s = 0; s < 4; s++) {
			for (int t = 0; t < 4; t++)
				if (!(sets[s][t] = make(t, t == 3, s & 1)) || !sets[s][t].gpuResourceID._impl) { printf("no texture\n"); return 2; }
			if (s != 1)
				continue;
			MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:4 height:4 mipmapped:NO];
			for (int i = 0; i < 480; i++) {
				id<MTLTexture> o = [dev newTextureWithDescriptor:d];
				if (!o.gpuResourceID._impl) { printf("no handle\n"); return 2; }
				[others addObject:o];
			}
		}
		MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float width:8 height:8 mipmapped:NO];
		td.usage = MTLTextureUsageRenderTarget, td.storageMode = MTLStorageModePrivate;
		id<MTLTexture> target = [dev newTextureWithDescriptor:td];
		id<MTLBuffer> back = [dev newBufferWithLength:8 * 128 options:MTLResourceStorageModeShared];
		static const float lods[] = { 0, 1, 2.5, 4, 9 };
		const int first = argc > 1 ? atoi(argv[1]) : 80, last = argc > 2 ? atoi(argv[2]) : argc > 1 ? first : 119;
		int ran = 0, wrong = 0;
		// 0-79: four sets, two stages, two groups of kinds, five LODs; 80-119: bound, sets 0 and 1; 120-159: either, the argument buffer's (set 0), then the bound one (set 1)
		for (int n = first; n <= last && n < 160; n++) {
			const bool either = n >= 120, bound = n >= 80 && !either;
			const int at = either ? n - 120 : bound ? n - 80 : n, set = at / 20, stage = at / 10 % 2, l = at % 5;
			bool bad = false;
			char what[300] = "";
			for (int kind = at / 5 % 2 ? 3 : 0; kind < (at / 5 % 2 ? KINDS : 3); kind++) {
				@autoreleasepool {
					id<MTLBuffer> args = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
					for (int t = 0; t < 4; t++)
						((MTLResourceID *)args.contents)[t] = sets[set][t].gpuResourceID;
					struct { int kind; float lod; int offset[2], bound, pad; } ask = { kind, lods[l], { 1, -1 }, set, 0 };
					MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
					pass.colorAttachments[0].texture = target, pass.colorAttachments[0].loadAction = MTLLoadActionClear;
					pass.colorAttachments[0].storeAction = MTLStoreActionStore;
					id<MTLCommandBuffer> cb = [queue commandBuffer];
					id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:pass];
					[e setRenderPipelineState:pipelines[either ? 2 : bound][stage]];
					[e setVertexBytes:&ask length:sizeof ask atIndex:1], [e setFragmentBytes:&ask length:sizeof ask atIndex:1];
					if (bound || either)
						for (int t = 0; t < 4; t++)
							[e setVertexTexture:sets[set][t] atIndex:t], [e setFragmentTexture:sets[set][t] atIndex:t];
					if (!bound) {
						[e setVertexBuffer:args offset:0 atIndex:0], [e setFragmentBuffer:args offset:0 atIndex:0];
						[e useResources:sets[set] count:4 usage:MTLResourceUsageRead stages:MTLRenderStageVertex | MTLRenderStageFragment];
					}
					[e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
					[e endEncoding];
					id<MTLBlitCommandEncoder> copy = [cb blitCommandEncoder];
					[copy copyFromTexture:target sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(8, 8, 1)
					             toBuffer:back destinationOffset:0 destinationBytesPerRow:128 destinationBytesPerImage:1024];
					[copy endEncoding], [cb commit], [cb waitUntilCompleted];
					if (cb.error) { printf("case %d: %s\n", n, cb.error.localizedDescription.UTF8String); printf("stopped\n"); return 1; }
					const double lod = fmin(lods[l], LEVELS - 1);
					double a[3], b[3];
					const bool whole = kind == 1 || kind == 2;
					texel(kind, whole ? (int)floor(lod + 0.5) : (int)lod, a), texel(kind, whole ? (int)floor(lod + 0.5) : (int)fmin(ceil(lod), LEVELS - 1), b);
					const float *px = (const float *)back.contents;
					bool ok = px[3] == LEVELS;
					for (int c = 0; c < 3; c++)   // (2.5: a nearest mip filter may take either level)
						ok &= whole && lods[l] == 2.5 ? true : fabs(px[c] - (a[c] + b[c]) / 2) <= (whole ? 0 : 0.006);
					if (whole && lods[l] == 2.5) {
						double x[3], y[3];
						texel(kind, 2, x), texel(kind, 3, y);
						ok &= (px[0] == x[0] && px[1] == x[1] && px[2] == x[2]) || (px[0] == y[0] && px[1] == y[1] && px[2] == y[2]);
					}
					if (!ok)
						bad = true, snprintf(what + strlen(what), sizeof what - strlen(what), " kind %d: %g %g %g (%g levels), not %g %g %g;", kind, px[0], px[1],
						                     px[2], px[3], (a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2);
				}
			}
			ran++, wrong += bad;
			printf("%s %3d %s, %s, set %d, LOD %g%s\n", bad ? "FAIL" : "ok  ", n, either ? "either" : bound ? "bound" : "argument buffer", stage ? "fragment" : "vertex", set, lods[l], what);
		}
		printf("%d of %d cases wrong\n", wrong, ran);
		return wrong ? 1 : 0;
	}
}
