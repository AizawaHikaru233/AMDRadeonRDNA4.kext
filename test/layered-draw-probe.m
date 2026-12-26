// layered-draw-probe: draws whose vertex function picks the layer ([[render_target_array_index]]), the viewport ([[viewport_array_index]]) or
// both. Rectangles at random places, layers, viewports and depths go into 2D arrays, cubes, cube arrays and 3D textures of several formats
// and sizes, a slice or level other than the first, with depth, stencil, blending and scissors, in one draw or many, with plain draws
// between them. Every pixel of every slice, those the pass does not have too, is compared with a small rasteriser on the CPU.
//
//   clang -O2 -arch x86_64 -mmacosx-version-min=13.0 -fobjc-arc -framework Metal -framework Foundation test/layered-draw-probe.m -o layered-draw-probe
//   ./layered-draw-probe [first [last]]   (RDNA4_LAYERDRAWS=0: a draw for each layer and viewport)
//
// Exit 1 when a case is wrong. No case reads or writes outside of its buffers and textures.
#import <Metal/Metal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static NSString *const kSource = @R"(
#include <metal_stdlib>
using namespace metal;
struct R { float4 rect, colour; float2 size; float z; uint layer, viewport, pad[3]; };   // rect in pixels of its viewport, which is size
struct F { float4 colour [[flat]]; };
struct P { float4 position [[position]]; float4 colour [[flat]]; };
struct L { float4 position [[position]]; float4 colour [[flat]]; uint layer [[render_target_array_index]]; };
struct V { float4 position [[position]]; float4 colour [[flat]]; uint viewport [[viewport_array_index]]; };
struct B { float4 position [[position]]; float4 colour [[flat]]; uint layer [[render_target_array_index]]; uint viewport [[viewport_array_index]]; };
struct S { float4 position [[position]]; float4 colour [[flat]]; ushort layer [[render_target_array_index]]; float size [[point_size]]; };
struct C { float4 position [[position]]; float4 colour [[flat]]; uint layer [[render_target_array_index]]; float clip [[clip_distance]] [1]; };
static float4 place(constant R &r, uint v) {   // two triangles
	const uint corner = v < 3 ? v : 6 - v;     // 0 1 2, 3 2 1
	const float2 p = float2(corner & 1 ? r.rect.z : r.rect.x, corner & 2 ? r.rect.w : r.rect.y) / r.size * 2 - 1;
	return float4(p.x, -p.y, r.z, 1);
}
vertex P plain(uint v [[vertex_id]], uint i [[instance_id]], constant R *r [[buffer(0)]]) { return { place(r[i], v), r[i].colour }; }
vertex L layers(uint v [[vertex_id]], uint i [[instance_id]], constant R *r [[buffer(0)]]) { return { place(r[i], v), r[i].colour, r[i].layer }; }
vertex V viewports(uint v [[vertex_id]], uint i [[instance_id]], constant R *r [[buffer(0)]]) { return { place(r[i], v), r[i].colour, r[i].viewport }; }
vertex B both(uint v [[vertex_id]], uint i [[instance_id]], constant R *r [[buffer(0)]]) { return { place(r[i], v), r[i].colour, r[i].layer, r[i].viewport }; }
// a point of 4 x 4 pixels, its corner the rectangle's
vertex S points(uint i [[instance_id]], constant R *r [[buffer(0)]]) {
	const float2 p = (r[i].rect.xy + 2) / r[i].size * 2 - 1;
	return { float4(p.x, -p.y, r[i].z, 1), r[i].colour, ushort(r[i].layer), 4 };
}
// only what is left of the middle of the target
vertex C clipped(uint v [[vertex_id]], uint i [[instance_id]], constant R *r [[buffer(0)]]) {
	const float4 p = place(r[i], v);
	return { p, r[i].colour, r[i].layer, { -p.x } };
}
fragment float4 paint(F in [[stage_in]]) { return in.colour; }
struct Two { float4 a [[color(0)]], b [[color(1)]]; };
fragment Two paint2(F in [[stage_in]]) { return { in.colour, in.colour.wzyx }; }
fragment float4 count(F in [[stage_in]], device atomic_uint *n [[buffer(0)]]) { atomic_fetch_add_explicit(n, 1, memory_order_relaxed); return in.colour; }
fragment float4 fetch(F in [[stage_in]], float4 was [[color(0)]]) { return in.colour + was * 0.5; }
kernel void sums(texture2d_array<float> t [[texture(0)]], device float4 *o [[buffer(0)]], uint s [[thread_position_in_grid]]) {   // of every slice
	float4 sum = 0;
	for (uint y = 0; y < t.get_height(); y++)
		for (uint x = 0; x < t.get_width(); x++)
			sum += t.read(uint2(x, y), s);
	o[s] = sum;
}
)";

typedef struct { float rect[4], colour[4], size[2], z; uint32_t layer, viewport, pad[3]; } R;
_Static_assert(sizeof(R) == 64, "as the shader's");

static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static id<MTLLibrary> lib;
static NSString *problem;   // of the case under way
static NSString *skipped;

static uint32_t seed;
static uint32_t rnd(uint32_t n) { seed = seed * 1664525u + 1013904223u; return (seed >> 8) % n; }

static void bad(NSString *what)
{
	if (!problem)
		problem = what;
}

static void finish(id<MTLCommandBuffer> cb)
{
	dispatch_semaphore_t done = dispatch_semaphore_create(0);
	[cb addCompletedHandler:^(id<MTLCommandBuffer> b) { dispatch_semaphore_signal(done); }];
	[cb commit];
	if (dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 8 * NSEC_PER_SEC))) {
		printf("a command buffer is not done in 8 s: stopped\n");
		_exit(1);
	}
	if (cb.status != MTLCommandBufferStatusCompleted)
		bad([NSString stringWithFormat:@"command buffer: %@", cb.error.localizedDescription]);
}

enum { Plain, Layers, Viewports, Both, Points, Clipped };   // the vertex function
static NSString *const kVertex[] = { @"plain", @"layers", @"viewports", @"both", @"points", @"clipped" };
enum { Instanced, Many, Indexed, Indirect, BaseInstance, Bundle };   // how the rectangles are drawn
enum { Blend = 1, Load = 2, Stencil = 4, Mixed = 8, Overlap = 16, OutOfRange = 32, TwoTargets = 64, CountPixels = 128, Fetch = 256, Visible = 512, NotLayered = 1024,
       Ranges = 2048, Empty = 4096, DepthOnly = 8192, Passes = 16384, Managed = 32768 };
typedef struct {
	const char *name;
	MTLTextureType type;
	MTLPixelFormat format, depth;
	int w, h, slices, levels, level, first, layers;   // slices: a 3D texture's planes; first: the pass's slice; layers: its renderTargetArrayLength
	int function, how, rects, views, flags;
} Case;

#define A2 MTLTextureType2DArray
#define CU MTLTextureTypeCube
#define CA MTLTextureTypeCubeArray
#define T3 MTLTextureType3D
#define U8 MTLPixelFormatRGBA8Unorm
#define F4 MTLPixelFormatRGBA32Float
#define Z MTLPixelFormatDepth32Float
#define ZS MTLPixelFormatDepth32Float_Stencil8
static const Case kCases[] = {
	{ "one viewport of four, no layers", A2, U8, 0, 256, 256, 1, 1, 0, 0, 0, Viewports, Instanced, 8, 4 },
	{ "two layers, rows of 1024 bytes", A2, U8, 0, 256, 64, 4, 1, 0, 0, 2, Layers, Instanced, 8 },
	{ "a 2D array of 4", A2, U8, 0, 64, 64, 4, 1, 0, 0, 4, Layers, Instanced, 80 },
	{ "a cube", CU, U8, 0, 256, 256, 6, 1, 0, 0, 6, Layers, Instanced, 100 },
	{ "a cube of 8 x 8", CU, U8, 0, 8, 8, 6, 1, 0, 0, 6, Layers, Instanced, 40 },
	{ "rows of 300 bytes", A2, U8, 0, 75, 37, 5, 1, 0, 0, 5, Layers, Instanced, 60 },
	{ "a cube array of 2", CA, U8, 0, 32, 32, 12, 1, 0, 0, 12, Layers, Instanced, 100 },
	{ "slices 2 to 4 of 7", A2, U8, 0, 100, 50, 7, 1, 0, 2, 3, Layers, Instanced, 60 },
	{ "the second cube of an array", CA, U8, 0, 48, 48, 12, 1, 0, 6, 6, Layers, Instanced, 60 },
	{ "level 2 of an array", A2, U8, 0, 200, 120, 4, 5, 2, 0, 4, Layers, Instanced, 60 },
	{ "level 0 of an array with levels", A2, U8, 0, 90, 33, 4, 4, 0, 1, 3, Layers, Instanced, 60 },
	{ "level 1 of a cube, sides odd", CU, U8, 0, 77, 77, 6, 7, 1, 0, 6, Layers, Instanced, 60 },
	{ "a 3D texture's planes", T3, U8, 0, 40, 30, 9, 1, 0, 0, 9, Layers, Instanced, 80 },
	{ "planes 1 to 3 of a 3D texture's level 1", T3, U8, 0, 80, 60, 10, 3, 1, 1, 3, Layers, Instanced, 60 },
	{ "300 layers", A2, U8, 0, 16, 16, 300, 1, 0, 0, 300, Layers, Instanced, 900 },
	{ "R8Unorm", A2, MTLPixelFormatR8Unorm, 0, 130, 40, 4, 1, 0, 0, 4, Layers, Instanced, 60 },
	{ "RG8Unorm", CU, MTLPixelFormatRG8Unorm, 0, 70, 70, 6, 3, 1, 0, 6, Layers, Instanced, 60 },
	{ "RGBA16Float", CU, MTLPixelFormatRGBA16Float, 0, 64, 64, 6, 1, 0, 0, 6, Layers, Instanced, 60 },
	{ "RGBA32Float", A2, F4, 0, 37, 41, 5, 1, 0, 0, 5, Layers, Instanced, 60 },
	{ "a managed array", A2, U8, 0, 64, 64, 4, 1, 0, 0, 4, Layers, Instanced, 60, 0, Managed },
	{ "loaded, not cleared", CU, U8, 0, 64, 64, 6, 1, 0, 0, 6, Layers, Instanced, 30, 0, Load },
	{ "blended in their order", A2, F4, 0, 64, 64, 4, 1, 0, 0, 4, Layers, Instanced, 40, 0, Blend | Load },
	{ "depth", A2, U8, Z, 128, 128, 4, 1, 0, 0, 4, Layers, Instanced, 120 },
	{ "a cube and its depth", CU, U8, Z, 100, 100, 6, 1, 0, 0, 6, Layers, Instanced, 120 },
	{ "depth of several blocks, slices 1 to 3", A2, U8, Z, 300, 200, 5, 1, 0, 1, 3, Layers, Instanced, 120 },
	{ "depth, level 1", A2, U8, Z, 300, 200, 4, 4, 1, 0, 4, Layers, Instanced, 100 },
	{ "depth and stencil", A2, U8, ZS, 150, 90, 4, 1, 0, 0, 4, Layers, Instanced, 80, 0, Stencil },
	{ "depth and stencil of a cube, slices 2 to 4", CU, U8, ZS, 140, 140, 6, 1, 0, 2, 3, Layers, Instanced, 80, 0, Stencil },
	{ "depth only, 4 cascades", A2, 0, Z, 512, 512, 4, 1, 0, 0, 4, Layers, Instanced, 60, 0, DepthOnly },
	{ "a layer that is not there", A2, U8, Z, 64, 64, 4, 1, 0, 0, 3, Layers, Instanced, 80, 0, OutOfRange },
	{ "4 viewports, a scissor each", A2, U8, 0, 128, 128, 1, 1, 0, 0, 0, Viewports, Instanced, 80, 4 },
	{ "16 viewports", A2, U8, 0, 256, 256, 1, 1, 0, 0, 0, Viewports, Instanced, 120, 16 },
	{ "viewports with depth ranges", A2, U8, Z, 128, 128, 1, 1, 0, 0, 0, Viewports, Instanced, 120, 4, Ranges },
	{ "a viewport that is not there, one with an empty scissor", A2, U8, 0, 128, 128, 1, 1, 0, 0, 0, Viewports, Instanced, 80, 4, OutOfRange | Empty },
	{ "viewports over each other, in the primitives' order", A2, U8, 0, 128, 128, 1, 1, 0, 0, 0, Viewports, Instanced, 80, 4, Overlap },
	{ "layers and viewports", A2, U8, Z, 128, 128, 4, 1, 0, 0, 4, Both, Instanced, 160, 4, Ranges },
	{ "a cube and 16 viewports, over each other", CU, U8, 0, 128, 128, 6, 1, 0, 0, 6, Both, Instanced, 160, 16, Overlap },
	{ "plain draws between them", A2, U8, Z, 128, 128, 4, 1, 0, 0, 4, Layers, Many, 60, 0, Mixed },
	{ "plain draws between them, viewports too", CU, U8, Z, 128, 128, 6, 1, 0, 0, 6, Both, Many, 60, 4, Mixed },
	{ "layered passes, passes of one slice, a kernel that reads", A2, U8, Z, 64, 64, 4, 1, 0, 0, 4, Layers, Many, 24, 0, Passes | Load },
	{ "a draw each", CU, U8, 0, 64, 64, 6, 1, 0, 0, 6, Layers, Many, 60 },
	{ "indexed", CU, U8, Z, 64, 64, 6, 1, 0, 0, 6, Layers, Indexed, 60 },
	{ "indirect", CU, U8, 0, 64, 64, 6, 1, 0, 0, 6, Layers, Indirect, 60 },
	{ "a base instance", CU, U8, 0, 64, 64, 6, 1, 0, 0, 6, Layers, BaseInstance, 60 },
	{ "an indirect command buffer", CU, U8, 0, 64, 64, 6, 1, 0, 0, 6, Layers, Bundle, 30 },
	{ "points with a size", A2, U8, 0, 64, 64, 4, 1, 0, 0, 4, Points, Instanced, 60 },
	{ "a clip distance", A2, U8, 0, 64, 64, 4, 1, 0, 0, 4, Clipped, Instanced, 60 },
	{ "two targets", A2, U8, Z, 64, 64, 4, 1, 0, 0, 4, Layers, Instanced, 60, 0, TwoTargets },
	{ "a fragment function that writes a buffer", A2, U8, 0, 64, 64, 4, 1, 0, 0, 4, Layers, Instanced, 40, 0, CountPixels },
	{ "a fragment function that reads its target", A2, F4, 0, 64, 64, 4, 1, 0, 0, 4, Layers, Many, 20, 0, Fetch | Load },
	{ "samples counted", CU, U8, Z, 64, 64, 6, 1, 0, 0, 6, Layers, Instanced, 60, 0, Visible },
	{ "samples counted, viewports too", A2, U8, Z, 128, 128, 4, 1, 0, 0, 4, Both, Instanced, 60, 4, Visible },
	{ "a pass that is not layered", A2, U8, 0, 64, 64, 4, 1, 0, 1, 0, Layers, Instanced, 40, 0, NotLayered },
};
enum { kCaseCount = sizeof kCases / sizeof kCases[0] };

static int bytesOf(MTLPixelFormat f)
{
	return f == MTLPixelFormatR8Unorm || f == MTLPixelFormatStencil8 ? 1 : f == MTLPixelFormatRG8Unorm ? 2 : f == MTLPixelFormatRGBA16Float ? 8 : f == F4 ? 16 : 4;
}
static BOOL isFloat(MTLPixelFormat f) { return f == F4 || f == MTLPixelFormatRGBA16Float; }

static void pack(MTLPixelFormat f, const float c[4], uint8_t *to)
{
	const int bytes = bytesOf(f);
	for (int k = 0; k < 4; k++) {
		if (f == F4) {
			memcpy(to + 4 * k, &c[k], 4);
		} else if (f == MTLPixelFormatRGBA16Float) {
			const _Float16 h = (_Float16)c[k];
			memcpy(to + 2 * k, &h, 2);
		} else if (k < bytes) {
			to[k] = (uint8_t)(c[k] * 255 + 0.5f);
		}
	}
}

// What the pass's slices hold on the CPU's side: colours, depths, stencils
typedef struct { float colour[4], second[4], depth; int stencil; } Pixel;

static id<MTLRenderPipelineState> pipeline(const Case *c, int function, BOOL second)
{
	MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
	d.vertexFunction = [lib newFunctionWithName:kVertex[function]];
	if (!(c->flags & DepthOnly))
		d.fragmentFunction = [lib newFunctionWithName:c->flags & CountPixels ? @"count" : c->flags & Fetch ? @"fetch" : second ? @"paint2" : @"paint"];
	d.inputPrimitiveTopology = function == Points ? MTLPrimitiveTopologyClassPoint : MTLPrimitiveTopologyClassTriangle;
	d.colorAttachments[0].pixelFormat = c->flags & DepthOnly ? MTLPixelFormatInvalid : c->format;
	if (second)
		d.colorAttachments[1].pixelFormat = c->format;
	if (c->flags & Blend) {   // colour + what is there / 2: tells the order
		d.colorAttachments[0].blendingEnabled = YES;
		d.colorAttachments[0].sourceRGBBlendFactor = d.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorOne;
		d.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorBlendColor, d.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorBlendAlpha;
	}
	d.depthAttachmentPixelFormat = c->depth;
	d.stencilAttachmentPixelFormat = c->depth == ZS ? ZS : MTLPixelFormatInvalid;
	d.supportIndirectCommandBuffers = c->how == Bundle;
	NSError *error = nil;
	id<MTLRenderPipelineState> p = [dev newRenderPipelineStateWithDescriptor:d error:&error];
	if (!p)
		bad([NSString stringWithFormat:@"pipeline: %@", error.localizedDescription]);
	return p;
}

static id<MTLTexture> texture(const Case *c, MTLPixelFormat format)
{
	MTLTextureDescriptor *d = [MTLTextureDescriptor new];
	d.textureType = c->type, d.pixelFormat = format, d.width = c->w, d.height = c->h, d.mipmapLevelCount = c->levels;
	if (c->type == T3)
		d.depth = c->slices;
	else
		d.arrayLength = c->type == CU ? 1 : c->type == CA ? c->slices / 6 : c->slices;
	d.storageMode = c->flags & Managed && format == c->format ? MTLStorageModeManaged : MTLStorageModePrivate;
	d.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
	return [dev newTextureWithDescriptor:d];
}

// Every slice of a level to or from a buffer, rows of `row` bytes
static void slices(id<MTLCommandBuffer> cb, const Case *c, id<MTLTexture> t, id<MTLBuffer> b, int level, NSUInteger row, BOOL up, MTLBlitOption option)
{
	const NSUInteger w = MAX(c->w >> level, 1), h = MAX(c->h >> level, 1);
	const int n = c->type == T3 ? MAX(c->slices >> level, 1) : c->slices;
	id<MTLBlitCommandEncoder> e = [cb blitCommandEncoder];
	for (int s = 0; s < n; s++) {
		const MTLOrigin at = MTLOriginMake(0, 0, c->type == T3 ? s : 0);
		const NSUInteger slice = c->type == T3 ? 0 : s;
		if (up)
			[e copyFromBuffer:b sourceOffset:s * row * h sourceBytesPerRow:row sourceBytesPerImage:row * h sourceSize:MTLSizeMake(w, h, 1)
			        toTexture:t destinationSlice:slice destinationLevel:level destinationOrigin:at];
		else
			[e copyFromTexture:t sourceSlice:slice sourceLevel:level sourceOrigin:at sourceSize:MTLSizeMake(w, h, 1)
			          toBuffer:b destinationOffset:s * row * h destinationBytesPerRow:row destinationBytesPerImage:row * h options:option];
	}
	[e endEncoding];
}

static void run(const Case *c)
{
	const int w = MAX(c->w >> c->level, 1), h = MAX(c->h >> c->level, 1);
	const int all = c->type == T3 ? MAX(c->slices >> c->level, 1) : c->slices, layers = MAX(c->layers, 1), bpp = bytesOf(c->format);
	const BOOL second = (c->flags & TwoTargets) != 0, colour = !(c->flags & DepthOnly);
	const float unit = isFloat(c->format) ? 1 / 256.f : 1 / 255.f;
	id<MTLTexture> t = colour ? texture(c, c->format) : nil, t2 = second ? texture(c, c->format) : nil, z = c->depth ? texture(c, c->depth) : nil;
	if ((colour && !t) || (second && !t2) || (c->depth && !z)) {
		skipped = @"no such texture";
		return;
	}
	// Every slice of every level a colour of its own
	const NSUInteger row = (w * bpp + 255) & ~255, whole = (c->w * bpp + 255) & ~255;
	id<MTLBuffer> fill = [dev newBufferWithLength:whole * c->h * c->slices options:MTLResourceStorageModeShared];
	id<MTLCommandBuffer> cb = [queue commandBuffer];
	for (int k = 0; k < c->slices * c->h * c->w; k++) {
		const int s = k / (c->h * c->w), y = k / c->w % c->h, x = k % c->w;
		const float v[4] = { (s % 97 + 10) * unit, 20 * unit, 30 * unit, 40 * unit };
		pack(c->format, v, (uint8_t *)fill.contents + s * whole * c->h + y * whole + x * bpp);
	}
	for (int l = 0; l < c->levels; l++) {
		if (t)
			slices(cb, c, t, fill, l, whole, YES, MTLBlitOptionNone);
		if (t2)
			slices(cb, c, t2, fill, l, whole, YES, MTLBlitOptionNone);
	}
	// (a slice of level l has its rows from slice s's h >> l rows on: the colours of a smaller level are of other slices, but known)
	Pixel *want = calloc((size_t)all * w * h, sizeof *want);
	for (int s = 0; s < all; s++)
		for (int k = 0; k < w * h; k++) {
			const int from = (int)((s * h + k / w) / c->h);
			const float v[4] = { (from % 97 + 10) * unit, 20 * unit, 30 * unit, 40 * unit };
			Pixel *p = &want[s * w * h + k];
			memcpy(p->colour, v, sizeof v), memcpy(p->second, v, sizeof v);
			p->depth = 0.875, p->stencil = 9;
		}
	for (int s = 0; s < all && z; s++) {   // a pass each, not layered: the depths and stencils of the slices the case leaves alone
		MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
		rp.depthAttachment.texture = z, rp.depthAttachment.level = c->level, rp.depthAttachment.slice = s;
		rp.depthAttachment.loadAction = MTLLoadActionClear, rp.depthAttachment.storeAction = MTLStoreActionStore, rp.depthAttachment.clearDepth = 0.875;
		if (c->depth == ZS) {
			rp.stencilAttachment.texture = z, rp.stencilAttachment.level = c->level, rp.stencilAttachment.slice = s;
			rp.stencilAttachment.loadAction = MTLLoadActionClear, rp.stencilAttachment.storeAction = MTLStoreActionStore, rp.stencilAttachment.clearStencil = 9;
		}
		[[cb renderCommandEncoderWithDescriptor:rp] endEncoding];
	}

	// The viewports: next to each other, or of random places; scissors a little smaller
	MTLViewport views[16] = { { 0, 0, w, h, 0, 1 } };
	MTLScissorRect scissors[16] = { { 0, 0, w, h } };
	const int side = c->views > 4 ? 4 : 2;
	for (int v = 0; v < c->views; v++) {
		const int vw = w / side, vh = h / side;
		views[v] = (MTLViewport){ v % side * vw, v / side * vh, vw, vh, 0, 1 };
		if (c->flags & Overlap)
			views[v].originX = rnd(w / 2), views[v].originY = rnd(h / 2), views[v].width = 16 + rnd(w / 2 - 16), views[v].height = 16 + rnd(h / 2 - 16);
		if (c->flags & Ranges)
			views[v].znear = v % 4 / 4., views[v].zfar = v & 1 ? 1 : views[v].znear + 0.25;
		const NSUInteger x = views[v].originX + rnd(5), y = views[v].originY + rnd(5);
		scissors[v] = (MTLScissorRect){ x, y, views[v].width - rnd(5) - (x - (NSUInteger)views[v].originX), views[v].height - rnd(5) - (y - (NSUInteger)views[v].originY) };
		if ((c->flags & Empty) && v == 2)
			scissors[v].width = 0;
	}

	// The rectangles
	id<MTLBuffer> list = [dev newBufferWithLength:c->rects * sizeof(R) options:MTLResourceStorageModeShared];
	R *r = list.contents;
	for (int i = 0; i < c->rects; i++) {
		const uint32_t layer = rnd(layers + (c->flags & OutOfRange ? 2 : 0) + (c->flags & NotLayered ? 3 : 0)), view = rnd(MAX(c->views, 1) + (c->flags & OutOfRange ? 1 : 0));
		const MTLViewport *v = &views[c->views && view < (uint32_t)c->views ? view : 0];
		const int vw = v->width, vh = v->height, x = rnd(vw - 1), y = rnd(vh - 1);
		r[i] = (R){ { x, y, x + 1 + rnd(vw - x), y + 1 + rnd(vh - y) }, { rnd(256) * unit, rnd(256) * unit, rnd(256) * unit, rnd(256) * unit },
			        { vw, vh }, rnd(64) / 64.f, layer, view };
		if (c->flags & TwoTargets)   // none alike, nor as cleared: a further target's draw tests for the depth the first target's left
			r[i].z = (i * 37 % 64 + 0.5f) / 64;
		if (c->function == Points)
			r[i].rect[0] = rnd(w - 4), r[i].rect[1] = rnd(h - 4), r[i].rect[2] = r[i].rect[0] + 4, r[i].rect[3] = r[i].rect[1] + 4;
	}

	id<MTLRenderPipelineState> p = pipeline(c, c->function, second), between = c->flags & (Mixed | Passes) ? pipeline(c, Plain, second) : nil;
	id<MTLComputePipelineState> sums = c->flags & Passes ? [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"sums"] error:nil] : nil;
	if (!p || problem) {
		free(want);
		return;
	}
	MTLDepthStencilDescriptor *dd = [MTLDepthStencilDescriptor new];
	dd.depthCompareFunction = MTLCompareFunctionLess, dd.depthWriteEnabled = YES;
	if (c->flags & Stencil) {   // passes up to 2 times a pixel, counted where the depth passes
		MTLStencilDescriptor *s = [MTLStencilDescriptor new];
		s.stencilCompareFunction = MTLCompareFunctionGreater, s.depthStencilPassOperation = MTLStencilOperationIncrementClamp;
		dd.frontFaceStencil = dd.backFaceStencil = s;
	}
	id<MTLDepthStencilState> test = c->depth ? [dev newDepthStencilStateWithDescriptor:dd] : nil;
	id<MTLBuffer> counter = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared], arguments = nil, indices = nil, read = nil;
	memset(counter.contents, 0, 16);
	uint64_t passed = 0;   // samples that passed the tests, or fragments that ran
	float readWant[4][4] = {};

	// The passes: one, or with Passes a layered one, one of a single slice (the plain function's), a kernel that reads all slices, a layered one
	const int passes = c->flags & Passes ? 3 : 1;
	for (int pass = 0; pass < passes; pass++) {
		const BOOL single = passes > 1 && pass == 1, load = (c->flags & Load) || pass;
		const int only = 2, base = c->first + (single ? only : 0), here = single ? 1 : layers;
		const float clear[4] = { 50 * unit, 60 * unit, 70 * unit, 80 * unit };
		MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
		for (int k = 0; k < (colour ? 1 + second : 0); k++) {
			MTLRenderPassColorAttachmentDescriptor *a = rp.colorAttachments[k];
			a.texture = k ? t2 : t, a.level = c->level;
			if (c->type == T3)
				a.depthPlane = base;
			else
				a.slice = base;
			a.loadAction = load ? MTLLoadActionLoad : MTLLoadActionClear, a.storeAction = MTLStoreActionStore;
			a.clearColor = MTLClearColorMake(clear[0], clear[1], clear[2], clear[3]);
		}
		if (z) {
			rp.depthAttachment.texture = z, rp.depthAttachment.level = c->level, rp.depthAttachment.slice = base;
			rp.depthAttachment.loadAction = pass ? MTLLoadActionLoad : MTLLoadActionClear, rp.depthAttachment.storeAction = MTLStoreActionStore, rp.depthAttachment.clearDepth = 0.75;
			if (c->depth == ZS) {
				rp.stencilAttachment.texture = z, rp.stencilAttachment.level = c->level, rp.stencilAttachment.slice = base;
				rp.stencilAttachment.loadAction = MTLLoadActionClear, rp.stencilAttachment.storeAction = MTLStoreActionStore, rp.stencilAttachment.clearStencil = 1;
			}
		}
		if (c->layers && !single)
			rp.renderTargetArrayLength = c->layers;
		if (c->flags & Visible)
			rp.visibilityResultBuffer = counter;
		for (int k = 0; k < here * w * h; k++) {
			Pixel *q = &want[base * w * h + k];
			if (!load)
				memcpy(q->colour, clear, sizeof clear), memcpy(q->second, clear, sizeof clear);
			if (!pass && z)
				q->depth = 0.75, q->stencil = 1;
		}
		id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:rp];
		if (test)
			[e setDepthStencilState:test];
		if (c->flags & Stencil)
			[e setStencilReferenceValue:3];
		if (c->flags & Blend)
			[e setBlendColorRed:0.5 green:0.5 blue:0.5 alpha:0.5];
		if (c->views)
			[e setViewports:views count:c->views], [e setScissorRects:scissors count:c->views];
		if (c->flags & Visible)
			[e setVisibilityResultMode:MTLVisibilityResultModeCounting offset:8];
		if (c->flags & CountPixels)
			[e setFragmentBuffer:counter offset:8 atIndex:0];
		[e setVertexBuffer:list offset:0 atIndex:0];

		const int vertices = c->function == Points ? 1 : 6, n = c->rects / passes, from = pass * n;
		const MTLPrimitiveType shape = c->function == Points ? MTLPrimitiveTypePoint : MTLPrimitiveTypeTriangle;
		if (c->how == Many) {
			for (int i = from; i < from + n; i++) {
				const BOOL plainOne = single || ((c->flags & Mixed) && i % 3 == 1);
				[e setRenderPipelineState:plainOne ? between : p];
				[e drawPrimitives:shape vertexStart:0 vertexCount:vertices instanceCount:1 baseInstance:i];
			}
		} else if (c->how == Bundle) {
			MTLIndirectCommandBufferDescriptor *icd = [MTLIndirectCommandBufferDescriptor new];
			icd.commandTypes = MTLIndirectCommandTypeDraw, icd.inheritPipelineState = NO, icd.inheritBuffers = NO, icd.maxVertexBufferBindCount = 1;
			id<MTLIndirectCommandBuffer> icb = [dev newIndirectCommandBufferWithDescriptor:icd maxCommandCount:n options:0];
			for (int i = 0; i < n && icb; i++) {
				id<MTLIndirectRenderCommand> q = [icb indirectRenderCommandAtIndex:i];
				[q setRenderPipelineState:p], [q setVertexBuffer:list offset:0 atIndex:0];
				[q drawPrimitives:shape vertexStart:0 vertexCount:vertices instanceCount:1 baseInstance:i];
			}
			[e useResource:list usage:MTLResourceUsageRead stages:MTLRenderStageVertex];
			if (icb)
				[e executeCommandsInBuffer:icb withRange:NSMakeRange(0, n)];
			else
				skipped = @"no indirect command buffer";
		} else {
			[e setRenderPipelineState:p];
			if (c->how == Indexed) {
				indices = [dev newBufferWithLength:12 options:MTLResourceStorageModeShared];
				for (uint16_t i = 0; i < 6; i++)
					((uint16_t *)indices.contents)[i] = i;
				[e drawIndexedPrimitives:shape indexCount:6 indexType:MTLIndexTypeUInt16 indexBuffer:indices indexBufferOffset:0 instanceCount:n];
			} else if (c->how == Indirect) {
				const MTLDrawPrimitivesIndirectArguments a = { vertices, n, 0, 0 };
				arguments = [dev newBufferWithBytes:&a length:sizeof a options:MTLResourceStorageModeShared];
				[e drawPrimitives:shape indirectBuffer:arguments indirectBufferOffset:0];
			} else if (c->how == BaseInstance) {
				[e drawPrimitives:shape vertexStart:0 vertexCount:vertices instanceCount:n / 2 baseInstance:0];
				[e drawPrimitives:shape vertexStart:0 vertexCount:vertices instanceCount:n - n / 2 baseInstance:n / 2];
			} else {
				[e drawPrimitives:shape vertexStart:0 vertexCount:vertices instanceCount:n];
			}
		}
		[e endEncoding];

		// The same on the CPU, a rectangle after the other
		for (int i = from; i < from + n; i++) {
			const BOOL plainOne = single || ((c->flags & Mixed) && i % 3 == 1);
			const BOOL picksLayer = !plainOne && c->function != Viewports, picksView = !plainOne && (c->function == Viewports || c->function == Both);
			const uint32_t layer = picksLayer && c->layers ? r[i].layer : 0, view = picksView && c->views ? r[i].viewport : 0;
			if (layer >= (uint32_t)here || view >= (uint32_t)MAX(c->views, 1))
				continue;   // (out of range: not drawn)
			const MTLViewport *v = &views[view];
			const MTLScissorRect *s = &scissors[view];
			// (its size is of the viewport it names, which a plain draw does not go through: placed as the vertex function does)
			const double sx = v->width / r[i].size[0], sy = v->height / r[i].size[1];
			const float depth = (float)(v->znear + r[i].z * (v->zfar - v->znear));
			for (int y = MAX((int)s->y, 0); y < MIN((int)(s->y + s->height), h); y++)
				for (int x = MAX((int)s->x, 0); x < MIN((int)(s->x + s->width), w); x++) {
					const double px = (x + 0.5 - v->originX) / sx, py = (y + 0.5 - v->originY) / sy;
					if (px < r[i].rect[0] || px >= r[i].rect[2] || py < r[i].rect[1] || py >= r[i].rect[3] || (c->function == Clipped && x >= w / 2))
						continue;
					Pixel *q = &want[(base + (int)layer) * w * h + y * w + x];
					if ((c->flags & Stencil) && !(3 > q->stencil))
						continue;
					if (z && !(depth < q->depth))
						continue;
					passed++;
					q->depth = z ? depth : q->depth, q->stencil += c->flags & Stencil ? 1 : 0;
					for (int k = 0; k < 4; k++) {
						q->colour[k] = r[i].colour[k] + (c->flags & (Blend | Fetch) ? q->colour[k] / 2 : 0);
						q->second[k] = r[i].colour[3 - k];
					}
				}
		}
		if (passes > 1 && pass == 1) {
			read = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
			id<MTLComputeCommandEncoder> k = [cb computeCommandEncoder];
			[k setComputePipelineState:sums], [k setTexture:t atIndex:0], [k setBuffer:read offset:0 atIndex:0];
			[k dispatchThreads:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(4, 1, 1)];
			[k endEncoding];
			for (int k = 0; k < 4 * w * h; k++)
				for (int j = 0; j < 4; j++)
					readWant[k / (w * h)][j] += want[k].colour[j];
		}
	}

	id<MTLBuffer> got[4] = {};   // the first target, the second, the depth, the stencil
	const NSUInteger rows[4] = { row, row, (w * 4 + 255) & ~255, (w + 255) & ~255 };
	for (int k = 0; k < 4; k++) {
		id<MTLTexture> of = k == 0 ? t : k == 1 ? t2 : k == 2 ? z : c->depth == ZS ? z : nil;
		if (!of)
			continue;
		got[k] = [dev newBufferWithLength:rows[k] * h * all options:MTLResourceStorageModeShared];
		slices(cb, c, of, got[k], c->level, rows[k], NO,
		       k < 2 || c->depth != ZS ? MTLBlitOptionNone : k == 2 ? MTLBlitOptionDepthFromDepthStencil : MTLBlitOptionStencilFromDepthStencil);
	}
	finish(cb);
	int wrong = 0, bySlice[4] = {};
	NSString *first = nil;
	for (int k = 0; k < all * w * h && !problem; k++) {
		const Pixel *q = &want[k];
		const int s = k / (w * h), y = k / w % h, x = k % w;
		for (int what = 0; what < 4; what++) {
			if (!got[what])
				continue;
			const int bytes = what < 2 ? bpp : what == 2 ? 4 : 1;
			const uint8_t *g = (const uint8_t *)got[what].contents + (s * (NSUInteger)h + y) * rows[what] + x * bytes;
			uint8_t need[16] = {};
			BOOL same;
			if (what < 2) {
				pack(c->format, what ? q->second : q->colour, need);
				same = !memcmp(g, need, bytes);
			} else if (what == 2) {
				float d;
				memcpy(&d, g, 4), memcpy(need, &q->depth, 4);
				same = fabsf(d - q->depth) < 1e-6f;
			} else {
				need[0] = (uint8_t)q->stencil;
				same = g[0] == need[0];
			}
			if (same)
				continue;
			wrong++, bySlice[what]++;
			if (!first)
				first = [NSString stringWithFormat:@"%s of slice %d at %d, %d: %02x%02x%02x%02x, not %02x%02x%02x%02x", what == 2 ? "the depth" : what == 3 ? "the stencil" : what ? "the second colour" : "the colour",
				                                   s, x, y, g[0], bytes > 1 ? g[1] : 0, bytes > 2 ? g[2] : 0, bytes > 2 ? g[3] : 0, need[0], need[1], need[2], need[3]];
		}
	}
	if (wrong)
		bad([NSString stringWithFormat:@"%d wrong (colours %d, %d, depths %d, stencils %d), the first %@", wrong, bySlice[0], bySlice[1], bySlice[2], bySlice[3], first]);
	const uint64_t counted = c->flags & Visible ? ((const uint64_t *)counter.contents)[1] : ((const uint32_t *)counter.contents)[2];
	if ((c->flags & (Visible | CountPixels)) && counted != passed)
		bad([NSString stringWithFormat:@"%llu samples counted, not %llu", counted, passed]);
	for (int k = 0; read && k < 16; k++)
		if (fabsf(((const float *)read.contents)[k] - readWant[k / 4][k % 4]) > 0.5f)
			bad([NSString stringWithFormat:@"the kernel read %g in slice %d, not %g", ((const float *)read.contents)[k], k / 4, readWant[k / 4][k % 4]]);
	free(want);
}

int main(int argc, char **argv)
{
	setvbuf(stdout, NULL, _IOLBF, 0);
	alarm(38);
	@autoreleasepool {
		dev = MTLCreateSystemDefaultDevice();
		queue = [dev newCommandQueue];
		NSError *error = nil;
		lib = [dev newLibraryWithSource:kSource options:nil error:&error];
		if (!lib)
			return printf("library: %s\n", error.localizedDescription.UTF8String), 1;
		const int from = argc > 1 ? MAX(atoi(argv[1]), 1) : 1, to = argc > 2 ? MIN(atoi(argv[2]), (int)kCaseCount) : argc > 1 ? from : (int)kCaseCount;
		int wrong = 0, ran = 0, left = 0;
		for (int i = from; i <= to && i <= kCaseCount; i++) @autoreleasepool {
			problem = skipped = nil, seed = 1000 + i;
			run(&kCases[i - 1]);
			if (skipped && !problem) {
				left++;
				printf("%d %s: skipped, %s\n", i, kCases[i - 1].name, skipped.UTF8String);
				continue;
			}
			ran++, wrong += problem != nil;
			printf("%d %s: %s\n", i, kCases[i - 1].name, problem ? problem.UTF8String : "ok");
		}
		if (left)
			printf("%d skipped\n", left);
		printf("%s: %d of %d cases wrong\n", dev.name.UTF8String, wrong, ran);
		return wrong != 0;
	}
}
