// multi-target-probe: draws into one to eight colour attachments at once, every pixel of every attachment against the CPU's: formats that differ,
// blending and write masks of their own, attachments missing, masked or never written, depth, discard, side effects, multisampling, layers,
// viewports, levels, indirect draws, visibility counts, binary archives, memory written before a barrier, sample positions. Exit 1 when a case is wrong.
//
//   clang -arch x86_64 -mmacosx-version-min=13.0 -fobjc-arc -framework Metal -framework Foundation -framework IOSurface test/multi-target-probe.m -o multi-target-probe
//   ./multi-target-probe [from [to]]   (case numbers; RDNA4_MRT=0: the driver draws once for each attachment)
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

// ---- formats: kind n unorm, s snorm, r sRGB (its alpha unorm), f float, g RG11B10Float, p 10_10_10_2 unorm, u and i integers

typedef struct { MTLPixelFormat format; char kind; int n, bits, bgra; } Format;
enum { RGBA8, BGRA8, SRGB, BSRGB, R8, RG8, RGBA16F, RG16F, R16F, RGB10A2, RG11B10, R32F, RGBA32F, RGBA16, RGBA8S, R8U, RGBA8U, RG16U, R32U, RGBA32U, RGBA16I, R32I };
static const Format kFormats[] = {
	{ MTLPixelFormatRGBA8Unorm, 'n', 4, 8, 0 }, { MTLPixelFormatBGRA8Unorm, 'n', 4, 8, 1 }, { MTLPixelFormatRGBA8Unorm_sRGB, 'r', 4, 8, 0 },
	{ MTLPixelFormatBGRA8Unorm_sRGB, 'r', 4, 8, 1 }, { MTLPixelFormatR8Unorm, 'n', 1, 8, 0 }, { MTLPixelFormatRG8Unorm, 'n', 2, 8, 0 },
	{ MTLPixelFormatRGBA16Float, 'f', 4, 16, 0 }, { MTLPixelFormatRG16Float, 'f', 2, 16, 0 }, { MTLPixelFormatR16Float, 'f', 1, 16, 0 },
	{ MTLPixelFormatRGB10A2Unorm, 'p', 4, 10, 0 }, { MTLPixelFormatRG11B10Float, 'g', 3, 11, 0 }, { MTLPixelFormatR32Float, 'f', 1, 32, 0 },
	{ MTLPixelFormatRGBA32Float, 'f', 4, 32, 0 }, { MTLPixelFormatRGBA16Unorm, 'n', 4, 16, 0 }, { MTLPixelFormatRGBA8Snorm, 's', 4, 8, 0 },
	{ MTLPixelFormatR8Uint, 'u', 1, 8, 0 }, { MTLPixelFormatRGBA8Uint, 'u', 4, 8, 0 }, { MTLPixelFormatRG16Uint, 'u', 2, 16, 0 },
	{ MTLPixelFormatR32Uint, 'u', 1, 32, 0 }, { MTLPixelFormatRGBA32Uint, 'u', 4, 32, 0 }, { MTLPixelFormatRGBA16Sint, 'i', 4, 16, 0 },
	{ MTLPixelFormatR32Sint, 'i', 1, 32, 0 },
};
static int bytesOf(const Format *f) { return f->kind == 'p' || f->kind == 'g' ? 4 : f->n * f->bits / 8; }
static double clamp01(double v) { return v < 0 ? 0 : v > 1 ? 1 : v; }
static double toSrgb(double v) { return v <= 0.0031308 ? 12.92 * v : 1.055 * pow(v, 1 / 2.4) - 0.055; }
static double fromSrgb(double v) { return v <= 0.04045 ? v / 12.92 : pow((v + 0.055) / 1.055, 2.4); }

// Channel c of a value as the format keeps it, in its own steps (floats and integers: as they are), and back
static double steps(const Format *f, int c) { return f->kind == 'p' ? (c == 3 ? 3 : 1023) : f->kind == 's' ? (1 << (f->bits - 1)) - 1 : (double)((1ull << f->bits) - 1); }
static double kept(const Format *f, int c, double v)
{
	switch (f->kind) {
	case 'n': case 'p': return rint(clamp01(v) * steps(f, c));
	case 'r': return rint((c == 3 ? clamp01(v) : toSrgb(clamp01(v))) * 255);
	case 's': return rint((v < -1 ? -1 : v > 1 ? 1 : v) * steps(f, c));
	default: return v;
	}
}
static double shown(const Format *f, int c, double k)
{
	switch (f->kind) {
	case 'n': case 'p': case 's': return k / steps(f, c);
	case 'r': return c == 3 ? k / 255 : fromSrgb(k / 255);
	default: return k;
	}
}
static double smallFloat(uint32_t v, int mantissa)   // 5 bits of exponent
{
	const uint32_t e = v >> mantissa, m = v & ((1u << mantissa) - 1);
	return e ? ldexp(1 + (double)m / (1 << mantissa), (int)e - 15) : ldexp((double)m / (1 << mantissa), -14);
}
static double readChannel(const Format *f, const uint8_t *px, int c)   // as kept() gives it
{
	uint32_t w = 0;
	if (f->kind == 'p' || f->kind == 'g') {
		memcpy(&w, px, 4);
		if (f->kind == 'p')
			return c == 3 ? w >> 30 : w >> 10 * c & 1023;
		return c == 0 ? smallFloat(w & 2047, 6) : c == 1 ? smallFloat(w >> 11 & 2047, 6) : smallFloat(w >> 22, 5);
	}
	const int at = f->bgra && c < 3 ? 2 - c : c;
	memcpy(&w, px + at * f->bits / 8, (size_t)f->bits / 8);
	if (f->kind == 'f' && f->bits == 16)
		return (w >> 15 ? -1 : 1) * smallFloat(w & 0x7fff, 10);
	if (f->kind == 'f') {
		float v;
		memcpy(&v, &w, 4);
		return v;
	}
	if (f->kind == 'i' || f->kind == 's')
		return f->bits == 8 ? (int8_t)w : f->bits == 16 ? (int16_t)w : (int32_t)w;
	return w;
}
static double tolerance(const Format *f, double want, BOOL blended)
{
	switch (f->kind) {
	case 'u': case 'i': return 0;
	case 'f': return f->bits == 32 ? 1e-5 + fabs(want) * 1e-5 : (blended ? 0.01 + fabs(want) * 0.01 : 0.002);
	case 'g': return 0.04;
	case 'r': return blended ? 4 : 1;
	default: return blended ? 3 : f->bits == 16 ? 2 : 1;
	}
}

// ---- cases

typedef struct { int on, srcRgb, dstRgb, opRgb, srcA, dstA, opA; } Blend;
enum { kDiscard = 1, kDepthOut = 2, kReadZero = 4, kCounts = 8, kOrdered = 16, kAlphaCoverage = 32, kDual = 64, kHalf = 128, kShort = 256,   // the shader
	   kOneDraw = 1 << 10, kIndirect = 1 << 11, kCardArgs = 1 << 12, kIndexed = 1 << 13, kIcb = 1 << 14, kVisible = 1 << 15, kLoads = 1 << 16, kSampled = 1 << 17,
	   kViewports = 1 << 18, kSwap = 1 << 19, kOneTexture = 1 << 20, kFlatDepth = 1 << 21, kNoDepthWrite = 1 << 22, kWider = 1 << 23, kArchive = 1 << 24, kOnClear = 1 << 25 };
enum { kPrivate, kShared, kManaged, kSurface, kMixed };
typedef struct {
	const char *name;
	uint32_t outputs, targets;   // attachments the shader writes and the pass (and the pipeline) has, as bits
	int formats[8], quads, flags;
	Blend blend[8];
	uint8_t masks[8];            // MTLColorWriteMask + 1, 0: all
	uint32_t taken[4];           // several pipelines by turns, each with write masks for these attachments only (0: one pipeline)
	int parts[8];                // components of each output, 0: four
	int depth;                   // MTLCompareFunction + 1
	int samples, layers, slice, level, storage, width, height;
} Case;

#define OVER { 1, MTLBlendFactorSourceAlpha, MTLBlendFactorOneMinusSourceAlpha, 0, MTLBlendFactorOne, MTLBlendFactorOneMinusSourceAlpha, 0 }
#define ADD { 1, MTLBlendFactorOne, MTLBlendFactorOne, 0, MTLBlendFactorOne, MTLBlendFactorOne, 0 }
#define MULTIPLY { 1, MTLBlendFactorDestinationColor, MTLBlendFactorZero, 0, MTLBlendFactorZero, MTLBlendFactorOne, 0 }
#define LARGEST { 1, MTLBlendFactorOne, MTLBlendFactorOne, MTLBlendOperationMax, MTLBlendFactorOne, MTLBlendFactorOne, MTLBlendOperationMin }
#define CONSTANT { 1, MTLBlendFactorBlendColor, MTLBlendFactorOneMinusBlendAlpha, 0, MTLBlendFactorOneMinusBlendAlpha, MTLBlendFactorBlendAlpha, MTLBlendOperationReverseSubtract }
#define DUAL { 1, MTLBlendFactorOne, MTLBlendFactorOneMinusSource1Color, 0, MTLBlendFactorOne, MTLBlendFactorOneMinusSource1Alpha, 0 }
#define LESS (MTLCompareFunctionLess + 1)
#define LEQUAL (MTLCompareFunctionLessEqual + 1)
#define RGB_ONLY (1 + (MTLColorWriteMaskRed | MTLColorWriteMaskGreen | MTLColorWriteMaskBlue))

static const Case kCases[] = {
	{ "one attachment", 1, 1, { RGBA8 }, 24 },
	{ "one attachment, blended", 1, 1, { RGBA8 }, 24, .blend = { OVER } },
	{ "dual-source blending into one", 1, 1, { RGBA8 }, 12, kDual, .blend = { DUAL } },
	{ "two", 3, 3, { RGBA8, RGBA8 }, 24 },
	{ "two, in one draw of instances", 3, 3, { RGBA8, RGBA8 }, 24, kOneDraw },
	{ "three, half outputs", 7, 7, { RGBA8, RGBA16F, RGB10A2 }, 24, kHalf },
	{ "four, 256 x 200, private", 15, 15, { RGBA8, RGBA16F, RGB10A2, RG8 }, 40, .width = 256, .height = 200 },
	{ "four of a G-buffer, floats of 32 bits among them", 15, 15, { SRGB, RGBA32F, RG16F, R32F }, 24 },
	{ "four: BGRA, sRGB, RG11B10, RGBA16", 15, 15, { BGRA8, BSRGB, RG11B10, RGBA16 }, 24 },
	{ "four: R8, R16F, snorm, RG8", 15, 15, { R8, R16F, RGBA8S, RG8 }, 24 },
	{ "integers beside a colour", 15, 15, { RGBA8, RGBA8U, R32U, RGBA16I }, 24 },
	{ "integers first", 15, 15, { RG16U, RGBA8, RGBA32U, R32I }, 24 },
	{ "integers of 16-bit outputs", 7, 7, { R8U, RGBA8U, RGBA16I }, 24, kShort },
	{ "eight", 255, 255, { RGBA8, RGBA8, RGBA8, RGBA8, RGBA8, RGBA8, RGBA8, RGBA8 }, 24 },
	{ "eight that differ", 255, 255, { RGBA8, RGBA16F, R32U, BSRGB, RGB10A2, R8, RGBA32F, RG16F }, 40 },
	{ "outputs of fewer parts", 15, 15, { RGBA8, RG16F, R32F, RGBA16F }, 24, .parts = { 3, 2, 1, 2 } },
	{ "all blended", 7, 7, { RGBA8, RGBA16F, RGB10A2 }, 16, .blend = { OVER, OVER, OVER } },
	{ "R8 and RG8 blended beside a 32-bit float", 7, 7, { R8, R32F, RG8 }, 16, .blend = { OVER, { 0 }, OVER } },
	{ "blended on the second only", 7, 7, { RGBA8, RGBA8, RGBA8 }, 16, .blend = { { 0 }, OVER } },
	{ "an equation each", 31, 31, { RGBA8, RGBA16F, RGBA8, BGRA8, SRGB }, 16, .blend = { OVER, ADD, MULTIPLY, LARGEST, CONSTANT } },
	{ "a write mask each", 7, 7, { RGBA8, RGBA16F, BGRA8 }, 24, .masks = { RGB_ONLY, 1 + MTLColorWriteMaskGreen, 1 + MTLColorWriteMaskAlpha } },
	{ "the middle one masked off", 7, 7, { RGBA8, RGBA8, RGBA8 }, 24, .masks = { 0, 1, 0 } },
	{ "an attachment the shader does not write", 3, 7, { RGBA8, RGBA16F, RGBA8 }, 24 },
	{ "loaded and cleared", 15, 15, { RGBA8, RGBA16F, RGBA8, R32U }, 8, kLoads },
	{ "depth, less", 7, 7, { RGBA8, RGBA16F, RGBA8 }, 40, .depth = LESS },
	{ "one depth, less: the first fragment stays in all", 7, 7, { RGBA8, RGBA16F, RGBA8 }, 24, kFlatDepth, .depth = LESS },
	{ "one depth, less, in one draw", 7, 7, { RGBA8, RGBA16F, RGBA8 }, 24, kFlatDepth | kOneDraw, .depth = LESS },
	{ "depth tested, not written, blended", 3, 3, { RGBA8, RGBA8 }, 16, kNoDepthWrite, .blend = { OVER, ADD }, .depth = LEQUAL },
	{ "depth and discard", 7, 7, { RGBA8, RGBA16F, RGBA8 }, 40, kDiscard, .depth = LESS },
	{ "depth written by the shader", 7, 7, { RGBA8, RGBA16F, RGBA8 }, 24, kDepthOut, .depth = LESS },
	{ "blended, one depth, less or equal", 3, 3, { RGBA8, RGBA16F }, 16, kFlatDepth, .blend = { OVER, OVER }, .depth = LEQUAL },
	{ "a side effect once a fragment", 7, 7, { RGBA8, RGBA8, RGBA8 }, 12, kCounts },
	{ "samples counted once", 7, 7, { RGBA8, RGBA8, RGBA8 }, 12, kVisible, .depth = LESS },
	{ "four samples, resolved each", 7, 7, { RGBA8, RGBA16F, RGB10A2 }, 24, .samples = 4, .depth = LESS },
	{ "two samples, blended", 3, 3, { RGBA8, RGBA8 }, 12, .samples = 2, .blend = { OVER, ADD } },
	{ "alpha to coverage by the first's alpha", 3, 3, { RGBA8, RGBA8 }, 12, kAlphaCoverage, .samples = 4 },
	{ "indirect draws", 7, 7, { RGBA8, RGBA16F, RGBA8 }, 16, kIndirect },
	{ "indirect draws whose arguments the card copies", 7, 7, { RGBA8, RGBA16F, RGBA8 }, 16, kCardArgs },
	{ "indexed draws", 7, 7, { RGBA8, RGBA16F, RGBA8 }, 16, kIndexed },
	{ "an indirect command buffer", 7, 7, { RGBA8, RGBA16F, RGBA8 }, 16, kIcb },
	{ "level 1, slice 2", 7, 7, { RGBA8, RGBA16F, RGBA8 }, 24, .level = 1, .slice = 2 },
	{ "slices of one texture", 7, 7, { RGBA8, RGBA8, RGBA8 }, 24, kOneTexture },
	{ "three layers", 7, 7, { RGBA8, RGBA16F, RGBA8 }, 24, .layers = 3, .slice = 1 },
	{ "three layers, one draw, blended", 3, 3, { RGBA8, RGBA8 }, 12, kOneDraw, .layers = 3, .blend = { OVER, ADD } },
	{ "two viewports", 7, 7, { RGBA8, RGBA16F, RGBA8 }, 16, kViewports },
	{ "shared memory", 7, 7, { RGBA8, RGBA16F, RGBA8 }, 24, .storage = kShared },
	{ "managed memory", 7, 7, { RGBA8, RGBA16F, RGBA8 }, 24, .storage = kManaged, .width = 256, .height = 200 },
	{ "IOSurfaces", 3, 3, { BGRA8, BGRA8 }, 24, .storage = kSurface, .width = 256, .height = 200 },
	{ "tiles, rows and a surface", 7, 7, { BGRA8, BGRA8, BGRA8 }, 24, .storage = kMixed, .width = 256, .height = 200 },
	{ "IOSurfaces, loaded", 3, 3, { BGRA8, BGRA8 }, 4, kLoads, .storage = kSurface },
	{ "read by the pass after", 7, 7, { RGBA8, RGBA16F, RGBA8 }, 24, kSampled },
	{ "read by the pass after, 256 x 200", 7, 7, { RGBA8, RGBA16F, RGBA8 }, 24, kSampled, .width = 256, .height = 200 },
	{ "the attachments swapped in a second pass, blended", 3, 3, { RGBA8, RGBA8 }, 8, kSwap, .blend = { OVER, ADD } },
	{ "pipelines by turns: all, the first, the last two", 7, 7, { RGBA8, RGBA16F, RGBA8 }, 48, .taken = { 7, 1, 7, 7 } },
	{ "300 small draws, blended", 7, 7, { RGBA8, RGBA16F, RGBA8 }, 300, .blend = { OVER, ADD, OVER } },
	{ "a binary archive", 3, 3, { RGBA8, RGBA16F }, 8, kArchive },
	{ "the second attachment wider", 3, 3, { RGBA8, RGBA8 }, 24, kWider },
	{ "attachment 0 read", 3, 3, { RGBA16F, RGBA16F }, 6, kReadZero },
	{ "attachment 0 read, written by turns", 3, 3, { RGBA16F, RGBA16F }, 12, kReadZero, .taken = { 3, 2 } },
	// exports to targets that are not there: a wrong register shows as a hang
	{ "the first masked off", 7, 7, { RGBA8, RGBA8, RGBA8 }, 24, .masks = { 1 } },
	{ "pipelines by turns: all, the last two, the middle, all", 7, 7, { RGBA8, RGBA16F, RGBA8 }, 48, .taken = { 7, 6, 2, 7 } },
	{ "the last missing", 7, 3, { RGBA8, RGBA16F }, 24 },
	{ "the middle one missing", 7, 5, { RGBA8, 0, RGBA16F }, 24, .depth = LESS },
	{ "the first missing", 7, 6, { 0, RGBA8, RGBA16F }, 24 },
	{ "the first missing, blended, less", 7, 6, { 0, RGBA8, RGBA32F }, 24, .blend = { { 0 }, OVER }, .depth = LESS },
	{ "one of three there", 7, 2, { 0, RGBA8 }, 24 },
	{ "a gap in the outputs", 5, 5, { RGBA8, 0, RGBA16F }, 24 },
	{ "outputs 0 and 4", 17, 17, { RGBA8, 0, 0, 0, RGBA16F }, 24, .blend = { OVER } },
	{ "outputs 0, 2, 7 with integers", 133, 133, { RGBA8, 0, R32U, 0, 0, 0, 0, RGBA16F }, 24, .depth = LESS },
	{ "an attachment in the gap, left alone", 5, 7, { RGBA8, RGBA8, RGBA16F }, 24 },
	{ "raster order groups", 7, 7, { RGBA8, RGBA16F, RGBA8 }, 24, kOrdered | kOneDraw },
	{ "at the depth the pass cleared to, less: drawn into none", 7, 7, { RGBA8, RGBA16F, RGBA8 }, 8, kFlatDepth | kOnClear, .depth = LESS },
	// layers and several attachments: one draw
	{ "eight that differ, six layers", 255, 255, { RGBA8, RGBA16F, R32U, BSRGB, RGB10A2, R8, RGBA32F, RG16F }, 60, kOneDraw, .layers = 6 },
	{ "three layers, one draw, less", 7, 7, { RGBA8, RGBA16F, RGBA8 }, 48, kOneDraw, .layers = 3, .slice = 1, .depth = LESS },
	{ "three layers of level 1, one draw", 7, 7, { RGBA8, RGBA16F, RGBA8 }, 24, kOneDraw, .layers = 3, .slice = 1, .level = 1 },
	{ "three layers, the first missing, blended", 7, 6, { 0, RGBA8, RGBA16F }, 24, kOneDraw, .layers = 3, .blend = { { 0 }, OVER } },
	{ "three layers, the first masked off", 7, 7, { RGBA8, RGBA8, RGBA8 }, 24, kOneDraw, .layers = 3, .masks = { 1 } },
	{ "three layers, outputs 0 and 4", 17, 17, { RGBA8, 0, 0, 0, RGBA16F }, 24, kOneDraw, .layers = 3 },
	{ "three layers, 256 x 200", 7, 7, { RGBA8, RGBA16F, RGBA8 }, 24, .layers = 3, .width = 256, .height = 200 },
	{ "three layers, pipelines by turns", 7, 7, { RGBA8, RGBA16F, RGBA8 }, 48, .taken = { 7, 1, 6, 7 }, .layers = 3 },
	{ "three layers, attachments that differ in size", 3, 3, { RGBA8, RGBA8 }, 24, kWider, .layers = 3 },
};
enum { kCaseCount = sizeof kCases / sizeof kCases[0], kSpecial = 4, kLate = 2, kAll = kSpecial + kCaseCount + kLate };

typedef struct { float rect[4]; float z; uint32_t id, layer, view; } Quad;

static id<MTLDevice> gDevice;
static id<MTLCommandQueue> gQueue;
static int gWrong, gRan;
static char gWhat[400];

static void wrong(NSString *what)   // (the first of a case is told)
{
	if (!gWhat[0])
		snprintf(gWhat, sizeof gWhat, "%s", what.UTF8String);
}

// Attachment k's channel c at a pixel, in fifteenths: the shader's val()
static int valueOf(int k, int c, int x, int y, int id, int flags)
{
	if ((flags & kAlphaCoverage) && c == 3)
		return ((x >> 1 ^ y >> 1 ^ id ^ k) & 1) * 15;
	return (x * (k + 1) + y + id * 5 + c * 7 + k * 3) & 15;
}
static double colourOf(const Format *f, int v) { return f->kind == 'u' ? v : f->kind == 'i' ? v - 8 : f->kind == 's' ? v / 15.0 * 2 - 1 : v / 15.0; }
static int clearOf(int k, int c) { return (k * 5 + c * 3 + 1) & 15; }

static NSString *sourceOf(const Case *c)
{
	NSMutableString *s = [NSMutableString stringWithString:@"#include <metal_stdlib>\nusing namespace metal;\n"
	    "struct Q { float4 rect; float z; uint id, layer, view; };\n"
	    "struct V { float4 at [[position]]; float z; uint id [[flat]];"];
	if (c->layers) [s appendString:@" uint layer [[render_target_array_index]];"];
	if (c->flags & kViewports) [s appendString:@" uint view [[viewport_array_index]];"];
	[s appendString:@" };\nstruct F { float4 at [[position]]; float z; uint id [[flat]]; };\n"
	    "vertex V vs(uint v [[vertex_id]], uint n [[instance_id]], constant Q *q [[buffer(0)]], constant float2 &size [[buffer(1)]]) {\n"
	    "  constant Q &a = q[n]; const float2 k(v == 1 || v == 2 || v == 4, v == 2 || v == 4 || v == 5);\n"
	    "  const float2 p = mix(a.rect.xy, a.rect.zw, k) / size * 2 - 1; V o; o.at = float4(p.x, -p.y, a.z, 1); o.z = a.z; o.id = a.id;\n"];
	if (c->layers) [s appendString:@"  o.layer = a.layer;\n"];
	if (c->flags & kViewports) [s appendString:@"  o.view = a.view;\n"];
	[s appendString:@"  return o; }\n"];
	[s appendFormat:@"static int val(int k, int c, int2 p, int id) { %s return (p.x * (k + 1) + p.y + id * 5 + c * 7 + k * 3) & 15; }\n"
	    "static int4 all4(int k, int2 p, int id) { return int4(val(k, 0, p, id), val(k, 1, p, id), val(k, 2, p, id), val(k, 3, p, id)); }\nstruct O {\n",
	    c->flags & kAlphaCoverage ? "if (c == 3) return ((p.x >> 1 ^ p.y >> 1 ^ id ^ k) & 1) * 15;" : ""];
	NSMutableString *body = [NSMutableString string];
	for (int k = 0; k < 8; k++) {
		if (!(c->outputs >> k & 1))
			continue;
		const Format *f = &kFormats[c->formats[k]];
		const int parts = c->parts[k] ?: 4;
		NSString *scalar = f->kind == 'u' ? (c->flags & kShort ? @"ushort" : @"uint") : f->kind == 'i' ? (c->flags & kShort ? @"short" : @"int") : c->flags & kHalf ? @"half" : @"float";
		NSString *type = parts == 1 ? scalar : [scalar stringByAppendingFormat:@"%d", parts];
		[s appendFormat:@"  %@ c%d [[color(%d)%s]];\n", type, k, k, c->flags & kDual ? ", index(0)" : ""];
		static const char *const swizzle[5] = { "", "x", "xy", "xyz", "xyzw" };
		NSString *value = [NSString stringWithFormat:f->kind == 'u' ? @"all4(%d, p, id)" : f->kind == 'i' ? @"(all4(%d, p, id) - 8)" :
		                   f->kind == 's' ? @"(float4(all4(%d, p, id)) / 15 * 2 - 1)" : @"(float4(all4(%d, p, id)) / 15)", k];
		if (c->flags & kReadZero)
			value = k ? @"was" : [NSString stringWithFormat:@"(%@ * 0.5 + was * 0.5)", value];
		[body appendFormat:@"  o.c%d = %@(%@.%s);\n", k, type, value, swizzle[parts]];
	}
	if (c->flags & kDual) {
		[s appendString:@"  float4 second [[color(0), index(1)]];\n"];
		[body appendString:@"  o.second = float4(all4(1, p, id)) / 15;\n"];
	}
	if (c->flags & kDepthOut) {
		[s appendString:@"  float depth [[depth(any)]];\n"];
		[body appendString:@"  o.depth = i.z * 0.5 + float(p.x & 7) / 32;\n"];
	}
	[s appendFormat:@"};\nfragment O fs(F i [[stage_in]]%s%s) {\n  const int2 p = int2(i.at.xy); const int id = int(i.id); O o;\n%s%s%@  return o; }\n",
	    c->flags & kReadZero ? ", float4 was [[color(0)]]" : "",
	    c->flags & kCounts ? ", device atomic_uint *count [[buffer(0)]]" : c->flags & kOrdered ? ", device uint *count [[buffer(0), raster_order_group(0)]]" : "",
	    c->flags & kCounts ? "  atomic_fetch_add_explicit(&count[p.y * 64 + p.x], 1, memory_order_relaxed);\n" :
	    c->flags & kOrdered ? "  count[p.y * 64 + p.x] = count[p.y * 64 + p.x] * 3 + i.id + 1;\n" : "",
	    c->flags & kDiscard ? "  if (((p.x >> 2) + (p.y >> 2) + id) & 1) discard_fragment();\n" : "", body];
	[s appendString:@"vertex float4 cover(uint v [[vertex_id]]) { return float4(float2(v & 1, v >> 1) * 4 - 1, 0, 1); }\n"
	    "fragment float4 sum(float4 at [[position]], texture2d<float> a [[texture(0)]], texture2d<float> b [[texture(1)]], texture2d<float> c [[texture(2)]]) {\n"
	    "  const uint2 p = uint2(at.xy); return a.read(p) + b.read(p) * 2 + c.read(p) * 4; }\n"];
	return s;
}

static double factorOf(int f, const double s[4], const double d[4], const double s1[4], const double k[4], int c)
{
	switch (f) {
	case MTLBlendFactorZero: return 0;
	case MTLBlendFactorOne: return 1;
	case MTLBlendFactorSourceAlpha: return s[3];
	case MTLBlendFactorOneMinusSourceAlpha: return 1 - s[3];
	case MTLBlendFactorDestinationColor: return d[c];
	case MTLBlendFactorBlendColor: return k[c];
	case MTLBlendFactorBlendAlpha: return k[3];
	case MTLBlendFactorOneMinusBlendAlpha: return 1 - k[3];
	case MTLBlendFactorOneMinusSource1Color: return 1 - s1[c];
	case MTLBlendFactorOneMinusSource1Alpha: return 1 - s1[3];
	}
	abort();
}
static const double kBlendColour[4] = { 0.25, 0.5, 0.75, 0.375 };

// One fragment's colour into a pixel (the channels as kept): blending, then the write mask
static void put(const Case *c, int k, double *pixel, const double source[4], const double second[4], uint32_t channels)
{
	const Format *f = &kFormats[c->formats[k]];
	const Blend *b = &c->blend[k];
	double s[4], d[4], out[4];
	const BOOL clamps = f->kind == 'n' || f->kind == 'r' || f->kind == 'p';
	for (int i = 0; i < 4; i++)
		s[i] = clamps ? clamp01(source[i]) : source[i], d[i] = i < f->n ? shown(f, i, pixel[i]) : i == 3;
	for (int i = 0; i < 4; i++) {
		out[i] = s[i];
		if (!b->on)
			continue;
		const int op = i == 3 ? b->opA : b->opRgb;
		const double x = s[i] * factorOf(i == 3 ? b->srcA : b->srcRgb, s, d, second, kBlendColour, i), y = d[i] * factorOf(i == 3 ? b->dstA : b->dstRgb, s, d, second, kBlendColour, i);
		out[i] = op == MTLBlendOperationMin ? fmin(s[i], d[i]) : op == MTLBlendOperationMax ? fmax(s[i], d[i]) : op == MTLBlendOperationReverseSubtract ? y - x : x + y;
	}
	static const uint32_t bit[4] = { MTLColorWriteMaskRed, MTLColorWriteMaskGreen, MTLColorWriteMaskBlue, MTLColorWriteMaskAlpha };
	for (int i = 0; i < f->n; i++)
		if (channels & bit[i])
			pixel[i] = kept(f, i, out[i]);
}

static BOOL finish(id<MTLCommandBuffer> cb)
{
	dispatch_semaphore_t done = dispatch_semaphore_create(0);
	[cb addCompletedHandler:^(id<MTLCommandBuffer> b) { dispatch_semaphore_signal(done); }];
	[cb commit];
	if (dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 10 * NSEC_PER_SEC))) {
		printf("FAIL a command buffer did not finish in 10 s: stopped\n");
		fflush(stdout);
		_exit(1);
	}
	return cb.status == MTLCommandBufferStatusCompleted;
}

static uint32_t channelsOf(const Case *c, int k, int variant)
{
	if (c->taken[0] && !(c->taken[variant] >> k & 1))
		return 0;
	return c->masks[k] ? c->masks[k] - 1u : MTLColorWriteMaskAll;
}
static MTLRenderPipelineDescriptor *pipelineOf(const Case *c, id<MTLLibrary> library, int variant)
{
	MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
	d.vertexFunction = [library newFunctionWithName:@"vs"], d.fragmentFunction = [library newFunctionWithName:@"fs"];
	d.rasterSampleCount = (NSUInteger)(c->samples ?: 1);
	d.alphaToCoverageEnabled = (c->flags & kAlphaCoverage) != 0;
	d.supportIndirectCommandBuffers = (c->flags & kIcb) != 0;
	if (c->layers || (c->flags & kViewports))
		d.inputPrimitiveTopology = MTLPrimitiveTopologyClassTriangle;
	if (c->depth)
		d.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
	for (int k = 0; k < 8; k++) {
		if (!(c->targets >> k & 1))
			continue;
		MTLRenderPipelineColorAttachmentDescriptor *a = d.colorAttachments[k];
		const Blend *b = &c->blend[k];
		a.pixelFormat = kFormats[c->formats[k]].format, a.writeMask = channelsOf(c, k, variant), a.blendingEnabled = b->on != 0;
		if (b->on) {
			a.sourceRGBBlendFactor = (MTLBlendFactor)b->srcRgb, a.destinationRGBBlendFactor = (MTLBlendFactor)b->dstRgb, a.rgbBlendOperation = (MTLBlendOperation)b->opRgb;
			a.sourceAlphaBlendFactor = (MTLBlendFactor)b->srcA, a.destinationAlphaBlendFactor = (MTLBlendFactor)b->dstA, a.alphaBlendOperation = (MTLBlendOperation)b->opA;
		}
	}
	return d;
}

static void run(const Case *c)
{
	const int w = c->width ?: 64, h = c->height ?: 48, layers = c->layers ?: 1, samples = c->samples ?: 1;
	const int variants = c->taken[0] ? (c->taken[3] ? 4 : c->taken[2] ? 3 : 2) : 1, passes = c->flags & kSwap ? 2 : 1;
	NSError *error = nil;
	id<MTLLibrary> library = [gDevice newLibraryWithSource:sourceOf(c) options:nil error:&error];
	if (!library)
		return wrong([NSString stringWithFormat:@"the source: %@", error.localizedDescription]);
	id<MTLRenderPipelineState> pipelines[4] = {}, plain = nil;
	for (int v = 0; v < variants; v++)
		if (!(pipelines[v] = [gDevice newRenderPipelineStateWithDescriptor:pipelineOf(c, library, v) error:&error]))
			return wrong([NSString stringWithFormat:@"no pipeline: %@", error.localizedDescription]);
	if (c->flags & kArchive) {   // written with the pipeline of both attachments and one of the same functions with the first alone, read back
		Case first = *c;
		first.targets = 1;
		MTLRenderPipelineDescriptor *both = pipelineOf(c, library, 0), *one = pipelineOf(&first, library, 0);
		id<MTLBinaryArchive> archive = [gDevice newBinaryArchiveWithDescriptor:[MTLBinaryArchiveDescriptor new] error:&error];
		NSURL *url = [NSURL fileURLWithPath:[NSTemporaryDirectory() stringByAppendingPathComponent:[NSString stringWithFormat:@"multi-target-%d.archive", getpid()]]];
		if (![archive addRenderPipelineFunctionsWithDescriptor:one error:&error] || ![archive addRenderPipelineFunctionsWithDescriptor:both error:&error] ||
		    ![archive serializeToURL:url error:&error])
			return wrong([NSString stringWithFormat:@"the archive: %@", error.localizedDescription]);
		archive = nil;
		MTLBinaryArchiveDescriptor *from = [MTLBinaryArchiveDescriptor new];
		from.url = url;
		archive = [gDevice newBinaryArchiveWithDescriptor:from error:&error];
		[NSFileManager.defaultManager removeItemAtURL:url error:nil];
		if (!archive)
			return wrong([NSString stringWithFormat:@"the archive read: %@", error.localizedDescription]);
		both.binaryArchives = one.binaryArchives = @[ archive ];
		pipelines[0] = [gDevice newRenderPipelineStateWithDescriptor:both options:MTLPipelineOptionFailOnBinaryArchiveMiss reflection:nil error:&error];
		if (!pipelines[0] || ![gDevice newRenderPipelineStateWithDescriptor:one options:MTLPipelineOptionFailOnBinaryArchiveMiss reflection:nil error:&error])
			return wrong([NSString stringWithFormat:@"a pipeline from the archive: %@", error.localizedDescription]);
	}

	// the attachments: `into` drawn, `seen` read back (the resolved one)
	id<MTLTexture> into[8] = {}, seen[8] = {}, depth = nil, sums = nil;
	const NSUInteger scale = 1u << c->level;
	for (int k = 0; k < 8; k++) {
		if (!(c->targets >> k & 1))
			continue;
		const Format *f = &kFormats[c->formats[k]];
		const int storage = c->storage == kMixed ? (k == 0 ? kPrivate : k == 1 ? kShared : kSurface) : c->storage;
		const NSUInteger width = (NSUInteger)w * scale + ((c->flags & kWider) && k == 1 ? 32 : 0);
		MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:f->format width:width height:(NSUInteger)h * scale mipmapped:NO];
		d.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
		d.mipmapLevelCount = (NSUInteger)c->level + 1;
		d.storageMode = storage == kPrivate ? MTLStorageModePrivate : storage == kShared ? MTLStorageModeShared : MTLStorageModeManaged;
		if (c->layers || c->slice)
			d.textureType = MTLTextureType2DArray, d.arrayLength = (NSUInteger)(c->slice + layers + 1);
		if (c->flags & kOneTexture)
			d.textureType = MTLTextureType2DArray, d.arrayLength = 8;
		if (storage == kSurface) {
			IOSurfaceRef surface = IOSurfaceCreate((__bridge CFDictionaryRef) @{ (id)kIOSurfaceWidth : @(w), (id)kIOSurfaceHeight : @(h), (id)kIOSurfaceBytesPerElement : @4,
			                                                                     (id)kIOSurfacePixelFormat : @((uint32_t)'BGRA') });
			into[k] = [gDevice newTextureWithDescriptor:d iosurface:surface plane:0];
			CFRelease(surface);
		} else {
			into[k] = (c->flags & kOneTexture) && k ? into[0] : [gDevice newTextureWithDescriptor:d];
		}
		seen[k] = into[k];
		if (samples > 1) {
			d.textureType = MTLTextureType2DMultisample, d.sampleCount = (NSUInteger)samples, d.usage = MTLTextureUsageRenderTarget;
			into[k] = [gDevice newTextureWithDescriptor:d];
		}
		if (!into[k] || !seen[k])
			return wrong([NSString stringWithFormat:@"no texture %d", k]);
	}
	if (c->depth) {
		MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float width:(NSUInteger)w height:(NSUInteger)h mipmapped:NO];
		d.usage = MTLTextureUsageRenderTarget, d.storageMode = MTLStorageModePrivate;
		if (samples > 1)
			d.textureType = MTLTextureType2DMultisample, d.sampleCount = (NSUInteger)samples;
		if (c->layers)
			d.textureType = MTLTextureType2DArray, d.arrayLength = (NSUInteger)layers;
		depth = [gDevice newTextureWithDescriptor:d];
	}

	// the quads, and what they leave by the CPU: pixels[texture][layer], each of four channels
	const int quads = c->quads, span = c->flags & kViewports ? w / 2 : w;
	id<MTLBuffer> quadBuffer = [gDevice newBufferWithLength:sizeof(Quad) * (NSUInteger)quads options:MTLResourceStorageModeShared];
	Quad *q = quadBuffer.contents;
	uint32_t seed = 12345u + (uint32_t)quads * 77 + c->outputs * 131;
#define RND(n) ((int)((seed = seed * 1664525u + 1013904223u) >> 8) % (n))
	for (int i = 0; i < quads; i++) {
		const int x = RND(span - 8), y = RND(h - 8), wide = 8 + RND(span - x - 7), high = 8 + RND(h - y - 7);
		const int small = quads > 100;
		q[i] = (Quad){ { (float)x, (float)y, (float)(x + (small ? 8 : wide)), (float)(y + (small ? 8 : high)) }, c->flags & kFlatDepth ? 0.5f : (float)(1 + RND(62)) / 64,
			           (uint32_t)i, (uint32_t)(i % layers), (uint32_t)i & 1 };
	}
	double *pixels[8] = {};
	const size_t plane = (size_t)w * (size_t)h * 4;
	for (int k = 0; k < 8; k++)
		if (c->targets >> k & 1) {
			pixels[k] = malloc(plane * (size_t)layers * sizeof(double));
			for (size_t i = 0; i < plane * (size_t)layers; i++)
				pixels[k][i] = kept(&kFormats[c->formats[k]], (int)(i & 3), colourOf(&kFormats[c->formats[k]], clearOf(k, (int)(i & 3))));
		}
	double *depths = malloc(plane / 4 * (size_t)layers * sizeof(double));
	uint32_t *counts = calloc((size_t)w * (size_t)h, 4);
	uint64_t passed = 0;
	for (int pass = 0; pass < passes; pass++) {
		for (size_t i = 0; i < plane / 4 * (size_t)layers; i++)
			depths[i] = c->flags & kOnClear ? 0.5 : 1;
		for (int i = 0; i < quads; i++) {
			const int left = c->flags & kViewports && q[i].view ? span : 0;
			for (int y = (int)q[i].rect[1]; y < (int)q[i].rect[3]; y++)
				for (int x = left + (int)q[i].rect[0]; x < left + (int)q[i].rect[2]; x++) {
					const size_t at = (size_t)y * (size_t)w + (size_t)x;
					counts[at] = c->flags & kOrdered ? counts[at] * 3 + (uint32_t)i + 1 : counts[at] + 1;
					if ((c->flags & kDiscard) && (((x >> 2) + (y >> 2) + i) & 1))
						continue;
					if ((c->flags & kAlphaCoverage) && !valueOf(0, 3, x, y, i, c->flags))
						continue;
					const double z = c->flags & kDepthOut ? q[i].z * 0.5 + (x & 7) / 32.0 : q[i].z;
					if (c->depth) {
						double *const depthAt = &depths[plane / 4 * q[i].layer + at];
						if (c->depth == LESS ? z >= *depthAt : z > *depthAt)
							continue;
						if (!(c->flags & kNoDepthWrite))
							*depthAt = z;
					}
					passed += (uint64_t)samples;
					double was[4] = {}, second[4];
					if (c->flags & kReadZero)
						memcpy(was, pixels[0] + at * 4, sizeof was);
					for (int n = 0; n < 4; n++)
						second[n] = valueOf(1, n, x, y, i, c->flags) / 15.0;
					for (int k = 0; k < 8; k++) {
						if (!(c->outputs & c->targets & 1u << k))
							continue;
						double colour[4];
						for (int n = 0; n < 4; n++) {
							colour[n] = colourOf(&kFormats[c->formats[k]], valueOf(k, n, x, y, i, c->flags));
							if (c->flags & kReadZero)
								colour[n] = k ? was[n] : colour[n] * 0.5 + was[n] * 0.5;
						}
						put(c, k, pixels[(k + pass) % (passes > 1 ? 2 : 8)] + plane * q[i].layer + at * 4, colour, second, channelsOf(c, k, i % variants));
					}
				}
		}
	}

	id<MTLBuffer> effects = [gDevice newBufferWithLength:(NSUInteger)(w * h * 4) options:MTLResourceStorageModeShared];
	id<MTLBuffer> visible = [gDevice newBufferWithLength:8 options:MTLResourceStorageModeShared];
	memset(effects.contents, 0, effects.length);
	id<MTLCommandBuffer> cb = [gQueue commandBuffer];
	id<MTLBuffer> arguments = nil, indices = nil;
	if (c->flags & (kIndirect | kCardArgs)) {
		arguments = [gDevice newBufferWithLength:16 * (NSUInteger)quads options:MTLResourceStorageModeShared];
		for (int i = 0; i < quads; i++)
			((MTLDrawPrimitivesIndirectArguments *)arguments.contents)[i] = (MTLDrawPrimitivesIndirectArguments){ 6, 1, 0, (uint32_t)i };
		if (c->flags & kCardArgs) {
			id<MTLBuffer> copy = [gDevice newBufferWithLength:arguments.length options:MTLResourceStorageModePrivate];
			id<MTLBlitCommandEncoder> e = [cb blitCommandEncoder];
			[e copyFromBuffer:arguments sourceOffset:0 toBuffer:copy destinationOffset:0 size:arguments.length];
			[e endEncoding];
			arguments = copy;
		}
	}
	if (c->flags & kIndexed) {
		static const uint16_t six[6] = { 0, 1, 2, 3, 4, 5 };
		indices = [gDevice newBufferWithBytes:six length:sizeof six options:MTLResourceStorageModeShared];
	}
	id<MTLIndirectCommandBuffer> icb = nil;
	if (c->flags & kIcb) {
		MTLIndirectCommandBufferDescriptor *d = [MTLIndirectCommandBufferDescriptor new];
		d.commandTypes = MTLIndirectCommandTypeDraw, d.inheritPipelineState = YES, d.inheritBuffers = YES;
		icb = [gDevice newIndirectCommandBufferWithDescriptor:d maxCommandCount:(NSUInteger)quads options:0];
		if (!icb)
			return wrong(@"no indirect command buffer");
		for (int i = 0; i < quads; i++)
			[[icb indirectRenderCommandAtIndex:(NSUInteger)i] drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6 instanceCount:1 baseInstance:(NSUInteger)i];
	}
	MTLDepthStencilDescriptor *dd = [MTLDepthStencilDescriptor new];
	dd.depthCompareFunction = c->depth ? (MTLCompareFunction)(c->depth - 1) : MTLCompareFunctionAlways, dd.depthWriteEnabled = c->depth && !(c->flags & kNoDepthWrite);
	id<MTLDepthStencilState> depthState = [gDevice newDepthStencilStateWithDescriptor:dd];
	for (int early = c->flags & kLoads ? 1 : 0; early >= 0; early--)   // (kLoads: the odd ones cleared by a pass of their own and loaded)
		for (int pass = 0; pass < (early ? 1 : passes); pass++) {
			MTLRenderPassDescriptor *r = [MTLRenderPassDescriptor renderPassDescriptor];
			for (int k = 0; k < 8; k++) {
				if (!(c->targets >> k & 1) || (early && !(k & 1)))
					continue;
				const Format *f = &kFormats[c->formats[k]];
				MTLRenderPassColorAttachmentDescriptor *a = r.colorAttachments[k];
				a.texture = into[(k + pass) % (passes > 1 ? 2 : 8)];
				a.level = (NSUInteger)c->level, a.slice = c->flags & kOneTexture ? (NSUInteger)k * 2 : (NSUInteger)c->slice;
				a.loadAction = pass || (!early && (c->flags & kLoads) && (k & 1)) ? MTLLoadActionLoad : MTLLoadActionClear;
				a.clearColor = MTLClearColorMake(colourOf(f, clearOf(k, 0)), colourOf(f, clearOf(k, 1)), colourOf(f, clearOf(k, 2)), colourOf(f, clearOf(k, 3)));
				a.storeAction = samples > 1 ? MTLStoreActionMultisampleResolve : MTLStoreActionStore;
				if (samples > 1)
					a.resolveTexture = seen[k];
			}
			if (c->layers)
				r.renderTargetArrayLength = (NSUInteger)layers;
			if (depth && !early)
				r.depthAttachment.texture = depth, r.depthAttachment.loadAction = MTLLoadActionClear, r.depthAttachment.clearDepth = c->flags & kOnClear ? 0.5 : 1;
			if (c->flags & kVisible)
				r.visibilityResultBuffer = visible;
			id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:r];
			if (!early) {
				const float size[2] = { (float)span, (float)h };
				if (c->flags & kViewports) {
					const MTLViewport views[2] = { { 0, 0, span, h, 0, 1 }, { span, 0, span, h, 0, 1 } };
					const MTLScissorRect scissors[2] = { { 0, 0, (NSUInteger)w, (NSUInteger)h }, { 0, 0, (NSUInteger)w, (NSUInteger)h } };
					[e setViewports:views count:2];
					[e setScissorRects:scissors count:2];
				}
				[e setDepthStencilState:depthState];
				[e setBlendColorRed:(float)kBlendColour[0] green:(float)kBlendColour[1] blue:(float)kBlendColour[2] alpha:(float)kBlendColour[3]];
				[e setVertexBuffer:quadBuffer offset:0 atIndex:0];
				[e setVertexBytes:size length:sizeof size atIndex:1];
				[e setFragmentBuffer:effects offset:0 atIndex:0];
				if (c->flags & kVisible)
					[e setVisibilityResultMode:MTLVisibilityResultModeCounting offset:0];
				[e setRenderPipelineState:pipelines[0]];
				if (icb) {
					[e useResource:quadBuffer usage:MTLResourceUsageRead stages:MTLRenderStageVertex];
					[e executeCommandsInBuffer:icb withRange:NSMakeRange(0, (NSUInteger)quads)];
				} else if (c->flags & kOneDraw) {
					[e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6 instanceCount:(NSUInteger)quads];
				} else {
					for (int i = 0; i < quads; i++) {
						if (variants > 1)
							[e setRenderPipelineState:pipelines[i % variants]];
						if (arguments)
							[e drawPrimitives:MTLPrimitiveTypeTriangle indirectBuffer:arguments indirectBufferOffset:16 * (NSUInteger)i];
						else if (indices)
							[e drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:6 indexType:MTLIndexTypeUInt16 indexBuffer:indices indexBufferOffset:0 instanceCount:1
							              baseVertex:0 baseInstance:(NSUInteger)i];
						else
							[e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6 instanceCount:1 baseInstance:(NSUInteger)i];
					}
				}
			}
			[e endEncoding];
		}
	if (c->flags & kSampled) {
		MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
		d.vertexFunction = [library newFunctionWithName:@"cover"], d.fragmentFunction = [library newFunctionWithName:@"sum"];
		d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA32Float;
		plain = [gDevice newRenderPipelineStateWithDescriptor:d error:&error];
		MTLTextureDescriptor *t = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float width:(NSUInteger)w height:(NSUInteger)h mipmapped:NO];
		t.usage = MTLTextureUsageRenderTarget, t.storageMode = MTLStorageModePrivate;
		sums = [gDevice newTextureWithDescriptor:t];
		if (!plain || !sums)
			return wrong([NSString stringWithFormat:@"the second pass: %@", error.localizedDescription]);
		MTLRenderPassDescriptor *r = [MTLRenderPassDescriptor renderPassDescriptor];
		r.colorAttachments[0].texture = sums, r.colorAttachments[0].loadAction = MTLLoadActionClear, r.colorAttachments[0].storeAction = MTLStoreActionStore;
		id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:r];
		[e setRenderPipelineState:plain];
		for (NSUInteger k = 0; k < 3; k++)
			[e setFragmentTexture:into[k] atIndex:k];
		[e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
		[e endEncoding];
	}
	const NSUInteger row = ((NSUInteger)w * 16 + 255) & ~255ul, image = row * (NSUInteger)h;
	id<MTLBuffer> back = [gDevice newBufferWithLength:image * (NSUInteger)(8 * layers + 1) options:MTLResourceStorageModeShared];
	id<MTLBlitCommandEncoder> e = [cb blitCommandEncoder];
	for (int k = 0; k < 8; k++)
		for (int l = 0; l < layers && (c->targets >> k & 1); l++)
			[e copyFromTexture:seen[k] sourceSlice:c->flags & kOneTexture ? (NSUInteger)k * 2 : (NSUInteger)(c->slice + l) sourceLevel:(NSUInteger)c->level
			      sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake((NSUInteger)w, (NSUInteger)h, 1) toBuffer:back destinationOffset:image * (NSUInteger)(k * layers + l)
			      destinationBytesPerRow:row destinationBytesPerImage:image];
	if (sums)
		[e copyFromTexture:sums sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake((NSUInteger)w, (NSUInteger)h, 1) toBuffer:back
		      destinationOffset:image * (NSUInteger)(8 * layers) destinationBytesPerRow:row destinationBytesPerImage:image];
	[e endEncoding];
	if (!finish(cb))
		return wrong([NSString stringWithFormat:@"the command buffer: %@", cb.error.localizedDescription]);

	for (int k = 0; k < 8; k++) {
		if (!(c->targets >> k & 1))
			continue;
		const Format *f = &kFormats[c->formats[k]];
		BOOL blended = c->blend[k].on || (c->flags & kReadZero) || passes > 1;
		int off = 0;
		NSString *first = nil;
		for (int l = 0; l < layers; l++)
			for (int i = 0; i < w * h; i++) {
				const uint8_t *px = (const uint8_t *)back.contents + image * (NSUInteger)(k * layers + l) + row * (NSUInteger)(i / w) + (NSUInteger)(bytesOf(f) * (i % w));
				const double *want = pixels[k] + plane * (size_t)l + 4 * (size_t)i;
				for (int n = 0; n < f->n && n < (c->parts[k] ?: 4); n++) {
					const double got = readChannel(f, px, n);
					if (fabs(got - want[n]) <= tolerance(f, want[n], blended))   // (not a number: wrong)
						continue;
					if (!off++)
						first = [NSString stringWithFormat:@"attachment %d layer %d pixel %d,%d channel %d is %g, not %g", k, l, i % w, i / w, n, got, want[n]];
					break;
				}
			}
		if (off)
			wrong([NSString stringWithFormat:@"%d pixels, %@", off, first]);
	}
	if (sums)
		for (int i = 0; i < w * h * 4; i++) {
			double want = 0;
			for (int k = 0; k < 3; k++)
				want += (1 << k) * shown(&kFormats[c->formats[k]], i & 3, pixels[k][i]);
			const float got = ((const float *)((const uint8_t *)back.contents + image * (NSUInteger)(8 * layers) + row * (NSUInteger)(i / 4 / w)))[i % (4 * w)];
			if (!(fabs(got - want) <= 0.04)) {
				wrong([NSString stringWithFormat:@"the pass after read %g at pixel %d,%d, not %g", got, i / 4 % w, i / 4 / w, want]);
				break;
			}
		}
	if (c->flags & (kCounts | kOrdered))
		for (int i = 0; i < w * h; i++)
			if (((uint32_t *)effects.contents)[i] != counts[i]) {
				wrong([NSString stringWithFormat:@"pixel %d,%d: the shader's memory holds %u, not %u", i % w, i / w, ((uint32_t *)effects.contents)[i], counts[i]]);
				break;
			}
	if ((c->flags & kVisible) && *(uint64_t *)visible.contents != passed)
		wrong([NSString stringWithFormat:@"%llu samples counted, not %llu", *(uint64_t *)visible.contents, passed]);
	for (int k = 0; k < 8; k++)
		free(pixels[k]);
	free(depths), free(counts);
}

// ---- cases of their own

static const Case kTwo = { "", 3, 3, { RGBA8, RGBA16F }, 1 };

static id<MTLTexture> target(MTLPixelFormat format)
{
	MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:64 height:48 mipmapped:NO];
	d.usage = MTLTextureUsageRenderTarget, d.storageMode = MTLStorageModePrivate;
	return [gDevice newTextureWithDescriptor:d];
}

// A second attachment of a format no target may have: an NSError and no pipeline
static void refusedFormat(void)
{
	NSError *error = nil;
	id<MTLLibrary> library = [gDevice newLibraryWithSource:sourceOf(&kTwo) options:nil error:&error];
	MTLRenderPipelineDescriptor *d = pipelineOf(&kTwo, library, 0);
	d.colorAttachments[1].pixelFormat = MTLPixelFormatBC1_RGBA;
	if ([gDevice newRenderPipelineStateWithDescriptor:d error:&error] || !error)
		wrong(@"a pipeline with a BC1 attachment was made, or no error given");
}

// A second attachment of another format than the pipeline's: the command buffer fails, the next one works
static void refusedMismatch(void)
{
	NSError *error = nil;
	id<MTLLibrary> library = [gDevice newLibraryWithSource:sourceOf(&kTwo) options:nil error:&error];
	id<MTLRenderPipelineState> p = [gDevice newRenderPipelineStateWithDescriptor:pipelineOf(&kTwo, library, 0) error:&error];
	const Quad q = { { 0, 0, 64, 48 }, 0.5f, 0, 0, 0 };
	const float size[2] = { 64, 48 };
	for (int right = 0; right < 2 && p; right++) {
		id<MTLCommandBuffer> cb = [gQueue commandBuffer];
		MTLRenderPassDescriptor *r = [MTLRenderPassDescriptor renderPassDescriptor];
		r.colorAttachments[0].texture = target(MTLPixelFormatRGBA8Unorm), r.colorAttachments[1].texture = target(right ? MTLPixelFormatRGBA16Float : MTLPixelFormatR32Float);
		id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:r];
		[e setRenderPipelineState:p];
		[e setVertexBytes:&q length:sizeof q atIndex:0];
		[e setVertexBytes:size length:sizeof size atIndex:1];
		[e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
		[e endEncoding];
		if (finish(cb) != right || !cb.error == !right)
			wrong(right ? [NSString stringWithFormat:@"the command buffer after it: %@", cb.error.localizedDescription] : @"attachments of the wrong format: no error");
	}
	if (!p)
		wrong(@"no pipeline");
}

// One function in pipelines of one and of two attachments, made in both orders: each its own code
static void bothWays(void)
{
	Case one = kCases[3], two = kCases[3];
	one.targets = 1, one.quads = two.quads = 8;
	for (int i = 0; i < 4; i++)
		run(i == 1 || i == 2 ? &two : &one);
	one.formats[0] = two.formats[0] = BGRA8;   // (another source: its functions new)
	one.outputs = two.outputs = 7;
	for (int i = 0; i < 4; i++)
		run(i == 1 || i == 2 ? &one : &two);
}

// A pass's textures let go of right after the commit
static void letGo(void)
{
	NSError *error = nil;
	id<MTLLibrary> library = [gDevice newLibraryWithSource:sourceOf(&kTwo) options:nil error:&error];
	id<MTLRenderPipelineState> p = [gDevice newRenderPipelineStateWithDescriptor:pipelineOf(&kTwo, library, 0) error:&error];
	if (!p)
		return wrong(@"no pipeline");
	const Quad q = { { 0, 0, 64, 48 }, 0.5f, 0, 0, 0 };
	const float size[2] = { 64, 48 };
	id<MTLCommandBuffer> last = nil;
	for (int i = 0; i < 50; i++) @autoreleasepool {
		last = [gQueue commandBuffer];
		MTLRenderPassDescriptor *r = [MTLRenderPassDescriptor renderPassDescriptor];
		r.colorAttachments[0].texture = target(MTLPixelFormatRGBA8Unorm), r.colorAttachments[1].texture = target(MTLPixelFormatRGBA16Float);
		id<MTLRenderCommandEncoder> e = [last renderCommandEncoderWithDescriptor:r];
		[e setRenderPipelineState:p];
		[e setVertexBytes:&q length:sizeof q atIndex:0];
		[e setVertexBytes:size length:sizeof size atIndex:1];
		[e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
		[e endEncoding];
		if (i < 49)
			[last commit];
	}
	if (!finish(last))
		wrong([NSString stringWithFormat:@"%@", last.error.localizedDescription]);
}

// What one draw into two attachments writes to memory, read by the next into both: behind a barrier (even rounds) or in the next pass (odd)
static void writtenThenRead(void)
{
	enum { Rounds = 8 };
	NSError *error = nil;
	id<MTLLibrary> library = [gDevice newLibraryWithSource:@"#include <metal_stdlib>\nusing namespace metal;\n"
	    "struct O { float4 a [[color(0)]], b [[color(1)]]; };\n"
	    "vertex float4 vs(uint v [[vertex_id]]) { return float4(float2(v & 1, v >> 1) * 4 - 1, 0, 1); }\n"
	    "fragment O writes(float4 at [[position]], device uint *m [[buffer(0)]], constant uint &round [[buffer(1)]]) {\n"
	    "  const uint2 p = uint2(at.xy); m[p.y * 64 + p.x] = p.x * 3 + p.y * 5 + round * 31; return { float4(1), float4(1) }; }\n"
	    "fragment O reads(float4 at [[position]], const device uint *m [[buffer(0)]]) {\n"
	    "  const uint2 p = uint2(at.xy); const uint v = m[p.y * 64 + p.x]; return { float4(v & 255) / 255, float4(v >> 1 & 255) }; }\n" options:nil error:&error];
	id<MTLRenderPipelineState> pipelines[2] = {};
	for (int i = 0; i < 2 && library; i++) {
		MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
		d.vertexFunction = [library newFunctionWithName:@"vs"], d.fragmentFunction = [library newFunctionWithName:i ? @"reads" : @"writes"];
		d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm, d.colorAttachments[1].pixelFormat = MTLPixelFormatRGBA16Float;
		pipelines[i] = [gDevice newRenderPipelineStateWithDescriptor:d error:&error];
	}
	if (!pipelines[0] || !pipelines[1])
		return wrong([NSString stringWithFormat:@"no pipeline: %@", error.localizedDescription]);
	id<MTLTexture> into[2] = { target(MTLPixelFormatRGBA8Unorm), target(MTLPixelFormatRGBA16Float) };
	id<MTLBuffer> memory = [gDevice newBufferWithLength:64 * 48 * 4 options:MTLResourceStorageModePrivate];
	id<MTLBuffer> back = [gDevice newBufferWithLength:512 * 48 * 2 * Rounds options:MTLResourceStorageModeShared];
	id<MTLCommandBuffer> cb = [gQueue commandBuffer];
	for (uint32_t round = 0; round < Rounds; round++) {
		MTLRenderPassDescriptor *r = [MTLRenderPassDescriptor renderPassDescriptor];
		for (int k = 0; k < 2; k++)
			r.colorAttachments[k].texture = into[k], r.colorAttachments[k].loadAction = MTLLoadActionClear, r.colorAttachments[k].storeAction = MTLStoreActionStore;
		id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:r];
		[e setRenderPipelineState:pipelines[0]];
		[e setFragmentBuffer:memory offset:0 atIndex:0];
		[e setFragmentBytes:&round length:4 atIndex:1];
		[e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
		if (round & 1) {
			[e endEncoding];
			e = [cb renderCommandEncoderWithDescriptor:r];
			[e setFragmentBuffer:memory offset:0 atIndex:0];
		} else {
			[e memoryBarrierWithScope:MTLBarrierScopeBuffers afterStages:MTLRenderStageFragment beforeStages:MTLRenderStageFragment];
		}
		[e setRenderPipelineState:pipelines[1]];
		[e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
		[e endEncoding];
		id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
		for (NSUInteger k = 0; k < 2; k++)
			[b copyFromTexture:into[k] sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(64, 48, 1) toBuffer:back
			      destinationOffset:512 * 48 * (2 * round + k) destinationBytesPerRow:512 destinationBytesPerImage:512 * 48];
		[b endEncoding];
	}
	if (!finish(cb))
		return wrong([NSString stringWithFormat:@"the command buffer: %@", cb.error.localizedDescription]);
	for (int round = 0; round < Rounds; round++)
		for (int k = 0; k < 2; k++)
			for (int y = 0; y < 48; y++)
				for (int x = 0; x < 64; x++) {
					const uint8_t *row = (const uint8_t *)back.contents + 512 * 48 * (2 * round + k) + 512 * y;
					const int v = x * 3 + y * 5 + round * 31, want = k ? v >> 1 & 255 : v & 255;
					const double got = k ? ((const __fp16 *)row)[4 * x] : row[4 * x];
					if (got != want)
						return wrong([NSString stringWithFormat:@"round %d, attachment %d, pixel %d,%d is %g, not %d", round, k, x, y, got, want]);
				}
}

// Programmed sample positions, all in the left half of the pixel: a rectangle from x = 8.5 to 40.5 leaves out pixel 8 and covers pixel 40
// whole, in every attachment, the first masked off in the second run; then one below by a pass of the default positions: half of either
static void positions(void)
{
	static const Case c = { "", 7, 7, { RGBA8, RGBA16F, RGBA8 }, 1, .taken = { 7, 6 }, .samples = 4 };
	static const MTLSamplePosition left[4] = { { 1 / 16.f, 2 / 16.f }, { 3 / 16.f, 6 / 16.f }, { 5 / 16.f, 10 / 16.f }, { 7 / 16.f, 14 / 16.f } };
	static const Quad quads[2] = { { { 8.5f, 8, 40.5f, 24 }, 0.5f, 0, 0, 0 }, { { 8.5f, 28, 40.5f, 40 }, 0.5f, 0, 0, 0 } };
	const float size[2] = { 64, 48 };
	NSError *error = nil;
	id<MTLLibrary> library = [gDevice newLibraryWithSource:sourceOf(&c) options:nil error:&error];
	for (int run = 0; run < 2; run++) {
		id<MTLRenderPipelineState> p = [gDevice newRenderPipelineStateWithDescriptor:pipelineOf(&c, library, run) error:&error];
		if (!p)
			return wrong([NSString stringWithFormat:@"no pipeline: %@", error.localizedDescription]);
		id<MTLTexture> into[3], seen[3];
		for (int k = 0; k < 3; k++) {
			MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:kFormats[c.formats[k]].format width:64 height:48 mipmapped:NO];
			d.textureType = MTLTextureType2DMultisample, d.sampleCount = 4, d.usage = MTLTextureUsageRenderTarget, d.storageMode = MTLStorageModePrivate;
			into[k] = [gDevice newTextureWithDescriptor:d], seen[k] = target(d.pixelFormat);
		}
		id<MTLCommandBuffer> cb = [gQueue commandBuffer];
		for (int pass = 0; pass < 2; pass++) {
			MTLRenderPassDescriptor *r = [MTLRenderPassDescriptor renderPassDescriptor];
			for (int k = 0; k < 3; k++) {
				MTLRenderPassColorAttachmentDescriptor *a = r.colorAttachments[k];
				a.texture = into[k], a.loadAction = pass ? MTLLoadActionLoad : MTLLoadActionClear, a.clearColor = MTLClearColorMake(0, 0, 0, 0);
				a.storeAction = pass ? MTLStoreActionMultisampleResolve : MTLStoreActionStore;
				if (pass)
					a.resolveTexture = seen[k];
			}
			if (!pass)
				[r setSamplePositions:left count:4];
			id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:r];
			[e setRenderPipelineState:p];
			[e setVertexBytes:&quads[pass] length:sizeof(Quad) atIndex:0];
			[e setVertexBytes:size length:sizeof size atIndex:1];
			[e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
			[e endEncoding];
		}
		id<MTLBuffer> back = [gDevice newBufferWithLength:512 * 48 * 3 options:MTLResourceStorageModeShared];
		id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
		for (NSUInteger k = 0; k < 3; k++)
			[b copyFromTexture:seen[k] sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(64, 48, 1) toBuffer:back
			      destinationOffset:512 * 48 * k destinationBytesPerRow:512 destinationBytesPerImage:512 * 48];
		[b endEncoding];
		if (!finish(cb))
			return wrong([NSString stringWithFormat:@"the command buffer: %@", cb.error.localizedDescription]);
		for (int i = 0; i < 3 * 48 * 64 * 4; i++) {
			const int n = i & 3, x = i / 4 % 64, y = i / 256 % 48, k = i / (256 * 48);
			const BOOL first = y >= 8 && y < 24, second = y >= 28 && y < 40;
			double covered = first ? x > 8 && x <= 40 : second ? (x > 8 && x < 40) + 0.5 * (x == 8 || x == 40) : 0;
			covered = run && !k ? 0 : covered;
			const uint8_t *row = (const uint8_t *)back.contents + 512 * 48 * k + 512 * y;
			const double want = covered * valueOf(k, n, x, y, 0, 0) / 15, got = k == 1 ? ((const __fp16 *)row)[4 * x + n] : row[4 * x + n] / 255.0;
			if (!(fabs(got - want) <= 0.008))
				return wrong([NSString stringWithFormat:@"run %d, attachment %d, pixel %d,%d channel %d is %g, not %g", run, k, x, y, n, got, want]);
		}
	}
}

int main(int argc, char **argv)
{
	static const struct { const char *name; void (*run)(void); } specials[kSpecial + kLate] = {
		{ "a pipeline with an attachment no target may be: refused", refusedFormat }, { "one function in pipelines of one and of two", bothWays },
		{ "textures let go of after the commit", letGo }, { "an attachment of another format than the pipeline's: refused", refusedMismatch },
		{ "memory written before a barrier or in the pass before", writtenThenRead }, { "programmed sample positions", positions } };
	const int from = argc > 1 ? atoi(argv[1]) : 1, to = argc > 2 ? atoi(argv[2]) : argc > 1 ? from : kAll;
	gDevice = MTLCreateSystemDefaultDevice(), gQueue = [gDevice newCommandQueue];
	printf("%s, macOS %s\n", gDevice.name.UTF8String, NSProcessInfo.processInfo.operatingSystemVersionString.UTF8String);
	for (int i = from < 1 ? 1 : from; i <= to && i <= kAll; i++) @autoreleasepool {
		const int own = i <= kSpecial ? i - 1 : i > kSpecial + kCaseCount ? i - 1 - kCaseCount : -1;   // (else one of the table)
		const char *name = own >= 0 ? specials[own].name : kCases[i - 1 - kSpecial].name;
		gWhat[0] = 0, gRan++;
		if (own >= 0)
			specials[own].run();
		else
			run(&kCases[i - 1 - kSpecial]);
		gWrong += gWhat[0] != 0;
		printf("%s %2d %s%s%s\n", gWhat[0] ? "FAIL" : "ok  ", i, name, gWhat[0] ? ": " : "", gWhat);
		fflush(stdout);
	}
	printf("%d of %d cases wrong\n", gWrong, gRan);
	return gWrong != 0;
}
