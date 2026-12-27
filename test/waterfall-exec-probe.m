// waterfall-exec-probe: fragment functions that sample a texture chosen for each pixel (an array's element, one of two, an argument buffer's
// handle) and use a condition of a constant buffer on both sides of the sample. The code generator samples in a loop there and saved EXEC
// where the loop had left it at 0, so the rest of the function ran for no pixel and the draw left the target as it was (issue #131's fault
// without an explicit LOD). Each body below is compiled twice, by Metal and as C, and every pixel is compared with the C function's.
// Cases 0 to 9 draw nothing without the fix or, as case 0 did on an RX 9070 XT, never finish: the driver resets the card after a few seconds.
// 10 to 13 are controls without the fault. waterfall-exec-probe [first [last]]; exit 1 when a case is wrong.
//
//   clang -arch x86_64 -mmacosx-version-min=13.0 -fobjc-arc -framework Metal -framework Foundation test/waterfall-exec-probe.m -o waterfall-exec-probe
#import <Metal/Metal.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

typedef float float2 __attribute__((ext_vector_type(2)));
typedef float float3 __attribute__((ext_vector_type(3)));
typedef float float4 __attribute__((ext_vector_type(4)));
typedef float4 half4;
typedef uint32_t uint;
typedef uint uint4 __attribute__((ext_vector_type(4)));
typedef int int4 __attribute__((ext_vector_type(4)));
typedef struct { float4 a, b; uint4 i; int4 j; } U;

enum { kStrips = 8, kWidth = 64, kHeight = 16, kTextures = 16 };   // strip k: a quad with in.i = k

// texture k is of one colour: whatever the coordinates, a sample is that colour
static float4 colour(uint k) { return (float4){ 0.125f * (k + 1), 1 - 0.0625f * k, 0.25f + 0.03125f * k, 0.5f + 0.015625f * k }; }

#define CASES(X) \
	X(0, float3 v0 CENTROID; float v1; float3 v2 NOPERSP; float v3;, \
	  float4 a0 = ARR0(PX, in.v0.xy * in.v0.zx); r += w.i.y != 0 ? F4(in.v1) : F4(0); r.x += w.i.y != 0 ? u.b.y : u.b.z; \
	  r += a0 * F4(in.v3); return r + a0 * in.v2.xyzx * F4(in.v3);) \
	X(1, float4 v0 FLAT; float3 v1;, \
	  float4 a0 = SEL(PX, in.v1.xy); r += u.a.y < u.b.x ? in.v1.xyzx : F4(0); r.x += u.a.y < u.b.x ? v.b.y : v.b.z; r += a0 * in.v0; \
	  r += u.j.x < u.j.y ? in.v0 : F4(0); r += u.a.y < u.b.x ? in.v1.xyzx : F4(0); return r + a0 * in.v0;) \
	X(2, float v0; float4 v1 NOPERSP; half4 v2 FLAT; float v3 NOPERSP; float3 v4 CENTROID; half4 v5 NOPERSP;, \
	  float4 a0 = ARR(in.i, in.v4.xy * F4(in.v2).zw); r += a0 * F4(in.v5); r += u.i.y != 0 ? F4(in.v3) : F4(0); \
	  r.x += u.i.y != 0 ? u.b.y : u.b.z; return r + a0 * F4(in.v5);) \
	X(3, float v0; float v1 NOPERSP; float v2;, \
	  float4 a0 = SEL(PX, F4(in.v2).xy); r *= u.i.y != 0 ? u.a : u.b; r += a0 * F4(in.v2); r *= w.a.y < w.b.x ? w.a : w.b; \
	  float4 a1 = SEL0(in.i, F4(in.v2).xy * F4(in.v2).zw); r += u.i.y != 0 ? F4(in.v0) : F4(0); r += w.a.y < w.b.x ? F4(in.v1) : F4(0); \
	  r += a1 * F4(in.v1); r.x += u.i.y != 0 ? u.b.y : u.b.z; return r + a0 * F4(in.v1) * F4(in.v2) + a1 * F4(in.v2);) \
	X(4, float v0; float2 v1; float v2 CENTROID; float4 v3 FLAT; float4 v4 NOPERSP;, \
	  float4 a0 = SEL(in.i, F4(in.v2).xy + in.v1.xyxy.xy); r.x += u.a.y < u.b.x ? u.b.y : u.b.z; r += a0 * F4(in.v2); \
	  r *= u.a.y < u.b.x ? in.v3 : F4(in.v0); float4 a1 = SEL(in.i, in.v1.xyxy.xy + F4(in.v2).xy); r.x += u.a.y < u.b.x ? v.b.y : v.b.z; \
	  r += u.a.y < u.b.x ? in.v4 : F4(0); r += a1 * in.v4; return r + a0 * in.v3 + a1 * in.v3;) \
	X(5, float2 v0 CENTROID; float2 v1 CENTROID; float4 v2; float v3; float2 v4;, \
	  float4 a0 = ARR(PX, in.v0.xyxy.xy * in.v1.xyxy.zw); r.yz *= v.a.x > 0.5f ? u.a.zw : u.b.zw; r += a0 * in.v2; float4 a1 = ARR(PX, in.v2.xy); \
	  r += v.a.x > 0.5f ? F4(in.v3) : F4(0); r *= v.a.x > 0.5f ? in.v0.xyxy : in.v4.xyxy; r += a1 * in.v4.xyxy; \
	  r.x += v.a.x > 0.5f ? w.b.y : w.b.z; return r + a0 * in.v2 + a1 * in.v4.xyxy;) \
	X(6, float3 v0; float v1 FLAT; float4 v2; float2 v3 CENTROID; float v4 NOPERSP; half4 v5 FLAT;, \
	  float4 a0 = SEL0(in.i, in.v3.xyxy.xy * F4(in.v1).zw); r.x += u.j.x < u.j.y ? u.b.y : u.b.z; r *= (u.i.z & 4) != 0 ? F4(in.v4) : in.v0.xyzx; \
	  r += a0 * in.v2; float4 a1 = SEL(in.i, F4(in.v1).xy); r += u.j.x < u.j.y ? in.v2 : F4(0); r += a1 * in.v2; \
	  r.x += (u.i.z & 4) != 0 ? v.b.y : v.b.z; return r + a0 * in.v0.xyzx * in.v3.xyxy + a1 * in.v3.xyxy * F4(in.v5);) \
	X(7, float4 v0 FLAT; float v1 CENTROID; float v2 CENTROID;, \
	  float4 a0 = ARR(in.i, in.v0.xy * in.v0.zw); r += u.a.y < u.b.x ? F4(in.v1) : F4(0); r.x += u.a.y < u.b.x ? v.b.y : v.b.z; r += a0 * in.v0; \
	  r *= u.a.y < u.b.x ? u.a : u.b; r *= u.a.y < u.b.x ? F4(in.v2) : in.v0; return r + a0 * in.v0 * in.v0;) \
	X(8, float4 v0 CENTROID; float v1 NOPERSP; float v2 NOPERSP; float4 v3 FLAT; float2 v4; float v5 CENTROID; float v6 FLAT;, \
	  float4 a0 = ARR(in.i, F4(in.v6).xy * F4(in.v6).zw); r += u.j.x < u.j.y ? F4(in.v2) : F4(0); r += a0 * in.v0; \
	  r.x += u.j.x < u.j.y ? u.b.y : u.b.z; return r + a0 * in.v0 * in.v4.xyxy;) \
	X(9, float v0 CENTROID; float4 v1; float3 v2;, \
	  float4 a0 = ONE(in.i, r.xy + in.v2.xyzx.xy); r *= u.a.x > 0.5f ? u.a : u.b; r += a0 * in.v1; r *= u.a.x > 0.5f ? in.v1 : F4(in.v0); \
	  float4 a1 = AB0(in.i, in.v2.xyzx.xy * in.v2.xyzx.zw); r.x += u.a.x > 0.5f ? u.b.y : u.b.z; if (a1.x < 0.4f) r += AB0(in.i, in.v2.xyzx.xy * in.v2.xyzx.zw); \
	  r.yz *= u.a.y < u.b.x ? u.a.zw : u.b.zw; return r + a0 * in.v2.xyzx + a1 * in.v1 * in.v1;) \
	X(10, float4 v0; float4 v1;, r = ARR(in.i, in.v0.xy) * in.v1; return r + in.v0;) \
	X(11, float4 v0; float4 v1;, r = AB(PX, in.v0.xy) * in.v1; return r + in.v0;) \
	X(12, float4 v0; float4 v1;, r = ONE(PX, in.v0.xy) * in.v1; return r + in.v0;) \
	X(13, float4 v0; float4 v1;, r = ARR(3, in.v0.xy) * in.v1; r += u.i.y != 0 ? in.v1 : F4(0); r.x += u.i.y != 0 ? u.b.y : u.b.z; return r + in.v0;)

// the bodies' names in C
#define CENTROID
#define NOPERSP
#define FLAT
#define F4(x) ((float4)(x))
#define PX px
#define ARR(ix, uv) ((void)(uv), colour((ix) & 7))
#define ARR0 ARR
#define SEL(ix, uv) ((void)(uv), colour((ix) & 1 ? 1 : 2))
#define SEL0 SEL
#define AB(ix, uv) ((void)(uv), colour((ix) & 15))
#define AB0 AB
#define ONE(ix, uv) ((void)(uv), colour(15 - ((ix) & 7)))
#define OVER static __attribute__((overloadable, unused)) void
OVER set(float *o, float4 c) { *o = c.x; }
OVER set(float2 *o, float4 c) { *o = c.xy; }
OVER set(float3 *o, float4 c) { *o = c.xyz; }
OVER set(float4 *o, float4 c) { *o = c; }
#define C_CASE(n, FIELDS, ...) \
	struct V##n { uint i; FIELDS }; \
	static float4 want##n(uint i, uint px, const float4 *c, U u, U v, U w) { \
		struct V##n in = { .i = i }; float4 r = F4(0); fill##n(&in, c); __VA_ARGS__ }
#define S1(o) set(&(o)->v0, c[0])
#define S2(o) S1(o), set(&(o)->v1, c[1])
#define S3(o) S2(o), set(&(o)->v2, c[2])
#define S4(o) S3(o), set(&(o)->v3, c[3])
#define S5(o) S4(o), set(&(o)->v4, c[4])
#define S6(o) S5(o), set(&(o)->v5, c[5])
#define S7(o) S6(o), set(&(o)->v6, c[6])
static const int kFields[] = { 4, 2, 6, 3, 5, 5, 6, 3, 7, 3, 2, 2, 2, 2 };
#define fill0(o, c) (S4(o))
#define fill1(o, c) (S2(o))
#define fill2(o, c) (S6(o))
#define fill3(o, c) (S3(o))
#define fill4(o, c) (S5(o))
#define fill5(o, c) (S5(o))
#define fill6(o, c) (S6(o))
#define fill7(o, c) (S3(o))
#define fill8(o, c) (S7(o))
#define fill9(o, c) (S3(o))
#define fill10(o, c) (S2(o))
#define fill11 fill10
#define fill12 fill10
#define fill13 fill10
#pragma clang diagnostic ignored "-Wunused-variable"
CASES(C_CASE)
#define WANT(n, ...) want##n,
static float4 (*const kWant[])(uint, uint, const float4 *, U, U, U) = { CASES(WANT) };

// and in Metal
#define TEXT(n, FIELDS, ...) { #FIELDS, #__VA_ARGS__ },
static const struct { const char *fields, *body; } kText[] = { CASES(TEXT) };
static NSString *const kPrelude = @"#include <metal_stdlib>\nusing namespace metal;\n"
	"#define CENTROID [[centroid_perspective]]\n#define NOPERSP [[center_no_perspective]]\n#define FLAT [[flat]]\n#define F4(x) float4(x)\n"
	"#define PX uint(in.p.x)\n"
	"#define ARR(ix, uv) t[(ix) & 7].sample(cs, uv)\n#define ARR0(ix, uv) t[(ix) & 7].sample(cs, uv, level(0))\n"
	"#define SEL(ix, uv) (((ix) & 1) ? t[1] : t[2]).sample(cs, uv)\n#define SEL0(ix, uv) (((ix) & 1) ? t[1] : t[2]).sample(cs, uv, level(0))\n"
	"#define AB(ix, uv) ab.t[(ix) & 15].sample(cs, uv)\n#define AB0(ix, uv) ab.t[(ix) & 15].sample(cs, uv, level(0))\n"
	"#define ONE(ix, uv) one[(ix) & 7].t.sample(one[(ix) & 7].s, uv)\n"
	"struct AB { array<texture2d<float>, 16> t [[id(0)]]; };\nstruct One { texture2d<float> t; sampler s; };\n"
	"struct U { float4 a, b; uint4 i; int4 j; };\nconstexpr sampler cs(filter::linear, mip_filter::linear);\n"
	"static void set(thread float &o, float4 c) { o = c.x; }\nstatic void set(thread float2 &o, float4 c) { o = c.xy; }\n"
	"static void set(thread float3 &o, float4 c) { o = c.xyz; }\nstatic void set(thread float4 &o, float4 c) { o = c; }\n"
	"static void set(thread half4 &o, float4 c) { o = half4(c); }\n";

static NSString *source(int n)
{
	NSMutableString *s = [NSMutableString stringWithFormat:@"%@struct V { float4 p [[position]]; uint i [[flat]]; %s };\n"
		"vertex V vs(uint id [[vertex_id]], uint strip [[instance_id]], constant float4 *c [[buffer(0)]], constant float &strips [[buffer(1)]]) {\n"
		"  V o; float2 q = float2(id & 1, id >> 1); q.x = (q.x + float(strip)) / strips; o.p = float4(q * 2 - 1, 0, 1); o.i = strip;\n", kPrelude, kText[n].fields];
	for (int k = 0; k < kFields[n]; k++)
		[s appendFormat:@"  set(o.v%d, c[%d]);\n", k, k];
	[s appendFormat:@"  return o; }\nfragment float4 fs(V in [[stage_in]], array<texture2d<float>, 8> t [[texture(0)]], constant AB &ab [[buffer(1)]],\n"
		"  const device One *one [[buffer(2)]], constant U &u [[buffer(3)]], constant U &v [[buffer(4)]], constant U &w [[buffer(5)]]) {\n"
		"  float4 r = F4(0); %s }\n", kText[n].body];
	return s;
}

int main(int argc, char **argv)
{
	const int all = sizeof kText / sizeof kText[0];
	const int first = argc > 1 ? atoi(argv[1]) : 0, last = argc > 2 ? atoi(argv[2]) : argc > 1 ? first : all - 1;
	if (first < 0 || last >= all || first > last)
		return fprintf(stderr, "cases 0 to %d\n", all - 1), 2;
	if (getenv("PROBE_SOURCE"))   // (the Metal functions alone, for a look at their machine code)
		return printf("%s", source(first).UTF8String), 0;
	alarm(30);
	id<MTLDevice> device = MTLCreateSystemDefaultDevice();
	id<MTLCommandQueue> queue = [device newCommandQueue];
	NSMutableArray<id<MTLTexture>> *textures = [NSMutableArray array];
	MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float width:4 height:4 mipmapped:NO];
	td.usage = MTLTextureUsageShaderRead;
	for (uint k = 0; k < kTextures; k++) {
		float4 texels[16];
		for (int i = 0; i < 16; i++) texels[i] = colour(k);
		id<MTLTexture> t = [device newTextureWithDescriptor:td];
		[t replaceRegion:MTLRegionMake2D(0, 0, 4, 4) mipmapLevel:0 withBytes:texels bytesPerRow:64];
		[textures addObject:t];
	}
	MTLSamplerDescriptor *sd = [MTLSamplerDescriptor new];
	sd.minFilter = sd.magFilter = MTLSamplerMinMagFilterLinear, sd.supportArgumentBuffers = YES;
	id<MTLSamplerState> sampler = [device newSamplerStateWithDescriptor:sd];
	struct { MTLResourceID t, s; } one[8];
	MTLResourceID ab[16];
	for (int k = 0; k < 16; k++) ab[k] = textures[k].gpuResourceID;
	for (int k = 0; k < 8; k++) one[k].t = textures[15 - k].gpuResourceID, one[k].s = sampler.gpuResourceID;
	const float4 c[7] = { { 0.5f, 0.25f, 0.75f, 1 }, { 1.5f, 0.5f, 2, 0.25f }, { 0.75f, 1.25f, 0.5f, 1 }, { 2, 1, 0.5f, 0.75f },
	                      { 1.25f, 0.375f, 1, 0.5f }, { 0.625f, 1, 1.75f, 0.5f }, { 1.125f, 0.875f, 0.25f, 1 } };
	const float strips = kStrips;
	int wrong = 0, cases = 0;
	for (int n = first; n <= last; n++) @autoreleasepool {
		cases++;
		NSError *error = nil;
		id<MTLLibrary> library = [device newLibraryWithSource:source(n) options:nil error:&error];
		MTLRenderPipelineDescriptor *pd = [MTLRenderPipelineDescriptor new];
		pd.vertexFunction = [library newFunctionWithName:@"vs"], pd.fragmentFunction = [library newFunctionWithName:@"fs"];
		pd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA32Float;
		id<MTLRenderPipelineState> pipeline = library ? [device newRenderPipelineStateWithDescriptor:pd error:&error] : nil;
		if (!pipeline) { printf("FAIL %2d: %s\n", n, error.localizedDescription.UTF8String), wrong++; continue; }
		uint bad = 0, untouched = 0;
		char where[200] = "";
		for (int side = 0; side < 2; side++) {   // every condition true, then false
			const U u = { { side ? 0.25f : 0.75f, side ? 2 : 0.5f, 1.5f, 0.5f }, { 1, 0.375f, 0.625f, 1.25f }, { 3, !side, side ? 3 : 4, 1 }, { side ? 7 : -7, 2, 0, 0 } };
			U v = u, w = u;
			v.b = u.b * 2, w.b = u.b * 1.5f, w.a = u.a + 0.125f;
			MTLTextureDescriptor *cd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float width:kWidth height:kHeight mipmapped:NO];
			cd.usage = MTLTextureUsageRenderTarget, cd.storageMode = MTLStorageModePrivate;
			id<MTLTexture> target = [device newTextureWithDescriptor:cd];
			id<MTLBuffer> pixels = [device newBufferWithLength:kWidth * kHeight * 16 options:MTLResourceStorageModeShared];
			MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
			pass.colorAttachments[0].texture = target;
			pass.colorAttachments[0].loadAction = MTLLoadActionClear, pass.colorAttachments[0].storeAction = MTLStoreActionStore;
			pass.colorAttachments[0].clearColor = MTLClearColorMake(-99, -99, -99, -99);
			id<MTLCommandBuffer> commands = [queue commandBuffer];
			id<MTLRenderCommandEncoder> e = [commands renderCommandEncoderWithDescriptor:pass];
			[e setRenderPipelineState:pipeline];
			[e setVertexBytes:c length:sizeof c atIndex:0], [e setVertexBytes:&strips length:4 atIndex:1];
			for (int k = 0; k < 8; k++) [e setFragmentTexture:textures[k] atIndex:k];
			for (id<MTLTexture> t in textures) [e useResource:t usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
			[e setFragmentBytes:ab length:sizeof ab atIndex:1], [e setFragmentBytes:one length:sizeof one atIndex:2];
			[e setFragmentBytes:&u length:sizeof u atIndex:3], [e setFragmentBytes:&v length:sizeof v atIndex:4], [e setFragmentBytes:&w length:sizeof w atIndex:5];
			[e drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4 instanceCount:kStrips];
			[e endEncoding];
			id<MTLBlitCommandEncoder> b = [commands blitCommandEncoder];
			[b copyFromTexture:target sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(kWidth, kHeight, 1)
			          toBuffer:pixels destinationOffset:0 destinationBytesPerRow:kWidth * 16 destinationBytesPerImage:kWidth * kHeight * 16];
			[b endEncoding];
			dispatch_semaphore_t done = dispatch_semaphore_create(0);
			[commands addCompletedHandler:^(id<MTLCommandBuffer> x) { dispatch_semaphore_signal(done); }];
			[commands commit];
			if (dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC))) return printf("FAIL %2d: no answer in 5 s\n", n), 1;
			if (commands.status != MTLCommandBufferStatusCompleted) return printf("FAIL %2d: %s\n", n, commands.error.localizedDescription.UTF8String), 1;
			const float4 *px = pixels.contents;
			for (uint i = 0; i < kWidth * kHeight; i++) {
				const uint x = i % kWidth;
				const float4 want = kWant[n](x * kStrips / kWidth, x, c, u, v, w), got = px[i];
				bool same = true;
				for (int k = 0; k < 4; k++) same &= fabsf(got[k] - want[k]) <= 2e-5f * (1 + fabsf(want[k]));
				untouched += got.x == -99 && got.w == -99;
				if (!same && !bad++)
					snprintf(where, sizeof where, ", first (%u, %u) conditions %s: %g %g %g %g, not %g %g %g %g", x, i / kWidth, side ? "false" : "true",
					         got.x, got.y, got.z, got.w, want.x, want.y, want.z, want.w);
			}
		}
		printf("%s %2d: %u of %u pixels wrong, %u never written%s\n", bad ? "FAIL" : "ok  ", n, bad, 2 * kWidth * kHeight, untouched, where);
		wrong += bad != 0;
	}
	printf("%d of %d cases wrong\n", wrong, cases);
	return wrong != 0;
}
