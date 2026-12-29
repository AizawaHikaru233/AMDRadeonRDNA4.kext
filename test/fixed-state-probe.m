// Fixed-function state against what an M5 draws: ./fixed-state-probe (a few seconds; "ok" lines, exits with the number of failures)
//   clang -arch x86_64 -arch arm64 -fobjc-arc -O2 test/fixed-state-probe.m -o fixed-state-probe -framework Foundation -framework Metal
// - a viewport that starts and ends inside pixels: its edges are rounded outward; a point centred past it is drawn as far as it reaches in
// - a fragment function with a second source, [[color(0), index(1)]]: ignored without blending or with blending that takes none; with it, an
//   equation of its own for alpha in formats of 8, 10 and 16 bits, and pixels whose neighbour is not covered
// - alpha to one: attachment 0's only, not the second source's; alpha to coverage of one sample: more than half
// - a shader's own depth and a depth bias go past the viewport's range, not past 0..1; between the range's ends where depths are clamped
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

static NSString *const kSource = @"#include <metal_stdlib>\n"
	"using namespace metal;\n"
	"constant bool points [[function_constant(0)]];\n"
	"struct V { float4 p [[position]]; float z; float size [[point_size, function_constant(points)]]; };\n"
	"vertex V vs(uint i [[vertex_id]], constant float4 *v [[buffer(0)]]) { V o; o.p = float4(v[i].xyz, 1); o.z = v[i].z; if (points) o.size = v[i].w; return o; }\n"
	"struct Two { float4 a [[color(0)]]; float4 b [[color(1)]]; };\n"
	"fragment Two two(constant float4 *c [[buffer(0)]]) { return { c[0], c[1] }; }\n"
	"struct Dual { float4 a [[color(0), index(0)]]; float4 b [[color(0), index(1)]]; };\n"
	"fragment Dual dual(constant float4 *c [[buffer(0)]]) { return { c[0], c[1] }; }\n"
	"struct Depth { float4 a [[color(0)]]; float z [[depth(any)]]; };\n"
	"fragment Depth depth(float4 p [[position]]) { return { 1, p.x / 32 - 0.5 }; }\n"
	"kernel void rd(texture2d<float> a [[texture(0)]], texture2d<float> b [[texture(1)]], depth2d<float> z [[texture(2)]], device float *o [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {\n"
	"	device float *q = o + (p.y * 64 + p.x) * 9; float4 x = a.read(p), y = b.read(p); for (int c = 0; c < 4; c++) { q[c] = x[c]; q[4 + c] = y[c]; } q[8] = z.read(p); }\n";

typedef struct {
	NSString *fragment;
	MTLPixelFormat format;
	NSUInteger samples;
	BOOL blends, alphaToOne, alphaToCoverage, clamps;
	MTLBlendFactor rgb[2], alpha[2];
	MTLBlendOperation alphaOp;
	MTLViewport viewport;       // width 0: the whole target
	float bias;
	MTLPrimitiveType type;
	NSUInteger count;
	const float *vertices;      // four floats each: x, y, z, the point's size
	float colour[8];
} State;

static id<MTLDevice> gDevice;
static id<MTLCommandQueue> gQueue;
static id<MTLLibrary> gLibrary;
static int gFailures;
static const float kClear[4] = { 0.2f, 0.4f, 0.6f, 0.8f };
static const float kWhole[16] = { -1, -1, 0.5, 1, 1, -1, 0.5, 1, -1, 1, 0.5, 1, 1, 1, 0.5, 1 };

static void check(BOOL right, NSString *what, NSString *got)
{
	printf("%s %s%s%s\n", right ? "ok  " : "FAIL", what.UTF8String, right ? "" : ": ", right ? "" : got.UTF8String);
	gFailures += !right;
}

// 64 x 64 pixels of nine floats: attachment 0, attachment 1, depth
static const float *draw(State s)
{
	NSError *error = nil;
	MTLFunctionConstantValues *constants = [MTLFunctionConstantValues new];
	const bool points = s.type == MTLPrimitiveTypePoint, second = [s.fragment isEqual:@"two"];
	[constants setConstantValue:&points type:MTLDataTypeBool atIndex:0];
	MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
	d.vertexFunction = [gLibrary newFunctionWithName:@"vs" constantValues:constants error:&error];
	d.fragmentFunction = [gLibrary newFunctionWithName:s.fragment];
	d.rasterSampleCount = s.samples;
	d.alphaToOneEnabled = s.alphaToOne;
	d.alphaToCoverageEnabled = s.alphaToCoverage;
	d.inputPrimitiveTopology = points ? MTLPrimitiveTopologyClassPoint : MTLPrimitiveTopologyClassTriangle;
	MTLRenderPipelineColorAttachmentDescriptor *a = d.colorAttachments[0];
	a.pixelFormat = s.format;
	a.blendingEnabled = s.blends;
	a.sourceRGBBlendFactor = s.rgb[0], a.destinationRGBBlendFactor = s.rgb[1];
	a.sourceAlphaBlendFactor = s.alpha[0], a.destinationAlphaBlendFactor = s.alpha[1], a.alphaBlendOperation = s.alphaOp;
	if (second)
		d.colorAttachments[1].pixelFormat = MTLPixelFormatRGBA32Float;
	d.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
	id<MTLRenderPipelineState> pipeline = [gDevice newRenderPipelineStateWithDescriptor:d error:&error];
	id<MTLComputePipelineState> read = [gDevice newComputePipelineStateWithFunction:[gLibrary newFunctionWithName:@"rd"] error:&error];
	if (!pipeline || !read) {
		printf("FAIL %s\n", error.description.UTF8String);
		exit(1);
	}
	MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor new];
	id<MTLTexture> kept[3];
	const MTLPixelFormat formats[3] = { s.format, MTLPixelFormatRGBA32Float, MTLPixelFormatDepth32Float };
	for (int i = 0; i < 3; i++) {
		MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:formats[i] width:64 height:64 mipmapped:NO];
		td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
		td.storageMode = MTLStorageModePrivate;
		kept[i] = [gDevice newTextureWithDescriptor:td];
		MTLRenderPassAttachmentDescriptor *at = i == 2 ? pass.depthAttachment : pass.colorAttachments[i];
		if (i == 1 && !second)
			continue;
		at.loadAction = MTLLoadActionClear;
		at.storeAction = MTLStoreActionStore;
		at.texture = kept[i];
		if (s.samples > 1) {
			td.textureType = MTLTextureType2DMultisample;
			td.sampleCount = s.samples;
			at.texture = [gDevice newTextureWithDescriptor:td];
			at.resolveTexture = kept[i];
			at.storeAction = MTLStoreActionMultisampleResolve;
		}
	}
	pass.colorAttachments[0].clearColor = pass.colorAttachments[1].clearColor = MTLClearColorMake(kClear[0], kClear[1], kClear[2], kClear[3]);
	pass.depthAttachment.clearDepth = 1;
	MTLDepthStencilDescriptor *dd = [MTLDepthStencilDescriptor new];
	dd.depthCompareFunction = MTLCompareFunctionAlways;
	dd.depthWriteEnabled = YES;
	id<MTLBuffer> out = [gDevice newBufferWithLength:64 * 64 * 36 options:MTLResourceStorageModeShared];
	id<MTLCommandBuffer> cb = [gQueue commandBuffer];
	id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:pass];
	[e setRenderPipelineState:pipeline];
	[e setDepthStencilState:[gDevice newDepthStencilStateWithDescriptor:dd]];
	if (s.viewport.width)
		[e setViewport:s.viewport];
	[e setDepthClipMode:s.clamps ? MTLDepthClipModeClamp : MTLDepthClipModeClip];
	[e setDepthBias:s.bias slopeScale:0 clamp:0];
	[e setVertexBytes:s.vertices length:s.count * 16 atIndex:0];
	[e setFragmentBytes:s.colour length:sizeof s.colour atIndex:0];
	[e drawPrimitives:s.type vertexStart:0 vertexCount:s.count];
	[e endEncoding];
	id<MTLComputeCommandEncoder> c = [cb computeCommandEncoder];
	[c setComputePipelineState:read];
	[c setTextures:kept withRange:NSMakeRange(0, 3)];
	[c setBuffer:out offset:0 atIndex:0];
	[c dispatchThreads:MTLSizeMake(64, 64, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
	[c endEncoding];
	[cb commit];
	[cb waitUntilCompleted];
	static id<MTLBuffer> last;
	last = out;
	return out.contents;
}

static BOOL near(float a, float b, float by) { return fabsf(a - b) <= by; }

// Which pixels a white draw covers: x0, y0, x1, y1, and whether it is all of that rectangle
static NSString *covered(const float *o)
{
	int x0 = 64, y0 = 64, x1 = 0, y1 = 0, n = 0;
	for (int y = 0; y < 64; y++)
		for (int x = 0; x < 64; x++)
			if (o[(y * 64 + x) * 9] > 0.9f)
				x0 = MIN(x0, x), y0 = MIN(y0, y), x1 = MAX(x1, x + 1), y1 = MAX(y1, y + 1), n++;
	return [NSString stringWithFormat:@"%d,%d to %d,%d%s", x0, y0, x1, y1, n == (x1 - x0) * (y1 - y0) ? "" : " with holes"];
}

int main(void)
{
	@autoreleasepool {
		gDevice = MTLCreateSystemDefaultDevice();
		gQueue = [gDevice newCommandQueue];
		NSError *error = nil;
		gLibrary = [gDevice newLibraryWithSource:kSource options:nil error:&error];
		if (!gLibrary)
			return printf("FAIL %s\n", error.description.UTF8String), 1;
		const State plain = { .fragment = @"two", .format = MTLPixelFormatRGBA32Float, .samples = 1, .type = MTLPrimitiveTypeTriangleStrip, .count = 4,
			                  .vertices = kWhole, .rgb = { MTLBlendFactorOne }, .alpha = { MTLBlendFactorOne }, .colour = { 1, 1, 1, 1, 1, 1, 1, 1 } };

		// (larger than the viewport, as nothing else shows where that ends)
		static const float large[16] = { -3, -3, 0.5, 1, 3, -3, 0.5, 1, -3, 3, 0.5, 1, 3, 3, 0.5, 1 };
		static const float past[4] = { 0, 1.1f, 0.5, 8 }, inside[4] = { 0.8f, 0, 0.5, 8 };
		State s = plain;
		s.viewport = (MTLViewport){ 2.75, 5.75, 40.5, 20.5, 0, 1 };
		s.vertices = large;
		NSString *got = covered(draw(s));
		check([got isEqual:@"2,5 to 44,27"], @"a viewport's edges inside pixels", got);
		s.type = MTLPrimitiveTypePoint, s.count = 1;
		s.viewport = (MTLViewport){ 16, 20, 20, 20, 0, 1 };
		s.vertices = past;   // its centre a pixel above the viewport, 26 by 19
		got = covered(draw(s));
		check([got isEqual:@"22,20 to 30,23"], @"a point centred past the viewport", got);
		s.vertices = inside;   // 34 by 30: past the right edge, 36
		got = covered(draw(s));
		check([got isEqual:@"30,26 to 36,34"], @"a point that reaches past the viewport", got);

		const MTLPixelFormat formats[] = { MTLPixelFormatRGBA8Unorm, MTLPixelFormatBGRA8Unorm, MTLPixelFormatRGB10A2Unorm, MTLPixelFormatBGR10A2Unorm, MTLPixelFormatRGBA16Float };
		static const float triangle[12] = { -0.9f, -0.8f, 0.5, 1, 0.7f, 0.1f, 0.5, 1, -0.2f, 0.9f, 0.5, 1 };
		for (int f = 0; f < 5; f++)
			for (int k = 0; k < 6; k++) {
				static const char *const names[] = { "without blending", "blended by the first only", "the smaller, its factors not taken", "colour by the second, alpha replaced",
					                                 "colour by the second, alpha kept", "alpha by the second" };
				s = plain;
				s.fragment = @"dual";
				s.format = formats[f];
				s.type = MTLPrimitiveTypeTriangle, s.count = 3, s.vertices = triangle;
				const float a[4] = { 0.1f, 0.2f, 0.3f, 1 }, b[4] = { 0.5f, 0.6f, 0.7f, 0.34f };
				memcpy(s.colour, a, 16), memcpy(s.colour + 4, b, 16);
				s.blends = k > 0;
				float want[4];
				const float *d = kClear;
				if (k == 1)
					s.rgb[1] = s.alpha[1] = MTLBlendFactorOne;
				if (k == 2)
					s.rgb[1] = MTLBlendFactorZero, s.alpha[0] = s.alpha[1] = MTLBlendFactorSource1Alpha, s.alphaOp = MTLBlendOperationMin;
				if (k == 3 || k == 4)
					s.rgb[1] = MTLBlendFactorSource1Color, s.alpha[0] = k == 3 ? MTLBlendFactorOne : MTLBlendFactorZero, s.alpha[1] = k == 3 ? MTLBlendFactorZero : MTLBlendFactorOne;
				if (k == 5)
					s.alpha[0] = MTLBlendFactorSource1Alpha;
				for (int c = 0; c < 3; c++)
					want[c] = k == 1 ? a[c] + d[c] : k == 3 || k == 4 ? a[c] + d[c] * b[c] : a[c];
				const float held = f == 2 || f == 3 ? 2 / 3.f : d[3];   // (the clear in two bits)
				want[3] = k == 2 || k == 4 ? held : k == 5 ? b[3] : f < 4 || k != 1 ? 1 : 1 + d[3];
				const float *o = draw(s);
				int covers = 0, wrong = 0;
				float bad[4] = {};
				for (int i = 0; i < 64 * 64; i++, o += 9) {
					if (near(o[0], d[0], 0.005f) && near(o[1], d[1], 0.005f) && near(o[2], d[2], 0.005f))
						continue;   // (not covered)
					covers++;
					BOOL right = YES;
					for (int c = 0; c < 4; c++)
						right &= near(o[c], want[c], 0.0065f + (c == 3 && (f == 2 || f == 3) ? 0.01f : 0));
					if (!right && !wrong++)
						memcpy(bad, o, 16);
				}
				check(!wrong && covers > 700, [NSString stringWithFormat:@"a second source, %s, format %lu", names[k], (unsigned long)formats[f]],
				      [NSString stringWithFormat:@"%d of %d pixels, the first %.3f %.3f %.3f %.3f, not %.3f %.3f %.3f %.3f", wrong, covers, bad[0], bad[1], bad[2], bad[3], want[0], want[1], want[2], want[3]]);
			}

		s = plain;
		s.alphaToOne = YES;
		for (int c = 0; c < 8; c++)
			s.colour[c] = c < 4 ? 0.25f : 0.375f;
		for (s.samples = 1; s.samples <= 4; s.samples *= 4) {
			const float *o = draw(s) + (30 * 64 + 30) * 9;
			check(near(o[0], 0.25f, 0.001f) && o[3] == 1 && near(o[7], 0.375f, 0.001f), [NSString stringWithFormat:@"alpha to one, %lu sample(s): attachment 0's", (unsigned long)s.samples],
			      [NSString stringWithFormat:@"%.3f and %.3f", o[3], o[7]]);
		}
		s.samples = 1, s.alphaToOne = NO, s.alphaToCoverage = YES;
		for (int k = 0; k < 2; k++) {
			s.colour[3] = 0.5f + k / 1024.f;
			check((draw(s)[(30 * 64 + 30) * 9] == 0.25f) == k, [NSString stringWithFormat:@"alpha to coverage of one sample, alpha %g: %s", s.colour[3], k ? "kept" : "dropped"], @"not so");
		}
		s.alphaToCoverage = NO, s.alphaToOne = YES;
		s.samples = 4, s.fragment = @"dual", s.format = MTLPixelFormatRGBA16Float, s.blends = YES;
		s.rgb[0] = s.alpha[0] = MTLBlendFactorZero, s.rgb[1] = s.alpha[1] = MTLBlendFactorSource1Alpha;
		const float *o = draw(s) + (30 * 64 + 30) * 9;
		check(near(o[3], 0.3f, 0.001f), @"alpha to one leaves the second source's", [NSString stringWithFormat:@"%.3f, not 0.300", o[3]]);

		for (int clamps = 0; clamps < 2; clamps++) {
			s = plain;
			s.clamps = clamps;
			s.fragment = @"depth";
			s.viewport = (MTLViewport){ 0, 0, 64, 64, 0.2, 0.8 };
			const float low = clamps ? 0.2f : 0, high = clamps ? 0.8f : 1;
			o = draw(s) + 30 * 64 * 9;
			const float z[4] = { o[2 * 9 + 8], o[21 * 9 + 8], o[45 * 9 + 8], o[60 * 9 + 8] };   // (the shader's: -0.42, 0.17, 0.92, 1.39)
			check(near(z[0], low, 1e-5f) && near(z[1], clamps ? 0.2f : 0.171875f, 1e-5f) && near(z[2], clamps ? 0.8f : 0.921875f, 1e-5f) && near(z[3], high, 1e-5f),
			      [NSString stringWithFormat:@"a shader's depth past the viewport's range, %s", clamps ? "clamped to it" : "kept"], [NSString stringWithFormat:@"%.4f %.4f %.4f %.4f", z[0], z[1], z[2], z[3]]);
			s.fragment = @"two";
			s.bias = 6e6f;   // 0.5 is drawn at 0.5; the unit there 2^-24 or 2^-23
			const float biased = draw(s)[(30 * 64 + 30) * 9 + 8];
			check(clamps ? near(biased, 0.8f, 1e-5f) : biased > 0.8001f && biased <= 1, [NSString stringWithFormat:@"a depth bias past the viewport's range, %s", clamps ? "clamped to it" : "kept"],
			      [NSString stringWithFormat:@"%.4f", biased]);
		}
		printf("%d failure(s) on %s\n", gFailures, gDevice.name.UTF8String);
	}
	return gFailures;
}
