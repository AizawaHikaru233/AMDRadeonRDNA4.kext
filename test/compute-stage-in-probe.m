// Kernels with a [[stage_in]]: every attribute format, step function, stride, index type and region against the CPU, what must be refused, and
// a vertex shader run as a kernel the way MoltenVK does it before tessellation.
//   clang -fobjc-arc -framework Metal -framework Foundation test/compute-stage-in-probe.m -o compute-stage-in-probe
//   compute-stage-in-probe [first [last]]
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

static NSString *const kSource = @"#include <metal_stdlib>\nusing namespace metal;\n"
"#define ONE(name, T, O, wide) struct S_##name { T a [[attribute(0)]]; };\\\n"
"kernel void name(S_##name in [[stage_in]], device O *out [[buffer(0)]], uint2 at [[thread_position_in_grid]], uint2 n [[threads_per_grid]]) { out[at.y * n.x + at.x] = wide; }\n"
"ONE(asFloat, float4, float4, in.a) ONE(asHalf, half4, float4, float4(in.a)) ONE(asInt, int4, int4, in.a) ONE(asUint, uint4, uint4, in.a)\n"
"ONE(asShort, short4, int4, int4(in.a)) ONE(asUshort, ushort4, uint4, uint4(in.a)) ONE(asChar, char4, int4, int4(in.a)) ONE(asUchar, uchar4, uint4, uint4(in.a))\n"
"ONE(asFloat1, float, float4, float4(in.a, 5, 6, 7)) ONE(asFloat2, float2, float4, float4(in.a, 6, 7)) ONE(asFloat3, float3, float4, float4(in.a, 7))\n"
"ONE(asInt1, int, int4, int4(in.a, 5, 6, 7)) ONE(asUshort2, ushort2, uint4, uint4(uint2(in.a), 6, 7))\n"
"struct Two { float4 a [[attribute(0)]]; float4 b [[attribute(1)]]; };\n"
"kernel void two(Two in [[stage_in]], device float4 *out [[buffer(0)]], uint3 at [[thread_position_in_grid]], uint3 n [[threads_per_grid]]) {\n"
"  const uint i = (at.z * n.y + at.y) * n.x + at.x; out[2 * i] = in.a; out[2 * i + 1] = in.b; }\n"
"struct Far { float2 a [[attribute(7)]]; uint b [[attribute(30)]]; };\n"
"kernel void farther(Far in [[stage_in]], device float4 *out [[buffer(3)]], uint at [[thread_position_in_grid]]) { out[at] = float4(in.a, float(in.b), 9); }\n"
"kernel void region(Two in [[stage_in]], device float4 *out [[buffer(0)]], uint3 at [[thread_position_in_grid]], uint3 n [[threads_per_grid]], uint3 size [[grid_size]], uint3 origin [[grid_origin]]) {\n"
"  const uint i = at.y * n.x + at.x; out[2 * i] = float4(in.a.x, in.b.x, as_type<float>(size.x), as_type<float>(size.y));\n"
"  out[2 * i + 1] = float4(as_type<float>(size.z), as_type<float>(origin.x), as_type<float>(origin.y), as_type<float>(origin.z)); }\n"
"kernel void sizes(device uint *out [[buffer(0)]], uint at [[thread_index_in_threadgroup]], ushort3 size [[grid_size]], ushort3 origin [[grid_origin]]) {\n"
"  if (!at) { out[0] = size.x; out[1] = size.y; out[2] = size.z; out[3] = origin.x; out[4] = origin.y; out[5] = origin.z; } }\n"
"constant bool colour [[function_constant(0)]];\n"
"struct Maybe { float4 a [[attribute(0)]]; float4 b [[attribute(1), function_constant(colour)]]; };\n"
"kernel void maybe(Maybe in [[stage_in]], device float4 *out [[buffer(0)]], uint at [[thread_position_in_grid]]) { out[at] = colour ? in.a + in.b : in.a; }\n"
"kernel void fill(device uint *region [[buffer(0)]], device uint *groups [[buffer(1)]], constant uint *what [[buffer(2)]], uint at [[thread_position_in_grid]]) {\n"
"  if (at < 6) region[at] = what[at]; else groups[at - 6] = what[at]; }\n"
// as SPIRV-Cross writes a vertex shader that runs before a tessellation control shader
"struct main0_out { float3 vColor; float4 gl_Position; };\n"
"struct main0_in { float3 inPos [[attribute(0)]]; float3 inColor [[attribute(1)]]; float2 inShift [[attribute(2)]]; };\n"
"struct UBO { float4x4 mvp; };\n"
"#define STAGE(name, outside) kernel void name(main0_in in [[stage_in]], constant UBO& ubo [[buffer(0)]], uint3 gl_GlobalInvocationID [[thread_position_in_grid]], uint3 spvStageInputSize [[grid_size]], device main0_out* spvOut [[buffer(28)]]) {\\\n"
"  device main0_out& out = spvOut[gl_GlobalInvocationID.y * spvStageInputSize.x + gl_GlobalInvocationID.x];\\\n"
"  if (outside) return;\\\n"
"  out.gl_Position = ubo.mvp * float4(in.inPos + float3(in.inShift, 0), 1); out.vColor = in.inColor; }\n"
"STAGE(main0, any(gl_GlobalInvocationID >= spvStageInputSize))\n"
"STAGE(byParts, gl_GlobalInvocationID.x >= spvStageInputSize.x || gl_GlobalInvocationID.y >= spvStageInputSize.y)\n"
"kernel void control(device const main0_out *gl_in [[buffer(28)]], device float4 *out [[buffer(1)]], uint at [[thread_position_in_grid]]) {\n"
"  float4 s = 0; for (uint k = 0; k < 3; k++) s += gl_in[3 * at + k].gl_Position + float4(gl_in[3 * at + k].vColor, 0); out[at] = s; }\n";

static id<MTLDevice> gDevice;
static id<MTLCommandQueue> gQueue;
static id<MTLLibrary> gLibrary;
static NSString *gWhy;   // what the running case found first

static void bad(NSString *format, ...) NS_FORMAT_FUNCTION(1, 2);
static void bad(NSString *format, ...)
{
	va_list list;
	va_start(list, format);
	if (!gWhy)
		gWhy = [[NSString alloc] initWithFormat:format arguments:list];
	va_end(list);
}

static BOOL finish(id<MTLCommandBuffer> cb)
{
	dispatch_semaphore_t done = dispatch_semaphore_create(0);
	[cb addCompletedHandler:^(id<MTLCommandBuffer> b) { (void)b; dispatch_semaphore_signal(done); }];
	[cb commit];
	if (dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 10 * NSEC_PER_SEC))) {
		printf("a command buffer did not finish within 10 s: stopped\n");
		exit(1);
	}
	if (cb.status != MTLCommandBufferStatusCompleted)
		bad(@"a command buffer failed: %@", cb.error.localizedDescription);
	return cb.status == MTLCommandBufferStatusCompleted;
}

// ---- the CPU's side

enum Kind { U8, S8, U8N, S8N, U16, S16, U16N, S16N, F16, F32, S32, U32, BGRA };
static const int kBytes[] = { 1, 1, 1, 1, 2, 2, 2, 2, 2, 4, 4, 4, 1 };
typedef struct { MTLAttributeFormat format; enum Kind kind; int parts; const char *name; } Format;
#define F(f, k, n) { MTLAttributeFormat##f, k, n, #f }
static const Format kFormats[] = {
	F(UChar, U8, 1), F(UChar2, U8, 2), F(UChar3, U8, 3), F(UChar4, U8, 4), F(Char, S8, 1), F(Char2, S8, 2), F(Char3, S8, 3), F(Char4, S8, 4),
	F(UCharNormalized, U8N, 1), F(UChar2Normalized, U8N, 2), F(UChar3Normalized, U8N, 3), F(UChar4Normalized, U8N, 4),
	F(CharNormalized, S8N, 1), F(Char2Normalized, S8N, 2), F(Char3Normalized, S8N, 3), F(Char4Normalized, S8N, 4), F(UChar4Normalized_BGRA, BGRA, 4),
	F(UShort, U16, 1), F(UShort2, U16, 2), F(UShort3, U16, 3), F(UShort4, U16, 4), F(Short, S16, 1), F(Short2, S16, 2), F(Short3, S16, 3), F(Short4, S16, 4),
	F(UShortNormalized, U16N, 1), F(UShort2Normalized, U16N, 2), F(UShort3Normalized, U16N, 3), F(UShort4Normalized, U16N, 4),
	F(ShortNormalized, S16N, 1), F(Short2Normalized, S16N, 2), F(Short3Normalized, S16N, 3), F(Short4Normalized, S16N, 4),
	F(Half, F16, 1), F(Half2, F16, 2), F(Half3, F16, 3), F(Half4, F16, 4), F(Float, F32, 1), F(Float2, F32, 2), F(Float3, F32, 3), F(Float4, F32, 4),
	F(Int, S32, 1), F(Int2, S32, 2), F(Int3, S32, 3), F(Int4, S32, 4), F(UInt, U32, 1), F(UInt2, U32, 2), F(UInt3, U32, 3), F(UInt4, U32, 4),
};
enum { kFormatCount = sizeof kFormats / sizeof kFormats[0] };

static BOOL isInteger(enum Kind k) { return k == U8 || k == S8 || k == U16 || k == S16 || k == S32 || k == U32; }
static BOOL isSigned(enum Kind k) { return k == S8 || k == S16 || k == S32; }

static float halfValue(uint16_t h)   // (finite ones)
{
	const int e = h >> 10 & 31, m = h & 1023;
	const float v = e ? ldexpf(1024 + m, e - 25) : ldexpf(m, -24);
	return h >> 15 ? -v : v;
}

// The attribute at p as four numbers; the bits of an int4 for an integer format
static void decode(const Format *f, const uint8_t *p, float out[4])
{
	int32_t whole[4] = { 0, 0, 0, 1 };
	float v[4] = { 0, 0, 0, 1 };
	for (int c = 0; c < f->parts; c++) {
		const uint8_t *q = p + c * kBytes[f->kind];
		uint16_t s;
		int32_t w;
		memcpy(&s, q, kBytes[f->kind] >= 2 ? 2 : 1);
		if (kBytes[f->kind] == 4)
			memcpy(&w, q, 4);
		switch (f->kind) {
		case U8: whole[c] = *q; break;
		case S8: whole[c] = (int8_t)*q; break;
		case U16: whole[c] = s; break;
		case S16: whole[c] = (int16_t)s; break;
		case S32: case U32: whole[c] = w; break;
		case U8N: case BGRA: v[c] = *q / 255.0f; break;
		case S8N: v[c] = fmaxf((int8_t)*q / 127.0f, -1); break;
		case U16N: v[c] = s / 65535.0f; break;
		case S16N: v[c] = fmaxf((int16_t)s / 32767.0f, -1); break;
		case F16: v[c] = halfValue(s); break;
		case F32: memcpy(&v[c], q, 4); break;
		}
	}
	if (f->kind == BGRA) {
		const float b = v[0];
		v[0] = v[2], v[2] = b;
	}
	memcpy(out, isInteger(f->kind) ? (const void *)whole : v, 16);
}

// tolerance 0: the same bits (small whole numbers seen as floats all lie within any tolerance of each other)
static BOOL near(float a, float b, float tolerance) { return !memcmp(&a, &b, 4) || (tolerance && fabsf(a - b) <= tolerance * fmaxf(1, fabsf(b))); }

static uint32_t gSeed = 1;
static uint32_t any32(void) { return gSeed = gSeed * 1664525 + 1013904223, gSeed >> 7 ^ gSeed << 13; }
static void fillAny(uint8_t *p, size_t bytes, enum Kind kind)
{
	for (size_t i = 0; i < bytes; i++)
		p[i] = (uint8_t)(any32() >> 9);
	if (kind == F16)   // neither infinite nor NaN
		for (size_t i = 0; i + 2 <= bytes; i += 2)
			if ((p[i + 1] & 0x7c) == 0x7c)
				p[i + 1] &= 0xbf;
	if (kind == F32)
		for (size_t i = 0; i + 4 <= bytes; i += 4) {
			const float v = (int32_t)any32() / 65536.0f;
			memcpy(p + i, &v, 4);
		}
}

// The element Metal's vertex fetch for kernels takes for the thread x, y
typedef struct { uint32_t origin[3], size[3]; } Region;
static uint32_t element(MTLStepFunction step, uint32_t rate, uint32_t x, uint32_t y, const Region *r, uint32_t (^index)(uint32_t))
{
	if (step == MTLStepFunctionConstant)
		return 0;
	const int d = step == MTLStepFunctionThreadPositionInGridY || step == MTLStepFunctionThreadPositionInGridYIndexed;
	uint32_t p = (d ? y : x) / (rate > 1 ? rate : 1);
	if (r && r->size[d] && p >= r->size[d])
		p = r->size[d] - 1;
	if (step == MTLStepFunctionThreadPositionInGridXIndexed || step == MTLStepFunctionThreadPositionInGridYIndexed)
		p = index(p);
	return p + (r ? r->origin[d] : 0);
}

// ---- pipelines

static void attribute(MTLStageInputOutputDescriptor *d, int i, MTLAttributeFormat f, NSUInteger offset, NSUInteger buffer)
{
	d.attributes[i].format = f, d.attributes[i].offset = offset, d.attributes[i].bufferIndex = buffer;
}
static void layout(MTLStageInputOutputDescriptor *d, NSUInteger buffer, NSUInteger stride, MTLStepFunction step, NSUInteger rate)
{
	d.layouts[buffer].stride = stride, d.layouts[buffer].stepFunction = step, d.layouts[buffer].stepRate = rate;
}
static id<MTLFunction> function(NSString *name) { return [gLibrary newFunctionWithName:name]; }
static MTLComputePipelineDescriptor *described(id<MTLFunction> f, MTLStageInputOutputDescriptor *in)
{
	MTLComputePipelineDescriptor *d = [MTLComputePipelineDescriptor new];
	d.computeFunction = f, d.stageInputDescriptor = in;
	return d;
}
static id<MTLComputePipelineState> made(NSString *name, MTLStageInputOutputDescriptor *in)
{
	NSError *error = nil;
	id<MTLComputePipelineState> p = [gDevice newComputePipelineStateWithDescriptor:described(function(name), in) options:MTLPipelineOptionNone reflection:nil error:&error];
	if (!p)
		bad(@"no pipeline of %@: %@", name, error.localizedDescription);
	return p;
}
static id<MTLBuffer> shared(const void *bytes, NSUInteger length)
{
	id<MTLBuffer> b = [gDevice newBufferWithLength:length options:MTLResourceStorageModeShared];
	bytes ? memcpy(b.contents, bytes, length) : memset(b.contents, 0xa5, length);
	return b;
}
static void compareWithin(float tolerance, id<MTLBuffer> out, NSUInteger count, NSString *what, void (^want)(NSUInteger i, float v[4]))
{
	const float *got = out.contents;
	for (NSUInteger i = 0; i < count; i++) {
		float v[4];
		want(i, v);
		for (int c = 0; c < 4; c++)
			if (!near(got[4 * i + c], v[c], tolerance)) {
				uint32_t g, w;
				memcpy(&g, got + 4 * i + c, 4), memcpy(&w, v + c, 4);
				return bad(@"%@: %lu.%d is %g (0x%x), not %g (0x%x)", what, (unsigned long)i, c, got[4 * i + c], g, v[c], w);
			}
	}
}

static void compare(id<MTLBuffer> out, NSUInteger count, NSString *what, void (^want)(NSUInteger i, float v[4])) { compareWithin(0, out, count, what, want); }

// Vertices of two float4: {n, n + 1/4, n + 1/2, n + 3/4} and the same negated, with element n = its number
static id<MTLBuffer> vertices(uint32_t count)
{
	id<MTLBuffer> b = shared(NULL, count * 32);
	float *f = b.contents;
	for (uint32_t n = 0; n < count; n++)
		for (int c = 0; c < 4; c++)
			f[8 * n + c] = n + 0.25f * c, f[8 * n + 4 + c] = -(n + 0.25f * c);
	return b;
}
static void vertexOf(uint32_t n, BOOL second, float v[4])
{
	for (int c = 0; c < 4; c++)
		v[c] = second ? -(n + 0.25f * c) : n + 0.25f * c;
}

// `two` over a grid: attribute 0 from buffer 1, attribute 1 from buffer 2, both `vertices`
static void twoSteps(NSString *what, MTLStepFunction s0, uint32_t rate0, MTLStepFunction s1, uint32_t rate1, MTLSize grid, const Region *region, id<MTLBuffer> indices,
                     NSUInteger indexOffset, MTLIndexType type)
{
	enum { kVertices = 256 };
	MTLStageInputOutputDescriptor *in = [MTLStageInputOutputDescriptor stageInputOutputDescriptor];
	attribute(in, 0, MTLAttributeFormatFloat4, 0, 1), attribute(in, 1, MTLAttributeFormatFloat4, 16, 2);
	layout(in, 1, 32, s0, rate0), layout(in, 2, 32, s1, rate1);
	in.indexType = type, in.indexBufferIndex = 9;
	id<MTLComputePipelineState> p = made(@"two", in);
	if (!p)
		return;
	id<MTLBuffer> from = vertices(kVertices), out = shared(NULL, grid.width * grid.height * grid.depth * 32);
	id<MTLCommandBuffer> cb = [gQueue commandBuffer];
	id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
	[e setComputePipelineState:p];
	[e setBuffer:out offset:0 atIndex:0];
	[e setBuffer:from offset:0 atIndex:1];
	[e setBuffer:from offset:0 atIndex:2];
	if (indices)
		[e setBuffer:indices offset:indexOffset atIndex:9];
	if (region)
		[e setStageInRegion:MTLRegionMake3D(region->origin[0], region->origin[1], region->origin[2], region->size[0], region->size[1], region->size[2])];
	[e dispatchThreads:grid threadsPerThreadgroup:MTLSizeMake(8, 4, 1)];
	[e endEncoding];
	if (!finish(cb))
		return;
	const uint8_t *ip = (const uint8_t *)indices.contents + indexOffset;
	compare(out, grid.width * grid.height * grid.depth * 2, what, ^(NSUInteger i, float v[4]) {
		const uint32_t x = (uint32_t)(i / 2 % grid.width), y = (uint32_t)(i / 2 / grid.width % grid.height);
		const uint32_t n = element(i & 1 ? s1 : s0, i & 1 ? rate1 : rate0, x, y, region, ^uint32_t(uint32_t k) {
			return type == MTLIndexTypeUInt16 ? ((const uint16_t *)ip)[k] : ((const uint32_t *)ip)[k];
		});
		vertexOf(n, i & 1, v);
	});
}

// ---- the cases

static void refused(NSString *what, id<MTLFunction> f, MTLStageInputOutputDescriptor *in)
{
	NSError *error = nil;
	id<MTLComputePipelineState> p = [gDevice newComputePipelineStateWithDescriptor:described(f, in) options:MTLPipelineOptionNone reflection:nil error:&error];
	if (p || !error.localizedDescription.length)
		bad(@"%@: %s", what, p ? "a pipeline" : "refused without an error");
	__block BOOL ok = NO;
	dispatch_semaphore_t done = dispatch_semaphore_create(0);
	[gDevice newComputePipelineStateWithDescriptor:described(f, in) options:MTLPipelineOptionNone completionHandler:^(id<MTLComputePipelineState> s, MTLComputePipelineReflection *r, NSError *why) {
		(void)r;
		ok = !s && why;
		dispatch_semaphore_signal(done);
	}];
	if (dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 10 * NSEC_PER_SEC)) || !ok)
		bad(@"%@: not refused when made asynchronously", what);
}

static void refusals(void)
{
	MTLStageInputOutputDescriptor *(^good)(void) = ^{
		MTLStageInputOutputDescriptor *in = [MTLStageInputOutputDescriptor stageInputOutputDescriptor];
		attribute(in, 0, MTLAttributeFormatFloat4, 0, 1), attribute(in, 1, MTLAttributeFormatFloat4, 16, 1);
		layout(in, 1, 32, MTLStepFunctionThreadPositionInGridX, 1);
		return in;
	};
	id<MTLFunction> two = function(@"two");
	NSError *error = nil;
	if ([gDevice newComputePipelineStateWithFunction:two error:&error] || !error)
		bad(@"a pipeline from the function alone was not refused");
	refused(@"no descriptor", two, nil);
	refused(@"an empty descriptor", two, [MTLStageInputOutputDescriptor stageInputOutputDescriptor]);
	MTLStageInputOutputDescriptor *in = good();
	in.attributes[1].format = MTLAttributeFormatInvalid;
	refused(@"attribute 1 missing", two, in);
	for (NSUInteger s = MTLStepFunctionPerVertex; s <= MTLStepFunctionPerPatchControlPoint; s++) {
		in = good();
		in.layouts[1].stepFunction = (MTLStepFunction)s;
		refused([NSString stringWithFormat:@"the vertex step function %lu", (unsigned long)s], two, in);
	}
	in = good();
	attribute(in, 0, MTLAttributeFormatInt4, 0, 1);
	refused(@"an integer format for a float4", two, in);
	in = good();
	refused(@"a float format for an int4", function(@"asInt"), in);
	attribute(in, 0, MTLAttributeFormatUChar4Normalized, 0, 1);
	refused(@"a normalized format for a uint4", function(@"asUint"), in);
	// not refused: more attributes than the function has, and layouts nothing uses left as they are made
	in = good();
	attribute(in, 5, MTLAttributeFormatFloat, 0, 4);
	if (!made(@"two", in))
		return;
	made(@"asFloat", good());
	in = good();
	attribute(in, 7, MTLAttributeFormatFloat2, 0, 1), attribute(in, 30, MTLAttributeFormatUInt, 0, 1), attribute(in, 9, MTLAttributeFormatFloat, 0, 4);
	made(@"farther", in);
}

static void formats(void)
{
	enum { kGrid = 64 };
	NSString *const kernels[][3] = { { @"asFloat", @"asInt", @"asUint" }, { @"asHalf", @"asShort", @"asUshort" }, { @"asHalf", @"asChar", @"asUchar" } };
	for (int round = 0; round < 3; round++) {   // into 32-bit parts, 16-bit and 8-bit ones
		id<MTLCommandBuffer> cb = [gQueue commandBuffer];
		id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
		NSMutableArray<id<MTLBuffer>> *outs = [NSMutableArray array], *froms = [NSMutableArray array];
		for (int i = 0; i < kFormatCount; i++) {
			const Format *f = &kFormats[i];
			const int bytes = f->parts * kBytes[f->kind], stride = (bytes + 3) / 4 * 4 + 4 * (i % 3);
			uint8_t data[kGrid * 32];
			fillAny(data, sizeof data, f->kind);
			id<MTLBuffer> from = shared(data, kGrid * stride), out = shared(NULL, kGrid * 16);
			[froms addObject:from], [outs addObject:out];
			MTLStageInputOutputDescriptor *in = [MTLStageInputOutputDescriptor stageInputOutputDescriptor];
			attribute(in, 0, f->format, 0, 1);
			layout(in, 1, stride, MTLStepFunctionThreadPositionInGridX, 1);
			id<MTLComputePipelineState> p = made(kernels[round][isInteger(f->kind) ? isSigned(f->kind) ? 1 : 2 : 0], in);
			if (!p) {
				[e endEncoding];
				return bad(@"(%s)", f->name);
			}
			[e setComputePipelineState:p];
			[e setBuffer:out offset:0 atIndex:0];
			[e setBuffer:from offset:0 atIndex:1];
			[e dispatchThreads:MTLSizeMake(kGrid, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
		}
		[e endEncoding];
		if (!finish(cb))
			return;
		for (int i = 0; i < kFormatCount; i++) {
			const Format *f = &kFormats[i];
			const NSUInteger stride = froms[i].length / kGrid;
			compareWithin(isInteger(f->kind) || f->kind == F32 ? 0 : 1e-6f, outs[i], kGrid, [NSString stringWithFormat:@"%s into round %d's type", f->name, round], ^(NSUInteger n, float v[4]) {
				decode(f, (const uint8_t *)froms[i].contents + n * stride, v);
				if (isInteger(f->kind)) {   // a narrower type keeps the low bits
					int32_t w[4];
					memcpy(w, v, 16);
					for (int c = 0; c < 4 && round; c++)
						w[c] = round == 1 ? isSigned(f->kind) ? (int16_t)w[c] : (uint16_t)w[c] : isSigned(f->kind) ? (int8_t)w[c] : (uint8_t)w[c];
					memcpy(v, w, 16);
				} else if (round) {   // a half's precision
					const int kind = f->kind;
					for (int c = 0; c < 4; c++)
						if (kind != F16) {
							const float got = ((const float *)outs[i].contents)[4 * n + c], big = fabsf(v[c]);
							if (big >= 65504 ? fabsf(got) >= 65504 && (got < 0) == (v[c] < 0) : fabsf(got - v[c]) <= fmaxf(big / 1024, 6.2e-5f))
								v[c] = got;
						}
				}
			});
		}
	}
}

static void sizesOfInputs(void)
{
	enum { kGrid = 40 };
	static const struct { NSString *const __unsafe_unretained kernel; int format; int parts; float rest[4]; } kinds[] = {
		{ @"asFloat1", 3 + 37, 1 }, { @"asFloat2", 0 + 37, 2 }, { @"asFloat3", 11, 3 }, { @"asFloat3", 1 + 33, 3 }, { @"asInt1", 24, 1 }, { @"asUshort2", 0, 2 }, { @"asUshort2", 20, 2 } };
	for (int k = 0; k < 7; k++) {
		const Format *f = &kFormats[kinds[k].format];
		uint8_t data[kGrid * 16];
		fillAny(data, sizeof data, f->kind);
		MTLStageInputOutputDescriptor *in = [MTLStageInputOutputDescriptor stageInputOutputDescriptor];
		attribute(in, 0, f->format, 0, 1);
		layout(in, 1, 16, MTLStepFunctionThreadPositionInGridX, 1);
		id<MTLComputePipelineState> p = made(kinds[k].kernel, in);
		if (!p)
			return;
		id<MTLBuffer> from = shared(data, sizeof data), out = shared(NULL, kGrid * 16);
		id<MTLCommandBuffer> cb = [gQueue commandBuffer];
		id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
		[e setComputePipelineState:p];
		[e setBuffer:out offset:0 atIndex:0];
		[e setBuffer:from offset:0 atIndex:1];
		[e dispatchThreads:MTLSizeMake(kGrid, 1, 1) threadsPerThreadgroup:MTLSizeMake(16, 1, 1)];
		[e endEncoding];
		if (!finish(cb))
			return;
		const int parts = kinds[k].parts;
		compareWithin(isInteger(f->kind) ? 0 : 1e-6f, out, kGrid, [NSString stringWithFormat:@"%s into %@", f->name, kinds[k].kernel], ^(NSUInteger n, float v[4]) {
			decode(f, (const uint8_t *)from.contents + 16 * n, v);
			for (int c = parts; c < 4; c++) {
				const int32_t w = 4 + c;
				isInteger(f->kind) ? memcpy(&v[c], &w, 4) : (void)(v[c] = w);
			}
		});
	}
}

static void places(void)
{
	// several attributes of one buffer, bound at an offset; buffers the kernel has no argument for; attributes 7 and 30 of buffers 30 and 28
	enum { kGrid = 50 };
	uint8_t raw[1024 + kGrid * 28];
	fillAny(raw, sizeof raw, F32);
	MTLStageInputOutputDescriptor *in = [MTLStageInputOutputDescriptor stageInputOutputDescriptor];
	attribute(in, 0, MTLAttributeFormatShort2Normalized, 4, 17), attribute(in, 1, MTLAttributeFormatFloat3, 12, 17);
	layout(in, 17, 28, MTLStepFunctionThreadPositionInGridX, 1);
	MTLStageInputOutputDescriptor *far = [MTLStageInputOutputDescriptor stageInputOutputDescriptor];
	attribute(far, 7, MTLAttributeFormatFloat2, 8, 30), attribute(far, 30, MTLAttributeFormatUShort, 2, 28);
	layout(far, 30, 20, MTLStepFunctionThreadPositionInGridX, 1), layout(far, 28, 4, MTLStepFunctionThreadPositionInGridX, 1);
	id<MTLComputePipelineState> p = made(@"two", in), q = made(@"farther", far);
	if (!p || !q)
		return;
	id<MTLBuffer> from = shared(raw, sizeof raw), out = shared(NULL, kGrid * 32), out2 = shared(NULL, kGrid * 16);
	id<MTLCommandBuffer> cb = [gQueue commandBuffer];
	id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
	[e setComputePipelineState:p];
	[e setBuffer:out offset:0 atIndex:0];
	[e setBuffer:from offset:0 atIndex:17];
	[e setBufferOffset:1024 atIndex:17];
	[e dispatchThreads:MTLSizeMake(kGrid, 1, 1) threadsPerThreadgroup:MTLSizeMake(7, 1, 1)];
	[e setComputePipelineState:q];
	[e setBuffer:out2 offset:0 atIndex:3];
	[e setBuffer:from offset:256 atIndex:30];
	[e setBuffer:from offset:512 atIndex:28];
	[e dispatchThreads:MTLSizeMake(kGrid, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
	[e endEncoding];
	if (!finish(cb))
		return;
	const Format s2 = { 0, S16N, 2, "" }, f3 = { 0, F32, 3, "" }, f2 = { 0, F32, 2, "" }, u1 = { 0, U16, 1, "" };
	const uint8_t *r = from.contents;
	compareWithin(1e-6f, out, 2 * kGrid, @"two attributes of buffer 17", ^(NSUInteger i, float v[4]) {
		i & 1 ? decode(&f3, r + 1024 + i / 2 * 28 + 12, v) : decode(&s2, r + 1024 + i / 2 * 28 + 4, v);
	});
	compare(out2, kGrid, @"attributes 7 and 30", ^(NSUInteger i, float v[4]) {
		float w[4];
		int32_t n;
		decode(&f2, r + 256 + 20 * i + 8, v), decode(&u1, r + 512 + 4 * i + 2, w);
		memcpy(&n, w, 4);
		v[2] = n, v[3] = 9;
	});
}

static void steps(void)
{
	const MTLStepFunction x = MTLStepFunctionThreadPositionInGridX, y = MTLStepFunctionThreadPositionInGridY, c = MTLStepFunctionConstant;
	twoSteps(@"X and Y", x, 1, y, 1, MTLSizeMake(37, 11, 1), NULL, nil, 0, MTLIndexTypeUInt16);
	twoSteps(@"Y at rate 3 and X at rate 2", y, 3, x, 2, MTLSizeMake(37, 11, 1), NULL, nil, 0, MTLIndexTypeUInt16);
	twoSteps(@"constant and X at rate 7", c, 1, x, 7, MTLSizeMake(64, 4, 1), NULL, nil, 0, MTLIndexTypeUInt16);
	twoSteps(@"constant at rate 0 and Y, a grid of three dimensions", c, 0, y, 1, MTLSizeMake(9, 5, 3), NULL, nil, 0, MTLIndexTypeUInt16);
}

static void indexed(void)
{
	const MTLStepFunction x = MTLStepFunctionThreadPositionInGridX, xi = MTLStepFunctionThreadPositionInGridXIndexed, yi = MTLStepFunctionThreadPositionInGridYIndexed;
	uint16_t small[80];
	uint32_t large[80];
	for (int i = 0; i < 80; i++)
		small[i] = any32() % 256, large[i] = any32() % 256;
	id<MTLBuffer> i16 = shared(small, sizeof small), i32 = shared(large, sizeof large);
	twoSteps(@"16-bit indices", xi, 1, x, 1, MTLSizeMake(64, 2, 1), NULL, i16, 0, MTLIndexTypeUInt16);
	twoSteps(@"16-bit indices from 2 bytes on", xi, 1, yi, 1, MTLSizeMake(61, 9, 1), NULL, i16, 2, MTLIndexTypeUInt16);
	twoSteps(@"32-bit indices", xi, 1, yi, 1, MTLSizeMake(64, 9, 1), NULL, i32, 0, MTLIndexTypeUInt32);
	twoSteps(@"32-bit indices from 12 bytes on, at rates 2 and 3", xi, 2, yi, 3, MTLSizeMake(64, 9, 1), NULL, i32, 12, MTLIndexTypeUInt32);
}

static void regions(void)
{
	const MTLStepFunction x = MTLStepFunctionThreadPositionInGridX, y = MTLStepFunctionThreadPositionInGridY, xi = MTLStepFunctionThreadPositionInGridXIndexed;
	uint16_t small[64];
	for (int i = 0; i < 64; i++)
		small[i] = 100 + any32() % 100;
	id<MTLBuffer> i16 = shared(small, sizeof small);
	const Region whole = { { 0, 0, 0 }, { 40, 6, 1 } }, moved = { { 5, 3, 1 }, { 40, 6, 1 } }, narrow = { { 11, 2, 0 }, { 10, 3, 1 } }, back = { { (uint32_t)-90, 2, 0 }, { 30, 6, 1 } };
	twoSteps(@"the whole grid", x, 1, y, 1, MTLSizeMake(40, 6, 1), &whole, nil, 0, MTLIndexTypeUInt16);
	twoSteps(@"an origin", x, 1, y, 1, MTLSizeMake(40, 6, 1), &moved, nil, 0, MTLIndexTypeUInt16);
	twoSteps(@"threads past the region", x, 1, y, 2, MTLSizeMake(40, 8, 1), &narrow, nil, 0, MTLIndexTypeUInt16);
	twoSteps(@"an origin added to indices", xi, 1, y, 1, MTLSizeMake(40, 6, 1), &moved, i16, 0, MTLIndexTypeUInt16);
	twoSteps(@"a negative one", xi, 1, y, 1, MTLSizeMake(40, 6, 1), &back, i16, 0, MTLIndexTypeUInt16);
	// [[grid_size]] and [[grid_origin]], beside attributes and alone
	MTLStageInputOutputDescriptor *in = [MTLStageInputOutputDescriptor stageInputOutputDescriptor];
	attribute(in, 0, MTLAttributeFormatFloat4, 0, 1), attribute(in, 1, MTLAttributeFormatFloat4, 16, 1);
	layout(in, 1, 32, x, 1);
	id<MTLComputePipelineState> p = made(@"region", in), q = made(@"sizes", nil);
	if (!p || !q)
		return;
	id<MTLBuffer> from = vertices(64), out = shared(NULL, 12 * 32), out2 = shared(NULL, 24), out3 = shared(NULL, 24);
	id<MTLCommandBuffer> cb = [gQueue commandBuffer];
	id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
	[e setComputePipelineState:p];
	[e setBuffer:out offset:0 atIndex:0];
	[e setBuffer:from offset:0 atIndex:1];
	[e setStageInRegion:MTLRegionMake3D(3, 4, 5, 6, 7, 8)];
	[e dispatchThreads:MTLSizeMake(4, 3, 1) threadsPerThreadgroup:MTLSizeMake(4, 1, 1)];
	[e setComputePipelineState:q];
	[e setBuffer:out2 offset:0 atIndex:0];
	[e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
	[e setStageInRegion:MTLRegionMake3D(30, 40, 50, 60, 70, 80)];
	[e setBuffer:out3 offset:0 atIndex:0];
	[e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
	[e endEncoding];
	if (!finish(cb))
		return;
	static const uint32_t want[2][6] = { { 6, 7, 8, 3, 4, 5 }, { 60, 70, 80, 30, 40, 50 } };
	compare(out, 24, @"[[grid_size]] and [[grid_origin]]", ^(NSUInteger i, float v[4]) {
		if (i & 1) {
			memcpy(v, want[0] + 2, 16);
		} else {
			v[0] = 3 + i / 2 % 4, v[1] = -v[0];
			memcpy(v + 2, want[0], 8);
		}
	});
	if (memcmp(out2.contents, want[0], 24) || memcmp(out3.contents, want[1], 24))
		bad(@"[[grid_size]] and [[grid_origin]] of a kernel without attributes");
}

static void strides(void)
{
	if (@available(macOS 14.0, *)) {
		enum { kGrid = 24 };
		MTLStageInputOutputDescriptor *in = [MTLStageInputOutputDescriptor stageInputOutputDescriptor];
		attribute(in, 0, MTLAttributeFormatFloat4, 0, 1), attribute(in, 1, MTLAttributeFormatFloat4, 16, 2);
		layout(in, 1, MTLBufferLayoutStrideDynamic, MTLStepFunctionThreadPositionInGridX, 1), layout(in, 2, 32, MTLStepFunctionThreadPositionInGridX, 1);
		id<MTLComputePipelineState> p = made(@"two", in);
		if (!p)
			return;
		id<MTLBuffer> from = vertices(128), outs[5];
		for (int i = 0; i < 5; i++)
			outs[i] = shared(NULL, kGrid * 32);
		id<MTLCommandBuffer> cb = [gQueue commandBuffer];
		id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
		[e setComputePipelineState:p];
		[e setBuffer:from offset:0 atIndex:2];
		for (int i = 0; i < 5; i++) {
			[e setBuffer:outs[i] offset:0 atIndex:0];
			switch (i) {
			case 0: [e setBuffer:from offset:0 attributeStride:64 atIndex:1]; break;
			case 1: [e setBufferOffset:32 attributeStride:96 atIndex:1]; break;
			case 2: [e setBytes:from.contents length:32 * kGrid attributeStride:32 atIndex:1]; break;
			case 3: {
				const id<MTLBuffer> b[2] = { from, from };
				const NSUInteger offsets[2] = { 64, 0 }, s[2] = { 128, MTLAttributeStrideStatic };
				[e setBuffers:b offsets:offsets attributeStrides:s withRange:NSMakeRange(1, 2)];
				break;
			}
			case 4: [e setBuffer:from offset:160 attributeStride:0 atIndex:1]; break;
			}
			[e dispatchThreads:MTLSizeMake(kGrid, 1, 1) threadsPerThreadgroup:MTLSizeMake(8, 1, 1)];
		}
		[e endEncoding];
		if (!finish(cb))
			return;
		static const uint32_t first[5] = { 0, 1, 0, 2, 5 }, each[5] = { 2, 3, 1, 4, 0 };
		for (int k = 0; k < 5; k++)
			compare(outs[k], 2 * kGrid, [NSString stringWithFormat:@"dynamic stride %d", k], ^(NSUInteger i, float v[4]) {
				vertexOf(i & 1 ? (uint32_t)i / 2 : first[k] + each[k] * ((uint32_t)i / 2), i & 1, v);
			});
	}
}

static void indirect(void)
{
	// the region and the group counts from buffers: written by the CPU, then by a kernel just before
	MTLStageInputOutputDescriptor *in = [MTLStageInputOutputDescriptor stageInputOutputDescriptor];
	attribute(in, 0, MTLAttributeFormatFloat4, 0, 1), attribute(in, 1, MTLAttributeFormatFloat4, 16, 2);
	layout(in, 1, 32, MTLStepFunctionThreadPositionInGridX, 1), layout(in, 2, 32, MTLStepFunctionThreadPositionInGridY, 1);
	id<MTLComputePipelineState> p = made(@"two", in);
	id<MTLComputePipelineState> fill = [gDevice newComputePipelineStateWithFunction:function(@"fill") error:nil];
	if (!p || !fill)
		return bad(@"no pipelines");
	const uint32_t byCpu[9] = { 7, 1, 0, 20, 2, 1, 4, 3, 1 }, byCard[9] = { 9, 4, 0, 13, 6, 1, 4, 3, 1 };
	for (int withPrivate = 0; withPrivate < 2; withPrivate++) {
		id<MTLBuffer> region = shared(NULL, 64), groups = shared(NULL, 64), from = vertices(64), out = shared(NULL, 32 * 12 * 32), out2 = shared(NULL, 32 * 12 * 32);
		memcpy((char *)region.contents + 8, byCpu, 24), memcpy((char *)groups.contents + 4, byCpu + 6, 12);
		const MTLResourceOptions where = withPrivate ? MTLResourceStorageModePrivate : MTLResourceStorageModeShared;
		id<MTLBuffer> region2 = [gDevice newBufferWithLength:24 options:where], groups2 = [gDevice newBufferWithLength:12 options:where];
		id<MTLCommandBuffer> cb = [gQueue commandBuffer];
		id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
		[e setComputePipelineState:p];
		[e setBuffer:out offset:0 atIndex:0];
		[e setBuffer:from offset:0 atIndex:1];
		[e setBuffer:from offset:0 atIndex:2];
		[e setStageInRegionWithIndirectBuffer:region indirectBufferOffset:8];
		[e dispatchThreadgroupsWithIndirectBuffer:groups indirectBufferOffset:4 threadsPerThreadgroup:MTLSizeMake(8, 4, 1)];
		[e endEncoding];
		e = [cb computeCommandEncoder];
		[e setComputePipelineState:fill];
		[e setBuffer:region2 offset:0 atIndex:0];
		[e setBuffer:groups2 offset:0 atIndex:1];
		[e setBytes:byCard length:36 atIndex:2];
		[e dispatchThreads:MTLSizeMake(9, 1, 1) threadsPerThreadgroup:MTLSizeMake(9, 1, 1)];
		[e setComputePipelineState:p];
		[e setBuffer:out2 offset:0 atIndex:0];
		[e setBuffer:from offset:0 atIndex:1];
		[e setBuffer:from offset:0 atIndex:2];
		[e setStageInRegion:MTLRegionMake3D(1, 1, 1, 1, 1, 1)];   // (the indirect one after it holds)
		[e setStageInRegionWithIndirectBuffer:region2 indirectBufferOffset:0];
		[e dispatchThreadgroupsWithIndirectBuffer:groups2 indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(8, 4, 1)];
		[e endEncoding];
		if (!finish(cb))
			return;
		for (int k = 0; k < 2; k++) {
			const uint32_t *w = k ? byCard : byCpu;
			compare(k ? out2 : out, 2 * 32 * 12, k ? @"a region a kernel wrote" : @"a region from a buffer", ^(NSUInteger i, float v[4]) {
				Region r;
				memcpy(&r, w, sizeof r);
				vertexOf(element(i & 1 ? MTLStepFunctionThreadPositionInGridY : MTLStepFunctionThreadPositionInGridX, 1, i / 2 % 32, (uint32_t)(i / 64), &r, nil), i & 1, v);
			});
		}
	}
}

// Group counts a kernel has just written and a region given with the encoder: the card can put the counts into the kernargs itself, before a
// stage_in's. Both index types, and a kernel with attribute 30, whose kernargs are longer than the card's copy of them may be.
static void countsOfAKernel(void)
{
	const MTLStepFunction x = MTLStepFunctionThreadPositionInGridX;
	id<MTLComputePipelineState> fill = [gDevice newComputePipelineStateWithFunction:function(@"fill") error:nil];
	const uint32_t what[9] = { 0, 0, 0, 0, 0, 0, 4, 3, 1 }, whatLine[9] = { 0, 0, 0, 0, 0, 0, 4, 1, 1 };
	static const Region r = { { 3, 2, 0 }, { 20, 9, 1 } };
	uint16_t small[32];
	uint32_t large[32];
	for (int i = 0; i < 32; i++)
		small[i] = any32() % 100, large[i] = any32() % 100;
	id<MTLBuffer> from = vertices(128), i16 = shared(small, sizeof small), i32 = shared(large, sizeof large);
	for (int kind = 0; kind < 3; kind++) {
		const BOOL line = kind == 2;
		MTLStageInputOutputDescriptor *in = [MTLStageInputOutputDescriptor stageInputOutputDescriptor];
		if (line) {
			attribute(in, 7, MTLAttributeFormatFloat2, 0, 1), attribute(in, 30, MTLAttributeFormatUInt, 16, 2);
			layout(in, 1, 32, x, 1), layout(in, 2, 32, x, 1);
		} else {
			attribute(in, 0, MTLAttributeFormatFloat4, 0, 1), attribute(in, 1, MTLAttributeFormatFloat4, 16, 2);
			layout(in, 1, 32, MTLStepFunctionThreadPositionInGridXIndexed, 1), layout(in, 2, 32, MTLStepFunctionThreadPositionInGridYIndexed, 1);
			in.indexBufferIndex = 9, in.indexType = kind ? MTLIndexTypeUInt32 : MTLIndexTypeUInt16;
		}
		id<MTLComputePipelineState> p = made(line ? @"farther" : @"two", in);
		if (!p || !fill)
			return bad(@"no pipelines");
		id<MTLBuffer> none = shared(NULL, 32), groups = [gDevice newBufferWithLength:16 options:MTLResourceStorageModePrivate], out = shared(NULL, 32 * 12 * 32);
		id<MTLCommandBuffer> cb = [gQueue commandBuffer];
		id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
		[e setComputePipelineState:fill];
		[e setBuffer:none offset:0 atIndex:0];
		[e setBuffer:groups offset:4 atIndex:1];
		[e setBytes:line ? whatLine : what length:36 atIndex:2];
		[e dispatchThreads:MTLSizeMake(9, 1, 1) threadsPerThreadgroup:MTLSizeMake(9, 1, 1)];
		[e setComputePipelineState:p];
		[e setBuffer:out offset:0 atIndex:line ? 3 : 0];
		[e setBuffer:from offset:0 atIndex:1];
		[e setBuffer:from offset:0 atIndex:2];
		[e setBuffer:kind ? i32 : i16 offset:0 atIndex:9];
		[e setStageInRegion:MTLRegionMake3D(r.origin[0], r.origin[1], r.origin[2], r.size[0], r.size[1], r.size[2])];
		[e dispatchThreadgroupsWithIndirectBuffer:groups indirectBufferOffset:4 threadsPerThreadgroup:MTLSizeMake(8, line ? 1 : 4, 1)];
		[e endEncoding];
		if (!finish(cb))
			return;
		if (line) {
			compare(out, 32, @"attributes 7 and 30", ^(NSUInteger i, float v[4]) {
				const float *f = (const float *)from.contents + 8 * element(x, 1, (uint32_t)i, 0, &r, nil);
				uint32_t bits;
				memcpy(&bits, f + 4, 4);
				v[0] = f[0], v[1] = f[1], v[2] = (float)bits, v[3] = 9;
			});
			continue;
		}
		const uint16_t *const s = i16.contents;
		const uint32_t *const l = i32.contents;
		compare(out, 2 * 32 * 12, kind ? @"32-bit indices" : @"16-bit indices", ^(NSUInteger i, float v[4]) {
			vertexOf(element(i & 1 ? MTLStepFunctionThreadPositionInGridYIndexed : MTLStepFunctionThreadPositionInGridXIndexed, 1, i / 2 % 32, (uint32_t)(i / 64), &r,
			                 ^uint32_t(uint32_t k) { return kind ? l[k] : s[k]; }), i & 1, v);
		});
	}
}

static void constants(void)
{
	for (int on = 0; on < 2; on++) {
		MTLFunctionConstantValues *values = [MTLFunctionConstantValues new];
		const BOOL colour = on;
		[values setConstantValue:&colour type:MTLDataTypeBool atIndex:0];
		NSError *error = nil;
		id<MTLFunction> f = [gLibrary newFunctionWithName:@"maybe" constantValues:values error:&error];
		MTLStageInputOutputDescriptor *in = [MTLStageInputOutputDescriptor stageInputOutputDescriptor];
		attribute(in, 0, MTLAttributeFormatFloat4, 0, 1);
		layout(in, 1, 32, MTLStepFunctionThreadPositionInGridX, 1);
		if (on) {
			refused(@"attribute 1 switched on, not in the descriptor", f, in);
			attribute(in, 1, MTLAttributeFormatFloat2, 0, 2);
			layout(in, 2, 32, MTLStepFunctionConstant, 1);
		}
		id<MTLComputePipelineState> p = f ? [gDevice newComputePipelineStateWithDescriptor:described(f, in) options:MTLPipelineOptionNone reflection:nil error:&error] : nil;
		if (!p)
			return bad(@"the constant %s: %@", on ? "on" : "off", error.localizedDescription);
		id<MTLBuffer> from = vertices(32), out = shared(NULL, 32 * 16);
		id<MTLCommandBuffer> cb = [gQueue commandBuffer];
		id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
		[e setComputePipelineState:p];
		[e setBuffer:out offset:0 atIndex:0];
		[e setBuffer:from offset:0 atIndex:1];
		[e setBuffer:from offset:96 atIndex:2];
		[e dispatchThreads:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
		[e endEncoding];
		if (!finish(cb))
			return;
		compare(out, 32, on ? @"an attribute switched on" : @"an attribute switched off", ^(NSUInteger i, float v[4]) {
			vertexOf((uint32_t)i, NO, v);
			if (on)
				v[0] += 3, v[1] += 3.25f, v[3] += 1;
		});
	}
}

// One function, two descriptors: made asynchronously with the descriptor changed right after, with reflection, and from a binary archive
static void ways(void)
{
	id<MTLFunction> f = function(@"asFloat");
	MTLComputePipelineDescriptor *(^with)(MTLAttributeFormat, NSUInteger) = ^(MTLAttributeFormat format, NSUInteger offset) {
		MTLStageInputOutputDescriptor *in = [MTLStageInputOutputDescriptor stageInputOutputDescriptor];
		attribute(in, 0, format, offset, 1);
		layout(in, 1, 32, MTLStepFunctionThreadPositionInGridX, 1);
		return described(f, in);
	};
	id<MTLComputePipelineState> p[4] = {};
	__block id<MTLComputePipelineState> later = nil;
	__block NSError *failed = nil;
	dispatch_semaphore_t done = dispatch_semaphore_create(0);
	MTLComputePipelineDescriptor *d = with(MTLAttributeFormatFloat2, 0);
	[gDevice newComputePipelineStateWithDescriptor:d options:MTLPipelineOptionNone completionHandler:^(id<MTLComputePipelineState> s, MTLComputePipelineReflection *r, NSError *why) {
		(void)r;
		later = s, failed = why;
		dispatch_semaphore_signal(done);
	}];
	d.stageInputDescriptor.attributes[0].format = MTLAttributeFormatFloat;
	d.stageInputDescriptor.layouts[1].stride = 4;
	if (dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 10 * NSEC_PER_SEC)))
		return bad(@"the handler of an asynchronous pipeline was not called");
	p[0] = later;
	MTLComputePipelineReflection *reflection = nil;
	NSError *error = failed;
	if (p[0])
		p[1] = [gDevice newComputePipelineStateWithDescriptor:with(MTLAttributeFormatFloat4, 16) options:MTLPipelineOptionBindingInfo | MTLPipelineOptionBufferTypeInfo
		                                           reflection:&reflection error:&error];
	if (!p[1])
		return bad(@"no pipeline: %@", error.localizedDescription);
	BOOL listed = NO;
	for (id<MTLBinding> b in reflection.bindings)
		listed |= [b.name isEqualToString:@"out"] && b.index == 0;
	if (!listed)
		bad(@"the reflection does not list the kernel's buffer");
	NSURL *url = [NSURL fileURLWithPath:[NSTemporaryDirectory() stringByAppendingPathComponent:[NSString stringWithFormat:@"compute-stage-in-%d.archive", getpid()]]];
	MTLBinaryArchiveDescriptor *ad = [MTLBinaryArchiveDescriptor new];
	id<MTLBinaryArchive> archive = [gDevice newBinaryArchiveWithDescriptor:ad error:&error];
	if (![archive addComputePipelineFunctionsWithDescriptor:with(MTLAttributeFormatFloat3, 0) error:&error] || ![archive serializeToURL:url error:&error])
		return bad(@"an archive: %@", error.localizedDescription);
	ad.url = url;
	archive = [gDevice newBinaryArchiveWithDescriptor:ad error:&error];
	[NSFileManager.defaultManager removeItemAtURL:url error:nil];
	for (int k = 2; k < 4 && archive; k++) {   // the archived one, and the function's other descriptor again after it
		d = with(k == 2 ? MTLAttributeFormatFloat3 : MTLAttributeFormatFloat4, k == 2 ? 0 : 16);
		if (k == 2)
			d.binaryArchives = @[ archive ];
		p[k] = [gDevice newComputePipelineStateWithDescriptor:d options:k == 2 ? MTLPipelineOptionFailOnBinaryArchiveMiss : MTLPipelineOptionNone reflection:nil error:&error];
	}
	if (!p[2] || !p[3])
		return bad(@"from an archive: %@", error.localizedDescription);
	id<MTLBuffer> from = vertices(32), outs[4];
	id<MTLCommandBuffer> cb = [gQueue commandBuffer];
	id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
	[e setBuffer:from offset:0 atIndex:1];
	for (int k = 0; k < 4; k++) {
		[e setComputePipelineState:p[k]];
		[e setBuffer:outs[k] = shared(NULL, 32 * 16) offset:0 atIndex:0];
		[e dispatchThreads:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
	}
	[e endEncoding];
	if (!finish(cb))
		return;
	static NSString *const names[4] = { @"asynchronous", @"with reflection", @"from an archive", @"after it" };
	for (int k = 0; k < 4; k++)
		compare(outs[k], 32, names[k], ^(NSUInteger i, float v[4]) {
			vertexOf((uint32_t)i, k & 1, v);
			if (k == 0)
				v[2] = 0;
			if (!(k & 1))
				v[3] = 1;
		});
}

static const char *const kEncoder = "#include <metal_stdlib>\n#include <metal_command_buffer>\nusing namespace metal;\n"
"struct Commands { command_buffer all [[id(0)]]; };\nstruct Kernel { compute_pipeline_state state [[id(0)]]; };\n"
"kernel void encode(device Commands &to [[buffer(0)]], device Kernel &k [[buffer(1)]], device float4 *out [[buffer(2)]], device const float4 *from [[buffer(3)]], uint i [[thread_position_in_grid]]) {\n"
"  compute_command c(to.all, i); c.reset(); c.set_compute_pipeline_state(k.state);\n"
"  c.set_kernel_buffer(out + 32 * i, 0); c.set_kernel_buffer(from, 32 * (1 + i % 3), 1); c.set_kernel_buffer(from, 2);\n"
"  if (i & 1) c.set_stage_in_region(uint3(i, 0, 0), uint3(12, 1, 1));\n"
"  if (i < 3) c.concurrent_dispatch_threads(uint3(16, 1, 1), uint3(8, 1, 1)); else c.concurrent_dispatch_threadgroups(uint3(2, 1, 1), uint3(8, 1, 1)); }\n";

enum Encoded { ByCpu, ByCpuForShaders, ByKernel };   // ForShaders: a kernel could encode into the buffer, too, as its gpuResourceID was asked for
static void commandsOf(enum Encoded how)
{
	enum { kGrid = 16, kCommands = 6 };
	const MTLStepFunction x = MTLStepFunctionThreadPositionInGridX;
	MTLStageInputOutputDescriptor *in = [MTLStageInputOutputDescriptor stageInputOutputDescriptor];
	NSUInteger stride = 32;
	if (@available(macOS 14.0, *))
		stride = MTLBufferLayoutStrideDynamic;
	attribute(in, 0, MTLAttributeFormatFloat4, 0, 1), attribute(in, 1, MTLAttributeFormatFloat4, 16, 2);
	layout(in, 1, stride, x, 1), layout(in, 2, 32, x, 1);
	MTLComputePipelineDescriptor *d = described(function(@"two"), in);
	d.supportIndirectCommandBuffers = YES;
	NSError *error = nil;
	id<MTLComputePipelineState> p = [gDevice newComputePipelineStateWithDescriptor:d options:MTLPipelineOptionNone reflection:nil error:&error];
	MTLIndirectCommandBufferDescriptor *id_ = [MTLIndirectCommandBufferDescriptor new];
	id_.commandTypes = MTLIndirectCommandTypeConcurrentDispatch | MTLIndirectCommandTypeConcurrentDispatchThreads;
	id_.inheritBuffers = NO, id_.inheritPipelineState = NO, id_.maxKernelBufferBindCount = 3;
	id<MTLIndirectCommandBuffer> icb = p ? [gDevice newIndirectCommandBufferWithDescriptor:id_ maxCommandCount:kCommands options:MTLResourceStorageModeShared] : nil;
	if (!icb)
		return bad(@"no pipeline or command buffer: %@", error.localizedDescription);
	id<MTLBuffer> from = vertices(128), out = shared(NULL, (kCommands + 1) * kGrid * 32), handle = shared(NULL, 16), state = shared(NULL, 16);
	for (uint32_t k = 0; k < kCommands && how != ByKernel; k++) {
		if (@available(macOS 13.0, *))
			if (how == ByCpuForShaders && k == 2)   // (two commands are there already)
				*(MTLResourceID *)handle.contents = icb.gpuResourceID;
		id<MTLIndirectComputeCommand> c = [icb indirectComputeCommandAtIndex:k];
		[c setComputePipelineState:p];
		[c setKernelBuffer:out offset:k * kGrid * 32 atIndex:0];
		if (@available(macOS 14.0, *))
			[c setKernelBuffer:from offset:0 attributeStride:32 * (1 + k % 3) atIndex:1];
		else
			[c setKernelBuffer:from offset:0 atIndex:1];
		[c setKernelBuffer:from offset:0 atIndex:2];
		if (k & 1)   // (the others: none)
			[c setStageInRegion:MTLRegionMake3D(k, 0, 0, 12, 1, 1)];
		if (k < 3)
			[c concurrentDispatchThreads:MTLSizeMake(kGrid, 1, 1) threadsPerThreadgroup:MTLSizeMake(8, 1, 1)];
		else
			[c concurrentDispatchThreadgroups:MTLSizeMake(2, 1, 1) threadsPerThreadgroup:MTLSizeMake(8, 1, 1)];
	}
	id<MTLCommandBuffer> cb = [gQueue commandBuffer];
	id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
	if (how == ByKernel) {
		id<MTLLibrary> library = [gDevice newLibraryWithSource:@(kEncoder) options:nil error:&error];
		id<MTLFunction> f = [library newFunctionWithName:@"encode"];
		id<MTLComputePipelineState> encode = f ? [gDevice newComputePipelineStateWithFunction:f error:&error] : nil;
		if (!encode) {
			[e endEncoding];
			return bad(@"the encoding kernel: %@", error.localizedDescription);
		}
		if (@available(macOS 13.0, *))
			*(MTLResourceID *)handle.contents = icb.gpuResourceID, *(MTLResourceID *)state.contents = p.gpuResourceID;
		[e setComputePipelineState:encode];
		[e setBuffer:handle offset:0 atIndex:0];
		[e setBuffer:state offset:0 atIndex:1];
		[e setBuffer:out offset:0 atIndex:2];
		[e setBuffer:from offset:0 atIndex:3];
		[e useResource:icb usage:MTLResourceUsageWrite];
		[e dispatchThreads:MTLSizeMake(kCommands, 1, 1) threadsPerThreadgroup:MTLSizeMake(kCommands, 1, 1)];
		[e endEncoding];
		e = [cb computeCommandEncoder];
	}
	// the encoder's own state is the same after the commands as before
	[e setComputePipelineState:p];
	[e setBuffer:out offset:kCommands * kGrid * 32 atIndex:0];
	if (@available(macOS 14.0, *))
		[e setBuffer:from offset:0 attributeStride:64 atIndex:1];
	else
		[e setBuffer:from offset:0 atIndex:1];
	[e setBuffer:from offset:0 atIndex:2];
	[e useResource:from usage:MTLResourceUsageRead];
	[e useResource:out usage:MTLResourceUsageWrite];
	[e executeCommandsInBuffer:icb withRange:NSMakeRange(0, kCommands)];
	[e dispatchThreads:MTLSizeMake(kGrid, 1, 1) threadsPerThreadgroup:MTLSizeMake(8, 1, 1)];
	[e endEncoding];
	if (!finish(cb))
		return;
	const BOOL dynamic = stride != 32;
	compare(out, 2 * (kCommands + 1) * kGrid, @"commands", ^(NSUInteger i, float v[4]) {
		const uint32_t k = (uint32_t)(i / 2 / kGrid);
		const Region r = { { k, 0, 0 }, { 12, 1, 1 } };
		const uint32_t n = element(x, 1, i / 2 % kGrid, 0, k < kCommands && k & 1 ? &r : NULL, nil);
		vertexOf(i & 1 || !dynamic ? n : n * (k == kCommands ? 2 : 1 + k % 3), i & 1, v);
	});
}

static void indirectCommands(void) { commandsOf(ByCpu); }
static void commandsForShaders(void)
{
	if (@available(macOS 14.0, *))   // (a stride given by a shader)
		commandsOf(ByCpuForShaders), commandsOf(ByKernel);
}

// A command that takes its buffers, their strides and the region from the encoder, the region in a buffer; its buffer one of the CPU's or shaders'
static void inherited(void)
{
	if (@available(macOS 14.0, *)) {
		enum { kGrid = 16 };
		const MTLStepFunction x = MTLStepFunctionThreadPositionInGridX;
		MTLStageInputOutputDescriptor *in = [MTLStageInputOutputDescriptor stageInputOutputDescriptor];
		attribute(in, 0, MTLAttributeFormatFloat4, 0, 1), attribute(in, 1, MTLAttributeFormatFloat4, 16, 2);
		layout(in, 1, MTLBufferLayoutStrideDynamic, x, 1), layout(in, 2, 32, x, 1);
		MTLComputePipelineDescriptor *d = described(function(@"two"), in);
		d.supportIndirectCommandBuffers = YES;
		NSError *error = nil;
		id<MTLComputePipelineState> p = [gDevice newComputePipelineStateWithDescriptor:d options:MTLPipelineOptionNone reflection:nil error:&error];
		MTLIndirectCommandBufferDescriptor *made = [MTLIndirectCommandBufferDescriptor new];
		made.commandTypes = MTLIndirectCommandTypeConcurrentDispatchThreads;
		made.inheritBuffers = YES, made.inheritPipelineState = YES;
		static const Region r = { { 5, 0, 0 }, { 9, 1, 1 } };
		uint32_t words[8] = { 0, 0, 5, 0, 0, 9, 1, 1 };
		id<MTLBuffer> from = vertices(64), region = shared(words, sizeof words);
		for (int late = 0; late < 2; late++) {
			id<MTLIndirectCommandBuffer> icb = p ? [gDevice newIndirectCommandBufferWithDescriptor:made maxCommandCount:1 options:MTLResourceStorageModeShared] : nil;
			if (!icb || (late && !icb.gpuResourceID._impl))
				return bad(@"no pipeline or command buffer: %@", error.localizedDescription);
			[[icb indirectComputeCommandAtIndex:0] concurrentDispatchThreads:MTLSizeMake(kGrid, 1, 1) threadsPerThreadgroup:MTLSizeMake(8, 1, 1)];
			id<MTLBuffer> out = shared(NULL, kGrid * 32);
			id<MTLCommandBuffer> cb = [gQueue commandBuffer];
			id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
			[e setComputePipelineState:p];
			[e setBuffer:out offset:0 atIndex:0];
			[e setBuffer:from offset:0 attributeStride:64 atIndex:1];
			[e setBuffer:from offset:0 atIndex:2];
			[e setStageInRegionWithIndirectBuffer:region indirectBufferOffset:8];
			[e executeCommandsInBuffer:icb withRange:NSMakeRange(0, 1)];
			[e endEncoding];
			if (!finish(cb))
				return;
			compare(out, 2 * kGrid, late ? @"a command shaders could encode" : @"the CPU's command", ^(NSUInteger i, float v[4]) {
				const uint32_t n = element(x, 1, (uint32_t)i / 2, 0, &r, nil);
				vertexOf(i & 1 ? n : 2 * n, i & 1, v);
			});
		}
	}
}

static void concurrent(void)
{
	// eight dispatches beside each other, then, after a barrier, eight that take what those wrote as their attributes
	enum { kGrid = 64, kEach = 8 };
	const MTLStepFunction x = MTLStepFunctionThreadPositionInGridX;
	MTLStageInputOutputDescriptor *in = [MTLStageInputOutputDescriptor stageInputOutputDescriptor];
	attribute(in, 0, MTLAttributeFormatFloat4, 0, 1), attribute(in, 1, MTLAttributeFormatFloat4, 16, 1);
	layout(in, 1, 32, x, 1);
	id<MTLComputePipelineState> p = made(@"two", in);
	if (!p)
		return;
	id<MTLBuffer> from = vertices(kGrid + kEach), mid = [gDevice newBufferWithLength:kEach * kGrid * 32 options:MTLResourceStorageModePrivate], out = shared(NULL, kEach * kGrid * 32);
	id<MTLCommandBuffer> cb = [gQueue commandBuffer];
	id<MTLComputeCommandEncoder> e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
	[e setComputePipelineState:p];
	for (int round = 0; round < 2; round++) {
		for (uint32_t k = 0; k < kEach; k++) {
			[e setBuffer:round ? out : mid offset:k * kGrid * 32 atIndex:0];
			[e setBuffer:round ? mid : from offset:round ? k * kGrid * 32 : 0 atIndex:1];
			[e setStageInRegion:MTLRegionMake3D(round ? 0 : k, 0, 0, kGrid, 1, 1)];
			[e dispatchThreads:MTLSizeMake(kGrid, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
		}
		[e memoryBarrierWithScope:MTLBarrierScopeBuffers];
	}
	[e endEncoding];
	if (finish(cb))
		compare(out, 2 * kEach * kGrid, @"after the barrier", ^(NSUInteger i, float v[4]) { vertexOf((uint32_t)(i / 2 % kGrid + i / 2 / kGrid), i & 1, v); });
}

typedef struct { float colour[4], position[4]; } VertexOut;

// The vertex stage before tessellation as MoltenVK encodes it (MVKCmdDraw.mm): a pipeline each for no, 16-bit and 32-bit indices, vertices in X and
// instances in Y, first vertex and first instance (or base vertex) as the region's origin; its output bound to the next kernel
static void vertexStageOf(NSString *kernel)
{
	enum { kCorners = 36, kInstances = 5 };
	struct { float position[3]; uint8_t colour[4]; } v[64];
	struct { float shift[2]; } instance[16];
	for (int i = 0; i < 64; i++) {
		for (int c = 0; c < 3; c++)
			v[i].position[c] = (int)(any32() % 2000) / 64.0f - 15;
		for (int c = 0; c < 4; c++)
			v[i].colour[c] = (uint8_t)(any32() >> 9);
	}
	for (int i = 0; i < 16; i++)
		instance[i].shift[0] = i, instance[i].shift[1] = -2 * i;
	uint32_t numbers[3][kCorners];
	uint16_t small[kCorners];
	for (int i = 0; i < kCorners; i++)
		numbers[0][i] = i, small[i] = numbers[1][i] = any32() % 40, numbers[2][i] = any32() % 40;
	const float mvp[16] = { 2, 0, 0, 0, 0, 3, 0, 0, 0, 0, 0.5f, 0, 1, 2, 3, 1 };
	for (int kind = 0; kind < 3; kind++) {
		const BOOL viaIndices = kind != 0;
		MTLStageInputOutputDescriptor *in = [MTLStageInputOutputDescriptor stageInputOutputDescriptor];
		attribute(in, 0, MTLAttributeFormatFloat3, 0, 30), attribute(in, 1, MTLAttributeFormatUChar4Normalized, 12, 30), attribute(in, 2, MTLAttributeFormatFloat2, 0, 29);
		layout(in, 30, 16, viaIndices ? MTLStepFunctionThreadPositionInGridXIndexed : MTLStepFunctionThreadPositionInGridX, 1);
		layout(in, 29, 8, MTLStepFunctionThreadPositionInGridY, 1);
		in.indexBufferIndex = 27, in.indexType = kind == 2 ? MTLIndexTypeUInt32 : MTLIndexTypeUInt16;
		id<MTLComputePipelineState> p = made(kernel, in), next = [gDevice newComputePipelineStateWithFunction:function(@"control") error:nil];
		if (!p || !next)
			return bad(@"no pipelines");
		const uint32_t first = viaIndices ? 11 : 6, base = 3;
		id<MTLBuffer> vb = shared(v, sizeof v), ib = shared(instance, sizeof instance), out = shared(NULL, kCorners / 3 * kInstances * 16);
		id<MTLBuffer> between = [gDevice newBufferWithLength:kCorners * kInstances * sizeof(VertexOut) options:MTLResourceStorageModePrivate];
		id<MTLCommandBuffer> cb = [gQueue commandBuffer];
		id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
		[e setComputePipelineState:p];
		[e setBytes:mvp length:sizeof mvp atIndex:0];
		[e setBuffer:vb offset:0 atIndex:30];
		[e setBuffer:ib offset:0 atIndex:29];
		[e setBuffer:between offset:0 atIndex:28];
		if (kind == 1)
			[e setBytes:small length:sizeof small atIndex:27];
		if (kind == 2)
			[e setBytes:numbers[2] length:sizeof numbers[2] atIndex:27];
		[e setStageInRegion:MTLRegionMake2D(first, base, kCorners, kInstances)];
		[e dispatchThreads:MTLSizeMake(kCorners, kInstances, 1) threadsPerThreadgroup:MTLSizeMake(p.threadExecutionWidth, 1, 1)];
		[e setComputePipelineState:next];
		[e setBuffer:out offset:0 atIndex:1];
		[e dispatchThreads:MTLSizeMake(kCorners / 3 * kInstances, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
		[e endEncoding];
		if (!finish(cb))
			return;
		const uint32_t *n = numbers[kind];
		const uint8_t *vp = (const uint8_t *)vb.contents, *sp = (const uint8_t *)ib.contents;
		compareWithin(2e-5f, out, kCorners / 3 * kInstances, kind == 0 ? @"not indexed" : kind == 1 ? @"16-bit indices" : @"32-bit indices", ^(NSUInteger i, float w[4]) {
			w[0] = w[1] = w[2] = w[3] = 0;
			for (uint32_t k = 0; k < 3; k++) {
				const uint8_t *at = vp + 16 * (n[(3 * i + k) % kCorners] + first);
				float pos[3], shift[2];
				memcpy(pos, at, 12), memcpy(shift, sp + 8 * (i / (kCorners / 3) + base), 8);
				w[0] += 2 * (pos[0] + shift[0]) + 1 + at[12] / 255.0f;
				w[1] += 3 * (pos[1] + shift[1]) + 2 + at[13] / 255.0f;
				w[2] += 0.5f * pos[2] + 3 + at[14] / 255.0f;
				w[3] += 1;
			}
		});
	}
}

static void vertexStage(void) { vertexStageOf(@"byParts"); }
// with SPIRV-Cross's own test for threads outside the region, an any() of three parts
static void vertexStageAsWritten(void) { vertexStageOf(@"main0"); }

// A megathread from private memory
static void large(void)
{
	const NSUInteger side = 1024;
	MTLStageInputOutputDescriptor *in = [MTLStageInputOutputDescriptor stageInputOutputDescriptor];
	attribute(in, 0, MTLAttributeFormatFloat4, 0, 1), attribute(in, 1, MTLAttributeFormatFloat4, 16, 2);
	layout(in, 1, 32, MTLStepFunctionThreadPositionInGridX, 1), layout(in, 2, 32, MTLStepFunctionThreadPositionInGridY, 1);
	id<MTLComputePipelineState> p = made(@"two", in);
	if (!p)
		return;
	id<MTLBuffer> from = vertices((uint32_t)side), card = [gDevice newBufferWithLength:from.length options:MTLResourceStorageModePrivate], out = shared(NULL, side * side * 32);
	id<MTLCommandBuffer> cb = [gQueue commandBuffer];
	id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
	[b copyFromBuffer:from sourceOffset:0 toBuffer:card destinationOffset:0 size:from.length];
	[b endEncoding];
	id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
	[e setComputePipelineState:p];
	[e setBuffer:out offset:0 atIndex:0];
	[e setBuffer:card offset:0 atIndex:1];
	[e setBuffer:card offset:0 atIndex:2];
	[e dispatchThreads:MTLSizeMake(side, side, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
	[e endEncoding];
	if (finish(cb))
		compare(out, 2 * side * side, @"1024 x 1024", ^(NSUInteger i, float v[4]) { vertexOf((uint32_t)(i & 1 ? i / 2 / side : i / 2 % side), i & 1, v); });
}

// What lies past a buffer's end is not read: Metal leaves the values open, here they are those of a missing attribute, (0, 0, 0, 1).
// The buffers lie in a heap full of another number, so that a read past one's end shows (and does not fault).
static void pastTheEnd(void)
{
	enum { kGrid = 48 };
	const NSUInteger page = 16384, whole = 1 << 20;   // (index 60000's four bytes are inside, too)
	MTLStageInputOutputDescriptor *in = [MTLStageInputOutputDescriptor stageInputOutputDescriptor];
	attribute(in, 0, MTLAttributeFormatFloat4, 0, 1), attribute(in, 1, MTLAttributeFormatUChar2Normalized, 2, 2);
	layout(in, 1, 16, MTLStepFunctionThreadPositionInGridX, 1), layout(in, 2, 4, MTLStepFunctionThreadPositionInGridXIndexed, 1);
	in.indexBufferIndex = 9;
	id<MTLComputePipelineState> p = made(@"two", in);
	if (!p)
		return;
	MTLHeapDescriptor *hd = [MTLHeapDescriptor new];
	hd.type = MTLHeapTypePlacement, hd.size = whole, hd.storageMode = MTLStorageModeShared;
	id<MTLHeap> heap = [gDevice newHeapWithDescriptor:hd];
	id<MTLBuffer> all = [heap newBufferWithLength:whole options:MTLResourceStorageModeShared offset:0];
	id<MTLBuffer> from = [heap newBufferWithLength:page options:MTLResourceStorageModeShared offset:0];
	id<MTLBuffer> indices = [heap newBufferWithLength:2 * 40 options:MTLResourceStorageModeShared offset:whole / 2];
	if (!all || !from || !indices)
		return bad(@"no buffers in a heap");
	memset(all.contents, 0x42, whole);
	fillAny(from.contents, page, F32);
	uint16_t numbers[kGrid];
	for (int i = 0; i < kGrid; i++)
		numbers[i] = i % 3 == 2 ? 60000 : i;   // (some indices far outside, too)
	memcpy(indices.contents, numbers, 2 * 40);
	id<MTLBuffer> out = shared(NULL, kGrid * 32), none = shared(NULL, kGrid * 32);
	id<MTLCommandBuffer> cb = [gQueue commandBuffer];
	id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
	[e setComputePipelineState:p];
	[e setBuffer:none offset:0 atIndex:0];   // first with nothing bound to read from
	[e dispatchThreads:MTLSizeMake(kGrid, 1, 1) threadsPerThreadgroup:MTLSizeMake(16, 1, 1)];
	[e setBuffer:out offset:0 atIndex:0];
	[e setBuffer:from offset:page - 20 * 16 atIndex:1];   // 20 elements left
	[e setBuffer:from offset:page - 30 * 4 atIndex:2];     // 30, the last one's two bytes the buffer's last
	[e setBuffer:indices offset:0 atIndex:9];              // 40 indices
	[e dispatchThreads:MTLSizeMake(kGrid, 1, 1) threadsPerThreadgroup:MTLSizeMake(16, 1, 1)];
	[e endEncoding];
	if (!finish(cb))
		return;
	const uint16_t *const number = numbers;
	const Format f4 = { 0, F32, 4, "" }, u2 = { 0, U8N, 2, "" };
	const uint8_t *r = from.contents;
	compare(none, 2 * kGrid, @"nothing bound", ^(NSUInteger i, float v[4]) { (void)i; v[0] = v[1] = v[2] = 0, v[3] = 1; });
	compareWithin(1e-6f, out, 2 * kGrid, @"past the end", ^(NSUInteger i, float v[4]) {
		const NSUInteger n = i / 2, k = n < 40 ? number[n] : 0;   // (an index outside its buffer: 0)
		v[0] = v[1] = v[2] = 0, v[3] = 1;
		if (!(i & 1) && n < 20)
			decode(&f4, r + page - 20 * 16 + 16 * n, v);
		if (i & 1 && k < 30)
			decode(&u2, r + page - 30 * 4 + 4 * k + 2, v);
	});
}

int main(int argc, const char **argv)
{
	setvbuf(stdout, NULL, _IOLBF, 0);
	@autoreleasepool {
		gDevice = MTLCreateSystemDefaultDevice();
		gQueue = [gDevice newCommandQueue];
		NSError *error = nil;
		gLibrary = [gDevice newLibraryWithSource:kSource options:nil error:&error];
		if (!gLibrary) {
			printf("no device or library: %s\n", error.localizedDescription.UTF8String ?: "-");
			return 1;
		}
		printf("%s\n", gDevice.name.UTF8String);
		static const struct { const char *name; void (*run)(void); } cases[] = {
			{ "what must be refused", refusals },
			{ "49 formats into 32, 16 and 8 bit types", formats },
			{ "inputs of one to three parts", sizesOfInputs },
			{ "offsets, buffer and attribute indices", places },
			{ "step functions and rates", steps },
			{ "16 and 32 bit indices", indexed },
			{ "regions", regions },
			{ "strides given with the buffer", strides },
			{ "indirect regions and dispatches", indirect },
			{ "function constants", constants },
			{ "asynchronous, reflection, archives", ways },
			{ "indirect command buffers", indirectCommands },
			{ "a concurrent encoder", concurrent },
			{ "MoltenVK's vertex stage", vertexStage },
			{ "a million threads", large },
			{ "that stage as SPIRV-Cross writes it", vertexStageAsWritten },
			{ "past the end of buffers", pastTheEnd },
			{ "commands of buffers shaders encode into", commandsForShaders },
			{ "strides and region from the encoder", inherited },
			{ "group counts a kernel wrote", countsOfAKernel },
		};
		const int all = sizeof cases / sizeof cases[0];
		const int first = argc > 1 ? atoi(argv[1]) : 1, last = argc > 2 ? atoi(argv[2]) : argc > 1 ? first : all;
		int ran = 0, wrong = 0;
		for (int i = MAX(first, 1); i <= MIN(last, all); i++) {
			gWhy = nil, ran++;
			@autoreleasepool { cases[i - 1].run(); }
			wrong += gWhy != nil;
			printf("%2d %-42s %s%s\n", i, cases[i - 1].name, gWhy ? "WRONG  " : "ok", gWhy.UTF8String ?: "");
		}
		printf("%d of %d cases wrong\n", wrong, ran);
		return wrong || !ran;
	}
}
