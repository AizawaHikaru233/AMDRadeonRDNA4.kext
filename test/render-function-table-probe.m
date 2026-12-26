// Function pointers in render pipelines: visible function tables of vertex and fragment functions, filled with the handles of a pipeline's
// linked functions. An entry for all, one for each pixel or vertex, large tables, two tables, tables changed between the draws of a pass,
// functions that read and write buffers, read and sample textures, take derivatives, discard and call each other, 64 functions, functions
// added to a finished pipeline (compute too), tables in argument buffers and mesh functions, indirect draws, several targets, scratch memory,
// and what is refused. Each pixel is compared with the CPU's own value.
//
//   clang -arch x86_64 -mmacosx-version-min=13.0 -fobjc-arc -framework Metal -framework Foundation test/render-function-table-probe.m \
//         -o render-function-table-probe
//   render-function-table-probe [<first case> [<last case>]]
// A device that does not say supportsFunctionPointersFromRender fails every case with nothing drawn. No case calls through an empty entry, past
// a table's end or without a table, which Metal leaves undefined.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <simd/simd.h>
#import <unistd.h>

static NSString *const kSource = @""
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"using F = float4(float2, float);\n"
"[[visible]] float4 plain(float2 p, float k) { return float4(p, k, 1); }\n"
"[[visible]] float4 swapped(float2 p, float k) { return float4(p.y, p.x, -k, 2); }\n"
"[[visible]] float4 product(float2 p, float k) { return float4(p.x * p.y, p * k, 3); }\n"
"[[visible]] float4 loop(float2 p, float k) { float s = 0; for (int i = 0; i < (int(p.x) & 7); i++) s = s * 2 + k; return float4(s, p, 4); }\n"
"[[visible]] float4 hole(float2 p, float k) { if ((int(p.x) + int(p.y)) % 3 == 0) discard_fragment(); return float4(p, k, 5); }\n"
"[[visible]] float4 late(float2 p, float k) { return float4(k, k, p); }\n"
"#define V(n) [[visible]] float4 v##n(float2 p, float k) { return float4(n, p.x * n, p.y + n, k * n); }\n"
"#define V8(a) V(a##0) V(a##1) V(a##2) V(a##3) V(a##4) V(a##5) V(a##6) V(a##7)\n"
"V8(1) V8(2) V8(3) V8(4) V8(5) V8(6) V8(7) V8(8)\n"
"float2 corner(uint i) { uint c = i % 6; return float2(c == 1 || c == 2 || c == 4, c == 2 || c == 4 || c == 5); }\n"
"float4 at(float2 q) { return float4(q.x / 4 - 1, 1 - q.y / 4, 0, 1); }\n"
"using P = float4(uint);\n"
"float4 put(uint i) { return at(float2(i / 6 % 8, i / 48) + corner(i)); }\n"
"[[visible]] float4 place(uint i) { return put(i); }\n"
"[[visible]] float4 place2(uint i) { float4 p = at(corner(i)); return float4(p.x + float(i / 6 % 8) / 4, p.y - float(i / 48) / 4, 0, 1); }\n"
"[[visible]] float4 place3(uint i) { return at(float2(i / 6 % 8, i / 48) + corner(i)) * 2; }\n"
"struct VO { float4 p [[position]]; float4 c [[flat]]; };\n"
"vertex VO full(uint i [[vertex_id]]) { return { float4(float(i & 1) * 4 - 1, float(i >> 1) * 4 - 1, 0, 1), 0 }; }\n"
"vertex VO tiles(uint i [[vertex_id]], visible_function_table<F> t [[buffer(0)]], constant uint2 &n [[buffer(1)]]) {\n"
"	uint k = i / 6; return { put(i), t[n.x + k % n.y](float2(k % 8, k / 8), 3) }; }\n"
"vertex VO placed(uint i [[vertex_id]], visible_function_table<P> t [[buffer(3)]], visible_function_table<F> u [[buffer(29)]]) {\n"
"	uint k = i / 6; return { t[i % 3](i), u[k & 1](float2(k % 8, k / 8), 2) }; }\n"
"vertex VO instances(uint i [[vertex_id]], uint k [[instance_id]], visible_function_table<F> t [[buffer(0)]], constant uint2 &n [[buffer(1)]]) {\n"
"	return { put(k * 6 + i), t[n.x + k % n.y](float2(k % 8, k / 8), 3) }; }\n"
"fragment float4 pass(VO in [[stage_in]]) { return in.c; }\n"
"fragment float4 pick(VO in [[stage_in]], visible_function_table<F> t [[buffer(0)]], constant uint2 &n [[buffer(1)]]) {\n"
"	uint2 q = uint2(in.p.xy); return t[n.x + (q.x * 7 + q.y * 13) % n.y](float2(q), 3); }\n"
"fragment float4 tint(VO in [[stage_in]], visible_function_table<F> t [[buffer(0)]]) {\n"
"	uint2 q = uint2(in.p.xy); return t[q.x & 1](float2(q), in.c.x) + in.c; }\n"
"fragment float4 two(VO in [[stage_in]], visible_function_table<F> t [[buffer(29)]], visible_function_table<F> u [[buffer(30)]]) {\n"
"	uint2 q = uint2(in.p.xy); return t[q.x & 1](float2(q), 1) + u[q.y & 1](float2(q.yx), 2) * 100; }\n"
"fragment float4 either(VO in [[stage_in]], visible_function_table<F> t [[buffer(2)]], visible_function_table<F> u [[buffer(3)]]) {\n"
"	uint2 q = uint2(in.p.xy); visible_function_table<F> w = q.y & 4 ? t : u; return w[q.x & 1](float2(q), 6); }\n"
"using B = float4(uint, const device uint *, device atomic_uint *);\n"
"[[visible]] float4 look(uint i, const device uint *k, device atomic_uint *n) { atomic_fetch_add_explicit(n, 1, memory_order_relaxed); return float4(k[i & 15]); }\n"
"[[visible]] float4 turn(uint i, const device uint *k, device atomic_uint *n) { atomic_fetch_add_explicit(n + 1, 2, memory_order_relaxed); return float4(k[15 - (i & 15)], i, 0, 1); }\n"
"fragment float4 buffers(VO in [[stage_in]], visible_function_table<B> t [[buffer(0)]], const device uint *k [[buffer(1)]], device atomic_uint *n [[buffer(2)]]) {\n"
"	uint2 q = uint2(in.p.xy); return t[(q.x ^ q.y) & 1](q.x, k, n); }\n"
"using X = float4(texture2d<float>, texture2d<float>, uint2);\n"
"[[visible]] float4 reads(texture2d<float> a, texture2d<float> b, uint2 q) { return a.read(q); }\n"
"[[visible]] float4 reads2(texture2d<float> a, texture2d<float> b, uint2 q) { return b.read(q.yx) + 1; }\n"
"[[visible]] float4 samples(texture2d<float> a, texture2d<float> b, uint2 q) {\n"
"	constexpr sampler s(coord::pixel, filter::nearest); return b.sample(s, float2(q) + 0.5, level(0)) * 2; }\n"
"fragment float4 textures(VO in [[stage_in]], visible_function_table<X> t [[buffer(0)]], texture2d<float> a [[texture(0)]], texture2d<float> b [[texture(1)]]) {\n"
"	uint2 q = uint2(in.p.xy); return t[(q.x + q.y) % 3](a, b, q); }\n"
"using D = float4(texture2d<float>, float2);\n"
"[[visible]] float4 lod(texture2d<float> a, float2 p) { constexpr sampler s(address::repeat, filter::nearest, mip_filter::nearest); return a.sample(s, p / 64); }\n"
"[[visible]] float4 lod2(texture2d<float> a, float2 p) { constexpr sampler s(address::repeat, filter::nearest, mip_filter::nearest); return a.sample(s, p / 16) + 10; }\n"
"[[visible]] float4 slopes(texture2d<float> a, float2 p) { return float4(dfdx(p.x * 3 + p.y), dfdy(p.x + p.y * 5), fwidth(p.x), 1); }\n"
"fragment float4 derived(VO in [[stage_in]], visible_function_table<D> t [[buffer(0)]], constant uint2 &n [[buffer(1)]], texture2d<float> a [[texture(0)]]) {\n"
"	return t[n.x](a, in.p.xy); }\n"
"struct S { float3 v; uint n; };\n"
"[[visible]] half4 halves(uint i) { return half4(i & 63, 1, 2, 3); }\n"
"[[visible]] int whole(int i, short j) { return i * j; }\n"
"[[visible]] S grow(S s, float f) { s.v *= f; s.n += 1; return s; }\n"
"[[visible]] bool odd(uint i) { return i & 1; }\n"
"[[visible]] void add(thread float4 &to, float f) { to += f; }\n"
"fragment float4 kinds(VO in [[stage_in]], visible_function_table<half4(uint)> a [[buffer(0)]], visible_function_table<int(int, short)> b [[buffer(1)]],\n"
"	visible_function_table<S(S, float)> c [[buffer(2)]], visible_function_table<bool(uint)> d [[buffer(3)]], visible_function_table<void(thread float4 &, float)> e [[buffer(4)]]) {\n"
"	uint2 q = uint2(in.p.xy); S s = c[0]({ float3(q.x, q.y, 1), q.x }, 2); float4 r = float4(a[0](q.x).x, b[0](q.y, -3), s.v.y + s.v.z, s.n);\n"
"	if (d[0](q.x)) e[0](r, 1000); return r; }\n"
"using N = float4(float2, visible_function_table<F>);\n"
"[[visible]] float4 nest(float2 p, visible_function_table<F> t) { return t[0](p, 3) + t[1](p, 2); }\n"
"fragment float4 nested(VO in [[stage_in]], visible_function_table<F> t [[buffer(0)]], visible_function_table<N> u [[buffer(1)]]) {\n"
"	return u[0](float2(uint2(in.p.xy)), t); }\n"
"struct A { visible_function_table<F> t; array<visible_function_table<F>, 2> u; };\n"
"fragment float4 inside(VO in [[stage_in]], constant A &a [[buffer(0)]]) {\n"
"	uint2 q = uint2(in.p.xy); return a.t[q.x & 1](float2(q), 2) + a.u[q.y & 1][0](float2(q), 1) * 100; }\n"
"[[visible]] float4 big(float2 p, float k) { float t[64]; for (int i = 0; i < 64; i++) t[i] = p.x + i; t[int(p.y) & 63] = k;\n"
"	float s = 0; for (int i = 0; i < 64; i++) s += t[(i * int(p.y)) & 63]; return float4(s, p, 6); }\n"
"[[visible]] float4 huge(float2 p, float k) { float t[1024]; for (int i = 0; i < 1024; i++) t[i] = p.x + i; t[int(p.y) & 1023] = k;\n"
"	float s = 0; for (int i = 0; i < 1024; i++) s += t[(i * int(p.y)) & 1023]; return float4(s, p, 6); }\n"
"struct R; using RF = float4(float2, const device R *);\n"
"struct R { visible_function_table<RF> t; };\n"
"[[visible]] float4 again(float2 p, const device R *r) { return p.x < 1 ? float4(p, 0, 0) : r->t[0](p - 1, r) + 1; }\n"
"fragment float4 loops(VO in [[stage_in]], const device R *r [[buffer(0)]]) { return r->t[0](in.p.xy, r); }\n"
"fragment float4 asks(VO in [[stage_in]], visible_function_table<F> t [[buffer(0)]]) {\n"
"	uint2 q = uint2(in.p.xy); uint i = q.x % (t.size() + 1); if (i == t.size() || t.empty()) return float4(t.size(), t.empty(), 0, -8);\n"
"	auto f = t[i]; return f == nullptr ? float4(-9) : f(float2(q), 3); }\n"
"struct Three { float4 a [[color(0)]]; float4 b [[color(1)]]; float4 c [[color(2)]]; };\n"
"fragment Three targets(VO in [[stage_in]], visible_function_table<F> t [[buffer(0)]]) {\n"
"	uint2 q = uint2(in.p.xy); return { t[q.x & 1](float2(q), 1), t[q.y & 1](float2(q), 2), t[2](float2(q), 3) }; }\n"
"fragment float4 sloped(VO in [[stage_in]], visible_function_table<F> t [[buffer(0)]], constant uint2 &n [[buffer(1)]]) {\n"
"	float4 v = t[n.x](in.p.xy, 3); return float4(dfdx(v.x), dfdy(v.x), dfdx(v.y), dfdy(v.y)); }\n"
"fragment float4 numbered(VO in [[stage_in]], uint id [[primitive_id]]) { return in.c + float4(id, 0, 0, 0); }\n"
"using VB = float4(uint, const device float4 *, texture2d<float>);\n"
"[[visible]] float4 fetch(uint k, const device float4 *b, texture2d<float> a) { return b[k]; }\n"
"[[visible]] float4 texel(uint k, const device float4 *b, texture2d<float> a) { return a.read(uint2(k, 1)) + b[0]; }\n"
"vertex VO fetched(uint i [[vertex_id]], visible_function_table<VB> t [[buffer(0)]], const device float4 *b [[buffer(1)]], texture2d<float> a [[texture(0)]]) {\n"
"	uint k = i / 6; return { put(i), t[k & 1](k, b, a) }; }\n"
"using MM = mesh<VO, void, 4, 2, topology::triangle>;\n"
"struct Pay { float4 c; };\n"
"[[object]] void lay(object_data Pay &p [[payload]], mesh_grid_properties g, constant A &a [[buffer(0)]]) {\n"
"	p.c = a.t[1](float2(1, 2), 5); g.set_threadgroups_per_grid(uint3(64, 1, 1)); }\n"
"template <typename M> void tile(M m, uint k, float4 c) { const uint at6[4] = { 0, 1, 5, 2 }; const uchar q[6] = { 0, 1, 2, 2, 1, 3 };\n"
"	m.set_primitive_count(2); for (uint i = 0; i < 4; i++) m.set_vertex(i, VO{ put(k * 6 + at6[i]), c }); for (uint i = 0; i < 6; i++) m.set_index(i, q[i]); }\n"
"[[mesh]] void meshed(MM m, uint k [[threadgroup_position_in_grid]], constant A &a [[buffer(0)]]) { tile(m, k, a.t[k & 1](float2(k % 8, k / 8), 3)); }\n"
"[[mesh]] void laid(MM m, uint k [[threadgroup_position_in_grid]], const object_data Pay &p [[payload]], constant A &a [[buffer(0)]]) {\n"
"	tile(m, k, a.t[k & 1](float2(k % 8, k / 8), 3) + p.c); }\n"
"kernel void count(device float4 *out [[buffer(0)]], visible_function_table<F> t [[buffer(1)]], constant uint2 &n [[buffer(2)]],\n"
"	uint i [[thread_position_in_grid]]) { out[i] = t[n.x + i % n.y](float2(i, i & 15), 3); }\n";

enum { kSide = 64, kThreads = 1024 };
static id<MTLDevice> device;
static id<MTLLibrary> library;
static id<MTLCommandQueue> queue;
static int cases, failed, skipped, number, first, last = 1 << 30;
static const vector_float4 kClear = { -1, -2, -3, -4 };

static void check(BOOL ok, NSString *what)
{
	printf("%s %d %s\n", ok ? "ok  " : "FAIL", number, what.UTF8String);
	fflush(stdout);
	cases++, failed += !ok;
}
static BOOL wanted(void) { return ++number >= first && number <= last; }

static id<MTLFunction> function(NSString *name) { return name ? [library newFunctionWithName:name] : nil; }
static NSArray<id<MTLFunction>> *functions(NSArray<NSString *> *names)
{
	NSMutableArray *all = [NSMutableArray array];
	for (NSString *name in names)
		[all addObject:function(name)];
	return all;
}
static MTLLinkedFunctions *links(NSArray<NSString *> *names)
{
	MTLLinkedFunctions *l = [MTLLinkedFunctions linkedFunctions];
	l.functions = functions(names);
	return l;
}

static MTLRenderPipelineDescriptor *describe(NSString *vertex, NSArray<NSString *> *vertexLinked, NSString *fragment, NSArray<NSString *> *fragmentLinked)
{
	MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
	d.vertexFunction = function(vertex), d.fragmentFunction = function(fragment);
	if (vertexLinked)
		d.vertexLinkedFunctions = links(vertexLinked);
	if (fragmentLinked)
		d.fragmentLinkedFunctions = links(fragmentLinked);
	d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA32Float;
	return d;
}
static id<MTLRenderPipelineState> made(MTLRenderPipelineDescriptor *d)
{
	NSError *error = nil;
	id<MTLRenderPipelineState> p = [device newRenderPipelineStateWithDescriptor:d error:&error];
	if (!p)
		printf("     %s / %s: %s\n", d.vertexFunction.name.UTF8String, d.fragmentFunction.name.UTF8String, error.localizedDescription.UTF8String ?: "no pipeline and no error");
	return p;
}

// A table of `stage` with the functions `names` in its entries
static id<MTLVisibleFunctionTable> table(id<MTLRenderPipelineState> p, MTLRenderStages stage, NSArray<NSString *> *names)
{
	MTLVisibleFunctionTableDescriptor *d = [MTLVisibleFunctionTableDescriptor visibleFunctionTableDescriptor];
	d.functionCount = names.count;
	id<MTLVisibleFunctionTable> t = [p newVisibleFunctionTableWithDescriptor:d stage:stage];
	NSMutableDictionary *handles = [NSMutableDictionary dictionary];
	for (NSUInteger i = 0; i < names.count; i++) {
		id<MTLFunctionHandle> h = handles[names[i]] ?: [p functionHandleWithFunction:function(names[i]) stage:stage];
		if (!h) {
			printf("     no handle for %s\n", names[i].UTF8String);
			return nil;
		}
		handles[names[i]] = h;
		[t setFunction:h atIndex:i];
	}
	return t;
}

static BOOL finished(id<MTLCommandBuffer> cb)
{
	dispatch_semaphore_t done = dispatch_semaphore_create(0);
	[cb addCompletedHandler:^(id<MTLCommandBuffer> b) { dispatch_semaphore_signal(done); }];
	[cb commit];
	if (dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC))) {
		printf("FAIL a command buffer did not finish in 5 s: stopped\n");
		exit(1);   // (nothing more for a card that may hang)
	}
	if (cb.status != MTLCommandBufferStatusCompleted)
		printf("     %s\n", cb.error.localizedDescription.UTF8String ?: "not completed");
	return cb.status == MTLCommandBufferStatusCompleted;
}

static MTLRenderPassDescriptor *passInto(id<MTLTexture> target)
{
	MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
	pass.colorAttachments[0].texture = target;
	pass.colorAttachments[0].loadAction = MTLLoadActionClear, pass.colorAttachments[0].storeAction = MTLStoreActionStore;
	pass.colorAttachments[0].clearColor = MTLClearColorMake(kClear.x, kClear.y, kClear.z, kClear.w);
	return pass;
}
static id<MTLTexture> image(NSUInteger levels, MTLTextureUsage usage)
{
	MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float width:kSide height:kSide mipmapped:NO];
	td.mipmapLevelCount = levels, td.usage = usage, td.storageMode = MTLStorageModeShared;
	return [device newTextureWithDescriptor:td];
}

typedef vector_float4 (^Pixel)(uint32_t x, uint32_t y);
static BOOL same(id<MTLTexture> target, Pixel expected)
{
	static vector_float4 is[kSide * kSide];
	[target getBytes:is bytesPerRow:kSide * 16 fromRegion:MTLRegionMake2D(0, 0, kSide, kSide) mipmapLevel:0];
	for (uint32_t i = 0; i < kSide * kSide; i++) {
		const vector_float4 want = expected(i % kSide, i / kSide);
		if (!simd_equal(is[i], want)) {
			printf("     pixel %u, %u: {%g %g %g %g}, not {%g %g %g %g}\n", i % kSide, i / kSide, is[i].x, is[i].y, is[i].z, is[i].w, want.x, want.y, want.z, want.w);
			return NO;
		}
	}
	return YES;
}
// What `encode` draws with `p` into a cleared target
static BOOL draws(id<MTLRenderPipelineState> p, Pixel expected, void (^encode)(id<MTLRenderCommandEncoder>))
{
	if (!p)
		return NO;
	@autoreleasepool {
		id<MTLTexture> target = image(1, MTLTextureUsageRenderTarget);
		id<MTLCommandBuffer> cb = [queue commandBuffer];
		id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:passInto(target)];
		[e setRenderPipelineState:p];
		encode(e);
		[e endEncoding];
		return finished(cb) && same(target, expected);
	}
}
static void range(id<MTLRenderCommandEncoder> e, BOOL vertex, uint32_t from, uint32_t count)
{
	const uint32_t n[2] = { from, count };
	if (vertex)
		[e setVertexBytes:n length:8 atIndex:1];
	else
		[e setFragmentBytes:n length:8 atIndex:1];
}

// The functions as the CPU has them, by name
static vector_float4 call(NSString *name, float x, float y, float k)
{
	if ([name isEqualToString:@"plain"]) return (vector_float4){ x, y, k, 1 };
	if ([name isEqualToString:@"swapped"]) return (vector_float4){ y, x, -k, 2 };
	if ([name isEqualToString:@"product"]) return (vector_float4){ x * y, x * k, y * k, 3 };
	if ([name isEqualToString:@"loop"]) {
		float s = 0;
		for (int i = 0; i < ((int)x & 7); i++)
			s = s * 2 + k;
		return (vector_float4){ s, x, y, 4 };
	}
	if ([name isEqualToString:@"hole"]) return ((int)x + (int)y) % 3 ? (vector_float4){ x, y, k, 5 } : kClear;
	if ([name isEqualToString:@"late"]) return (vector_float4){ k, k, x, y };
	if ([name isEqualToString:@"big"]) {
		float t[64], s = 0;
		for (int i = 0; i < 64; i++)
			t[i] = x + i;
		t[(int)y & 63] = k;
		for (int i = 0; i < 64; i++)
			s += t[(i * (int)y) & 63];
		return (vector_float4){ s, x, y, 6 };
	}
	const float n = [name substringFromIndex:1].floatValue;   // v<n>
	return (vector_float4){ n, x * n, y + n, k * n };
}
static uint32_t mixed(uint32_t x, uint32_t y, uint32_t n) { return (x * 7 + y * 13) % n; }

// `pick` over a table's entries from .. from + count - 1, whose functions are `names`
static BOOL picks(id<MTLRenderPipelineState> p, id<MTLVisibleFunctionTable> t, uint32_t from, uint32_t count, NSArray<NSString *> *names)
{
	return t && draws(p, ^(uint32_t x, uint32_t y) { return call(names[mixed(x, y, count)], x, y, 3); }, ^(id<MTLRenderCommandEncoder> e) {
		[e setFragmentVisibleFunctionTable:t atBufferIndex:0];
		range(e, NO, from, count);
		[e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
	});
}
// `tiles`: 8 x 8 tiles of 8 x 8 pixels, a function's value each
static BOOL tiled(id<MTLRenderPipelineState> p, id<MTLVisibleFunctionTable> t, uint32_t from, uint32_t count, NSArray<NSString *> *names)
{
	return t && draws(p, ^(uint32_t x, uint32_t y) { return call(names[(y / 8 * 8 + x / 8) % count], x / 8, y / 8, 3); }, ^(id<MTLRenderCommandEncoder> e) {
		[e setVertexVisibleFunctionTable:t atBufferIndex:0];
		range(e, YES, from, count);
		[e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:384];
	});
}

static id<MTLComputePipelineState> kernel(NSArray<NSString *> *linked, BOOL extensible)
{
	MTLComputePipelineDescriptor *d = [MTLComputePipelineDescriptor new];
	d.computeFunction = function(@"count");
	if (linked)
		d.linkedFunctions = links(linked);
	d.supportAddingBinaryFunctions = extensible;
	NSError *error = nil;
	id<MTLComputePipelineState> p = [device newComputePipelineStateWithDescriptor:d options:0 reflection:nil error:&error];
	if (!p)
		printf("     count: %s\n", error.localizedDescription.UTF8String ?: "no pipeline and no error");
	return p;
}
static id<MTLVisibleFunctionTable> kernelTable(id<MTLComputePipelineState> p, NSUInteger count, NSArray<NSString *> *names)
{
	MTLVisibleFunctionTableDescriptor *d = [MTLVisibleFunctionTableDescriptor visibleFunctionTableDescriptor];
	d.functionCount = count;
	id<MTLVisibleFunctionTable> t = [p newVisibleFunctionTableWithDescriptor:d];
	for (NSUInteger i = 0; i < names.count; i++)
		[t setFunction:[p functionHandleWithFunction:function(names[i])] atIndex:i];
	return t;
}
static BOOL counts(id<MTLComputePipelineState> p, id<MTLVisibleFunctionTable> t, NSArray<NSString *> *names)
{
	if (!p || !t)
		return NO;
	id<MTLBuffer> out = [device newBufferWithLength:16 * kThreads options:MTLResourceStorageModeShared];
	id<MTLCommandBuffer> cb = [queue commandBuffer];
	id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
	const uint32_t n[2] = { 0, (uint32_t)names.count };
	[e setComputePipelineState:p];
	[e setBuffer:out offset:0 atIndex:0];
	[e setVisibleFunctionTable:t atBufferIndex:1];
	[e setBytes:n length:8 atIndex:2];
	[e dispatchThreads:MTLSizeMake(kThreads, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
	[e endEncoding];
	BOOL ok = finished(cb);
	for (uint32_t i = 0; ok && i < kThreads; i++)
		if (!(ok = simd_equal(((vector_float4 *)out.contents)[i], call(names[i % names.count], i, i & 15, 3))))
			printf("     thread %u is wrong\n", i);
	return ok;
}

// The argument buffer `A` with `t` and twice `u`: addresses, as Metal 3 takes them
static id<MTLBuffer> argumentsWith(id<MTLVisibleFunctionTable> t, id<MTLVisibleFunctionTable> u, id<MTLVisibleFunctionTable> v)
{
	const MTLResourceID ids[3] = { t.gpuResourceID, u.gpuResourceID, v.gpuResourceID };
	return [device newBufferWithBytes:ids length:sizeof ids options:MTLResourceStorageModeShared];
}
static BOOL refused(MTLRenderPipelineDescriptor *d, NSString *because)
{
	NSError *why = nil;
	id<MTLRenderPipelineState> p = [device newRenderPipelineStateWithDescriptor:d error:&why];
	const BOOL ok = !p && [why.localizedDescription containsString:because];
	if (!ok)
		printf("     %s, not because of \"%s\": %s\n", p ? "a pipeline" : "refused", because.UTF8String, why.localizedDescription.UTF8String ?: "no error");
	return ok;
}
// 64 mesh threadgroups, a tile each, whose colour comes through a table in an argument buffer; with `object` more from an object function's
static BOOL meshes(BOOL object) API_AVAILABLE(macos(14.0))
{
	NSArray<NSString *> *names = @[ @"plain", @"swapped" ], *others = @[ @"loop", @"product" ];
	MTLMeshRenderPipelineDescriptor *d = [MTLMeshRenderPipelineDescriptor new];
	d.meshFunction = function(object ? @"laid" : @"meshed"), d.fragmentFunction = function(@"pass");
	d.meshLinkedFunctions = links(names);
	if (object)
		d.objectFunction = function(@"lay"), d.objectLinkedFunctions = links(others), d.payloadMemoryLength = 16, d.maxTotalThreadgroupsPerMeshGrid = 64;
	d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA32Float;
	NSError *why = nil;
	id<MTLRenderPipelineState> p = [device newRenderPipelineStateWithMeshDescriptor:d options:0 reflection:nil error:&why];
	if (!p)
		printf("     %s\n", why.localizedDescription.UTF8String ?: "no pipeline and no error");
	id<MTLVisibleFunctionTable> t = table(p, MTLRenderStageMesh, names), o = object ? table(p, MTLRenderStageObject, others) : nil;
	return p && t && (o || !object) && draws(p, ^(uint32_t x, uint32_t y) {
		return call(names[(x / 8) & 1], x / 8, y / 8, 3) + (object ? call(@"product", 1, 2, 5) : 0);
	}, ^(id<MTLRenderCommandEncoder> e) {
		[e setMeshBuffer:argumentsWith(t, t, t) offset:0 atIndex:0];
		[e useResource:t usage:MTLResourceUsageRead stages:MTLRenderStageMesh];
		if (object) {
			[e setObjectBuffer:argumentsWith(o, o, o) offset:0 atIndex:0];
			[e useResource:o usage:MTLResourceUsageRead stages:MTLRenderStageObject];
		}
		[e drawMeshThreadgroups:MTLSizeMake(object ? 1 : 64, 1, 1) threadsPerObjectThreadgroup:MTLSizeMake(1, 1, 1) threadsPerMeshThreadgroup:MTLSizeMake(1, 1, 1)];
	});
}

int main(int argc, char **argv)
{
	@autoreleasepool {
		alarm(40);
		if (argc > 1)
			first = atoi(argv[1]), last = atoi(argv[argc > 2 ? 2 : 1]);
		if (!(device = MTLCreateSystemDefaultDevice()))
			return 1;
		NSError *error = nil;
		library = [device newLibraryWithSource:kSource options:nil error:&error];
		queue = [device newCommandQueue];
		if (!library || !queue) {
			printf("no library: %s\n", error.localizedDescription.UTF8String);
			return 1;
		}
		enum { kCases = 59 };
		if (![(id)device supportsFunctionPointersFromRender]) {
			const int n = MIN(last, kCases) - MAX(first, 1) + 1;
			printf("the device does not support function pointers from render stages: nothing drawn\n%d of %d cases wrong\n", n, n);
			return 1;
		}
		const BOOL ours = [NSStringFromClass([(id)device class]) hasPrefix:@"RDNA4MTL"];
		const MTLRenderStages kVertex = MTLRenderStageVertex, kFragment = MTLRenderStageFragment;
		NSArray<NSString *> *four = @[ @"plain", @"swapped", @"product", @"loop" ];
		NSMutableArray<NSString *> *many = [NSMutableArray array], *all64 = [NSMutableArray array];
		for (int i = 0; i < 1000; i++)
			[many addObject:four[(i * 7 + i / 5) % 4]];
		for (int i = 0; i < 64; i++)
			[all64 addObject:[NSString stringWithFormat:@"v%d%d", 1 + i / 8, i % 8]];
		void (^whole)(id<MTLRenderCommandEncoder>) = ^(id<MTLRenderCommandEncoder> e) { [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3]; };

		// ---- fragment functions
		id<MTLRenderPipelineState> pick = made(describe(@"full", nil, @"pick", four));
		if (wanted()) {
			id<MTLFunctionHandle> h = [pick functionHandleWithFunction:function(@"product") stage:kFragment];
			check([h.name isEqualToString:@"product"] && h.functionType == MTLFunctionTypeVisible && h.device == device &&
			      ![pick functionHandleWithFunction:function(@"late") stage:kFragment] && ![pick functionHandleWithFunction:function(@"product") stage:kVertex],
			      @"a fragment function's handle, none for a function or a stage that is not linked");
		}
		for (uint32_t i = 0; i < 4; i++)   // 2-5
			if (wanted())
				check(picks(pick, table(pick, kFragment, four), i, 1, @[ four[i] ]), [NSString stringWithFormat:@"entry %u for all pixels: %@", i, four[i]]);
		if (wanted())
			check(picks(pick, table(pick, kFragment, four), 0, 4, four), @"four functions, chosen per pixel");
		if (wanted())
			check(picks(pick, table(pick, kFragment, four), 1, 3, @[ @"swapped", @"product", @"loop" ]), @"three of them, from entry 1 on");
		if (wanted())
			check(picks(pick, table(pick, kFragment, many), 0, 1000, many), @"a table of 1000 entries");
		if (wanted()) {   // 9: entries set as a range, the others left empty and not called
			MTLVisibleFunctionTableDescriptor *d = [MTLVisibleFunctionTableDescriptor visibleFunctionTableDescriptor];
			d.functionCount = 8;
			id<MTLVisibleFunctionTable> t = [pick newVisibleFunctionTableWithDescriptor:d stage:kFragment];
			const id<MTLFunctionHandle> h[2] = { [pick functionHandleWithFunction:function(@"loop") stage:kFragment], [pick functionHandleWithFunction:function(@"plain") stage:kFragment] };
			if (h[0] && h[1])
				[t setFunctions:h withRange:NSMakeRange(3, 2)];
			check(h[0] && h[1] && picks(pick, t, 3, 2, @[ @"loop", @"plain" ]), @"setFunctions:withRange:, the entries around them empty and not called");
		}
		for (int arrays = 0; arrays < 2; arrays++)   // 10, 11
			if (wanted()) {
				id<MTLRenderPipelineState> p = made(describe(@"full", nil, @"two", four));
				id<MTLVisibleFunctionTable> t = table(p, kFragment, @[ @"plain", @"loop" ]), u = table(p, kFragment, @[ @"product", @"swapped" ]);
				check(t && u && draws(p, ^(uint32_t x, uint32_t y) { return call(x & 1 ? @"loop" : @"plain", x, y, 1) + call(y & 1 ? @"swapped" : @"product", y, x, 2) * 100; },
				      ^(id<MTLRenderCommandEncoder> e) {
					if (arrays) {
						const id<MTLVisibleFunctionTable> tu[2] = { t, u };
						[e setFragmentVisibleFunctionTables:tu withBufferRange:NSMakeRange(29, 2)];
					} else {
						[e setFragmentVisibleFunctionTable:t atBufferIndex:29];
						[e setFragmentVisibleFunctionTable:u atBufferIndex:30];
					}
					whole(e);
				}), arrays ? @"two tables, set as an array" : @"two tables");
			}
		if (wanted()) {
			id<MTLRenderPipelineState> p = made(describe(@"full", nil, @"either", four));
			id<MTLVisibleFunctionTable> t = table(p, kFragment, @[ @"plain", @"loop" ]), u = table(p, kFragment, @[ @"product", @"swapped" ]);
			check(t && u && draws(p, ^(uint32_t x, uint32_t y) { return call(y & 4 ? (x & 1 ? @"loop" : @"plain") : (x & 1 ? @"swapped" : @"product"), x, y, 6); },
			      ^(id<MTLRenderCommandEncoder> e) {
				[e setFragmentVisibleFunctionTable:t atBufferIndex:2];
				[e setFragmentVisibleFunctionTable:u atBufferIndex:3];
				whole(e);
			}), @"the table itself chosen per pixel");
		}
		if (wanted()) {   // 13: four draws of a pass, a table each, which the app gives up before the command buffer runs
			check(draws(pick, ^(uint32_t x, uint32_t y) { const int k = y / 16; return call(four[(k + mixed(x, y, 2)) % 4], x, y, 3); }, ^(id<MTLRenderCommandEncoder> e) {
				range(e, NO, 0, 2);
				for (int k = 0; k < 4; k++)
					@autoreleasepool {
						[e setScissorRect:(MTLScissorRect){ 0, (NSUInteger)k * 16, kSide, 16 }];
						[e setFragmentVisibleFunctionTable:table(pick, kFragment, @[ four[k], four[(k + 1) % 4] ]) atBufferIndex:0];
						whole(e);
					}
			}), @"another table for each draw of a pass, kept by the command buffer");
		}
		if (wanted()) {
			id<MTLVisibleFunctionTable> t = table(pick, kFragment, four);
			const BOOL before = picks(pick, t, 0, 1, @[ @"plain" ]);
			[t setFunction:[pick functionHandleWithFunction:function(@"loop") stage:kFragment] atIndex:0];
			check(before && picks(pick, t, 0, 4, @[ @"loop", @"swapped", @"product", @"loop" ]), @"an entry changed between command buffers");
		}
		if (wanted()) {
			id<MTLRenderPipelineState> p = made(describe(@"full", nil, @"buffers", @[ @"look", @"turn" ]));
			id<MTLVisibleFunctionTable> t = table(p, kFragment, @[ @"look", @"turn" ]);
			id<MTLBuffer> k = [device newBufferWithLength:64 options:MTLResourceStorageModeShared], n = [device newBufferWithLength:16 options:MTLResourceStorageModeShared];
			for (uint32_t i = 0; i < 16; i++)
				((uint32_t *)k.contents)[i] = i * i + 5;
			memset(n.contents, 0, 16);
			const BOOL drawn = t && draws(p, ^(uint32_t x, uint32_t y) {
				const float v = (x & 15) * (x & 15) + 5, w = (15 - (x & 15)) * (15 - (x & 15)) + 5;
				return (x ^ y) & 1 ? (vector_float4){ w, x, 0, 1 } : (vector_float4){ v, v, v, v };
			}, ^(id<MTLRenderCommandEncoder> e) {
				[e setFragmentVisibleFunctionTable:t atBufferIndex:0];
				[e setFragmentBuffer:k offset:0 atIndex:1];
				[e setFragmentBuffer:n offset:0 atIndex:2];
				whole(e);
			});
			const uint32_t *v = n.contents;
			if (drawn && (v[0] != 2048 || v[1] != 4096))
				printf("     counted %u and %u, not 2048 and 4096\n", v[0], v[1]);
			check(drawn && v[0] == 2048 && v[1] == 4096, @"functions that read a buffer and add atomically");
		}
		if (wanted()) {
			id<MTLRenderPipelineState> p = made(describe(@"full", nil, @"textures", @[ @"reads", @"reads2", @"samples" ]));
			id<MTLVisibleFunctionTable> t = table(p, kFragment, @[ @"reads", @"reads2", @"samples" ]);
			id<MTLTexture> a = image(1, MTLTextureUsageShaderRead), b = image(1, MTLTextureUsageShaderRead);
			static vector_float4 texels[kSide * kSide];
			for (int k = 0; k < 2; k++) {
				for (int i = 0; i < kSide * kSide; i++)
					texels[i] = (vector_float4){ i, i % 7, k, i % 11 };
				[k ? b : a replaceRegion:MTLRegionMake2D(0, 0, kSide, kSide) mipmapLevel:0 withBytes:texels bytesPerRow:kSide * 16];
			}
			check(t && draws(p, ^(uint32_t x, uint32_t y) {
				const uint32_t which = (x + y) % 3, i = which == 1 ? x * kSide + y : y * kSide + x;
				const vector_float4 v = { i, i % 7, which != 0, i % 11 };
				return which == 0 ? v : which == 1 ? v + 1 : v * 2;
			}, ^(id<MTLRenderCommandEncoder> e) {
				[e setFragmentVisibleFunctionTable:t atBufferIndex:0];
				[e setFragmentTexture:a atIndex:0];
				[e setFragmentTexture:b atIndex:1];
				whole(e);
			}), @"functions that read and sample textures, chosen per pixel");
		}
		for (uint32_t i = 0; i < 3; i++)   // 17-19
			if (wanted()) {
				NSArray *names = @[ @"lod", @"lod2", @"slopes" ];
				id<MTLRenderPipelineState> p = made(describe(@"full", nil, @"derived", names));
				id<MTLVisibleFunctionTable> t = table(p, kFragment, names);
				id<MTLTexture> a = image(7, MTLTextureUsageShaderRead);
				static vector_float4 texels[kSide * kSide];
				for (int l = 0; l < 7; l++) {
					for (int n = 0; n < kSide * kSide; n++)
						texels[n] = (vector_float4){ l, l, l, l };
					[a replaceRegion:MTLRegionMake2D(0, 0, kSide >> l, kSide >> l) mipmapLevel:l withBytes:texels bytesPerRow:(kSide >> l) * 16];
				}
				check(t && draws(p, ^(uint32_t x, uint32_t y) { return i == 0 ? (vector_float4){ 0, 0, 0, 0 } : i == 1 ? (vector_float4){ 12, 12, 12, 12 } : (vector_float4){ 3, 5, 1, 1 }; },
				      ^(id<MTLRenderCommandEncoder> e) {
					[e setFragmentVisibleFunctionTable:t atBufferIndex:0];
					range(e, NO, i, 1);
					[e setFragmentTexture:a atIndex:0];
					whole(e);
				}), i == 2 ? @"a function that takes derivatives" : [NSString stringWithFormat:@"a function that samples at level %u by its derivatives", i * 2]);
			}
		if (wanted()) {
			id<MTLRenderPipelineState> p = made(describe(@"full", nil, @"pick", @[ @"hole", @"plain" ]));
			check(picks(p, table(p, kFragment, @[ @"hole" ]), 0, 1, @[ @"hole" ]), @"a function that discards");
		}
		if (wanted()) {
			id<MTLRenderPipelineState> p = made(describe(@"full", nil, @"pick", @[ @"hole", @"plain", @"loop" ]));
			check(picks(p, table(p, kFragment, @[ @"plain", @"hole", @"loop" ]), 0, 3, @[ @"plain", @"hole", @"loop" ]), @"one that discards beside two that do not, chosen per pixel");
		}
		if (wanted()) {
			id<MTLRenderPipelineState> p = made(describe(@"full", nil, @"kinds", @[ @"halves", @"whole", @"grow", @"odd", @"add" ]));
			NSArray<id<MTLVisibleFunctionTable>> *t = @[];
			for (NSString *name in @[ @"halves", @"whole", @"grow", @"odd", @"add" ]) {
				id<MTLVisibleFunctionTable> one = table(p, kFragment, @[ name ]);
				if (one)
					t = [t arrayByAddingObject:one];
			}
			check(t.count == 5 && draws(p, ^(uint32_t x, uint32_t y) { return (vector_float4){ x, y * -3.0f, y * 2.0f + 2, x + 1 } + (x & 1 ? 1000 : 0); },
			      ^(id<MTLRenderCommandEncoder> e) {
				for (NSUInteger i = 0; i < 5; i++)
					[e setFragmentVisibleFunctionTable:t[i] atBufferIndex:i];
				whole(e);
			}), @"functions that return half4, int, a struct, bool and nothing");
		}
		if (wanted()) {
			id<MTLRenderPipelineState> p = made(describe(@"full", nil, @"nested", @[ @"plain", @"loop", @"nest" ]));
			id<MTLVisibleFunctionTable> t = table(p, kFragment, @[ @"loop", @"plain" ]), u = table(p, kFragment, @[ @"nest" ]);
			check(t && u && draws(p, ^(uint32_t x, uint32_t y) { return call(@"loop", x, y, 3) + call(@"plain", x, y, 2); }, ^(id<MTLRenderCommandEncoder> e) {
				[e setFragmentVisibleFunctionTable:t atBufferIndex:0];
				[e setFragmentVisibleFunctionTable:u atBufferIndex:1];
				whole(e);
			}), @"a function that calls through a table it is given");
		}
		if (wanted()) {
			id<MTLRenderPipelineState> p = made(describe(@"full", nil, @"pick", all64));
			check(picks(p, table(p, kFragment, all64), 0, 64, all64), @"64 functions, chosen per pixel");
		}

		// ---- vertex functions
		id<MTLRenderPipelineState> tiles = made(describe(@"tiles", four, @"pass", nil));
		for (uint32_t i = 0; i < 4; i++)   // 25-28
			if (wanted())
				check(tiled(tiles, table(tiles, kVertex, four), i, 1, @[ four[i] ]), [NSString stringWithFormat:@"entry %u for all vertices: %@", i, four[i]]);
		if (wanted())
			check(tiled(tiles, table(tiles, kVertex, four), 0, 4, four), @"four functions, chosen per tile");
		if (wanted()) {
			id<MTLRenderPipelineState> p = made(describe(@"tiles", all64, @"pass", nil));
			check(tiled(p, table(p, kVertex, all64), 0, 64, all64), @"64 functions, chosen per tile");
		}
		if (wanted()) {
			id<MTLRenderPipelineState> p = made(describe(@"placed", @[ @"place", @"place2", @"place3", @"plain", @"loop" ], @"pass", nil));
			id<MTLVisibleFunctionTable> t = table(p, kVertex, @[ @"place", @"place2", @"place3" ]), u = table(p, kVertex, @[ @"loop", @"plain" ]);
			check(t && u && draws(p, ^(uint32_t x, uint32_t y) { return call((x / 8) & 1 ? @"plain" : @"loop", x / 8, y / 8, 2); }, ^(id<MTLRenderCommandEncoder> e) {
				[e setVertexVisibleFunctionTable:t atBufferIndex:3];
				[e setVertexVisibleFunctionTables:&u withBufferRange:NSMakeRange(29, 1)];
				[e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:384];
			}), @"positions from three functions, one for each vertex, and a second table");
		}
		if (wanted()) {
			id<MTLRenderPipelineState> p = made(describe(@"instances", four, @"pass", nil));
			id<MTLVisibleFunctionTable> t = table(p, kVertex, four);
			check(t && draws(p, ^(uint32_t x, uint32_t y) { return call(four[(x / 8) % 4], x / 8, y / 8, 3); }, ^(id<MTLRenderCommandEncoder> e) {
				[e setVertexVisibleFunctionTable:t atBufferIndex:0];
				range(e, YES, 0, 4);
				[e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6 instanceCount:64];
			}), @"a function for each instance");
		}

		// ---- both stages: tables at one index, whose functions have other numbers in the other stage
		if (wanted()) {
			id<MTLRenderPipelineState> p = made(describe(@"tiles", @[ @"plain", @"product", @"loop" ], @"tint", @[ @"swapped", @"loop", @"product" ]));
			id<MTLVisibleFunctionTable> t = table(p, kVertex, @[ @"loop", @"product" ]), u = table(p, kFragment, @[ @"product", @"swapped" ]);
			id<MTLVisibleFunctionTable> t2 = table(p, kVertex, @[ @"plain", @"plain" ]), u2 = table(p, kFragment, @[ @"loop", @"product" ]);
			check(t && u && t2 && u2 && draws(p, ^(uint32_t x, uint32_t y) {
				const BOOL lower = y >= 32;
				const vector_float4 c = call(lower ? @"plain" : (x / 8) & 1 ? @"product" : @"loop", x / 8, y / 8, 3);
				return call(lower ? (x & 1 ? @"product" : @"loop") : (x & 1 ? @"swapped" : @"product"), x, y, c.x) + c;
			}, ^(id<MTLRenderCommandEncoder> e) {
				range(e, YES, 0, 2);
				[e setVertexVisibleFunctionTable:t atBufferIndex:0];
				[e setFragmentVisibleFunctionTable:u atBufferIndex:0];
				[e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:192];
				[e setVertexVisibleFunctionTable:t2 atBufferIndex:0];
				[e setFragmentVisibleFunctionTable:u2 atBufferIndex:0];
				[e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:192 vertexCount:192];
			}), @"tables in both stages, both changed between two draws");
		}

		// ---- how pipelines are made
		if (wanted()) {
			MTLRenderPipelineDescriptor *d = describe(@"full", nil, @"pick", @[ @"loop" ]);
			d.fragmentLinkedFunctions.binaryFunctions = functions(@[ @"plain" ]);
			d.fragmentLinkedFunctions.privateFunctions = functions(@[ @"late" ]);
			__block id<MTLRenderPipelineState> p = nil;
			dispatch_semaphore_t done = dispatch_semaphore_create(0);
			[device newRenderPipelineStateWithDescriptor:d completionHandler:^(id<MTLRenderPipelineState> state, NSError *why) {
				p = state;
				dispatch_semaphore_signal(done);
			}];
			const BOOL late = dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 10 * NSEC_PER_SEC)) != 0;
			check(!late && picks(p, table(p, kFragment, @[ @"plain", @"loop" ]), 0, 2, @[ @"plain", @"loop" ]),
			      @"made asynchronously, with binaryFunctions and privateFunctions too");
		}
		if (wanted()) {   // 35: fragment functions added twice; the first pipeline's table goes on with the new ones, and takes their handles
			MTLRenderPipelineDescriptor *d = describe(@"full", nil, @"pick", @[ @"plain", @"loop" ]);
			d.supportAddingFragmentBinaryFunctions = YES;
			id<MTLRenderPipelineState> p[3] = { made(d) };
			id<MTLVisibleFunctionTable> t = table(p[0], kFragment, @[ @"plain", @"loop", @"loop" ]);
			BOOL ok = t && picks(p[0], t, 0, 3, @[ @"plain", @"loop", @"loop" ]);
			NSArray<NSString *> *more = @[ @"product", @"hole" ], *names = @[ @"plain", @"loop", @"loop" ];
			for (int i = 0; ok && i < 2; i++) {
				MTLRenderPipelineFunctionsDescriptor *a = [MTLRenderPipelineFunctionsDescriptor new];
				a.fragmentAdditionalBinaryFunctions = functions(@[ more[i] ]);
				NSError *why = nil;
				p[i + 1] = [p[i] newRenderPipelineStateWithAdditionalBinaryFunctions:a error:&why];
				if (!p[i + 1])
					printf("     %s\n", why.localizedDescription.UTF8String ?: "no pipeline and no error");
				ok = picks(p[i + 1], t, 0, 3, names);
				id<MTLFunctionHandle> h = [p[i + 1] functionHandleWithFunction:function(more[i]) stage:kFragment];
				[t setFunction:h atIndex:1 + i];
				names = i ? @[ @"plain", @"product", @"hole" ] : @[ @"plain", @"product", @"loop" ];
				ok = ok && h && picks(p[i + 1], t, 0, 3, names);
			}
			check(ok && picks(p[2], table(p[2], kFragment, @[ @"hole", @"loop", @"product", @"plain" ]), 0, 4, @[ @"hole", @"loop", @"product", @"plain" ]),
			      @"fragment functions added to a finished pipeline, twice");
		}
		if (wanted()) {
			MTLRenderPipelineDescriptor *d = describe(@"tiles", nil, @"pass", nil);
			d.supportAddingVertexBinaryFunctions = YES;
			MTLRenderPipelineFunctionsDescriptor *a = [MTLRenderPipelineFunctionsDescriptor new];
			a.vertexAdditionalBinaryFunctions = functions(four);
			id<MTLRenderPipelineState> p = [made(d) newRenderPipelineStateWithAdditionalBinaryFunctions:a error:nil];
			check(tiled(p, table(p, kVertex, four), 0, 4, four), @"vertex functions added to a pipeline without any");
		}
		if (wanted()) {   // 37: the same for a kernel
			id<MTLComputePipelineState> p = kernel(@[ @"plain", @"loop" ], YES), more = nil, most = nil;
			id<MTLVisibleFunctionTable> t = kernelTable(p, 4, @[ @"plain", @"loop" ]);
			BOOL ok = counts(p, t, @[ @"plain", @"loop" ]);
			NSError *why = nil;
			ok = ok && (more = [p newComputePipelineStateWithAdditionalBinaryFunctions:functions(@[ @"swapped", @"plain" ]) error:&why]);
			ok = ok && (most = [more newComputePipelineStateWithAdditionalBinaryFunctions:functions(@[ @"product" ]) error:&why]);
			if (!ok)
				printf("     %s\n", why.localizedDescription.UTF8String ?: "");
			ok = ok && counts(more, t, @[ @"plain", @"loop" ]);
			if (ok) {
				[t setFunction:[more functionHandleWithFunction:function(@"swapped")] atIndex:2];
				[t setFunction:[most functionHandleWithFunction:function(@"product")] atIndex:3];
			}
			check(ok && counts(most, t, @[ @"plain", @"loop", @"swapped", @"product" ]) && counts(most, kernelTable(most, 2, @[ @"product", @"swapped" ]), @[ @"product", @"swapped" ]),
			      @"functions added to a compute pipeline, twice");
		}
		if (wanted()) {
			id<MTLFunction> f[2] = {};
			NSError *why = nil;
			for (int i = 0; i < 2; i++) {
				MTLFunctionDescriptor *d = [MTLFunctionDescriptor functionDescriptor];
				d.name = i ? @"loop" : @"product", d.options = MTLFunctionOptionCompileToBinary;
				f[i] = [library newFunctionWithDescriptor:d error:&why];
			}
			if (!f[0] || !f[1]) {
				printf("skip %d functions compiled to binary: the library makes none (%s)\n", number, why.localizedDescription.UTF8String ?: "no error");
				skipped++;
			} else {
				MTLRenderPipelineDescriptor *d = describe(@"full", nil, @"pick", @[ @"plain" ]);
				d.fragmentLinkedFunctions.binaryFunctions = @[ f[0] ];
				d.supportAddingFragmentBinaryFunctions = YES;
				MTLRenderPipelineFunctionsDescriptor *a = [MTLRenderPipelineFunctionsDescriptor new];
				a.fragmentAdditionalBinaryFunctions = @[ f[1] ];
				id<MTLRenderPipelineState> p = [made(d) newRenderPipelineStateWithAdditionalBinaryFunctions:a error:&why];
				MTLVisibleFunctionTableDescriptor *td = [MTLVisibleFunctionTableDescriptor visibleFunctionTableDescriptor];
				td.functionCount = 2;
				id<MTLVisibleFunctionTable> t = [p newVisibleFunctionTableWithDescriptor:td stage:kFragment];
				BOOL ok = t != nil;
				for (int i = 0; i < 2; i++) {
					id<MTLFunctionHandle> h = [p functionHandleWithFunction:f[i] stage:kFragment];
					ok = ok && h;
					[t setFunction:h atIndex:i];
				}
				check(ok && picks(p, t, 0, 2, @[ @"product", @"loop" ]), @"functions compiled to binary, linked and added");
			}
		}

		// ---- tables in argument buffers, looked at by the shader, and with other kinds of draws
		for (int encoder = 0; encoder < 2; encoder++)   // 39, 40
			if (wanted()) {
				id<MTLRenderPipelineState> p = made(describe(@"full", nil, @"inside", four));
				id<MTLVisibleFunctionTable> t = table(p, kFragment, @[ @"plain", @"loop" ]), u = table(p, kFragment, @[ @"product" ]), v = table(p, kFragment, @[ @"swapped" ]);
				id<MTLBuffer> a = t && u && v ? argumentsWith(t, u, v) : nil;
				if (a && encoder) {
					memset(a.contents, 0, a.length);
					id<MTLArgumentEncoder> into = [function(@"inside") newArgumentEncoderWithBufferIndex:0];
					const id<MTLVisibleFunctionTable> uv[2] = { u, v };
					[into setArgumentBuffer:a offset:0];
					[into setVisibleFunctionTable:t atIndex:0];
					[into setVisibleFunctionTables:uv withRange:NSMakeRange(1, 2)];
				}
				check(a && draws(p, ^(uint32_t x, uint32_t y) { return call(x & 1 ? @"loop" : @"plain", x, y, 2) + call(y & 1 ? @"swapped" : @"product", x, y, 1) * 100; },
				      ^(id<MTLRenderCommandEncoder> e) {
					const id<MTLResource> all[3] = { t, u, v };
					[e useResources:all count:3 usage:MTLResourceUsageRead stages:kFragment];
					[e setFragmentBuffer:a offset:0 atIndex:0];
					whole(e);
				}), encoder ? @"tables in an argument buffer, by an argument encoder" : @"tables in an argument buffer, by their resource IDs");
			}
		for (int entries = 0; entries < 2; entries++)   // 41, 42: size() and empty(), and entries that are empty and not called
			if (wanted()) {
				id<MTLRenderPipelineState> p = made(describe(@"full", nil, @"asks", four));
				MTLVisibleFunctionTableDescriptor *d = [MTLVisibleFunctionTableDescriptor visibleFunctionTableDescriptor];
				d.functionCount = entries ? 3 : 1;
				id<MTLVisibleFunctionTable> t = [p newVisibleFunctionTableWithDescriptor:d stage:kFragment];
				if (entries)
					[t setFunction:[p functionHandleWithFunction:function(@"loop") stage:kFragment] atIndex:1];
				const uint32_t size = (uint32_t)d.functionCount;
				check(t && draws(p, ^(uint32_t x, uint32_t y) {
					const uint32_t i = x % (size + 1);
					return i == size ? (vector_float4){ size, 0, 0, -8 } : entries && i == 1 ? call(@"loop", x, y, 3) : (vector_float4){ -9, -9, -9, -9 };
				}, ^(id<MTLRenderCommandEncoder> e) {
					[e setFragmentVisibleFunctionTable:t atBufferIndex:0];
					whole(e);
				}), entries ? @"a shader that calls only the entries that are there" : @"a table's size, and an empty entry");
			}
		if (wanted()) {   // 43: the vertex function's handles are none of a fragment table's
			id<MTLRenderPipelineState> p = made(describe(@"tiles", @[ @"product", @"plain" ], @"asks", four));
			MTLVisibleFunctionTableDescriptor *d = [MTLVisibleFunctionTableDescriptor visibleFunctionTableDescriptor];
			d.functionCount = 1;
			id<MTLVisibleFunctionTable> t = [p newVisibleFunctionTableWithDescriptor:d stage:kFragment], u = table(p, kVertex, @[ @"plain" ]);
			if (ours) {   // (undefined elsewhere)
				[t setFunction:[p functionHandleWithFunction:function(@"product") stage:kVertex] atIndex:0];
				check(t && u && draws(p, ^(uint32_t x, uint32_t y) { return x & 1 ? (vector_float4){ 1, 0, 0, -8 } : (vector_float4){ -9, -9, -9, -9 }; }, ^(id<MTLRenderCommandEncoder> e) {
					[e setVertexVisibleFunctionTable:u atBufferIndex:0];
					range(e, YES, 0, 1);
					[e setFragmentVisibleFunctionTable:t atBufferIndex:0];
					[e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:384];
				}), @"another stage's handle leaves its entry empty");
			} else {
				printf("skip %d another stage's handle: this driver's answer only\n", number), skipped++;
			}
		}
		if (wanted()) {   // 44: the index from each draw's bytes
			id<MTLVisibleFunctionTable> t = table(pick, kFragment, four);
			check(t && draws(pick, ^(uint32_t x, uint32_t y) { return call(four[3 - y / 16], x, y, 3); }, ^(id<MTLRenderCommandEncoder> e) {
				[e setFragmentVisibleFunctionTable:t atBufferIndex:0];
				for (uint32_t k = 0; k < 4; k++) {
					[e setScissorRect:(MTLScissorRect){ 0, k * 16, kSide, 16 }];
					range(e, NO, 3 - k, 1);
					whole(e);
				}
			}), @"another entry for each draw of a pass");
		}
		if (wanted()) {   // 45: pipelines with other linked functions and one without, in one pass
			id<MTLRenderPipelineState> p = made(describe(@"full", nil, @"pick", @[ @"late", @"loop", @"plain" ])), none = made(describe(@"full", nil, @"pass", nil));
			id<MTLVisibleFunctionTable> t = table(pick, kFragment, @[ @"loop", @"product" ]), u = table(p, kFragment, @[ @"plain", @"late" ]);
			check(t && u && none && draws(pick, ^(uint32_t x, uint32_t y) {
				return y / 16 == 1 ? (vector_float4){ 0, 0, 0, 0 } : call(y / 16 == 2 ? (mixed(x, y, 2) ? @"late" : @"plain") : mixed(x, y, 2) ? @"product" : @"loop", x, y, 3);
			}, ^(id<MTLRenderCommandEncoder> e) {
				range(e, NO, 0, 2);
				[e setFragmentVisibleFunctionTable:t atBufferIndex:0];
				for (uint32_t k = 0; k < 4; k++) {
					[e setScissorRect:(MTLScissorRect){ 0, k * 16, kSide, 16 }];
					[e setRenderPipelineState:k == 1 ? none : k == 2 ? p : pick];
					if (k > 1)
						[e setFragmentVisibleFunctionTable:k == 2 ? u : t atBufferIndex:0];
					whole(e);
				}
			}), @"pipelines with other linked functions, and one with none, in one pass");
		}
		for (int indexed = 0; indexed < 2; indexed++)   // 46, 47
			if (wanted()) {
				id<MTLRenderPipelineState> p = made(describe(@"tiles", four, @"tint", @[ @"swapped", @"product" ]));
				id<MTLVisibleFunctionTable> t = table(p, kVertex, four), u = table(p, kFragment, @[ @"product", @"swapped" ]);
				uint16_t numbers[384];
				for (int i = 0; i < 384; i++)
					numbers[i] = i;
				const uint32_t arguments[5] = { 384, 1 };   // (the rest 0)
				id<MTLBuffer> indices = [device newBufferWithBytes:numbers length:sizeof numbers options:MTLResourceStorageModeShared];
				id<MTLBuffer> indirect = [device newBufferWithBytes:arguments length:sizeof arguments options:MTLResourceStorageModeShared];
				check(t && u && draws(p, ^(uint32_t x, uint32_t y) {
					const vector_float4 c = call(four[(x / 8) % 4], x / 8, y / 8, 3);
					return call(x & 1 ? @"swapped" : @"product", x, y, c.x) + c;
				}, ^(id<MTLRenderCommandEncoder> e) {
					range(e, YES, 0, 4);
					[e setVertexVisibleFunctionTable:t atBufferIndex:0];
					[e setFragmentVisibleFunctionTable:u atBufferIndex:0];
					if (indexed)
						[e drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexType:MTLIndexTypeUInt16 indexBuffer:indices indexBufferOffset:0 indirectBuffer:indirect indirectBufferOffset:0];
					else
						[e drawPrimitives:MTLPrimitiveTypeTriangle indirectBuffer:indirect indirectBufferOffset:0];
				}), indexed ? @"tables in both stages of an indexed indirect draw" : @"tables in both stages of an indirect draw");
			}
		if (wanted()) {   // 48
			MTLRenderPipelineDescriptor *d = describe(@"full", nil, @"targets", @[ @"plain", @"loop", @"product" ]);
			for (int i = 1; i < 3; i++)
				d.colorAttachments[i].pixelFormat = MTLPixelFormatRGBA32Float;
			id<MTLRenderPipelineState> p = made(d);
			id<MTLVisibleFunctionTable> t = table(p, kFragment, @[ @"plain", @"loop", @"product" ]);
			id<MTLTexture> into[3] = { image(1, MTLTextureUsageRenderTarget), image(1, MTLTextureUsageRenderTarget), image(1, MTLTextureUsageRenderTarget) };
			MTLRenderPassDescriptor *pass = passInto(into[0]);
			for (int i = 1; i < 3; i++)
				pass.colorAttachments[i] = [passInto(into[i]).colorAttachments[0] copy];
			BOOL ok = p && t;
			if (ok) {
				id<MTLCommandBuffer> cb = [queue commandBuffer];
				id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:pass];
				[e setRenderPipelineState:p];
				[e setFragmentVisibleFunctionTable:t atBufferIndex:0];
				whole(e);
				[e endEncoding];
				ok = finished(cb);
			}
			for (int i = 0; ok && i < 3; i++)
				ok = same(into[i], ^(uint32_t x, uint32_t y) { return call(i == 2 ? @"product" : (i ? y : x) & 1 ? @"loop" : @"plain", x, y, i + 1); });
			check(ok, @"three colour targets, a call for each");
		}
		if (wanted()) {
			id<MTLRenderPipelineState> p = made(describe(@"full", nil, @"sloped", @[ @"plain", @"swapped" ]));
			id<MTLVisibleFunctionTable> t = table(p, kFragment, @[ @"plain", @"swapped" ]);
			check(t && draws(p, ^(uint32_t x, uint32_t y) { return (vector_float4){ 0, 1, 1, 0 }; }, ^(id<MTLRenderCommandEncoder> e) {
				[e setFragmentVisibleFunctionTable:t atBufferIndex:0];
				range(e, NO, 1, 1);
				whole(e);
			}), @"derivatives of what a function returns");
		}
		if (wanted()) {   // 50: two draws at one depth: the second is seen only where the first one's function discarded
			MTLRenderPipelineDescriptor *d = describe(@"full", nil, @"pick", @[ @"hole", @"loop" ]);
			d.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
			id<MTLRenderPipelineState> p = made(d);
			id<MTLVisibleFunctionTable> t = table(p, kFragment, @[ @"hole", @"loop" ]);
			MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float width:kSide height:kSide mipmapped:NO];
			td.usage = MTLTextureUsageRenderTarget, td.storageMode = MTLStorageModePrivate;
			MTLDepthStencilDescriptor *ds = [MTLDepthStencilDescriptor new];
			ds.depthCompareFunction = MTLCompareFunctionLess, ds.depthWriteEnabled = YES;
			id<MTLTexture> target = image(1, MTLTextureUsageRenderTarget);
			MTLRenderPassDescriptor *pass = passInto(target);
			pass.depthAttachment.texture = [device newTextureWithDescriptor:td];
			pass.depthAttachment.loadAction = MTLLoadActionClear, pass.depthAttachment.clearDepth = 1;
			BOOL ok = p && t;
			if (ok) {
				id<MTLCommandBuffer> cb = [queue commandBuffer];
				id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:pass];
				[e setRenderPipelineState:p];
				[e setDepthStencilState:[device newDepthStencilStateWithDescriptor:ds]];
				[e setFragmentVisibleFunctionTable:t atBufferIndex:0];
				for (uint32_t k = 0; k < 2; k++) {
					range(e, NO, k, 1);
					whole(e);
				}
				[e endEncoding];
				ok = finished(cb);
			}
			check(ok && same(target, ^(uint32_t x, uint32_t y) { return call((x + y) % 3 ? @"hole" : @"loop", x, y, 3); }), @"a function that discards leaves the depth alone");
		}
		if (wanted()) {   // 51
			id<MTLRenderPipelineState> p = made(describe(@"tiles", four, @"numbered", nil));
			id<MTLVisibleFunctionTable> t = table(p, kVertex, four);
			check(t && draws(p, ^(uint32_t x, uint32_t y) {   // (a tile's triangles meet from its upper left to its lower right corner, and that line is the first one's)
				const uint32_t k = y / 8 * 8 + x / 8;
				vector_float4 v = call(four[k % 4], x / 8, y / 8, 3);
				v.x += 2 * k + (x % 8 < y % 8);
				return v;
			}, ^(id<MTLRenderCommandEncoder> e) {
				[e setVertexVisibleFunctionTable:t atBufferIndex:0];
				range(e, YES, 0, 4);
				[e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:384];
			}), @"vertex functions beside a fragment function that reads its primitive's number");
		}
		if (wanted()) {   // 52
			id<MTLRenderPipelineState> p = made(describe(@"fetched", @[ @"fetch", @"texel" ], @"pass", nil));
			id<MTLVisibleFunctionTable> t = table(p, kVertex, @[ @"fetch", @"texel" ]);
			id<MTLBuffer> b = [device newBufferWithLength:64 * 16 options:MTLResourceStorageModeShared];
			id<MTLTexture> a = image(1, MTLTextureUsageShaderRead);
			static vector_float4 texels[kSide * kSide];
			for (int i = 0; i < 64; i++)
				((vector_float4 *)b.contents)[i] = (vector_float4){ i + 1, i * 2, 7, i % 5 };
			for (int i = 0; i < kSide * kSide; i++)
				texels[i] = (vector_float4){ i, i % 7, 3, i % 11 };
			[a replaceRegion:MTLRegionMake2D(0, 0, kSide, kSide) mipmapLevel:0 withBytes:texels bytesPerRow:kSide * 16];
			check(t && draws(p, ^(uint32_t x, uint32_t y) {
				const uint32_t k = y / 8 * 8 + x / 8, i = kSide + k;
				return k & 1 ? (vector_float4){ i + 1, i % 7, 10, i % 11 } : (vector_float4){ k + 1, k * 2, 7, k % 5 };
			}, ^(id<MTLRenderCommandEncoder> e) {
				[e setVertexVisibleFunctionTable:t atBufferIndex:0];
				[e setVertexBuffer:b offset:0 atIndex:1];
				[e setVertexTexture:a atIndex:0];
				[e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:384];
			}), @"vertex functions that read a buffer and a texture");
		}

		// ---- refused, with a reason; nothing is drawn. These are this driver's answers.
		if (wanted()) {
			MTLRenderPipelineFunctionsDescriptor *a = [MTLRenderPipelineFunctionsDescriptor new];
			a.fragmentAdditionalBinaryFunctions = functions(@[ @"late" ]);
			NSError *why = nil;
			if (ours)
				check(![pick newRenderPipelineStateWithAdditionalBinaryFunctions:a error:&why] && why, @"functions added to a pipeline not made for it");
			else   // (Metal's validation stops the program)
				printf("skip %d functions added to a pipeline not made for it\n", number), skipped++;
		}
		if (wanted()) {   // 54
			if (ours)
				check(refused(describe(@"full", nil, @"pick", @[ @"plain", @"huge" ]), @"scratch") && refused(describe(@"tiles", @[ @"huge" ], @"pass", nil), @"scratch") &&
				      refused(describe(@"full", nil, @"loops", @[ @"again" ]), @"calls itself"), @"functions that cannot be translated: an error, not a pipeline that draws nothing");
			else
				printf("skip %d functions that cannot be translated\n", number), skipped++;
		}
		if (wanted()) {   // 55: linked by functions or by binaryFunctions alone, neither is archived; without them the function is, and is a miss for those with them
			NSError *no = nil, *no2 = nil, *miss = nil;
			id<MTLBinaryArchive> archive = [device newBinaryArchiveWithDescriptor:[MTLBinaryArchiveDescriptor new] error:&miss];
			MTLRenderPipelineDescriptor *d = describe(@"full", nil, @"pick", four), *binary = describe(@"full", nil, @"pick", nil), *none = [binary copy];
			binary.fragmentLinkedFunctions.binaryFunctions = functions(four);
			if (ours) {
				BOOL ok = archive && ![archive addRenderPipelineFunctionsWithDescriptor:d error:&no] && no && ![archive addRenderPipelineFunctionsWithDescriptor:binary error:&no2] && no2;
				ok = ok && [archive addRenderPipelineFunctionsWithDescriptor:none error:&miss];
				for (MTLRenderPipelineDescriptor *p in @[ d, binary, none ]) {
					p.binaryArchives = archive ? @[ archive ] : nil;
					ok = ok && (p == none) == ([device newRenderPipelineStateWithDescriptor:p options:MTLPipelineOptionFailOnBinaryArchiveMiss reflection:nil error:&miss] != nil);
				}
				check(ok, @"a binary archive with linked functions");
			} else {
				printf("skip %d a binary archive with linked functions\n", number), skipped++;
			}
		}

		// ---- scratch memory, and mesh and object functions
		if (wanted()) {
			id<MTLRenderPipelineState> p = made(describe(@"full", nil, @"pick", @[ @"plain", @"big" ]));
			check(picks(p, table(p, kFragment, @[ @"plain", @"big" ]), 0, 2, @[ @"plain", @"big" ]), @"a fragment function with a local array, chosen per pixel");
		}
		if (wanted()) {
			id<MTLRenderPipelineState> p = made(describe(@"tiles", @[ @"plain", @"big" ], @"pass", nil));
			check(tiled(p, table(p, kVertex, @[ @"plain", @"big" ]), 0, 2, @[ @"plain", @"big" ]), @"a vertex function with a local array, chosen per tile");
		}
		for (int object = 0; object < 2; object++)   // 58, 59
			if (wanted()) {
				BOOL ok = NO;
				if (@available(macOS 14.0, *))
					ok = meshes(object);
				check(ok, object ? @"tables of an object and a mesh function" : @"a mesh function's table");
			}
		if (skipped)
			printf("%d skipped\n", skipped);
		printf("%d of %d cases wrong\n", failed, cases);
		return failed != 0;
	}
}
