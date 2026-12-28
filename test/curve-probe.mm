// curve-probe.mm: ray tracing against curves (MTLAccelerationStructureCurveGeometryDescriptor): every basis, round and flat, every end cap,
// connected segments, by an intersector, an intersection query, through an instance and an intersection function table.
// The answers expected are rtcurve.h's on the CPU, for the same rays; run on Apple's GPU it checks that file, on the card the driver.
// At most 1 ray in 50 may meet a curve on one side only (an edge, or where flat pieces meet), and 1 in 250 at another place; of straight flat
// ones 1 in 5, where two overlap (rtcurve.h).
//
//   clang++ -std=c++20 -fobjc-arc -O2 -arch x86_64 -mmacosx-version-min=14.0 -Isrc/gpubundle/driver -Isrc/gpubundle/helpers/air2amdgpu \
//     -framework Foundation -framework Metal test/curve-probe.mm -o curve-probe && ./curve-probe
#import <Metal/Metal.h>
#include "RDNA4RayTree.h"
#include "rtcurve.h"

static NSString *const kSource = @R"(
#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal; using namespace raytracing;
struct Ray { packed_float3 o; float a; packed_float3 d; float b; };
struct Hit { float t, u; uint type, prim; };
static ray rayOf(device const Ray &r) { return ray(r.o, r.d, r.a, r.b); }
kernel void plain(device const Ray *r [[buffer(0)]], device Hit *h [[buffer(1)]], primitive_acceleration_structure s [[buffer(2)]], uint i [[thread_position_in_grid]]) {
	intersector<curve_data> x;
	const auto k = x.intersect(rayOf(r[i]), s);
	h[i] = { k.distance, k.curve_parameter, (uint)k.type, k.primitive_id };
}
kernel void promised(device const Ray *r [[buffer(0)]], device Hit *h [[buffer(1)]], primitive_acceleration_structure s [[buffer(2)]], uint i [[thread_position_in_grid]]) {
	intersector<> x;   // (no curve data: only that curves are there)
	x.assume_geometry_type(geometry_type::curve);
	const auto k = x.intersect(rayOf(r[i]), s);
	h[i] = { k.distance, -1, (uint)k.type, k.primitive_id };
}
kernel void culled(device const Ray *r [[buffer(0)]], device Hit *h [[buffer(1)]], primitive_acceleration_structure s [[buffer(2)]], uint i [[thread_position_in_grid]]) {
	intersector<curve_data> x;
	x.set_geometry_cull_mode(geometry_cull_mode::curve);
	const auto k = x.intersect(rayOf(r[i]), s);
	h[i] = { k.distance, k.curve_parameter, (uint)k.type, k.primitive_id };
}
kernel void even(device const Ray *r [[buffer(0)]], device Hit *h [[buffer(1)]], primitive_acceleration_structure s [[buffer(2)]], uint i [[thread_position_in_grid]]) {
	intersection_params p;
	p.assume_geometry_type(geometry_type::curve);
	p.force_opacity(forced_opacity::non_opaque);
	intersection_query<curve_data> q(rayOf(r[i]), s, p);
	while (q.next())
		if (q.get_candidate_intersection_type() == intersection_type::curve && q.get_candidate_curve_distance() > 0 && q.get_candidate_curve_parameter() >= 0 &&
		    !(q.get_candidate_primitive_id() & 1))
			q.commit_curve_intersection();
	const bool any = q.get_committed_intersection_type() == intersection_type::curve;
	h[i] = { q.get_committed_distance(), any ? q.get_committed_curve_parameter() : 0, (uint)q.get_committed_intersection_type(), any ? q.get_committed_primitive_id() : 0 };
}
[[intersection(curve, curve_data, instancing)]] bool odd(uint p [[primitive_id]], float u [[curve_parameter]], float t [[distance]], const device uint *mask [[buffer(0)]]) {
	return (p & mask[0]) && u >= 0 && t > 0;
}
kernel void table(device const Ray *r [[buffer(0)]], device Hit *h [[buffer(1)]], instance_acceleration_structure s [[buffer(2)]],
                  intersection_function_table<curve_data, instancing> f [[buffer(3)]], uint i [[thread_position_in_grid]]) {
	intersector<curve_data, instancing> x;
	x.assume_geometry_type(geometry_type::curve);
	const auto k = x.intersect(rayOf(r[i]), s, 0xff, f);
	h[i] = { k.distance, k.curve_parameter, (uint)k.type, k.primitive_id };
}
kernel void given(device const Ray *r [[buffer(0)]], device Hit *h [[buffer(1)]], primitive_acceleration_structure s [[buffer(2)]], uint i [[thread_position_in_grid]]) {
	intersector<curve_data> x;
	const auto k = x.intersect(rayOf(r[i]), s);   // (each segment's own number + 100 as its data)
	h[i] = { k.distance, k.curve_parameter, (uint)k.type, k.type == intersection_type::none ? 0 : *(const device uint *)k.primitive_data - 100 };
}
)";

typedef struct { float o[3], a, d[3], b; } Ray;
typedef struct { float t, u; uint32_t type, prim; } Hit;
enum { kRays = 4096, kPoints = 13 };
static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static int wrong;

static void check(const char *what, BOOL ok)
{
	printf("%-62s %s\n", what, ok ? "ok" : "WRONG");
	wrong += !ok;
}

static id<MTLAccelerationStructure> build(MTLAccelerationStructureDescriptor *d)
{
	const MTLAccelerationStructureSizes z = [dev accelerationStructureSizesWithDescriptor:d];
	id<MTLAccelerationStructure> s = [dev newAccelerationStructureWithSize:z.accelerationStructureSize];
	id<MTLCommandBuffer> cb = [queue commandBuffer];
	id<MTLAccelerationStructureCommandEncoder> e = [cb accelerationStructureCommandEncoder];
	[e buildAccelerationStructure:s descriptor:d scratchBuffer:[dev newBufferWithLength:std::max(z.buildScratchBufferSize, (NSUInteger)16) options:MTLResourceStorageModePrivate] scratchBufferOffset:0];
	[e endEncoding];
	[cb commit];
	[cb waitUntilCompleted];
	if (cb.error) {
		printf("build: %s\n", cb.error.localizedDescription.UTF8String);
		exit(1);
	}
	return s;
}

struct Curves { std::vector<uint32_t> index; std::vector<RtPoint> beziers; float points[kPoints][3], radii[kPoints]; int n, basis, type, caps; };

static Curves curves(int basis, int n, int type, int caps)
{
	Curves c;
	c.n = n, c.basis = basis, c.type = type, c.caps = caps;
	for (int i = 0; i < kPoints; i++) {
		c.points[i][0] = 0.5f * i + 0.3f * (float)drand48();
		c.points[i][1] = 2 * (float)drand48() - 1;
		c.points[i][2] = 2 * (float)drand48() - 1;
		c.radii[i] = 0.05f + 0.15f * (float)drand48();
	}
	const uint32_t next = basis == 3 ? n - 1 : 1;   // a line of connected segments, one left out in its middle
	for (uint32_t i = 0; i + n <= kPoints; i += next)
		if (i / next != (kPoints - n) / next / 2)
			c.index.push_back(i);
	for (uint32_t first : c.index) {
		float p[4][4] = {}, b[4][4];
		for (int k = 0; k < n; k++)
			p[k][0] = c.points[first + k][0], p[k][1] = c.points[first + k][1], p[k][2] = c.points[first + k][2], p[k][3] = c.radii[first + k];
		rtBezier(p, n, basis, b);
		for (int k = 0; k < 4; k++)
			c.beziers.push_back({ b[k][0], b[k][1], b[k][2], b[k][3] });
	}
	return c;
}

static MTLPrimitiveAccelerationStructureDescriptor *described(const Curves &c, BOOL opaque, BOOL data)
{
	MTLAccelerationStructureCurveGeometryDescriptor *g = [MTLAccelerationStructureCurveGeometryDescriptor descriptor];
	std::vector<uint16_t> index(c.index.begin(), c.index.end());
	std::vector<uint32_t> numbers;
	for (uint32_t i = 0; i < c.index.size(); i++)
		numbers.push_back(100 + i);
	g.controlPointBuffer = [dev newBufferWithBytes:c.points length:sizeof c.points options:0];
	g.controlPointCount = kPoints;
	g.radiusBuffer = [dev newBufferWithBytes:c.radii length:sizeof c.radii options:0];
	g.indexBuffer = [dev newBufferWithBytes:index.data() length:2 * index.size() options:0];
	g.indexType = MTLIndexTypeUInt16;
	g.segmentCount = index.size();
	g.segmentControlPointCount = c.n;
	g.curveType = (MTLCurveType)c.type;
	g.curveBasis = (MTLCurveBasis)c.basis;
	g.curveEndCaps = (MTLCurveEndCaps)c.caps;
	g.opaque = opaque;
	if (data) {
		g.primitiveDataBuffer = [dev newBufferWithBytes:numbers.data() length:4 * numbers.size() options:0];
		g.primitiveDataElementSize = g.primitiveDataStride = 4;
	}
	MTLPrimitiveAccelerationStructureDescriptor *d = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
	d.geometryDescriptors = @[ g ];
	return d;
}

// What the CPU finds; keep: which segments count (0 all, 1 odd, 2 even)
static Hit expected(const Curves &c, const Ray &r, int keep)
{
	Hit best = { r.b, 0, 0, 0 };
	const uint32_t next = c.basis == 3 ? c.n - 1 : 1;
	for (uint32_t i = 0; i < c.index.size(); i++) {
		if (keep && (i & 1) != (keep == 1))
			continue;
		const bool before = i && c.index[i - 1] + next == c.index[i], after = i + 1 < c.index.size() && c.index[i] + next == c.index[i + 1];
		const int joint = c.basis == 2 ? 2 : 0;
		const RtCurveHit h = rtCurve(&c.beziers[4 * i], c.type, c.basis == 2, before ? joint : c.caps, after ? joint : c.caps,
		                             (RtPoint) { r.o[0], r.o[1], r.o[2], 0 }, (RtPoint) { r.d[0], r.d[1], r.d[2], 0 }, r.a, best.t);
		if (h.hit)
			best = (Hit) { h.t, h.u, 3, i };
	}
	return best;
}

static id<MTLLibrary> library;
static id<MTLBuffer> shoot(NSString *name, const std::vector<Ray> &rays, id<MTLAccelerationStructure> s, id<MTLAccelerationStructure> below, int function)
{
	NSError *e = nil;
	MTLComputePipelineDescriptor *d = [MTLComputePipelineDescriptor new];
	d.computeFunction = [library newFunctionWithName:name];
	id<MTLFunction> odd = nil;
	if (function) {
		MTLIntersectionFunctionDescriptor *f = [MTLIntersectionFunctionDescriptor new];
		f.name = @"odd";
		odd = [library newIntersectionFunctionWithDescriptor:f error:&e];
		d.linkedFunctions = [MTLLinkedFunctions linkedFunctions];
		d.linkedFunctions.functions = @[ odd ];
	}
	id<MTLComputePipelineState> p = [dev newComputePipelineStateWithDescriptor:d options:0 reflection:nil error:&e];
	if (!p) {
		printf("%s: %s\n", name.UTF8String, e.localizedDescription.UTF8String);
		exit(1);
	}
	id<MTLBuffer> hits = [dev newBufferWithLength:rays.size() * sizeof(Hit) options:0];
	id<MTLCommandBuffer> cb = [queue commandBuffer];
	id<MTLComputeCommandEncoder> x = [cb computeCommandEncoder];
	[x setComputePipelineState:p];
	[x setBuffer:[dev newBufferWithBytes:rays.data() length:rays.size() * sizeof(Ray) options:0] offset:0 atIndex:0];
	[x setBuffer:hits offset:0 atIndex:1];
	[x setAccelerationStructure:s atBufferIndex:2];
	if (function) {
		MTLIntersectionFunctionTableDescriptor *t = [MTLIntersectionFunctionTableDescriptor new];
		t.functionCount = 1;
		id<MTLIntersectionFunctionTable> table = [p newIntersectionFunctionTableWithDescriptor:t];
		const uint32_t mask = 1;
		[table setBuffer:[dev newBufferWithBytes:&mask length:4 options:0] offset:0 atIndex:0];
		[table setFunction:[p functionHandleWithFunction:odd] atIndex:0];
		const MTLIntersectionFunctionSignature signature = MTLIntersectionFunctionSignatureCurveData | MTLIntersectionFunctionSignatureInstancing;
		if (function == 2)
			[table setOpaqueCurveIntersectionFunctionWithSignature:signature atIndex:0];
		else if (function == 3)
			[table setOpaqueCurveIntersectionFunctionWithSignature:signature withRange:NSMakeRange(0, 1)];
		[x setIntersectionFunctionTable:table atBufferIndex:3];
		[x useResource:below usage:MTLResourceUsageRead];
	}
	[x dispatchThreads:MTLSizeMake(rays.size(), 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
	[x endEncoding];
	[cb commit];
	[cb waitUntilCompleted];
	if (cb.error)
		printf("%s: %s\n", name.UTF8String, cb.error.localizedDescription.UTF8String), wrong++;
	return hits;
}

static void compare(NSString *what, const Curves &c, const std::vector<Ray> &rays, id<MTLBuffer> hits, int keep, bool parameter)
{
	int met = 0, one = 0, place = 0;
	for (size_t i = 0; i < rays.size(); i++) {
		const Hit h = ((const Hit *)hits.contents)[i], e = expected(c, rays[i], keep);
		if (h.type != e.type) {
			one++;
			continue;
		}
		met += e.type == 3;
		place += e.type == 3 && (fabsf(h.t - e.t) > 1e-3f || (h.prim == e.prim && parameter && fabsf(h.u - e.u) > 4e-3f));
	}
	char line[128];
	snprintf(line, sizeof line, "%s: %d met, %d on one side, %d elsewhere", what.UTF8String, met, one, place);
	check(line, met > (int)rays.size() / 20 && one <= met / 50 + 1 && place <= met / (c.type && c.basis == 2 ? 5 : 250) + 1);
}

int main()
{
	@autoreleasepool {
		dev = MTLCreateSystemDefaultDevice();
		queue = [dev newCommandQueue];
		printf("%s\n", dev.name.UTF8String);
		NSError *e = nil;
		MTLCompileOptions *o = [MTLCompileOptions new];
		o.languageVersion = MTLLanguageVersion3_1;
		o.fastMathEnabled = NO;
		if (!(library = [dev newLibraryWithSource:kSource options:o error:&e]))
			return printf("%s\n", e.localizedDescription.UTF8String), 1;
		srand48(7);
		std::vector<Ray> rays(kRays);
		for (Ray &r : rays) {
			const float to[3] = { 6.5f * (float)drand48(), 2 * (float)drand48() - 1, 2 * (float)drand48() - 1 };
			for (int k = 0; k < 3; k++)
				r.o[k] = (k ? 0 : 3) + 8 * (float)drand48() - 4, r.d[k] = to[k] - r.o[k];
			r.a = 0, r.b = 100;
		}
		const struct { int basis, n; const char *name; } kinds[] = { { 0, 3, "B-spline 3" }, { 0, 4, "B-spline 4" }, { 1, 4, "Catmull-Rom" }, { 2, 2, "linear" }, { 3, 3, "Bezier 3" }, { 3, 4, "Bezier 4" } };
		for (const auto &k : kinds)
			for (int type = 0; type < 2; type++)
				for (int caps = 0; caps < 3; caps++) {
					const Curves c = curves(k.basis, k.n, type, caps);
					compare([NSString stringWithFormat:@"%s %s caps %d", k.name, type ? "flat" : "round", caps], c, rays, shoot(@"plain", rays, build(described(c, YES, NO)), nil, 0), 0, true);
				}
		for (int type = 0; type < 2; type++) {
			const Curves c = curves(3, 4, type, 0);
			id<MTLAccelerationStructure> s = build(described(c, NO, YES));
			compare(@"without curve data", c, rays, shoot(@"promised", rays, s, nil, 0), 0, false);
			compare(@"a query that takes the even ones", c, rays, shoot(@"even", rays, s, nil, 0), 2, true);
			id<MTLBuffer> given = shoot(@"given", rays, s, nil, 0);
			compare(@"with data of the app's", c, rays, given, 0, true);
			int off = 0, none = 0;
			for (int i = 0; i < kRays; i++) {
				const Hit h = ((const Hit *)given.contents)[i], x = ((const Hit *)shoot(@"plain", { rays[i % 16] }, s, nil, 0).contents)[0];
				off += i < 16 && h.type && h.prim != x.prim;
				if (i >= 16)
					break;
			}
			check("the data is that of the segment met", !off);
			id<MTLBuffer> culled = shoot(@"culled", rays, s, nil, 0);
			for (int i = 0; i < kRays; i++)
				none += ((const Hit *)culled.contents)[i].type != 0;
			check("curves culled by the shader", !none);
			// through an instance that moves it by (1, 2, 3) and doubles it
			MTLInstanceAccelerationStructureDescriptor *d = [MTLInstanceAccelerationStructureDescriptor descriptor];
			MTLAccelerationStructureInstanceDescriptor one = {};
			for (int k = 0; k < 3; k++)
				one.transformationMatrix.columns[k].elements[k] = 2, one.transformationMatrix.columns[3].elements[k] = k + 1;
			one.mask = 0xff;
			d.instancedAccelerationStructures = @[ s ];
			d.instanceDescriptorBuffer = [dev newBufferWithBytes:&one length:sizeof one options:0];
			d.instanceCount = 1;
			std::vector<Ray> moved = rays;
			for (Ray &r : moved)
				for (int k = 0; k < 3; k++)
					r.o[k] = 2 * r.o[k] + k + 1, r.d[k] *= 2;
			id<MTLAccelerationStructure> top = build(d);
			compare(@"a function that takes the odd ones, through an instance", c, rays, shoot(@"table", moved, top, s, 1), 1, true);
			compare(@"the opaque curve function instead", c, rays, shoot(@"table", moved, top, s, 2), 0, true);
			compare(@"the opaque curve function for a range", c, rays, shoot(@"table", moved, top, s, 3), 0, true);
		}
		printf("curve-probe: %d wrong\n", wrong);
	}
	return wrong != 0;
}
