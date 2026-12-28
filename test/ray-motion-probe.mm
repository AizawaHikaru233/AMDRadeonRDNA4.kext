// Ray tracing of things that move and of instances of instances: primitive motion (triangles, boxes, curves), instance motion (matrices and
// components), max_levels, extended_limits, in intersectors, queries and intersection functions, on random scenes against a CPU that tries
// every triangle. Exit 1 when a case is wrong.
//
//   clang++ -std=c++17 -arch x86_64 -mmacosx-version-min=14.0 -Wno-unguarded-availability-new -fobjc-arc -framework Metal -framework Foundation \
//     test/ray-motion-probe.mm -o ray-motion-probe
#import <Metal/Metal.h>
#include <math.h>
#include <vector>

static NSString *const kSource = @"#include <metal_stdlib>\n"
"using namespace metal; using namespace raytracing;\n"
"struct Ray { packed_float3 o; float time; packed_float3 d; uint mask; };\n"
"struct Out { uint type, prim, geom, count; float distance, u, v, moved; uint id[4], user[4]; };\n"
"template <typename H> void one(H h, device Out &o) { o.type = uint(h.type); o.distance = h.distance; o.prim = h.primitive_id; o.geom = h.geometry_id;\n"
"  o.u = h.triangle_barycentric_coord.x; o.v = h.triangle_barycentric_coord.y; o.count = 0; o.moved = 0; for (int i = 0; i < 4; i++) o.id[i] = o.user[i] = 0; }\n"
"template <typename H> void inst(H h, float3 at, device Out &o) { one(h, o); if (h.type == intersection_type::none) return; o.count = 1; o.id[0] = h.instance_id; o.user[0] = h.user_instance_id;\n"
"  o.moved = length(h.object_to_world_transform * float4(h.world_to_object_transform * float4(at, 1), 1) - at) + abs((h.world_to_object_transform * float4(at, 1)).x); }\n"
"template <typename H> void deep(H h, float3 at, device Out &o) { one(h, o); if (h.type == intersection_type::none) return; o.count = h.instance_count; for (uint i = 0; i < min(o.count, 4u); i++) o.id[i] = h.instance_id[i], o.user[i] = h.user_instance_id[i];\n"
"  o.moved = length(h.object_to_world_transform * float4(h.world_to_object_transform * float4(at, 1), 1) - at) + abs((h.world_to_object_transform * float4(at, 1)).x); }\n"
"#define ARGS(...) __VA_ARGS__ s [[buffer(0)]], constant Ray *in [[buffer(1)]], device Out *out [[buffer(2)]], uint g [[thread_position_in_grid]]\n"
"#define R ray(float3(in[g].o), float3(in[g].d), 0.0, INFINITY)\n"
"#define AT (float3(in[g].o) + h.distance * float3(in[g].d))\n"
"kernel void prim(ARGS(acceleration_structure<primitive_motion>)) { intersector<triangle_data, primitive_motion> i; one(i.intersect(R, s, in[g].time), out[g]); }\n"
"kernel void still(ARGS(acceleration_structure<>)) { intersector<triangle_data> i; one(i.intersect(R, s), out[g]); }\n"
"kernel void moving(ARGS(acceleration_structure<instancing, instance_motion>)) { intersector<instancing, triangle_data, world_space_data, instance_motion> i; auto h = i.intersect(R, s, in[g].mask, in[g].time); inst(h, AT, out[g]); }\n"
"kernel void both(ARGS(acceleration_structure<instancing, primitive_motion, instance_motion>)) { intersector<instancing, triangle_data, world_space_data, primitive_motion, instance_motion> i; auto h = i.intersect(R, s, in[g].mask, in[g].time); inst(h, AT, out[g]); }\n"
"kernel void anyof(ARGS(acceleration_structure<instancing, primitive_motion, instance_motion>)) { intersector<instancing, triangle_data, world_space_data, primitive_motion, instance_motion> i; i.accept_any_intersection(true); auto h = i.intersect(R, s, in[g].mask, in[g].time); one(h, out[g]); }\n"
"kernel void wide(ARGS(acceleration_structure<instancing>)) { intersector<instancing, triangle_data, world_space_data, extended_limits> i; auto h = i.intersect(R, s, in[g].mask); inst(h, AT, out[g]); }\n"
"kernel void levels(ARGS(acceleration_structure<instancing>)) { intersector<instancing, max_levels<4>, triangle_data, world_space_data> i; auto h = i.intersect(R, s, in[g].mask); deep(h, AT, out[g]); }\n"
"kernel void levels3(ARGS(acceleration_structure<instancing>)) { intersector<instancing, max_levels<3>, triangle_data, world_space_data> i; auto h = i.intersect(R, s, in[g].mask); deep(h, AT, out[g]); }\n"
"kernel void culled(ARGS(acceleration_structure<instancing>)) { intersector<instancing, max_levels<4>, triangle_data, world_space_data> i; i.set_triangle_cull_mode(triangle_cull_mode::back); auto h = i.intersect(R, s, in[g].mask); deep(h, AT, out[g]); }\n"
"kernel void levelsmoving(ARGS(acceleration_structure<instancing, primitive_motion, instance_motion>)) { intersector<instancing, max_levels<4>, triangle_data, world_space_data, primitive_motion, instance_motion> i; auto h = i.intersect(R, s, in[g].mask, in[g].time); deep(h, AT, out[g]); }\n"
"vertex float4 whole(uint v [[vertex_id]]) { return float4(v == 1 ? 3 : -1, v == 2 ? 3 : -1, 0, 1); }\n"
"fragment void drawn(float4 at [[position]], acceleration_structure<instancing, primitive_motion, instance_motion> s [[buffer(0)]], constant Ray *in [[buffer(1)]], device Out *out [[buffer(2)]]) { const uint g = uint(at.x) + 200 * uint(at.y);\n"
"  intersector<instancing, max_levels<4>, triangle_data, world_space_data, primitive_motion, instance_motion> i; auto h = i.intersect(R, s, in[g].mask, in[g].time); deep(h, AT, out[g]); }\n"
"kernel void query(ARGS(acceleration_structure<instancing>)) { intersection_query<instancing, max_levels<4>, triangle_data> q(R, s, in[g].mask); while (q.next()) q.commit_triangle_intersection();\n"
"  device Out &o = out[g]; o = Out(); o.type = uint(q.get_committed_intersection_type()); o.distance = q.get_committed_distance(); if (!o.type) return; o.prim = q.get_committed_primitive_id(); o.geom = q.get_committed_geometry_id();\n"
"  o.u = q.get_committed_triangle_barycentric_coord().x; o.v = q.get_committed_triangle_barycentric_coord().y; o.count = q.get_committed_instance_count();\n"
"  for (uint i = 0; i < min(o.count, 4u); i++) o.id[i] = q.get_committed_instance_id(i), o.user[i] = q.get_committed_user_instance_id(i);\n"
"  float3 at = float3(in[g].o) + o.distance * float3(in[g].d); o.moved = length(q.get_committed_object_to_world_transform() * float4(q.get_committed_world_to_object_transform() * float4(at, 1), 1) - at) + abs((q.get_committed_world_to_object_transform() * float4(at, 1)).x); }\n"
"struct Seen { float time, start, end; uint keys, table; };\n"
"struct Hit { bool accept [[accept_intersection]]; float distance [[distance]]; };\n"
"[[intersection(bounding_box, primitive_motion)]] Hit inBox(float3 o [[origin]], float3 d [[direction]], float t [[time]], float start [[motion_start_time]], float end [[motion_end_time]], uint keys [[key_frame_count]], uint i [[primitive_id]], const device float *box [[buffer(0)]], ray_data Seen &seen [[payload]]) {\n"
"  const float at = saturate((t - start) / (end - start)) * (keys - 1); const uint k = min(uint(at), keys - 2); float lo[6]; for (uint a = 0; a < 6; a++) lo[a] = mix(box[(k * 40 + i) * 6 + a], box[((k + 1) * 40 + i) * 6 + a], at - k);\n"
"  const float3 x = (float3(lo[0], lo[1], lo[2]) - o) / d, y = (float3(lo[3], lo[4], lo[5]) - o) / d; const float near = max3(min(x, y).x, min(x, y).y, min(x, y).z), far = min3(max(x, y).x, max(x, y).y, max(x, y).z);\n"
"  seen = { t, start, end, keys, 0 }; return { near <= far && far > 0, max(near, 0.0) }; }\n"
"kernel void boxes(ARGS(acceleration_structure<primitive_motion>), intersection_function_table<primitive_motion> f [[buffer(3)]]) { intersector<primitive_motion> i; Seen seen = {}; auto h = i.intersect(R, s, in[g].time, f, seen);\n"
"  device Out &o = out[g]; o = Out(); o.type = uint(h.type); o.distance = h.distance; o.prim = h.primitive_id; o.u = seen.start; o.v = seen.end; o.moved = seen.time; o.count = seen.keys; }\n"
"#define TABLE(N) [[intersection(triangle, instancing, max_levels<4>, primitive_motion, instance_motion)]] bool entry##N(float t [[time]], uint keys [[key_frame_count]], array_ref<uint> id [[instance_id]], array_ref<uint> user [[user_instance_id]], ray_data Seen &seen [[payload]]) { seen = { t, float(id.size() * 100 + id[0]), float(user[id.size() - 1]), keys, N }; return true; }\n"
"TABLE(0) TABLE(1) TABLE(2) TABLE(3) TABLE(4) TABLE(5) TABLE(6) TABLE(7)\n"
"kernel void tables(ARGS(acceleration_structure<instancing, primitive_motion, instance_motion>), intersection_function_table<instancing, max_levels<4>, primitive_motion, instance_motion> f [[buffer(3)]]) { intersector<instancing, max_levels<4>, primitive_motion, instance_motion> i; Seen seen = {}; auto h = i.intersect(R, s, 0xff, in[g].time, f, seen);\n"
"  device Out &o = out[g]; o = Out(); o.type = uint(h.type); o.prim = seen.table; o.u = seen.start; o.v = seen.end; o.count = seen.keys; o.moved = seen.time; o.distance = h.instance_count; }\n"
"kernel void curves(ARGS(acceleration_structure<primitive_motion>)) { intersector<curve_data, primitive_motion> i; i.assume_geometry_type(geometry_type::curve); auto h = i.intersect(R, s, in[g].time); device Out &o = out[g]; o = Out(); o.type = uint(h.type); o.distance = h.distance; o.prim = h.primitive_id; o.u = h.curve_parameter; }\n"
"kernel void curvesstill(ARGS(acceleration_structure<>)) { intersector<curve_data> i; i.assume_geometry_type(geometry_type::curve); auto h = i.intersect(R, s); device Out &o = out[g]; o = Out(); o.type = uint(h.type); o.distance = h.distance; o.prim = h.primitive_id; o.u = h.curve_parameter; }\n";

typedef std::vector<float> Tri;   // 9 floats: its corners
struct M { float m[3][4]; };
static const M kOne = { { { 1, 0, 0, 0 }, { 0, 1, 0, 0 }, { 0, 0, 1, 0 } } };
struct Moves { float start = 0, end = 1; int before = 0, after = 0; };   // the borders: 1 vanish
struct Node;
struct Parts { float scale[3], shear[3], pivot[3], turn[4], by[3]; };   // MTLComponentTransform
struct Instance { std::vector<M> keys; std::vector<Parts> parts; Moves when; uint32_t mask, user, options; const Node *of; };
struct Node {
	std::vector<std::vector<Tri>> keys;   // a primitive structure's triangles, by keyframe
	std::vector<uint32_t> split;          // its geometries' first triangles
	Moves when;
	std::vector<Instance> instances;
	id<MTLAccelerationStructure> as;
	NSMutableArray *uses;
};
struct Ray { float o[3], time, d[3]; uint32_t mask; };
struct Out { uint32_t type, prim, geom, count; float distance, u, v, moved; uint32_t id[4], user[4]; };

static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static id<MTLLibrary> lib;
static int bad;
static BOOL say;

static double uniform() { return drand48(); }
static float between(double a, double b) { return (float)(a + (b - a) * uniform()); }

// Keyframe k and how far it is to the next; false: not there at that time
static bool keyAt(const Moves &w, size_t keys, float time, size_t &k, float &f)
{
	if ((w.before && time < w.start) || (w.after && time > w.end))
		return false;
	const float at = keys > 1 ? fminf(fmaxf((time - w.start) / (w.end - w.start), 0), 1) * (keys - 1) : 0;
	k = keys > 1 ? MIN((size_t)at, keys - 2) : 0;
	f = at - k;
	return true;
}

static bool inverse(const M &a, M &r)
{
	const auto &m = a.m;
	const double det = m[0][0] * ((double)m[1][1] * m[2][2] - (double)m[1][2] * m[2][1]) - m[0][1] * ((double)m[1][0] * m[2][2] - (double)m[1][2] * m[2][0]) + m[0][2] * ((double)m[1][0] * m[2][1] - (double)m[1][1] * m[2][0]);
	for (int i = 0; i < 3; i++)
		for (int k = 0; k < 3; k++) {
			const int r1 = (k + 1) % 3, r2 = (k + 2) % 3, c1 = (i + 1) % 3, c2 = (i + 2) % 3;
			r.m[i][k] = (float)(((double)m[r1][c1] * m[r2][c2] - (double)m[r1][c2] * m[r2][c1]) / det);
		}
	for (int i = 0; i < 3; i++)
		r.m[i][3] = -(r.m[i][0] * m[0][3] + r.m[i][1] * m[1][3] + r.m[i][2] * m[2][3]);
	return det != 0;
}

// Its matrix between two keys: scale, shear and pivot, then the rotation, then the translation, each on its line (the quaternion on the
// shorter one of two, and made of length 1 again), as an M5 does
static M between(const Parts &a, const Parts &b, float f)
{
	float v[16], q[4];
	for (int i = 0; i < 16; i++)
		v[i] = a.scale[i] + f * (b.scale[i] - a.scale[i]);
	double len = 0;
	float dot = 0;
	for (int i = 0; i < 4; i++)
		dot += a.turn[i] * b.turn[i];
	for (int i = 0; i < 4; i++)
		q[i] = (1 - f) * a.turn[i] + copysignf(f, dot) * b.turn[i], len += q[i] * q[i];
	for (float &x : q)
		x /= sqrt(len);
	const float x = q[0], y = q[1], z = q[2], w = q[3];
	const float r[3][3] = { { 1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w) }, { 2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w) }, { 2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y) } };
	const float s[3][4] = { { v[0], v[3], v[4], v[6] }, { 0, v[1], v[5], v[7] }, { 0, 0, v[2], v[8] } };
	M m;
	for (int i = 0; i < 3; i++)
		for (int c = 0; c < 4; c++)
			m.m[i][c] = r[i][0] * s[0][c] + r[i][1] * s[1][c] + r[i][2] * s[2][c] + (c == 3 ? v[13 + i] : 0);
	return m;
}

struct Path { std::vector<uint32_t> id, user; };
static void trace(const Node &n, const double o[3], const double d[3], const Ray &r, int levels, uint32_t options, int cull, Path &p, Out &best, M toObject)
{
	if (!n.instances.empty()) {
		for (size_t i = 0; levels && i < n.instances.size(); i++) {
			const Instance &in = n.instances[i];
			size_t k;
			float f;
			if (!(in.mask & r.mask) || !keyAt(in.when, in.parts.empty() ? in.keys.size() : in.parts.size(), r.time, k, f))
				continue;
			M m = in.parts.empty() ? in.keys[k] : between(in.parts[k], in.parts[MIN(k + 1, in.parts.size() - 1)], f), inv;
			for (int a = 0; in.keys.size() > 1 && a < 12; a++)
				m.m[0][a] += f * (in.keys[k + 1].m[0][a] - m.m[0][a]);
			inverse(m, inv);
			double o2[3], d2[3];
			M all;
			for (int a = 0; a < 3; a++) {
				o2[a] = inv.m[a][0] * o[0] + inv.m[a][1] * o[1] + inv.m[a][2] * o[2] + inv.m[a][3], d2[a] = inv.m[a][0] * d[0] + inv.m[a][1] * d[1] + inv.m[a][2] * d[2];
				for (int c = 0; c < 4; c++)
					all.m[a][c] = inv.m[a][0] * toObject.m[0][c] + inv.m[a][1] * toObject.m[1][c] + inv.m[a][2] * toObject.m[2][c] + (c == 3 ? inv.m[a][3] : 0);
			}
			p.id.push_back((uint32_t)i), p.user.push_back(in.user);
			trace(*in.of, o2, d2, r, levels - 1, options | in.options, cull, p, best, all);
			p.id.pop_back(), p.user.pop_back();
		}
		return;
	}
	size_t k;
	float f;
	if (n.keys.empty() || !keyAt(n.when, n.keys.size(), r.time, k, f))
		return;
	for (size_t t = 0; t < n.keys[0].size(); t++) {
		double v[9];
		for (int a = 0; a < 9; a++)
			v[a] = n.keys[k][t][a] + (n.keys.size() > 1 ? f * (n.keys[k + 1][t][a] - n.keys[k][t][a]) : 0);
		double e1[3], e2[3], s[3], pv[3], q[3];
		for (int a = 0; a < 3; a++)
			e1[a] = v[3 + a] - v[a], e2[a] = v[6 + a] - v[a], s[a] = o[a] - v[a];
		for (int a = 0; a < 3; a++)
			pv[a] = d[(a + 1) % 3] * e2[(a + 2) % 3] - d[(a + 2) % 3] * e2[(a + 1) % 3], q[a] = s[(a + 1) % 3] * e1[(a + 2) % 3] - s[(a + 2) % 3] * e1[(a + 1) % 3];
		const double det = e1[0] * pv[0] + e1[1] * pv[1] + e1[2] * pv[2], u = (s[0] * pv[0] + s[1] * pv[1] + s[2] * pv[2]) / det, w = (d[0] * q[0] + d[1] * q[1] + d[2] * q[2]) / det;
		const double at = (e2[0] * q[0] + e2[1] * q[1] + e2[2] * q[2]) / det;
		if (!(u >= 0 && w >= 0 && u + w <= 1 && at > 0 && at < best.distance))
			continue;
		const bool front = (det > 0) != ((options & MTLAccelerationStructureInstanceOptionTriangleFrontFacingWindingCounterClockwise) != 0);
		if (cull && !front && !(options & MTLAccelerationStructureInstanceOptionDisableTriangleCulling))
			continue;
		best = {};
		best.type = 1, best.distance = (float)at, best.u = (float)u, best.v = (float)w;
		while (best.geom + 1 < n.split.size() && t >= n.split[best.geom + 1])
			best.geom++;
		best.prim = (uint32_t)t - n.split[best.geom];
		best.count = (uint32_t)p.id.size();
		for (size_t i = 0; i < p.id.size() && i < 4; i++)
			best.id[i] = p.id[i], best.user[i] = p.user[i];
		best.moved = best.count ? (float)fabs(toObject.m[0][0] * (r.o[0] + at * r.d[0]) + toObject.m[0][1] * (r.o[1] + at * r.d[1]) + toObject.m[0][2] * (r.o[2] + at * r.d[2]) + toObject.m[0][3]) : 0;
	}
}

static id<MTLBuffer> buffer(const void *p, size_t n) { return [dev newBufferWithBytes:p length:n options:0]; }

static void build(Node &n, MTLAccelerationStructureDescriptor *d, BOOL compact = NO)
{
	const MTLAccelerationStructureSizes sizes = [dev accelerationStructureSizesWithDescriptor:d];
	n.as = [dev newAccelerationStructureWithSize:sizes.accelerationStructureSize];
	id<MTLCommandBuffer> cb = [queue commandBuffer];
	id<MTLAccelerationStructureCommandEncoder> e = [cb accelerationStructureCommandEncoder];
	for (id<MTLResource> r in n.uses)
		[e useResource:r usage:MTLResourceUsageRead];
	[e buildAccelerationStructure:n.as descriptor:d scratchBuffer:[dev newBufferWithLength:MAX(sizes.buildScratchBufferSize, 16ul) options:MTLResourceStorageModePrivate] scratchBufferOffset:0];
	id<MTLBuffer> size = [dev newBufferWithLength:4 options:0];
	if (compact)
		[e writeCompactedAccelerationStructureSize:n.as toBuffer:size offset:0];
	[e endEncoding];
	[cb commit];
	[cb waitUntilCompleted];
	if (cb.error)
		printf("BAD   a build: %s\n", cb.error.localizedDescription.UTF8String), bad++;
	if (compact) {
		id<MTLAccelerationStructure> small = [dev newAccelerationStructureWithSize:*(uint32_t *)size.contents];
		cb = [queue commandBuffer];
		e = [cb accelerationStructureCommandEncoder];
		[e copyAndCompactAccelerationStructure:n.as toAccelerationStructure:small];
		[e endEncoding];
		[cb commit];
		[cb waitUntilCompleted];
		n.as = small;
	}
	[n.uses addObject:n.as];
}

// `count` triangles in two geometries, one of them indexed, over `keys` keyframes
static Node triangles(size_t count, size_t keys, Moves when = {}, BOOL compact = NO)
{
	Node n;
	n.uses = [NSMutableArray array];
	n.when = when;
	n.keys.resize(keys);
	for (size_t t = 0; t < count; t++) {
		Tri v(9);
		for (int a = 0; a < 9; a++)
			v[a] = a < 3 ? between(-1, 1) : v[a % 3] + between(-0.4, 0.4);
		for (size_t k = 0; k < keys; k++) {
			n.keys[k].push_back(v);
			float by[3] = { between(-0.5, 0.5), between(-0.5, 0.5), between(-0.5, 0.5) };
			for (int a = 0; a < 9; a++)
				v[a] += by[a % 3] + between(-0.1, 0.1);
		}
	}
	n.split = { 0, (uint32_t)(count / 3) };
	std::vector<uint32_t> index;
	for (size_t i = 0; i < 3 * count; i++)
		index.push_back((uint32_t)(3 * count - 1 - i));   // the second geometry's corners are stored backwards
	id<MTLBuffer> indices = buffer(index.data(), index.size() * 4);
	NSMutableArray *geometries = [NSMutableArray array];
	for (int g = 0; g < 2; g++) {
		const size_t first = g ? n.split[1] : 0, m = g ? count - n.split[1] : n.split[1];
		NSMutableArray *frames = [NSMutableArray array];
		for (size_t k = 0; k < keys; k++) {
			std::vector<float> v(9 * count);
			for (size_t t = 0; t < count; t++)
				for (int c = 0; c < 3; c++)
					memcpy(&v[g ? 3 * (3 * count - 1 - (3 * t + c)) : 9 * t + 3 * c], &n.keys[k][t][3 * c], 12);
			MTLMotionKeyframeData *data = [MTLMotionKeyframeData data];
			data.buffer = buffer(v.data(), v.size() * 4);
			[frames addObject:data];
		}
		if (keys > 1) {
			MTLAccelerationStructureMotionTriangleGeometryDescriptor *d = [MTLAccelerationStructureMotionTriangleGeometryDescriptor descriptor];
			d.vertexBuffers = frames, d.vertexStride = 12, d.triangleCount = m;
			if (g)
				d.indexBuffer = indices, d.indexType = MTLIndexTypeUInt32, d.indexBufferOffset = 12 * first;
			[geometries addObject:d];
		} else {
			MTLAccelerationStructureTriangleGeometryDescriptor *d = [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
			d.vertexBuffer = ((MTLMotionKeyframeData *)frames[0]).buffer, d.vertexStride = 12, d.triangleCount = m;
			if (g)
				d.indexBuffer = indices, d.indexType = MTLIndexTypeUInt32, d.indexBufferOffset = 12 * first;
			[geometries addObject:d];
		}
	}
	MTLPrimitiveAccelerationStructureDescriptor *d = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
	d.geometryDescriptors = geometries;
	d.motionKeyframeCount = keys;
	d.motionStartTime = when.start, d.motionEndTime = when.end;
	d.motionStartBorderMode = (MTLMotionBorderMode)when.before, d.motionEndBorderMode = (MTLMotionBorderMode)when.after;
	build(n, d, compact);
	return n;
}

static M place(double spread, double size)
{
	M m;
	double q[4], len = 0;
	for (double &x : q)
		x = between(-1, 1), len += x * x;
	for (double &x : q)
		x /= sqrt(len);
	const double w = q[0], x = q[1], y = q[2], z = q[3];
	const double r[3][3] = { { 1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w) }, { 2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w) }, { 2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y) } };
	const double s[3] = { size * between(0.7, 1.4), size * between(0.7, 1.4), size * between(0.7, 1.4) };
	for (int i = 0; i < 3; i++) {
		for (int k = 0; k < 3; k++)
			m.m[i][k] = (float)(r[i][k] * s[k]);
		m.m[i][3] = between(-spread, spread);
	}
	return m;
}

static void columns(const M &m, float *to)   // as MTLPackedFloat4x3
{
	for (int c = 0; c < 4; c++)
		for (int r = 0; r < 3; r++)
			to[3 * c + r] = m.m[r][c];
}

// An instance structure of `list`; motion: with the instances' keyframes, else each where its first has it; indirect: by their resource IDs
static Node instances(std::vector<Instance> list, BOOL motion, BOOL indirect = NO)
{
	Node n;
	n.uses = [NSMutableArray array];
	n.instances = list;
	NSMutableArray *structures = [NSMutableArray array];
	std::vector<uint8_t> bytes;
	std::vector<float> transforms;
	const BOOL parts = !list[0].parts.empty();
	const size_t each = parts ? sizeof(Parts) / 4 : 12;
	for (const Instance &i : list) {
		NSUInteger at = [structures indexOfObjectIdenticalTo:i.of->as];
		if (at == NSNotFound)
			at = structures.count, [structures addObject:i.of->as];
		for (id r in i.of->uses)
			[n.uses addObject:r];
		const uint32_t first = (uint32_t)(transforms.size() / each);
		for (const M &m : i.keys)
			transforms.resize(transforms.size() + 12), columns(m, &transforms[transforms.size() - 12]);
		for (const Parts &m : i.parts)
			transforms.insert(transforms.end(), (const float *)&m, (const float *)(&m + 1));
		if (motion && !indirect) {
			MTLAccelerationStructureMotionInstanceDescriptor d = { i.options, i.mask, 0, (uint32_t)at, i.user, first, (uint32_t)(i.keys.size() + i.parts.size()), (MTLMotionBorderMode)i.when.before, (MTLMotionBorderMode)i.when.after, i.when.start, i.when.end };
			bytes.insert(bytes.end(), (uint8_t *)&d, (uint8_t *)(&d + 1));
		} else if (motion) {
			MTLIndirectAccelerationStructureMotionInstanceDescriptor d = { i.options, i.mask, 0, i.user, i.of->as.gpuResourceID, first, (uint32_t)(i.keys.size() + i.parts.size()), (MTLMotionBorderMode)i.when.before, (MTLMotionBorderMode)i.when.after, i.when.start, i.when.end };
			bytes.insert(bytes.end(), (uint8_t *)&d, (uint8_t *)(&d + 1));
		} else {
			MTLAccelerationStructureUserIDInstanceDescriptor d = {};
			columns(i.keys[0], (float *)&d.transformationMatrix);
			d.options = i.options, d.mask = i.mask, d.accelerationStructureIndex = (uint32_t)at, d.userID = i.user;
			bytes.insert(bytes.end(), (uint8_t *)&d, (uint8_t *)(&d + 1));
		}
	}
	if (indirect) {
		MTLIndirectInstanceAccelerationStructureDescriptor *d = [MTLIndirectInstanceAccelerationStructureDescriptor descriptor];
		const uint32_t counts[2] = { (uint32_t)list.size(), (uint32_t)(transforms.size() / each) };
		d.maxInstanceCount = list.size(), d.instanceCountBuffer = buffer(counts, 8), d.instanceDescriptorBuffer = buffer(bytes.data(), bytes.size());
		d.instanceDescriptorType = MTLAccelerationStructureInstanceDescriptorTypeIndirectMotion;
		d.instanceDescriptorStride = bytes.size() / list.size();
		d.motionTransformBuffer = buffer(transforms.data(), transforms.size() * 4), d.maxMotionTransformCount = transforms.size() / each;
		d.motionTransformCountBuffer = d.instanceCountBuffer, d.motionTransformCountBufferOffset = 4;
		build(n, d);
		return n;
	}
	MTLInstanceAccelerationStructureDescriptor *d = [MTLInstanceAccelerationStructureDescriptor descriptor];
	d.instancedAccelerationStructures = structures;
	d.instanceCount = list.size();
	d.instanceDescriptorBuffer = buffer(bytes.data(), bytes.size());
	d.instanceDescriptorType = motion ? MTLAccelerationStructureInstanceDescriptorTypeMotion : MTLAccelerationStructureInstanceDescriptorTypeUserID;
	if (motion) {
		d.instanceDescriptorStride = sizeof(MTLAccelerationStructureMotionInstanceDescriptor);
		d.motionTransformBuffer = buffer(transforms.data(), transforms.size() * 4);
		d.motionTransformCount = transforms.size() / each;
		if (parts)
			d.motionTransformType = MTLTransformTypeComponent;
	} else {
		d.instanceDescriptorStride = sizeof(MTLAccelerationStructureUserIDInstanceDescriptor);
	}
	build(n, d);
	return n;
}

enum { kRays = 20000 };
static std::vector<Out> shoot(NSString *kernel, const Node &n, const std::vector<Ray> &rays, NSArray<NSString *> *functions = nil, id<MTLBuffer> given = nil)
{
	id<MTLFunction> f = [lib newFunctionWithName:kernel];
	id<MTLBuffer> out = [dev newBufferWithLength:rays.size() * sizeof(Out) options:0], from = buffer(rays.data(), rays.size() * sizeof(Ray));
	if (f.functionType == MTLFunctionTypeFragment) {   // a pixel a ray
		MTLRenderPipelineDescriptor *rd = [MTLRenderPipelineDescriptor new];
		rd.vertexFunction = [lib newFunctionWithName:@"whole"], rd.fragmentFunction = f, rd.colorAttachments[0].pixelFormat = MTLPixelFormatR8Unorm;
		NSError *error = nil;
		id<MTLRenderPipelineState> p = [dev newRenderPipelineStateWithDescriptor:rd error:&error];
		MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR8Unorm width:200 height:rays.size() / 200 mipmapped:NO];
		td.usage = MTLTextureUsageRenderTarget, td.storageMode = MTLStorageModePrivate;
		MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
		pass.colorAttachments[0].texture = [dev newTextureWithDescriptor:td], pass.colorAttachments[0].loadAction = MTLLoadActionClear;
		id<MTLCommandBuffer> cb = [queue commandBuffer];
		id<MTLRenderCommandEncoder> e = p ? [cb renderCommandEncoderWithDescriptor:pass] : nil;
		if (!e) {
			printf("BAD   %s: %s\n", kernel.UTF8String, error.localizedDescription.UTF8String), bad++;
			return {};
		}
		[e setRenderPipelineState:p];
		[e setFragmentAccelerationStructure:n.as atBufferIndex:0];
		[e setFragmentBuffer:from offset:0 atIndex:1];
		[e setFragmentBuffer:out offset:0 atIndex:2];
		for (id<MTLResource> r in n.uses)
			[e useResource:r usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
		[e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
		[e endEncoding];
		[cb commit];
		[cb waitUntilCompleted];
		if (cb.error) {
			printf("BAD   %s: %s\n", kernel.UTF8String, cb.error.localizedDescription.UTF8String), bad++;
			return {};
		}
		return std::vector<Out>((const Out *)out.contents, (const Out *)out.contents + rays.size());
	}
	MTLComputePipelineDescriptor *pd = [MTLComputePipelineDescriptor new];
	pd.computeFunction = f;
	if (functions) {
		pd.linkedFunctions = [MTLLinkedFunctions linkedFunctions];
		NSMutableArray *all = [NSMutableArray array];
		for (NSString *name in functions)
			[all addObject:[lib newFunctionWithName:name]];
		pd.linkedFunctions.functions = all;
	}
	NSError *error = nil;
	id<MTLComputePipelineState> p = [dev newComputePipelineStateWithDescriptor:pd options:0 reflection:nil error:&error];
	if (!p) {
		printf("BAD   %s: %s\n", kernel.UTF8String, error.localizedDescription.UTF8String), bad++;
		return {};
	}
	id<MTLCommandBuffer> cb = [queue commandBuffer];
	id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
	[e setComputePipelineState:p];
	[e setAccelerationStructure:n.as atBufferIndex:0];
	[e setBuffer:from offset:0 atIndex:1];
	[e setBuffer:out offset:0 atIndex:2];
	if (functions) {
		MTLIntersectionFunctionTableDescriptor *td = [MTLIntersectionFunctionTableDescriptor intersectionFunctionTableDescriptor];
		td.functionCount = functions.count;
		id<MTLIntersectionFunctionTable> table = [p newIntersectionFunctionTableWithDescriptor:td];
		for (NSUInteger i = 0; i < functions.count; i++)
			[table setFunction:[p functionHandleWithFunction:pd.linkedFunctions.functions[i]] atIndex:i];
		[table setBuffer:given offset:0 atIndex:0];
		[e setIntersectionFunctionTable:table atBufferIndex:3];
	}
	for (id<MTLResource> r in n.uses)
		[e useResource:r usage:MTLResourceUsageRead];
	[e dispatchThreads:MTLSizeMake(rays.size(), 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
	[e endEncoding];
	[cb commit];
	[cb waitUntilCompleted];
	if (cb.error) {
		printf("BAD   %s: %s\n", kernel.UTF8String, cb.error.localizedDescription.UTF8String), bad++;
		return {};
	}
	return std::vector<Out>((const Out *)out.contents, (const Out *)out.contents + rays.size());
}

static std::vector<Ray> someRays(float from = -0.5, float to = 1.5)
{
	std::vector<Ray> rays(kRays);
	for (Ray &r : rays) {
		for (int a = 0; a < 3; a++)
			r.o[a] = between(-4, 4), r.d[a] = between(-1.5, 1.5) - r.o[a];
		r.time = between(from, to), r.mask = 1u << (int)between(0, 3.99);
	}
	return rays;
}
static void check(const char *what, NSString *kernel, const Node &n, int levels = 1, int cull = 0)
{
	const std::vector<Ray> rays = someRays();
	const std::vector<Out> got = shoot(kernel, n, rays);
	if (got.empty())
		return;
	int wrong = 0, hits = 0, shown = 0;
	std::vector<Out> want(kRays);
	Out *w = want.data();
	const Ray *in = rays.data();
	const Node *root = &n;
	dispatch_apply(kRays, DISPATCH_APPLY_AUTO, ^(size_t i) {
		Path path;
		w[i] = {};
		w[i].distance = INFINITY;
		const double o[3] = { in[i].o[0], in[i].o[1], in[i].o[2] }, d[3] = { in[i].d[0], in[i].d[1], in[i].d[2] };
		trace(*root, o, d, in[i], levels, 0, cull, path, w[i], kOne);
	});
	const BOOL any = [kernel isEqualToString:@"anyof"];
	for (int i = 0; i < kRays; i++) {
		const Out &a = got[i], &b = want[i];
		hits += b.type;
		BOOL same = a.type == b.type && (any || !b.type || (fabsf(a.distance - b.distance) <= 1e-3 * (1 + b.distance) && a.prim == b.prim && a.geom == b.geom && a.count == b.count && fabsf(a.u - b.u) + fabsf(a.v - b.v) < 0.02 && fabsf(a.moved - b.moved) < 0.02));
		for (int k = 0; same && !any && b.type && k < 4 && k < (int)b.count; k++)
			same = a.id[k] == b.id[k] && a.user[k] == b.user[k];
		if (same)
			continue;
		wrong++;
		if (say && shown++ < 4)
			printf("   ray %d time %g mask %x: type %u %u distance %g %g primitive %u %u geometry %u %u count %u %u id %u %u %u / %u %u %u user %u / %u moved %g %g uv %g %g / %g %g\n", i, in[i].time, in[i].mask, a.type, b.type, a.distance,
			       b.distance, a.prim, b.prim, a.geom, b.geom, a.count, b.count, a.id[0], a.id[1], a.id[2], b.id[0], b.id[1], b.id[2], a.user[0], b.user[0], a.moved, b.moved, a.u, a.v, b.u, b.v);
	}
	const BOOL ok = wrong <= kRays / 1000 && hits > kRays / 20;   // (a ray through an edge may go either way)
	bad += !ok;
	printf("%s  %s: %d of %d rays differ, %d hit\n", ok ? "ok  " : "BAD ", what, wrong, kRays, hits);
}

// Boxes that move, which a function of the app's hits: it knows them, the time and the keyframes, and the CPU works out the same
static void boxes()
{
	enum { kBoxes = 40, kKeys = 3 };
	std::vector<float> all(kKeys * kBoxes * 6);
	NSMutableArray *frames = [NSMutableArray array];
	for (int k = 0; k < kKeys; k++) {
		for (int i = 0; i < kBoxes; i++)
			for (int a = 0; a < 3; a++) {
				float *b = &all[(k * kBoxes + i) * 6];
				b[a] = k ? b[a - 6 * kBoxes] + between(-0.6, 0.6) : between(-1.2, 1.2), b[3 + a] = b[a] + between(0.05, 0.4);
			}
		MTLMotionKeyframeData *data = [MTLMotionKeyframeData data];
		data.buffer = buffer(all.data() + k * kBoxes * 6, kBoxes * 24);
		[frames addObject:data];
	}
	MTLAccelerationStructureMotionBoundingBoxGeometryDescriptor *g = [MTLAccelerationStructureMotionBoundingBoxGeometryDescriptor descriptor];
	g.boundingBoxBuffers = frames, g.boundingBoxCount = kBoxes, g.boundingBoxStride = 24;
	MTLPrimitiveAccelerationStructureDescriptor *d = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
	d.geometryDescriptors = @[ g ], d.motionKeyframeCount = kKeys, d.motionStartTime = 0.125, d.motionEndTime = 0.75, d.motionEndBorderMode = MTLMotionBorderModeVanish;
	Node n;
	n.uses = [NSMutableArray array];
	build(n, d);
	const std::vector<Ray> rays = someRays();
	const std::vector<Out> got = shoot(@"boxes", n, rays, @[ @"inBox" ], buffer(all.data(), all.size() * 4));
	int wrong = 0, hits = 0;
	for (size_t i = 0; i < got.size(); i++) {
		const Ray &r = rays[i];
		size_t k;
		float f, best = INFINITY;
		uint32_t prim = 0;
		if (keyAt({ 0.125, 0.75, 0, 1 }, kKeys, r.time, k, f))
			for (uint32_t b = 0; b < kBoxes; b++) {
				float near = 0, far = INFINITY;
				for (int a = 0; a < 3; a++) {
					const float *v = &all[(k * kBoxes + b) * 6 + a], *w = v + kBoxes * 6;
					const float x = (v[0] + f * (w[0] - v[0]) - r.o[a]) / r.d[a], y = (v[3] + f * (w[3] - v[3]) - r.o[a]) / r.d[a];
					near = fmaxf(near, fminf(x, y)), far = fminf(far, fmaxf(x, y));
				}
				if (near <= far && near < best)
					best = near, prim = b;
			}
		hits += best < INFINITY;
		const Out &o = got[i];
		wrong += (o.type != 0) != (best < INFINITY) || (o.type && (fabsf(o.distance - best) > 1e-3 || o.prim != prim || o.count != kKeys || o.u != 0.125 || o.v != 0.75 || o.moved != r.time));
	}
	const BOOL ok = !got.empty() && wrong <= kRays / 1000 && hits > kRays / 20;
	bad += !ok;
	printf("%s  boxes that move, hit by a function: %d of %d rays differ, %d hit\n", ok ? "ok  " : "BAD ", wrong, kRays, hits);
}

// Curves that move by the same way each keyframe: what a ray meets at a time is what one moved back meets of the curves as they were first
static void curves()
{
	enum { kCurves = 12, kKeys = 3 };
	const float by[3] = { 0.6f, -0.3f, 0.4f };
	std::vector<float> p[kKeys], radius;
	std::vector<uint32_t> index;
	for (int i = 0; i < kCurves; i++) {
		float at[3] = { between(-1, 1), between(-1, 1), between(-1, 1) };
		index.push_back(4 * i);
		for (int c = 0; c < 4; c++) {
			radius.push_back(between(0.05, 0.2));
			for (int a = 0; a < 3; a++) {
				p[0].push_back(at[a]), p[1].push_back(at[a] + by[a]), p[2].push_back(at[a] + 2 * by[a]);
				at[a] += between(-0.5, 0.5);
			}
		}
	}
	auto geometry = [&](BOOL moves) -> MTLAccelerationStructureGeometryDescriptor * {
		NSMutableArray *points = [NSMutableArray array], *radii = [NSMutableArray array];
		for (int k = 0; k < kKeys; k++) {
			MTLMotionKeyframeData *a = [MTLMotionKeyframeData data], *b = [MTLMotionKeyframeData data];
			a.buffer = buffer(p[k].data(), p[k].size() * 4), b.buffer = buffer(radius.data(), radius.size() * 4);
			[points addObject:a], [radii addObject:b];
		}
		MTLAccelerationStructureMotionCurveGeometryDescriptor *m = [MTLAccelerationStructureMotionCurveGeometryDescriptor descriptor];
		MTLAccelerationStructureCurveGeometryDescriptor *g = moves ? (id)m : [MTLAccelerationStructureCurveGeometryDescriptor descriptor];
		if (moves)
			m.controlPointBuffers = points, m.radiusBuffers = radii;
		else
			g.controlPointBuffer = ((MTLMotionKeyframeData *)points[0]).buffer, g.radiusBuffer = ((MTLMotionKeyframeData *)radii[0]).buffer;
		g.controlPointCount = 4 * kCurves, g.controlPointStride = 12, g.radiusStride = 4;
		g.indexBuffer = buffer(index.data(), index.size() * 4), g.indexType = MTLIndexTypeUInt32;
		g.segmentCount = kCurves, g.segmentControlPointCount = 4, g.curveBasis = MTLCurveBasisBezier, g.curveType = MTLCurveTypeRound, g.curveEndCaps = MTLCurveEndCapsNone;
		return g;
	};
	Node n[2];
	for (int i = 0; i < 2; i++) {
		MTLPrimitiveAccelerationStructureDescriptor *d = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
		d.geometryDescriptors = @[ geometry(i == 0) ];
		d.motionKeyframeCount = i ? 1 : kKeys;
		n[i].uses = [NSMutableArray array];
		build(n[i], d);
	}
	std::vector<Ray> rays = someRays();
	const std::vector<Out> moving = shoot(@"curves", n[0], rays);
	for (Ray &r : rays)
		for (int a = 0; a < 3; a++)
			r.o[a] -= 2 * fminf(fmaxf(r.time, 0), 1) * by[a];
	const std::vector<Out> still = shoot(@"curvesstill", n[1], rays);
	int wrong = 0, hits = 0;
	for (size_t i = 0; i < moving.size() && i < still.size(); i++) {
		const Out &a = moving[i], &b = still[i];
		hits += b.type != 0;
		wrong += a.type != b.type || (b.type && (fabsf(a.distance - b.distance) > 2e-3 || a.prim != b.prim || fabsf(a.u - b.u) > 0.01));
	}
	const BOOL ok = wrong <= kRays / 500 && hits > kRays / 20;
	bad += !ok;
	printf("%s  curves that move: %d of %d rays differ, %d hit\n", ok ? "ok  " : "BAD ", wrong, kRays, hits);
}

// Which function of a table a hit asks for: its geometry's place and the innermost instance's
static void tables()
{
	const float v[9] = { -9, -9, 0, 9, -9, 0, 0, 9, 0 };
	for (int c = 0; c < 4; c++) {
		const uint32_t geometry = c & 1, inner = c & 2, outer = c == 3 ? 4 : 1;
		Node tri, low, top;
		tri.uses = [NSMutableArray array];
		MTLAccelerationStructureTriangleGeometryDescriptor *g = [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
		g.vertexBuffer = buffer(v, 36), g.vertexStride = 12, g.triangleCount = 1, g.opaque = NO, g.intersectionFunctionTableOffset = geometry;
		MTLPrimitiveAccelerationStructureDescriptor *d = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
		d.geometryDescriptors = @[ g ];
		build(tri, d);
		const Node *of = &tri;
		for (int l = 0; l < 2; l++) {
			Node &n = l ? top : low;
			n.uses = [NSMutableArray arrayWithArray:of->uses];
			MTLAccelerationStructureUserIDInstanceDescriptor i[2] = {};
			for (int k = 0; k < 2; k++)
				columns(kOne, (float *)&i[k].transformationMatrix), i[k].mask = k == 1 ? 0xff : 0, i[k].intersectionFunctionTableOffset = l ? outer : inner, i[k].userID = 50 + l;
			MTLInstanceAccelerationStructureDescriptor *nd = [MTLInstanceAccelerationStructureDescriptor descriptor];
			nd.instancedAccelerationStructures = @[ of->as ], nd.instanceCount = 2, nd.instanceDescriptorBuffer = buffer(i, sizeof i);
			nd.instanceDescriptorType = MTLAccelerationStructureInstanceDescriptorTypeUserID, nd.instanceDescriptorStride = sizeof i[0];
			build(n, nd);
			of = &n;
		}
		const std::vector<Ray> ray = { { { 0, 0, -1 }, 0.25, { 0, 0, 1 }, 0xff } };
		const std::vector<Out> got = shoot(@"tables", top, ray, @[ @"entry0", @"entry1", @"entry2", @"entry3", @"entry4", @"entry5", @"entry6", @"entry7" ]);
		const uint32_t want = geometry + inner;   // (the outer one's is not asked for, on an M5 either)
		const BOOL ok = !got.empty() && got[0].type == 1 && got[0].prim == want && got[0].distance == 2 && got[0].u == 201 && got[0].v == 50 && got[0].moved == 0.25;
		bad += !ok;
		if (!got.empty())
			printf("%s  the function of geometry %u in instances %u and %u: %u, %g levels, IDs %g and %g, %u keyframes\n", ok ? "ok  " : "BAD ", geometry, inner, outer, got[0].prim, got[0].distance, got[0].u, got[0].v, got[0].count);
	}
}

int main(int argc, char **argv)
{
	@autoreleasepool {
		setvbuf(stdout, NULL, _IOLBF, 0);
		say = argc > 1 && !strcmp(argv[1], "-v");
		srand48(5);
		dev = MTLCreateSystemDefaultDevice();
		queue = [dev newCommandQueue];
		NSError *error = nil;
		MTLCompileOptions *o = [MTLCompileOptions new];
		if (@available(macOS 15.0, *))
			o.languageVersion = MTLLanguageVersion3_2;
		lib = [dev newLibraryWithSource:kSource options:o error:&error];
		if (!lib)
			return printf("%s\n", error.localizedDescription.UTF8String), 2;
		printf("%s: primitive motion %d\n", dev.name.UTF8String, dev.supportsPrimitiveMotionBlur);

		check("triangles that stand still", @"still", triangles(150, 1));
		check("triangles of 2 keyframes", @"prim", triangles(150, 2));
		check("triangles of 5 keyframes from 0.2 to 0.9", @"prim", triangles(150, 5, { 0.2f, 0.9f }));
		check("triangles that vanish before and after", @"prim", triangles(150, 3, { 0.2f, 0.9f, 1, 1 }));
		check("triangles that vanish before, compacted", @"prim", triangles(150, 3, { 0.1f, 1.2f, 1, 0 }, YES));

		const Node still = triangles(12, 1), moves = triangles(12, 3, { 0.1f, 0.8f, 0, 1 });
		auto list = [&](int count, int keys, std::vector<const Node *> of, double spread = 2, double size = 0.6) {
			std::vector<Instance> r;
			for (int i = 0; i < count; i++) {
				Instance n;
				const int own = keys > 1 ? 1 + i % keys : 1;
				for (int k = 0; k < own; k++)
					n.keys.push_back(place(spread, size));
				if (own > 1)
					n.when = { between(-0.2, 0.3), between(0.6, 1.2), i & 1, i >> 1 & 1 };
				n.mask = 0xf & ~(1u << i % 5), n.user = 100 + i, n.options = i & 3, n.of = of[i % of.size()];
				r.push_back(n);
			}
			return r;
		};
		check("instances, extended limits", @"wide", instances(list(30, 1, { &still }), NO));
		check("moving instances", @"moving", instances(list(30, 4, { &still }), YES));
		check("moving instances by their resource IDs", @"moving", instances(list(30, 4, { &still }), YES, YES));
		std::vector<Instance> turning = list(30, 4, { &still });
		for (Instance &i : turning) {
			i.parts.resize(i.keys.size()), i.keys.clear();
			for (Parts &m : i.parts) {
				float *v = m.scale;
				double len = 0;
				for (int a = 0; a < 16; a++)
					v[a] = a < 3 ? between(0.4, 0.8) : a < 6 ? between(-0.2, 0.2) : a < 9 ? between(-0.4, 0.4) : a < 13 ? between(-1, 1) : between(-2, 2);
				for (float x : m.turn)
					len += x * x;
				for (float &x : m.turn)
					x /= sqrt(len);
			}
		}
		check("instances that turn", @"moving", instances(turning, YES));
		const Node mixed = instances(list(30, 4, { &still, &moves }), YES);
		check("moving instances of moving triangles", @"both", mixed);
		check("the same, any hit", @"anyof", mixed);

		const Node low = instances(list(5, 1, { &still }, 1, 0.5), NO), mid = instances(list(5, 1, { &low, &still }, 1, 0.8), NO), top = instances(list(6, 1, { &mid, &still, &low }, 1.5, 0.9), NO);
		check("instances of instances", @"levels3", mid, 2);
		check("four levels", @"levels", top, 3);
		check("four levels, back faces culled", @"culled", top, 3, 1);
		check("one level asked for four", @"levels", low, 3);
		check("four levels, a query", @"query", top, 3);
		const Node lowMoves = instances(list(5, 3, { &still, &moves }, 1, 0.5), YES), topMoves = instances(list(6, 3, { &lowMoves, &moves }, 1.5, 0.9), YES);
		check("moving instances of moving instances", @"levelsmoving", topMoves, 3);
		check("the same from a fragment function", @"drawn", topMoves, 3);
		boxes();
		curves();
		tables();
		printf("%s: %d wrong\n", dev.name.UTF8String, bad);
		return bad != 0;
	}
}
