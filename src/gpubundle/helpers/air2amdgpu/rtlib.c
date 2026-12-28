/*
 * rtlib.c
 * AMDRadeonRDNA4
 *
 * Ray queries for the native Metal device (docs/native-metal-spike.md, gate 5): what air2amdgpu.cpp links into a kernel that calls
 * Metal's intersect (AIR air.intersect.triangle_data). Compiled to gfx1201 bitcode by src/gpubundle/helpers/air2amdgpu/build.sh (rtlib.h); plain C, no
 * libraries.
 *
 * The acceleration structure is the device's own (src/gpubundle/driver/RDNA4MTLDevice.mm -build:), built by the CPU:
 *   +0    u32 magic 'RAS3', u32 node count, u32 primitive count, u32 the word where the geometries' function table offsets start
 *   +128  the nodes the card tests rays against, 128 bytes each (RtBoxes there), the root first
 *   then the leaves, each whole 128 bytes: primitives of 48 bytes, a triangle's f32 v0[3], e1[3], e2[3] (e1 = v1 - v0, e2 = v2 - v0) or a
 *   box's or a curve's f32 lo[3], hi[3], 0[3]; u32 primitive id, u32 geometry index, u32 flags and place of its data (rtquery.h)
 *   then the primitives' data, then a word a geometry: its offset into an intersection function table
 *
 * An instance structure ('RAS2', buildInstances): +0 u32 magic, u32 instance count, u32 the word its tree starts at (0: none, a structure
 * was not built yet), u32 the word of the list of instances the tree's leaves number; then per instance 80 bytes: f32 the
 * world-to-object transform as 3 rows of 4 (x' = m0 x + m1 y + m2 z + m3, ...), u64 the address of its primitive structure with its
 * options in the top bits (rtquery.h), u32 its mask, u32 its user id, u32 its offset into an intersection function table, 12 of nothing.
 * The ray goes into each instance's space unnormalised, so a hit's distance is the world's. An instance whose mask shares no bit with the ray's is skipped.
 * The tree is of the same nodes, over the instances' boxes in the world.
 */
#include "rtcurve.h"
#include "rtquery.h"

typedef float float4 __attribute__((ext_vector_type(4)));
typedef float float16 __attribute__((ext_vector_type(16)));
typedef __attribute__((address_space(1))) const float gfloat;
typedef __attribute__((address_space(1))) const float4 gfloat4;
typedef __attribute__((address_space(1))) const unsigned guint;
typedef __attribute__((address_space(5))) RtQuery Query;   // (private memory)

#define INLINE static __attribute__((always_inline))   // a shader is one function, its entry at the start of its code

INLINE float bits(unsigned u) { return __builtin_bit_cast(float, u); }
INLINE unsigned word(float f) { return __builtin_bit_cast(unsigned, f); }
INLINE float lesser(float a, float b) { return __builtin_fminf(a, b); }
INLINE float greater(float a, float b) { return __builtin_fmaxf(a, b); }

typedef struct { float ox, oy, oz, dx, dy, dz; } Ray;

INLINE int finite(float f) { return (word(f) & 0x7fffffff) < 0x7f800000; }

// Whether the ray can meet anything, as Apple's GPUs have it: all of it finite but for its end, with a direction and a length
INLINE int isRay(Ray r, float tmin, float tmax)
{
	return finite(r.ox) && finite(r.oy) && finite(r.oz) && finite(r.dx) && finite(r.dy) && finite(r.dz) && (r.dx != 0 || r.dy != 0 || r.dz != 0) &&
	       tmin >= 0 && tmin < tmax;
}

// Whether the ray meets the box within [tmin, tmax]. A division by 0 gives infinities, which the comparisons take as they should.
INLINE int meets(Ray r, float ix, float iy, float iz, float4 lo, float4 hi, float tmin, float tmax)
{
	const float ax = (lo.x - r.ox) * ix, bx = (hi.x - r.ox) * ix;
	const float ay = (lo.y - r.oy) * iy, by = (hi.y - r.oy) * iy;
	const float az = (lo.z - r.oz) * iz, bz = (hi.z - r.oz) * iz;
	const float near = greater(greater(lesser(ax, bx), lesser(ay, by)), greater(lesser(az, bz), tmin));
	const float far = lesser(lesser(greater(ax, bx), greater(ay, by)), lesser(greater(az, bz), tmax));
	return near <= far;
}

typedef struct { float d, u, v, det; } Tri;

// The ray's distance to a triangle and its barycentrics there (Moller-Trumbore with the edges ready); det 0: not met between tmin and tmax
// (at either of them is not between: a ray from a triangle does not meet it).
INLINE Tri triangle(Ray r, float4 a0, float4 a1, float4 a2, float tmin, float tmax)
{
	const Tri none = { 0, 0, 0, 0 };
	const float e1x = a0.w, e1y = a1.x, e1z = a1.y;
	const float e2x = a1.z, e2y = a1.w, e2z = a2.x;
	const float px = r.dy * e2z - r.dz * e2y, py = r.dz * e2x - r.dx * e2z, pz = r.dx * e2y - r.dy * e2x;
	const float det = e1x * px + e1y * py + e1z * pz;
	if (det == 0)   // (nearly 0, a small triangle or a short direction: what is not a number below is not a hit)
		return none;
	const float inv = 1.0f / det;
	const float sx = r.ox - a0.x, sy = r.oy - a0.y, sz = r.oz - a0.z;
	const float u = (sx * px + sy * py + sz * pz) * inv;
	if (!(u >= 0 && u <= 1))
		return none;
	const float qx = sy * e1z - sz * e1y, qy = sz * e1x - sx * e1z, qz = sx * e1y - sy * e1x;
	const float v = (r.dx * qx + r.dy * qy + r.dz * qz) * inv;
	if (!(v >= 0 && u + v <= 1))
		return none;
	const float d = (e2x * qx + e2y * qy + e2z * qz) * inv;
	if (!(d > tmin && d < tmax))
		return none;
	return (Tri) { d, u, v, det };
}

// Opaque, by the ray's settings, else the instance's options, else the geometry
INLINE int isOpaque(unsigned how, unsigned options, unsigned flags)
{
	const unsigned forced = how >> kRtForcedShift & 3;
	return forced ? forced == 1 : options & kRtInstanceOpaque ? 1 : options & kRtInstanceNonOpaque ? 0 : flags & kRtOpaque;
}

// Whether the settings pass a primitive over before it is tested: its kind (1 triangles, 2 boxes, 4 curves) or its opacity (1 opaque, 2 not)
INLINE int culled(unsigned how, unsigned options, unsigned flags)
{
	if (flags & kRtCurve && !(how & kRtCurves))
		return 1;
	if (how >> kRtGeometryShift & (flags & kRtBox ? 2 : flags & kRtCurve ? 4 : 1))
		return 1;
	const unsigned opacity = how >> kRtOpacityShift & 3;
	return opacity && opacity == (isOpaque(how, options, flags) ? 1 : 2);
}

// A triangle's side the ray sees is its front: clockwise, or as the ray and the instance say
INLINE int isFront(unsigned how, unsigned options, float det)
{
	return (det > 0) ^ ((how & kRtCounterClockwise) || (options & kRtInstanceCounterClockwise));
}

INLINE int sideCulled(unsigned how, unsigned options, int front)
{
	const unsigned cull = how >> kRtCullShift & 3;
	return cull && !(options & kRtNoCulling) && cull == (front ? 1 : 2);
}

INLINE unsigned long dataOf(guint *as, unsigned flags)
{
	const unsigned long at = flags >> kRtDataShift ? (unsigned long)as + 16ul * (flags >> kRtDataShift) : 0;
	if (!(flags & kRtCurve))
		return at;
	return ((guint *)at)[16] & kRtCurveHasData ? at + kRtCurveBytes : 0;
}

// The ray's distance to a curve and the parameter there (u), as triangle(); it has no sides
INLINE Tri curve(Ray r, guint *as, float4 a0, float4 a1, unsigned flags, float tmin, float tmax)
{
	const Tri none = { 0, 0, 0, 0 };
	const float4 hi = { a0.w, a1.x, a1.y, 0 };
	if (!meets(r, 1.0f / r.dx, 1.0f / r.dy, 1.0f / r.dz, a0, hi, tmin, tmax))
		return none;
	guint *at = as + 4 * (flags >> kRtDataShift);
	gfloat4 *c = (gfloat4 *)at;
	const unsigned what = at[16];
	RtPoint p[4];
	for (int i = 0; i < 4; i++)
		p[i] = (RtPoint) { c[i].x, c[i].y, c[i].z, c[i].w };
	const RtPoint o = { r.ox, r.oy, r.oz, 0 }, d = { r.dx, r.dy, r.dz, 0 };
	const RtCurveHit h = rtCurve(p, what & kRtCurveFlat, (what & kRtCurveStraight) != 0, what >> kRtCurveStartShift & 3, what >> kRtCurveEndShift & 3, o, d, tmin, tmax);
	return h.hit ? (Tri) { h.t, h.u, 0, 1 } : none;
}

typedef unsigned uint4 __attribute__((ext_vector_type(4)));
typedef unsigned uint10 __attribute__((ext_vector_type(10)));
typedef float float3 __attribute__((ext_vector_type(3)));

// The boxes of `node` the ray meets before `far`, as their nodes' numbers: leaves first, then boxes, each the nearest first, then kRtNone.
// The descriptor: all of memory, 8 boxes of 12 bits an edge (compressed), sorted across all eight.
INLINE uint10 boxes(guint *as, unsigned node, Ray r, float far)
{
	const uint4 all = { 0, 1u << 31 | 1u << 20, 0xffffffffu, 0x3ffu | 1u << 19 | 1u << 21 | 1u << 24 | 1u << 31 };
	float3 o, d;
	return __builtin_amdgcn_image_bvh8_intersect_ray((unsigned long)as >> 3, far, 0xff, (float3) { r.ox, r.oy, r.oz }, (float3) { r.dx, r.dy, r.dz }, node, all, &o, &d);
}

INLINE void startWalk(RtWalk *w)
{
	w->node = kRtRoot;
	w->last = w->box = kRtNone;
	w->lost = 0;
	for (int i = 0; i < kRtStack; i++)
		w->stack[i] = kRtNone;
}

INLINE unsigned pop(RtWalk *w)
{
	const unsigned n = w->stack[0];
	for (int i = 0; i + 1 < kRtStack; i++)
		w->stack[i] = w->stack[i + 1];
	w->stack[kRtStack - 1] = kRtNone;
	return n;
}

// The next leaf whose box the ray meets nearer than `best`, or kRtNone. Shaders have no memory for a stack, so it is a short one in
// registers: once it is empty and nodes fell off its end, the walk goes on from the last node's parent, whose boxes in the same order
// (`far` is the ray's own end, not the nearest hit's) say what comes after that node.
INLINE unsigned nextLeaf(guint *as, Ray r, float far, float best, RtWalk *w)
{
	for (;;) {
		unsigned after = kRtNone, n = w->node;
		if (n == kRtNone) {
			if (!w->lost)
				return kRtNone;
			after = w->last;
			n = after & 4 ? as[(after >> 3) * 16 + 2] : w->box;
			if (n == kRtNone)
				return kRtNone;
		}
		w->last = n;
		if (!(n & 4)) {
			w->node = pop(w);
			return n;
		}
		w->box = n;
		const uint10 met = boxes(as, n, r, after == kRtNone ? best : far);
		if (after != kRtNone) {
			unsigned next = kRtNone;
			for (int i = 0; i < 7; i++)
				next = met[i] == after ? met[i + 1] : next;
			w->node = next;
			continue;
		}
		if (met[0] == kRtNone) {
			w->node = pop(w);
			continue;
		}
		w->node = met[0];
		// met[1..7] onto the stack: what is there moves up by their number, in steps of 4, 2 and 1
		const unsigned count = (met[1] != kRtNone) + (met[2] != kRtNone) + (met[3] != kRtNone) + (met[4] != kRtNone) + (met[5] != kRtNone) +
		                       (met[6] != kRtNone) + (met[7] != kRtNone);
		for (int by = 4; by; by >>= 1) {
			const int move = (count & by) != 0;
			for (int i = kRtStack - 1; i >= 0; i--) {
				if (i >= kRtStack - by)
					w->lost |= move && w->stack[i] != kRtNone;
				w->stack[i] = !move ? w->stack[i] : i >= by ? w->stack[i - by] : kRtNone;
			}
		}
		for (int i = 0; i < 7 && i < kRtStack; i++)
			w->stack[i] = met[i + 1] != kRtNone ? met[i + 1] : w->stack[i];
	}
}

INLINE gfloat4 *leafAt(guint *as, unsigned leaf) { return (gfloat4 *)(as + (leaf >> 3) * 16); }

// The closest triangle (the first with kRtAny) of a primitive structure, in the lanes rdna4_rt_intersect gives. Boxes are an intersection
// function's to accept, so they are passed over, and without one every triangle is opaque (as on Apple's GPUs: kRtForcedShift).
INLINE float16 primitive(Ray ray, float tmin, float tmax, guint *as, unsigned how, unsigned options)
{
	float16 r = { 0 };

	if (!as || as[0] != kRtMagic || !as[1])
		return r;
	float best = tmax;
	RtWalk w;
	startWalk(&w);
	for (unsigned leaf; (leaf = nextLeaf(as, ray, tmax, best, &w)) != kRtNone;) {
		unsigned flags;
		gfloat4 *tri = leafAt(as, leaf);
		do {
			const float4 a0 = tri[0], a1 = tri[1], a2 = tri[2];
			tri += 3;
			flags = word(a2.w);
			if (flags & kRtBox || culled(how, options, flags))
				continue;
			const int ofCurve = (flags & kRtCurve) != 0;
			const Tri t = ofCurve ? curve(ray, as, a0, a1, flags, tmin, best) : triangle(ray, a0, a1, a2, tmin, best);
			const int front = !ofCurve && isFront(how, options, t.det);
			if (t.det == 0 || (!ofCurve && sideCulled(how, options, front)))
				continue;
			best = t.d;
			const unsigned long data = dataOf(as, flags);
			r = (float16) { bits(ofCurve ? 3 : 1), t.d, a2.y, a2.z, t.u, t.v, bits(front), 0, 0, bits((unsigned)data), bits((unsigned)(data >> 32)) };
			if (how & kRtAny)
				return r;
		} while (!(flags & kRtLast));
	}
	return r;
}

INLINE Ray intoInstance(guint *rec, Ray r)
{
	gfloat *m = (gfloat *)rec;
	return (Ray) { m[0] * r.ox + m[1] * r.oy + m[2] * r.oz + m[3], m[4] * r.ox + m[5] * r.oy + m[6] * r.oz + m[7],
		       m[8] * r.ox + m[9] * r.oy + m[10] * r.oz + m[11], m[0] * r.dx + m[1] * r.dy + m[2] * r.dz,
		       m[4] * r.dx + m[5] * r.dy + m[6] * r.dz, m[8] * r.dx + m[9] * r.dy + m[10] * r.dz };
}

INLINE unsigned long recordOf(guint *rec) { return ((unsigned long)rec[13] << 32) | rec[12]; }   // address and options

// The next instance the ray may meet nearer than `best`, or kRtNone: by the tree over them, else each in turn (*next)
INLINE unsigned nextInstance(guint *as, Ray ray, float far, float best, unsigned mask, unsigned *next, RtWalk *w)
{
	const unsigned count = as[1], tree = as[2], list = as[3];
	for (;;) {
		unsigned i = *next;
		if (tree) {
			const unsigned leaf = nextLeaf(as + tree - kRtNodeBytes / 4, ray, far, best, w);
			if (leaf == kRtNone)
				return kRtNone;
			i = as[list + leaf / (kRtNodeBytes / 8)];
		} else if ((*next)++ >= count) {
			return kRtNone;
		}
		guint *rec = as + 4 + kRtInstanceWords * i;
		guint *blas = (guint *)(recordOf(rec) << 4 >> 4);
		if (rec[14] & mask && blas && blas[0] == kRtMagic && blas[1])
			return i;
	}
}

// An intersector's answer, as lanes (ints as their bits): intersection type (0 none, 1 triangle, 3 curve), distance, primitive id, geometry index,
// barycentrics u, v (vertex 1's and 2's weights; a curve's parameter as u), front facing, instance index, user instance id, primitive data's address (two lanes).
float16 rdna4_rt_intersect(float ox, float oy, float oz, float dx, float dy, float dz, float tmin, float tmax, guint *as, unsigned how, unsigned mask)
{
	const Ray ray = { ox, oy, oz, dx, dy, dz };
	if (!isRay(ray, tmin, tmax))
		return (float16) { 0 };
	how = (how & ~(3u << kRtForcedShift)) | 1u << kRtForcedShift;
	if (!as || as[0] != 0x32534152u)   // 'RAS2'
		return primitive(ray, tmin, tmax, as, how, 0);
	float16 r = { 0 };
	float best = tmax;
	unsigned next = 0;
	RtWalk w;
	startWalk(&w);
	for (unsigned i; (i = nextInstance(as, ray, tmax, best, mask, &next, &w)) != kRtNone;) {
		guint *rec = as + 4 + kRtInstanceWords * i;
		const unsigned long at = recordOf(rec);
		const float16 h = primitive(intoInstance(rec, ray), tmin, best, (guint *)(at << 4 >> 4), how, (unsigned)(at >> kRtOptionsShift));
		if (word(h[0]) == 0)
			continue;
		r = h;
		r[7] = bits(i);
		r[8] = bits(rec[15]);
		best = h[1];
		if (how & kRtAny)
			break;
	}
	return r;
}

// An instance structure's number of instances, and instance i's own structure (null past the last)
unsigned rdna4_rt_instances(guint *as) { return as && as[0] == 0x32534152u ? as[1] : 0; }
guint *rdna4_rt_instance(guint *as, unsigned i) { return i < rdna4_rt_instances(as) ? (guint *)(recordOf(as + 4 + kRtInstanceWords * i) << 4 >> 4) : 0; }

// ---- intersection_query: the same walk, stopped at each primitive the shader has to decide on (a triangle that is not opaque, a box)

void rdna4_rq_reset(Query *q, float ox, float oy, float oz, float dx, float dy, float dz, float tmin, float tmax, guint *as, unsigned how, unsigned mask)
{
	q->candidate.type = q->candidate.primitive = q->candidate.geometry = q->candidate.front = q->candidate.opaque = 0;
	q->candidate.instance = q->candidate.user = 0;
	q->candidate.distance = q->candidate.u = q->candidate.v = 0;
	q->candidate.data = 0;
	q->committed = q->candidate;
	q->committed.distance = tmax;   // (the nearest hit so far is the walk's end)
	q->origin[0] = ox, q->origin[1] = oy, q->origin[2] = oz;
	q->direction[0] = dx, q->direction[1] = dy, q->direction[2] = dz;
	q->nearest = tmin;
	q->o[0] = q->o[1] = q->o[2] = q->d[0] = q->d[1] = q->d[2] = 0;
	q->mask = mask, q->how = how;
	q->as = (unsigned long)as;
	q->blas = 0;
	q->next = q->options = q->at = 0;
	q->farthest = tmax;
	startWalk(&q->walk);
	startWalk(&q->instances);
	q->done = !isRay((Ray) { ox, oy, oz, dx, dy, dz }, tmin, tmax);
}

// The next instance's structure to walk, the ray in its space (a primitive structure asked directly is the only one); 0: none left
INLINE int enter(Query *q)
{
	guint *as = (guint *)(unsigned long)q->as;
	const Ray world = { q->origin[0], q->origin[1], q->origin[2], q->direction[0], q->direction[1], q->direction[2] };
	Ray r = world;
	unsigned long blas = 0;
	unsigned i = q->next, options = 0;

	if (as && as[0] == kRtMagic) {
		blas = i || !as[1] ? 0 : (unsigned long)as;
		i = 1;
	} else if (as && as[0] == 0x32534152u) {
		const unsigned n = nextInstance(as, world, q->farthest, q->committed.distance, q->mask, &i, &q->instances);
		if (n != kRtNone) {
			guint *rec = as + 4 + kRtInstanceWords * n;
			const unsigned long at = recordOf(rec);
			blas = at << 4 >> 4;
			options = (unsigned)(at >> kRtOptionsShift);
			r = intoInstance(rec, world);
			q->candidate.instance = n;
			q->candidate.user = rec[15];
		}
	}
	q->next = i;
	q->blas = blas;
	q->options = options;
	q->o[0] = r.ox, q->o[1] = r.oy, q->o[2] = r.oz;
	q->d[0] = r.dx, q->d[1] = r.dy, q->d[2] = r.dz;
	q->at = 0;
	startWalk(&q->walk);
	return blas != 0;
}

int rdna4_rq_next(Query *q)
{
	while (!q->done) {
		if (!q->blas && !enter(q))
			break;
		guint *as = (guint *)(unsigned long)q->blas;
		const unsigned how = q->how, options = q->options;
		const Ray ray = { q->o[0], q->o[1], q->o[2], q->d[0], q->d[1], q->d[2] };
		const float ix = 1.0f / ray.dx, iy = 1.0f / ray.dy, iz = 1.0f / ray.dz, tmin = q->nearest;

		for (;;) {
			if (!q->at) {
				const unsigned leaf = nextLeaf(as, ray, q->farthest, q->committed.distance, &q->walk);
				if (leaf == kRtNone)
					break;
				q->at = (leaf >> 3) * 4;
			}
			gfloat4 *tri = (gfloat4 *)as + q->at;
			const float4 a0 = tri[0], a1 = tri[1], a2 = tri[2];
			const unsigned flags = word(a2.w);
			q->at = flags & kRtLast ? 0 : q->at + 3;
			if (culled(how, options, flags))
				continue;
			Tri t = { 0, 0, 0, 0 };
			int front = 0;
			if (flags & kRtBox) {
				const float4 hi = { a0.w, a1.x, a1.y, 0 };
				if (!meets(ray, ix, iy, iz, a0, hi, tmin, q->committed.distance))
					continue;
			} else if (flags & kRtCurve) {
				t = curve(ray, as, a0, a1, flags, tmin, q->committed.distance);
				if (t.det == 0)
					continue;
			} else {
				t = triangle(ray, a0, a1, a2, tmin, q->committed.distance);
				front = isFront(how, options, t.det);
				if (t.det == 0 || sideCulled(how, options, front))
					continue;
			}
			q->candidate.type = flags & kRtBox ? 2 : flags & kRtCurve ? 3 : 1;
			q->candidate.distance = t.d;
			q->candidate.primitive = word(a2.y);
			q->candidate.geometry = word(a2.z);
			q->candidate.u = t.u, q->candidate.v = t.v;
			q->candidate.front = front;
			q->candidate.opaque = isOpaque(how, options, flags);
			q->candidate.data = dataOf(as, flags);
			if (flags & kRtBox || !q->candidate.opaque)
				return 1;
			q->committed = q->candidate;
			if (how & kRtAny) {
				q->done = 1;
				return 0;
			}
		}
		q->blas = 0;
	}
	q->done = 1;
	return 0;
}

// The candidate is the nearest hit from here on, a box's at the distance the shader worked out
void rdna4_rq_commit(Query *q, float distance)
{
	q->committed = q->candidate;
	if (q->candidate.type == 2)
		q->committed.distance = distance;
	if (q->how & kRtAny)
		q->done = 1;
}

// Where in an intersection function table the candidate's function is: its geometry's part, or its instance's
unsigned rdna4_rq_function(Query *q, int ofInstance)
{
	guint *as = (guint *)(unsigned long)(ofInstance ? q->as : q->blas);
	if (ofInstance)
		return as && as[0] == 0x32534152u ? as[4 + kRtInstanceWords * q->candidate.instance + 16] : 0;
	return as[as[3] + q->candidate.geometry];
}

// The ray in the space of a hit's instance: its origin in lanes 0-2, its direction in 4-6
float16 rdna4_rq_ray(Query *q, int committed)
{
	guint *as = (guint *)(unsigned long)q->as;
	Ray r = { q->origin[0], q->origin[1], q->origin[2], q->direction[0], q->direction[1], q->direction[2] };
	const unsigned i = committed ? q->committed.instance : q->candidate.instance;
	if (as && as[0] == 0x32534152u && i < as[1])
		r = intoInstance(as + 4 + kRtInstanceWords * i, r);
	return (float16) { r.ox, r.oy, r.oz, 0, r.dx, r.dy, r.dz };
}

// Instance i's world-to-object transform as Metal's float4x3 (four columns of three, the translation last) in lanes 0-11; identity when
// the structure is not an instance one (world_space_data's fields, air2amdgpu.cpp rayQuery).
INLINE float16 worldToObject(guint *as, unsigned i)
{
	float16 r = { 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0 };
	if (!as || as[0] != 0x32534152u || i >= as[1])
		return r;
	gfloat *m = (gfloat *)(as + 4 + kRtInstanceWords * i);
	for (int c = 0; c < 4; c++)
		for (int k = 0; k < 3; k++)
			r[3 * c + k] = m[4 * k + c];
	return r;
}

float16 rdna4_rt_world_to_object(guint *as, unsigned i) { return worldToObject(as, i); }

// Its object-to-world transform, the inverse: A = B^-1 and t = -A s for the record's B and s.
float16 rdna4_rt_object_to_world(guint *as, unsigned i)
{
	const float16 w = worldToObject(as, i);   // columns: w[3c + k] = B[k][c]
	float b[3][3], a[3][3];
	for (int k = 0; k < 3; k++)
		for (int c = 0; c < 3; c++)
			b[k][c] = w[3 * c + k];
	const float det = b[0][0] * (b[1][1] * b[2][2] - b[1][2] * b[2][1]) - b[0][1] * (b[1][0] * b[2][2] - b[1][2] * b[2][0]) +
	                  b[0][2] * (b[1][0] * b[2][1] - b[1][1] * b[2][0]);
	const float inv = det != 0 ? 1.0f / det : 0;
	for (int r = 0; r < 3; r++)
		for (int k = 0; k < 3; k++) {   // the adjugate's (r, k): the cofactor of (k, r)
			const int r1 = (k + 1) % 3, r2 = (k + 2) % 3, c1 = (r + 1) % 3, c2 = (r + 2) % 3;
			a[r][k] = (b[r1][c1] * b[r2][c2] - b[r1][c2] * b[r2][c1]) * inv;
		}
	float16 o = { 0 };
	for (int c = 0; c < 3; c++)
		for (int k = 0; k < 3; k++)
			o[3 * c + k] = a[k][c];
	for (int k = 0; k < 3; k++)
		o[9 + k] = -(a[k][0] * w[9] + a[k][1] * w[10] + a[k][2] * w[11]);
	return o;
}
