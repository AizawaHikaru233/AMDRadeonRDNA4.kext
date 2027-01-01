/*
 * rtlib.c
 * AMDRadeonRDNA4
 *
 * Ray queries for the native Metal device (docs/native-metal-spike.md, gate 5): what air2amdgpu.cpp links into a kernel that calls
 * Metal's intersect (AIR air.intersect.triangle_data). Compiled to gfx1201 bitcode by src/gpubundle/helpers/air2amdgpu/build.sh (rtlib.h); plain C, no
 * libraries.
 *
 * The acceleration structure is the device's own (src/gpubundle/driver/RDNA4MTLDevice.mm -build:), built by the CPU:
 *   +0    u32 magic 'RAS3', u32 node count, u32 primitive count, u32 the word where the geometries' function table offsets start,
 *         u32 the number of keyframes and what is outside of them (rtquery.h; 0: it does not move), f32 the times of the first and the last
 *   +128  the nodes the card tests rays against, 128 bytes each (RtBoxes there), the root first
 *   then the leaves, each whole 128 bytes: primitives of 48 bytes, a triangle's f32 v0[3], e1[3], e2[3] (e1 = v1 - v0, e2 = v2 - v0) or a
 *   box's or a curve's f32 lo[3], hi[3], 0[3]; u32 primitive id, u32 geometry index, u32 flags and place of its data (rtquery.h)
 *   then the primitives' data, then a word a geometry: its offset into an intersection function table
 *
 * An instance structure ('RAS2', buildInstances): +0 u32 magic, u32 instance count, u32 the word its tree starts at (0: none, a structure
 * was not built yet), u32 the word of the list of instances the tree's leaves number; then per instance 80 bytes: f32 the
 * world-to-object transform as 3 rows of 4 (x' = m0 x + m1 y + m2 z + m3, ...), u64 the address of its primitive structure with its
 * options in the top bits (rtquery.h), u32 its mask, u32 its user id, u32 its offset into an intersection function table, u32 the word its motion is at (rtquery.h),
 * 8 of nothing. The structure an instance is of may be such a one again (max_levels: rdna4_rq_next_levels).
 * The ray goes into each instance's space unnormalised, so a hit's distance is the world's. An instance whose mask shares no bit with the ray's is skipped.
 * The tree is of the same nodes, over the instances' boxes in the world.
 */
#include "rdna4mtlc.h"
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

// Shader validation (air2amdgpu.cpp's AccessChecks; rdna4mtlc.h has the layouts)
typedef unsigned long ulong2 __attribute__((ext_vector_type(2)));
typedef __attribute__((address_space(1))) struct rdna4_mtlc_checks Checks;
typedef __attribute__((address_space(1))) const unsigned long gulong;

// {start, end} of the buffer that `at` is in: nothing for a null pointer, everything where it is not known
ulong2 rdna4_rt_buffer_of(unsigned long block, unsigned long at)
{
	const ulong2 everything = { 0, ~0ul };
	if (!block)
		return everything;
	if (at < 4096)
		return (ulong2){ 0, 0 };
	const Checks *checks = (const Checks *)*(gulong *)block;
	gulong *ranges = (gulong *)checks->ranges;
	unsigned lo = 0, hi = checks->count;   // to the first that starts past it
	while (lo < hi) {
		const unsigned mid = (lo + hi) / 2;
		if (ranges[2 * mid] <= at)
			lo = mid + 1;
		else
			hi = mid;
	}
	return lo && at < ranges[2 * lo - 1] ? (ulong2){ ranges[2 * lo - 2], ranges[2 * lo - 1] } : everything;
}

void rdna4_rt_report(unsigned long block, unsigned function, unsigned site, unsigned long start, unsigned long at)
{
	if (!block)
		return;
	Checks *checks = (Checks *)*(gulong *)block;
	if (checks->used >= checks->room)
		return;
	const unsigned n = __scoped_atomic_fetch_add(&checks->used, 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
	if (n >= checks->room)
		return;
	__attribute__((address_space(1))) struct rdna4_mtlc_report *r = (__attribute__((address_space(1))) struct rdna4_mtlc_report *)(checks + 1) + n;
	r->function = function, r->site = site, r->encoder = ((guint *)block)[2], r->written = 1;
	r->offset = at - start, r->start = start;
}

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

// The keyframe a time is in and how far it is to the next one; number 0: nothing moves; there 0: gone at that time
typedef struct { unsigned number, key; float to; int there; } Keys;

INLINE Keys keysAt(unsigned keys, float start, float end, float time)
{
	const unsigned n = keys & kRtKeys;
	const float at = lesser(greater((time - start) / (end - start), 0), 1) * (float)(n - 1);   // (greater: 0 for a NaN)
	const unsigned key = n > 1 ? (unsigned)lesser(at, (float)(n - 2)) : 0;
	return (Keys) { n, key, n > 1 ? at - (float)key : 0, !((keys & kRtVanishBefore && time < start) || (keys & kRtVanishAfter && time > end)) };
}

INLINE Keys primitiveKeys(guint *as, unsigned how, float time)
{
	const Keys still = { 0, 0, 0, 1 };
	return how & kRtPrimitiveMotion && as[4] ? keysAt(as[4], bits(as[5]), bits(as[6]), time) : still;
}

INLINE float4 between(gfloat4 *a, gfloat4 *b, float to)
{
	const float4 v = *a, w = *b;
	return v + (w - v) * to;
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

INLINE unsigned long dataOf(guint *as, unsigned flags, Keys k)
{
	const unsigned long at = flags >> kRtDataShift ? (unsigned long)as + 16ul * (flags >> kRtDataShift) : 0;
	const unsigned keys = k.number ? k.number : 1;
	if (flags & kRtCurve)
		return ((guint *)at)[16] & kRtCurveHasData ? at + keys * kRtCurveBytes : 0;
	return !k.number ? at : ((guint *)at)[9] ? at + keys * kRtKeyBytes : 0;
}

// The ray's distance to a curve and the parameter there (u), as triangle(); it has no sides
INLINE Tri curve(Ray r, guint *as, float4 a0, float4 a1, unsigned flags, Keys k, float tmin, float tmax)
{
	const Tri none = { 0, 0, 0, 0 };
	const float4 hi = { a0.w, a1.x, a1.y, 0 };
	if (!meets(r, 1.0f / r.dx, 1.0f / r.dy, 1.0f / r.dz, a0, hi, tmin, tmax))
		return none;
	guint *at = as + 4 * (flags >> kRtDataShift) + k.key * (kRtCurveBytes / 4);
	gfloat4 *c = (gfloat4 *)at;
	gfloat4 *next = c + (k.number > 1 ? kRtCurveBytes / 16 : 0);
	const unsigned what = at[16];
	RtPoint p[4];
	for (int i = 0; i < 4; i++) {
		const float4 v = k.number ? between(c + i, next + i, k.to) : c[i];
		p[i] = (RtPoint) { v.x, v.y, v.z, v.w };
	}
	const RtPoint o = { r.ox, r.oy, r.oz, 0 }, d = { r.dx, r.dy, r.dz, 0 };
	const RtCurveHit h = rtCurve(p, what & kRtCurveFlat, (what & kRtCurveStraight) != 0, what >> kRtCurveStartShift & 3, what >> kRtCurveEndShift & 3, o, d, tmin, tmax);
	return h.hit ? (Tri) { h.t, h.u, 0, 1 } : none;
}

// Where a triangle or a box is at the ray's time; its last three words stay
INLINE void moveTo(guint *as, unsigned flags, Keys k, float4 *a0, float4 *a1, float4 *a2)
{
	if (!k.number || flags & kRtCurve)
		return;
	gfloat4 *at = (gfloat4 *)as + (flags >> kRtDataShift) + k.key * (kRtKeyBytes / 16);
	gfloat4 *next = at + (k.number > 1 ? kRtKeyBytes / 16 : 0);
	*a0 = between(at, next, k.to);
	*a1 = between(at + 1, next + 1, k.to);
	a2->x = at[2].x + (next[2].x - at[2].x) * k.to;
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

// The lane's place on the card's own stack (cardStack) in words, or kRtNone: this shader has none (air2amdgpu.cpp: linkRayQueries)
extern __attribute__((const)) unsigned rdna4_ray_stack(void);
enum { kRtCardStack = RDNA4_MTLC_RAY_STACK };
enum { kRtPrimitives, kRtInstances, kRtLevels };   // which of its two a walk uses: a primitive structure's, one over instances; of several levels: neither

// far: how far the walk looks at its start, the ray's end or the nearest hit so far
INLINE void startWalk(RtWalk *w, float far, int which)
{
	w->node = w->top = kRtRoot;
	w->last = w->box = w->inner = w->outside = kRtNone;
	w->held = 0;
	w->far = w->first = far;
	for (int i = 0; i < kRtStack; i++)
		w->stack[i] = kRtNone;
	if (which != kRtLevels && rdna4_ray_stack() != kRtNone)
		w->held = (rdna4_ray_stack() + which * 32 * kRtCardStack) << 15;
}

INLINE unsigned pop(RtWalk *w)
{
	const unsigned n = w->stack[0];
	for (int i = 0; i + 1 < kRtStack; i++)
		w->stack[i] = w->stack[i + 1];
	w->stack[kRtStack - 1] = kRtNone;
	w->held -= n != kRtNone;
	return n;
}

INLINE void leaveInner(RtWalk *w)
{
	w->inner = w->outside = kRtNone;
	w->far = w->first;
}

// The next leaf whose box the ray meets nearer than `best`, or kRtNone. Shaders have no memory for a stack, so it is a short one in
// registers: once it is empty and nodes fell off its end, the walk goes on from the last node's parent, whose boxes in the same order say
// what comes after that node. The same order takes the same question, up to the same distance: boxes the ray enters at one distance (it
// starts inside them, or they share a face) come in an order that depends on what else is met, and with another limit one could be missed.
// So a nearer hit is a new limit for one node and all below it (`inner`), and the old one holds again outside it; with nothing else left to
// visit the node is the walk's top from then on. inner 0: only the latter, for the walk over instances, whose registers an intersector needs:
// past 120 the card runs fewer rays at once (test/ray-bench.m: 10% slower).
INLINE unsigned nextLeaf(guint *as, Ray r, float best, int inner, RtWalk *w)
{
	for (;;) {
		unsigned after = kRtNone, n = w->node;
		if (n == kRtNone) {
			after = w->last;
			if (w->held < kRtLost || after == w->top)
				return kRtNone;
			if (inner && after == w->inner)
				leaveInner(w);
			n = after & 4 ? as[(after >> 3) * 16 + 2] : w->box;
			if (n == kRtNone)
				return kRtNone;
		} else if (inner && n == w->outside) {
			leaveInner(w);
		}
		w->last = n;
		if (!(n & 4)) {
			w->node = pop(w);
			return n;
		}
		w->box = n;
		if (after == kRtNone && !w->held) {
			w->top = n;
			w->far = w->first = best;
			w->inner = w->outside = kRtNone;
		} else if (inner && after == kRtNone && w->inner == kRtNone && best < w->far) {
			w->inner = n;
			w->outside = w->stack[0];
			w->far = best;
		}
		const uint10 met = boxes(as, n, r, w->far);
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
		const unsigned held = w->held + count, had = held & (kRtLost - 1);
		w->held = had > kRtStack ? kRtLost | kRtStack : held;
		for (int by = 4; by; by >>= 1) {
			const int move = (count & by) != 0;
			for (int i = kRtStack - 1; i >= 0; i--)
				w->stack[i] = !move ? w->stack[i] : i >= by ? w->stack[i - by] : kRtNone;
		}
		for (int i = 0; i < 7; i++)
			w->stack[i] = met[i + 1] != kRtNone ? met[i + 1] : w->stack[i];
	}
}

// ---- the same walk with the card's own stack: in the threadgroup's memory, kRtCardStack nodes of each walk for every lane
typedef unsigned uint2 __attribute__((ext_vector_type(2)));
typedef unsigned uint8 __attribute__((ext_vector_type(8)));
enum { kRtCardEmpty = 0xfffffffe, kRtCardSkip = 0xfffffff9, kRtCardHeld = 31, kRtCardOver = 1u << 30 };

// Pushes the nodes after `after` among `met` (kRtNone: all) but for the first of them, which it gives; without any, the next one popped: kRtCardEmpty
// if there is none, kRtNone if it fell off the stack's end
INLINE unsigned cardStack(RtWalk *w, unsigned after, uint8 met)
{
	const uint2 r = __builtin_amdgcn_ds_bvh_stack_push8_pop1_rtn(w->held, after, met, kRtCardStack);
	w->held = r.y;
	return r.x;
}

// nextLeaf with it. held: the stack's address, its low bits how many nodes it has; outside: how many of them are not below `inner`
INLINE unsigned nextLeafCard(guint *as, Ray r, float best, int inner, RtWalk *w)
{
	for (;;) {
		unsigned after = kRtNone, n = w->node;
		if (n == kRtCardEmpty)
			return kRtNone;
		if (n == kRtNone) {
			after = w->last;
			if (after == w->top)
				return kRtNone;
			if (inner && after == w->inner)
				leaveInner(w);
			n = after & 4 ? as[(after >> 3) * 16 + 2] : w->box;
			if (n == kRtNone)
				return kRtNone;
		} else if (inner && w->inner != kRtNone && (w->held & kRtCardHeld) < w->outside) {
			leaveInner(w);
		}
		w->last = n;
		if (!(n & 4)) {
			w->node = cardStack(w, kRtNone, (uint8)kRtCardSkip);
			return n;
		}
		w->box = n;
		if (after == kRtNone && !(w->held & (kRtCardHeld | kRtCardOver))) {
			w->top = n;
			w->far = w->first = best;
			w->inner = kRtNone;
		} else if (inner && after == kRtNone && w->inner == kRtNone && best < w->far) {
			w->inner = n;
			w->outside = w->held & kRtCardHeld;
			w->far = best;
		}
		const uint10 met = boxes(as, n, r, w->far);
		const unsigned held = w->held & kRtCardHeld;
		w->node = cardStack(w, after, met.s01234567);
		if (inner && w->inner != kRtNone && (w->held & kRtCardHeld) == kRtCardStack - 1) {   // full: what fell off its end was outside of `inner`
			unsigned more = held;
			for (int i = 1; i < 8; i++)
				more += met[i] != kRtNone;
			const unsigned lost = more - (kRtCardStack - 1);
			w->outside = more <= kRtCardStack - 1 ? w->outside : w->outside > lost ? w->outside - lost : 0;
		}
	}
}

INLINE unsigned nextPrimitives(guint *as, Ray r, float best, RtWalk *w)
{
	return rdna4_ray_stack() != kRtNone ? nextLeafCard(as, r, best, 1, w) : nextLeaf(as, r, best, 1, w);
}

INLINE gfloat4 *leafAt(guint *as, unsigned leaf) { return (gfloat4 *)(as + (leaf >> 3) * 16); }

// The closest triangle (the first with kRtAny) of a primitive structure, in the lanes rdna4_rt_intersect gives. Boxes are an intersection
// function's to accept, so they are passed over, and without one every triangle is opaque (as on Apple's GPUs: kRtForcedShift).
INLINE float16 primitive(Ray ray, float tmin, float tmax, guint *as, unsigned how, unsigned options, float time)
{
	float16 r = { 0 };

	if (!as || as[0] != kRtMagic || !as[1])
		return r;
	const Keys keys = primitiveKeys(as, how, time);
	if (!keys.there)
		return r;
	float best = tmax;
	RtWalk w;
	startWalk(&w, tmax, kRtPrimitives);
	for (unsigned leaf; (leaf = nextPrimitives(as, ray, best, &w)) != kRtNone;) {
		unsigned flags;
		gfloat4 *tri = leafAt(as, leaf);
		do {
			float4 a0 = tri[0], a1 = tri[1], a2 = tri[2];
			tri += 3;
			flags = word(a2.w);
			if (flags & kRtBox || culled(how, options, flags))
				continue;
			moveTo(as, flags, keys, &a0, &a1, &a2);
			const int ofCurve = (flags & kRtCurve) != 0;
			const Tri t = ofCurve ? curve(ray, as, a0, a1, flags, keys, tmin, best) : triangle(ray, a0, a1, a2, tmin, best);
			const int front = !ofCurve && isFront(how, options, t.det);
			if (t.det == 0 || (!ofCurve && sideCulled(how, options, front)))
				continue;
			best = t.d;
			const unsigned long data = dataOf(as, flags, keys);
			r = (float16) { bits(ofCurve ? 3 : 1), t.d, a2.y, a2.z, t.u, t.v, bits(front), 0, 0, bits((unsigned)data), bits((unsigned)(data >> 32)) };
			if (how & kRtAny)
				return r;
		} while (!(flags & kRtLast));
	}
	return r;
}

typedef struct { float m[12]; } Matrix;   // 3 rows of 4

// The one back
INLINE Matrix inverse(Matrix from)
{
	const float *m = from.m;
	const float det = m[0] * (m[5] * m[10] - m[6] * m[9]) - m[1] * (m[4] * m[10] - m[6] * m[8]) + m[2] * (m[4] * m[9] - m[5] * m[8]);
	const float inv = det != 0 ? 1.0f / det : 0;
	Matrix a;
	for (int r = 0; r < 3; r++) {
		for (int k = 0; k < 3; k++) {   // the adjugate's (r, k): the cofactor of (k, r)
			const int r1 = (k + 1) % 3, r2 = (k + 2) % 3, c1 = (r + 1) % 3, c2 = (r + 2) % 3;
			a.m[4 * r + k] = (m[4 * r1 + c1] * m[4 * r2 + c2] - m[4 * r1 + c2] * m[4 * r2 + c1]) * inv;
		}
		a.m[4 * r + 3] = -(a.m[4 * r] * m[3] + a.m[4 * r + 1] * m[7] + a.m[4 * r + 2] * m[11]);
	}
	return a;
}

// Where an instance's motion is (rtquery.h), or 0
INLINE guint *motionOf(guint *as, guint *rec, unsigned how) { return how & kRtInstanceMotion && rec[17] ? as + rec[17] : 0; }

// An instance's world-to-object transform, at the ray's time
INLINE Matrix intoObject(guint *as, guint *rec, unsigned how, float time)
{
	guint *motion = motionOf(as, rec, how);
	Matrix m;
	if (!motion) {
		for (int i = 0; i < 12; i++)
			m.m[i] = ((gfloat *)rec)[i];
		return m;
	}
	const Keys k = keysAt(motion[1], bits(motion[2]), bits(motion[3]), time);
	const int components = (motion[1] & kRtComponents) != 0, words = components ? 16 : 12;
	gfloat *a = (gfloat *)(as + motion[0]) + k.key * words;
	gfloat *b = a + (k.number > 1 ? words : 0);
	if (!components) {
		for (int i = 0; i < 12; i++)
			m.m[i] = a[i] + (b[i] - a[i]) * k.to;
		return inverse(m);
	}
	const float dot = a[9] * b[9] + a[10] * b[10] + a[11] * b[11] + a[12] * b[12];   // (a rotation goes the shorter way)
	float v[16];
	for (int i = 0; i < 16; i++) {
		const float to = i >= 9 && i < 13 && dot < 0 ? -b[i] : b[i];
		v[i] = a[i] + (to - a[i]) * k.to;
	}
	rtFromComponents(v, m.m);
	return inverse(m);
}

INLINE Ray moved(Matrix by, Ray r)
{
	const float *m = by.m;
	return (Ray) { m[0] * r.ox + m[1] * r.oy + m[2] * r.oz + m[3], m[4] * r.ox + m[5] * r.oy + m[6] * r.oz + m[7],
		       m[8] * r.ox + m[9] * r.oy + m[10] * r.oz + m[11], m[0] * r.dx + m[1] * r.dy + m[2] * r.dz,
		       m[4] * r.dx + m[5] * r.dy + m[6] * r.dz, m[8] * r.dx + m[9] * r.dy + m[10] * r.dz };
}

INLINE Ray intoInstance(guint *as, guint *rec, Ray r, unsigned how, float time) { return moved(intoObject(as, rec, how, time), r); }

INLINE int isInstances(guint *as) { return as && as[0] == 0x32534152u; }   // 'RAS2'
INLINE guint *recordAt(guint *as, unsigned i) { return as + 4 + kRtInstanceWords * i; }
INLINE unsigned long recordOf(guint *rec) { return ((unsigned long)rec[13] << 32) | rec[12]; }   // address and options

// The next instance the ray may meet nearer than `best`, or kRtNone: by the tree over them, else each in turn (*next). deep: those of instances too
INLINE unsigned nextInstance(guint *as, Ray ray, float best, unsigned mask, unsigned how, float time, int deep, unsigned *next, RtWalk *w)
{
	const unsigned count = as[1], tree = as[2], list = as[3];
	for (;;) {
		unsigned i = *next;
		if (tree) {
			guint *over = as + tree - kRtNodeBytes / 4;
			const unsigned leaf = !deep && rdna4_ray_stack() != kRtNone ? nextLeafCard(over, ray, best, 0, w) : nextLeaf(over, ray, best, 0, w);
			if (leaf == kRtNone)
				return kRtNone;
			i = as[list + leaf / (kRtNodeBytes / 8)];
		} else if ((*next)++ >= count) {
			return kRtNone;
		}
		guint *rec = recordAt(as, i);
		guint *blas = (guint *)(recordOf(rec) << 4 >> 4);
		if (!(rec[14] & mask) || !blas || !(blas[0] == kRtMagic || (deep && isInstances(blas))) || !blas[1])
			continue;
		guint *motion = motionOf(as, rec, how);
		if (!motion || keysAt(motion[1], bits(motion[2]), bits(motion[3]), time).there)
			return i;
	}
}

// An intersector's answer, as lanes (ints as their bits): intersection type (0 none, 1 triangle, 3 curve), distance, primitive id, geometry index,
// barycentrics u, v (vertex 1's and 2's weights; a curve's parameter as u), front facing, instance index, user instance id, primitive data's address (two lanes).
float16 rdna4_rt_intersect(float ox, float oy, float oz, float dx, float dy, float dz, float tmin, float tmax, guint *as, unsigned how, unsigned mask, float time)
{
	const Ray ray = { ox, oy, oz, dx, dy, dz };
	if (!isRay(ray, tmin, tmax))
		return (float16) { 0 };
	how = (how & ~(3u << kRtForcedShift)) | 1u << kRtForcedShift;
	if (!isInstances(as))
		return primitive(ray, tmin, tmax, as, how, 0, time);
	float16 r = { 0 };
	float best = tmax;
	unsigned next = 0;
	RtWalk w;
	startWalk(&w, tmax, kRtInstances);
	for (unsigned i; (i = nextInstance(as, ray, best, mask, how, time, 0, &next, &w)) != kRtNone;) {
		guint *rec = recordAt(as, i);
		const unsigned long at = recordOf(rec);
		const float16 h = primitive(intoInstance(as, rec, ray, how, time), tmin, best, (guint *)(at << 4 >> 4), how, (unsigned)(at >> kRtOptionsShift), time);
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
unsigned rdna4_rt_instances(guint *as) { return isInstances(as) ? as[1] : 0; }
guint *rdna4_rt_instance(guint *as, unsigned i) { return i < rdna4_rt_instances(as) ? (guint *)(recordOf(recordAt(as, i)) << 4 >> 4) : 0; }

// ---- intersection_query: the same walk, stopped at each primitive the shader has to decide on (a triangle that is not opaque, a box)

void rdna4_rq_reset(Query *q, float ox, float oy, float oz, float dx, float dy, float dz, float tmin, float tmax, guint *as, unsigned how, unsigned mask, float time)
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
	q->time = time;
	q->level = kRtNone;
	startWalk(&q->walk, tmax, kRtPrimitives);
	startWalk(&q->instances, tmax, kRtInstances);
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
	} else if (isInstances(as)) {
		const unsigned n = nextInstance(as, world, q->committed.distance, q->mask, q->how, q->time, 0, &i, &q->instances);
		if (n != kRtNone) {
			guint *rec = recordAt(as, n);
			const unsigned long at = recordOf(rec);
			blas = at << 4 >> 4;
			options = (unsigned)(at >> kRtOptionsShift);
			r = intoInstance(as, rec, world, q->how, q->time);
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
	startWalk(&q->walk, q->committed.distance, kRtPrimitives);
	return blas != 0;
}

typedef __attribute__((address_space(5))) RtLevel Level;
INLINE Level *levelsOf(Query *q) { return (Level *)(q + 1); }

INLINE void startLevel(Level *l, guint *as, unsigned options, Ray r, float far)
{
	l->as = (unsigned long)as;
	l->next = 0;
	l->options = options;
	l->ray[0] = r.ox, l->ray[1] = r.oy, l->ray[2] = r.oz, l->ray[3] = r.dx, l->ray[4] = r.dy, l->ray[5] = r.dz;
	RtWalk w;
	startWalk(&w, far, kRtLevels);
	l->walk = w;
}

// enter() where instances may be of instances again, `levels` of them at most: down into each the ray may meet, and up again after its last
INLINE int enterLevels(Query *q, unsigned levels)
{
	guint *root = (guint *)(unsigned long)q->as;
	const Ray world = { q->origin[0], q->origin[1], q->origin[2], q->direction[0], q->direction[1], q->direction[2] };
	if (!isInstances(root))
		return enter(q);
	if (q->level == kRtNone) {
		q->level = 0;
		startLevel(levelsOf(q), root, 0, world, q->committed.distance);
	}
	for (;;) {
		Level *l = levelsOf(q) + q->level;
		guint *as = (guint *)(unsigned long)l->as;
		const Ray ray = { l->ray[0], l->ray[1], l->ray[2], l->ray[3], l->ray[4], l->ray[5] };
		unsigned next = l->next;
		RtWalk w = l->walk;
		const unsigned n = nextInstance(as, ray, q->committed.distance, q->mask, q->how, q->time, 1, &next, &w);
		l->next = next;
		l->walk = w;
		if (n == kRtNone) {
			if (!q->level)
				return 0;
			q->level--;
			continue;
		}
		guint *rec = recordAt(as, n);
		const unsigned long at = recordOf(rec);
		guint *of = (guint *)(at << 4 >> 4);
		const unsigned options = l->options | (unsigned)(at >> kRtOptionsShift);
		const Ray r = intoInstance(as, rec, ray, q->how, q->time);
		l->instance = n;
		if (isInstances(of)) {
			if (q->level + 1 < levels)
				startLevel(levelsOf(q) + ++q->level, of, options, r, q->committed.distance);
			continue;
		}
		q->candidate.instance = q->level + 1;
		q->blas = (unsigned long)of;
		q->options = options;
		q->o[0] = r.ox, q->o[1] = r.oy, q->o[2] = r.oz;
		q->d[0] = r.dx, q->d[1] = r.dy, q->d[2] = r.dz;
		q->at = 0;
		startWalk(&q->walk, q->committed.distance, kRtPrimitives);
		return 1;
	}
}

INLINE void keepLevels(Query *q)
{
	for (unsigned i = 0; i < q->candidate.instance; i++)
		levelsOf(q)[i].committed = levelsOf(q)[i].instance;
}

// levels: 0 but for instances of instances
INLINE int next(Query *q, unsigned levels)
{
	while (!q->done) {
		if (!q->blas && !(levels ? enterLevels(q, levels) : enter(q)))
			break;
		guint *as = (guint *)(unsigned long)q->blas;
		const unsigned how = q->how, options = q->options;
		const Ray ray = { q->o[0], q->o[1], q->o[2], q->d[0], q->d[1], q->d[2] };
		const float ix = 1.0f / ray.dx, iy = 1.0f / ray.dy, iz = 1.0f / ray.dz, tmin = q->nearest;
		const Keys keys = primitiveKeys(as, how, q->time);

		while (keys.there) {
			if (!q->at) {
				const unsigned leaf = nextPrimitives(as, ray, q->committed.distance, &q->walk);
				if (leaf == kRtNone)
					break;
				q->at = (leaf >> 3) * 4;
			}
			gfloat4 *tri = (gfloat4 *)as + q->at;
			float4 a0 = tri[0], a1 = tri[1], a2 = tri[2];
			const unsigned flags = word(a2.w);
			q->at = flags & kRtLast ? 0 : q->at + 3;
			if (culled(how, options, flags))
				continue;
			moveTo(as, flags, keys, &a0, &a1, &a2);
			Tri t = { 0, 0, 0, 0 };
			int front = 0;
			if (flags & kRtBox) {
				const float4 hi = { a0.w, a1.x, a1.y, 0 };
				if (!meets(ray, ix, iy, iz, a0, hi, tmin, q->committed.distance))
					continue;
			} else if (flags & kRtCurve) {
				t = curve(ray, as, a0, a1, flags, keys, tmin, q->committed.distance);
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
			q->candidate.data = dataOf(as, flags, keys);
			if (flags & kRtBox || !q->candidate.opaque)
				return 1;
			q->committed = q->candidate;
			if (levels)
				keepLevels(q);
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

int rdna4_rq_next(Query *q) { return next(q, 0); }
int rdna4_rq_next_levels(Query *q, unsigned levels) { return next(q, levels); }

// The candidate is the nearest hit from here on, a box's at the distance the shader worked out
void rdna4_rq_commit(Query *q, float distance)
{
	q->committed = q->candidate;
	if (q->candidate.type == 2)
		q->committed.distance = distance;
	if (q->how & kRtAny)
		q->done = 1;
}

void rdna4_rq_commit_levels(Query *q, float distance)
{
	rdna4_rq_commit(q, distance);
	keepLevels(q);
}

// Where in an intersection function table the candidate's function is: its geometry's part, or its instance's
unsigned rdna4_rq_function(Query *q, int ofInstance)
{
	guint *as = (guint *)(unsigned long)(ofInstance ? q->as : q->blas);
	if (ofInstance)
		return isInstances(as) ? recordAt(as, q->candidate.instance)[16] : 0;
	return as[as[3] + q->candidate.geometry];
}

unsigned rdna4_rq_function_levels(Query *q, int ofInstance)   // (the innermost instance's, as Apple's GPUs)
{
	if (!ofInstance)
		return rdna4_rq_function(q, 0);
	Level *l = levelsOf(q) + q->candidate.instance - 1;
	return q->candidate.instance ? recordAt((guint *)(unsigned long)l->as, l->instance)[16] : 0;
}

// A hit's instances, the outermost first: which each is of its structure, and their user IDs
void rdna4_rq_instances(Query *q, int committed, __attribute__((address_space(5))) unsigned *ids, __attribute__((address_space(5))) unsigned *users)
{
	guint *as = (guint *)(unsigned long)q->as;
	const unsigned count = committed ? q->committed.instance : q->candidate.instance;
	for (unsigned i = 0; i < count; i++) {
		guint *rec = recordAt(as, ids[i] = committed ? levelsOf(q)[i].committed : levelsOf(q)[i].instance);
		users[i] = rec[15];
		as = (guint *)(recordOf(rec) << 4 >> 4);
	}
}

unsigned rdna4_rq_instance(Query *q, int committed, unsigned level) { return committed ? levelsOf(q)[level].committed : levelsOf(q)[level].instance; }
unsigned rdna4_rq_user(Query *q, int committed, unsigned level)
{
	guint *as = (guint *)(unsigned long)q->as;
	for (unsigned i = 0;; i++) {
		guint *rec = recordAt(as, rdna4_rq_instance(q, committed, i));
		if (i >= level)
			return rec[15];
		as = (guint *)(recordOf(rec) << 4 >> 4);
	}
}

// Something of the world in the space of a hit's innermost instance
INLINE Ray throughLevels(Query *q, int committed, Ray r)
{
	guint *as = (guint *)(unsigned long)q->as;
	const unsigned count = committed ? q->committed.instance : q->candidate.instance;
	for (unsigned i = 0; i < count; i++) {
		guint *rec = recordAt(as, rdna4_rq_instance(q, committed, i));
		r = intoInstance(as, rec, r, q->how, q->time);
		as = (guint *)(recordOf(rec) << 4 >> 4);
	}
	return r;
}

// The ray in the space of a hit's instance: its origin in lanes 0-2, its direction in 4-6
float16 rdna4_rq_ray(Query *q, int committed)
{
	guint *as = (guint *)(unsigned long)q->as;
	Ray r = { q->origin[0], q->origin[1], q->origin[2], q->direction[0], q->direction[1], q->direction[2] };
	const unsigned i = committed ? q->committed.instance : q->candidate.instance;
	if (isInstances(as) && i < as[1])
		r = intoInstance(as, recordAt(as, i), r, q->how, q->time);
	return (float16) { r.ox, r.oy, r.oz, 0, r.dx, r.dy, r.dz };
}

float16 rdna4_rq_ray_levels(Query *q, int committed)
{
	const Ray r = throughLevels(q, committed, (Ray) { q->origin[0], q->origin[1], q->origin[2], q->direction[0], q->direction[1], q->direction[2] });
	return (float16) { r.ox, r.oy, r.oz, 0, r.dx, r.dy, r.dz };
}

// When the structure the candidate is in moves: its keyframes' number, or the bits of the time of the first or the last (0 where it stands still)
unsigned rdna4_rq_motion(Query *q, unsigned what)
{
	const unsigned v = ((guint *)(unsigned long)q->blas)[4 + what];
	return what ? v : v & kRtKeys;
}

// A transform as Metal's float4x3 (four columns of three, the translation last) in lanes 0-11 (world_space_data's fields, air2amdgpu.cpp rayQuery)
INLINE float16 columns(Matrix m)
{
	float16 r = { 0 };
	for (int c = 0; c < 4; c++)
		for (int k = 0; k < 3; k++)
			r[3 * c + k] = m.m[4 * k + c];
	return r;
}

// Instance i's world-to-object transform, and the one back; identity when the structure is not an instance one
INLINE Matrix worldToObject(guint *as, unsigned i, unsigned how, float time)
{
	const Matrix one = { { 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0 } };
	return isInstances(as) && i < as[1] ? intoObject(as, recordAt(as, i), how, time) : one;
}
float16 rdna4_rt_world_to_object(guint *as, unsigned i, unsigned how, float time) { return columns(worldToObject(as, i, how, time)); }
float16 rdna4_rt_object_to_world(guint *as, unsigned i, unsigned how, float time) { return columns(inverse(worldToObject(as, i, how, time))); }

// The same of a hit in instances of instances: where each axis and the origin go
INLINE Matrix worldToInnermost(Query *q, int committed)
{
	Matrix m;
	for (int c = 0; c < 3; c++) {
		const Ray r = throughLevels(q, committed, (Ray) { 0, 0, 0, c == 0 ? 1.0f : 0, c == 1 ? 1.0f : 0, c == 2 ? 1.0f : 0 });
		m.m[c] = r.dx, m.m[4 + c] = r.dy, m.m[8 + c] = r.dz;
		m.m[3] = r.ox, m.m[7] = r.oy, m.m[11] = r.oz;
	}
	return m;
}
float16 rdna4_rq_world_to_object(Query *q, int committed) { return columns(worldToInnermost(q, committed)); }
float16 rdna4_rq_object_to_world(Query *q, int committed) { return columns(inverse(worldToInnermost(q, committed))); }
