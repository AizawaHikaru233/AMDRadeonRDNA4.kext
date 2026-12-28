/*
 * rtcurve.h
 * AMDRadeonRDNA4
 *
 * A ray and one segment of a curve (MTLAccelerationStructureCurveGeometryDescriptor), as Apple's GPUs have it (measured on an M5,
 * test/curve-probe.mm): plain C, for rtlib.c and for a check on the CPU. The segment is a cubic Bezier curve whatever its basis was, each
 * control point with its radius as the fourth number.
 *
 *   round: a hit lies in the plane across the curve's tangent at its parameter, that radius from the curve. Pieces of the curve are taken
 *          as straight cones for a first guess, which Newton's method then moves onto the curve itself.
 *   flat:  16 straight pieces, each a ribbon turned to the ray, cut where two of them meet, across the curve's tangent there.
 *
 * Straight segments that follow one another are joined by a sphere's caps, a disc's when flat. Where two flat ones overlap on the inside of
 * the bend, Apple's take the one whose axis is nearer to the ray; here the nearer hit is taken.
 */
#pragma once

#define RT_CURVE static inline __attribute__((always_inline))
enum { kRtCurvePieces = 16, kRtCurveSteps = 5 };

typedef struct { float x, y, z, w; } RtPoint;   // (w: the radius)
typedef struct { float t, u; int hit; } RtCurveHit;

RT_CURVE float rtDot(RtPoint a, RtPoint b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
RT_CURVE RtPoint rtAdd(RtPoint a, RtPoint b, float s) { return (RtPoint) { a.x + b.x * s, a.y + b.y * s, a.z + b.z * s, a.w + b.w * s }; }
RT_CURVE RtPoint rtBetween(RtPoint a, RtPoint b, float s) { return rtAdd(a, rtAdd(b, a, -1), s); }

// The point at u, its derivative and its second one
RT_CURVE RtPoint rtCurveAt(const RtPoint p[4], float u, RtPoint *d, RtPoint *dd)
{
	const RtPoint a = rtBetween(p[0], p[1], u), b = rtBetween(p[1], p[2], u), c = rtBetween(p[2], p[3], u);
	const RtPoint e = rtBetween(a, b, u), f = rtBetween(b, c, u), zero = { 0, 0, 0, 0 };
	*d = rtAdd(zero, rtAdd(f, e, -1), 3);
	*dd = rtAdd(zero, rtAdd(rtAdd(c, b, -2), a, 1), 6);
	return rtBetween(e, f, u);
}

RT_CURVE void rtCurveTake(RtCurveHit *best, float t, float u, float tmin)
{
	if (t > tmin && t < best->t)
		*best = (RtCurveHit) { t, u, 1 };
}

// The nearest hit between tmin and tmax. o, d: the ray (w 0); straight: a linear segment; caps: MTLCurveEndCaps at the start and the end.
RT_CURVE RtCurveHit rtCurve(const RtPoint p[4], int flat, int straight, int startCap, int endCap, RtPoint o, RtPoint d, float tmin, float tmax)
{
	RtCurveHit best = { tmax, 0, 0 };
	const int pieces = straight ? 1 : kRtCurvePieces;
	const float reach = straight ? 0 : 4;   // how far a flat piece may go on to where it meets the next, on the outside of a bend
	const float dd = rtDot(d, d);
	RtPoint d1, d2, from = p[0], tangent;
	rtCurveAt(p, 0, &tangent, &d2);

	for (int i = 0; i < pieces; i++) {
		const float u0 = (float)i / pieces, step = 1.0f / pieces;
		const RtPoint to = rtCurveAt(p, u0 + step, &d1, &d2), axis = rtAdd(to, from, -1), w = rtAdd(o, from, -1);
		const float r0 = from.w, dr = axis.w, aa = rtDot(axis, axis), s0 = rtDot(w, axis) / aa, s1 = rtDot(d, axis) / aa;
		const RtPoint before = tangent;
		from = to, tangent = d1;
		if (!(aa > 0))
			continue;
		const float along = dd - aa * s1 * s1;   // the ray's direction across the axis, squared
		if (flat) {
			// the ribbon's side is across the axis and the ray; it ends across the curve's own tangents as the ray sees them, where the next one starts
			const float ax = axis.y * d.z - axis.z * d.y, ay = axis.z * d.x - axis.x * d.z, az = axis.x * d.y - axis.y * d.x, side = ax * ax + ay * ay + az * az;
			if (!(side > 0))
				continue;
			const RtPoint n = { axis.y * az - axis.z * ay, axis.z * ax - axis.x * az, axis.x * ay - axis.y * ax, 0 };
			const float at = -rtDot(w, n) / rtDot(d, n);
			const RtPoint q = rtAdd(w, d, at);
			const float f = rtDot(q, axis) / aa, across2 = q.x * ax + q.y * ay + q.z * az, wide = r0 + dr * __builtin_fminf(__builtin_fmaxf(f, 0), 1);
			const RtPoint start = rtAdd(before, d, -rtDot(before, d) / dd), end = rtAdd(d1, d, -rtDot(d1, d) / dd);
			if (f >= -reach && f <= 1 + reach && rtDot(q, start) >= 0 && rtDot(rtAdd(q, axis, -1), end) <= 0 && across2 * across2 <= wide * wide * side)
				rtCurveTake(&best, at, __builtin_fminf(__builtin_fmaxf(u0 + f * step, 0), 1), tmin);
			continue;
		}
		// the ray and the piece as a cone: a t^2 + 2 b t + c = 0
		const float rs = r0 + dr * s0, r1 = dr * s1;
		const float a = along - r1 * r1, b = rtDot(w, d) - aa * s0 * s1 - rs * r1, c = rtDot(w, w) - aa * s0 * s0 - rs * rs;
		const float disc = b * b - a * c, root = disc > 0 ? __builtin_sqrtf(disc) : 0;
		for (int k = 0; k <= straight; k++) {   // (the far side only of a straight one, for a ray that starts inside)
			float t = (-b + (k ? root : -root)) / a, u = u0 + (s0 + s1 * t) * step;
			if (!straight) {
				if (!(u > u0 - 2 * step && u < u0 + 3 * step))
					break;
				float f, g, ft, fu, gt, gu, near2;
				for (int n = 0;; n++) {   // f: the hit lies across the tangent, g: at the radius
					const RtPoint at = rtCurveAt(p, u, &d1, &d2), q = rtAdd(rtAdd(o, d, t), at, -1);
					f = rtDot(q, d1), g = rtDot(q, q) - at.w * at.w;
					ft = rtDot(d, d1), fu = rtDot(q, d2) - rtDot(d1, d1), gt = 2 * rtDot(q, d), gu = -2 * f - 2 * at.w * d1.w;
					if (n == kRtCurveSteps) {
						near2 = at.w * at.w;
						break;
					}
					const float det = ft * gu - fu * gt;
					t -= (f * gu - fu * g) / det;
					u -= (ft * g - f * gt) / det;
				}
				// not a number, not there, where the curve bends about a point nearer than its radius, or on the way out
				if (!(fu < 0 && f * f <= 1e-6f * rtDot(d1, d1) * near2 && g * g <= 1e-6f * near2 * near2 && gt * fu - gu * ft >= 0))
					break;
			} else if (disc < 0) {
				continue;
			}
			if (u >= 0 && u <= 1)
				rtCurveTake(&best, t, u, tmin);
			if (t > tmin)
				break;
		}
	}
	for (int k = 0; k < 2; k++) {
		const int cap = k ? endCap : startCap;
		const RtPoint end = rtCurveAt(p, (float)k, &d1, &d2), w = rtAdd(o, end, -1);
		if (cap == 2 && flat) {   // half a disc turned to the ray
			const float t = -rtDot(w, d) / dd;
			const RtPoint q = rtAdd(w, d, t);
			if (rtDot(q, q) <= end.w * end.w && (rtDot(q, d1) > 0) == k)
				rtCurveTake(&best, t, (float)k, tmin);
		} else if (cap == 1 && !flat) {
			const float t = -rtDot(w, d1) / rtDot(d, d1);
			const RtPoint q = rtAdd(w, d, t);
			if (rtDot(q, q) <= end.w * end.w)
				rtCurveTake(&best, t, (float)k, tmin);
		} else if (cap == 2) {
			const float b = rtDot(w, d), disc = b * b - dd * (rtDot(w, w) - end.w * end.w), t = (-b - __builtin_sqrtf(disc > 0 ? disc : 0)) / dd;
			if (disc >= 0 && (rtDot(rtAdd(w, d, t), d1) > 0) == k)   // the half outside, from outside
				rtCurveTake(&best, t, (float)k, tmin);
		}
	}
	return best;
}
