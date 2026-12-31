/*
 * rtquery.h
 * AMDRadeonRDNA4
 *
 * What a Metal intersection_query keeps between its calls: rtlib.c works on it, air2amdgpu.cpp makes one (an alloca the optimiser turns
 * into registers) and reads its fields for the get_candidate_ and get_committed_ functions. Whole words only, the same on both sides.
 */
#pragma once

typedef struct {
	unsigned type;   // Metal's intersection_type: 0 none, 1 triangle, 2 bounding box, 3 curve (its parameter: u)
	float distance;
	unsigned primitive, geometry;
	float u, v;
	unsigned front, opaque;
	unsigned instance, user;
	unsigned long long data;   // the primitive's own bytes, 0: none
} RtHit;

// Where a walk of a structure's nodes is (rtlib.c nextLeaf): node numbers as the card has them, kRtNone: none
enum { kRtStack = 7, kRtLost = 16 };   // (7: all the other boxes of one node)
typedef struct {
	unsigned node, last, box;    // the next node, the one before it, and the last one that was not a leaf
	unsigned stack[kRtStack];    // the nodes still to visit, the next first
	unsigned top;                // the node the walk need not go above: nothing outside it is left to visit
	unsigned held;               // how many nodes the stack has, and kRtLost once some fell off its end
	unsigned inner, outside;     // a node in it whose own are looked for less far, and the one on the stack after all of those
	float far, first;            // how far the walk looks for boxes where it is, and outside `inner`
} RtWalk;

typedef struct {
	RtHit candidate, committed;
	float origin[3], direction[3], nearest;   // the ray as given (world space), and its minimum distance
	float o[3], d[3];                         // the ray in the space of the instance being walked
	unsigned mask, how;                       // RtHow
	unsigned long long as, blas;              // the structure asked, and the primitive one being walked (0: the next instance's turn)
	unsigned next, options;                   // the instance after it (without a tree over them), its options
	RtWalk walk, instances;                   // the primitive structure's, and the one over the instances
	unsigned at;                              // the leaf's next primitive, in 16 bytes from the structure's start (0: the next leaf's turn)
	unsigned done;
	float time;                               // of what moves (kRtPrimitiveMotion, kRtInstanceMotion)
	unsigned level;                           // of the instances of instances walked now, kRtNone before the first
	unsigned unused;
} RtQuery;

// Instances of instances (max_levels): a level of them each, right after the RtQuery of a query that asks for them, whose hits' `instance` is then
// how many levels they are down. In scratch memory, as the level is known only at run time.
typedef struct {
	unsigned long long as;
	unsigned next, instance, committed, options;   // options: those of every instance around it
	float ray[6];                                  // in its space
	RtWalk walk;
} RtLevel;

// An intersector's or a query's settings in one word (Metal's values, metal_raytracing)
// (the geometry types to expect and the identity transforms are promises, kept for get_intersection_params alone)
enum { kRtAny = 1, kRtCounterClockwise = 2, kRtCullShift = 2, kRtGeometryShift = 4, kRtOpacityShift = 7, kRtForcedShift = 9, kRtTypeShift = 11, kRtIdentityShift = 14,
       kRtPrimitiveMotion = 1 << 16, kRtInstanceMotion = 1 << 17,   // the ray has a time
       kRtCurves = 1 << 15 };   // the shader asks for curves or says it expects them: without either they are passed over, and it has no code for them

// A primitive's last word: its flags, and above them where its data is, in 16 bytes from the structure's start (0: none)
enum { kRtOpaque = 1, kRtBox = 2, kRtLast = 4, kRtCurve = 8, kRtDataShift = 4 };   // kRtLast: its leaf's last

// A curve's segment has the corners of its box, as a box; its data starts with its four control points (rtcurve.h RtPoint) and a word of
// what it is, kRtCurveBytes in all, and what the app gave follows
// Primitives that move: before that data, one after another, each keyframe's own: a curve's kRtCurveBytes, or kRtKeyBytes with a triangle's or box's nine
// floats and a word of whether data follows. The primitive itself is as in the first, a curve's box around them all.
enum { kRtKeyBytes = 48 };

enum { kRtCurveFlat = 1, kRtCurveStraight = 2, kRtCurveHasData = 4, kRtCurveStartShift = 3, kRtCurveEndShift = 5, kRtCurveBytes = 80 };

// A structure's nodes are the card's own (image_bvh8_intersect_ray), 128 bytes each. A node's number: its place / 8, with its type in the
// low bits: 5 a node of up to eight boxes, 0 a leaf of our primitives. The first is right after the structure's header.
enum { kRtNodeBytes = 128, kRtBoxNode = 5, kRtRoot = kRtNodeBytes / 8 | kRtBoxNode };
#define kRtNone 0xffffffffu
#define kRtMagic 0x33534152u   // 'RAS3'

// An instance's options (MTLAccelerationStructureInstanceOptions), in the top four bits of its structure's address
enum { kRtNoCulling = 1, kRtInstanceCounterClockwise = 2, kRtInstanceOpaque = 4, kRtInstanceNonOpaque = 8, kRtOptionsShift = 60 };

// An instance's record in words: its world-to-object transform (3 rows of 4), its structure's address, mask, user ID, the offset it adds in
// an intersection function table, where in the structure its motion is (a word; 0: none), 2 of nothing. (A geometry's offsets are words after a primitive structure's data, from its header's word 3 on.)
enum { kRtInstanceWords = 20 };

// An instance's motion: the word its first keyframe is at, their number with these above it, and the times of the first and the last. A keyframe is
// a transform of 3 rows of 4 as an instance's, but from the object to the world, or 16 words as MTLComponentTransform has them.
enum { kRtMotionWords = 4, kRtVanishBefore = 1 << 28, kRtVanishAfter = 1 << 29, kRtComponents = 1 << 30, kRtKeys = kRtVanishBefore - 1 };

// An MTLComponentTransform's: scale, shear and pivot, then the rotation, then the translation, as 3 rows of 4
static inline __attribute__((always_inline)) void rtFromComponents(const float *v, float *m)
{
	const float len = v[9] * v[9] + v[10] * v[10] + v[11] * v[11] + v[12] * v[12], two = len > 0 ? 2.0f / len : 0;
	const float x = v[9], y = v[10], z = v[11], w = v[12];
	const float r[3][3] = { { 1 - two * (y * y + z * z), two * (x * y - z * w), two * (x * z + y * w) },
		                { two * (x * y + z * w), 1 - two * (x * x + z * z), two * (y * z - x * w) },
		                { two * (x * z - y * w), two * (y * z + x * w), 1 - two * (x * x + y * y) } };
	const float s[3][4] = { { v[0], v[3], v[4], v[6] }, { 0, v[1], v[5], v[7] }, { 0, 0, v[2], v[8] } };
	for (int i = 0; i < 3; i++)
		for (int c = 0; c < 4; c++)
			m[4 * i + c] = r[i][0] * s[0][c] + r[i][1] * s[1][c] + r[i][2] * s[2][c] + (c == 3 ? v[13 + i] : 0);
}
