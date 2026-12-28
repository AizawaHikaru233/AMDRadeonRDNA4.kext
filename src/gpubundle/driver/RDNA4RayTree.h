//
//  RDNA4RayTree.h
//  AMDRadeonRDNA4
//
//  A primitive acceleration structure's tree, as RDNA4MTLDevice.mm's -build: makes it (test/test-ray-tree.cpp walks it on the CPU).
//
#pragma once
#include <algorithm>
#include <dispatch/dispatch.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <utility>
#include <vector>
#include "rtquery.h"

// The device's own format, which src/gpubundle/helpers/air2amdgpu/rtlib.c traverses and describes: a header, the nodes, the leaves of
// primitives (triangles, boxes and curves) and their data. Built by the CPU, as a command buffer's step: rtPrimitives() writes the vertices (a
// box, or a curve's, as its corners lo, hi, lo), rtBuild() splits them by their boxes into a tree of twos, rtWide() makes the card's nodes of eight of
// that, and -build: then turns each triangle into its edges in place.
typedef struct { float lo[3]; uint32_t right; float hi[3]; uint32_t tris; } RtNode;   // its left half is the node after it; tris: a leaf's first << 4 | number, else 0
enum { kRtCorners = kRtBox | kRtCurve };   // the primitives whose v is a box's corners
typedef struct { float v[9]; uint32_t prim, geom, flags; } RtTri;   // v0, e1, e2 once built (rtlib.c reads them so); flags: rtquery.h's
enum { kRtHeader = kRtNodeBytes, kRtLeaf = 4, kRtLeast = 2 };   // a leaf's primitives; fewer than kRtLeast only where there are no more

// The card's node of up to eight boxes (image_bvh8_intersect_ray; Mesa's radv_gfx12_box_node): numbers as in rtquery.h. A child's box is
// in 4096ths of its parent's extent, a power of two an axis (their exponents in `shape`, the number of children - 1 above them).
typedef struct { uint32_t inner, leaf, parent; float origin[3]; uint32_t shape, turn; uint32_t child[8][3]; } RtBoxes;
static_assert(sizeof(RtBoxes) == kRtNodeBytes);

static uint64_t rtBytes(uint64_t primitives, uint64_t data, uint64_t geometries)
{
	// leaves of kRtLeast or more: at most 64 bytes of them a primitive, or 86 with a third fewer nodes; and a node for each but one
	return kRtHeader + sizeof(RtBoxes) * (primitives + 3) + data + 4 * geometries;
}
// An instance structure's records, whole kRtNodeBytes of them; then at most a node an instance, and the instances' numbers in the tree's order
static uint64_t rtRecordBytes(uint64_t instances) { return (16 + 4 * kRtInstanceWords * instances + kRtNodeBytes - 1) & ~(uint64_t)(kRtNodeBytes - 1); }
static uint64_t rtInstanceBytes(uint64_t instances) { return rtRecordBytes(instances) + (sizeof(RtBoxes) + 4) * std::max(instances, (uint64_t)1); }
// ... and of instances that move: after all that kRtMotionWords each, and `transforms` keyframes, of 16 words where they are components
static uint64_t rtMovingInstanceBytes(uint64_t instances, uint64_t transforms) { return rtInstanceBytes(instances) + 4 * kRtMotionWords * instances + 64 * transforms; }

// Makes sure rtBuild can sort a primitive by its centre: one with a NaN in it, how Vulkan and Direct3D mark one that is not there, or a triangle
// without an end becomes a point, a triangle no ray meets. A box without an end ends far out.
static float rtFar(float x) { return fabsf(x) > 1e37f ? copysignf(1e37f, x) : x; }
static void rtPlaceable(RtTri *t)
{
	for (float &x : t->v) {
		if (t->flags & kRtBox)
			x = rtFar(x);
		if (!(fabsf(x) <= 1e37f)) {
			memset(t->v, 0, sizeof t->v);
			t->flags &= ~kRtCorners;
			return;
		}
	}
}

// One segment of a curve as a cubic Bezier curve's control points (rtcurve.h), from the `n` the app gave in its basis (MTLCurveBasis). The radius goes with them.
static void rtBezier(const float p[4][4], int n, int basis, float to[4][4])
{
	enum { kSpline = 0, kCatmullRom = 1 };
	for (int k = 0; k < 4; k++) {
		const float a = p[0][k], b = p[1][k], c = n > 2 ? p[2][k] : b, d = n > 3 ? p[3][k] : c;
		float v[4] = { a, b, c, d };
		if (basis == kSpline && n == 4) {
			v[0] = (a + 4 * b + c) / 6, v[1] = (2 * b + c) / 3, v[2] = (b + 2 * c) / 3, v[3] = (b + 4 * c + d) / 6;
		} else if (basis == kCatmullRom) {
			v[0] = b, v[1] = b + (c - a) / 6, v[2] = c - (d - b) / 6, v[3] = c;
		} else if (n == 3) {   // a quadratic one, of a B-spline or its own points, raised to a cubic
			const bool spline = basis == kSpline;
			v[0] = spline ? (a + b) / 2 : a, v[3] = spline ? (b + c) / 2 : c;
			v[1] = (v[0] + 2 * b) / 3, v[2] = (v[3] + 2 * b) / 3;
		} else if (n == 2) {
			v[1] = a + (b - a) / 3, v[2] = b - (b - a) / 3, v[3] = b;
		}
		for (int i = 0; i < 4; i++)
			to[i][k] = v[i];
	}
}

// Half the surface area of a box (the SAH's measure; the factor does not change which split is cheapest).
static float rtArea(const float lo[3], const float hi[3])
{
	const float x = hi[0] - lo[0], y = hi[1] - lo[1], z = hi[2] - lo[2];
	return x * y + y * z + z * x;
}

// Where tris[first, first + count) split by the surface area heuristic over kBins bins of their centres along each axis: the number that
// goes left (they are moved there), or 0 when no bin boundary separates them. The median split this replaced gave Quake's levels loose
// boxes, and MetalQuake's ray-traced world took 3 ms a draw at 5120x2880 (2026-11-24).
static uint32_t rtSplitSah(RtTri *tris, uint32_t first, uint32_t count, const float clo[3], const float chi[3], uint32_t least)
{
	enum { kBins = 16 };
	int bestAxis = -1;
	uint32_t bestBin = 0;
	float bestCost = INFINITY;
	for (int a = 0; a < 3; a++) {
		const float extent = chi[a] - clo[a];
		if (!(extent > 0))
			continue;
		struct { uint32_t n; float lo[3], hi[3]; } bin[kBins];
		for (int b = 0; b < kBins; b++) {
			bin[b].n = 0;
			for (int k = 0; k < 3; k++)
				bin[b].lo[k] = INFINITY, bin[b].hi[k] = -INFINITY;
		}
		for (uint32_t i = first; i < first + count; i++) {
			const float c = tris[i].v[a] + tris[i].v[3 + a] + tris[i].v[6 + a];
			const int b = std::min((int)((c - clo[a]) / extent * kBins), kBins - 1);
			bin[b].n++;
			for (int v = 0; v < 3; v++)
				for (int k = 0; k < 3; k++)
					bin[b].lo[k] = fminf(bin[b].lo[k], tris[i].v[3 * v + k]), bin[b].hi[k] = fmaxf(bin[b].hi[k], tris[i].v[3 * v + k]);
		}
		// the right side's cost for each boundary, swept from the right; then the left side's, swept from the left
		float rightCost[kBins];
		uint32_t n = 0;
		float lo[3] = { INFINITY, INFINITY, INFINITY }, hi[3] = { -INFINITY, -INFINITY, -INFINITY };
		for (int b = kBins - 1; b > 0; b--) {
			n += bin[b].n;
			for (int k = 0; k < 3; k++)
				lo[k] = fminf(lo[k], bin[b].lo[k]), hi[k] = fmaxf(hi[k], bin[b].hi[k]);
			rightCost[b] = n ? n * rtArea(lo, hi) : 0;
		}
		n = 0;
		for (int k = 0; k < 3; k++)
			lo[k] = INFINITY, hi[k] = -INFINITY;
		for (int b = 0; b < kBins - 1; b++) {
			n += bin[b].n;
			for (int k = 0; k < 3; k++)
				lo[k] = fminf(lo[k], bin[b].lo[k]), hi[k] = fmaxf(hi[k], bin[b].hi[k]);
			if (n < least || count - n < least)
				continue;
			const float cost = n * rtArea(lo, hi) + rightCost[b + 1];
			if (cost < bestCost)
				bestCost = cost, bestAxis = a, bestBin = (uint32_t)b;
		}
	}
	if (bestAxis < 0)
		return 0;
	// in place: those in bins 0..bestBin to the front
	const float extent = chi[bestAxis] - clo[bestAxis];
	uint32_t left = first;
	for (uint32_t i = first; i < first + count; i++) {
		const float c = tris[i].v[bestAxis] + tris[i].v[3 + bestAxis] + tris[i].v[6 + bestAxis];
		if ((uint32_t)std::min((int)((c - clo[bestAxis]) / extent * kBins), kBins - 1) <= bestBin) {
			const RtTri t = tris[left];
			tris[left++] = tris[i];
			tris[i] = t;
		}
	}
	return left - first;
}

// The subtree of tris[first, first + count) at nodes[at], of at most 2 count - 1 nodes from there on; leaves of at most `most` triangles (and
// never less than `least` where there are more), split by the surface area heuristic (rtSplitSah), or at the median of the widest axis of
// their centres where no bin boundary separates them or below depth 48 (the median keeps the recursion shallow on a secondary thread's
// stack whatever the geometry). The halves of a large one are built at the same time.
static void rtBuild(RtTri *tris, uint32_t first, uint32_t count, RtNode *nodes, uint32_t at = 0, uint32_t depth = 0, uint32_t most = kRtLeaf, uint32_t least = kRtLeast)
{
	RtNode *n = &nodes[at];
	float clo[3] = { INFINITY, INFINITY, INFINITY }, chi[3] = { -INFINITY, -INFINITY, -INFINITY };
	for (int a = 0; a < 3; a++) {
		n->lo[a] = INFINITY;
		n->hi[a] = -INFINITY;
	}
	for (uint32_t i = first; i < first + count; i++)
		for (int a = 0; a < 3; a++) {
			const float c = tris[i].v[a] + tris[i].v[3 + a] + tris[i].v[6 + a];
			clo[a] = fminf(clo[a], c);
			chi[a] = fmaxf(chi[a], c);
			for (int k = 0; k < 3; k++) {
				n->lo[a] = fminf(n->lo[a], tris[i].v[3 * k + a]);
				n->hi[a] = fmaxf(n->hi[a], tris[i].v[3 * k + a]);
			}
		}
	if (count <= most) {
		n->tris = first << 4 | count;
		return;
	}
	uint32_t left = depth < 48 ? rtSplitSah(tris, first, count, clo, chi, least) : 0;
	if (!left) {
		int axis = chi[1] - clo[1] > chi[0] - clo[0] ? 1 : 0;
		axis = chi[2] - clo[2] > chi[axis] - clo[axis] ? 2 : axis;
		left = count / 2;
		std::nth_element(tris + first, tris + first + left, tris + first + count, [axis](const RtTri &a, const RtTri &b) {
			return a.v[axis] + a.v[3 + axis] + a.v[6 + axis] < b.v[axis] + b.v[3 + axis] + b.v[6 + axis];
		});
	}
	n->tris = 0;
	n->right = at + 2 * left;   // (after the left half's nodes, if it had one a triangle)
	const uint32_t right = n->right;
	void (^half)(size_t) = ^(size_t i) {
		if (i)
			rtBuild(tris, first + left, count - left, nodes, right, depth + 1, most, least);
		else
			rtBuild(tris, first, left, nodes, at + 1, depth + 1, most, least);
	};
	if (count > 4096)
		dispatch_apply(2, DISPATCH_APPLY_AUTO, half);
	else
		half(0), half(1);
}

static uint32_t rtLeafUnits(uint32_t primitives) { return (uint32_t)((primitives * sizeof(RtTri) + kRtNodeBytes - 1) / kRtNodeBytes); }

// rtBuild's tree `two` as the card's nodes at `nodes`; their number. A leaf's number is its place, in kRtNodeBytes, among the leaves (each
// taking units(its primitives) of them); `put`: where each goes, and two's node.
struct RtPut { uint32_t at, node; };
static uint32_t rtWide(const RtNode *two, RtBoxes *nodes, uint32_t (*units)(uint32_t), std::vector<RtPut> &put)
{
	std::vector<std::pair<uint32_t, uint32_t>> todo = { { 0, kRtNone } };   // two's node, its parent's number: the card's nodes in order
	uint32_t leaves = 0;
	for (size_t at = 0; at < todo.size(); at++) {
		const auto [root, parent] = todo[at];
		uint32_t kids[8] = { root }, n = 1;
		if (!two[root].tris)   // (a structure of one leaf: a node of it alone)
			for (n = 0; n < 8;) {
				int widest = -1;
				float most = -1;
				for (uint32_t i = 0; i < n; i++)
					if (const float area = rtArea(two[kids[i]].lo, two[kids[i]].hi); !two[kids[i]].tris && !(area <= most))
						widest = (int)i, most = area;
				if (n && widest < 0)
					break;
				const uint32_t split = n ? kids[widest] : root;
				kids[n ? widest : 0] = split + 1;
				n = n ? n : 1;
				kids[n++] = two[split].right;
			}
		std::stable_sort(kids, kids + n, [&](uint32_t a, uint32_t b) { return !two[a].tris && two[b].tris; });   // (leaves after nodes, as the card counts)
		RtBoxes *b = nodes + at;
		memset(b, 0, sizeof *b);
		b->inner = (uint32_t)(kRtHeader / 8 + todo.size() * (kRtNodeBytes / 8));
		b->leaf = leaves * (kRtNodeBytes / 8);
		b->parent = parent;
		b->shape = (n - 1) << 28;
		b->turn = 0x7f;   // (its boxes are along the axes)
		double step[3];
		for (int a = 0; a < 3; a++) {
			// the least power of two the box fits, never so small that 4096ths of it vanish beside the box's place
			const double lo = two[root].lo[a], hi = two[root].hi[a], least = std::max(fabs(lo), fabs(hi)) * 0x1p-20;
			int e;
			frexp(std::max({ hi - lo, least, 0x1p-100 }), &e);
			b->origin[a] = two[root].lo[a];
			b->shape |= (uint32_t)(e + 127) << 8 * a;
			step[a] = ldexp(1, e - 12);
		}
		for (uint32_t i = 0; i < 8; i++) {
			uint32_t *c = b->child[i];
			c[0] = 0xffffffff, c[1] = 0xfff;
			if (i >= n)
				continue;
			const RtNode *k = &two[kids[i]];
			uint32_t lo[3], hi[3];
			for (int a = 0; a < 3; a++) {
				lo[a] = (uint32_t)fmin(fmax(floor(((double)k->lo[a] - b->origin[a]) / step[a]), 0), 4095);
				hi[a] = (uint32_t)fmin(fmax(ceil(((double)k->hi[a] - b->origin[a]) / step[a]) - 1, 0), 4095);
			}
			const uint32_t size = k->tris ? units(k->tris & 15) : 1;
			c[0] = lo[0] | lo[1] << 12;
			c[1] = lo[2] | hi[0] << 12 | 0xffu << 24;   // (any ray's mask)
			c[2] = hi[1] | hi[2] << 12 | (k->tris ? 0 : kRtBoxNode) << 24 | size << 28;
			if (k->tris)
				put.push_back({ leaves, kids[i] }), leaves += size;
			else
				todo.push_back({ kids[i], (uint32_t)(kRtHeader + at * kRtNodeBytes) / 8 | kRtBoxNode });
		}
	}
	return (uint32_t)todo.size();
}

// A primitive structure's nodes and leaves of `tris` in `base`, from kRtHeader on; its end, where the primitives' data goes. *used: the nodes.
static uint64_t rtPrimitiveTree(const RtNode *two, const RtTri *tris, uint8_t *base, uint32_t *used)
{
	std::vector<RtPut> put;
	RtBoxes *nodes = (RtBoxes *)(base + kRtHeader);
	*used = rtWide(two, nodes, rtLeafUnits, put);
	const uint64_t first = kRtHeader + (uint64_t)*used * kRtNodeBytes;
	const uint64_t end = first + (put.back().at + (uint64_t)rtLeafUnits(two[put.back().node].tris & 15)) * kRtNodeBytes;
	for (uint32_t i = 0; i < *used; i++)
		nodes[i].leaf += (uint32_t)(first / 8);
	for (const RtPut &p : put) {
		RtTri *to = (RtTri *)(base + first + (uint64_t)p.at * kRtNodeBytes);
		const uint32_t n = two[p.node].tris & 15;
		memcpy(to, tris + (two[p.node].tris >> 4), n * sizeof *to);
		to[n - 1].flags |= kRtLast;
		for (uint32_t i = 0; i < n; i++)
			if (to[i].flags >> kRtDataShift)   // its place in the data + 1, now from the structure's start
				to[i].flags += (uint32_t)(end / 16 - 1) << kRtDataShift;
	}
	return end;
}

// The tree over the instances of the structure at `head`, after its records: a leaf each, its number the place of the instance's in the
// list after the nodes. `boxes`: a box in the world for each instance a ray can meet (corners lo, hi, lo; prim: which one).
static void rtInstanceTree(uint32_t *head, uint32_t count, std::vector<RtTri> &boxes)
{
	const uint64_t at = rtRecordBytes(count);
	std::vector<RtNode> two(2 * boxes.size() + 1);
	std::vector<RtPut> put;
	rtBuild(boxes.data(), 0, (uint32_t)boxes.size(), two.data(), 0, 0, 1, 1);
	const uint32_t used = rtWide(two.data(), (RtBoxes *)((uint8_t *)head + at), [](uint32_t) { return 1u; }, put);
	head[2] = (uint32_t)(at / 4);
	head[3] = (uint32_t)((at + (uint64_t)used * kRtNodeBytes) / 4);
	for (const RtPut &p : put)
		head[head[3] + p.at] = boxes[two[p.node].tris >> 4].prim;
}

// The box around two of rtInstanceTree's
static RtTri rtAround(const RtTri &a, const RtTri &b)
{
	RtTri t = a;
	for (int r = 0; r < 3; r++)
		t.v[r] = t.v[6 + r] = fminf(a.v[r], b.v[r]), t.v[3 + r] = fmaxf(a.v[3 + r], b.v[3 + r]);
	return t;
}

// The box in the world of one of `lo`..`hi` (3 floats each) moved by m, as rtInstanceTree takes it. Wider by what rounding moves a ray that
// goes into the instance's space.
static RtTri rtWorldBox(const float m[3][4], const float box[6], uint32_t instance)
{
	RtTri t = {};
	for (int r = 0; r < 3; r++) {
		double lo = m[r][3], hi = m[r][3], most = fabs(m[r][3]);
		for (int c = 0; c < 3; c++) {
			const double a = (double)m[r][c] * box[c], b = (double)m[r][c] * box[3 + c];
			lo += fmin(a, b), hi += fmax(a, b), most += fmax(fabs(a), fabs(b));
		}
		t.v[r] = t.v[6 + r] = rtFar((float)(lo - most * 0x1p-18));
		t.v[3 + r] = rtFar((float)(hi + most * 0x1p-18));
	}
	t.prim = instance;
	return t;
}

// The same of an instance that moves over `keys` keyframes, `transforms`: matrices of 3 rows of 4, or components of 16 floats. A matrix's
// points go straight from one keyframe to the next, so the boxes at them hold all the way; what turns goes in a curve: boxes at many
// times, wider by what it can leave them in between (a 256th of a keyframe's way squared, eightfold for its bend, of how far from its axis it is).
static RtTri rtMovingBox(const float *transforms, uint32_t keys, bool components, const float box[6], uint32_t instance)
{
	const int steps = components ? 32 : 1, words = components ? 16 : 12;
	RtTri all = {};
	float radius = 0;
	for (uint32_t k = 0; k < keys; k++) {
		const float *a = transforms + k * words, *b = k + 1 < keys ? a + words : a;
		const float dot = components ? a[9] * b[9] + a[10] * b[10] + a[11] * b[11] + a[12] * b[12] : 1;
		for (int c = 0; components && c < 3; c++) {
			const float most = fmaxf(fabsf(box[c]), fabsf(box[3 + c]));
			radius = fmaxf(radius, 2 * (fabsf(a[c]) * most + fabsf(a[6 + c]) + fabsf(a[3 + c]) * fmaxf(fmaxf(fabsf(box[1]), fabsf(box[4])), fmaxf(fabsf(box[2]), fabsf(box[5])))));
		}
		for (int s = 0; s < steps; s++) {
			float m[3][4], v[16];
			for (int i = 0; i < words; i++) {
				const float to = i >= 9 && i < 13 && dot < 0 ? -b[i] : b[i];
				v[i] = a[i] + (to - a[i]) * s / steps;
			}
			components ? rtFromComponents(v, m[0]) : (void)memcpy(m, v, sizeof m);
			const RtTri t = rtWorldBox(m, box, instance);
			all = k || s ? rtAround(all, t) : t;
		}
	}
	for (int r = 0; components && r < 3; r++)
		all.v[r] = all.v[6 + r] = all.v[r] - radius / 32, all.v[3 + r] += radius / 32;
	return all;
}
