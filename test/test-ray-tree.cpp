// The driver's ray tracing tree (src/gpubundle/driver/RDNA4RayTree.h) walked by the shaders' own code (rtlib.c) on the CPU, with the card's box
// test done here: every ray meets what a look at each triangle says, the nearest, any and all of them, and the tree fits the size asked for.
//   make test (Makefile: test-ray-tree)
#include <stdio.h>
#include "RDNA4RayTree.h"

#define address_space(n) unused
typedef unsigned Uint4 __attribute__((ext_vector_type(4)));
typedef unsigned Uint10 __attribute__((ext_vector_type(10)));
typedef float Float3 __attribute__((ext_vector_type(3)));

static unsigned long steps, again;   // nodes tested, and those tested once more on the way back up
static std::vector<std::pair<const uint8_t *, const uint8_t *>> trees;   // where nodes are

// image_bvh8_intersect_ray on a node of ours: leaves first, then boxes, each the nearest first
static Uint10 cardBoxes(unsigned long base, float far, unsigned char, Float3 o, Float3 d, unsigned node, Uint4, Float3 *, Float3 *)
{
	const uint8_t *at = (const uint8_t *)((base + (node & ~7u)) << 3);
	if ((node & 7) != kRtBoxNode || std::none_of(trees.begin(), trees.end(), [&](auto &t) { return at >= t.first && at < t.second && (at - t.first) % kRtNodeBytes == 0; }))
		printf("no node: %x\n", node), abort();
	const RtBoxes *b = (const RtBoxes *)at;
	struct Met { bool box; float near; unsigned node; } met[8];
	unsigned n = 0, inner = b->inner, leaf = b->leaf;
	steps++;
	for (unsigned i = 0; i <= b->shape >> 28; i++) {
		const uint32_t *c = b->child[i];
		const uint32_t q[6] = { c[0] & 0xfff, c[0] >> 12 & 0xfff, c[1] & 0xfff, c[1] >> 12 & 0xfff, c[2] & 0xfff, c[2] >> 12 & 0xfff }, type = c[2] >> 24 & 15;
		unsigned &next = type == kRtBoxNode ? inner : leaf;
		const unsigned id = next | type;
		next += (c[2] >> 28) * (kRtNodeBytes / 8);
		double near = 0, till = far;
		for (int a = 0; a < 3; a++) {
			const double step = ldexp(1, (int)(b->shape >> 8 * a & 0xff) - 127 - 12), lo = b->origin[a] + q[a] * step, hi = b->origin[a] + (q[3 + a] + 1) * step;
			if (d[a] == 0) {
				if (o[a] < lo || o[a] > hi)
					near = INFINITY;
				continue;
			}
			const double x = (lo - o[a]) / d[a], y = (hi - o[a]) / d[a];
			near = fmax(near, fmin(x, y)), till = fmin(till, fmax(x, y));
		}
		if (near <= till)
			met[n++] = { type == kRtBoxNode, (float)near, id };
	}
	std::stable_sort(met, met + n, [](const Met &x, const Met &y) { return x.box != y.box ? y.box : x.near < y.near; });
	Uint10 r;
	for (unsigned i = 0; i < 10; i++)
		r[i] = i < n ? met[i].node : kRtNone;
	return r;
}
#define __builtin_amdgcn_image_bvh8_intersect_ray cardBoxes

// ds_bvh_stack_push8_pop1_rtn as the card was seen to do it (2027-01-01): the children after `last`, the nearest on top, then the top one off.
// A full stack loses its oldest. Its address: how many it holds in the low 5 bits, bit 30 once it has lost one, the place from bit 15 on.
typedef unsigned Uint2 __attribute__((ext_vector_type(2)));
typedef unsigned Uint8 __attribute__((ext_vector_type(8)));
static bool onCard;              // the walks on that stack, or in registers
static unsigned long lost;       // nodes it lost
static Uint2 cardStackOp(unsigned address, unsigned last, Uint8 nodes, unsigned entries)
{
	static unsigned stack[2][32];
	unsigned *const s = stack[(address >> 15 & 0x3fff) / (32 * entries)];
	unsigned held = address & 31, flags = address & 1u << 30, from = 0;
	if (last != 0xffffffff)
		while (from < 8 && nodes[from++] != last)
			;
	for (unsigned i = 8; nodes[0] != 0xfffffff9 && i-- > from;) {
		if (nodes[i] == 0xffffffff)
			continue;
		if (held == entries)
			memmove(s, s + 1, 4 * --held), flags = 1u << 30, lost++;
		s[held++] = nodes[i];
	}
	const unsigned node = held ? s[--held] : flags ? 0xffffffff : 0xfffffffe;
	return (Uint2){ node, (address & 0x1fff8000) | flags | held };
}
#define __builtin_amdgcn_ds_bvh_stack_push8_pop1_rtn cardStackOp
extern "C" unsigned rdna4_ray_stack(void) { return onCard ? 0 : 0xffffffff; }
#include "rtlib.c"

static float rnd(float lo, float hi) { return lo + (hi - lo) * (float)drand48(); }

static int all()
{
	int cases = 0, wrong = 0;
	again = 0;
	srand48(7);
	const uint32_t counts[] = { 0, 1, 2, 3, 4, 5, 6, 7, 9, 17, 100, 1000, 20000 };
	for (int scene = 0; scene < 7; scene++)
		for (uint32_t count : counts) {
			// scattered; a sheet (flat); all in one place; far from the origin; long needles; many alike; some not finite
			std::vector<RtTri> tris(count);
			for (uint32_t i = 0; i < count; i++) {
				RtTri &t = tris[i];
				float c[3] = { rnd(-1, 1), scene == 1 ? 0 : rnd(-1, 1), rnd(-1, 1) };
				const float size = scene == 4 ? 1.5f : count > 100 ? 0.05f : 0.5f;
				for (int v = 0; v < 3; v++)
					for (int a = 0; a < 3; a++)
						t.v[3 * v + a] = (scene == 2 || (scene == 5 && i % 3) ? 0.1f : c[a]) + (scene == 1 && a == 1 ? 0 : scene == 4 && a ? rnd(-0.01f, 0.01f) : rnd(-size, size)) + (scene == 3 ? 5000 : 0);
				t.prim = i, t.geom = i % 5, t.flags = (i % 7 ? 0 : 1) | (i % 2 ? 0 : (i + 1) << kRtDataShift);
				if (scene == 6 && i % 3 == 0)
					t.v[lrand48() % 9] = i % 2 ? NAN : INFINITY, rtPlaceable(&t);
			}
			std::vector<RtTri> every = tris;
			for (RtTri &t : every)
				for (int k = 0; k < 6; k++)
					t.v[3 + k] -= t.v[k % 3];
			const uint64_t room = rtBytes(count, 16 * count, 5);
			void *memory = nullptr;
			posix_memalign(&memory, 4096, room);
			uint32_t *head = (uint32_t *)memory, used = 0;
			memset(memory, 0xaa, room);
			std::vector<RtNode> two(2 * (size_t)count + 1);
			if (count)
				rtBuild(tris.data(), 0, count, two.data());
			for (RtTri &t : tris)
				for (int k = 0; k < 6; k++)
					t.v[3 + k] -= t.v[k % 3];
			const uint64_t data = count ? rtPrimitiveTree(two.data(), tris.data(), (uint8_t *)memory, &used) : kRtHeader;
			head[0] = kRtMagic, head[1] = used;
			trees = { { (const uint8_t *)memory + kRtHeader, (const uint8_t *)memory + kRtHeader + used * (size_t)kRtNodeBytes } };
			cases++;
			if (data + 16 * count + 4 * 5 > room)
				wrong++, printf("scene %d, %u triangles: %llu bytes, asked for %llu\n", scene, count, data + 16 * count + 20, room);

			for (int i = 0; i < (count > 1000 ? 200 : 600); i++) {
				float o[3], d[3];
				for (int a = 0; a < 3; a++)
					o[a] = rnd(-2, 2) + (scene == 3 ? 5000 : 0), d[a] = i % 5 == a ? 0 : rnd(-1, 1);
				if (count && i % 3)   // at one of them
					for (int a = 0; a < 3; a++) {
						const RtTri &t = every[lrand48() % count];
						d[a] = i % 5 == a ? 0 : t.v[a] + 0.3f * (t.v[3 + a] + t.v[6 + a]) - o[a];
					}
				if (i % 11 == 0)
					d[0] = d[2] = 0, d[1] = 1;
				const float tmin = i % 4 ? 0 : 0.2f, tmax = i % 4 == 1 ? 1 : INFINITY;
				const Ray ray = { o[0], o[1], o[2], d[0], d[1], d[2] };
				if (!isRay(ray, tmin, tmax))
					continue;
				std::vector<uint32_t> meets;
				float nearest = INFINITY;
				for (const RtTri &t : every) {
					const float4 a0 = { t.v[0], t.v[1], t.v[2], t.v[3] }, a1 = { t.v[4], t.v[5], t.v[6], t.v[7] }, a2 = { t.v[8], 0, 0, 0 };
					if (const Tri m = triangle(ray, a0, a1, a2, tmin, tmax); m.det != 0)
						meets.push_back(t.prim), nearest = fminf(nearest, m.d);
				}
				cases += 3;
				const float16 h = rdna4_rt_intersect(o[0], o[1], o[2], d[0], d[1], d[2], tmin, tmax, head, 0, ~0u, 0);
				const uint32_t hit = word(h[2]);
				const uint64_t place = (uint64_t)word(h[10]) << 32 | word(h[9]);
				if ((word(h[0]) == 1) != !meets.empty() || (!meets.empty() && (fabsf(h[1] - nearest) > 1e-5f * nearest || !std::count(meets.begin(), meets.end(), hit) || word(h[3]) != hit % 5 || place != (hit % 2 ? 0 : (uint64_t)memory + data + 16 * hit))))
					wrong++, printf("scene %d, %u triangles, ray %d: the nearest at %g, not %g\n", scene, count, i, h[1], nearest);
				if ((word(rdna4_rt_intersect(o[0], o[1], o[2], d[0], d[1], d[2], tmin, tmax, head, kRtAny, ~0u, 0)[0]) == 1) != !meets.empty())
					wrong++, printf("scene %d, %u triangles, ray %d: any\n", scene, count, i);
				// a query that takes none is asked about each once, wherever the walk had to go back up
				RtQuery q;
				std::vector<uint32_t> asked;
				const unsigned long from = steps;
				rdna4_rq_reset(&q, o[0], o[1], o[2], d[0], d[1], d[2], tmin, tmax, head, 2u << kRtForcedShift, ~0u, 0);
				while (rdna4_rq_next(&q) && asked.size() <= count)
					asked.push_back(q.candidate.primitive);
				again += steps - from > used ? steps - from - used : 0;
				std::sort(asked.begin(), asked.end());
				if (asked != meets)
					wrong++, printf("scene %d, %u triangles, ray %d: asked about %zu, not %zu\n", scene, count, i, asked.size(), meets.size());
				if (wrong > 20)
					return 1;
			}
			free(memory);
		}
	// instances of a few triangles each, moved and scaled, some masked: with the tree over them as without it (each walked in turn)
	for (uint32_t count : { 1u, 2u, 8u, 9u, 200u, 3000u }) {
		enum { kParts = 3 };
		void *part[kParts];
		RtNode root[kParts];
		trees.clear();
		for (int p = 0; p < kParts; p++) {
			std::vector<RtTri> tris(3 + 20 * p);
			for (size_t i = 0; i < tris.size(); i++) {
				tris[i].prim = (uint32_t)i, tris[i].geom = 0, tris[i].flags = 0;
				for (int k = 0; k < 9; k++)
					tris[i].v[k] = rnd(-1, 1);
			}
			std::vector<RtNode> two(2 * tris.size() + 1);
			uint32_t used = 0;
			rtBuild(tris.data(), 0, (uint32_t)tris.size(), two.data());
			root[p] = two[0];
			for (RtTri &t : tris)
				for (int k = 0; k < 6; k++)
					t.v[3 + k] -= t.v[k % 3];
			posix_memalign(&part[p], 4096, rtBytes(tris.size(), 0, 1));
			rtPrimitiveTree(two.data(), tris.data(), (uint8_t *)part[p], &used);
			((uint32_t *)part[p])[0] = kRtMagic, ((uint32_t *)part[p])[1] = used;
			trees.push_back({ (uint8_t *)part[p] + kRtHeader, (uint8_t *)part[p] + kRtHeader + used * (size_t)kRtNodeBytes });
		}
		void *memory[2];
		for (int tree = 0; tree < 2; tree++) {
			posix_memalign(&memory[tree], 4096, rtInstanceBytes(count));
			uint32_t *head = (uint32_t *)memory[tree];
			memset(head, 0, rtInstanceBytes(count));
			head[0] = 0x32534152u, head[1] = count;
			std::vector<RtTri> boxes;
			srand48(count);
			for (uint32_t i = 0; i < count; i++) {
				const float size = rnd(0.02f, 0.3f), m[3][4] = { { size, 0, 0, rnd(-3, 3) }, { 0, 0, -size, rnd(-3, 3) }, { 0, size, 0, rnd(-3, 3) } };
				float *rec = (float *)(head + 4 + kRtInstanceWords * i);
				for (int r = 0; r < 3; r++)   // (a turn and a scale: the inverse is the transpose / size^2)
					for (int c = 0; c < 3; c++)
						rec[4 * r + c] = m[c][r] / (size * size), rec[4 * r + 3] -= m[c][r] / (size * size) * m[c][3];
				const uint64_t at = (uint64_t)part[i % kParts];
				memcpy(rec + 12, &at, 8);
				((uint32_t *)rec)[14] = i % 5 ? 1 : 2, ((uint32_t *)rec)[15] = 7 * i;
				float box[6];
				memcpy(box, root[i % kParts].lo, 12), memcpy(box + 3, root[i % kParts].hi, 12);
				boxes.push_back(rtWorldBox(m, box, i));
			}
			if (tree) {
				rtInstanceTree(head, count, boxes);
				trees.push_back({ (uint8_t *)(head + head[2]), (uint8_t *)(head + head[3]) });
				if ((head[3] + count) * 4ull > rtInstanceBytes(count))
					wrong++, printf("%u instances: larger than asked for\n", count);
			}
		}
		for (int i = 0; i < 1500; i++) {
			const float o[3] = { rnd(-4, 4), rnd(-4, 4), rnd(-4, 4) }, d[3] = { rnd(-1, 1), i % 9 ? rnd(-1, 1) : 0, rnd(-1, 1) };
			cases += 2;
			float16 h[2];
			std::vector<uint64_t> asked[2];
			for (int tree = 0; tree < 2; tree++) {
				h[tree] = rdna4_rt_intersect(o[0], o[1], o[2], d[0], d[1], d[2], 0, INFINITY, (guint *)memory[tree], 0, i % 3 ? 1 : 3, 0);
				RtQuery q;
				rdna4_rq_reset(&q, o[0], o[1], o[2], d[0], d[1], d[2], 0, INFINITY, (guint *)memory[tree], 2u << kRtForcedShift, i % 3 ? 1 : 3, 0);
				while (rdna4_rq_next(&q) && asked[tree].size() < 1000000)
					asked[tree].push_back((uint64_t)q.candidate.instance << 32 | q.candidate.user << 8 | q.candidate.primitive);
				std::sort(asked[tree].begin(), asked[tree].end());
			}
			if (word(h[0][0]) != word(h[1][0]) || h[0][1] != h[1][1] || word(h[0][2]) != word(h[1][2]) || word(h[0][7]) != word(h[1][7]) || word(h[0][8]) != word(h[1][8]))
				wrong++, printf("%u instances, ray %d: %g in instance %u, not %g in %u\n", count, i, h[1][1], word(h[1][7]), h[0][1], word(h[0][7]));
			if (asked[0] != asked[1])
				wrong++, printf("%u instances, ray %d: asked about %zu, not %zu\n", count, i, asked[1].size(), asked[0].size());
			if (wrong > 20)
				return 1;
		}
		free(memory[0]), free(memory[1]);
		for (void *p : part)
			free(p);
	}
	// boxes, some without an end or with a NaN, and the world's boxes of instances of them: each in one leaf, and nothing beside the tree
	for (int world = 0; world < 2; world++) {
		std::vector<RtTri> boxes(1000);
		for (uint32_t i = 0; i < boxes.size(); i++) {
			RtTri &t = boxes[i];
			for (int a = 0; a < 3; a++)
				t.v[a] = t.v[6 + a] = rnd(-1, 1), t.v[3 + a] = t.v[a] + 0.1f;
			t.prim = i, t.flags = kRtBox;
			if (i % 4 == 0)
				t.v[0] = t.v[6] = -INFINITY, t.v[4] = INFINITY;
			if (i % 4 == 1 && !world)
				t.v[lrand48() % 9] = NAN;
			rtPlaceable(&t);
			const float m[3][4] = { { 1000, 0, 0, 1 }, { 0, 1000, 0, 2 }, { 0, 0, 1000, 3 } };
			if (world)
				t = rtWorldBox(m, t.v, i);
		}
		std::vector<RtNode> two(2 * boxes.size() + 1);
		rtBuild(boxes.data(), 0, (uint32_t)boxes.size(), two.data(), 0, 0, 1, 1);
		std::vector<bool> seen(boxes.size());
		for (const RtTri &t : boxes)
			seen[t.prim] = true;
		cases++;
		if (std::count(seen.begin(), seen.end(), false) || !(two[0].lo[0] >= -1e37f && two[0].hi[1] <= 1e37f))
			wrong++, printf("%s boxes that are not finite: not all in the tree, or it has no end\n", world ? "the world's" : "own");
	}
	if (!again)   // (scene 2's rays meet everything: more than the stack holds)
		wrong++, printf("no walk went back up: the way through the parents is not tested\n");
	if (onCard && !lost)
		wrong++, printf("the card's stack never lost a node\n");
	printf("test-ray-tree, the way %s: %d of %d cases wrong\n", onCard ? "on the card's stack" : "in registers", wrong, cases);
	return wrong != 0;
}

int main()
{
	const int registers = all();
	onCard = true;
	return all() | registers;
}
