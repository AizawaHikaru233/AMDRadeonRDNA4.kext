// Products of simdgroup matrices (src/gpubundle/helpers/air2amdgpu/air2amdgpu.cpp matrixUnitsLoop): shapes of 1 to 4 by 1 to 3 tiles, 1 to 4 deep, from
// device and from threadgroup memory, plain and transposed, once and in a loop, half and bfloat, each against the product computed here (small
// integers over 8: exact). clang -fobjc-arc test/matrix-units-probe.m -framework Metal -framework Foundation -framework CoreGraphics
//   matrix-units-probe [part 0-3]     a quarter of the cases, all without; --source prints the shaders and ends
#import <Metal/Metal.h>

static const char kSource[] =
	"#include <metal_stdlib>\n"
	"using namespace metal;\n"
	"template <typename T> using mat = simdgroup_matrix<T, 8, 8>;\n"
	"enum { Load, Elements, Between };\n"
	// each SIMD group its own product: out = c + a * b, a 8R x 8D turns, b 8D turns x 8C, both by rows, or by columns where transposed
	"template <typename T, int R, int C, int D, bool TA, bool TB, bool Group, bool Loop, int How>\n"
	"kernel void product(device const T *a [[buffer(0)]], device const T *b [[buffer(1)]], device const float *c [[buffer(2)]], device float *out [[buffer(3)]],\n"
	"                    constant uint &count [[buffer(4)]], threadgroup T *sa [[threadgroup(0)]], threadgroup T *sb [[threadgroup(1)]],\n"
	"                    uint group [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {\n"
	"	const uint turns = Loop ? count : 1, deep = 8 * D * turns, me = group * 2 + sg;\n"
	"	a += me * 8 * R * deep, b += me * 8 * C * deep, c += me * 64 * R * C, out += me * 64 * R * C;\n"
	"	sa += sg * 64 * R * D, sb += sg * 64 * C * D;\n"
	"	simdgroup_float8x8 d[R * C];\n"
	"	for (int i = 0; i < R * C; i++) simdgroup_load(d[i], c + (i / C) * 64 * C + (i % C) * 8, 8 * C);\n"
	"	for (uint turn = 0; turn < turns; turn++) {\n"
	"		device const T *pa = a + (TA ? turn * 64 * R * D : turn * 8 * D), *pb = b + (TB ? turn * 8 * D : turn * 64 * C * D);\n"
	"		const uint la = TA ? 8 * R : deep, lb = TB ? deep : 8 * C;\n"
	"		mat<T> ma[R * D], mb[C * D];\n"
	"		mat<float> fa[R * D], fb[C * D];\n"
	"		if (Group) {\n"
	"			threadgroup_barrier(mem_flags::mem_threadgroup);\n"
	"			for (int i = lane; i < 64 * R * D; i += 32) sa[i] = TA ? pa[(i / (8 * R)) * la + i % (8 * R)] : pa[(i / (8 * D)) * la + i % (8 * D)];\n"
	"			for (int i = lane; i < 64 * C * D; i += 32) sb[i] = TB ? pb[(i / (8 * D)) * lb + i % (8 * D)] : pb[(i / (8 * C)) * lb + i % (8 * C)];\n"
	"			threadgroup_barrier(mem_flags::mem_threadgroup);\n"
	"		}\n"
	"		const uint ga = TA ? 8 * R : 8 * D, gb = TB ? 8 * D : 8 * C;\n"
	"#pragma unroll\n"
	"		for (int k = 0; k < D; k++) {\n"
	"			simdgroup_barrier(mem_flags::mem_none);\n"
	"#pragma unroll\n"
	"			for (int r = 0; r < R; r++) {\n"
	"				const uint row = 8 * r, column = 8 * k;\n"
	"				if (How == Elements) {\n"   // as MLX's BaseMMAFrag does
	"					const ushort q = lane / 4, y = (q & 4) + (lane / 2) % 4, x = (q & 2) * 2 + (lane % 2) * 2;\n"
	"					thread vec<float, 2> &e = reinterpret_cast<thread vec<float, 2> &>(fa[r * D + k].thread_elements());\n"
	"					for (int i = 0; i < 2; i++) { const uint at = TA ? (column + x + i) * ga + row + y : (row + y) * ga + column + x + i; e[i] = float(sa[at]); }\n"
	"				} else if (Group) simdgroup_load(ma[r * D + k], sa + (TA ? column * ga + row : row * ga + column), ga, 0, TA);\n"
	"				else simdgroup_load(ma[r * D + k], pa + (TA ? column * la + row : row * la + column), la, 0, TA);\n"
	"				if (How == Between) {\n"   // what comes after must not be seen before, nor the other way round
	"					simdgroup_barrier(mem_flags::mem_threadgroup);\n"
	"					for (int i = lane; i < 64 * R * D; i += 32) sa[i] = -sa[i];\n"
	"					simdgroup_barrier(mem_flags::mem_threadgroup);\n"
	"				}\n"
	"			}\n"
	"			simdgroup_barrier(mem_flags::mem_none);\n"
	"#pragma unroll\n"
	"			for (int q = 0; q < C; q++) {\n"
	"				const uint row = 8 * k, column = 8 * q;\n"
	"				if (How == Elements) {\n"
	"					const ushort f = lane / 4, y = (f & 4) + (lane / 2) % 4, x = (f & 2) * 2 + (lane % 2) * 2;\n"
	"					thread vec<float, 2> &e = reinterpret_cast<thread vec<float, 2> &>(fb[q * D + k].thread_elements());\n"
	"					for (int i = 0; i < 2; i++) { const uint at = TB ? (column + x + i) * gb + row + y : (row + y) * gb + column + x + i; e[i] = float(sb[at]); }\n"
	"				} else if (Group) simdgroup_load(mb[q * D + k], sb + (TB ? column * gb + row : row * gb + column), gb, 0, TB);\n"
	"				else simdgroup_load(mb[q * D + k], pb + (TB ? column * lb + row : row * lb + column), lb, 0, TB);\n"
	"			}\n"
	"			simdgroup_barrier(mem_flags::mem_none);\n"
	"#pragma unroll\n"
	"			for (int i = 0; i < R * C; i++) {\n"
	"				if (How == Elements) simdgroup_multiply_accumulate(d[i], fa[i / C * D + k], fb[i % C * D + k], d[i]);\n"
	"				else simdgroup_multiply_accumulate(d[i], ma[i / C * D + k], mb[i % C * D + k], d[i]);\n"
	"			}\n"
	"		}\n"
	"	}\n"
	"	for (int i = 0; i < R * C; i++) simdgroup_store(d[i], out + (i / C) * 64 * C + (i % C) * 8, 8 * C);\n"
	"}\n";

struct Case { int r, c, d, ta, tb, group, loop, how, bf; };
enum { kLoad, kElements, kBetween, kTurns = 3, kGroups = 2 };
static NSString *nameOf(struct Case k) { return [NSString stringWithFormat:@"p%d%d%d_%d%d_%d%d%d%d", k.r, k.c, k.d, k.ta, k.tb, k.group, k.loop, k.how, k.bf]; }

int main(int argc, char **argv)
{
	@autoreleasepool {
		static struct Case cases[256];
		int n = 0;
		static const int shapes[][3] = { { 2, 2, 2 }, { 1, 1, 1 }, { 1, 1, 2 }, { 4, 2, 4 }, { 3, 1, 2 }, { 2, 3, 3 }, { 1, 2, 1 } };
		for (int s = 0; s < 7; s++)
			for (int v = 0; v < 16; v++)
				cases[n++] = (struct Case) { shapes[s][0], shapes[s][1], shapes[s][2], v & 1, v >> 1 & 1, v >> 2 & 1, v >> 3 & 1, kLoad, 0 };
		for (int s = 0; s < 7; s++)
			for (int v = 0; v < 2; v++) {
				cases[n++] = (struct Case) { shapes[s][0], shapes[s][1], shapes[s][2], 0, 1, v, 1, kLoad, 1 };
				cases[n++] = (struct Case) { shapes[s][0], shapes[s][1], shapes[s][2], 0, v, 1, 1, kElements, !v };
			}
		cases[n++] = (struct Case) { 2, 2, 2, 0, 0, 1, 1, kBetween, 0 };
		cases[n++] = (struct Case) { 1, 1, 2, 1, 1, 1, 0, kBetween, 0 };
		NSMutableString *source = [NSMutableString stringWithUTF8String:kSource];
		for (int i = 0; i < n; i++) {
			struct Case k = cases[i];
			const char *t = k.bf ? "bfloat" : "half", *how[] = { "Load", "Elements", "Between" };
			NSString *f = [NSString stringWithFormat:@"product<%s, %d, %d, %d, %d, %d, %d, %d, %s>", t, k.r, k.c, k.d, k.ta, k.tb, k.group, k.loop, how[k.how]];
			[source appendFormat:@"template [[host_name(\"%@\")]] kernel decltype(%@) %@;\n", nameOf(k), f, f];
		}
		if (argc > 1 && !strcmp(argv[1], "--source"))
			return puts(source.UTF8String), 0;
		const int part = argc > 1 ? atoi(argv[1]) : -1;
		id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
		NSError *why = nil;
		id<MTLLibrary> lib = [dev newLibraryWithSource:source options:nil error:&why];
		if (!lib)
			return NSLog(@"%@", why), 2;
		id<MTLCommandQueue> queue = [dev newCommandQueue];
		int ran = 0, wrong = 0;
		for (int i = 0; i < n; i++) @autoreleasepool {
			if (part >= 0 && i % 4 != part)
				continue;
			struct Case k = cases[i];
			id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:nameOf(k)] error:&why];
			if (!p) {
				wrong++, printf("%s: %s\n", nameOf(k).UTF8String, why.localizedDescription.UTF8String);
				continue;
			}
			const int sgs = 2 * kGroups, deep = 8 * k.d * (k.loop ? kTurns : 1), rows = 8 * k.r, cols = 8 * k.c;
			id<MTLBuffer> a = [dev newBufferWithLength:2 * sgs * rows * deep options:0], b = [dev newBufferWithLength:2 * sgs * cols * deep options:0];
			id<MTLBuffer> c = [dev newBufferWithLength:4 * sgs * rows * cols options:0], out = [dev newBufferWithLength:4 * sgs * rows * cols options:0];
			uint32_t seed = 12345 + i, turns = kTurns;
			uint32_t *const s = &seed;
			int (^any)(int) = ^(int m) { *s = *s * 1103515245 + 12345; return (int)(*s >> 16) % (2 * m + 1) - m; };
			float *va = calloc(sgs * rows * deep, 4), *vb = calloc(sgs * cols * deep, 4);
			void (^put)(id<MTLBuffer>, int, float) = ^(id<MTLBuffer> to, int at, float v) {
				union { float f; uint32_t u; } x = { v };
				if (k.bf) ((uint16_t *)to.contents)[at] = x.u >> 16; else ((__fp16 *)to.contents)[at] = v;
			};
			for (int e = 0; e < sgs * rows * deep; e++) put(a, e, va[e] = any(15) / 8.0f);
			for (int e = 0; e < sgs * cols * deep; e++) put(b, e, vb[e] = any(15) / 8.0f);
			for (int e = 0; e < sgs * rows * cols; e++) ((float *)c.contents)[e] = any(100);
			id<MTLCommandBuffer> cb = [queue commandBuffer];
			id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
			[e setComputePipelineState:p];
			[e setBuffer:a offset:0 atIndex:0], [e setBuffer:b offset:0 atIndex:1], [e setBuffer:c offset:0 atIndex:2], [e setBuffer:out offset:0 atIndex:3];
			[e setBytes:&turns length:4 atIndex:4];
			[e setThreadgroupMemoryLength:2 * 2 * 64 * k.r * k.d atIndex:0], [e setThreadgroupMemoryLength:2 * 2 * 64 * k.c * k.d atIndex:1];
			[e dispatchThreadgroups:MTLSizeMake(kGroups, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
			[e endEncoding], [cb commit], [cb waitUntilCompleted], ran++;
			int bad = cb.status != MTLCommandBufferStatusCompleted;
			for (int g = 0; g < sgs && !bad; g++)
				for (int y = 0; y < rows && !bad; y++)
					for (int x = 0; x < cols && !bad; x++) {
						float want = ((float *)c.contents)[(g * rows + y) * cols + x];
						for (int d = 0; d < deep; d++) {
							// (kBetween: every load after the first finds all of `a` negated once more; the threadgroup's copy is new each turn)
							const int turned = k.how == kBetween ? d % (8 * k.d) / 8 * k.r + y / 8 : 0;
							const float l = va[g * rows * deep + (k.ta ? d * rows + y : y * deep + d)], r = vb[g * cols * deep + (k.tb ? x * deep + d : d * cols + x)];
							want += turned & 1 ? -l * r : l * r;
						}
						const float got = ((float *)out.contents)[(g * rows + y) * cols + x];
						if (got != want)
							bad = 1, printf("%s: SIMD group %d, row %d, column %d: %g, not %g\n", nameOf(k).UTF8String, g, y, x, got, want);
					}
			wrong += bad;
			free(va), free(vb);
		}
		printf("matrix-units-probe: %d kernels, %d wrong\n", ran, wrong);
		return wrong != 0;
	}
}
