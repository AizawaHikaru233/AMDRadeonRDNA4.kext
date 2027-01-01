// ray-stack-probe: intersections from kernels with threadgroup memory of their own, in groups of 1 to 1024 threads. On our driver the way through
// the tree is on the card's traversal stack, in the same memory: every ray has to meet what it meets in a kernel with two queries under way (which
// keep it in registers), and the kernel's memory must be as it left it. Then the same rays from a fragment shader, whose waves have such memory beside
// their varyings: those must be right too, and so must what the pixels that only help their neighbours met (the derivatives).
//   clang -fobjc-arc test/ray-stack-probe.m -framework Foundation -framework Metal -o ray-stack-probe && ./ray-stack-probe
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

static NSString *const kSource = @"#include <metal_stdlib>\n#include <metal_raytracing>\nusing namespace metal; using namespace metal::raytracing;\n"
	"struct R { packed_float3 o; float a; packed_float3 d; float b; }; struct H { float t; uint prim, inst, bad; };\n"
	"ray of(device const R &r) { return ray(float3(r.o), float3(r.d), r.a, r.b); }\n"
	"H walk(instance_acceleration_structure as, ray r) { intersection_params p; intersection_query<triangle_data, instancing> q(r, as, p);\n"
	"	while (q.next()) q.commit_triangle_intersection();\n"
	"	return q.get_committed_intersection_type() == intersection_type::none ? H{-1, 0, 0, 0} : H{q.get_committed_distance(), q.get_committed_primitive_id(), q.get_committed_instance_id(), 0}; }\n"
	"kernel void two(instance_acceleration_structure as [[buffer(0)]], device const R *r [[buffer(1)]], device H *h [[buffer(2)]], uint i [[thread_position_in_grid]]) {\n"
	"	intersection_params p; intersection_query<triangle_data, instancing> q(of(r[i]), as, p), s(of(r[i]), as, p); bool a = true, b = true;\n"
	"	while (a || b) { if (a && (a = q.next())) q.commit_triangle_intersection(); if (b && (b = s.next())) s.commit_triangle_intersection(); }\n"
	"	h[i] = q.get_committed_intersection_type() == intersection_type::none ? H{-1, 0, 0, 0} : H{q.get_committed_distance(), q.get_committed_primitive_id(), q.get_committed_instance_id(), 0};\n"
	"	h[i].bad = s.get_committed_distance() != q.get_committed_distance(); }\n"
	"kernel void plain(instance_acceleration_structure as [[buffer(0)]], device const R *r [[buffer(1)]], device H *h [[buffer(2)]], uint i [[thread_position_in_grid]]) { h[i] = walk(as, of(r[i])); }\n"
	"kernel void once(instance_acceleration_structure as [[buffer(0)]], device const R *r [[buffer(1)]], device H *h [[buffer(2)]], uint i [[thread_position_in_grid]]) {\n"
	"	intersector<triangle_data, instancing> x; auto f = x.intersect(of(r[i]), as); h[i] = f.type == intersection_type::none ? H{-1, 0, 0, 0} : H{f.distance, f.primitive_id, f.instance_id, 0}; }\n"
	"kernel void shared(instance_acceleration_structure as [[buffer(0)]], device const R *r [[buffer(1)]], device H *h [[buffer(2)]], threadgroup uint *bound [[threadgroup(0)]],\n"
	"	uint i [[thread_position_in_grid]], uint l [[thread_index_in_threadgroup]], uint n [[threads_per_threadgroup]]) {\n"
	"	threadgroup uint own[1024]; own[l] = i * 7 + 1; bound[l] = ~i; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
	"	H x = walk(as, of(r[i])); threadgroup_barrier(mem_flags::mem_threadgroup); const uint o = (l + 1) % n, j = i - l + o;\n"
	"	x.bad = own[o] != j * 7 + 1 || bound[o] != ~j; H y = walk(as, of(r[i])); x.bad |= y.t != x.t || y.prim != x.prim; h[i] = x; }\n"
	"struct V { float4 p [[position]]; float4 a, b; float2 c [[center_no_perspective]]; };\n"
	"vertex V grid(uint v [[vertex_id]]) { uint q = v / 6, c = v % 6; float2 at = float2(q % 43 + (c == 1 || c == 2 || c == 4), q / 43 + (c == 2 || c >= 4)) / float2(43, 27);\n"
	"	return { float4(at * float2(2, -2) + float2(-1, 1), 0, 1), float4(at, 1 - at), float4(at.yx * 3, 5, 7), at }; }\n"
	"fragment void pixel(V v [[stage_in]], instance_acceleration_structure as [[buffer(0)]], device const R *r [[buffer(1)]], device H *h [[buffer(2)]], device float2 *slope [[buffer(3)]]) {\n"
	"	uint2 g = uint2(v.p.xy); uint i = g.y * 320 + g.x; H x = walk(as, of(r[i])); float2 at = v.p.xy / float2(320, 200);\n"
	"	x.bad = any(abs(v.a - float4(at, 1 - at)) > 1e-4) || any(abs(v.b - float4(at.yx * 3, 5, 7)) > 3e-4) || any(abs(v.c - at) > 1e-4); slope[i] = float2(dfdx(x.t), dfdy(x.t)); h[i] = x; }\n";

typedef struct { float o[3], a, d[3], b; } R;
typedef struct { float t; uint32_t prim, inst, bad; } H;
static float rnd(float lo, float hi) { return lo + (hi - lo) * (float)drand48(); }

int main(void) { @autoreleasepool {
	id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
	id<MTLCommandQueue> queue = [dev newCommandQueue];
	NSError *e = nil;
	id<MTLLibrary> lib = [dev newLibraryWithSource:kSource options:nil error:&e];
	if (!lib) return printf("%s\n", e.localizedDescription.UTF8String), 2;
	enum { kTriangles = 3000, kInstances = 400, kRays = 64000 };
	srand48(5);
	id<MTLBuffer> tris = [dev newBufferWithLength:kTriangles * 36 options:0], rays = [dev newBufferWithLength:kRays * sizeof(R) options:0], insts = [dev newBufferWithLength:kInstances * sizeof(MTLAccelerationStructureInstanceDescriptor) options:0];
	float *v = tris.contents;
	for (int i = 0; i < kTriangles; i++) {
		const float c[3] = { rnd(-1, 1), rnd(-1, 1), rnd(-1, 1) };
		for (int k = 0; k < 9; k++) v[9 * i + k] = c[k % 3] + rnd(-.2, .2);
	}
	MTLAccelerationStructureInstanceDescriptor *in = insts.contents;
	memset(in, 0, insts.length);
	for (int i = 0; i < kInstances; i++) {
		for (int c = 0; c < 3; c++) in[i].transformationMatrix.columns[c].elements[c] = .4;
		for (int r = 0; r < 3; r++) in[i].transformationMatrix.columns[3].elements[r] = rnd(-3, 3);
		in[i].mask = ~0u;
	}
	R *r = rays.contents;
	for (int i = 0; i < kRays; i++) r[i] = (R){ { rnd(-4, 4), rnd(-4, 4), rnd(-4, 4) }, 0, { rnd(-1, 1), rnd(-1, 1), rnd(-1, 1) }, i % 3 ? INFINITY : 2 };
	MTLAccelerationStructureTriangleGeometryDescriptor *g = [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
	g.vertexBuffer = tris, g.vertexStride = 12, g.triangleCount = kTriangles;
	MTLPrimitiveAccelerationStructureDescriptor *pd = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
	pd.geometryDescriptors = @[ g ];
	MTLInstanceAccelerationStructureDescriptor *idesc = [MTLInstanceAccelerationStructureDescriptor descriptor];
	id<MTLAccelerationStructure> as[2];
	for (int k = 0; k < 2; k++) {
		if (k) idesc.instancedAccelerationStructures = @[ as[0] ], idesc.instanceCount = kInstances, idesc.instanceDescriptorBuffer = insts;
		MTLAccelerationStructureDescriptor *d = k ? idesc : pd;
		const MTLAccelerationStructureSizes s = [dev accelerationStructureSizesWithDescriptor:d];
		as[k] = [dev newAccelerationStructureWithSize:s.accelerationStructureSize];
		id<MTLCommandBuffer> cb = [queue commandBuffer];
		id<MTLAccelerationStructureCommandEncoder> enc = [cb accelerationStructureCommandEncoder];
		[enc buildAccelerationStructure:as[k] descriptor:d scratchBuffer:[dev newBufferWithLength:MAX(s.buildScratchBufferSize, 16) options:0] scratchBufferOffset:0];
		[enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
	}
	const id<MTLAccelerationStructure> low = as[0], top = as[1];
	H *(^run)(NSString *, NSUInteger, NSUInteger) = ^H *(NSString *name, NSUInteger group, NSUInteger memory) {
		NSError *why = nil;
		id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:name] error:&why];
		id<MTLBuffer> out = [dev newBufferWithLength:kRays * sizeof(H) options:0];
		memset(out.contents, 0xff, out.length);
		id<MTLCommandBuffer> cb = [queue commandBuffer];
		id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
		[enc setComputePipelineState:p]; [enc setAccelerationStructure:top atBufferIndex:0]; [enc useResource:low usage:MTLResourceUsageRead];
		[enc setBuffer:rays offset:0 atIndex:1]; [enc setBuffer:out offset:0 atIndex:2];
		if (memory) [enc setThreadgroupMemoryLength:memory atIndex:0];
		[enc dispatchThreads:MTLSizeMake(kRays, 1, 1) threadsPerThreadgroup:MTLSizeMake(MIN(group, p.maxTotalThreadsPerThreadgroup), 1, 1)];
		[enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
		if (cb.error || why) printf("%s: %s\n", name.UTF8String, (cb.error ?: why).localizedDescription.UTF8String);
		H *h = malloc(out.length);
		return memcpy(h, out.contents, out.length);
	};
	const H *want = run(@"two", 64, 0);
	int hits = 0, wrong = 0;
	for (int i = 0; i < kRays; i++) hits += want[i].t > 0, wrong += want[i].bad != 0;
	printf("%d of %d rays meet something\n", hits, kRays);
	if (wrong || hits < 1000) return printf("two queries do not agree: %d\n", wrong), 1;
	for (NSString *name in @[ @"plain", @"once", @"shared" ])
		for (NSNumber *n in @[ @1, @7, @32, @33, @64, @500, @512, @513, @1000, @1024 ]) {
			// partial groups at the grid's end are left out of `shared` (its neighbour is not there): sizes that divide the grid only
			const NSUInteger size = n.unsignedIntegerValue, most = dev.maxThreadgroupMemoryLength;
			const bool own = [name isEqual:@"shared"];
			if (own && kRays % size) continue;
			for (int big = 0; big < (own ? 2 : 1); big++) {
				H *h = run(name, size, own ? (big ? most - 4096 : MAX(size * 4 + 15 & ~15, 16)) : 0);
				int off = 0, bad = 0;
				for (int i = 0; i < kRays; i++) off += h[i].t != want[i].t || (h[i].t > 0 && (h[i].prim != want[i].prim || h[i].inst != want[i].inst)), bad += h[i].bad != 0;
				wrong += off || bad;
				if (off || bad) printf("%s, groups of %lu%s: %d rays off, %d memories changed\n", name.UTF8String, size, big ? ", all the memory there is" : "", off, bad);
				free(h);
			}
		}
	{
		MTLRenderPipelineDescriptor *pd = [MTLRenderPipelineDescriptor new];
		pd.vertexFunction = [lib newFunctionWithName:@"grid"], pd.fragmentFunction = [lib newFunctionWithName:@"pixel"];
		id<MTLRenderPipelineState> p = [dev newRenderPipelineStateWithDescriptor:pd error:&e];
		id<MTLBuffer> out = [dev newBufferWithLength:kRays * sizeof(H) options:0], slopes = [dev newBufferWithLength:kRays * 8 options:0];
		MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
		rp.renderTargetWidth = 320, rp.renderTargetHeight = 200, rp.defaultRasterSampleCount = 1;
		id<MTLCommandBuffer> cb = [queue commandBuffer];
		id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
		[enc setRenderPipelineState:p]; [enc setFragmentAccelerationStructure:top atBufferIndex:0]; [enc useResource:low usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
		[enc setFragmentBuffer:rays offset:0 atIndex:1]; [enc setFragmentBuffer:out offset:0 atIndex:2]; [enc setFragmentBuffer:slopes offset:0 atIndex:3];
		[enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:43 * 27 * 6];
		[enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
		if (cb.error || !p) printf("pixel: %s\n", (cb.error ?: e).localizedDescription.UTF8String);
		const H *h = out.contents;
		const float (*slope)[2] = slopes.contents;
		int off = 0, bad = 0, steep = 0;
		for (int i = 0; i < kRays; i++) {
			off += h[i].t != want[i].t || (h[i].t > 0 && (h[i].prim != want[i].prim || h[i].inst != want[i].inst)), bad += h[i].bad != 0;
			const int x = i % 320 & ~1, y = i / 320 & ~1;
			steep += slope[i][0] != want[i / 320 * 320 + x + 1].t - want[i / 320 * 320 + x].t || slope[i][1] != want[(y + 1) * 320 + i % 320].t - want[y * 320 + i % 320].t;
		}
		wrong += off || bad || steep;
		if (off || bad || steep) printf("pixels: %d rays off, %d varyings, %d derivatives\n", off, bad, steep);
	}
	printf("ray-stack-probe: %d wrong\n", wrong);
	return wrong != 0;
} }
