// Whether a ray misses a triangle it should hit: clouds of large triangles that overlap, rays that start among them (inside many of the
// tree's boxes at once, which then come in no order of their own), and the nearest hit by an intersector and by a query against one the
// shader finds by testing every triangle. A hit further away than that one, or none, is a miss; hits close to an edge are left out.
//
//   clang -arch x86_64 -arch arm64 -mmacosx-version-min=14.0 -fobjc-arc -w -framework Metal -framework Foundation test/ray-missed-probe.m -o ray-missed-probe
#import <Metal/Metal.h>

enum { kRays = 1 << 18, kScenes = 24 };

static NSString *const kSource = @"#include <metal_stdlib>\n#include <metal_raytracing>\nusing namespace metal; using namespace metal::raytracing;\n"
	"static float rnd(thread uint &s) { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return float(s >> 8) / 8388608.0 - 1; }\n"
	"kernel void k(primitive_acceleration_structure as [[buffer(0)]], const device packed_float3 *v [[buffer(1)]], constant uint2 &how [[buffer(2)]],\n"
	"              device atomic_uint *sums [[buffer(3)]], uint g [[thread_position_in_grid]]) {\n"
	"	uint s = (g + how.y * 1000003) * 2654435761u | 1; rnd(s); rnd(s);\n"
	"	ray r; r.origin = float3(rnd(s), rnd(s), rnd(s)); r.direction = normalize(float3(rnd(s), rnd(s), rnd(s)) + 1e-4); r.min_distance = 0; r.max_distance = 1e9;\n"
	"	float best = 1e9;\n"
	"	for (uint i = 0; i < how.x; i++) {\n"
	"		const float3 a = v[3 * i], e1 = v[3 * i + 1] - a, e2 = v[3 * i + 2] - a, p = cross(r.direction, e2), o = r.origin - a, q = cross(o, e1);\n"
	"		const float det = dot(e1, p), u = dot(o, p) / det, w = dot(r.direction, q) / det, t = dot(e2, q) / det;\n"
	"		if (abs(det) > 1e-3 && min(min(u, w), 1 - u - w) > 1e-3 && t > 1e-3) best = min(best, t);\n"
	"	}\n"
	"	intersector<triangle_data> x; const auto h = x.intersect(r, as);\n"
	"	intersection_query<triangle_data> y(r, as); while (y.next()) y.commit_triangle_intersection();\n"
	"	const float far = best * 1.001 + 1e-3;\n"
	"	atomic_fetch_add_explicit(&sums[0], best < 1e9, memory_order_relaxed);\n"
	"	atomic_fetch_add_explicit(&sums[1], best < 1e9 && !(h.type == intersection_type::triangle && h.distance <= far), memory_order_relaxed);\n"
	"	atomic_fetch_add_explicit(&sums[2], best < 1e9 && !(y.get_committed_intersection_type() == intersection_type::triangle && y.get_committed_distance() <= far), memory_order_relaxed);\n"
	"}\n";

int main(void)
{
	@autoreleasepool {
		id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
		id<MTLCommandQueue> queue = [dev newCommandQueue];
		NSError *err = nil;
		id<MTLLibrary> library = [dev newLibraryWithSource:kSource options:nil error:&err];
		id<MTLComputePipelineState> ps = library ? [dev newComputePipelineStateWithFunction:[library newFunctionWithName:@"k"] error:&err] : nil;
		if (!ps)
			return printf("%s\n", err.localizedDescription.UTF8String), 1;
		id<MTLBuffer> sums = [dev newBufferWithLength:12 options:0];
		memset(sums.contents, 0, 12);
		srand48(7);
		for (uint32_t scene = 0; scene < kScenes; scene++) {
			const uint32_t how[2] = { 64u << scene % 4, scene };   // 64 to 512 triangles
			id<MTLBuffer> v = [dev newBufferWithLength:how[0] * 36 options:0];
			for (uint32_t i = 0; i < how[0] * 9; i++)
				((float *)v.contents)[i] = 2 * drand48() - 1;
			MTLAccelerationStructureTriangleGeometryDescriptor *t = [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
			t.vertexBuffer = v;
			t.vertexStride = 12;
			t.triangleCount = how[0];
			MTLPrimitiveAccelerationStructureDescriptor *d = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
			d.geometryDescriptors = @[ t ];
			const MTLAccelerationStructureSizes z = [dev accelerationStructureSizesWithDescriptor:d];
			id<MTLAccelerationStructure> as = [dev newAccelerationStructureWithSize:z.accelerationStructureSize];
			id<MTLCommandBuffer> c = [queue commandBuffer];
			id<MTLAccelerationStructureCommandEncoder> b = [c accelerationStructureCommandEncoder];
			[b buildAccelerationStructure:as descriptor:d scratchBuffer:[dev newBufferWithLength:z.buildScratchBufferSize + 16 options:MTLResourceStorageModePrivate] scratchBufferOffset:0];
			[b endEncoding];
			id<MTLComputeCommandEncoder> e = [c computeCommandEncoder];
			[e setComputePipelineState:ps];
			[e setAccelerationStructure:as atBufferIndex:0];
			[e setBuffer:v offset:0 atIndex:1];
			[e setBytes:how length:8 atIndex:2];
			[e setBuffer:sums offset:0 atIndex:3];
			[e dispatchThreads:MTLSizeMake(kRays, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
			[e endEncoding];
			[c commit];
			[c waitUntilCompleted];
			if (c.error)
				return printf("scene %u: %s\n", scene, c.error.localizedDescription.UTF8String), 1;
		}
		const uint32_t *s = sums.contents;
		printf("%s: %u rays hit something; missed by an intersector: %u, by a query: %u: %s\n", dev.name.UTF8String, s[0], s[1], s[2], s[1] || s[2] || !s[0] ? "WRONG" : "ok");
		return s[1] || s[2] || !s[0];
	}
}
