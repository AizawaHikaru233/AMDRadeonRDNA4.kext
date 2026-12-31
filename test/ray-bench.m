// How many rays a second a kernel traces: against a hilly grid of triangles and a cloud of small ones, camera rays (alike) and random ones,
// the nearest hit and any hit; then against 10 and 2000 instances of a small mesh, by an intersector and by a query. The build's time, and a
// sum over the hits to compare drivers by. Offscreen.
//   clang -arch x86_64 -arch arm64 -mmacosx-version-min=14.0 -fobjc-arc -w -framework Metal -framework Foundation -framework CoreGraphics test/ray-bench.m -o ray-bench
#import <Metal/Metal.h>
#include <time.h>

static NSString *const kSource = @"#include <metal_stdlib>\n#include <metal_raytracing>\nusing namespace metal; using namespace metal::raytracing;\n"
	"static float rnd(thread uint &s) { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return float(s >> 8) / 16777216.0; }\n"
	"static ray make(uint2 g, uint random) {\n"
	"	uint s = (g.y * 2048 + g.x) * 2654435761u | 1; rnd(s); rnd(s); ray r; r.min_distance = 0; r.max_distance = 100;\n"
	"	if (random) { r.origin = float3(rnd(s), rnd(s), rnd(s)) * 2 - 1; r.direction = normalize(float3(rnd(s), rnd(s), rnd(s)) * 2 - 1 + 1e-4); }\n"
	"	else { r.origin = float3(0, 1.5, -2.5); r.direction = normalize(float3((float2(g) + 0.5) / 1024 - 1, 1) * float3(0.6, -0.6, 1) + float3(0, -0.6, 0)); }\n"
	"	return r; }\n"
	"static void count(device atomic_uint *sums, uint any, intersection_type t, float distance) {\n"
	"	if (t != intersection_type::none) { atomic_fetch_add_explicit(&sums[0], 1, memory_order_relaxed); if (!any) atomic_fetch_add_explicit(&sums[1], uint(distance * 1000), memory_order_relaxed); } }\n"
	"kernel void trace(primitive_acceleration_structure as [[buffer(0)]], constant uint2 &how [[buffer(1)]], device atomic_uint *sums [[buffer(2)]], uint2 g [[thread_position_in_grid]]) {\n"
	"	intersector<triangle_data> i; i.accept_any_intersection(how.y); auto h = i.intersect(make(g, how.x), as); count(sums, how.y, h.type, h.distance); }\n"
	"kernel void instances(instance_acceleration_structure as [[buffer(0)]], constant uint2 &how [[buffer(1)]], device atomic_uint *sums [[buffer(2)]], uint2 g [[thread_position_in_grid]]) {\n"
	"	intersector<triangle_data, instancing> i; i.accept_any_intersection(how.y); auto h = i.intersect(make(g, how.x), as); count(sums, how.y, h.type, h.distance); }\n"
	"kernel void query(instance_acceleration_structure as [[buffer(0)]], constant uint2 &how [[buffer(1)]], device atomic_uint *sums [[buffer(2)]], uint2 g [[thread_position_in_grid]]) {\n"
	"	intersection_params p; p.accept_any_intersection(how.y); intersection_query<triangle_data, instancing> q(make(g, how.x), as, p); while (q.next()) q.commit_triangle_intersection();\n"
	"	count(sums, how.y, q.get_committed_intersection_type(), q.get_committed_distance()); }\n";

static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static id<MTLLibrary> library;

static id<MTLAccelerationStructure> build(const char *what, MTLAccelerationStructureDescriptor *d)
{
	const MTLAccelerationStructureSizes z = [dev accelerationStructureSizesWithDescriptor:d];
	id<MTLAccelerationStructure> as = [dev newAccelerationStructureWithSize:z.accelerationStructureSize];
	id<MTLCommandBuffer> cb = [queue commandBuffer];
	id<MTLAccelerationStructureCommandEncoder> b = [cb accelerationStructureCommandEncoder];
	const uint64_t from = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
	[b buildAccelerationStructure:as descriptor:d scratchBuffer:[dev newBufferWithLength:MAX(z.buildScratchBufferSize, 16) options:MTLResourceStorageModePrivate] scratchBufferOffset:0];
	[b endEncoding];
	[cb commit];
	[cb waitUntilCompleted];
	printf("%s: %.1f MB, built in %.1f ms\n", what, z.accelerationStructureSize / 1e6, (clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - from) / 1e6);
	return as;
}

enum { kTimes = 16 };   // dispatches at a time: one takes 1 to 9 ms, and the command buffer's times are only good to about 1 ms

static void trace(NSString *kernel, id<MTLAccelerationStructure> as, id<MTLAccelerationStructure> part)
{
	NSError *err = nil;
	id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:[library newFunctionWithName:kernel] error:&err];
	if (!ps)
		printf("%s\n", err.localizedDescription.UTF8String), exit(1);
	for (uint32_t how = 0; how < 4; how++) {
		const uint32_t h[2] = { how & 1, how >> 1 };
		id<MTLBuffer> sums = [dev newBufferWithLength:8 options:0];
		double best = 1e9;
		for (int run = 0; run < 6; run++) {
			memset(sums.contents, 0, 8);
			id<MTLCommandBuffer> c = [queue commandBuffer];
			id<MTLComputeCommandEncoder> e = [c computeCommandEncoder];
			[e setComputePipelineState:ps];
			[e setAccelerationStructure:as atBufferIndex:0];
			if (part)
				[e useResource:part usage:MTLResourceUsageRead];
			[e setBytes:h length:8 atIndex:1];
			[e setBuffer:sums offset:0 atIndex:2];
			for (int i = 0; i < kTimes; i++)
				[e dispatchThreads:MTLSizeMake(2048, 2048, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
			[e endEncoding];
			[c commit];
			[c waitUntilCompleted];
			best = MIN(best, c.GPUEndTime - c.GPUStartTime);
		}
		const uint32_t *s = sums.contents;
		printf("  %-9s %s rays, %-7s hit: %6.0f million rays/s, %u hit, sum %u\n", kernel.UTF8String, h[0] ? "random" : "camera", h[1] ? "any" : "nearest", 2048.0 * 2048 * kTimes / best / 1e6, s[0] / kTimes, s[1]);
	}
}

// A square of 2 n^2 triangles over hills, or (scene) as many small ones scattered in a cube, from -1 to 1
static MTLAccelerationStructureDescriptor *mesh(int n, int scene)
{
	const NSUInteger count = 2 * n * n;
	id<MTLBuffer> vb = [dev newBufferWithLength:count * 36 options:0];
	float (*v)[3] = vb.contents, c[3];
	for (int i = 0; i < n * n; i++)
		for (int t = 0; t < 2; t++)
			for (int k = 0; k < 3; k++, v++)
				if (scene) {
					for (int a = 0; a < 3; a++)
						c[a] = k ? c[a] : drand48() * 2 - 1, (*v)[a] = c[a] + (drand48() - 0.5) * 0.04;
				} else {
					const float x = (i % n + (k == 1 || (t && k == 2) ? 1 : 0)) * 2.0f / n - 1, z = (i / n + (t ? k != 0 : k == 2)) * 2.0f / n - 1;
					(*v)[0] = x, (*v)[1] = 0.2f * sinf(9 * x) * cosf(7 * z), (*v)[2] = z;
				}
	MTLAccelerationStructureTriangleGeometryDescriptor *g = [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
	g.vertexBuffer = vb, g.vertexStride = 12, g.triangleCount = count;
	MTLPrimitiveAccelerationStructureDescriptor *d = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
	d.geometryDescriptors = @[ g ];
	return d;
}

int main(void)
{
	@autoreleasepool {
		dev = MTLCreateSystemDefaultDevice();
		queue = [dev newCommandQueue];
		NSError *err = nil;
		if (!(library = [dev newLibraryWithSource:kSource options:nil error:&err]))
			return printf("%s\n", err.localizedDescription.UTF8String), 1;
		srand48(3);
		for (int scene = 0; scene < 2; scene++)
			trace(@"trace", build(scene ? "cloud, 131072 triangles" : "hills, 131072 triangles", mesh(256, scene)), nil);
		id<MTLAccelerationStructure> part = build("a mesh of 2048 triangles", mesh(32, 0));
		for (int count = 10; count <= 2000; count *= 200) {
			id<MTLBuffer> in = [dev newBufferWithLength:count * sizeof(MTLAccelerationStructureInstanceDescriptor) options:0];
			MTLAccelerationStructureInstanceDescriptor *to = in.contents;
			for (int i = 0; i < count; i++) {
				const float size = count > 10 ? 0.06f : 0.3f;
				MTLPackedFloat4x3 m = { 0 };
				m.columns[0].x = m.columns[1].y = m.columns[2].z = size;
				m.columns[3].x = drand48() * 2 - 1, m.columns[3].y = drand48() * 2 - 1, m.columns[3].z = drand48() * 2 - 1;
				to[i].transformationMatrix = m, to[i].mask = 0xff, to[i].accelerationStructureIndex = 0, to[i].options = MTLAccelerationStructureInstanceOptionOpaque;
			}
			MTLInstanceAccelerationStructureDescriptor *d = [MTLInstanceAccelerationStructureDescriptor descriptor];
			d.instanceDescriptorBuffer = in, d.instanceCount = count, d.instancedAccelerationStructures = @[ part ];
			id<MTLAccelerationStructure> as = build(count > 10 ? "2000 instances of it" : "10 instances of it", d);
			trace(@"instances", as, part);
			trace(@"query", as, part);
		}
	}
}
