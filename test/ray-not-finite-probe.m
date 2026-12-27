// Acceleration structures with primitives and instances that are not finite: a NaN is how Vulkan and Direct3D mark one that is not there, and a
// box may be infinite on purpose. Building one must not end the app, the primitives beside them must be met as without them, and a refit too.
// Eight squares in a row are built as triangles or boxes, or one instance each; every third thing is spoilt, and a ray goes at each square.
//   clang -fobjc-arc -framework Foundation -framework Metal test/ray-not-finite-probe.m -o ray-not-finite-probe
//   ray-not-finite-probe [<first case> [<last case>]]
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>

enum { kThings = 48 };   // (more than one leaf's, so that the build has to split)
static NSString *const kSource = @""
"#include <metal_stdlib>\n"
"using namespace metal; using namespace raytracing;\n"
"kernel void tris(primitive_acceleration_structure s [[buffer(0)]], device uint *out [[buffer(1)]], uint i [[thread_position_in_grid]]) {\n"
"	intersector<triangle_data> r; auto h = r.intersect(ray(float3(i * 2 + 0.25, 0.25, -5), float3(0, 0, 1)), s);\n"
"	out[i] = h.type == intersection_type::none ? ~0u : h.primitive_id; }\n"
"kernel void boxes(primitive_acceleration_structure s [[buffer(0)]], device uint *out [[buffer(1)]], uint i [[thread_position_in_grid]]) {\n"
"	intersection_params p; p.assume_geometry_type(geometry_type::bounding_box); p.force_opacity(forced_opacity::non_opaque);\n"
"	intersection_query<> q(ray(float3(i * 2 + 0.25, 0.25, -5), float3(0, 0, 1)), s, p); uint own = ~0u;\n"
"	while (q.next()) if (q.get_candidate_primitive_id() == i) own = i;\n"
"	out[i] = own; }\n"
"kernel void insts(instance_acceleration_structure s [[buffer(0)]], device uint *out [[buffer(1)]], uint i [[thread_position_in_grid]]) {\n"
"	intersector<triangle_data, instancing> r; auto h = r.intersect(ray(float3(i * 2 + 0.25, 0.25, -5), float3(0, 0, 1)), s);\n"
"	out[i] = h.type == intersection_type::none ? ~0u : h.instance_id; }\n";

static id<MTLDevice> gDevice;
static id<MTLCommandQueue> gQueue;

static id<MTLAccelerationStructure> build(MTLAccelerationStructureDescriptor *d, BOOL refit)
{
	const MTLAccelerationStructureSizes size = [gDevice accelerationStructureSizesWithDescriptor:d];
	id<MTLAccelerationStructure> s = [gDevice newAccelerationStructureWithSize:size.accelerationStructureSize];
	id<MTLBuffer> scratch = [gDevice newBufferWithLength:MAX(MAX(size.buildScratchBufferSize, size.refitScratchBufferSize), 16) options:MTLResourceStorageModePrivate];
	for (int k = 0; k <= refit; k++) {
		id<MTLCommandBuffer> c = [gQueue commandBuffer];
		id<MTLAccelerationStructureCommandEncoder> e = [c accelerationStructureCommandEncoder];
		if (k)
			[e refitAccelerationStructure:s descriptor:d destination:nil scratchBuffer:scratch scratchBufferOffset:0];
		else
			[e buildAccelerationStructure:s descriptor:d scratchBuffer:scratch scratchBufferOffset:0];
		[e endEncoding], [c commit], [c waitUntilCompleted];
		if (c.status != MTLCommandBufferStatusCompleted)
			return printf("  %s: %s\n", k ? "refit" : "build", c.error.localizedDescription.UTF8String), nil;
	}
	return s;
}

static int trace(NSString *name, id<MTLAccelerationStructure> s, id<MTLAccelerationStructure> part, BOOL spoilt, BOOL endless)
{
	NSError *why = nil;
	static id<MTLLibrary> library;
	library = library ?: [gDevice newLibraryWithSource:kSource options:nil error:&why];
	id<MTLComputePipelineState> p = [gDevice newComputePipelineStateWithFunction:[library newFunctionWithName:name] error:&why];
	if (!p || !s)
		return printf("  %s\n", why.localizedDescription.UTF8String ?: "no structure"), 1;
	id<MTLBuffer> out = [gDevice newBufferWithLength:4 * kThings options:MTLResourceStorageModeShared];
	id<MTLCommandBuffer> c = [gQueue commandBuffer];
	id<MTLComputeCommandEncoder> e = [c computeCommandEncoder];
	[e setComputePipelineState:p], [e setAccelerationStructure:s atBufferIndex:0], [e setBuffer:out offset:0 atIndex:1];
	if (part)
		[e useResource:part usage:MTLResourceUsageRead];
	[e dispatchThreads:MTLSizeMake(kThings, 1, 1) threadsPerThreadgroup:MTLSizeMake(16, 1, 1)], [e endEncoding], [c commit], [c waitUntilCompleted];
	int bad = c.status != MTLCommandBufferStatusCompleted;
	for (uint32_t i = 0; i < kThings; i++) {
		const uint32_t want = spoilt && i % 3 == 0 && !endless ? ~0u : i, got = ((const uint32_t *)out.contents)[i];
		if (got != want && bad++ < 4)
			printf("  ray %u met %d, not %d\n", i, got, want);
	}
	return bad != 0;
}

int main(int argc, char **argv)
{
	@autoreleasepool {
		gDevice = MTLCreateSystemDefaultDevice(), gQueue = [gDevice newCommandQueue];
		static const char *const names[] = { "triangles, all finite", "triangles with a NaN", "triangles with an infinity", "boxes, all finite", "boxes with a NaN",
			"boxes without an end", "instances, all finite", "instances moved by a NaN", "instances turned by a NaN", "instances moved by an infinity" };
		const int count = sizeof names / sizeof *names, from = argc > 1 ? atoi(argv[1]) : 0, to = argc > 2 ? atoi(argv[2]) : argc > 1 ? from : count - 1;
		int wrong = 0, ran = 0;
		for (int n = from; n <= to && n < count; n++) {
			setvbuf(stdout, NULL, _IONBF, 0);
			const int how = n < 6 ? n % 3 : n - 6;
			const float bad = n == 2 || n == 5 || n == 9 ? INFINITY : NAN;
			int failed;
			if (n < 3) {
				float v[kThings][9];
				for (int i = 0; i < kThings; i++) {
					const float x = 2 * i, t[9] = { x, 0, 0, x + 1, 0, 0, x, 1, 0 };
					memcpy(v[i], t, sizeof t);
					if (how && i % 3 == 0)
						v[i][i % 9] = bad;
				}
				MTLAccelerationStructureTriangleGeometryDescriptor *g = [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
				g.vertexBuffer = [gDevice newBufferWithBytes:v length:sizeof v options:MTLResourceStorageModeShared], g.vertexStride = 12, g.triangleCount = kThings;
				MTLPrimitiveAccelerationStructureDescriptor *d = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
				d.geometryDescriptors = @[ g ], d.usage = MTLAccelerationStructureUsageRefit;
				failed = trace(@"tris", build(d, YES), nil, how, NO);
			} else if (n < 6) {
				float v[kThings][6];
				for (int i = 0; i < kThings; i++) {
					const float x = 2 * i, b[6] = { x, 0, 0, x + 1, 1, 1 };
					memcpy(v[i], b, sizeof b);
					if (how == 1 && i % 3 == 0)
						v[i][i % 6] = NAN;
					if (how == 2 && i % 3 == 0)
						v[i][0] = v[i][1] = -INFINITY, v[i][3] = v[i][5] = INFINITY;
				}
				MTLAccelerationStructureBoundingBoxGeometryDescriptor *g = [MTLAccelerationStructureBoundingBoxGeometryDescriptor descriptor];
				g.boundingBoxBuffer = [gDevice newBufferWithBytes:v length:sizeof v options:MTLResourceStorageModeShared], g.boundingBoxStride = 24, g.boundingBoxCount = kThings;
				MTLPrimitiveAccelerationStructureDescriptor *d = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
				d.geometryDescriptors = @[ g ], d.usage = MTLAccelerationStructureUsageRefit;
				failed = trace(@"boxes", build(d, YES), nil, how, how == 2);
			} else {
				const float t[9] = { 0, 0, 0, 1, 0, 0, 0, 1, 0 };
				MTLAccelerationStructureTriangleGeometryDescriptor *g = [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
				g.vertexBuffer = [gDevice newBufferWithBytes:t length:sizeof t options:MTLResourceStorageModeShared], g.vertexStride = 12, g.triangleCount = 1;
				MTLPrimitiveAccelerationStructureDescriptor *one = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
				one.geometryDescriptors = @[ g ];
				id<MTLAccelerationStructure> part = build(one, NO);
				MTLAccelerationStructureInstanceDescriptor v[kThings] = {};
				for (int i = 0; i < kThings; i++) {
					v[i].mask = 0xff, v[i].options = MTLAccelerationStructureInstanceOptionOpaque;
					for (int k = 0; k < 3; k++)
						v[i].transformationMatrix.columns[k].elements[k] = 1;
					v[i].transformationMatrix.columns[3].elements[0] = 2 * i;
					if (how && i % 3 == 0)
						v[i].transformationMatrix.columns[how == 2 ? i % 3 : 3].elements[i / 3 % 3] = bad;
				}
				MTLInstanceAccelerationStructureDescriptor *d = [MTLInstanceAccelerationStructureDescriptor descriptor];
				d.instanceDescriptorBuffer = [gDevice newBufferWithBytes:v length:sizeof v options:MTLResourceStorageModeShared];
				d.instanceCount = kThings, d.instancedAccelerationStructures = @[ part ];
				failed = trace(@"insts", build(d, NO), part, how, NO);
			}
			ran++, wrong += failed;
			printf("%d %-34s %s\n", n, names[n], failed ? "WRONG" : "ok");
		}
		printf("ray-not-finite-probe: %d of %d cases wrong on %s\n", wrong, ran, gDevice.name.UTF8String);
		return wrong != 0;
	}
}
