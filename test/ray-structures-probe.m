// What shaders ask of an acceleration structure and a ray query besides hits: an instance structure's count and its instances' own
// structures (get_instance_count, get_acceleration_structure), structures that are null, and a query's settings read back
// (get_intersection_params). Each answer against what the structures were made of and the query was given.
//
//   clang -arch x86_64 -mmacosx-version-min=14.0 -fobjc-arc -framework Metal -framework Foundation test/ray-structures-probe.m -o ray-structures-probe
#import <Metal/Metal.h>
#include <simd/simd.h>

static NSString *const kSource = @"#include <metal_stdlib>\n"
"using namespace metal; using namespace raytracing;\n"
"struct Args { instance_acceleration_structure as; };\n"
"static uint through(primitive_acceleration_structure p) {\n"
"  if (is_null_primitive_acceleration_structure(p)) return ~0u;\n"
"  intersector<triangle_data> in; auto r = in.intersect(ray(float3(0.2, 0.2, 0), float3(0, 0, 1)), p);\n"
"  return r.type == intersection_type::none ? 0 : uint(round(r.distance)); }\n"
"kernel void count(instance_acceleration_structure as [[buffer(0)]], device uint *o [[buffer(1)]], constant uint &n [[buffer(2)]], uint i [[thread_position_in_grid]]) {\n"
"  o[i] = as.get_instance_count(); }\n"
"kernel void of(instance_acceleration_structure as [[buffer(0)]], device uint *o [[buffer(1)]], constant uint &n [[buffer(2)]], uint i [[thread_position_in_grid]]) {\n"
"  o[i] = i < as.get_instance_count() ? through(as.get_acceleration_structure<>(i)) : 1000 + i; }\n"
"kernel void args(constant Args &a [[buffer(0)]], device uint *o [[buffer(1)]], constant uint &n [[buffer(2)]], uint i [[thread_position_in_grid]]) {\n"
"  o[i] = i < a.as.get_instance_count() ? through(a.as.get_acceleration_structure<>(i)) : 1000 + i; }\n"
"kernel void query(instance_acceleration_structure as [[buffer(0)]], device uint *o [[buffer(1)]], constant uint &n [[buffer(2)]], uint i [[thread_position_in_grid]]) {\n"
"  if (i >= as.get_instance_count()) { o[i] = 1000 + i; return; }\n"
"  primitive_acceleration_structure p = as.get_acceleration_structure<>(i);\n"
"  intersection_query<triangle_data> q(ray(float3(0.2, 0.2, 0), float3(0, 0, 1)), p); while (q.next()) {}\n"
"  o[i] = q.get_committed_intersection_type() == intersection_type::none ? 0 : uint(round(q.get_committed_distance())); }\n"
"kernel void given(instance_acceleration_structure as [[buffer(0)]], device uint *o [[buffer(1)]], constant uint &n [[buffer(2)]], uint i [[thread_position_in_grid]]) {\n"
"  o[i] = is_null_instance_acceleration_structure(as); }\n"
"kernel void nulls(instance_acceleration_structure as [[buffer(0)]], device uint *o [[buffer(1)]], constant uint &n [[buffer(2)]], uint i [[thread_position_in_grid]]) {\n"
"  instance_acceleration_structure none; primitive_acceleration_structure nothing; ray r(float3(0.2, 0.2, 0), float3(0, 0, 1));\n"
"  if (i == 0) o[i] = is_null_instance_acceleration_structure(none);\n"
"  else if (i == 1) o[i] = is_null_primitive_acceleration_structure(nothing);\n"
"  else if (i == 2) { intersector<instancing> in; o[i] = in.intersect(r, none).type == intersection_type::none; }\n"
"  else if (i == 3) { intersector<> in; o[i] = in.intersect(r, nothing).type == intersection_type::none; }\n"
"  else if (i == 4) { intersection_query<instancing> q(r, none); o[i] = !q.next() && q.get_committed_intersection_type() == intersection_type::none; }\n"
"  else if (i == 5) { intersection_query<> q(r, nothing); o[i] = !q.next() && q.get_committed_intersection_type() == intersection_type::none; }\n"
"  else if (i == 6) { instance_acceleration_structure either = n ? as : none; o[i] = !is_null_instance_acceleration_structure(either); }\n"
"  else if (i == 7) { instance_acceleration_structure either = n ? none : as; o[i] = is_null_instance_acceleration_structure(either); }\n"
"  else o[i] = 1; }\n"
"static intersection_params settings(uint s) {\n"
"  intersection_params p; p.set_triangle_front_facing_winding(s & 1 ? winding::counterclockwise : winding::clockwise);\n"
"  const triangle_cull_mode t[] = {triangle_cull_mode::none, triangle_cull_mode::front, triangle_cull_mode::back}; p.set_triangle_cull_mode(t[(s >> 1) % 3]);\n"
"  const geometry_cull_mode g[] = {geometry_cull_mode::none, geometry_cull_mode::triangle, geometry_cull_mode::bounding_box}; p.set_geometry_cull_mode(g[(s >> 2) % 3]);\n"
"  const opacity_cull_mode c[] = {opacity_cull_mode::none, opacity_cull_mode::opaque, opacity_cull_mode::non_opaque}; p.set_opacity_cull_mode(c[(s >> 3) % 3]);\n"
"  const forced_opacity f[] = {forced_opacity::none, forced_opacity::opaque, forced_opacity::non_opaque}; p.force_opacity(f[(s >> 4) % 3]);\n"
"  const geometry_type a[] = {geometry_type::all, geometry_type::triangle, geometry_type::bounding_box}; p.assume_geometry_type(a[(s >> 5) % 3]);\n"
"  p.assume_identity_transforms(s >> 6 & 1); p.accept_any_intersection(s >> 7 & 1); return p; }\n"
"static uint unlike(intersection_params a, intersection_params b) {\n"
"  return uint(a.get_triangle_front_facing_winding() != b.get_triangle_front_facing_winding()) | uint(a.get_triangle_cull_mode() != b.get_triangle_cull_mode()) << 1 |\n"
"    uint(a.get_geometry_cull_mode() != b.get_geometry_cull_mode()) << 2 | uint(a.get_opacity_cull_mode() != b.get_opacity_cull_mode()) << 3 |\n"
"    uint(a.get_forced_opacity() != b.get_forced_opacity()) << 4 | uint(a.get_geometry_type() != b.get_geometry_type()) << 5 |\n"
"    uint(a.should_assume_identity_transforms() != b.should_assume_identity_transforms()) << 6 | uint(a.should_accept_any_intersection() != b.should_accept_any_intersection()) << 7 |\n"
"    uint(any(uint3(uint(a.get_curve_basis()), uint(a.get_curve_type()), a.get_curve_control_point_count()) != 0)) << 8; }\n"   // (curves': 0, as an M5 says whatever they were)
// n: 0 as made, 1 after its steps, 2 given anew by a reset, 3 without any
"kernel void asked(instance_acceleration_structure as [[buffer(0)]], device uint *o [[buffer(1)]], constant uint &n [[buffer(2)]], uint i [[thread_position_in_grid]]) {\n"
"  ray r(float3(0.2, 0.2, 0), float3(0, 0, 1)); intersection_params p = settings(i);\n"
"  if (n == 3) { intersection_query<instancing, triangle_data> q(r, as); o[i] = unlike(q.get_intersection_params(), intersection_params()); return; }\n"
"  intersection_query<instancing, triangle_data> q(r, as, p);\n"
"  if (n == 1) while (q.next()) {}\n"
"  if (n == 2) { p = settings(i * 7 + 3); q.reset(r, as, p); }\n"
"  o[i] = unlike(q.get_intersection_params(), p); }\n"
"kernel void askedPrimitive(instance_acceleration_structure as [[buffer(0)]], device uint *o [[buffer(1)]], constant uint &n [[buffer(2)]], uint i [[thread_position_in_grid]]) {\n"
"  ray r(float3(0.2, 0.2, 0), float3(0, 0, 1)); intersection_params p = settings(i);\n"
"  intersection_query<> q(r, as.get_acceleration_structure<>(0), p); if (n) while (q.next()) {}\n"
"  p.assume_identity_transforms(false);   // (of instances only)\n"
"  o[i] = unlike(q.get_intersection_params(), p); }\n";

static id<MTLDevice> device;
static id<MTLCommandQueue> queue;
static id<MTLLibrary> library;
static int cases, wrong;

static id<MTLAccelerationStructure> build(MTLAccelerationStructureDescriptor *d)
{
	const MTLAccelerationStructureSizes sizes = [device accelerationStructureSizesWithDescriptor:d];
	id<MTLAccelerationStructure> as = [device newAccelerationStructureWithSize:sizes.accelerationStructureSize];
	id<MTLCommandBuffer> cb = [queue commandBuffer];
	id<MTLAccelerationStructureCommandEncoder> e = [cb accelerationStructureCommandEncoder];
	[e buildAccelerationStructure:as descriptor:d scratchBuffer:[device newBufferWithLength:MAX(sizes.buildScratchBufferSize, 16) options:MTLResourceStorageModePrivate]
	          scratchBufferOffset:0];
	[e endEncoding];
	[cb commit];
	[cb waitUntilCompleted];
	return cb.error ? nil : as;
}

// `threads` of kernel `name` on `as` with the number `n`, each result to be want(i)
static void check(NSString *what, NSString *name, id<MTLAccelerationStructure> as, NSArray *uses, uint32_t n, uint32_t threads, uint32_t (^want)(uint32_t))
{
	cases++;
	NSError *why = nil;
	id<MTLFunction> f = [library newFunctionWithName:name];
	id<MTLComputePipelineState> p = [device newComputePipelineStateWithFunction:f error:&why];
	if (!p) {
		wrong++;
		printf("  %s: %s\n", what.UTF8String, why.localizedDescription.UTF8String);
		return;
	}
	id<MTLBuffer> out = [device newBufferWithLength:4 * threads options:0];
	memset(out.contents, 0xee, out.length);
	id<MTLCommandBuffer> cb = [queue commandBuffer];
	id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
	[e setComputePipelineState:p];
	if ([name isEqualToString:@"args"]) {
		id<MTLArgumentEncoder> a = [f newArgumentEncoderWithBufferIndex:0];
		id<MTLBuffer> b = [device newBufferWithLength:a.encodedLength options:0];
		[a setArgumentBuffer:b offset:0];
		[a setAccelerationStructure:as atIndex:0];
		[e setBuffer:b offset:0 atIndex:0];
		[e useResource:as usage:MTLResourceUsageRead];
	} else {
		[e setAccelerationStructure:as atBufferIndex:0];
	}
	for (id<MTLAccelerationStructure> u in uses)
		[e useResource:u usage:MTLResourceUsageRead];
	[e setBuffer:out offset:0 atIndex:1];
	[e setBytes:&n length:4 atIndex:2];
	[e dispatchThreads:MTLSizeMake(threads, 1, 1) threadsPerThreadgroup:MTLSizeMake(MIN(threads, 32u), 1, 1)];
	[e endEncoding];
	[cb commit];
	[cb waitUntilCompleted];
	const uint32_t *got = out.contents;
	for (uint32_t i = 0; i < threads; i++)
		if (cb.error || got[i] != want(i)) {
			wrong++;
			printf("  %s, %u: %u, not %u%s\n", what.UTF8String, i, got[i], want(i), cb.error ? cb.error.localizedDescription.UTF8String : "");
			return;
		}
}

int main(void)
{
	@autoreleasepool {
		device = MTLCreateSystemDefaultDevice();
		queue = [device newCommandQueue];
		NSError *why = nil;
		MTLCompileOptions *o = [MTLCompileOptions new];
		o.languageVersion = MTLLanguageVersion3_1;
		if (!(library = [device newLibraryWithSource:kSource options:o error:&why]))
			return printf("the shaders do not compile: %s\n", why.localizedDescription.UTF8String), 1;

		// five primitive structures, the k-th a triangle at z = 3 + k
		NSMutableArray<id<MTLAccelerationStructure>> *own = [NSMutableArray array];
		for (int k = 0; k < 5; k++) {
			const float z = 3 + k, v[9] = {0, 0, z, 1, 0, z, 0, 1, z};
			MTLAccelerationStructureTriangleGeometryDescriptor *g = [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
			g.vertexBuffer = [device newBufferWithBytes:v length:sizeof v options:0];
			g.vertexStride = 12, g.triangleCount = 1, g.opaque = YES;
			MTLPrimitiveAccelerationStructureDescriptor *d = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
			d.geometryDescriptors = @[ g ];
			[own addObject:build(d)];
		}
		uint32_t (^at)(uint32_t) = ^(uint32_t i) { return 3 + i * 3 % 5; };

		for (int kind = 0; kind < 3; kind++)   // descriptors with an index, with a user ID, and by the card with a count from a buffer
			for (NSNumber *many in @[ @1, @2, @37, @1000, @0 ]) {
				const uint32_t count = many.unsignedIntValue, stride = kind == 0 ? sizeof(MTLAccelerationStructureInstanceDescriptor)
				                                                    : kind == 1  ? sizeof(MTLAccelerationStructureUserIDInstanceDescriptor)
				                                                                 : sizeof(MTLIndirectAccelerationStructureInstanceDescriptor);
				id<MTLBuffer> in = [device newBufferWithLength:MAX(count, 1u) * stride options:0];
				for (uint32_t i = 0; i < count; i++) {
					uint8_t *b = (uint8_t *)in.contents + i * stride;
					MTLPackedFloat4x3 m = {0};   // moved and scaled, which the instance's own structure knows nothing of
					m.columns[0].x = m.columns[1].y = m.columns[2].z = 1 + i % 4;
					m.columns[3].x = i;
					if (kind == 2) {
						MTLIndirectAccelerationStructureInstanceDescriptor *d = (void *)b;
						d->transformationMatrix = m, d->mask = i % 3 ? 0xff : 0, d->accelerationStructureID = own[i * 3 % 5].gpuResourceID;
						d->options = i % 2 ? MTLAccelerationStructureInstanceOptionOpaque : MTLAccelerationStructureInstanceOptionNonOpaque;
					} else {
						MTLAccelerationStructureInstanceDescriptor *d = (void *)b;
						d->transformationMatrix = m, d->mask = i % 3 ? 0xff : 0, d->accelerationStructureIndex = i * 3 % 5;
						d->options = i % 2 ? MTLAccelerationStructureInstanceOptionOpaque : MTLAccelerationStructureInstanceOptionNonOpaque;
					}
				}
				MTLAccelerationStructureDescriptor *d;
				if (kind == 2) {
					MTLIndirectInstanceAccelerationStructureDescriptor *x = [MTLIndirectInstanceAccelerationStructureDescriptor descriptor];
					x.instanceDescriptorBuffer = in, x.instanceDescriptorStride = stride, x.maxInstanceCount = count + 9;
					x.instanceDescriptorType = MTLAccelerationStructureInstanceDescriptorTypeIndirect;
					x.instanceCountBuffer = [device newBufferWithBytes:&count length:4 options:0];
					d = x;
				} else {
					MTLInstanceAccelerationStructureDescriptor *x = [MTLInstanceAccelerationStructureDescriptor descriptor];
					x.instanceDescriptorBuffer = in, x.instanceDescriptorStride = stride, x.instanceCount = count;
					x.instanceDescriptorType = kind ? MTLAccelerationStructureInstanceDescriptorTypeUserID : MTLAccelerationStructureInstanceDescriptorTypeDefault;
					x.instancedAccelerationStructures = own;
					d = x;
				}
				id<MTLAccelerationStructure> as = build(d);
				NSString *tag = [NSString stringWithFormat:@"%u instances, descriptors of kind %d", count, kind];
				uint32_t (^each)(uint32_t) = ^(uint32_t i) { return i < count ? at(i) : 1000 + i; };
				check([tag stringByAppendingString:@": the count"], @"count", as, own, 0, 64, ^(uint32_t i) { return count; });
				check([tag stringByAppendingString:@": their structures"], @"of", as, own, 0, count + 3, each);
				check([tag stringByAppendingString:@": their structures, by a query"], @"query", as, own, 0, count + 3, each);
				check([tag stringByAppendingString:@": in an argument buffer"], @"args", as, own, 0, count + 3, each);
				if (kind || count != 37)
					continue;
				check(@"a structure is not null", @"given", as, own, 0, 1, ^(uint32_t i) { return 0u; });
				check(@"null structures", @"nulls", as, own, 0, 6, ^(uint32_t i) { return 1u; });
				check(@"null or not, as a buffer says", @"nulls", as, own, 1, 9, ^(uint32_t i) { return 1u; });
				NSArray *when = @[ @"as it was made", @"after its steps", @"after a reset", @"of none" ];
				for (uint32_t n = 0; n < 4; n++)
					check([@"a query's settings " stringByAppendingString:when[n]], @"asked", as, own, n, 256, ^(uint32_t i) { return 0u; });
				for (uint32_t n = 0; n < 2; n++)
					check([@"a primitive structure's query's settings " stringByAppendingString:when[n]], @"askedPrimitive", as, own, n, 256, ^(uint32_t i) { return 0u; });
			}
		printf("ray-structures-probe: %d of %d cases wrong on %s\n", wrong, cases, device.name.UTF8String);
	}
	return wrong != 0;
}
