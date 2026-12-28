// Every vertex attribute format: read by a vertex function, by a kernel's [[stage_in]] and as a triangle geometry's vertices, against the CPU.
//   clang -fobjc-arc -framework Metal -framework Foundation test/vertex-format-probe.m -o vertex-format-probe
#import <Metal/Metal.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { N = 4096, STRIDE = 16 };
static NSString *const kSource = @"#include <metal_stdlib>\nusing namespace metal; using namespace raytracing;\n"
"struct F { float4 a [[attribute(3)]]; }; struct H { half4 a [[attribute(3)]]; }; struct I { int4 a [[attribute(3)]]; }; struct U { uint4 a [[attribute(3)]]; };\n"
"#define BOTH(T) vertex float4 v##T(T in [[stage_in]], uint i [[vertex_id]], device float4 *out [[buffer(1)]]) { out[i] = float4(in.a); return float4(0, 0, 0, 1); }\\\n"
"kernel void k##T(T in [[stage_in]], uint i [[thread_position_in_grid]], device float4 *out [[buffer(1)]]) { out[i] = float4(in.a); }\n"
"BOTH(F) BOTH(H) BOTH(I) BOTH(U)\n"
"kernel void rays(primitive_acceleration_structure s [[buffer(0)]], uint i [[thread_position_in_grid]], device float4 *out [[buffer(1)]], constant packed_float3 *at [[buffer(2)]]) {\n"
"  intersector<triangle_data> r; auto h = r.intersect(ray(at[i] + float3(0, 0, 40), float3(0, 0, -1), 0, 1000), s); out[i] = h.type == intersection_type::none ? float4(-1) : float4(h.distance, h.primitive_id, h.triangle_barycentric_coord); }\n";

// groups of formats of one component type: {the format of `first` components, that of one component, the bytes of a component, the type}
static const struct { int first, one, bytes; char type; } kGroups[] = {
	{ 1, 45, 1, 'C' }, { 4, 46, 1, 'c' }, { 7, 47, 1, 'N' }, { 10, 48, 1, 'n' }, { 13, 49, 2, 'S' }, { 16, 50, 2, 's' }, { 19, 51, 2, 'M' }, { 22, 52, 2, 'm' },
	{ 25, 53, 2, 'h' }, { 29, 28, 4, 'f' }, { 33, 32, 4, 'i' }, { 37, 36, 4, 'u' } };

static float small(uint32_t v, int mantissa)   // an unsigned float of 5 bits of exponent
{
	const uint32_t m = v & ((1u << mantissa) - 1), e = v >> mantissa;
	return e == 31 ? (m ? NAN : INFINITY) : e ? ldexpf(1 + ldexpf(m, -mantissa), (int)e - 15) : ldexpf(m, -14 - mantissa);
}

// The element at p in `format`; the class of argument that takes it: 'f', 'i', 'u', or 0 for no such format
static char element(int format, const uint8_t *p, float v[4])
{
	uint32_t w;
	memcpy(&w, p, 4);
	v[0] = v[1] = v[2] = 0, v[3] = 1;
	if (format == 40 || format == 41) {
		for (int c = 0; c < 4; c++) {
			const int bits = c == 3 ? 2 : 10, most = (1 << bits) - 1;
			const int u = w >> 10 * c & most, s = u > most / 2 ? u - most - 1 : u;
			v[c] = format == 41 ? (float)u / most : MAX((float)s / (most / 2), -1.f);
		}
		return 'f';
	}
	if (format == 42) {
		for (int c = 0; c < 4; c++)
			v[c] = p[c == 0 ? 2 : c == 2 ? 0 : c] / 255.f;
		return 'f';
	}
	if (format == 54)
		return v[0] = small(w & 2047, 6), v[1] = small(w >> 11 & 2047, 6), v[2] = small(w >> 22, 5), 'f';
	if (format == 55) {
		for (int c = 0; c < 3; c++)
			v[c] = ldexpf(w >> 9 * c & 511, (int)(w >> 27) - 24);
		return 'f';
	}
	for (size_t g = 0; g < sizeof kGroups / sizeof *kGroups; g++) {
		const int n = format == kGroups[g].one ? 1 : format >= kGroups[g].first && format < kGroups[g].first + 3 ? format - kGroups[g].first + 2 : 0;
		const char t = kGroups[g].type;
		for (int c = 0; c < n; c++) {
			int8_t c8; int16_t s16; uint16_t u16; int32_t i32; uint32_t u32; float f; __fp16 h;
			const uint8_t *q = p + c * kGroups[g].bytes;
			memcpy(&c8, q, 1);
			if (kGroups[g].bytes == 2) memcpy(&s16, q, 2), memcpy(&u16, q, 2), memcpy(&h, q, 2);
			if (kGroups[g].bytes == 4) memcpy(&i32, q, 4), memcpy(&u32, q, 4), memcpy(&f, q, 4);
			v[c] = t == 'C' ? *q : t == 'c' ? c8 : t == 'N' ? *q / 255.f : t == 'n' ? MAX(c8 / 127.f, -1.f) : t == 'S' ? u16 : t == 's' ? s16 :
			       t == 'M' ? u16 / 65535.f : t == 'm' ? MAX(s16 / 32767.f, -1.f) : t == 'h' ? (float)h : t == 'f' ? f : t == 'i' ? (float)i32 : (float)u32;
		}
		if (n)
			return strchr("CSu", t) ? 'u' : strchr("csi", t) ? 'i' : 'f';
	}
	return 0;
}

static BOOL near(float a, float b)
{
	if (isnan(a) && isnan(b))
		return YES;
	return a == b || fabsf(a - b) <= 2e-7f + 2e-7f * fabsf(b);
}

int main(int argc, char **argv) { @autoreleasepool {
	const BOOL verbose = argc > 1;
	id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
	id<MTLCommandQueue> queue = [dev newCommandQueue];
	NSError *error = nil;
	id<MTLLibrary> lib = [dev newLibraryWithSource:kSource options:nil error:&error];
	if (!lib)
		return printf("%s\n", error.localizedDescription.UTF8String), 1;
	id<MTLBuffer> in = [dev newBufferWithLength:N * STRIDE options:0], out = [dev newBufferWithLength:N * 16 options:0], tris = [dev newBufferWithLength:3 * STRIDE options:0];
	srandom(7);
	int cases = 0, wrong = 0;
	for (int format = 1; format <= 55; format++) {
		float v[4];
		const char class = element(format, in.contents, v);
		if (!class)
			continue;
		for (int i = 0; i < N * STRIDE; i++)
			((uint8_t *)in.contents)[i] = random();
		for (int i = 0; i < N && format >= 28 && format < 40; i++)   // (floats that are numbers, integers a float holds)
			for (int c = 0; c < 4; c++) {
				uint32_t *w = (uint32_t *)in.contents + 4 * i + c;
				const float f = (random() % 2000001 - 1000000) / 1024.f;
				format < 32 ? (void)memcpy(w, &f, 4) : (void)(*w = format < 36 ? (int32_t)*w >> 9 : *w >> 9);
			}
		for (NSString *type in class == 'f' ? @[ @"F", @"H" ] : class == 'i' ? @[ @"I" ] : @[ @"U" ])
			for (int kernel = 0; kernel < 2; kernel++) {
				memset(out.contents, 0x55, out.length);
				id<MTLFunction> f = [lib newFunctionWithName:[(kernel ? @"k" : @"v") stringByAppendingString:type]];
				id<MTLCommandBuffer> cb = [queue commandBuffer];
				error = nil;
				if (kernel) {
					MTLComputePipelineDescriptor *d = [MTLComputePipelineDescriptor new];
					d.computeFunction = f, d.stageInputDescriptor = [MTLStageInputOutputDescriptor new];
					d.stageInputDescriptor.attributes[3].format = (MTLAttributeFormat)format, d.stageInputDescriptor.attributes[3].bufferIndex = 0;
					d.stageInputDescriptor.layouts[0].stride = STRIDE, d.stageInputDescriptor.layouts[0].stepFunction = MTLStepFunctionThreadPositionInGridX;
					id<MTLComputePipelineState> p = [dev newComputePipelineStateWithDescriptor:d options:0 reflection:nil error:&error];
					id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
					if (p) {
						[e setComputePipelineState:p], [e setBuffer:in offset:0 atIndex:0], [e setBuffer:out offset:0 atIndex:1];
						[e setStageInRegion:MTLRegionMake1D(0, N)], [e dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
					}
					[e endEncoding];
				} else {
					MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
					d.vertexFunction = f, d.vertexDescriptor = [MTLVertexDescriptor new];
					d.vertexDescriptor.attributes[3].format = (MTLVertexFormat)format, d.vertexDescriptor.attributes[3].bufferIndex = 0;
					d.vertexDescriptor.layouts[0].stride = STRIDE;
					d.colorAttachments[0].pixelFormat = MTLPixelFormatR8Unorm;
					id<MTLRenderPipelineState> p = [dev newRenderPipelineStateWithDescriptor:d error:&error];
					MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR8Unorm width:4 height:4 mipmapped:NO];
					td.usage = MTLTextureUsageRenderTarget, td.storageMode = MTLStorageModePrivate;
					MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
					pass.colorAttachments[0].texture = [dev newTextureWithDescriptor:td], pass.colorAttachments[0].loadAction = MTLLoadActionClear;
					id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:pass];
					if (p) {
						[e setRenderPipelineState:p], [e setVertexBuffer:in offset:0 atIndex:0], [e setVertexBuffer:out offset:0 atIndex:1];
						[e drawPrimitives:MTLPrimitiveTypePoint vertexStart:0 vertexCount:N];
					}
					[e endEncoding];
				}
				[cb commit], [cb waitUntilCompleted];
				int bad = 0;
				for (int i = 0; i < N; i++) {
					element(format, (const uint8_t *)in.contents + i * STRIDE, v);
					const float *got = (const float *)out.contents + 4 * i;
					BOOL same = YES;
					for (int c = 0; c < 4; c++)
						same &= [type isEqual:@"H"] ? (isnan(v[c]) ? isnan(got[c]) : fabsf(got[c] - (float)(__fp16)v[c]) <= 1.1e-3f * fabsf(v[c]) + 1e-7f || got[c] == (float)(__fp16)v[c]) : near(got[c], v[c]);
					if (!same && !bad++ && verbose)
						printf("      %d: %g %g %g %g, not %g %g %g %g\n", i, got[0], got[1], got[2], got[3], v[0], v[1], v[2], v[3]);
				}
				cases++, wrong += bad != 0;
				if (bad || verbose)
					printf("%s format %d as %s in a %s: %d of %d wrong %s\n", bad ? "BAD " : "ok  ", format, type.UTF8String, kernel ? "kernel" : "vertex function", bad, N,
					       error.localizedDescription.UTF8String ?: "");
			}
	}

	// A triangle in every format with coordinates below 1 or of small numbers: a ray down on its middle
	id<MTLComputePipelineState> rays = [dev supportsRaytracing] ? [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"rays"] error:&error] : nil;
	for (int format = 1; rays && format <= 55; format++) {
		float v[3][4], middle[3];
		if (!element(format, in.contents, v[0]))
			continue;
		uint8_t *to = tris.contents;
		float area;
		do {   // three random corners not too near one line
			for (int i = 0; i < 3 * STRIDE; i++)
				to[i] = random();
			for (int k = 0; k < 3; k++) {
				if (format >= 28 && format < 40)
					for (int c = 0; c < 4; c++) {
						const float f = random() % 1000 / 512.f;
						const uint32_t w = random() % 9;
						memcpy(to + k * STRIDE + 4 * c, format < 32 ? (const void *)&f : &w, 4);
					}
				element(format, to + k * STRIDE, v[k]);
			}
			area = (v[1][0] - v[0][0]) * (v[2][1] - v[0][1]) - (v[1][1] - v[0][1]) * (v[2][0] - v[0][0]);
			for (int c = 0; c < 3; c++)
				middle[c] = (v[0][c] + v[1][c] + v[2][c]) / 3, area = isfinite(middle[c]) && fabsf(middle[c]) < 60000 ? area : 0;
			if (format == 28 || format == 32 || format == 36 || (format >= 45 && format <= 53))
				break;   // (one component: a triangle on a line)
		} while (!(fabsf(area) > 0.05f));
		MTLAccelerationStructureTriangleGeometryDescriptor *g = [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
		g.vertexBuffer = tris, g.vertexStride = STRIDE, g.vertexFormat = (MTLAttributeFormat)format, g.triangleCount = 1, g.opaque = YES;
		MTLPrimitiveAccelerationStructureDescriptor *d = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
		d.geometryDescriptors = @[ g ];
		const MTLAccelerationStructureSizes sizes = [dev accelerationStructureSizesWithDescriptor:d];
		id<MTLAccelerationStructure> as = [dev newAccelerationStructureWithSize:MAX(sizes.accelerationStructureSize, 256ul)];
		id<MTLCommandBuffer> cb = [queue commandBuffer];
		id<MTLAccelerationStructureCommandEncoder> a = [cb accelerationStructureCommandEncoder];
		[a buildAccelerationStructure:as descriptor:d scratchBuffer:[dev newBufferWithLength:MAX(sizes.buildScratchBufferSize, 256ul) options:MTLResourceStorageModePrivate] scratchBufferOffset:0];
		[a endEncoding];
		id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
		[e setComputePipelineState:rays], [e setAccelerationStructure:as atBufferIndex:0], [e setBuffer:out offset:0 atIndex:1], [e setBytes:middle length:12 atIndex:2];
		memset(out.contents, 0x55, 16);
		[e dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
		[e endEncoding];
		[cb commit], [cb waitUntilCompleted];
		const float *got = out.contents;
		const BOOL flat = format == 28 || format == 32 || format == 36 || (format >= 45 && format <= 53);   // no hit
		const BOOL integers = element(format, tris.contents, v[0]) != 'f';   // an M5 takes none for a geometry, nor formats 54 and 55
		const BOOL good = flat || integers || format >= 54 ? YES : fabsf(got[0] - 40) < 0.01f && fabsf(got[2] - 1 / 3.f) < 0.01f && fabsf(got[3] - 1 / 3.f) < 0.01f;
		cases++, wrong += !good;
		if (!good || verbose)
			printf("%s format %d as a triangle's corners: %g, %g %g %g %s\n", good ? "ok  " : "BAD ", format, got[0], got[1], got[2], got[3], cb.error.localizedDescription.UTF8String ?: "");
	}
	printf("vertex-format-probe: %d of %d cases wrong on %s\n", wrong, cases, dev.name.UTF8String);
	return wrong != 0;
} }
