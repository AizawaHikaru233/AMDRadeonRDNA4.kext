// A kernel with more values alive than 96 registers hold, in groups of 64 to 1024 threads: every size gives the same sums (offscreen).
// The driver compiles such a kernel for groups of 512, and once more for larger ones.
//   clang -arch x86_64 -arch arm64 -mmacosx-version-min=14.0 -fobjc-arc -w -framework Metal -framework Foundation test/large-groups-probe.m -o large-groups-probe
#import <Metal/Metal.h>

int main(void)
{
	@autoreleasepool {
		id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
		id<MTLCommandQueue> queue = [dev newCommandQueue];
		NSMutableString *src = [NSMutableString stringWithString:@"#include <metal_stdlib>\nusing namespace metal;\n"
			"kernel void many(device uint *out [[buffer(0)]], device const uint *in [[buffer(1)]], threadgroup uint *shared [[threadgroup(0)]],\n"
			"	uint i [[thread_position_in_grid]], uint l [[thread_index_in_threadgroup]], uint n [[threads_per_threadgroup]]) {\n"
			"	shared[l] = in[i]; threadgroup_barrier(mem_flags::mem_threadgroup); uint x = shared[n - 1 - l];\n"];
		enum { kAlive = 150 };
		for (int k = 0; k < kAlive; k++)
			[src appendFormat:@"	uint v%d = in[(i * %d + %d) & 4095];\n", k, 2 * k + 1, 31 * k];
		[src appendString:@"	threadgroup_barrier(mem_flags::mem_threadgroup);\n	for (uint r = 0; r < 3; r++) {\n"];
		for (int k = 0; k < kAlive; k++)
			[src appendFormat:@"		v%d = v%d * 5 + v%d;\n", k, k, (k * 7 + 3) % kAlive];
		[src appendString:@"	}\n	uint s = x;\n"];
		for (int k = 0; k < kAlive; k++)
			[src appendFormat:@"	s = s * 3 + v%d;\n", k];
		[src appendString:@"	out[i] = s;\n}\n"];
		NSError *err = nil;
		id<MTLLibrary> lib = [dev newLibraryWithSource:src options:nil error:&err];
		id<MTLComputePipelineState> ps = lib ? [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"many"] error:&err] : nil;
		if (!ps)
			return printf("%s\n", err.localizedDescription.UTF8String), 1;
		static uint32_t in[4096], want[4096];
		for (int i = 0; i < 4096; i++)
			in[i] = (uint32_t)i * 2654435761u;
		id<MTLBuffer> from = [dev newBufferWithBytes:in length:sizeof in options:0], out = [dev newBufferWithLength:sizeof in options:0];
		int cases = 0, wrong = 0;
		for (int direct = 0; direct < 2; direct++)
			for (int k = 0; k < 6; k++) {
				const uint32_t n = ((uint32_t[]) { 64, 512, 1024, 128, 1024, 256 })[k];
				if (n > ps.maxTotalThreadsPerThreadgroup)
					continue;
				for (uint32_t i = 0; i < 4096; i++) {   // the kernel, on the CPU
					uint32_t v[kAlive], s = in[i - i % n + (n - 1 - i % n)];
					for (uint32_t k = 0; k < kAlive; k++)
						v[k] = in[(i * (2 * k + 1) + 31 * k) & 4095];
					for (int r = 0; r < 3; r++)
						for (int k = 0; k < kAlive; k++)
							v[k] = v[k] * 5 + v[(k * 7 + 3) % kAlive];
					for (int k = 0; k < kAlive; k++)
						s = s * 3 + v[k];
					want[i] = s;
				}
				memset(out.contents, 0, sizeof in);
				id<MTLBuffer> args = [dev newBufferWithBytes:(uint32_t[]) { 4096 / n, 1, 1 } length:12 options:0];
				id<MTLCommandBuffer> cb = [queue commandBuffer];
				id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
				[e setComputePipelineState:ps];
				[e setBuffer:out offset:0 atIndex:0];
				[e setBuffer:from offset:0 atIndex:1];
				[e setThreadgroupMemoryLength:n * 4 atIndex:0];
				if (direct)
					[e dispatchThreads:MTLSizeMake(4096, 1, 1) threadsPerThreadgroup:MTLSizeMake(n, 1, 1)];
				else
					[e dispatchThreadgroupsWithIndirectBuffer:args indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(n, 1, 1)];
				[e endEncoding];
				[cb commit];
				[cb waitUntilCompleted];
				cases++;
				if (cb.error || memcmp(out.contents, want, sizeof want))
					wrong++, printf("groups of %u%s: wrong (%s)\n", n, direct ? "" : ", indirect", cb.error.localizedDescription.UTF8String ?: "values");
			}
		printf("large-groups-probe: %d of %d cases wrong on %s, at most %lu threads a group\n", wrong, cases, dev.name.UTF8String, (unsigned long)ps.maxTotalThreadsPerThreadgroup);
		return wrong != 0;
	}
}
