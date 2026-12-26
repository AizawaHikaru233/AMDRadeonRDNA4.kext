// A Direct3D 12 sized heap of gpuResourceIDs: tens of thousands of texture views and 4096 samplers of one process, all read by one kernel
// through a buffer of handles, against what the CPU wrote. Views, as a descriptor heap has them: one level each of 64 textures.
//
// Case 1 on needs a driver without a fixed number of slots: with 32768 of them the handles past those are 0 and the kernel faults.
//
//   clang -fobjc-arc test/bindless-heap-probe.m -framework Metal -framework Foundation -o /tmp/bindless-heap-probe
//   /tmp/bindless-heap-probe [first [last]]
#import <Metal/Metal.h>
#include <time.h>
#include <unistd.h>

enum { BASES = 64, LEVELS = 4, SAMPLERS = 4096, MOST = 100000 };

static NSString *const source = @R"(
#include <metal_stdlib>
using namespace metal;
struct T { texture2d<uint> t; };
struct S { sampler s; };
kernel void texels(device const T *h [[buffer(0)]], device uint *out [[buffer(1)]], uint i [[thread_position_in_grid]]) { out[i] = h[i].t.read(uint2(1, 0)).x; }
// (a sampler's LOD clamp picks the level)
kernel void samples(device const S *h [[buffer(0)]], device uint *out [[buffer(1)]], texture2d<float> t [[texture(0)]], uint i [[thread_position_in_grid]]) {
	out[i] = uint(t.sample(h[i].s, float2(0.5), level(0)).x + 0.5); }
)";

int main(int argc, char **argv) {
	alarm(38);
	enum { NAMED = 8000 };
	@autoreleasepool {
		id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
		id<MTLCommandQueue> queue = [dev newCommandQueue];
		NSError *error = nil;
		id<MTLLibrary> lib = [dev newLibraryWithSource:source options:nil error:&error];
		id<MTLComputePipelineState> texels = lib ? [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"texels"] error:&error] : nil;
		id<MTLComputePipelineState> samples = lib ? [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"samples"] error:&error] : nil;
		if (!texels || !samples) { printf("setup: %s\n", error.localizedDescription.UTF8String); return 2; }
		MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Uint width:16 height:16 mipmapped:YES];
		d.mipmapLevelCount = LEVELS, d.storageMode = MTLStorageModeManaged, d.usage = MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView;
		id<MTLTexture> bases[BASES];
		__strong id<MTLTexture> *base = bases;   // (for the blocks)
		for (int b = 0; b < BASES; b++) {
			if (!(base[b] = [dev newTextureWithDescriptor:d])) { printf("no texture\n"); return 2; }
			for (int l = 0; l < LEVELS; l++) {
				uint32_t px[256];
				for (int i = 0; i < 256; i++)
					px[i] = 1000 + 10 * b + l;
				[base[b] replaceRegion:MTLRegionMake2D(0, 0, 16 >> l, 16 >> l) mipmapLevel:l withBytes:px bytesPerRow:4 * (16 >> l)];
			}
		}
		id<MTLBuffer> heap = [dev newBufferWithLength:8 * MOST options:MTLResourceStorageModeShared];
		id<MTLBuffer> out = [dev newBufferWithLength:4 * MOST options:MTLResourceStorageModeShared];
		uint32_t *want = calloc(MOST, 4);
		NSMutableArray *views = [NSMutableArray array];
		__block int wrong = 0, ran = 0;
		bool (^run)(id<MTLComputePipelineState>, int, int, id<MTLTexture>) = ^bool(id<MTLComputePipelineState> p, int n, int kase, id<MTLTexture> t) {
			memset(out.contents, 0xee, 4 * MOST);
			id<MTLCommandBuffer> cb = [queue commandBuffer];
			id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
			[e setComputePipelineState:p], [e setBuffer:heap offset:0 atIndex:0], [e setBuffer:out offset:0 atIndex:1];
			if (t)
				[e setTexture:t atIndex:0];
			else if (kase == 4) {   // the views themselves named, as a translation layer without residency sets does
				__unsafe_unretained id<MTLResource> named[NAMED];
				for (int i = 0; i < NAMED; i++)
					named[i] = views[i];
				const uint64_t t0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
				[e useResources:named count:NAMED usage:MTLResourceUsageRead];
				printf("     (useResources: of %d textures: %.2f ms)\n", NAMED, (clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - t0) / 1e6);
			} else
				[e useResources:base count:BASES usage:MTLResourceUsageRead];
			[e dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
			[e endEncoding], [cb commit], [cb waitUntilCompleted];
			int bad = 0, at = -1;
			for (int i = 0; i < n; i++)
				if (((uint32_t *)out.contents)[i] != want[i] && !bad++)
					at = i;
			ran++, wrong += bad || cb.error;
			printf("%s %d %s, %d handles: %d wrong", bad || cb.error ? "FAIL" : "ok  ", kase, t ? "samplers" : "views", n, bad);
			if (bad)
				printf(", the first %d: %u, not %u", at, ((uint32_t *)out.contents)[at], want[at]);
			printf("%s%s\n", cb.error ? ": " : "", cb.error ? cb.error.localizedDescription.UTF8String : "");
			return !cb.error;
		};
		bool (^fill)(int) = ^bool(int n) {   // views until there are n; a handle of 0, or one twice, never reaches the card
			const uint64_t t0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
			const int had = (int)views.count;
			for (int i = had; i < n; i++) {
				const int b = i * 7 % BASES, l = i / 5 % LEVELS;
				id<MTLTexture> v = [base[b] newTextureViewWithPixelFormat:MTLPixelFormatR32Uint textureType:MTLTextureType2D levels:NSMakeRange(l, 1)
				                                                   slices:NSMakeRange(0, 1)];
				const MTLResourceID id = v.gpuResourceID;
				if (!v || !id._impl) { printf("FAIL view %d has no handle\n", i); return false; }
				((MTLResourceID *)heap.contents)[i] = id, want[i] = 1000 + 10 * b + l;
				[views addObject:v];
			}
			if (n > had)
				printf("     (%d views made: %.2f us each)\n", n - had, (clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - t0) / 1e3 / (n - had));
			NSMutableSet *once = [NSMutableSet set];
			for (int i = 0; i < n; i++)
				[once addObject:@(((uint64_t *)heap.contents)[i])];
			if ((int)once.count != n) { printf("FAIL %d views, %d handles\n", n, (int)once.count); return false; }
			return true;
		};
		const int first = argc > 1 ? atoi(argv[1]) : 0, last = argc > 2 ? atoi(argv[2]) : argc > 1 ? first : 5;
		static const int counts[] = { 20000, 40000, MOST };
		for (int c = first; c <= last && c < 6; c++)
			@autoreleasepool {
				if (c < 3) {
					if (!fill(counts[c]) || !run(texels, counts[c], c, nil)) return 1;
				} else if (c == 3) {   // the first 50000 let go, their slots taken again; the others keep theirs
					if (!fill(MOST)) return 1;
					NSArray *kept = [views subarrayWithRange:NSMakeRange(50000, MOST - 50000)];
					[views setArray:kept];
					memmove(heap.contents, (uint64_t *)heap.contents + 50000, 8 * (MOST - 50000));
					memmove(want, want + 50000, 4 * (MOST - 50000));
					if (!fill(MOST) || !run(texels, MOST, 3, nil)) return 1;
				} else if (c == 4) {
					if (!fill(20000) || !run(texels, NAMED, 4, nil)) return 1;
				} else {   // (last: its handles take the views' places in the heap)
					NSMutableArray *samplers = [NSMutableArray array];
					d.pixelFormat = MTLPixelFormatR32Float;
					id<MTLTexture> t = [dev newTextureWithDescriptor:d];
					for (int l = 0; l < LEVELS; l++) {
						float px[256];
						for (int i = 0; i < 256; i++)
							px[i] = 50 + l;
						[t replaceRegion:MTLRegionMake2D(0, 0, 16 >> l, 16 >> l) mipmapLevel:l withBytes:px bytesPerRow:4 * (16 >> l)];
					}
					for (int i = 0; i < SAMPLERS; i++) {
						MTLSamplerDescriptor *s = [MTLSamplerDescriptor new];
						s.supportArgumentBuffers = YES, s.mipFilter = MTLSamplerMipFilterNearest;
						s.lodMinClamp = i * 3 % LEVELS, s.lodMaxClamp = LEVELS + i;
						id<MTLSamplerState> made = [dev newSamplerStateWithDescriptor:s];
						if (!made.gpuResourceID._impl) { printf("FAIL sampler %d has no handle\n", i); return 1; }
						((MTLResourceID *)heap.contents)[i] = made.gpuResourceID, want[i] = 50 + i * 3 % LEVELS;
						[samplers addObject:made];
					}
					if (!run(samples, SAMPLERS, 5, t)) return 1;
				}
			}
		printf("%d of %d cases wrong (maxArgumentBufferSamplerCount %lu)\n", wrong, ran, (unsigned long)dev.maxArgumentBufferSamplerCount);
		return wrong ? 1 : 0;
	}
}
