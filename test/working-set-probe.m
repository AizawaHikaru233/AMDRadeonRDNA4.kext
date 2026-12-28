// working-set-probe: what recommendedMaxWorkingSetSize names can be allocated and held at once, and stays right. The card writes every
// word of every buffer and texture, then reads all of them back in one command buffer while all are still there. Past that size, and
// past what the Mac may pin, an allocation is refused or the memory is the Mac's; no command buffer fails.
//
//   clang -arch x86_64 -mmacosx-version-min=13.0 -fobjc-arc -framework Metal -framework Foundation test/working-set-probe.m -o working-set-probe
//   ./working-set-probe [fraction of the recommended size, 1.0] [over: also ask for a quarter more than that size]
//                       [pair: another copy runs at the same time, so a refusal is right]
//   RDNA4_TEST_DRIVER=<driver executable>: loaded first.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dlfcn.h>
#include <fcntl.h>

static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static id<MTLComputePipelineState> fill, count, fillTexture, countTexture;
static int cases, wrong;
static BOOL pair;

// What is about to happen, on the disk before it does: a Mac that stops says where.
static void step(const char *what, uint64_t bytes)
{
	printf("  .. %s, %llu MiB\n", what, bytes >> 20);
	fflush(stdout);
	fcntl(1, F_FULLFSYNC);
}

static void check(BOOL ok, NSString *what)
{
	cases++;
	if (!ok)
		wrong++, printf("WRONG: %s\n", what.UTF8String);
}

static uint32_t seedOf(NSUInteger i) { return (uint32_t)i * 0x01000193u + 0x1234567u; }

static void held(const char *what, uint64_t bytes, NSUInteger n, uint64_t asked)
{
	printf("  %-22s %6llu MiB held at once in %3lu (asked for %6llu), currentAllocatedSize %6lu MiB\n", what, bytes >> 20,
	       (unsigned long)n, asked >> 20, (unsigned long)(dev.currentAllocatedSize >> 20));
}

// Buffers of `piece` bytes until `target` or a refusal. The card writes each in its own command buffer, then one command buffer counts
// the wrong words of all of them.
static uint64_t buffers(const char *name, MTLResourceOptions options, uint64_t target, NSUInteger piece)
{
	NSMutableArray<id<MTLBuffer>> *all = [NSMutableArray array];
	step([NSString stringWithFormat:@"%s: allocating", name].UTF8String, target);
	while ((all.count + 1) * (uint64_t)piece <= target) {
		id<MTLBuffer> b = [dev newBufferWithLength:piece options:options];
		if (!b)
			break;
		[all addObject:b];
	}
	const uint64_t bytes = all.count * (uint64_t)piece;
	const MTLSize words = MTLSizeMake(piece / 4, 1, 1), group = MTLSizeMake(64, 1, 1);
	step([NSString stringWithFormat:@"%s: writing and reading", name].UTF8String, bytes);
	for (NSUInteger i = 0; i < all.count; i++) @autoreleasepool {
		const uint32_t seed = seedOf(i);
		id<MTLCommandBuffer> cb = [queue commandBuffer];
		id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
		[e setComputePipelineState:fill];
		[e setBuffer:all[i] offset:0 atIndex:0], [e setBytes:&seed length:4 atIndex:1];
		[e dispatchThreads:words threadsPerThreadgroup:group];
		[e endEncoding], [cb commit], [cb waitUntilCompleted];
		check(!cb.error, [NSString stringWithFormat:@"%s: writing buffer %lu: %@", name, (unsigned long)i, cb.error]);
	}
	if (all.count) @autoreleasepool {
		id<MTLBuffer> n = [dev newBufferWithLength:4 * all.count options:MTLResourceStorageModeShared];
		memset(n.contents, 0, n.length);
		id<MTLCommandBuffer> cb = [queue commandBuffer];
		id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
		[e setComputePipelineState:count];
		for (NSUInteger i = 0; i < all.count; i++) {
			const uint32_t seed = seedOf(i);
			[e setBuffer:all[i] offset:0 atIndex:0], [e setBytes:&seed length:4 atIndex:1], [e setBuffer:n offset:4 * i atIndex:2];
			[e dispatchThreads:words threadsPerThreadgroup:group];
		}
		[e endEncoding], [cb commit], [cb waitUntilCompleted];
		check(!cb.error, [NSString stringWithFormat:@"%s: reading all buffers in one command buffer: %@", name, cb.error]);
		for (NSUInteger i = 0; i < all.count; i++) {
			const uint32_t bad = ((const uint32_t *)n.contents)[i];
			check(!bad, [NSString stringWithFormat:@"%s: buffer %lu: %u words wrong", name, (unsigned long)i, bad]);
		}
	}
	held(name, bytes, all.count, target);
	return bytes;
}

// The same with private 8192x8192 textures of 16 bytes a texel (1 GiB each).
static void textures(uint64_t target)
{
	const NSUInteger side = 8192, piece = side * side * 16;
	MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Uint width:side height:side
	                                                                         mipmapped:NO];
	d.storageMode = MTLStorageModePrivate;
	d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
	NSMutableArray<id<MTLTexture>> *all = [NSMutableArray array];
	step("private textures", target);
	while ((all.count + 1) * (uint64_t)piece <= target) {
		id<MTLTexture> t = [dev newTextureWithDescriptor:d];
		if (!t)
			break;
		[all addObject:t];
	}
	const MTLSize texels = MTLSizeMake(side, side, 1), group = MTLSizeMake(8, 8, 1);
	for (NSUInteger i = 0; i < all.count; i++) @autoreleasepool {
		const uint32_t seed = seedOf(i);
		id<MTLCommandBuffer> cb = [queue commandBuffer];
		id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
		[e setComputePipelineState:fillTexture];
		[e setTexture:all[i] atIndex:0], [e setBytes:&seed length:4 atIndex:0];
		[e dispatchThreads:texels threadsPerThreadgroup:group];
		[e endEncoding], [cb commit], [cb waitUntilCompleted];
		check(!cb.error, [NSString stringWithFormat:@"textures: writing %lu: %@", (unsigned long)i, cb.error]);
	}
	if (all.count) @autoreleasepool {
		id<MTLBuffer> n = [dev newBufferWithLength:4 * all.count options:MTLResourceStorageModeShared];
		memset(n.contents, 0, n.length);
		id<MTLCommandBuffer> cb = [queue commandBuffer];
		id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
		[e setComputePipelineState:countTexture];
		for (NSUInteger i = 0; i < all.count; i++) {
			const uint32_t seed = seedOf(i);
			[e setTexture:all[i] atIndex:0], [e setBytes:&seed length:4 atIndex:0], [e setBuffer:n offset:4 * i atIndex:1];
			[e dispatchThreads:texels threadsPerThreadgroup:group];
		}
		[e endEncoding], [cb commit], [cb waitUntilCompleted];
		check(!cb.error, [NSString stringWithFormat:@"textures: reading all in one command buffer: %@", cb.error]);
		for (NSUInteger i = 0; i < all.count; i++) {
			const uint32_t bad = ((const uint32_t *)n.contents)[i];
			check(!bad, [NSString stringWithFormat:@"textures: %lu: %u texels wrong", (unsigned long)i, bad]);
		}
	}
	held("private textures", all.count * (uint64_t)piece, all.count, target);
}

int main(int argc, char **argv) { @autoreleasepool {
	setvbuf(stdout, NULL, _IOLBF, 0);
	const double fraction = argc > 1 ? atof(argv[1]) : 1.0;
	BOOL over = NO;
	for (int i = 2; i < argc; i++)
		over |= !strcmp(argv[i], "over"), pair |= !strcmp(argv[i], "pair");
	const char *driver = getenv("RDNA4_TEST_DRIVER");
	if (driver && !dlopen(driver, RTLD_NOW)) { printf("%s\n", dlerror()); return 2; }
	dev =MTLCreateSystemDefaultDevice(), queue = [dev newCommandQueue];
	NSError *why = nil;
	id<MTLLibrary> l = [dev newLibraryWithSource:@"#include <metal_stdlib>\nusing namespace metal;\n"
		"kernel void fill(device uint *b [[buffer(0)]], constant uint &seed [[buffer(1)]], uint i [[thread_position_in_grid]]) { b[i] = seed + i; }\n"
		"kernel void count(device const uint *b [[buffer(0)]], constant uint &seed [[buffer(1)]], device atomic_uint &n [[buffer(2)]], uint i [[thread_position_in_grid]]) { if (b[i] != seed + i) atomic_fetch_add_explicit(&n, 1, memory_order_relaxed); }\n"
		"kernel void fillTexture(texture2d<uint, access::write> t [[texture(0)]], constant uint &seed [[buffer(0)]], uint2 p [[thread_position_in_grid]]) { const uint i = seed + p.y * 8192 + p.x; t.write(uint4(i, ~i, i * 3, i ^ 0x55555555), p); }\n"
		"kernel void countTexture(texture2d<uint, access::read> t [[texture(0)]], constant uint &seed [[buffer(0)]], device atomic_uint &n [[buffer(1)]], uint2 p [[thread_position_in_grid]]) { const uint i = seed + p.y * 8192 + p.x; if (any(t.read(p) != uint4(i, ~i, i * 3, i ^ 0x55555555))) atomic_fetch_add_explicit(&n, 1, memory_order_relaxed); }\n"
		options:nil error:&why];
	fill = [dev newComputePipelineStateWithFunction:[l newFunctionWithName:@"fill"] error:&why];
	count = [dev newComputePipelineStateWithFunction:[l newFunctionWithName:@"count"] error:&why];
	fillTexture = [dev newComputePipelineStateWithFunction:[l newFunctionWithName:@"fillTexture"] error:&why];
	countTexture = [dev newComputePipelineStateWithFunction:[l newFunctionWithName:@"countTexture"] error:&why];
	if (!fill || !count || !fillTexture || !countTexture) { printf("%s\n", why.description.UTF8String); return 2; }

	const uint64_t recommended = dev.recommendedMaxWorkingSetSize, target = (uint64_t)(recommended * fraction);
	const NSUInteger piece = 512ull << 20, start = dev.currentAllocatedSize;
	printf("%s: recommendedMaxWorkingSetSize %llu MiB, maxBufferLength %lu MiB, Mac memory %llu MiB; asking for %llu MiB\n",
	       dev.name.UTF8String, recommended >> 20, (unsigned long)(dev.maxBufferLength >> 20),
	       NSProcessInfo.processInfo.physicalMemory >> 20, target >> 20);

	uint64_t got;
	@autoreleasepool { got = buffers("private buffers", MTLResourceStorageModePrivate, target, piece); }
	check(pair || got + piece > target, [NSString stringWithFormat:@"private buffers: only %llu MiB of %llu", got >> 20, target >> 20]);
	@autoreleasepool {
		const NSUInteger big = (NSUInteger)MIN((uint64_t)dev.maxBufferLength, target) & ~(NSUInteger)0xFFFFF;
		got = buffers("one largest buffer", MTLResourceStorageModePrivate, big, big);
		check(pair || got == big, @"one largest buffer: refused");
	}
	@autoreleasepool { textures(target); }
	// Shared memory the CPU only writes may be the card's; other Shared memory is the Mac's, with its own ceiling: a refusal is right.
	@autoreleasepool { buffers("write-combined shared", MTLResourceStorageModeShared | MTLResourceCPUCacheModeWriteCombined, target, piece); }
	@autoreleasepool { buffers("shared", MTLResourceStorageModeShared, target, piece); }
	if (over)
		@autoreleasepool { buffers("a quarter over", MTLResourceStorageModePrivate, target + target / 4, piece); }

	const NSUInteger end = dev.currentAllocatedSize;
	check(end <= start + (256ull << 20), [NSString stringWithFormat:@"%lu MiB still allocated at the end", (unsigned long)(end >> 20)]);
	printf("working-set-probe: %d of %d cases wrong on %s\n", wrong, cases, dev.name.UTF8String);
	return wrong != 0;
} }
