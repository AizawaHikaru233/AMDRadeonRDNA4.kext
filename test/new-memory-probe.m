// new-memory-probe: a new buffer or managed texture is all zeros, for the card and for the CPU, also where memory just given back full of
// something else is used again, and what the CPU then writes into part of one is all that changes.
//
//   clang -arch x86_64 -mmacosx-version-min=13.0 -fobjc-arc -framework Metal -framework Foundation test/new-memory-probe.m -o new-memory-probe
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static id<MTLComputePipelineState> count, dirty;
static int cases, wrong;

// How many of the buffer's words are not `want`, as the card reads them
static uint32_t cardCounts(id<MTLBuffer> b, uint32_t want)
{
	id<MTLBuffer> sum = [dev newBufferWithLength:4 options:0];
	id<MTLCommandBuffer> cb = [queue commandBuffer];
	id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
	[e setComputePipelineState:count];
	[e setBuffer:b offset:0 atIndex:0], [e setBuffer:sum offset:0 atIndex:1], [e setBytes:&want length:4 atIndex:2];
	[e dispatchThreads:MTLSizeMake(b.length / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
	[e endEncoding], [cb commit], [cb waitUntilCompleted];
	return cb.error ? ~0u : *(uint32_t *)sum.contents;
}
static void fill(id<MTLBuffer> b)
{
	id<MTLCommandBuffer> cb = [queue commandBuffer];
	id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
	[e setComputePipelineState:dirty];
	[e setBuffer:b offset:0 atIndex:0];
	[e dispatchThreads:MTLSizeMake(b.length / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
	[e endEncoding], [cb commit], [cb waitUntilCompleted];
}
static void check(BOOL ok, NSString *what)
{
	cases++;
	if (!ok)
		wrong++, printf("WRONG: %s\n", what.UTF8String);
}
static uint32_t cpuCounts(const uint32_t *p, NSUInteger words)
{
	uint32_t n = 0;
	for (NSUInteger i = 0; i < words; i++)
		n += p[i] != 0;
	return n;
}

int main(void) { @autoreleasepool {
	dev = MTLCreateSystemDefaultDevice(), queue = [dev newCommandQueue];
	NSError *why = nil;
	id<MTLLibrary> l = [dev newLibraryWithSource:@"#include <metal_stdlib>\nusing namespace metal;\n"
		"kernel void count(device const uint *b [[buffer(0)]], device atomic_uint &n [[buffer(1)]], constant uint &want [[buffer(2)]], uint i [[thread_position_in_grid]]) { if (b[i] != want) atomic_fetch_add_explicit(&n, 1, memory_order_relaxed); }\n"
		"kernel void dirty(device uint *b [[buffer(0)]], uint i [[thread_position_in_grid]]) { b[i] = 0x5a5a5a5a ^ i; }\n" options:nil error:&why];
	count = [dev newComputePipelineStateWithFunction:[l newFunctionWithName:@"count"] error:&why];
	dirty = [dev newComputePipelineStateWithFunction:[l newFunctionWithName:@"dirty"] error:&why];
	if (!count || !dirty) { printf("%s\n", why.description.UTF8String); return 2; }
	const NSUInteger sizes[] = { 4096, 65536, 1 << 20, (1 << 20) + 4096, 4 << 20, 16 << 20, 64 << 20 };
	const struct { const char *name; MTLResourceOptions options; } modes[] = {
		{ "private", MTLResourceStorageModePrivate }, { "managed", MTLResourceStorageModeManaged }, { "shared", MTLResourceStorageModeShared },
		{ "shared untracked", MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked } };
	for (int m = 0; m < 4; m++)
		for (int s = 0; s < 7; s++)
			for (int round = 0; round < 4; round++) @autoreleasepool {
				// three together: some of them on memory used before, some not
				id<MTLBuffer> b[3];
				for (int i = 0; i < 3; i++)
					b[i] = [dev newBufferWithLength:sizes[s] options:modes[m].options];
				for (int i = 0; i < 3; i++) {
					NSString *what = [NSString stringWithFormat:@"%s, %lu bytes, round %d, buffer %d", modes[m].name, (unsigned long)sizes[s], round, i];
					const BOOL cpuFirst = round & 1, cpu = modes[m].options != MTLResourceStorageModePrivate;
					if (cpu && cpuFirst)
						check(!cpuCounts(b[i].contents, sizes[s] / 4), [what stringByAppendingString:@": the CPU's side"]);
					const uint32_t n = b[i] ? cardCounts(b[i], 0) : ~0u;
					check(!n, [what stringByAppendingFormat:@": %u words not zero", n]);
					if (cpu && !cpuFirst)
						check(!cpuCounts(b[i].contents, sizes[s] / 4), [what stringByAppendingString:@": the CPU's side after"]);
					if (m == 1) {   // one word from the CPU: the only one that changes
						((uint32_t *)b[i].contents)[sizes[s] / 8] = 7;
						[b[i] didModifyRange:NSMakeRange(sizes[s] / 2, 4)];
						const uint32_t one = cardCounts(b[i], 0);
						check(one == 1, [what stringByAppendingFormat:@": %u words changed by one written", one]);
					}
					fill(b[i]);
				}
			}
	for (int px = 256; px <= 4096; px *= 4)   // managed textures: a corner written, the rest zero
		for (int round = 0; round < 4; round++) @autoreleasepool {
			MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Uint width:px height:px mipmapped:NO];
			d.storageMode = MTLStorageModeManaged;
			id<MTLBuffer> back = [dev newBufferWithLength:4ul * px * px options:0];
			uint32_t corner[64];
			memset(corner, 0x33, sizeof corner);
			for (int i = 0; i < 2; i++) {
				id<MTLTexture> t = [dev newTextureWithDescriptor:d];
				if (round & 1)
					[t replaceRegion:MTLRegionMake2D(0, 0, 8, 8) mipmapLevel:0 withBytes:corner bytesPerRow:32];
				id<MTLCommandBuffer> cb = [queue commandBuffer];
				id<MTLBlitCommandEncoder> e = [cb blitCommandEncoder];
				[e copyFromTexture:t sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(px, px, 1) toBuffer:back
				      destinationOffset:0 destinationBytesPerRow:4 * px destinationBytesPerImage:0];
				[e endEncoding], [cb commit], [cb waitUntilCompleted];
				const uint32_t n = cpuCounts(back.contents, (NSUInteger)px * px);
				check(n == (round & 1 ? 64 : 0), [NSString stringWithFormat:@"texture %d, round %d: %u texels not zero", px, round, n]);
				uint32_t *full = malloc(4ul * px * px);
				memset(full, 0x77, 4ul * px * px);
				[t replaceRegion:MTLRegionMake2D(0, 0, px, px) mipmapLevel:0 withBytes:full bytesPerRow:4 * px];
				free(full);
			}
		}
	printf("new-memory-probe: %d of %d cases wrong on %s\n", wrong, cases, dev.name.UTF8String);
	return wrong != 0;
} }
