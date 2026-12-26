// blit-regions-probe: many small copies in one blit encoder, which the native driver runs side by side where they touch no common pixels. Random
// regions of private render targets, a view of one, two over each other's memory in a heap, and a buffer: copies that read what one before wrote,
// write what one before read, and write the same pixels again; with kernels that write before the encoder and read after it. The CPU does the
// same copies one after the other; compared byte for byte. Exit 1 when a case is wrong.
//
//   clang -arch x86_64 -mmacosx-version-min=13.0 -fobjc-arc -framework Metal -framework Foundation test/blit-regions-probe.m -o blit-regions-probe
//   ./blit-regions-probe [rounds a case, default 12]
#import <Metal/Metal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { kSide = 512, kImages = 3 };
static const struct { const char *name; MTLPixelFormat format, view; int bytes; } kFormats[] = {
	{ "R8", MTLPixelFormatR8Unorm, MTLPixelFormatR8Uint, 1 }, { "RG8", MTLPixelFormatRG8Unorm, MTLPixelFormatRG8Uint, 2 },
	{ "RGBA8", MTLPixelFormatRGBA8Unorm, MTLPixelFormatRGBA8Uint, 4 }, { "RGBA16", MTLPixelFormatRGBA16Uint, MTLPixelFormatRGBA16Unorm, 8 },
	{ "RGBA32", MTLPixelFormatRGBA32Uint, MTLPixelFormatRGBA32Sint, 16 },
};
enum Mix { Apart, Chain, Same, Any, Buffers, Views, Aliased, kMixes };
static const char *const kMixNames[] = { "apart", "each reads the last one's", "the same pixels again", "any", "with a buffer", "through a view", "one memory for two" };

static uint32_t seed = 1;
static uint32_t rnd(uint32_t n) { seed ^= seed << 13, seed ^= seed >> 17, seed ^= seed << 5; return seed % n; }
static int bpp;
static size_t rowBytes;
// the CPU's copy, by way of a buffer of its own
static void cpuCopy(uint8_t *to, size_t tx, size_t ty, const uint8_t *from, size_t fx, size_t fy, size_t w, size_t h) {
	uint8_t *t = malloc(w * h * bpp);
	for (size_t y = 0; y < h; y++) memcpy(t + y * w * bpp, from + (fy + y) * rowBytes + fx * bpp, w * bpp);
	for (size_t y = 0; y < h; y++) memcpy(to + (ty + y) * rowBytes + tx * bpp, t + y * w * bpp, w * bpp);
	free(t);
}

int main(int argc, char **argv) { @autoreleasepool {
	const int rounds = argc > 1 ? atoi(argv[1]) : 12;
	id<MTLDevice> device = MTLCreateSystemDefaultDevice();
	id<MTLCommandQueue> queue = [device newCommandQueue];
	NSError *error = nil;
	id<MTLLibrary> library = [device newLibraryWithSource:@"#include <metal_stdlib>\nusing namespace metal;\n"
	    "kernel void turn(device uint *b [[buffer(0)]], uint i [[thread_position_in_grid]]) { b[i] = b[i] * 1664525u + 1013904223u; }" options:nil error:&error];
	id<MTLComputePipelineState> turn = [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"turn"] error:&error];
	if (!turn) return printf("%s\n", error.localizedDescription.UTF8String), 2;
	int ran = 0, bad = 0;
	for (size_t f = 0; f < sizeof kFormats / sizeof *kFormats; f++) for (int mix = 0; mix < kMixes; mix++) {
		size_t wrong = 0, failed = 0;
		bpp = kFormats[f].bytes, rowBytes = kSide * bpp;
		const size_t size = rowBytes * kSide;
		for (int r = 0; r < rounds; r++) @autoreleasepool {
			MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:kFormats[f].format width:kSide height:kSide mipmapped:NO];
			d.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView, d.storageMode = MTLStorageModePrivate;
			id<MTLTexture> t[kImages + 1]; id<MTLBuffer> in[kImages], out[kImages], b = [device newBufferWithLength:size options:0];
			uint8_t *cpu[kImages + 1], *buffer = malloc(size);
			id<MTLHeap> heap = nil;
			if (mix == Aliased) {
				MTLHeapDescriptor *hd = [MTLHeapDescriptor new];
				hd.storageMode = MTLStorageModePrivate, hd.type = MTLHeapTypePlacement, hd.size = [device heapTextureSizeAndAlignWithDescriptor:d].size;
				heap = [device newHeapWithDescriptor:hd];
			}
			for (int i = 0; i < kImages; i++) {
				t[i] = heap && i < 2 ? [heap newTextureWithDescriptor:d offset:0] : [device newTextureWithDescriptor:d];
				in[i] = [device newBufferWithLength:size options:0], out[i] = [device newBufferWithLength:size options:0], cpu[i] = malloc(size);
				uint32_t *w = in[i].contents;
				for (size_t k = 0; k < size / 4; k++) w[k] = rnd(~0u);
				for (size_t k = 0; k < size / 4; k++) ((uint32_t *)cpu[i])[k] = w[k] * 1664525u + 1013904223u;   // what the kernel leaves
			}
			if (heap) free(cpu[1]), cpu[1] = cpu[0];
			for (size_t k = 0; k < size / 4; k++) ((uint32_t *)b.contents)[k] = rnd(~0u);
			memcpy(buffer, b.contents, size);
			t[kImages] = [t[0] newTextureViewWithPixelFormat:kFormats[f].view], cpu[kImages] = cpu[0];
			id<MTLCommandBuffer> cb = [queue commandBuffer];
			id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
			[ce setComputePipelineState:turn];
			for (int i = 0; i < kImages; i++) [ce setBuffer:in[i] offset:0 atIndex:0], [ce dispatchThreads:MTLSizeMake(size / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
			[ce endEncoding];
			id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
			const MTLOrigin zero = MTLOriginMake(0, 0, 0); const MTLSize whole = MTLSizeMake(kSide, kSide, 1);
			for (int i = heap ? 1 : 0; i < kImages; i++)
				[be copyFromBuffer:in[i] sourceOffset:0 sourceBytesPerRow:rowBytes sourceBytesPerImage:size sourceSize:whole toTexture:t[i] destinationSlice:0 destinationLevel:0 destinationOrigin:zero];
			if (heap) memcpy(cpu[0], in[1].contents, size), (void)0;
			if (heap) for (size_t k = 0; k < size / 4; k++) ((uint32_t *)cpu[0])[k] = ((uint32_t *)in[1].contents)[k] * 1664525u + 1013904223u;
			uint32_t lx = 0, ly = 0, li = 0, lw = 64, lh = 64;   // the last one's destination
			for (int n = 0; n < 200; n++) {
				uint32_t w = 1 + rnd(90), h = 1 + rnd(90), fi = rnd(kImages), ti = rnd(kImages), fx = rnd(kSide - w), fy = rnd(kSide - h), tx = rnd(kSide - w), ty = rnd(kSide - h);
				if (mix == Apart) w = h = 32, fi = 0, ti = 1, fx = tx = n % 16 * 32, fy = ty = n / 16 * 32;
				if (mix == Chain) w = lw, h = lh, fi = li, fx = lx, fy = ly, ti = (li + 1) % kImages, tx = rnd(kSide - w), ty = rnd(kSide - h);
				if (mix == Same) w = h = 48, ti = 2, fi = rnd(2), tx = 100 + rnd(20), ty = 100 + rnd(20), fx = rnd(kSide - w), fy = rnd(kSide - h);
				if (mix == Views && n & 1) { if (rnd(2)) fi = kImages; else ti = kImages; }
				if (mix == Aliased) fi = rnd(3), ti = fi == 2 ? rnd(2) : 2;
				const bool one = cpu[fi] == cpu[ti];
				if (one && fx < tx + w && tx < fx + w && fy < ty + h && ty < fy + h) continue;   // (a copy over itself is not defined)
				const MTLOrigin fo = MTLOriginMake(fx, fy, 0), to = MTLOriginMake(tx, ty, 0); const MTLSize s = MTLSizeMake(w, h, 1);
				const uint32_t how = mix == Buffers ? rnd(4) : 3;
				if (how == 0) {
					[be copyFromBuffer:b sourceOffset:fy * rowBytes + (fx & ~3u) * bpp sourceBytesPerRow:rowBytes sourceBytesPerImage:size sourceSize:s toTexture:t[ti] destinationSlice:0 destinationLevel:0 destinationOrigin:to];
					cpuCopy(cpu[ti], tx, ty, buffer, fx & ~3u, fy, w, h);
				} else if (how == 1) {
					[be copyFromTexture:t[fi] sourceSlice:0 sourceLevel:0 sourceOrigin:fo sourceSize:s toBuffer:b destinationOffset:ty * rowBytes + (tx & ~3u) * bpp destinationBytesPerRow:rowBytes destinationBytesPerImage:size];
					cpuCopy(buffer, tx & ~3u, ty, cpu[fi], fx, fy, w, h);
				} else if (how == 2 && n % 8 == 0) {
					[be fillBuffer:b range:NSMakeRange(ty * rowBytes, rowBytes * 8) value:n];
					memset(buffer + ty * rowBytes, n, rowBytes * 8 > size - ty * rowBytes ? size - ty * rowBytes : rowBytes * 8);
				} else {
					[be copyFromTexture:t[fi] sourceSlice:0 sourceLevel:0 sourceOrigin:fo sourceSize:s toTexture:t[ti] destinationSlice:0 destinationLevel:0 destinationOrigin:to];
					cpuCopy(cpu[ti], tx, ty, cpu[fi], fx, fy, w, h);
				}
				if (how == 3) lx = tx, ly = ty, li = ti, lw = w, lh = h;
				if (n % 67 == 66) [be endEncoding], be = [cb blitCommandEncoder];
			}
			[be endEncoding], be = [cb blitCommandEncoder];
			for (int i = 0; i < kImages; i++)
				[be copyFromTexture:t[i] sourceSlice:0 sourceLevel:0 sourceOrigin:zero sourceSize:whole toBuffer:out[i] destinationOffset:0 destinationBytesPerRow:rowBytes destinationBytesPerImage:size];
			[be endEncoding];
			ce = [cb computeCommandEncoder], [ce setComputePipelineState:turn];
			for (int i = 0; i < kImages; i++) [ce setBuffer:out[i] offset:0 atIndex:0], [ce dispatchThreads:MTLSizeMake(size / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
			[ce endEncoding], [cb commit], [cb waitUntilCompleted];
			failed += cb.status != MTLCommandBufferStatusCompleted;
			if (cb.error) printf("     %s\n", cb.error.localizedDescription.UTF8String);
			for (int i = 0; i < kImages; i++) for (size_t k = 0; k < size / 4; k++) wrong += ((uint32_t *)out[i].contents)[k] != ((uint32_t *)cpu[i])[k] * 1664525u + 1013904223u;
			if (mix == Buffers) wrong += memcmp(b.contents, buffer, size) != 0;
			for (int i = 0; i < kImages; i++) if (!(heap && i == 1)) free(cpu[i]);
			free(buffer);
		}
		ran++;
		if (wrong || failed) bad++, printf("FAIL %s, %s: %zu words wrong, %zu command buffers failed\n", kFormats[f].name, kMixNames[mix], wrong, failed);
	}
	printf("blit-regions-probe: %d of %d cases wrong on %s\n", bad, ran, device.name.UTF8String);
	return bad != 0;
} }
