// copy-gaps-probe: a copy writes its own bytes and none beside them.
//   clang -fobjc-arc -framework Foundation -framework Metal test/copy-gaps-probe.m -o copy-gaps-probe && ./copy-gaps-probe
// Texture to buffer: the bytes between rows and images stay. Narrow formats at odd origins: the pixels beside a region stay. A managed
// texture or buffer the GPU wrote and the CPU then writes in part: the GPU's bytes between the CPU's stay. Textures answer the storage
// mode they were made with. 0 failures on an M5.
#import <Metal/Metal.h>
static int bad, ran;
static void check(BOOL ok, NSString *what) { ran++; if (!ok) bad++, printf("FAILED %s\n", what.UTF8String); }
static uint8_t at(size_t i) { return (uint8_t)(i * 167 + (i >> 8) * 13 + 1) | 1; }   // (never 0)

int main(void) { @autoreleasepool {
	id<MTLDevice> d = MTLCreateSystemDefaultDevice();
	id<MTLCommandQueue> q = [d newCommandQueue];
	const struct { MTLPixelFormat format; int bytes; } formats[] = { { MTLPixelFormatR8Unorm, 1 }, { MTLPixelFormatRG8Unorm, 2 }, { MTLPixelFormatRGBA8Unorm, 4 }, { MTLPixelFormatRGBA32Uint, 16 } };
	const MTLStorageMode modes[] = { MTLStorageModeShared, MTLStorageModeManaged, MTLStorageModePrivate };
	const MTLTextureType types[] = { MTLTextureType1D, MTLTextureType2D, MTLTextureType2DArray, MTLTextureType3D };
	enum { W = 37, H = 23, D = 3, N = 1 << 18 };
	id<MTLBuffer> source = [d newBufferWithLength:N options:0];
	for (size_t i = 0; i < N; i++) ((uint8_t *)source.contents)[i] = at(i);
	const uint8_t *src = source.contents;
	for (int f = 0; f < 4; f++) for (int m = 0; m < 3; m++) for (int y = 0; y < 4; y++) @autoreleasepool {
		const int bpp = formats[f].bytes, oneD = !y, deep = types[y] == MTLTextureType3D, high = oneD ? 1 : H;
		MTLTextureDescriptor *t = [MTLTextureDescriptor new];
		t.textureType = types[y], t.pixelFormat = formats[f].format, t.storageMode = modes[m], t.width = W, t.height = high, t.depth = deep ? D : 1;
		t.arrayLength = types[y] == MTLTextureType2DArray ? D : 1, t.usage = MTLTextureUsageShaderRead;
		id<MTLTexture> texture = [d newTextureWithDescriptor:t];
		NSString *name = [NSString stringWithFormat:@"%d-byte texture type %d mode %d", bpp, (int)types[y], (int)modes[m]];
		check(texture.storageMode == modes[m], [name stringByAppendingFormat:@": says mode %d", (int)texture.storageMode]);
		const int slice = t.arrayLength - 1, z = deep, depth = deep ? 2 : 1, x0 = 3, y0 = oneD ? 0 : 5, w = 11, h = oneD ? 1 : 9, offset = 48;
		// what the texture should hold, image after image, tight rows
		const size_t row = W * bpp, image = row * high, whole = image * (deep ? D : 1);
		uint8_t *want = malloc(whole);
		memcpy(want, src + 4096, whole);
		id<MTLCommandBuffer> cb = [q commandBuffer];
		id<MTLBlitCommandEncoder> e = [cb blitCommandEncoder];
		[e copyFromBuffer:source sourceOffset:4096 sourceBytesPerRow:row sourceBytesPerImage:image sourceSize:MTLSizeMake(W, high, deep ? D : 1) toTexture:texture destinationSlice:slice destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
		// a region by the GPU, rows apart in the buffer
		const size_t apart = w * bpp + 3 * bpp, images = apart * h + (deep ? 2 * apart : 0);
		[e copyFromBuffer:source sourceOffset:offset sourceBytesPerRow:apart sourceBytesPerImage:images sourceSize:MTLSizeMake(w, h, depth) toTexture:texture destinationSlice:slice destinationLevel:0 destinationOrigin:MTLOriginMake(x0, y0, z)];
		for (int k = 0; k < depth; k++) for (int j = 0; j < h; j++) memcpy(want + (z + k) * image + (y0 + j) * row + x0 * bpp, src + offset + k * images + j * apart, w * bpp);
		[e endEncoding]; [cb commit]; [cb waitUntilCompleted];
		if (modes[m] != MTLStorageModePrivate) {   // another by the CPU, beside it
			const int x1 = 17, y1 = oneD ? 0 : 7;
			[texture replaceRegion:MTLRegionMake3D(x1, y1, z, w, h, depth) mipmapLevel:0 slice:slice withBytes:src + 9000 bytesPerRow:apart bytesPerImage:images];
			for (int k = 0; k < depth; k++) for (int j = 0; j < h; j++) memcpy(want + (z + k) * image + (y1 + j) * row + x1 * bpp, src + 9000 + k * images + j * apart, w * bpp);
		}
		// back, whole and in part, into buffers full of 0xa5
		for (int private = 0; private < 2; private++) for (int part = 0; part < 2; part++) {
			const int cw = part ? w : W, ch = part ? h : high, cd = part ? depth : deep ? D : 1, cx = part ? x0 : 0, cy = part ? y0 : 0, cz = part ? z : 0;
			const size_t r = cw * bpp + 5 * bpp, im = r * ch + (deep ? r : 0), n = offset + im * cd + 64 & ~(size_t)3;
			id<MTLBuffer> to = [d newBufferWithLength:n options:private ? MTLResourceStorageModePrivate : 0], back = private ? [d newBufferWithLength:n options:0] : to;
			cb = [q commandBuffer], e = [cb blitCommandEncoder];
			[e fillBuffer:to range:NSMakeRange(0, n) value:0xa5];
			[e copyFromTexture:texture sourceSlice:slice sourceLevel:0 sourceOrigin:MTLOriginMake(cx, cy, cz) sourceSize:MTLSizeMake(cw, ch, cd) toBuffer:to destinationOffset:offset destinationBytesPerRow:oneD ? cw * bpp : r destinationBytesPerImage:oneD ? cw * bpp : im];
			if (private) [e copyFromBuffer:to sourceOffset:0 toBuffer:back destinationOffset:0 size:n];
			[e endEncoding]; [cb commit]; [cb waitUntilCompleted];
			uint8_t *expect = malloc(n); memset(expect, 0xa5, n);
			for (int k = 0; k < cd; k++) for (int j = 0; j < ch; j++) memcpy(expect + offset + k * im + j * r, want + (cz + k) * image + (cy + j) * row + cx * bpp, cw * bpp);
			size_t wrong = 0, first = 0;
			for (size_t i = 0; i < n; i++) if (expect[i] != ((uint8_t *)back.contents)[i] && !wrong++) first = i;
			check(!wrong, [name stringByAppendingFormat:@" to a %s buffer, %s: %zu bytes wrong, the first at %zu of %zu: %02x, not %02x", private ? "private" : "shared", part ? "in part" : "whole", wrong, first, n, ((uint8_t *)back.contents)[first], expect[first]]);
			free(expect);
		}
		free(want);
	}
	// a managed buffer the GPU fills, then two ranges by the CPU, at 4-byte and odd offsets
	for (int odd = 0; odd < 2; odd++) @autoreleasepool {
		id<MTLBuffer> b = [d newBufferWithLength:4096 options:MTLResourceStorageModeManaged];
		memset(b.contents, 0x11, 4096); [b didModifyRange:NSMakeRange(0, 4096)];
		id<MTLCommandBuffer> cb = [q commandBuffer]; id<MTLBlitCommandEncoder> e = [cb blitCommandEncoder];
		[e copyFromBuffer:source sourceOffset:0 toBuffer:b destinationOffset:0 size:4096]; [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
		const NSRange a = { 256 + odd, 100 + odd }, c = { 1024 + odd, 64 };
		memset(b.contents + a.location, 0x22, a.length); [b didModifyRange:a];
		memset(b.contents + c.location, 0x33, c.length); [b didModifyRange:c];
		id<MTLBuffer> back = [d newBufferWithLength:4096 options:0];
		cb = [q commandBuffer], e = [cb blitCommandEncoder];
		[e copyFromBuffer:b sourceOffset:0 toBuffer:back destinationOffset:0 size:4096]; [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
		int wrong = 0;
		for (size_t i = 0; i < 4096; i++) wrong += ((uint8_t *)back.contents)[i] != (NSLocationInRange(i, a) ? 0x22 : NSLocationInRange(i, c) ? 0x33 : src[i]);
		check(!wrong, [NSString stringWithFormat:@"managed buffer, %s ranges: %d bytes wrong", odd ? "odd" : "aligned", wrong]);
	}
	printf("%s: %d checks, %d failures\n", d.name.UTF8String, ran, bad);
	return bad != 0;
} }
