// setPurgeableState: answers the state a resource had: of buffers, textures and heaps. What lies in another's
// memory (a view, a heap's buffer, a texture over a buffer) has none and is never volatile (as an M5 answers; ours said "not volatile" always until 2026-12-31).
// clang -fobjc-arc -framework Metal -framework IOSurface -framework Foundation purgeable-probe.m -o purgeable-probe
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>

static int gWrong;

static void check(const char *what, id<MTLResource> set, id<MTLResource> ask, MTLPurgeableState then)
{
	const MTLPurgeableState all[] = {MTLPurgeableStateKeepCurrent, MTLPurgeableStateVolatile, MTLPurgeableStateEmpty, MTLPurgeableStateNonVolatile};
	NSMutableString *got = [NSMutableString string];
	BOOL ok = YES;
	for (int i = 0; i < 4; i++) {
		[set setPurgeableState:all[i]];
		const MTLPurgeableState now = [ask setPurgeableState:MTLPurgeableStateKeepCurrent];
		const MTLPurgeableState want = then || i == 0 ? MTLPurgeableStateNonVolatile : all[i];
		// Memory that is volatile may have been emptied in the meantime
		ok &= now == want || (want == MTLPurgeableStateVolatile && now == MTLPurgeableStateEmpty);
		[got appendFormat:@" %lu", (unsigned long)now];
	}
	gWrong += !ok;
	printf("%-26s%s%s\n", what, got.UTF8String, ok ? "" : "  WRONG");
}

int main(void)
{
	@autoreleasepool {
		id<MTLDevice> d = MTLCreateSystemDefaultDevice();
		id<MTLBuffer> shared = [d newBufferWithLength:1 << 20 options:0], private = [d newBufferWithLength:1 << 20 options:MTLResourceStorageModePrivate];
		MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:256 height:256 mipmapped:NO];
		td.usage = MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView;
		id<MTLTexture> texture = [d newTextureWithDescriptor:td], other = [d newTextureWithDescriptor:td];
		id<MTLTexture> view = [other newTextureViewWithPixelFormat:MTLPixelFormatBGRA8Unorm];
		td.storageMode = MTLStorageModeShared;
		id<MTLBuffer> under = [d newBufferWithLength:1 << 20 options:0];
		id<MTLTexture> over = [under newTextureWithDescriptor:td offset:0 bytesPerRow:1024];
		IOSurfaceRef surface = IOSurfaceCreate((__bridge CFDictionaryRef)@{(id)kIOSurfaceWidth : @256, (id)kIOSurfaceHeight : @256,
			(id)kIOSurfaceBytesPerElement : @4, (id)kIOSurfacePixelFormat : @((unsigned)'RGBA')});
		id<MTLTexture> onSurface = [d newTextureWithDescriptor:td iosurface:surface plane:0];
		MTLHeapDescriptor *hd = [MTLHeapDescriptor new];
		hd.size = 1 << 20, hd.storageMode = MTLStorageModePrivate;
		id<MTLHeap> heap = [d newHeapWithDescriptor:hd];
		id<MTLBuffer> piece = [heap newBufferWithLength:4096 options:MTLResourceStorageModePrivate];
		check("a shared buffer", shared, shared, 0);
		check("a private buffer", private, private, 0);
		check("a texture", texture, texture, 0);
		check("a heap", (id)heap, (id)heap, 0);
		check("a view", view, view, MTLPurgeableStateNonVolatile);
		check("a texture over a buffer", over, over, MTLPurgeableStateNonVolatile);
		check("a texture over a surface", onSurface, onSurface, 0);
		check("a heap's buffer", piece, piece, MTLPurgeableStateNonVolatile);
		check("a view, asked its texture", view, other, MTLPurgeableStateNonVolatile);
		check("a heap, asked its buffer", (id)heap, piece, MTLPurgeableStateNonVolatile);
		check("a buffer, asked another", shared, private, MTLPurgeableStateNonVolatile);
		printf("%d wrong on %s\n", gWrong, d.name.UTF8String);
		return gWrong != 0;
	}
}
