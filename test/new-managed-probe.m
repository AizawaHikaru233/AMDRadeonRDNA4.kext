// New managed textures and buffers written by one queue and read by another that was committed before and waits for an event: what was written,
// or the zeros a new resource starts with, uploaded late? Exit 1 when a case is wrong.
//   clang -fobjc-arc -framework Metal -framework Foundation test/new-managed-probe.m -o new-managed-probe
#import <Metal/Metal.h>
int main(void) { @autoreleasepool {
	id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
	id<MTLCommandQueue> qa = [dev newCommandQueue], qb = [dev newCommandQueue];
	enum { B = 512 * 256 * 4 };
	for (int k = 0; k < 8; k++) { @autoreleasepool {
		id<MTLBuffer> from = [dev newBufferWithLength:B options:0], back = [dev newBufferWithLength:B options:0];
		memset(from.contents, 0x10 + k, B);
		MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Uint width:512 height:256 mipmapped:NO];
		td.storageMode = MTLStorageModeManaged;
		id<MTLTexture> t = [dev newTextureWithDescriptor:td];
		id<MTLCommandBuffer> a = [qa commandBuffer];
		id<MTLBlitCommandEncoder> e = [a blitCommandEncoder];
		[e copyFromBuffer:from sourceOffset:0 sourceBytesPerRow:2048 sourceBytesPerImage:B sourceSize:MTLSizeMake(512, 256, 1) toTexture:t destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
		if (k & 1) [e synchronizeResource:t];
		[e endEncoding], [a commit], [a waitUntilCompleted];
		id<MTLCommandBuffer> b = [qb commandBuffer];
		e = [b blitCommandEncoder];
		[e copyFromTexture:t sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(512, 256, 1) toBuffer:back destinationOffset:0 destinationBytesPerRow:2048 destinationBytesPerImage:B];
		[e endEncoding], [b commit], [b waitUntilCompleted];
		printf("%d%s: wrote %02x, read %02x\n", k, k & 1 ? " synchronized" : "", 0x10 + k, ((uint8_t *)back.contents)[4000]);
	} }
	// The same, while a third queue is busy and commits after the texture is made, before it is written: with an event, then without
	NSString *src = @"kernel void slow(device uint *o [[buffer(0)]], uint i [[thread_position_in_grid]]) { uint x = i; for (uint k = 0; k < 60000; k++) x = x * 1664525u + (x >> 7) + k; o[i] = x; }";
	id<MTLComputePipelineState> slow = [dev newComputePipelineStateWithFunction:[[dev newLibraryWithSource:src options:nil error:nil] newFunctionWithName:@"slow"] error:nil];
	id<MTLBuffer> junk = [dev newBufferWithLength:1 << 20 options:MTLResourceStorageModePrivate];
	int wrong = 0;
	for (int k = 0; k < 24; k++) { @autoreleasepool {
		const BOOL event = k & 1, buffer = k & 2;
		id<MTLBuffer> from = [dev newBufferWithLength:B options:0], back = [dev newBufferWithLength:B options:0];
		memset(from.contents, 0x40 + k, B);
		MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Uint width:512 height:256 mipmapped:NO];
		td.storageMode = MTLStorageModeManaged;
		id<MTLCommandBuffer> busy = [qb commandBuffer];
		id<MTLComputeCommandEncoder> c = [busy computeCommandEncoder];
		[c setComputePipelineState:slow], [c setBuffer:junk offset:0 atIndex:0], [c dispatchThreads:MTLSizeMake(1 << 18, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)], [c endEncoding], [busy commit];
		id<MTLTexture> t = buffer ? nil : [dev newTextureWithDescriptor:td];
		id<MTLBuffer> m = buffer ? [dev newBufferWithLength:B options:MTLResourceStorageModeManaged] : nil;
		id<MTLSharedEvent> written = [dev newSharedEvent];
		id<MTLCommandBuffer> b = [qb commandBuffer];   // (the reader, or work that has nothing to do with it)
		if (event) [b encodeWaitForEvent:written value:1];
		id<MTLBlitCommandEncoder> e = [b blitCommandEncoder];
		if (!event) [e fillBuffer:junk range:NSMakeRange(0, 4096) value:1];
		else if (buffer) [e copyFromBuffer:m sourceOffset:0 toBuffer:back destinationOffset:0 size:B];
		else [e copyFromTexture:t sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(512, 256, 1) toBuffer:back destinationOffset:0 destinationBytesPerRow:2048 destinationBytesPerImage:B];
		[e endEncoding], [b commit];
		id<MTLCommandBuffer> a = [qa commandBuffer];
		e = [a blitCommandEncoder];
		if (buffer) [e copyFromBuffer:from sourceOffset:0 toBuffer:m destinationOffset:0 size:B];
		else [e copyFromBuffer:from sourceOffset:0 sourceBytesPerRow:2048 sourceBytesPerImage:B sourceSize:MTLSizeMake(512, 256, 1) toTexture:t destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
		[e endEncoding];
		if (event) [a encodeSignalEvent:written value:1];
		[a commit], [a waitUntilCompleted], [b waitUntilCompleted];
		if (!event) {
			b = [qb commandBuffer], e = [b blitCommandEncoder];
			if (buffer) [e copyFromBuffer:m sourceOffset:0 toBuffer:back destinationOffset:0 size:B];
			else [e copyFromTexture:t sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(512, 256, 1) toBuffer:back destinationOffset:0 destinationBytesPerRow:2048 destinationBytesPerImage:B];
			[e endEncoding], [b commit], [b waitUntilCompleted];
		}
		const uint8_t got = ((uint8_t *)back.contents)[4000];
		if (got != 0x40 + k) wrong++, printf("BAD  a new managed %s written by another queue, %s: read %02x, not %02x\n", buffer ? "buffer" : "texture", event ? "waited for" : "beside other work", got, 0x40 + k);
	} }
	printf("new-managed: %d of 24 wrong on %s\n", wrong, dev.name.UTF8String);
	return wrong != 0;
} }
