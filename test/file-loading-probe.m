// Metal's file loading (MTLIO): files, plain and compressed, into buffers, textures and the CPU's memory, with events, barriers, status, cancelling
// and both kinds of queue, checked byte by byte, textures by reading them on the GPU. SHOW=1 says how a texture differs. (An M5, macOS 26.5,
// gets one case wrong on each queue: a private texture from an uncompressed file.)
//   clang -fobjc-arc -framework Metal -framework Foundation test/file-loading-probe.m -o file-loading-probe
#import <Metal/Metal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { SIZE = 3 << 20, W = 512, H = 256 };   // the texture's texels are 4 bytes
static int cases, wrong;
static void check(BOOL ok, const char *what, NSError *error)
{
	cases++, wrong += !ok;
	printf("%s %s %s\n", ok ? "ok  " : "BAD ", what, error.localizedDescription.UTF8String ?: "");
}

int main(void) { @autoreleasepool {
	id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
	id<MTLCommandQueue> queue = [dev newCommandQueue];
	NSMutableData *data = [NSMutableData dataWithLength:SIZE];
	uint8_t *want = data.mutableBytes;
	srandom(3);
	for (int i = 0; i < SIZE; i++)
		want[i] = i % 7 ? i >> 9 : random();   // (some of it compresses)
	NSString *dir = [NSTemporaryDirectory() stringByAppendingPathComponent:[NSString stringWithFormat:@"file-loading-probe-%d", getpid()]];
	[[NSFileManager defaultManager] createDirectoryAtPath:dir withIntermediateDirectories:YES attributes:nil error:nil];
	NSString *plain = [dir stringByAppendingPathComponent:@"plain"];
	[data writeToFile:plain atomically:NO];

	for (int type = 0; type < 2; type++) {
		MTLIOCommandQueueDescriptor *qd = [MTLIOCommandQueueDescriptor new];
		qd.type = type ? MTLIOCommandQueueTypeSerial : MTLIOCommandQueueTypeConcurrent, qd.priority = type ? MTLIOPriorityHigh : MTLIOPriorityNormal;
		NSError *error = nil;
		id<MTLIOCommandQueue> io = [dev newIOCommandQueueWithDescriptor:qd error:&error];
		check(io != nil, type ? "a serial queue" : "a concurrent queue", error);
		if (!io)
			continue;
		static const struct { const char *name; int method; } kFiles[] = { { "plain", -1 }, { "zlib", MTLIOCompressionMethodZlib }, { "LZFSE", MTLIOCompressionMethodLZFSE },
			{ "LZ4", MTLIOCompressionMethodLZ4 }, { "LZMA", MTLIOCompressionMethodLZMA }, { "LZBitmap", MTLIOCompressionMethodLZBitmap } };
		for (int k = 0; k < 6; k++) {
			char name[200];
			NSString *path = plain;
			id<MTLIOFileHandle> file;
			error = nil;
			if (kFiles[k].method >= 0) {
				path = [dir stringByAppendingPathComponent:@(kFiles[k].name)];
				MTLIOCompressionContext c = MTLIOCreateCompressionContext(path.fileSystemRepresentation, (MTLIOCompressionMethod)kFiles[k].method, MTLIOCompressionContextDefaultChunkSize());
				if (!c) {
					check(NO, kFiles[k].name, nil);
					continue;
				}
				MTLIOCompressionContextAppendData(c, want, SIZE);
				MTLIOFlushAndDestroyCompressionContext(c);
				file = [dev newIOFileHandleWithURL:[NSURL fileURLWithPath:path] compressionMethod:(MTLIOCompressionMethod)kFiles[k].method error:&error];
			} else {
				file = [dev newIOFileHandleWithURL:[NSURL fileURLWithPath:path] error:&error];
			}
			if (!file) {
				check(NO, kFiles[k].name, error);
				continue;
			}
			static const MTLResourceOptions kModes[] = { MTLResourceStorageModeShared, MTLResourceStorageModePrivate, MTLResourceStorageModeManaged };
			for (int mode = 0; mode < 3; mode++) {
				if (kModes[mode] == MTLResourceStorageModeManaged && dev.hasUnifiedMemory)
					continue;
				id<MTLBuffer> to = [dev newBufferWithLength:SIZE + 8192 options:kModes[mode]], back = [dev newBufferWithLength:SIZE + 8192 options:0];
				MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Uint width:W height:H mipmapped:NO];
				td.storageMode = mode == 0 && !dev.hasUnifiedMemory ? MTLStorageModeManaged : (MTLStorageMode)(kModes[mode] >> MTLResourceStorageModeShift);
				id<MTLTexture> image = [dev newTextureWithDescriptor:td];
				id<MTLBuffer> texels = [dev newBufferWithLength:W * H * 4 options:0], status = [dev newBufferWithLength:16 options:0];
				uint8_t *bytes = calloc(1, 100000);
				id<MTLSharedEvent> event = [dev newSharedEvent];

				id<MTLIOCommandBuffer> cb = [io commandBuffer];
				cb.label = @"loads";
				__block int handled = 0;
				dispatch_semaphore_t done = dispatch_semaphore_create(0);
				[cb addCompletedHandler:^(id<MTLIOCommandBuffer> c) { handled = c.status == MTLIOStatusComplete, dispatch_semaphore_signal(done); }];
				[cb loadBuffer:to offset:4096 size:SIZE - 1000 sourceHandle:file sourceHandleOffset:1000];
				[cb addBarrier];
				[cb loadBuffer:to offset:4096 + 8192 size:777 sourceHandle:file sourceHandleOffset:0];
				[cb loadTexture:image slice:0 level:0 size:MTLSizeMake(W, H, 1) sourceBytesPerRow:W * 4 sourceBytesPerImage:W * H * 4 destinationOrigin:MTLOriginMake(0, 0, 0)
				   sourceHandle:file sourceHandleOffset:65536];
				[cb loadBytes:bytes size:100000 sourceHandle:file sourceHandleOffset:12345];
				[cb copyStatusToBuffer:status offset:8];
				[cb signalEvent:event value:5];
				[cb commit];

				id<MTLCommandBuffer> gpu = [queue commandBuffer];   // (the GPU waits for the loads by itself)
				[gpu encodeWaitForEvent:event value:5];
				id<MTLBlitCommandEncoder> b = [gpu blitCommandEncoder];
				[b copyFromBuffer:to sourceOffset:0 toBuffer:back destinationOffset:0 size:back.length];
				[b copyFromTexture:image sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(W, H, 1) toBuffer:texels destinationOffset:0
				    destinationBytesPerRow:W * 4 destinationBytesPerImage:W * H * 4];
				[b endEncoding];
				[gpu commit];
				[gpu waitUntilCompleted];
				[cb waitUntilCompleted];
				dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC));

				const uint8_t *got = back.contents;
				const BOOL buffer = !memcmp(got + 4096, want + 1000, 8192) && !memcmp(got + 12288, want, 777) &&
				                    !memcmp(got + 12288 + 777, want + 1000 + 8192 + 777, SIZE - 1000 - 8192 - 777);
				const BOOL texture = !memcmp(texels.contents, want + 65536, W * H * 4), memory = !memcmp(bytes, want + 12345, 100000);
				uint64_t say;
				memcpy(&say, (uint8_t *)status.contents + 8, 8);
				const BOOL other = cb.status == MTLIOStatusComplete && handled && say == MTLIOStatusComplete && event.signaledValue == 5 && !cb.error;
				snprintf(name, sizeof name, "%s, %s: buffer %d, texture %d, bytes %d, status and event %d", kFiles[k].name, mode == 0 ? "shared" : mode == 1 ? "private" : "managed", buffer, texture, memory, other);
				check(buffer && texture && memory && other, name, cb.error ?: gpu.error);
				if (!texture && getenv("SHOW")) {
					const uint8_t *t = texels.contents;
					int first = -1, bad = 0, zero = 0, last = 0;
					for (int i = 0; i < W * H * 4; i++)
						if (t[i] != want[65536 + i]) { if (first < 0) first = i; last = i, bad++, zero += !t[i]; }
					printf("      %d bytes differ, %d of them 0, from %d to %d\n", bad, zero, first, last);
					id<MTLCommandBuffer> again = [queue commandBuffer];
					b = [again blitCommandEncoder];
					[b copyFromTexture:image sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(W, H, 1) toBuffer:texels destinationOffset:0
					    destinationBytesPerRow:W * 4 destinationBytesPerImage:W * H * 4];
					[b endEncoding], [again commit], [again waitUntilCompleted];
					printf("      read again: %s\n", memcmp(texels.contents, want + 65536, W * H * 4) ? "wrong" : "right");
				}
				free(bytes);
			}
		}

		// past the file's end: an error, and the queue goes on
		id<MTLIOFileHandle> file = [dev newIOFileHandleWithURL:[NSURL fileURLWithPath:plain] error:nil];
		id<MTLBuffer> to = [dev newBufferWithLength:65536 options:0];
		id<MTLIOCommandBuffer> late = [io commandBuffer];
		[late loadBuffer:to offset:0 size:65536 sourceHandle:file sourceHandleOffset:SIZE - 100];
		[late commit], [late waitUntilCompleted];
		printf("      past the end of the file: status %ld, %s\n", (long)late.status, late.error.localizedDescription.UTF8String ?: "no error");
		// cancelled while it waits for an event, then one that runs
		id<MTLSharedEvent> never = [dev newSharedEvent];
		id<MTLIOCommandBuffer> held = [io commandBufferWithUnretainedReferences];
		[held waitForEvent:never value:1];
		[held loadBuffer:to offset:0 size:4096 sourceHandle:file sourceHandleOffset:0];
		[held commit];
		[held tryCancel];
		never.signaledValue = 1;
		[held waitUntilCompleted];
		check(held.status == MTLIOStatusCancelled || held.status == MTLIOStatusComplete, "cancelled, or done before", nil);
		id<MTLIOCommandBuffer> next = [io commandBuffer];
		[next loadBuffer:to offset:0 size:4096 sourceHandle:file sourceHandleOffset:0];
		[next enqueue], [io enqueueBarrier], [next commit], [next waitUntilCompleted];
		check(next.status == MTLIOStatusComplete && !memcmp(to.contents, want, 4096), "the one after it", next.error);
	}
	[[NSFileManager defaultManager] removeItemAtPath:dir error:nil];
	printf("file-loading-probe: %d of %d cases wrong on %s\n", wrong, cases, dev.name.UTF8String);
	return wrong != 0;
} }
