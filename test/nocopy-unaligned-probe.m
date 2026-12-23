// newBufferWithBytesNoCopy: of memory that does not start on a page (llama.cpp's tensors in malloc's): the GPU reads and writes the caller's
// memory, not a copy of it, and nothing beside it. Checked on the card.
//
//   clang -fobjc-arc -O2 test/nocopy-unaligned-probe.m -framework Foundation -framework Metal -framework IOKit -o /tmp/nocopy-unaligned-probe
//   RDNA4_TEST_DRIVER=<bundle>/Contents/MacOS/AMDRadeonRDNA4MTLDriver /tmp/nocopy-unaligned-probe
// RDNA4_TEST_DRIVER names the driver executable to load by path; without it the probe runs on Metal's default device.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <IOKit/IOKitLib.h>
#include <dlfcn.h>
#include <objc/runtime.h>
#include <sys/mman.h>
#include <sys/stat.h>

@protocol ProbeDevice <MTLDevice>
- (instancetype)initNativeWithAcceleratorPort:(io_service_t)service;
@end

static id<MTLDevice> openDevice(void)
{
	const char *path = getenv("RDNA4_TEST_DRIVER");
	if (!path)
		return MTLCreateSystemDefaultDevice();
	if (!dlopen(path, RTLD_NOW | RTLD_LOCAL)) {
		fprintf(stderr, "load: %s\n", dlerror());
		return nil;
	}
	Class cls = NSClassFromString(@"RDNA4MTLDevice");
	const char *loadedImage = cls ? class_getImageName(cls) : NULL;
	struct stat requested, loaded;
	if (!loadedImage || stat(path, &requested) || stat(loadedImage, &loaded) || requested.st_dev != loaded.st_dev ||
	    requested.st_ino != loaded.st_ino) {
		fprintf(stderr, "the device class did not come from the requested executable\n");
		return nil;
	}
	io_service_t service = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("RDNA4Accelerator"));
	if (!service) {
		fprintf(stderr, "no RDNA4 accelerator service\n");
		return nil;
	}
	id<MTLDevice> device = [(id<ProbeDevice>)[cls alloc] initNativeWithAcceleratorPort:service];
	IOObjectRelease(service);
	return device;
}

static id<MTLDevice> device;
static id<MTLCommandQueue> queue;
static int cases, failed;

static bool blit(id<MTLBuffer> from, id<MTLBuffer> to, NSUInteger length)
{
	id<MTLCommandBuffer> cb = [queue commandBuffer];
	id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
	[b copyFromBuffer:from sourceOffset:0 toBuffer:to destinationOffset:0 size:length];
	[b endEncoding];
	[cb commit];
	[cb waitUntilCompleted];
	return cb.status == MTLCommandBufferStatusCompleted;
}

int main(void)
{
	alarm(35);
	@autoreleasepool {
		device = openDevice();
		queue = [device newCommandQueue];
		if (!queue)
			return 2;
		const size_t page = 4096, room = 257u << 20;
		uint8_t *m = mmap(NULL, room, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
		if (m == MAP_FAILED)
			return 2;
		const struct { size_t at, length; } spans[] = {{page, 65536}, {64, 65536}, {page + 32, 5000}, {page - 16, 32}, {3 * page + 4080, 20u << 20},
		                                                      {64, 256u << 20}};   // (the last: on more pages than one import takes)
		for (size_t i = 0; i < sizeof spans / sizeof *spans; i++) {
			const size_t at = spans[i].at, length = spans[i].length, used = MIN(at + length + 2 * page, room);
			for (size_t k = 0; k < used; k++)
				m[k] = (uint8_t)(k * 31 + (k >> 8) * 7 + i);
			id<MTLBuffer> caller = [device newBufferWithBytesNoCopy:m + at length:length options:MTLResourceStorageModeShared deallocator:nil];
			id<MTLBuffer> card = [device newBufferWithLength:length options:MTLResourceStorageModePrivate];
			id<MTLBuffer> back = [device newBufferWithLength:length options:MTLResourceStorageModeShared];
			bool ok = caller && card && back && caller.contents == m + at && blit(caller, card, length) && blit(card, back, length) &&
			          !memcmp(back.contents, m + at, length);
			uint8_t *w = back.contents;
			for (size_t k = 0; ok && k < length; k++)
				w[k] = (uint8_t)~w[k];
			ok = ok && blit(back, card, length) && blit(card, caller, length);
			for (size_t k = 0; ok && k < used; k++) {
				const uint8_t was = (uint8_t)(k * 31 + (k >> 8) * 7 + i);
				ok = m[k] == (k >= at && k < at + length ? (uint8_t)~was : was);
			}
			printf("%s %zu bytes, %zu into a page: read, written, nothing beside them\n", ok ? "ok  " : "FAIL", length, at % page);
			cases++, failed += !ok;
		}
		// A texture over such a buffer: its rows start 64 bytes into a page, which no T# can say
		{
			const NSUInteger row = 1024, height = 16;
			for (size_t k = 0; k < 16 * page; k++)
				m[k] = (uint8_t)(k * 31 + (k >> 8) * 7);
			id<MTLBuffer> caller = [device newBufferWithBytesNoCopy:m + page + 64 length:row * height options:MTLResourceStorageModeShared deallocator:nil];
			id<MTLBuffer> back = [device newBufferWithLength:row * height options:MTLResourceStorageModeShared];
			MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:row / 4 height:height mipmapped:NO];
			d.storageMode = MTLStorageModeShared;
			d.usage = MTLTextureUsageShaderRead;
			id<MTLTexture> t = [caller newTextureWithDescriptor:d offset:0 bytesPerRow:row];
			bool ok = t && back;
			if (ok) {
				id<MTLCommandBuffer> cb = [queue commandBuffer];
				id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
				[b copyFromTexture:t sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(row / 4, height, 1)
				          toBuffer:back destinationOffset:0 destinationBytesPerRow:row destinationBytesPerImage:row * height];
				[b endEncoding];
				[cb commit];
				[cb waitUntilCompleted];
				ok = cb.status == MTLCommandBufferStatusCompleted && !memcmp(back.contents, m + page + 64, row * height);
			}
			printf("%s a texture over a buffer 64 bytes into a page\n", ok ? "ok  " : "FAIL");
			cases++, failed += !ok;
		}
		printf("%d of %d cases wrong\n", failed, cases);
	}
	return failed ? 1 : 0;
}
