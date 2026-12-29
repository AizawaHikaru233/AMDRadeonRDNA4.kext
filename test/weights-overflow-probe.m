// A model file larger than the card's memory: `parts` buffers of 1 GiB made with newBufferWithBytesNoCopy: of a file mapped for reading only, as
// llama.cpp wraps its model. Where each part went (the card's memory or the Mac's), a checksum of every part by a kernel against the CPU's,
// how fast the card reads each, what stays free on the card, how long another queue's work waits meanwhile, and whether room given back
// is used again. Checked on the card.
//
//   clang -fobjc-arc -O2 test/weights-overflow-probe.m -framework Foundation -framework Metal -framework IOKit -o /tmp/weights-overflow-probe
//   RDNA4_TEST_DRIVER=<bundle>/Contents/MacOS/AMDRadeonRDNA4MTLDriver /tmp/weights-overflow-probe <parts, 1 to 15> [seconds]
// Go up in steps (1, 8, 15) and look at the desktop in between. With `seconds` the parts are kept that long at the end (300 at most), for
// another program to find little room. RDNA4_TEST_DRIVER names the driver executable to load by path; without it the
// probe runs on Metal's default device. The parts are mappings of one file of 1.25 GiB, 16 MiB apart, so that 15 GiB for the card take that much of
// the disk and of the Mac's memory once. The file has no name once it is open: it goes with the process, however that ends.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <IOKit/IOKitLib.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <objc/runtime.h>
#include <pthread.h>
#include <stdatomic.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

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

@interface NSObject (Placement)
- (BOOL)vram;   // the driver's own: the buffer is in the card's memory
@end

enum { kMaxParts = 15 };
static const size_t kPart = 1ull << 30, kStep = 16u << 20;
static const uint64_t kReserve = 1ull << 30, kSlack = 192u << 20;   // (what others may take meanwhile)
static const uint32_t kWords = (1ull << 30) / 4;

static NSString *const kSource = @"#include <metal_stdlib>\nusing namespace metal;\n"
"kernel void total(device const uint *in [[buffer(0)]], device atomic_uint *out [[buffer(1)]], uint i [[thread_position_in_grid]]) {"
" uint s = 0; for (uint k = i * 1024; k < i * 1024 + 1024; k++) s += in[k] * (2 * k + 1);"
" atomic_fetch_add_explicit(out, s, memory_order_relaxed); }\n";

static id<MTLDevice> device;
static id<MTLCommandQueue> queue;
static id<MTLComputePipelineState> total;
static int cases, wrong;
static atomic_bool watching;
static _Atomic double longest;

static double now(void) { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW) / 1e9; }

static void check(bool ok, NSString *what)
{
	cases++, wrong += !ok;
	printf("%s %s\n", ok ? "ok  " : "FAIL", what.UTF8String);
}

// What the accelerator says is free of the card's memory for buffers (sampled once a second); 0: it does not say.
static uint64_t vramFree(void)
{
	usleep(1100000);
	io_service_t service = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("RDNA4Accelerator"));
	NSDictionary *stats = service ? CFBridgingRelease(IORegistryEntryCreateCFProperty(service, CFSTR("PerformanceStatistics"), kCFAllocatorDefault, 0)) : nil;
	if (service)
		IOObjectRelease(service);
	return [stats[@"vramFreeBytes"] unsignedLongLongValue];
}

static uint32_t cpuTotal(const uint32_t *in)
{
	uint32_t s = 0;
	for (uint32_t k = 0; k < kWords; k++)
		s += in[k] * (2 * k + 1);
	return s;
}

// The kernel's checksum of a part; the fastest of `runs`, in GB/s. NO: the command buffer failed (and nothing more may be sent).
static BOOL gpuTotal(id<MTLBuffer> in, int runs, uint32_t *sum, double *rate)
{
	id<MTLBuffer> out = [device newBufferWithLength:4 options:MTLResourceStorageModeShared];
	*rate = 0;
	for (int r = 0; r < runs; r++) @autoreleasepool {   // (a command buffer keeps its buffers while it lives)
		*(uint32_t *)out.contents = 0;
		id<MTLCommandBuffer> cb = [queue commandBuffer];
		id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
		[e setComputePipelineState:total];
		[e setBuffer:in offset:0 atIndex:0];
		[e setBuffer:out offset:0 atIndex:1];
		[e dispatchThreads:MTLSizeMake(kWords / 1024, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
		[e endEncoding];
		const double from = now();
		[cb commit];
		[cb waitUntilCompleted];
		if (cb.status != MTLCommandBufferStatusCompleted) {
			printf("command buffer: %s\n", cb.error.localizedDescription.UTF8String);
			return NO;
		}
		*rate = MAX(*rate, kPart / (now() - from) / 1e9);
		*sum = *(uint32_t *)out.contents;
	}
	return YES;
}

// Another queue's small work every 5 ms, as a desktop's: the longest one took is kept.
static void *watch(void *unused)
{
	id<MTLCommandQueue> other = [device newCommandQueue];
	id<MTLBuffer> small = [device newBufferWithLength:4096 options:MTLResourceStorageModeShared];
	while (watching) {
		@autoreleasepool {
			const double from = now();
			id<MTLCommandBuffer> cb = [other commandBuffer];
			id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
			[b fillBuffer:small range:NSMakeRange(0, 4096) value:1];
			[b endEncoding];
			[cb commit];
			[cb waitUntilCompleted];
			longest = MAX(longest, now() - from);
		}
		usleep(5000);
	}
	return NULL;
}

static id<MTLBuffer> wrap(const void *at) { return [device newBufferWithBytesNoCopy:(void *)at length:kPart options:MTLResourceStorageModeShared deallocator:nil]; }

int main(int argc, char **argv)
{
	const int parts = argc > 1 ? atoi(argv[1]) : 1;
	if (parts < 1 || parts > kMaxParts)
		return fprintf(stderr, "parts: 1 to %d\n", kMaxParts), 2;
	const int hold = argc > 2 ? MIN(MAX(atoi(argv[2]), 0), 300) : 0;
	alarm(38 + hold);
	setvbuf(stdout, NULL, _IOLBF, 0);
	@autoreleasepool {
		device = openDevice();
		queue = [device newCommandQueue];
		NSError *error = nil;
		id<MTLLibrary> library = [device newLibraryWithSource:kSource options:nil error:&error];
		total = library ? [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"total"] error:&error] : nil;
		if (!queue || !total)
			return fprintf(stderr, "no device or kernel: %s\n", error.localizedDescription.UTF8String), 2;

		// The file: every word its own place's, so that a part read at another's place gives another sum
		char path[1024];
		snprintf(path, sizeof path, "%s/weights-overflow.XXXXXX", NSTemporaryDirectory().fileSystemRepresentation);
		const int fd = mkstemp(path);
		if (fd < 0)
			return perror(path), 2;
		unlink(path);
		uint32_t *piece = malloc(kStep);
		const size_t steps = kPart / kStep + kMaxParts;
		for (size_t s = 0; s < steps; s++) {
			for (size_t k = 0; k < kStep / 4; k++)
				piece[k] = (uint32_t)(s * (kStep / 4) + k) * 2654435761u ^ (uint32_t)(s * 40503);
			if (write(fd, piece, kStep) != (ssize_t)kStep)
				return perror("write"), 2;
		}
		free(piece);

		const uint64_t before = vramFree();
		printf("recommendedMaxWorkingSetSize %.2f GiB, free on the card before %.2f GiB\n", device.recommendedMaxWorkingSetSize / 0x1p30, before / 0x1p30);
		pthread_t watcher;
		watching = true;
		pthread_create(&watcher, NULL, watch, NULL);
		sleep(1);
		const double idle = longest;
		longest = 0;

		const uint32_t *file[kMaxParts];
		NSMutableArray<id<MTLBuffer>> *buffers = [NSMutableArray array];
		const double from = now();
		for (int p = 0; p < parts; p++) @autoreleasepool {
			file[p] = mmap(NULL, kPart, PROT_READ, MAP_SHARED, fd, (off_t)(p * kStep));
			id<MTLBuffer> b = file[p] == MAP_FAILED ? nil : wrap(file[p]);
			if (!b)
				break;
			[buffers addObject:b];
		}
		const double took = now() - from, during = longest;
		watching = false;
		pthread_join(watcher, NULL);
		check((int)buffers.count == parts, [NSString stringWithFormat:@"%d parts of 1 GiB wrapped", parts]);
		if ((int)buffers.count != parts)
			goto end;
		int onCard = 0, firstOnCard = -1, firstInHost = -1;
		for (int p = 0; p < parts; p++) @autoreleasepool {
			const BOOL card = [(NSObject *)buffers[p] vram];
			onCard += card;
			if (card && firstOnCard < 0)
				firstOnCard = p;
			if (!card && firstInHost < 0)
				firstInHost = p;
		}
		const uint64_t after = vramFree();
		printf("wrapped in %.2f s: %d GiB in the card's memory, %d GiB in the Mac's; free on the card after %.2f GiB\n", took, onCard, parts - onCard, after / 0x1p30);
		printf("another queue's work took %.1f ms at most before, %.1f ms while the parts were wrapped\n", idle * 1e3, during * 1e3);
		if (onCard)
			check(after + kSlack >= kReserve, @"1 GiB of the card's memory left for the others");

		for (int p = 0; p < parts; p++) @autoreleasepool {
			uint32_t sum = 0;
			double rate;
			if (!gpuTotal(buffers[p], 3, &sum, &rate)) {
				check(false, @"a part's checksum");
				goto end;
			}
			check(sum == cpuTotal(file[p]) && buffers[p].contents == file[p],
			      [NSString stringWithFormat:@"part %d, in the %s memory: read at %.1f GB/s", p, [(NSObject *)buffers[p] vram] ? "card's" : "Mac's", rate]);
		}

		// One of the card's parts given back: one that found no room there finds it now
		if (firstOnCard >= 0 && firstInHost >= 0) {
			@autoreleasepool { buffers[firstOnCard] = (id<MTLBuffer>)[NSNull null]; buffers[firstOnCard + 1] = (id<MTLBuffer>)[NSNull null]; }
			id<MTLBuffer> again = wrap(file[firstInHost]);
			uint32_t sum = 0;
			double rate = 0;
			const BOOL ran = again && gpuTotal(again, 3, &sum, &rate);
			check(ran && [(NSObject *)again vram] && sum == cpuTotal(file[firstInHost]),
			      [NSString stringWithFormat:@"part %d wrapped again after part %d and the next were released: in the %s memory, %.1f GB/s", firstInHost, firstOnCard,
			                                 [(NSObject *)again vram] ? "card's" : "Mac's", rate]);
			if (!ran)
				goto end;
		} else {
			printf("skipped: room given back used again (needs parts in both memories)\n");
		}

		// A write() to the file after it was wrapped: not a case, only said
		{
			const int p = parts - 1;
			const uint32_t old = cpuTotal(file[p]), word = file[p][0] + 1;
			uint32_t sum = 0;
			double rate;
			if ((p != firstOnCard || firstInHost < 0) && pwrite(fd, &word, 4, (off_t)(p * kStep)) == 4 && gpuTotal(buffers[p], 1, &sum, &rate))
				printf("note: a write() to the file after part %d was wrapped (in the %s memory) is %s by the card\n", p,
				       [(NSObject *)buffers[p] vram] ? "card's" : "Mac's", sum == old ? "not seen" : sum == cpuTotal(file[p]) ? "seen" : "read wrong");
		}
		if (hold) {
			printf("holding for %d s\n", hold);
			sleep(hold);
		}
end:
		[buffers removeAllObjects];
	}
	const uint64_t left = vramFree();
	printf("free on the card at the end %.2f GiB\n%d of %d cases wrong\n", left / 0x1p30, wrong, cases);
	return wrong ? 1 : 0;
}
