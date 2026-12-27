// What a large Shared buffer costs, checked on the card: making it, the CPU's first write of all of it, the card's first read, the reads
// after that (RDNA4MTLDevice.mm keeps a copy on the card of a buffer that is read again) and its release, for 64 to 1024 MiB and a length
// that is no multiple of a page. Over 256 MiB the driver makes a buffer of pieces, which have to follow one another in the process's
// addresses: "holes" is with four holes there that take a piece but not the buffer. Each time is the median of the rounds, with the lowest
// and the highest. Every read is a sum compared with the CPU's, and a new buffer has to be zero throughout. The last line is "N of M cases
// wrong"; exit 1 when one is. (64 MiB comes from the driver's pool of freed buffers after the first round.)
//
//   clang -fobjc-arc -O2 test/large-alloc-bench.m -framework Foundation -framework Metal -framework IOKit -o /tmp/large-alloc-bench
//   [RDNA4_TEST_DRIVER=<bundle>/Contents/MacOS/AMDRadeonRDNA4MTLDriver] /tmp/large-alloc-bench [rounds, 5] [only this many MiB]
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <IOKit/IOKitLib.h>
#include <dlfcn.h>
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <objc/runtime.h>
#include <unistd.h>

@protocol BenchDevice <MTLDevice>
- (instancetype)initNativeWithAcceleratorPort:(io_service_t)service;
@end

static id<MTLDevice> openDevice(void)
{
	const char *path = getenv("RDNA4_TEST_DRIVER");
	if (!path)
		return MTLCreateSystemDefaultDevice();
	if (!dlopen(path, RTLD_NOW | RTLD_LOCAL))
		return fprintf(stderr, "load: %s\n", dlerror()), nil;
	io_service_t service = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("RDNA4Accelerator"));
	if (!service)
		return fprintf(stderr, "no RDNA4 accelerator service\n"), nil;
	id<MTLDevice> device = [(id<BenchDevice>)[NSClassFromString(@"RDNA4MTLDevice") alloc] initNativeWithAcceleratorPort:service];
	IOObjectRelease(service);
	return device;
}

static NSString *const kSource = @"#include <metal_stdlib>\nusing namespace metal;\n"
"kernel void total(device const uint *in [[buffer(0)]], device atomic_uint *out [[buffer(1)]], constant uint &n [[buffer(2)]],"
" uint i [[thread_position_in_grid]], uint w [[threads_per_grid]]) { uint s = 0; for (uint k = i; k < n; k += w) s += in[k];"
" atomic_fetch_add_explicit(out, s, memory_order_relaxed); }\n";

static id<MTLCommandQueue> queue;
static id<MTLComputePipelineState> total;
static id<MTLBuffer> out;
static int wrong, cases;

static double nowMs(void)
{
	static mach_timebase_info_data_t t;
	if (!t.denom)
		mach_timebase_info(&t);
	return (double)mach_absolute_time() * t.numer / t.denom / 1e6;
}

// The sum of the buffer's words by a kernel, against `want`; the time of the command buffer
static double readSum(id<MTLBuffer> in, uint32_t words, uint32_t want, const char *what)
{
	*(uint32_t *)out.contents = 0;
	const double t = nowMs();
	BOOL ran;
	@autoreleasepool {
		id<MTLCommandBuffer> cb = [queue commandBuffer];
		id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
		[e setComputePipelineState:total];
		[e setBuffer:in offset:0 atIndex:0], [e setBuffer:out offset:0 atIndex:1], [e setBytes:&words length:4 atIndex:2];
		[e dispatchThreads:MTLSizeMake(65536, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
		[e endEncoding];
		[cb commit], [cb waitUntilCompleted];
		ran = cb.status == MTLCommandBufferStatusCompleted;
	}
	const double ms = nowMs() - t;
	const uint32_t got = *(uint32_t *)out.contents;
	cases++;
	if (!ran || got != want)
		wrong++, printf("FAIL %.1f MiB, %s: %u, not %u%s\n", words / 262144.0, what, got, want, ran ? "" : " (the command buffer failed)");
	if (!ran)   // (nothing more into a queue that may be stuck)
		printf("%d of %d cases wrong\n", wrong, cases), exit(1);
	return ms;
}

static int order(const void *a, const void *b) { return *(const double *)a < *(const double *)b ? -1 : *(const double *)a > *(const double *)b; }

// Holes in the process's addresses, each with room for most of `bytes` but not for all: what a program that has mapped and unmapped files
// for a while looks like. Only addresses, no memory; holesClose gives the rest back.
enum { kHoles = 4 };
static vm_address_t holesAt;
static uint64_t holeBytes;
static void holesOpen(uint64_t bytes)
{
	holeBytes = (bytes / 4 * 3 + 4095) & ~4095ull;
	if (vm_allocate(mach_task_self(), &holesAt, kHoles * (holeBytes + 4096), VM_FLAGS_ANYWHERE))
		printf("no holes made\n"), exit(2);
	for (int i = 0; i < kHoles; i++)
		vm_deallocate(mach_task_self(), holesAt + i * (holeBytes + 4096), holeBytes);
}
static void holesClose(void)
{
	for (int i = 0; i < kHoles; i++)
		vm_deallocate(mach_task_self(), holesAt + i * (holeBytes + 4096) + holeBytes, 4096);
}

int main(int argc, char **argv)
{
	const int rounds = argc > 1 && atoi(argv[1]) > 0 ? MIN(atoi(argv[1]), 50) : 5;
	const uint64_t only = argc > 2 ? strtoull(argv[2], NULL, 0) : 0;
	id<MTLDevice> dev;
	@autoreleasepool {
		dev = openDevice();
		NSError *why = nil;
		id<MTLLibrary> lib = [dev newLibraryWithSource:kSource options:nil error:&why];
		total = lib ? [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"total"] error:&why] : nil;
		if (!total)
			return printf("no pipeline: %s\n", why.localizedDescription.UTF8String), 2;
		queue = [dev newCommandQueue];
		out = [dev newBufferWithLength:4 options:0];
		printf("device class from: %s\n", class_getImageName([dev class]));
	}
	printf("ms, median (lowest-highest) of %d\n%-13s %21s %21s %21s %21s %21s\n", rounds, "MiB", "make", "CPU's first write", "card's first read", "later reads", "release");
	const struct { uint64_t bytes; BOOL holes; } runs[] = { { 64ull << 20 }, { 256ull << 20 }, { 320ull << 20 }, { (333ull << 20) + 4100 },
		{ 512ull << 20 }, { 1024ull << 20 }, { 320ull << 20, YES }, { (333ull << 20) + 4100, YES }, { 1024ull << 20, YES } };
	for (size_t s = 0; s < sizeof runs / sizeof *runs; s++) {
		const uint64_t bytes = runs[s].bytes;
		const uint32_t words = (uint32_t)(bytes / 4);
		double ms[5][50];
		BOOL kept = NO;
		if (only && bytes >> 20 != only)
			continue;
		for (int round = -1; round < rounds; round++) {   // (-1: is a new one zero, where the last size's buffers have just been)
			__weak id<MTLBuffer> gone = nil;
			double t = 0;
			if (runs[s].holes)
				holesOpen(bytes);
			@autoreleasepool {
				t = nowMs();
				__attribute__((objc_precise_lifetime)) id<MTLBuffer> b = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
				const double made = nowMs() - t;
				if (!b)
					return printf("FAIL no buffer of %llu bytes\n", bytes), 1;
				gone = b;
				uint32_t *cpu = b.contents, want = 0;
				if (round < 0) {
					uint32_t any = 0;
					readSum(b, words, 0, "a new buffer's sum");
					for (uint32_t i = 0; i < words; i++)
						any |= cpu[i];
					cases++;
					if (any)
						wrong++, printf("FAIL %.1f MiB: a new buffer is not zero\n", bytes / 1048576.0);
					for (uint32_t i = 0; i < words; i++)   // (so that memory handed out again unzeroed shows)
						cpu[i] = ~i;
				} else {
					double later[6];
					ms[0][round] = made;
					t = nowMs();
					for (uint32_t i = 0; i < words; i++)
						cpu[i] = i * 2654435761u + (uint32_t)round;
					ms[1][round] = nowMs() - t;
					for (uint32_t i = 0; i < words; i++)
						want += cpu[i];
					ms[2][round] = readSum(b, words, want, "the first read");
					for (int i = 0; i < 6; i++)
						later[i] = readSum(b, words, want, "a later read");
					qsort(later + 2, 4, sizeof *later, order);   // (the copy is made in the first of them)
					ms[3][round] = later[3];
					cpu[words - 1] += 5, cpu[words / 2] += 7;
					readSum(b, words, want + 12, "a read after the CPU's write");
				}
				t = nowMs();
			}   // (the driver may have left it in the pool)
			for (BOOL here = YES; here && nowMs() - t < 1000;) {   // (or be letting go of the last command buffer still)
				@autoreleasepool { here = gone != nil; }
				if (here)
					usleep(20);
			}
			if (round >= 0)
				ms[4][round] = nowMs() - t;
			@autoreleasepool { kept |= gone != nil; }
			if (runs[s].holes)
				holesClose();
		}
		char name[32];
		snprintf(name, sizeof name, "%.1f%s", bytes / 1048576.0, runs[s].holes ? ", holes" : "");
		printf("%-13s", name);
		for (int k = 0; k < 5; k++) {
			char text[64];
			qsort(ms[k], rounds, sizeof(double), order);
			snprintf(text, sizeof text, "%.2f (%.2f-%.2f)", ms[k][rounds / 2], ms[k][0], ms[k][rounds - 1]);
			printf(" %21s", text);
		}
		printf("%s\n", kept ? "   (a buffer was still there 1 s after its release)" : "");
		fflush(stdout);
	}
	printf("%d of %d cases wrong\n", wrong, cases);
	return wrong != 0;
}
