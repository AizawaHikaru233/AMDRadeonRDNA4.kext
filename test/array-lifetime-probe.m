// Kernels whose helper functions keep a large local array each, as the ray queries of Blender's Cycles keep a stack: arrays never in use at
// the same time share their place in scratch memory, those that are must not. Everything is integers (or whole numbers as floats), compared
// with the CPU's bit for bit.
//
//   clang -fobjc-arc -O2 test/array-lifetime-probe.m -framework Foundation -framework Metal -framework IOKit -o array-lifetime-probe
//   RDNA4_TEST_DRIVER=<bundle>/Contents/MacOS/AMDRadeonRDNA4MTLDriver ./array-lifetime-probe [first [last]]
// RDNA4_TEST_DRIVER names the driver executable to load by path, without it the probe runs on Metal's default device. One line a case, exit
// code 0 only when none is wrong. The kernels need scratch memory: with a kext that has no RDNA4_FLAG_SCRATCH they are skipped. Every loop
// has a fixed end and every index stays in its array whatever the arrays hold.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <IOKit/IOKitLib.h>
#include <dlfcn.h>
#include <objc/runtime.h>
#include <sys/stat.h>
#include <unistd.h>

enum { kCount = 4096 };
enum { kTwelve, kTooMany, kBoth, kLoop, kInside, kEither, kStructs, kCases };
static const char *const kNames[kCases] = { "12 stacks one after the other", "24 stacks, over 16 KB if each had its own", "two arrays in use at once",
	"a stack and two arrays in a loop", "stacks while an array of the caller's is in use", "one of two helpers", "arrays of structs" };

// The kernels: r[i] of n[i]. walk() visits 31 nodes of a tree from a stack that starts at any of 150 places.
static NSString *const kSource = @"#include <metal_stdlib>\nusing namespace metal;\n"
	"#define KERNEL(name, ...) kernel void name(device const uint *n [[buffer(0)]], device uint *r [[buffer(1)]], \\\n"
	"	uint i [[thread_position_in_grid]]) { uint x = n[i]; __VA_ARGS__ r[i] = x; }\n"
	"static uint walk(uint x) { uint stack[192]; const uint base = x % 150; uint top = base, sum = 0; stack[top++] = x & ~7u;\n"
	"	for (uint step = 0; step < 31 && top > base; step++) { const uint v = stack[--top]; sum = sum * 31 + v;\n"
	"		if ((v & 7) < 4) { stack[top++] = ((v * 5 + 8) & ~7u) | ((v & 7) + 1); stack[top++] = ((v * 9 + 16) & ~7u) | ((v & 7) + 1); } }\n"
	"	return sum; }\n"
	"static uint both(uint x) { uint s[64], t[64], sum = 0; for (uint k = 0; k < 64; k++) s[k] = x + k * k;\n"
	"	for (uint k = 0; k < 64; k++) t[k] = s[(k * 7 + x) & 63] ^ k;\n"
	"	for (uint k = 0; k < 64; k++) sum = sum * 31 + s[(t[k] + k) & 63] + t[(k + x) & 63]; return sum; }\n"
	"struct Item { float3 at; uint id; };\n"
	"static uint items(uint x) { Item a[40]; for (uint k = 0; k < 40; k++) { a[k].at = float3(k, k * 2, (x >> 3) & 255); a[k].id = x ^ k; }\n"
	"	uint sum = 0; for (uint k = 0; k < 40; k++) { const Item e = a[(x + k * 3) % 40]; sum = sum * 31 + uint(e.at.x + e.at.y + e.at.z) + e.id; } return sum; }\n"
	"#define SIX x = walk(x ^ 1); x = walk(x ^ 2); x = walk(x ^ 3); x = walk(x ^ 4); x = walk(x ^ 5); x = walk(x ^ 6);\n"
	"KERNEL(k0, SIX SIX)\n"
	"KERNEL(k1, SIX SIX SIX SIX)\n"
	"KERNEL(k2, x = both(x); x = both(x + 1); x = both(x + 2);)\n"
	"KERNEL(k3, const uint turns = (x & 7) + 1; for (uint k = 0; k < turns; k++) { x = walk(x + k); x ^= both(x); })\n"
	"KERNEL(k4, uint s[255]; for (uint k = 0; k < 255; k++) s[k] = x ^ k * 77; const uint first = x; s[first % 255] = walk(x); s[(first + 9) % 255] = walk(x + 9);\n"
	"	x = both(x); for (uint k = 0; k < 255; k++) x = x * 31 + s[(k * 2 + first) % 255];)\n"
	"KERNEL(k5, if (x & 1) x = walk(x); else x = both(x); if (x & 2) x = items(x); else x = walk(x + 5);)\n"
	"KERNEL(k6, x = items(x); x = items(x + 3); x ^= walk(x);)\n";

static void visit(uint32_t v, uint32_t *sum)
{
	*sum = *sum * 31 + v;
	if ((v & 7) == 4)
		return;
	visit(((v * 9 + 16) & ~7u) | ((v & 7) + 1), sum);
	visit(((v * 5 + 8) & ~7u) | ((v & 7) + 1), sum);
}
static uint32_t walked(uint32_t x)
{
	uint32_t sum = 0;
	visit(x & ~7u, &sum);
	return sum;
}
static uint32_t square(uint32_t x, uint32_t k) { return x + (k & 63) * (k & 63); }
static uint32_t bothOf(uint32_t x)
{
	uint32_t sum = 0;
	for (uint32_t k = 0; k < 64; k++) {
		const uint32_t t = square(x, k * 7 + x) ^ k, l = (k + x) & 63;
		sum = sum * 31 + square(x, t + k) + (square(x, l * 7 + x) ^ l);
	}
	return sum;
}
static uint32_t itemsOf(uint32_t x)
{
	uint32_t sum = 0;
	for (uint32_t k = 0; k < 40; k++) {
		const uint32_t e = (x + k * 3) % 40;
		sum = sum * 31 + e * 3 + ((x >> 3) & 255) + (x ^ e);
	}
	return sum;
}

static uint32_t expected(int c, uint32_t x)
{
	const uint32_t first = x;
	switch (c) {
	case kTwelve:
	case kTooMany:
		for (uint32_t k = 0; k < (c == kTwelve ? 12 : 24); k++)
			x = walked(x ^ (k % 6 + 1));
		return x;
	case kBoth:
		return bothOf(bothOf(bothOf(x) + 1) + 2);
	case kLoop:
		for (uint32_t k = 0; k <= (first & 7); k++) {
			x = walked(x + k);
			x ^= bothOf(x);
		}
		return x;
	case kInside:
		x = bothOf(x);
		for (uint32_t k = 0; k < 255; k++) {
			const uint32_t at = (k * 2 + first) % 255;
			x = x * 31 + (at == (first + 9) % 255 ? walked(first + 9) : at == first % 255 ? walked(first) : first ^ at * 77);
		}
		return x;
	case kEither:
		x = x & 1 ? walked(x) : bothOf(x);
		return x & 2 ? itemsOf(x) : walked(x + 5);
	default:
		x = itemsOf(itemsOf(x) + 3);
		return x ^ walked(x);
	}
}

@protocol ProbeDevice <MTLDevice>
- (instancetype)initNativeWithAcceleratorPort:(io_service_t)service;
@end

// The device the probe runs on: the driver executable RDNA4_TEST_DRIVER names, loaded by path (nothing has to be installed), else Metal's
// default device.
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

static void tooLong(int s)
{
	(void)s;
	static const char what[] = "not done after 5 s, stopped here\n";
	write(1, what, sizeof what - 1);
	_exit(2);
}

int main(int argc, const char **argv)
{
	@autoreleasepool {
		setvbuf(stdout, NULL, _IOLBF, 0);
		const int from = argc > 1 ? atoi(argv[1]) : 0, to = argc > 2 ? atoi(argv[2]) : argc > 1 ? from : kCases - 1;
		if (argc > 1 && !strcmp(argv[1], "-source")) {   // (to translate the kernels without a card)
			printf("%s", kSource.UTF8String);
			return 0;
		}
		id<MTLDevice> device = openDevice();
		id<MTLCommandQueue> queue = [device newCommandQueue];
		if (!queue) {
			printf("no Metal device\n");
			return 1;
		}
		NSError *error = nil;
		id<MTLLibrary> library = [device newLibraryWithSource:kSource options:nil error:&error];
		if (!library) {
			printf("no library: %s\n", error.localizedDescription.UTF8String);
			return 1;
		}
		id<MTLBuffer> in = [device newBufferWithLength:kCount * 4 options:MTLResourceStorageModeShared];
		id<MTLBuffer> out = [device newBufferWithLength:kCount * 4 options:MTLResourceStorageModeShared];
		uint32_t *n = in.contents, *r = out.contents, seed = 1;
		for (int i = 0; i < kCount; i++)
			n[i] = (seed = seed * 1664525 + 1013904223) >> 3;
		signal(SIGALRM, tooLong);
		int bad = 0, ran = 0, skipped = 0;
		for (int c = from < 0 ? 0 : from; c <= to && c < kCases; c++) @autoreleasepool {
			ran++;
			printf("%d %s: ", c, kNames[c]);
			fflush(stdout);
			alarm(5);
			id<MTLFunction> function = [library newFunctionWithName:[NSString stringWithFormat:@"k%d", c]];
			id<MTLComputePipelineState> state = function ? [device newComputePipelineStateWithFunction:function error:&error] : nil;
			if (!state) {
				NSString *why = error.localizedDescription;
				alarm(0);
				if ([why containsString:@"bytes of scratch memory (a local array"])
					printf("skipped, the kext runs no kernels with scratch memory\n"), skipped++;
				else
					printf("WRONG, no pipeline: %s\n", why.UTF8String), bad++;
				continue;
			}
			memset(r, 0xa5, kCount * 4);
			id<MTLCommandBuffer> commands = [queue commandBuffer];
			id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
			[encoder setComputePipelineState:state];
			[encoder setBuffer:in offset:0 atIndex:0];
			[encoder setBuffer:out offset:0 atIndex:1];
			[encoder dispatchThreads:MTLSizeMake(kCount, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
			[encoder endEncoding];
			[commands commit];
			[commands waitUntilCompleted];
			alarm(0);
			if (commands.status != MTLCommandBufferStatusCompleted) {
				printf("WRONG, %s\n", commands.error.localizedDescription.UTF8String), bad++;
				continue;
			}
			int wrong = 0, first = 0;
			for (int i = 0; i < kCount; i++)
				if (r[i] != expected(c, n[i]) && !wrong++)
					first = i;
			if (wrong)
				printf("%d of %d WRONG, the first at %d (n %u): 0x%08x, expected 0x%08x\n", wrong, kCount, first, n[first], r[first], expected(c, n[first])), bad++;
			else
				printf("ok\n");
		}
		printf("%d of %d cases wrong, %d skipped\n", bad, ran, skipped);
		return bad != 0;
	}
}
