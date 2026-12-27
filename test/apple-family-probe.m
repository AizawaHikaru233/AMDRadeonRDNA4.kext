// RDNA4_APPLE_FAMILY: without it, or with anything but a number from 1 to 10, supportsFamily: answers what it always did; with N the Apple
// families 1 to N as well, and nothing else. The driver reads it once, so each case is a process of its own. Nothing is sent to the card.
//
//   clang -fobjc-arc -O2 test/apple-family-probe.m -framework Foundation -framework Metal -framework IOKit -o /tmp/apple-family-probe
//   RDNA4_TEST_DRIVER=<bundle>/Contents/MacOS/AMDRadeonRDNA4MTLDriver /tmp/apple-family-probe
// RDNA4_TEST_DRIVER names the driver executable to load by path; without it the probe runs on Metal's default device.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <IOKit/IOKitLib.h>
#include <dlfcn.h>
#include <objc/runtime.h>
#include <sys/stat.h>
#include <sys/wait.h>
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

static const struct { const char *value; int apple; } kCases[] = {
	{NULL, 0}, {"7", 7}, {"1", 1}, {"10", 10}, {"0", 0}, {"-3", 0}, {"11", 0}, {"9999", 0}, {"", 0}, {"abc", 0}, {"7x", 0},
};
enum { kCount = sizeof kCases / sizeof *kCases };

// One case's process: the families answered against those expected; 0: as expected
static int child(int apple)
{
	id<MTLDevice> device = openDevice();
	if (!device)
		return 2;
	int bad = 0;
	for (NSInteger family = 1001; family <= 5010; family++) {   // (Apple 1001, Mac 2001, Common 3001, Metal3 5001)
		const bool want = (family <= 1000 + apple) || family == 2001 || family == 2002 || family == 3001 || family == 3002 || family == 5001;
		if ([device supportsFamily:(MTLGPUFamily)family] != want)
			bad++, printf("     family %ld: %s\n", (long)family, want ? "refused" : "answered");
	}
	return bad ? 1 : 0;
}

int main(int argc, char **argv)
{
	alarm(35);
	setvbuf(stdout, NULL, _IOLBF, 0);
	if (argc == 3 && !strcmp(argv[1], "case"))
		@autoreleasepool {
			return child(atoi(argv[2]));
		}
	int wrong = 0;
	for (int i = 0; i < kCount; i++) {
		const pid_t pid = fork();
		if (!pid) {
			char apple[8];
			snprintf(apple, sizeof apple, "%d", kCases[i].apple);
			if (kCases[i].value)
				setenv("RDNA4_APPLE_FAMILY", kCases[i].value, 1);
			else
				unsetenv("RDNA4_APPLE_FAMILY");
			execl(argv[0], argv[0], "case", apple, (char *)NULL);
			_exit(2);
		}
		int status = -1;
		const bool ok = pid > 0 && waitpid(pid, &status, 0) == pid && WIFEXITED(status) && !WEXITSTATUS(status);
		wrong += !ok;
		printf("%s RDNA4_APPLE_FAMILY %s%s%s: %s\n", ok ? "ok  " : "FAIL", kCases[i].value ? "\"" : "", kCases[i].value ?: "not set", kCases[i].value ? "\"" : "",
		       kCases[i].apple ? [NSString stringWithFormat:@"Apple1 to Apple%d as well", kCases[i].apple].UTF8String : "as without it");
	}
	printf("%d of %d cases wrong\n", wrong, kCount);
	return wrong ? 1 : 0;
}
