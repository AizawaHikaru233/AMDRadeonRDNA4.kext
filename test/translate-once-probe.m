// Pipelines made by 16 threads at once: each function is translated once, however many pipelines want it at the same time, and each
// pipeline computes what the CPU does. The translator's starts are counted by a script in its place (RDNA4_AIR2AMDGPU), without the
// shader cache.
//
//   clang -fobjc-arc test/translate-once-probe.m -framework Metal -framework Foundation -o /tmp/translate-once-probe
//   /tmp/translate-once-probe
#import <Metal/Metal.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

enum { THREADS = 16, FUNCTIONS = 4 };

int main(int argc, char **argv) {
	alarm(38);
	@autoreleasepool {
		id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
		if (!getenv("TRANSLATE_ONCE_LOG")) {
			NSString *real = NSProcessInfo.processInfo.environment[@"RDNA4_AIR2AMDGPU"]
			                     ?: [[NSBundle bundleForClass:[(id)dev class]].bundlePath stringByAppendingPathComponent:@"Contents/Helpers/air2amdgpu"];
			NSString *at = [NSTemporaryDirectory() stringByAppendingFormat:@"translate-once-%d", getpid()], *script = [at stringByAppendingString:@".sh"];
			[[NSString stringWithFormat:@"#!/bin/sh\necho \"$2\" >> '%@.log'\nexec '%@' \"$@\"\n", at, real] writeToFile:script atomically:YES
			                                                                                              encoding:NSUTF8StringEncoding error:nil];
			chmod(script.fileSystemRepresentation, 0755);
			setenv("TRANSLATE_ONCE_LOG", [at stringByAppendingString:@".log"].fileSystemRepresentation, 1);
			setenv("RDNA4_AIR2AMDGPU", script.fileSystemRepresentation, 1), setenv("RDNA4_SHADER_CACHE", "0", 1);
			setenv("RDNA4_TRANSLATOR_PIPE", "0", 1);   // (one that stays for the next function would be counted once)
			execv(argv[0], argv);
			perror("execv");
			return 2;
		}
		NSMutableString *source = [NSMutableString stringWithString:@"#include <metal_stdlib>\nusing namespace metal;\n"];
		for (int f = 0; f < FUNCTIONS; f++)
			[source appendFormat:@"kernel void f%d(device uint *r [[buffer(0)]], uint i [[thread_position_in_grid]]) { r[i] = (i * %du) ^ popcount(i + %du); }\n", f,
			                     2 * f + 3, f];
		NSError *error = nil;
		id<MTLLibrary> lib = [dev newLibraryWithSource:source options:nil error:&error];
		if (!lib) { printf("compile: %s\n", error.localizedDescription.UTF8String); return 2; }
		NSMutableArray *made = [NSMutableArray array];
		for (int i = 0; i < THREADS * FUNCTIONS; i++)
			[made addObject:NSNull.null];
		dispatch_group_t all = dispatch_group_create();
		dispatch_semaphore_t start = dispatch_semaphore_create(0);
		for (int t = 0; t < THREADS; t++) {
			dispatch_group_enter(all);
			[[[NSThread alloc] initWithBlock:^{
				dispatch_semaphore_wait(start, DISPATCH_TIME_FOREVER);
				for (int f = 0; f < FUNCTIONS; f++) {
					NSError *why = nil;
					id p = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:[NSString stringWithFormat:@"f%d", f]] error:&why];
					@synchronized(made) {
						if (p)
							made[t * FUNCTIONS + f] = p;
						else
							printf("thread %d, f%d: %s\n", t, f, why.localizedDescription.UTF8String);
					}
				}
				dispatch_group_leave(all);
			}] start];
		}
		const uint64_t t0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
		for (int t = 0; t < THREADS; t++)
			dispatch_semaphore_signal(start);
		dispatch_group_wait(all, DISPATCH_TIME_FOREVER);
		const double ms = (clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - t0) / 1e6;
		int wrong = 0;
		id<MTLCommandQueue> queue = [dev newCommandQueue];
		id<MTLBuffer> r = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
		for (int i = 0; i < THREADS * FUNCTIONS; i++) {
			if (made[i] == NSNull.null) { wrong++; continue; }
			memset(r.contents, 0, 4096);
			id<MTLCommandBuffer> cb = [queue commandBuffer];
			id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
			[e setComputePipelineState:made[i]], [e setBuffer:r offset:0 atIndex:0];
			[e dispatchThreads:MTLSizeMake(1024, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
			[e endEncoding], [cb commit], [cb waitUntilCompleted];
			if (cb.error) { printf("%s\nstopped\n", cb.error.localizedDescription.UTF8String); return 1; }
			const unsigned f = i % FUNCTIONS;
			bool ok = true;
			for (unsigned k = 0; k < 1024; k++)
				ok &= ((uint32_t *)r.contents)[k] == (k * (2 * f + 3) ^ (unsigned)__builtin_popcount(k + f));
			wrong += !ok;
		}
		const char *log = getenv("TRANSLATE_ONCE_LOG");
		NSString *said = [NSString stringWithContentsOfFile:@(log) encoding:NSUTF8StringEncoding error:nil];
		const int starts = (int)[said componentsSeparatedByString:@"\n"].count - 1;
		unlink(log), unlink([@(log).stringByDeletingPathExtension stringByAppendingString:@".sh"].fileSystemRepresentation);
		printf("%d pipelines of %d functions in %.0f ms: %d translations, %d pipelines wrong\n", THREADS * FUNCTIONS, FUNCTIONS, ms, starts, wrong);
		const bool ok = !wrong && starts == FUNCTIONS;
		printf("%s\n", ok ? "0 wrong" : "FAIL");
		return ok ? 0 : 1;
	}
}
