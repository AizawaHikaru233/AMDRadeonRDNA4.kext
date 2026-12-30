// An app that quits while it still submits work: the driver's threads run on while exit() runs the static destructors, so nothing of the
// driver's may be destroyed there (libc++: a destroyed mutex throws from lock()). The process must end with 0, not of a signal.
//   clang -arch x86_64 -fobjc-arc -framework Foundation -framework Metal test/exit-probe.m -o exit-probe && ./exit-probe
#import <Metal/Metal.h>
#include <stdlib.h>
#include <unistd.h>

static void linger(void) { usleep(300000); }   // registered first, so run last: after the driver's destructors, its threads still at work

int main(void)
{
	atexit(linger);
	@autoreleasepool {
		id<MTLDevice> d = MTLCreateSystemDefaultDevice();
		if (!d)
			return puts("no Metal device"), 1;
		for (int t = 0; t < 4; t++)
			[NSThread detachNewThreadWithBlock:^{
				id<MTLCommandQueue> q = [d newCommandQueue];
				id<MTLBuffer> b = [d newBufferWithLength:1 << 20 options:MTLResourceStorageModePrivate];
				for (;;)
					@autoreleasepool {
						id<MTLCommandBuffer> cb = [q commandBuffer];
						id<MTLBlitCommandEncoder> e = [cb blitCommandEncoder];
						[e fillBuffer:b range:NSMakeRange(0, b.length) value:1];
						[e endEncoding];
						[cb addCompletedHandler:^(id<MTLCommandBuffer> c) { (void)c; }];
						[cb commit];
					}
			}];
		usleep(500000);
		printf("exit-probe: quitting while four threads submit on %s\n", d.name.UTF8String);
	}
	exit(0);
}
