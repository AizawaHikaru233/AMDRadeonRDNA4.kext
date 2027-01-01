// surface-readback-probe: an app draws into its own large IOSurface again and again, waits for the card, and reads the surface with the CPU
// (video export, screenshots of a view, tests). The driver keeps such surfaces in the card's memory for the window server; the pixels have to be
// in the surface's own memory once the app has waited. Exit code 0: each way of waiting gave the frame just drawn.
//
//   clang -arch x86_64 -fobjc-arc -framework Foundation -framework Metal -framework OpenGL -framework IOSurface test/surface-readback-probe.m -o surface-readback-probe
#define GL_SILENCE_DEPRECATION
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>
#import <OpenGL/OpenGL.h>
#import <OpenGL/gl.h>
#import <OpenGL/glext.h>
#import <OpenGL/CGLIOSurface.h>

enum { kFrames = 200 };
static int W = 2560, H = 1440;   // (and a small one, which the driver draws in place)

static IOSurfaceRef make(void)
{
	return IOSurfaceCreate((CFDictionaryRef) @{ (id)kIOSurfaceWidth : @(W), (id)kIOSurfaceHeight : @(H), (id)kIOSurfaceBytesPerElement : @4,
		(id)kIOSurfacePixelFormat : @((uint32_t)'BGRA') });
}

static uint32_t colour(int f) { return 0xff000000 | (uint32_t)(f * 37 % 256) << 16 | (uint32_t)(f * 91 % 256) << 8 | (uint32_t)(f % 256); }

static int wrongAt(IOSurfaceRef s, int f)   // (corner, middle, end)
{
	IOSurfaceLock(s, kIOSurfaceLockReadOnly, NULL);
	const uint8_t *p = IOSurfaceGetBaseAddress(s);
	const size_t bpr = IOSurfaceGetBytesPerRow(s);
	const uint32_t a = *(const uint32_t *)p, b = *(const uint32_t *)(p + H / 2 * bpr + W * 2), c = *(const uint32_t *)(p + (H - 1) * bpr + (W - 1) * 4);
	IOSurfaceUnlock(s, kIOSurfaceLockReadOnly, NULL);
	return a != colour(f) || b != colour(f) || c != colour(f);
}

static int run(void)
{
	@autoreleasepool {
		int failed = 0;
		id<MTLDevice> device = MTLCreateSystemDefaultDevice();
		id<MTLCommandQueue> queue = [device newCommandQueue];
		MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:W height:H mipmapped:NO];
		d.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
		printf("%s, %dx%d\n", device.name.UTF8String, W, H);
		id<MTLBuffer> copy = [device newBufferWithLength:W * H * 4 options:MTLResourceStorageModeShared];
		static const char *const kWays[] = { "waitUntilCompleted", "a completed handler", "a copy in the same command buffer", "a copy in the next one" };
		for (int way = 0; way < 4; way++) {
			IOSurfaceRef s = make();
			id<MTLTexture> t = [device newTextureWithDescriptor:d iosurface:s plane:0];
			__block int wrong = 0;
			for (int f = 0; f < kFrames; f++) @autoreleasepool {
				const uint32_t c = colour(f);
				MTLRenderPassDescriptor *p = [MTLRenderPassDescriptor renderPassDescriptor];
				p.colorAttachments[0].texture = t;
				p.colorAttachments[0].loadAction = MTLLoadActionClear;
				p.colorAttachments[0].clearColor = MTLClearColorMake((c >> 16 & 255) / 255., (c >> 8 & 255) / 255., (c & 255) / 255., 1);
				id<MTLCommandBuffer> b = [queue commandBuffer];
				[[b renderCommandEncoderWithDescriptor:p] endEncoding];
				if (way >= 2) {
					id<MTLCommandBuffer> n = b;
					if (way == 3)
						[b commit], n = [queue commandBuffer];
					id<MTLBlitCommandEncoder> e = [n blitCommandEncoder];
					[e copyFromTexture:t sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(W, H, 1) toBuffer:copy
					    destinationOffset:0 destinationBytesPerRow:W * 4 destinationBytesPerImage:W * H * 4];
					[e endEncoding];
					[n commit];
					[n waitUntilCompleted];
					const uint32_t *px = copy.contents;
					wrong += px[0] != c || px[H / 2 * W + W / 2] != c || px[W * H - 1] != c;
				} else if (way == 0) {
					[b commit];
					[b waitUntilCompleted];
					wrong += wrongAt(s, f);
				} else {
					dispatch_semaphore_t done = dispatch_semaphore_create(0);
					[b addCompletedHandler:^(id<MTLCommandBuffer> x) { wrong += wrongAt(s, f); dispatch_semaphore_signal(done); }];
					[b commit];
					dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER);
				}
			}
			printf("Metal, read after %s: %d of %d wrong\n", kWays[way], wrong, kFrames);
			failed += wrong != 0;
		}
		const CGLPixelFormatAttribute a[] = { kCGLPFAAccelerated, 0 };
		CGLPixelFormatObj pf; CGLContextObj c; GLint n; GLuint t, f;
		if (CGLChoosePixelFormat(a, &pf, &n) || !pf || CGLCreateContext(pf, NULL, &c))
			return puts("no OpenGL context"), 2;
		CGLSetCurrentContext(c);
		IOSurfaceRef s = make();
		glGenTextures(1, &t);
		glBindTexture(GL_TEXTURE_RECTANGLE_ARB, t);
		CGLTexImageIOSurface2D(c, GL_TEXTURE_RECTANGLE_ARB, GL_RGBA8, W, H, GL_BGRA, GL_UNSIGNED_INT_8_8_8_8_REV, s, 0);
		glGenFramebuffers(1, &f);
		glBindFramebuffer(GL_FRAMEBUFFER, f);
		glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_RECTANGLE_ARB, t, 0);
		int finish = 0, read = 0;
		for (int i = 0; i < kFrames; i++) {
			const uint32_t k = colour(i);
			uint32_t px = 0;
			glClearColor((k >> 16 & 255) / 255.f, (k >> 8 & 255) / 255.f, (k & 255) / 255.f, 1);
			glClear(GL_COLOR_BUFFER_BIT);
			if (i & 1) {
				glFinish();
				finish += wrongAt(s, i);
			} else {
				glReadPixels(W / 2, H / 2, 1, 1, GL_BGRA, GL_UNSIGNED_INT_8_8_8_8_REV, &px);
				read += px != k;
			}
		}
		printf("OpenGL, read after glFinish: %d of %d wrong; with glReadPixels: %d of %d wrong\n", finish, kFrames / 2, read, kFrames / 2);
		return failed + (finish != 0) + (read != 0);
	}
}

int main(void)
{
	const int large = run();
	W = 400, H = 300;
	return large + run();
}
