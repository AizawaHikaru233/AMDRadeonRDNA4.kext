// A texture made of an IOSurface keeps that surface: two IOSurfaceRefs can name one surface (IOSurfaceLookup), and the driver's caches,
// kept by the surface's ID, hold only the first one. The second was released under its texture, and a draw into it crashed (issue #207).
//   clang -w -arch x86_64 -mmacosx-version-min=14.0 -fobjc-arc -framework Metal -framework IOSurface -framework Foundation test/surface-owner-probe.m -o surface-owner-probe
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>
#include <sys/wait.h>
#include <unistd.h>

enum { kW = 1280, kH = 720 };

static id<MTLTexture> textureOf(id<MTLDevice> d, IOSurfaceRef s, MTLTextureUsage usage)
{
	MTLTextureDescriptor *t = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:IOSurfaceGetWidth(s) height:kH mipmapped:NO];
	t.usage = usage;
	t.storageMode = MTLStorageModeManaged;
	return [d newTextureWithDescriptor:t iosurface:s plane:0];
}

// Draws red into the second reference's texture and reads it through the first's; exit code 0: every pixel red.
// early: the reference goes before the encoder is made, else after. rowBytes: 5120 is used in place, 5136 through a copy.
static int one(bool early, size_t rowBytes)
{
	@autoreleasepool {
		id<MTLDevice> d = MTLCreateSystemDefaultDevice();
		const uint32_t width = (uint32_t)(rowBytes / 4);
		IOSurfaceRef a = IOSurfaceCreate((__bridge CFDictionaryRef) @{ (id)kIOSurfaceWidth : @(width), (id)kIOSurfaceHeight : @(kH),
			(id)kIOSurfaceBytesPerElement : @4, (id)kIOSurfaceBytesPerRow : @(rowBytes), (id)kIOSurfacePixelFormat : @((unsigned)'BGRA') });
		if (!a || IOSurfaceGetBytesPerRow(a) != rowBytes)
			return 3;
		id<MTLTexture> first = textureOf(d, a, MTLTextureUsageShaderRead);
		IOSurfaceRef b = IOSurfaceLookup(IOSurfaceGetID(a));
		if (!b || b == a)
			return 4;   // (nothing tested)
		id<MTLTexture> target;
		@autoreleasepool {
			target = textureOf(d, b, MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead);
		}
		NSMutableArray *reuse = [NSMutableArray array];
		void (^drop)(void) = ^{
			CFRelease(b);
			for (int i = 0; i < 20000; i++)
				[reuse addObject:[NSMutableData dataWithLength:16 + i % 200]];
		};
		if (early)
			drop();
		MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor new];
		pass.colorAttachments[0].texture = target;
		pass.colorAttachments[0].loadAction = MTLLoadActionLoad;
		pass.colorAttachments[0].storeAction = MTLStoreActionStore;
		id<MTLLibrary> l = [d newLibraryWithSource:@"#include <metal_stdlib>\nusing namespace metal;\n"
		                                            "vertex float4 vs(uint i [[vertex_id]]) { return float4(i == 1 ? 3 : -1, i == 2 ? 3 : -1, 0, 1); }\n"
		                                            "fragment float4 fs() { return float4(1, 0, 0, 1); }" options:nil error:NULL];
		MTLRenderPipelineDescriptor *q = [MTLRenderPipelineDescriptor new];
		q.vertexFunction = [l newFunctionWithName:@"vs"];
		q.fragmentFunction = [l newFunctionWithName:@"fs"];
		q.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
		id<MTLCommandBuffer> c = [[d newCommandQueue] commandBuffer];
		id<MTLRenderCommandEncoder> e = [c renderCommandEncoderWithDescriptor:pass];
		[e setRenderPipelineState:[d newRenderPipelineStateWithDescriptor:q error:NULL]];
		[e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
		[e endEncoding];
		if (!early)
			drop();
		[c commit];
		[c waitUntilCompleted];
		if (c.status != MTLCommandBufferStatusCompleted)
			return 5;
		// (through the texture: the surface's own memory has an app's draws only 100 ms after its last command buffer, RDNA4Held)
		NSMutableData *pixels = [NSMutableData dataWithLength:rowBytes * kH];
		[first getBytes:pixels.mutableBytes bytesPerRow:rowBytes fromRegion:MTLRegionMake2D(0, 0, width, kH) mipmapLevel:0];
		unsigned bad = 0;
		for (size_t i = 0; i < (size_t)width * kH; i++)
			bad += ((const uint32_t *)pixels.bytes)[i] != 0xffff0000;
		return bad ? 6 : 0;
	}
}

int main(int argc, char **argv)
{
	if (argc == 3)
		_exit(one(atoi(argv[1]), atoi(argv[2])));
	int failed = 0;
	for (int early = 0; early < 2; early++)
		for (int i = 0; i < 2; i++) {
			const char *row = i ? "5136" : "5120";
			fflush(stdout);
			const pid_t p = fork();
			if (!p) {
				execl(argv[0], argv[0], early ? "1" : "0", row, NULL);
				_exit(127);
			}
			int s = 0;
			waitpid(p, &s, 0);
			failed += s != 0;
			printf("%s bytes a row, released %s the encoder: %s %d\n", row, early ? "before" : "after", WIFSIGNALED(s) ? "CRASHED, signal" : "exit",
			       WIFSIGNALED(s) ? WTERMSIG(s) : WEXITSTATUS(s));
		}
	printf("surface-owner-probe: %d of 4 wrong\n", failed);
	return failed != 0;
}
