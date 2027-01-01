// bad-shader-probe: shaders that read and write memory nobody mapped. Apple's GPUs go on (reads give 0, writes are dropped); on ours the
// draw or dispatch halted for good, and the whole graphics ring with it, until the kext had a shader trap handler (src/kext/shaders/trap.s).
//   clang -fobjc-arc -framework Metal -framework Foundation test/bad-shader-probe.m -o bad-shader-probe
//   ./bad-shader-probe [kernel | fragment | vertex ...]      (no name: all). DANGER without the handler: a restart is needed after it.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

static NSString *const kSource = @R"(
#include <metal_stdlib>
using namespace metal;
constant long kFar = 1L << 38;   // bytes past the buffer: outside everything
struct V { float4 p [[position]]; };
kernel void good(device uint *out [[buffer(0)]], uint i [[thread_position_in_grid]]) { out[i] = i + 7; }
kernel void kread(device uint *out [[buffer(0)]], uint i [[thread_position_in_grid]]) { out[i] = out[kFar / 4 + i] + i + 7; }
kernel void kwrite(device uint *out [[buffer(0)]], uint i [[thread_position_in_grid]]) { out[kFar / 4 + i] = 9; out[i] = i + 7; }
kernel void kmixed(device uint *out [[buffer(0)]], uint i [[thread_position_in_grid]]) { out[i] = (i & 1 ? out[kFar / 4 + i] : 0u) + i + 7; }
static float4 corner(uint i) { return float4(i == 1 ? 3 : -1, i == 2 ? 3 : -1, 0, 1); }
vertex V vgood(uint i [[vertex_id]]) { return { corner(i) }; }
vertex V vbad(uint i [[vertex_id]], device uint *b [[buffer(0)]]) { V v { corner(i) }; v.p.z = float(b[kFar / 4 + i]); return v; }
fragment float4 fgood() { return float4(0, 1, 0, 1); }
fragment float4 fread(V v [[stage_in]], device uint *b [[buffer(0)]]) { uint x = b[kFar / 4 + uint(v.p.x)]; return float4(x, 1, 0, 1); }
fragment float4 fspin(V v [[stage_in]], device atomic_uint *b [[buffer(0)]]) { while (atomic_load_explicit(b + 1, memory_order_relaxed) != 77) {} return float4(0, 1, 0, 1); }
vertex V vspin(uint i [[vertex_id]], device atomic_uint *b [[buffer(0)]]) { while (atomic_load_explicit(b + 1, memory_order_relaxed) != 77) {} return { corner(i) }; }
kernel void kspin(device atomic_uint *out [[buffer(0)]]) { while (atomic_load_explicit(out + 1, memory_order_relaxed) != 77) {} }
fragment float4 fwrite(V v [[stage_in]], device uint *b [[buffer(0)]]) { b[kFar / 4 + uint(v.p.x)] = 5; return float4(0, 1, 0, 1); }
)";

enum { kCount = 4096, kSide = 64 };

int main(int argc, char **argv) {
	@autoreleasepool {
		setvbuf(stdout, NULL, _IONBF, 0);
		id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
		NSError *e = nil;
		id<MTLLibrary> lib = [dev newLibraryWithSource:kSource options:nil error:&e];
		if (!lib) return printf("no library: %s\n", e.description.UTF8String), 2;
		id<MTLCommandQueue> queue = [dev newCommandQueue];
		id<MTLBuffer> buffer = [dev newBufferWithLength:65536 options:MTLResourceStorageModeShared];
		MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:kSide height:kSide mipmapped:NO];
		td.usage = MTLTextureUsageRenderTarget, td.storageMode = MTLStorageModeShared;
		id<MTLTexture> target = [dev newTextureWithDescriptor:td];
		__block int wrong = 0;
		BOOL (^wanted)(const char *) = ^BOOL(const char *group) {
			for (int i = 1; i < argc; i++)
				if (!strcmp(argv[i], group)) return YES;
			return argc == 1;
		};
		void (^finish)(const char *, id<MTLCommandBuffer>, int (^)(void)) = ^(const char *name, id<MTLCommandBuffer> cb, int (^check)(void)) {
			dispatch_semaphore_t done = dispatch_semaphore_create(0);
			[cb addCompletedHandler:^(id<MTLCommandBuffer> c) { dispatch_semaphore_signal(done); }];
			NSDate *start = [NSDate date];
			[cb commit];
			const BOOL late = dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 25 * NSEC_PER_SEC)) != 0;
			const int bad = late ? -1 : check();
			wrong += bad != 0;
			printf("%-22s %s (%d wrong), status %lu, %.1f ms%s%s\n", name, late ? "NEVER ENDED" : bad ? "WRONG" : "ok", bad, (unsigned long)cb.status,
			       -start.timeIntervalSinceNow * 1e3, cb.error ? ", " : "", cb.error ? cb.error.localizedDescription.UTF8String : "");
		};
		void (^kernel)(const char *) = ^(const char *name) {
			id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@(name)] error:nil];
			memset(buffer.contents, 0, buffer.length);
			id<MTLCommandBuffer> cb = [queue commandBuffer];
			id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
			[enc setComputePipelineState:p];
			[enc setBuffer:buffer offset:0 atIndex:0];
			[enc dispatchThreads:MTLSizeMake(kCount, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
			[enc endEncoding];
			finish(name, cb, ^{
				int bad = 0;
				for (uint32_t i = 0; i < kCount; i++) bad += ((const uint32_t *)buffer.contents)[i] != i + 7;
				return bad;
			});
		};
		__block NSUInteger instances = 1;
		void (^draw)(const char *, const char *) = ^(const char *vs, const char *fs) {
			MTLRenderPipelineDescriptor *pd = [MTLRenderPipelineDescriptor new];
			pd.vertexFunction = [lib newFunctionWithName:@(vs)], pd.fragmentFunction = [lib newFunctionWithName:@(fs)];
			pd.colorAttachments[0].pixelFormat = td.pixelFormat;
			id<MTLRenderPipelineState> p = [dev newRenderPipelineStateWithDescriptor:pd error:nil];
			MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
			rp.colorAttachments[0].texture = target, rp.colorAttachments[0].loadAction = MTLLoadActionClear;
			rp.colorAttachments[0].clearColor = MTLClearColorMake(1, 0, 0, 1), rp.colorAttachments[0].storeAction = MTLStoreActionStore;
			id<MTLCommandBuffer> cb = [queue commandBuffer];
			id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
			[enc setRenderPipelineState:p];
			[enc setVertexBuffer:buffer offset:0 atIndex:0], [enc setFragmentBuffer:buffer offset:0 atIndex:0];
			[enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3 instanceCount:instances];
			[enc endEncoding];
			finish([NSString stringWithFormat:@"%s + %s", vs, fs].UTF8String, cb, ^{
				uint32_t px[kSide * kSide];
				[target getBytes:px bytesPerRow:kSide * 4 fromRegion:MTLRegionMake2D(0, 0, kSide, kSide) mipmapLevel:0];
				int bad = 0;
				for (int i = 0; i < kSide * kSide; i++) bad += px[i] != 0xff00ff00;
				return bad;
			});
		};
		printf("%s\n", dev.name.UTF8String);
		kernel("good"), draw("vgood", "fgood");
		if (wanted("kernel")) kernel("kread"), kernel("kwrite"), kernel("kmixed"), kernel("good");
		if (wanted("fragment")) draw("vgood", "fread"), draw("vgood", "fwrite"), draw("vgood", "fgood");
		if (wanted("vertex")) draw("vbad", "fgood"), draw("vgood", "fgood");
		// never ends (not without being asked for: a Mac's own screen waits behind it): the kext has to end it, the work after it runs
		if (argc > 1 && wanted("spin")) draw("vgood", "fspin"), draw("vgood", "fgood"), kernel("good");
		if (argc > 1 && wanted("bigspin")) instances = 1000, draw("vgood", "fspin"), instances = 1, draw("vgood", "fgood"), kernel("good");   // (the geometry stages wait too)
		if (argc > 1 && wanted("vspin")) draw("vspin", "fgood"), draw("vgood", "fgood"), kernel("good");
		if (argc > 1 && wanted("kspin")) kernel("kspin"), draw("vgood", "fgood"), kernel("good");
		printf("%d wrong\n", wrong);
		return wrong != 0;
	}
}
