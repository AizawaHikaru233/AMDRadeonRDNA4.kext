// Fragment functions without a colour that write to a buffer they know from an argument buffer only (MoltenVK's descriptor sets), as Vulkan's
// dynamic_rendering_local_read.max_remapped_attachments_with_gap_read_only does. A driver that takes such a function for one that writes nothing
// lets the card leave all of its pixels out. Each of 64x64 pixels stores its number and counts itself: once, whatever the pass's targets are.
//
//   clang -fobjc-arc test/fragment-argument-write-probe.m -framework Metal -framework Foundation -o /tmp/fragment-argument-write-probe
//   /tmp/fragment-argument-write-probe     (exit 1 when a case is wrong)
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <unistd.h>

enum { SIDE = 64, PIXELS = SIDE * SIDE };

static NSString *const kSource = @"#include <metal_stdlib>\n"
	"using namespace metal;\n"
	"struct Args { device uint *numbers; device atomic_uint *counts; };\n"
	"static uint at(float4 p) { return min(uint(p.y), 63u) * 64 + min(uint(p.x), 63u); }\n"
	"static void put(device uint *numbers, uint i) { numbers[i] = 1000 + i; }\n"
	"vertex float4 corner(uint i [[vertex_id]]) { return float4(i == 1 ? 3 : -1, i == 2 ? 3 : -1, 0.5, 1); }\n"
	"fragment void bound(float4 p [[position]], device uint *n [[buffer(1)]], device atomic_uint *c [[buffer(2)]]) {\n"
	"	put(n, at(p)); atomic_fetch_add_explicit(&c[at(p)], 1, memory_order_relaxed); }\n"
	"fragment void stores(float4 p [[position]], constant Args &a [[buffer(0)]]) { put(a.numbers, at(p)); }\n"
	"fragment void counts(float4 p [[position]], constant Args &a [[buffer(0)]]) { atomic_fetch_add_explicit(&a.counts[at(p)], 1, memory_order_relaxed); }\n"
	"fragment void both(float4 p [[position]], constant Args &a [[buffer(0)]]) {\n"
	"	put(a.numbers, at(p)); atomic_fetch_add_explicit(&a.counts[at(p)], 1, memory_order_relaxed); }\n";

int main(void) {
	alarm(30);
	@autoreleasepool {
		id<MTLDevice> device = MTLCreateSystemDefaultDevice();
		id<MTLCommandQueue> queue = [device newCommandQueue];
		NSError *error = nil;
		id<MTLLibrary> library = [device newLibraryWithSource:kSource options:nil error:&error];
		if (!library) { printf("compile: %s\n", error.localizedDescription.UTF8String); return 2; }
		static const struct { const char *name; BOOL numbers, counts; } kCases[] = {
			{ "bound", YES, YES }, { "stores", YES, NO }, { "counts", NO, YES }, { "both", YES, YES } };   // (the first: a control)
		static const unsigned kTargets[] = { 1, 1 << 0 | 1 << 2 | 1 << 3 };   // one, or three with a gap
		int wrong = 0, cases = 0;
		for (int c = 0; c < 4; c++)
			for (int t = 0; t < 2; t++) {
				MTLRenderPipelineDescriptor *pd = [MTLRenderPipelineDescriptor new];
				pd.vertexFunction = [library newFunctionWithName:@"corner"];
				pd.fragmentFunction = [library newFunctionWithName:@(kCases[c].name)];
				MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
				MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Uint width:SIDE height:SIDE mipmapped:NO];
				td.usage = MTLTextureUsageRenderTarget, td.storageMode = MTLStorageModePrivate;
				for (int k = 0; k < 4; k++)
					if (kTargets[t] >> k & 1) {
						pd.colorAttachments[k].pixelFormat = td.pixelFormat;
						pass.colorAttachments[k].texture = [device newTextureWithDescriptor:td];
						pass.colorAttachments[k].loadAction = MTLLoadActionClear, pass.colorAttachments[k].storeAction = MTLStoreActionStore;
					}
				cases++;
				id<MTLRenderPipelineState> pipeline = [device newRenderPipelineStateWithDescriptor:pd error:&error];
				if (!pipeline) { printf("FAIL %-6s: %s\n", kCases[c].name, error.localizedDescription.UTF8String); wrong++; continue; }
				id<MTLBuffer> numbers = [device newBufferWithLength:4 * PIXELS options:MTLResourceStorageModeShared];
				id<MTLBuffer> counts = [device newBufferWithLength:4 * PIXELS options:MTLResourceStorageModeShared];
				id<MTLBuffer> args = [device newBufferWithLength:16 options:MTLResourceStorageModeShared];
				memset(numbers.contents, 0, 4 * PIXELS), memset(counts.contents, 0, 4 * PIXELS);
				((uint64_t *)args.contents)[0] = numbers.gpuAddress, ((uint64_t *)args.contents)[1] = counts.gpuAddress;
				id<MTLCommandBuffer> commands = [queue commandBuffer];
				id<MTLRenderCommandEncoder> e = [commands renderCommandEncoderWithDescriptor:pass];
				[e setRenderPipelineState:pipeline];
				[e setFragmentBuffer:args offset:0 atIndex:0];
				[e setFragmentBuffer:numbers offset:0 atIndex:1], [e setFragmentBuffer:counts offset:0 atIndex:2];
				[e useResource:numbers usage:MTLResourceUsageRead | MTLResourceUsageWrite stages:MTLRenderStageFragment];
				[e useResource:counts usage:MTLResourceUsageRead | MTLResourceUsageWrite stages:MTLRenderStageFragment];
				[e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
				[e endEncoding], [commands commit], [commands waitUntilCompleted];
				if (commands.error) { printf("FAIL %-6s: %s\nstopped\n", kCases[c].name, commands.error.localizedDescription.UTF8String); return 1; }
				const uint32_t *n = numbers.contents, *m = counts.contents;
				int badNumbers = 0, badCounts = 0;
				for (uint32_t i = 0; i < PIXELS; i++)
					badNumbers += n[i] != (kCases[c].numbers ? 1000 + i : 0), badCounts += m[i] != (kCases[c].counts ? 1 : 0);
				wrong += badNumbers || badCounts;
				printf("%s %-6s, %s: %d numbers and %d counts of %d wrong (the first: %u, %u)\n", badNumbers || badCounts ? "FAIL" : "ok  ", kCases[c].name,
				       t ? "targets 0, 2 and 3" : "one target", badNumbers, badCounts, PIXELS, n[0], m[0]);
			}
		printf("%d of %d cases wrong\n", wrong, cases);
		return wrong ? 1 : 0;
	}
}
