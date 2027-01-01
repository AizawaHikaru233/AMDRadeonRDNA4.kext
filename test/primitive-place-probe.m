// primitive-place-probe: what a fragment function is told of the primitive's place, and the order of primitives where that matters.
// - [[primitive_id]] of a patch is its place in the draw, from patchStart on, also with a patch index buffer, which only [[patch_id]] follows.
// - Triangles through overlapping viewports, in one draw, whose fragment function reads [[viewport_array_index]] and
//   [[render_target_array_index]]: the last one covers the others, in every layer, with one sample and with four.
//
//   clang -Wall -fobjc-arc -framework Metal -framework Foundation test/primitive-place-probe.m -o primitive-place-probe
//
// Exit 1 when a case is wrong.
#import <Metal/Metal.h>
#include <stdio.h>

static NSString *const kSource = @R"(
#include <metal_stdlib>
using namespace metal;
struct P { float4 p [[position]]; uint patch [[flat]]; };
[[patch(triangle, 3)]] vertex P pv(float3 at [[position_in_patch]], uint id [[patch_id]], uint n [[instance_id]])
{
	const uint cell = id + 8 * n;   // (an eighth of the target wide and high)
	return { float4((float(cell % 8) + at.x) / 4 - 1, 1 - (float(cell / 8) + at.y) / 4, 0, 1), id };
}
fragment uint4 pf(P i [[stage_in]], uint id [[primitive_id]]) { return uint4(id + 1, i.patch, 0, 1); }
struct V { float4 p [[position]]; uint number [[flat]]; uint layer [[render_target_array_index]]; uint viewport [[viewport_array_index]]; };
vertex V vv(uint i [[vertex_id]], uint n [[instance_id]])
{
	const uint t = i / 3;   // whole-viewport triangles: viewports 2, 1, 0, 2, 1, 0...; an instance a layer
	return { float4(float2(i % 3 & 1, i % 3 >> 1) * 4 - 1, 0, 1), t, n, 2 - t % 3 };
}
struct F { uint number [[flat]]; uint layer [[render_target_array_index]]; uint viewport [[viewport_array_index]]; };
fragment uint4 vf(F i [[stage_in]]) { return uint4(i.number + 1, i.layer, i.viewport, 1); }
kernel void back(texture2d_array<uint> one [[texture(0)]], texture2d_ms_array<uint> four [[texture(1)]], device uint4 *o [[buffer(0)]], constant uint &samples [[buffer(1)]],
                 uint3 g [[thread_position_in_grid]])
{
	o[(g.z * 64 + g.y) * 64 + g.x] = samples == 1 ? one.read(g.xy, g.z) : four.read(g.xy, g.z, 3);
}
)";

int main(void)
{
	@autoreleasepool {
		id<MTLDevice> device = MTLCreateSystemDefaultDevice();
		id<MTLCommandQueue> queue = [device newCommandQueue];
		NSError *e = nil;
		id<MTLLibrary> lib = [device newLibraryWithSource:kSource options:nil error:&e];
		id<MTLComputePipelineState> back = lib ? [device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"back"] error:&e] : nil;
		if (!back)
			return printf("%s\n", e.description.UTF8String), 2;
		int wrong = 0, cases = 0;
		for (int c = 0; c < 6; c++) {   // 0-3 patches: started at 3 (1), by an index buffer (2); 4, 5: viewports, one sample or four
			const int patches = c < 4, start = c & 1 ? 3 : 0, indexed = c & 2, samples = c == 5 ? 4 : 1, layers = patches ? 1 : 3;
			MTLTextureDescriptor *td = [MTLTextureDescriptor new];
			td.textureType = samples > 1 ? MTLTextureType2DMultisampleArray : MTLTextureType2DArray;
			td.pixelFormat = MTLPixelFormatRGBA32Uint, td.width = td.height = 64, td.arrayLength = layers, td.sampleCount = samples;
			td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead, td.storageMode = MTLStorageModePrivate;
			id<MTLTexture> target = [device newTextureWithDescriptor:td];
			MTLRenderPipelineDescriptor *pd = [MTLRenderPipelineDescriptor new];
			pd.vertexFunction = [lib newFunctionWithName:patches ? @"pv" : @"vv"];
			pd.fragmentFunction = [lib newFunctionWithName:patches ? @"pf" : @"vf"];
			pd.colorAttachments[0].pixelFormat = td.pixelFormat, pd.rasterSampleCount = samples;
			if (patches)
				pd.maxTessellationFactor = 4;
			else
				pd.inputPrimitiveTopology = MTLPrimitiveTopologyClassTriangle;
			id<MTLRenderPipelineState> pipeline = [device newRenderPipelineStateWithDescriptor:pd error:&e];
			if (!pipeline)
				return printf("%s\n", e.description.UTF8String), 2;
			MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor new];
			rp.colorAttachments[0].texture = target, rp.colorAttachments[0].loadAction = MTLLoadActionClear, rp.colorAttachments[0].storeAction = MTLStoreActionStore;
			if (!patches)
				rp.renderTargetArrayLength = layers;
			id<MTLCommandBuffer> cb = [queue commandBuffer];
			id<MTLRenderCommandEncoder> r = [cb renderCommandEncoderWithDescriptor:rp];
			[r setRenderPipelineState:pipeline];
			static const uint32_t ids[8] = { 5, 1, 7, 2, 0, 6, 3, 4 };
			if (patches) {
				__fp16 factors[8 * 4];
				for (int i = 0; i < 32; i++)
					factors[i] = 2;
				[r setTessellationFactorBuffer:[device newBufferWithBytes:factors length:sizeof factors options:0] offset:0 instanceStride:0];
				[r drawPatches:3 patchStart:start patchCount:4 patchIndexBuffer:indexed ? [device newBufferWithBytes:ids length:sizeof ids options:0] : nil
				    patchIndexBufferOffset:0 instanceCount:2 baseInstance:0];
			} else {
				const MTLViewport views[3] = { { 0, 0, 40, 40, 0, 1 }, { 12, 12, 40, 40, 0, 1 }, { 24, 24, 40, 40, 0, 1 } };
				const MTLScissorRect cuts[3] = { { 0, 0, 40, 40 }, { 12, 12, 40, 40 }, { 24, 24, 40, 40 } };
				[r setViewports:views count:3];
				[r setScissorRects:cuts count:3];
				[r drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3 * 7 instanceCount:layers];   // (the seventh: viewport 2 again)
			}
			[r endEncoding];
			id<MTLBuffer> out = [device newBufferWithLength:64 * 64 * 16 * layers options:0];
			id<MTLComputeCommandEncoder> k = [cb computeCommandEncoder];
			[k setComputePipelineState:back];
			[k setTexture:target atIndex:samples > 1];
			[k setBuffer:out offset:0 atIndex:0];
			[k setBytes:&samples length:4 atIndex:1];
			[k dispatchThreads:MTLSizeMake(64, 64, layers) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
			[k endEncoding];
			[cb commit];
			[cb waitUntilCompleted];
			const uint32_t (*px)[4] = out.contents;
			int bad = cb.error != nil;
			for (int i = 0; patches && i < 8; i++) {   // a pixel of each patch of both instances
				const uint32_t place = start + i % 4, id = indexed ? ids[place] : place, *is = px[(i / 4 * 8 + 2) * 64 + id * 8 + 2];
				bad += is[0] != place + 1 || is[1] != id;
			}
			for (int i = 0; !patches && i < 64 * 64 * layers; i++) {
				const int x = i % 64, y = i / 64 % 64;
				const int view = x >= 24 && y >= 24 ? 2 : x < 40 && y < 40 ? 0 : x >= 12 && x < 52 && y >= 12 && y < 52 ? 1 : -1;
				const uint32_t last[3] = { 6, 5, 7 }, *is = px[i];   // the last triangle of each viewport, counted from 1
				bad += view < 0 ? is[0] != 0 : is[0] != last[view] || is[1] != (uint32_t)(i / 4096) || is[2] != (uint32_t)view;
			}
			cases++, wrong += bad != 0;
			printf("%s %s: %d wrong\n", bad ? "FAIL" : "ok  ", patches ? (const char *[]){ "patches", "patches from the third on", "patches by an index buffer", "both" }[c]
			       : samples > 1 ? "overlapping viewports, three layers, four samples" : "overlapping viewports, three layers", bad);
		}
		printf("primitive-place-probe: %d of %d cases wrong on %s\n", wrong, cases, device.name.UTF8String);
		return wrong != 0;
	}
}
