// reported-properties-probe: what Metal's objects say of themselves: a resource's hazard tracking, cache mode and options (asked for, by default,
// from a heap), a texture's usage, a pipeline's most threads a threadgroup, an argument buffer's length, and the reflection of a kernel's [[stage_in]] buffers and of a mesh pipeline's
// functions. Right on an M5 too. Exit 1 when something is reported wrong.
//
//   clang -arch x86_64 -mmacosx-version-min=13.0 -fobjc-arc -framework Metal -framework Foundation test/reported-properties-probe.m -o reported-properties-probe
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

static int bad, all;
static void is(NSString *what, NSUInteger got, NSUInteger want)
{
	all++;
	if (got != want)
		bad++, printf("%s: %lu, not %lu\n", what.UTF8String, (unsigned long)got, (unsigned long)want);
}
static void resource(NSString *what, id<MTLResource> r, MTLCPUCacheMode cache, MTLStorageMode storage, MTLHazardTrackingMode hazard)
{
	is([what stringByAppendingString:@" cpuCacheMode"], r.cpuCacheMode, cache);
	is([what stringByAppendingString:@" hazardTrackingMode"], r.hazardTrackingMode, hazard);
	is([what stringByAppendingString:@" resourceOptions"], r.resourceOptions, cache | storage << MTLResourceStorageModeShift | hazard << MTLResourceHazardTrackingModeShift);
}
static NSString *namesOf(NSArray<id<MTLBinding>> *bindings) { return [[bindings valueForKey:@"name"] componentsJoinedByString:@" "] ?: @"(none)"; }
static void names(NSString *what, NSArray<id<MTLBinding>> *bindings, NSString *want)
{
	all++;
	if (![namesOf(bindings) isEqual:want])
		bad++, printf("%s: \"%s\", not \"%s\"\n", what.UTF8String, namesOf(bindings).UTF8String, want.UTF8String);
}

static NSString *const kSource = @"#include <metal_stdlib>\nusing namespace metal;\n"
"struct In { float2 a [[attribute(0)]]; uint b [[attribute(1)]]; };\n"
"kernel void staged(In in [[stage_in]], device float2 *o [[buffer(1)]], uint i [[thread_position_in_grid]]) { o[i] = in.a * in.b; }\n"
"kernel void plain(device float *p [[buffer(0)]], uint i [[thread_position_in_grid]]) { p[i] = i; }\n"
"[[kernel, max_total_threads_per_threadgroup(96)]] void small(device float *p [[buffer(0)]], uint i [[thread_position_in_grid]]) { p[i] = i; }\n"
"struct Row { packed_float3 a; device uint *b; }; struct Wide { float3 a; device uint *b; }; struct Rows { device uint *a; struct { device uint *b; packed_float3 c; } in; };\n"
"kernel void rows(constant Row *r [[buffer(0)]], constant Wide *w [[buffer(1)]], constant Rows *n [[buffer(2)]], device float *o [[buffer(3)]]) { o[0] = r[1].a.x + w[1].a.x + n[1].in.c.x; }\n"
"struct Pay { uint a; }; struct V { float4 p [[position]]; };\n"
"using M = metal::mesh<V, void, 3, 1, topology::triangle>;\n"
"[[object]] void ob(object_data Pay &pay [[payload]], mesh_grid_properties g, constant uint &n [[buffer(2)]]) { pay.a = n; g.set_threadgroups_per_grid(uint3(1)); }\n"
"[[mesh]] void me(M m, const object_data Pay &pay [[payload]], constant float4 *corners [[buffer(3)]], uint i [[thread_index_in_threadgroup]])\n"
"{ if (i == 0) { m.set_primitive_count(1); for (uint k = 0; k < 3; k++) { V v; v.p = corners[k] + pay.a; m.set_vertex(k, v); m.set_index(k, k); } } }\n"
"fragment float4 fr(constant float4 &colour [[buffer(4)]]) { return colour; }\n";

int main(void)
{
	@autoreleasepool {
		id<MTLDevice> d = MTLCreateSystemDefaultDevice();
		NSError *e = nil;
		id<MTLLibrary> lib = [d newLibraryWithSource:kSource options:nil error:&e];
		if (!lib)
			return puts(e.description.UTF8String), 1;
		enum { Tracked = MTLHazardTrackingModeTracked, Untracked = MTLHazardTrackingModeUntracked };
		MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:64 height:64 mipmapped:NO];
		td.storageMode = MTLStorageModePrivate;
		resource(@"a texture", [d newTextureWithDescriptor:td], 0, MTLStorageModePrivate, Tracked);
		// A texture of unknown usage can be used in every way, and says so (Core Image makes no picture of one that is not to be read)
		const MTLTextureUsage asked = td.usage;
		td.usage = MTLTextureUsageUnknown;
		is(@"unknown usage", [d newTextureWithDescriptor:td].usage,
		   MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | MTLTextureUsageRenderTarget | MTLTextureUsagePixelFormatView);
		td.usage = asked;
		td.hazardTrackingMode = Untracked;
		id<MTLTexture> untracked = [d newTextureWithDescriptor:td];
		resource(@"an untracked texture", untracked, 0, MTLStorageModePrivate, Untracked);
		resource(@"its view", [untracked newTextureViewWithPixelFormat:MTLPixelFormatRGBA8Unorm_sRGB], 0, MTLStorageModePrivate, Untracked);
		td.hazardTrackingMode = MTLHazardTrackingModeDefault;
		resource(@"a buffer", [d newBufferWithLength:4096 options:0], 0, 0, Tracked);
		resource(@"a write-combined untracked buffer", [d newBufferWithLength:4096 options:MTLResourceCPUCacheModeWriteCombined | MTLResourceHazardTrackingModeUntracked],
		         MTLCPUCacheModeWriteCombined, 0, Untracked);
		for (int tracked = 0; tracked < 2; tracked++) {
			MTLHeapDescriptor *hd = [MTLHeapDescriptor new];
			hd.size = 1 << 20;
			hd.storageMode = MTLStorageModePrivate;
			if (tracked)
				hd.hazardTrackingMode = Tracked;
			id<MTLHeap> heap = [d newHeapWithDescriptor:hd];
			NSString *of = tracked ? @"a tracked heap" : @"a heap";
			resource(of, (id<MTLResource>)heap, 0, MTLStorageModePrivate, tracked ? Tracked : Untracked);
			resource([of stringByAppendingString:@"'s buffer"], [heap newBufferWithLength:4096 options:MTLResourceStorageModePrivate], 0, MTLStorageModePrivate, tracked ? Tracked : Untracked);
			resource([of stringByAppendingString:@"'s texture"], [heap newTextureWithDescriptor:td], 0, MTLStorageModePrivate, tracked ? Tracked : Untracked);
			// (its mode, whatever is asked for)
			const MTLResourceOptions other = MTLResourceStorageModePrivate | (tracked ? MTLResourceHazardTrackingModeUntracked : MTLResourceHazardTrackingModeTracked);
			resource([of stringByAppendingString:@"'s buffer asked otherwise"], [heap newBufferWithLength:4096 options:other], 0, MTLStorageModePrivate, tracked ? Tracked : Untracked);
		}

		MTLComputePipelineDescriptor *cd = [MTLComputePipelineDescriptor new];
		cd.computeFunction = [lib newFunctionWithName:@"plain"];
		cd.maxTotalThreadsPerThreadgroup = 64;
		is(@"most threads, the descriptor's", [d newComputePipelineStateWithDescriptor:cd options:0 reflection:nil error:&e].maxTotalThreadsPerThreadgroup, 64);
		is(@"most threads, the function's", [d newComputePipelineStateWithFunction:[lib newFunctionWithName:@"small"] error:&e].maxTotalThreadsPerThreadgroup, 96);
		id<MTLFunction> rows = [lib newFunctionWithName:@"rows"];   // (an array's elements lie this far apart)
		is(@"an argument buffer's length, packed_float3 first", [rows newArgumentEncoderWithBufferIndex:0].encodedLength, 24);
		is(@"an argument buffer's length, float3 first", [rows newArgumentEncoderWithBufferIndex:1].encodedLength, 32);
		is(@"an argument buffer's length, packed_float3 in a struct in it", [rows newArgumentEncoderWithBufferIndex:2].encodedLength, 32);
		cd = [MTLComputePipelineDescriptor new];
		cd.computeFunction = [lib newFunctionWithName:@"staged"];
		MTLStageInputOutputDescriptor *in = [MTLStageInputOutputDescriptor stageInputOutputDescriptor];
		in.attributes[0].format = MTLAttributeFormatFloat2;
		in.attributes[1].format = MTLAttributeFormatUInt;
		in.attributes[1].offset = 8;
		in.layouts[0].stride = 12;
		in.layouts[0].stepFunction = MTLStepFunctionThreadPositionInGridX;
		cd.stageInputDescriptor = in;
		MTLComputePipelineReflection *cr = nil;
		[d newComputePipelineStateWithDescriptor:cd options:MTLPipelineOptionArgumentInfo reflection:&cr error:&e];
		names(@"a kernel with stage_in", cr.bindings, @"stageInBuffer.0 o");
		cd.maxTotalThreadsPerThreadgroup = 64;
		dispatch_semaphore_t made = dispatch_semaphore_create(0);
		[d newComputePipelineStateWithDescriptor:cd options:MTLPipelineOptionArgumentInfo completionHandler:^(id<MTLComputePipelineState> p, MTLComputePipelineReflection *r, NSError *why) {
			is(@"most threads, made asynchronously", p.maxTotalThreadsPerThreadgroup, 64);
			names(@"a kernel with stage_in, made asynchronously", r.bindings, @"stageInBuffer.0 o");
			dispatch_semaphore_signal(made);
		}];
		dispatch_semaphore_wait(made, DISPATCH_TIME_FOREVER);

		MTLMeshRenderPipelineDescriptor *md = [MTLMeshRenderPipelineDescriptor new];
		md.objectFunction = [lib newFunctionWithName:@"ob"];
		md.meshFunction = [lib newFunctionWithName:@"me"];
		md.fragmentFunction = [lib newFunctionWithName:@"fr"];
		md.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
		MTLRenderPipelineReflection *mr = nil;
		if (![d newRenderPipelineStateWithMeshDescriptor:md options:MTLPipelineOptionArgumentInfo reflection:&mr error:&e])
			bad++, puts(e.description.UTF8String);
		names(@"an object function", mr.objectBindings, @"pay n");
		names(@"a mesh function", mr.meshBindings, @"pay corners");
		names(@"a mesh pipeline's fragment function", mr.fragmentBindings, @"colour");

		// Views: made of their texture, over its buffer; a swizzled one is to read only
		MTLTextureDescriptor *bt = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:32 height:8 mipmapped:NO];
		bt.usage = MTLTextureUsageShaderRead;
		id<MTLBuffer> under = [d newBufferWithLength:65536 options:MTLResourceStorageModePrivate];
		bt.storageMode = MTLStorageModePrivate;
		id<MTLTexture> over = [under newTextureWithDescriptor:bt offset:512 bytesPerRow:256];
		id<MTLTexture> view = [over newTextureViewWithPixelFormat:MTLPixelFormatRGBA8Unorm], view2 = [view newTextureViewWithPixelFormat:MTLPixelFormatRGBA8Unorm];
		is(@"a buffer's texture is made of the buffer", over.rootResource == under, 1);
		is(@"its view is made of it", view.rootResource == over && view.parentTexture == over, 1);
		is(@"a view of the view of the view", view2.rootResource == view && view2.parentTexture == view, 1);
		is(@"a view is over the buffer", view2.buffer == under, 1);
		is(@"at its offset", view2.bufferOffset, 512);
		is(@"with its rows", view2.bufferBytesPerRow, 256);
		bt.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | MTLTextureUsageRenderTarget | MTLTextureUsagePixelFormatView;
		id<MTLTexture> all4 = [d newTextureWithDescriptor:bt];
		is(@"a texture's usage", all4.usage, 23);
		is(@"a swizzled view's usage", [all4 newTextureViewWithPixelFormat:MTLPixelFormatRGBA8Unorm textureType:MTLTextureType2D levels:NSMakeRange(0, 1) slices:NSMakeRange(0, 1)
		                                                           swizzle:MTLTextureSwizzleChannelsMake(5, 4, 3, 2)].usage, 17);
	}
	printf("%d of %d wrong\n", bad, all);
	return bad != 0;
}
