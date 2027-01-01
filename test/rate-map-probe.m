// rate-map-probe: rasterization rate maps. Any GPU may draw finer than asked, so: a map's sizes and its two mappings fit one another and the full rate
// gives the screen; the shader's decoder says what the map says; and a pass with a map, scaled back through it, shows the picture of one without.
//   clang -fobjc-arc test/rate-map-probe.m -framework Foundation -framework Metal -o rate-map-probe && ./rate-map-probe
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>

static NSString *const kSource = @"#include <metal_stdlib>\nusing namespace metal;\n"
	"kernel void decode(constant rasterization_rate_map_data &d [[buffer(0)]], device float4 *o [[buffer(1)]], constant uint &layer [[buffer(2)]], uint i [[thread_position_in_grid]]) {\n"
	"	rasterization_rate_map_decoder m(d); float2 s = float2(i * 9, i * 6); float2 p = m.map_screen_to_physical_coordinates(s, layer); o[i] = float4(p, m.map_physical_to_screen_coordinates(p, layer)); }\n"
	"struct V { float4 p [[position]]; float2 at; };\n"
	"vertex V full(uint i [[vertex_id]]) { float2 a = float2(i == 1 ? 2 : 0, i == 2 ? 2 : 0); return { float4(a.x * 2 - 1, 1 - a.y * 2, 0, 1), a }; }\n"
	"fragment float4 paint(V v [[stage_in]]) { return float4(v.at, 0.25, 1); }\n"
	"fragment float4 back(V v [[stage_in]], constant rasterization_rate_map_data &d [[buffer(0)]], texture2d<float> t [[texture(0)]]) {\n"
	"	rasterization_rate_map_decoder m(d); constexpr sampler s(coord::pixel, filter::linear); return t.sample(s, m.map_screen_to_physical_coordinates(v.p.xy, 0)); }\n";
enum { kWide = 1000, kHigh = 700 };

int main(void) { @autoreleasepool {
	id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
	id<MTLCommandQueue> queue = [dev newCommandQueue];
	NSError *e = nil;
	id<MTLLibrary> lib = [dev newLibraryWithSource:kSource options:nil error:&e];
	if (!lib || ![dev supportsRasterizationRateMapWithLayerCount:1]) return printf("no library or no rate maps: %s\n", e.localizedDescription.UTF8String), 2;
	id<MTLComputePipelineState> decode = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"decode"] error:&e];
	id<MTLRenderPipelineState> draw[2];
	for (int k = 0; k < 2; k++) {
		MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
		d.vertexFunction = [lib newFunctionWithName:@"full"], d.fragmentFunction = [lib newFunctionWithName:k ? @"back" : @"paint"], d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA32Float;
		draw[k] = [dev newRenderPipelineStateWithDescriptor:d error:&e];
	}
	if (!decode || !draw[0] || !draw[1]) return printf("%s\n", e.localizedDescription.UTF8String), 2;
	int wrong = 0;
#define WANT(ok, ...) do { if (!(ok)) { wrong++; printf("map %d: ", k); printf(__VA_ARGS__); puts(""); } } while (0)
	for (int k = 0; k < 4; k++) {   // the full rate, a rate that falls to the sides, one falling in a corner, two layers
		const float across[3][4] = { { 1, 1, 1, 1 }, { .5, 1, 1, .5 }, { 1, 1, .5, .25 } }, down[3][3] = { { 1, 1, 1 }, { .5, 1, .5 }, { 1, .5, .25 } };
		const int layers = k == 3 ? 2 : 1;
		MTLRasterizationRateMapDescriptor *d = [MTLRasterizationRateMapDescriptor rasterizationRateMapDescriptorWithScreenSize:MTLSizeMake(kWide, kHigh, 0)];
		for (int l = 0; l < layers; l++)
			[d setLayer:[[MTLRasterizationRateLayerDescriptor alloc] initWithSampleCount:MTLSizeMake(4, 3, 0) horizontal:across[layers == 2 ? l : k] vertical:down[layers == 2 ? l : k]] atIndex:l];
		d.label = @"probe";
		id<MTLRasterizationRateMap> m = [dev newRasterizationRateMapWithDescriptor:d];
		if (!m) { WANT(NO, "none made"); continue; }
		WANT(m.device == dev && [m.label isEqual:@"probe"] && m.layerCount == layers && m.screenSize.width == kWide && m.screenSize.height == kHigh, "its properties");
		WANT(m.physicalGranularity.width && m.physicalGranularity.height, "no granularity");
		const MTLSizeAndAlign z = m.parameterBufferSizeAndAlign;
		id<MTLBuffer> data = [dev newBufferWithLength:z.size + 256 options:0], out = [dev newBufferWithLength:112 * 16 options:0];
		[m copyParameterDataToBuffer:data offset:256];
		for (uint32_t l = 0; l < layers; l++) {
			const MTLSize p = [m physicalSizeForLayer:l];
			WANT(p.width && p.width <= kWide && p.height && p.height <= kHigh && (k || (p.width == kWide && p.height == kHigh)), "layer %u has %lu x %lu pixels", l, p.width, p.height);
			id<MTLCommandBuffer> cb = [queue commandBuffer];
			id<MTLComputeCommandEncoder> c = [cb computeCommandEncoder];
			[c setComputePipelineState:decode]; [c setBuffer:data offset:256 atIndex:0]; [c setBuffer:out offset:0 atIndex:1]; [c setBytes:&l length:4 atIndex:2];
			[c dispatchThreads:MTLSizeMake(112, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
			[c endEncoding]; [cb commit]; [cb waitUntilCompleted];
			const float (*o)[4] = out.contents;
			int off = 0;
			for (int i = 0; i < 112; i++) {
				const MTLCoordinate2D s = { i * 9, i * 6 }, q = [m mapScreenToPhysicalCoordinates:s forLayer:l], b = [m mapPhysicalToScreenCoordinates:q forLayer:l];
				off += fabsf(b.x - s.x) > .1 || fabsf(b.y - s.y) > .1 || q.x > p.width + .1 || q.y > p.height + .1 || fabsf(o[i][0] - q.x) > .1 || fabsf(o[i][1] - q.y) > .1 || fabsf(o[i][2] - s.x) > .1 || fabsf(o[i][3] - s.y) > .1;
			}
			WANT(!off && !cb.error, "layer %u: %d of 112 places off", l, off);
		}
		if (layers == 2) continue;
		const MTLSize p = [m physicalSizeForLayer:0];
		MTLTextureDescriptor *t = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float width:p.width height:p.height mipmapped:NO];
		t.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead, t.storageMode = MTLStorageModePrivate;
		id<MTLTexture> small = [dev newTextureWithDescriptor:t];
		t.width = kWide, t.height = kHigh;
		id<MTLTexture> screen = [dev newTextureWithDescriptor:t];
		id<MTLBuffer> pixels = [dev newBufferWithLength:kWide * kHigh * 16 options:0];
		id<MTLCommandBuffer> cb = [queue commandBuffer];
		for (int pass = 0; pass < 2; pass++) {
			MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
			rp.colorAttachments[0].texture = pass ? screen : small, rp.colorAttachments[0].loadAction = MTLLoadActionClear, rp.colorAttachments[0].storeAction = MTLStoreActionStore;
			if (!pass) rp.rasterizationRateMap = m;
			id<MTLRenderCommandEncoder> r = [cb renderCommandEncoderWithDescriptor:rp];
			[r setRenderPipelineState:draw[pass]]; [r setViewport:(MTLViewport){ 0, 0, kWide, kHigh, 0, 1 }];
			if (pass) [r setFragmentBuffer:data offset:256 atIndex:0], [r setFragmentTexture:small atIndex:0];
			[r drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
			[r endEncoding];
		}
		id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
		[b copyFromTexture:screen sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(kWide, kHigh, 1) toBuffer:pixels destinationOffset:0 destinationBytesPerRow:kWide * 16 destinationBytesPerImage:0];
		[b endEncoding]; [cb commit]; [cb waitUntilCompleted];
		const float (*c)[4] = pixels.contents;
		int off = 0;
		for (int y = 8; y < kHigh - 8; y++) for (int x = 8; x < kWide - 8; x++)   // (within eight pixels, two of the lowest rate, and so far from the edges)
			off += fabsf(c[y * kWide + x][0] - (x + .5f) / kWide) > 8.f / kWide || fabsf(c[y * kWide + x][1] - (y + .5f) / kHigh) > 8.f / kHigh || fabsf(c[y * kWide + x][2] - .25f) > 1e-4;
		WANT(!off && !cb.error, "%d pixels off", off);
	}
	printf("rate-map-probe: %d wrong\n", wrong);
	return wrong != 0;
} }
