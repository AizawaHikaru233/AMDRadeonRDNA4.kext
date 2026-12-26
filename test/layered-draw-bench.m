// layered-draw-bench: what a draw into several layers or viewports costs. A command buffer is one pass of 20 draws of a grid of triangles,
// an instance a layer: into the 6 faces of a cube (256 x 256), into the 4 slices of a shadow map (1024 x 1024, depth only), or through 4
// viewports of one 1024 x 1024 target, of few vertices or of many. The controls draw the same instances into one slice, their vertex
// function naming neither layer nor viewport. The cases take turns, after ten rounds not counted, for sixteen seconds at most. A row of
// each layer is compared with what the CPU expects after every round, outside of the times. Exit 1 when one is wrong.
//
//   clang -O2 -arch x86_64 -mmacosx-version-min=13.0 -fobjc-arc -framework Metal -framework Foundation test/layered-draw-bench.m -o layered-draw-bench
//   ./layered-draw-bench [samples a case, default 200 [a case's name]]   (RDNA4_LAYERDRAWS=0: a draw for each layer and viewport)
//
// A line a case: RESULT <case> <vertices of a grid> n=<samples> <what>=<median>/<least>/<most> ..., in microseconds a command buffer.
// encode: the CPU, until endEncoding. commit: the call. total: from the first call of the encoding until the completed handler runs. gpu:
// GPUStartTime to GPUEndTime.
#import <Metal/Metal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static NSString *const kSource = @R"(
#include <metal_stdlib>
using namespace metal;
struct U { float4x4 turn; uint side, draw; };   // the grid's cells a side
struct P { float4 position [[position]]; float4 colour [[flat]]; };
struct L { float4 position [[position]]; float4 colour [[flat]]; uint layer [[render_target_array_index]]; };
struct V { float4 position [[position]]; float4 colour [[flat]]; uint viewport [[viewport_array_index]]; };
struct F { float4 colour [[flat]]; };
// The grid fills the target; each draw is nearer than the one before
static float4 place(uint v, uint i, constant U &u) {
	const uint cell = v / 6, k = v % 6, corner = k < 3 ? k : 6 - k;
	const float2 p = float2(cell % u.side + (corner & 1), cell / u.side + (corner >> 1)) / u.side * 2 - 1;
	return u.turn * float4(p.x, -p.y, (64 - u.draw - 0.125 * i) / 128, 1);
}
static float4 paint(uint i, constant U &u) { return float4(10 + i, 20 + u.draw, 30, 40) / 255; }
vertex P plain(uint v [[vertex_id]], uint i [[instance_id]], constant U &u [[buffer(0)]]) { return { place(v, i, u), paint(i, u) }; }
vertex L layers(uint v [[vertex_id]], uint i [[instance_id]], constant U &u [[buffer(0)]]) { return { place(v, i, u), paint(i, u), i }; }
vertex V viewports(uint v [[vertex_id]], uint i [[instance_id]], constant U &u [[buffer(0)]]) { return { place(v, i, u), paint(i, u), i }; }
fragment float4 colour(F in [[stage_in]]) { return in.colour; }
)";

typedef struct { float turn[4][4]; uint32_t side, draw, pad[2]; } U;
enum { Cube, Shadow, Views, Kinds };
enum { kDraws = 20, kWarmUp = 10, kSeconds = 16 };
typedef struct { const char *name; int kind, side; BOOL control; } Case;
static const Case kCases[] = {
	{ "cube", Cube, 2 }, { "cube-control", Cube, 2, YES }, { "cube", Cube, 50 }, { "cube-control", Cube, 50, YES },
	{ "shadow", Shadow, 2 }, { "shadow-control", Shadow, 2, YES }, { "shadow", Shadow, 50 }, { "shadow-control", Shadow, 50, YES },
	{ "viewports", Views, 2 }, { "viewports-control", Views, 2, YES }, { "viewports", Views, 50 }, { "viewports-control", Views, 50, YES },
};
enum { kCaseCount = sizeof kCases / sizeof kCases[0] };
enum { Encode, Commit, Total, Gpu, Times };

static int less(const void *a, const void *b) { return *(const double *)a < *(const double *)b ? -1 : *(const double *)a > *(const double *)b; }
static uint64_t now(void) { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }

static void finish(id<MTLCommandBuffer> cb, const char *name, uint64_t *done)
{
	dispatch_semaphore_t sem = dispatch_semaphore_create(0);
	[cb addCompletedHandler:^(id<MTLCommandBuffer> b) { *done = now(), dispatch_semaphore_signal(sem); }];
	[cb commit];
	const uint64_t committed = now();
	if (dispatch_semaphore_wait(sem, dispatch_time(DISPATCH_TIME_NOW, 10 * NSEC_PER_SEC)) || cb.status != MTLCommandBufferStatusCompleted) {
		printf("WRONG %s: %s\n", name, cb.error ? cb.error.localizedDescription.UTF8String : "not done in 10 s: stopped");
		_exit(1);
	}
	done[1] = committed;
}

int main(int argc, char **argv)
{
	setvbuf(stdout, NULL, _IOLBF, 0);
	alarm(38);
	@autoreleasepool {
		const int samples = MIN(MAX(argc > 1 ? atoi(argv[1]) : 200, 1), 5000);
		id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
		id<MTLCommandQueue> queue = [dev newCommandQueue];
		NSError *error = nil;
		id<MTLLibrary> lib = [dev newLibraryWithSource:kSource options:nil error:&error];
		static const int layersOf[Kinds] = { 6, 4, 4 }, sizeOf[Kinds] = { 256, 1024, 1024 };
		id<MTLTexture> target[Kinds];
		id<MTLRenderPipelineState> draw[Kinds][2];
		for (int k = 0; k < Kinds; k++) {
			MTLTextureDescriptor *td = [MTLTextureDescriptor new];
			td.textureType = k == Cube ? MTLTextureTypeCube : k == Shadow ? MTLTextureType2DArray : MTLTextureType2D;
			td.pixelFormat = k == Shadow ? MTLPixelFormatDepth32Float : MTLPixelFormatRGBA8Unorm;
			td.width = td.height = sizeOf[k], td.arrayLength = k == Shadow ? 4 : 1;
			td.storageMode = MTLStorageModePrivate, td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
			target[k] = [dev newTextureWithDescriptor:td];
			for (int control = 0; control < 2; control++) {
				MTLRenderPipelineDescriptor *pd = [MTLRenderPipelineDescriptor new];
				pd.vertexFunction = [lib newFunctionWithName:control ? @"plain" : k == Views ? @"viewports" : @"layers"];
				pd.fragmentFunction = k == Shadow ? nil : [lib newFunctionWithName:@"colour"];
				pd.inputPrimitiveTopology = MTLPrimitiveTopologyClassTriangle;
				pd.colorAttachments[0].pixelFormat = k == Shadow ? MTLPixelFormatInvalid : td.pixelFormat;
				pd.depthAttachmentPixelFormat = k == Shadow ? td.pixelFormat : MTLPixelFormatInvalid;
				draw[k][control] = [dev newRenderPipelineStateWithDescriptor:pd error:&error];
				if (!target[k] || !draw[k][control])
					return printf("not set up: %s\n", error.localizedDescription.UTF8String), 1;
			}
		}
		MTLDepthStencilDescriptor *dd = [MTLDepthStencilDescriptor new];
		dd.depthCompareFunction = MTLCompareFunctionLess, dd.depthWriteEnabled = YES;
		id<MTLDepthStencilState> nearer = [dev newDepthStencilStateWithDescriptor:dd];
		enum { kRow = 4096 };
		id<MTLBuffer> rows = [dev newBufferWithLength:6 * kRow options:MTLResourceStorageModeShared];
		double *times[kCaseCount][Times];
		for (int c = 0; c < kCaseCount; c++)
			for (int k = 0; k < Times; k++)
				times[c][k] = calloc(samples, sizeof(double));
		int wrong = 0, counted = 0;
		const uint64_t end = now() + kSeconds * NSEC_PER_SEC;
		BOOL last = NO;
		for (int s = -kWarmUp; !last; s++) {   // the cases in turn, so that a drift of the clocks is in all of them
			last = s == samples - 1 || (s >= 0 && now() > end), counted = MAX(s + 1, 0);
			for (int c = 0; c < kCaseCount; c++) @autoreleasepool {
				const Case *of = &kCases[c];
				const int layers = layersOf[of->kind], size = sizeOf[of->kind];
				if (argc > 2 && strcmp(argv[2], of->name))
					continue;
				const uint64_t from = now();
				id<MTLCommandBuffer> cb = [queue commandBuffer];
				MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
				if (of->kind == Shadow) {
					rp.depthAttachment.texture = target[Shadow], rp.depthAttachment.clearDepth = 1;
					rp.depthAttachment.loadAction = MTLLoadActionClear, rp.depthAttachment.storeAction = MTLStoreActionStore;
				} else {
					rp.colorAttachments[0].texture = target[of->kind];
					rp.colorAttachments[0].loadAction = MTLLoadActionClear, rp.colorAttachments[0].storeAction = MTLStoreActionStore;
				}
				if (of->kind != Views && !of->control)
					rp.renderTargetArrayLength = layers;
				id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:rp];
				[e setRenderPipelineState:draw[of->kind][of->control]];
				if (of->kind == Shadow)
					[e setDepthStencilState:nearer];
				if (of->kind == Views && !of->control) {
					MTLViewport v[4];
					MTLScissorRect r[4];
					for (int k = 0; k < 4; k++)
						v[k] = (MTLViewport){ k % 2 * size / 2, k / 2 * size / 2, size / 2, size / 2, 0, 1 },
						r[k] = (MTLScissorRect){ k % 2 * size / 2, k / 2 * size / 2, size / 2, size / 2 };
					[e setViewports:v count:4], [e setScissorRects:r count:4];
				}
				for (int d = 0; d < kDraws; d++) {
					const U u = { { { 1, 0, 0, 0 }, { 0, 1, 0, 0 }, { 0, 0, 1, 0 }, { 0, 0, 0, 1 } }, of->side, d };
					[e setVertexBytes:&u length:sizeof u atIndex:0];
					[e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6 * of->side * of->side instanceCount:layers];
				}
				[e endEncoding];
				const uint64_t encoded = now();
				static uint64_t done[2];
				finish(cb, of->name, done);
				if (s >= 0)
					times[c][Encode][s] = (encoded - from) / 1e3, times[c][Commit][s] = (done[1] - encoded) / 1e3, times[c][Total][s] = (done[0] - from) / 1e3,
					times[c][Gpu][s] = (cb.GPUEndTime - cb.GPUStartTime) * 1e6;

				// a row of each layer, or of each viewport
				const int slices = of->kind == Views ? 1 : layers, lines = of->kind == Views ? 2 : 1;
				memset(rows.contents, 0xff, rows.length);
				cb = [queue commandBuffer];
				id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
				for (int k = 0; k < slices * lines; k++)
					[b copyFromTexture:target[of->kind] sourceSlice:k / lines sourceLevel:0
					      sourceOrigin:MTLOriginMake(0, lines == 2 ? size / 4 + k * size / 2 : size / 2 + 1, 0) sourceSize:MTLSizeMake(size, 1, 1)
					          toBuffer:rows destinationOffset:k * kRow destinationBytesPerRow:kRow destinationBytesPerImage:kRow];
				[b endEncoding];
				uint64_t copied[2];
				finish(cb, of->name, copied);
				int bad = 0;
				for (int k = 0; k < slices * lines; k++)
					for (int x = 0; x < size; x++) {
						const uint8_t *at = (const uint8_t *)rows.contents + k * kRow + 4 * x;
						int i = of->kind == Views ? 2 * k + (x >= size / 2) : k;   // the instance seen there
						if (of->control && of->kind != Views && k)
							continue;   // (not drawn)
						if (of->control)
							i = layers - 1;
						if (of->kind == Shadow) {
							float z;
							memcpy(&z, at, 4);
							bad += z != (64 - (kDraws - 1) - 0.125f * i) / 128;
						} else {
							const uint8_t want[4] = { 10 + i, 20 + kDraws - 1, 30, 40 };
							bad += memcmp(at, want, 4) != 0;
						}
					}
				if (bad && wrong++ < 20)
					printf("WRONG %s %d: %d pixels in round %d\n", of->name, 6 * of->side * of->side, bad, s);
			}
		}
		printf("%s; microseconds a command buffer, median/least/most\n", dev.name.UTF8String);
		for (int c = 0; c < kCaseCount; c++) {
			if (argc > 2 && strcmp(argv[2], kCases[c].name))
				continue;
			static const char *const names[Times] = { "encode", "commit", "total", "gpu" };
			printf("RESULT %s %d n=%d", kCases[c].name, 6 * kCases[c].side * kCases[c].side, counted);
			for (int k = 0; k < Times; k++) {
				double *v = times[c][k];
				qsort(v, counted, sizeof *v, less);
				printf(" %s=%.1f/%.1f/%.1f", names[k], v[counted / 2], v[0], v[counted - 1]);
			}
			printf("\n");
		}
		printf("%d command buffers wrong\n", wrong);
		return wrong != 0;
	}
}
