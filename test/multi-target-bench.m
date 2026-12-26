// multi-target-bench: the time of a frame drawn into 1, 2, 4 and 8 colour attachments at once: 1000 small draws, 16 of the whole target,
// opaque and blended, and a G-buffer of four formats with depth. One attachment is the control: how a driver draws into several does not
// move it. The cases take turns, a frame each a round, after two rounds not counted, for six seconds at most. A row and a column of every
// attachment are compared with the CPU, in the first round and the last. Exit 1 when a pixel is wrong or a frame fails.
//
//   clang -O2 -arch x86_64 -mmacosx-version-min=13.0 -fobjc-arc -framework Metal -framework Foundation test/multi-target-bench.m -o multi-target-bench
//   ./multi-target-bench [frames a case, default 40 [case, from 0: only that one]]   (RDNA4_MRT=0: the driver draws once for each attachment)
//
// A line a case: RESULT <case> <attachments> n=<frames> <what>=<median>/<least>/<most> ..., in milliseconds. gpu: GPUStartTime to
// GPUEndTime, which in this driver begins when its work queue takes the command buffer up. encode: the CPU, until endEncoding. done: from
// the commit until the completed handler runs.
#import <Metal/Metal.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>

enum { kWidth = 1920, kHeight = 1080, kColumns = 40, kRows = 25, kSmall = kColumns * kRows, kLarge = 16, kMost = 400, kSeconds = 6 };
enum { kRowBytes = kWidth * 8, kColumnBytes = 256, kBackBytes = kRowBytes + kColumnBytes * kHeight, kX = 1003, kY = 507 };
enum { Gpu, Encode, Done, Times };
enum { kBlend = 1, kWhole = 2, kGBuffer = 4 };
typedef struct { const char *name; int targets, flags; } Case;
static const Case kCases[] = {
	{ "small", 1, 0 }, { "small", 2, 0 }, { "small", 4, 0 }, { "small", 8, 0 },
	{ "whole", 1, kWhole }, { "whole", 2, kWhole }, { "whole", 4, kWhole }, { "whole", 8, kWhole },
	{ "small-blended", 1, kBlend }, { "small-blended", 4, kBlend }, { "whole-blended", 1, kWhole | kBlend }, { "whole-blended", 4, kWhole | kBlend },
	{ "gbuffer-meshes", 1, kGBuffer }, { "gbuffer-meshes", 4, kGBuffer }, { "gbuffer-whole", 1, kGBuffer | kWhole }, { "gbuffer-whole", 4, kGBuffer | kWhole },
};
enum { kCaseCount = sizeof kCases / sizeof kCases[0] };

static NSString *sourceOf(int targets)
{
	NSMutableString *s = [NSMutableString stringWithString:@"#include <metal_stdlib>\nusing namespace metal;\n"
	    "struct V { float4 at [[position]]; float2 uv; };\n"
	    // a rectangle (x0, y0, x1, y1) of n x n cells, two triangles each
	    "vertex V vs(uint v [[vertex_id]], constant float4 &r [[buffer(0)]], constant uint &n [[buffer(1)]]) {\n"
	    "  const uint q = v / 6, c = v % 6; const float2 k = (float2(q % n, q / n) + float2(c == 1 || c == 2 || c == 4, c == 2 || c == 4 || c == 5)) / n;\n"
	    "  const float2 p = mix(r.xy, r.zw, k); return { float4(p.x * 2 - 1, 1 - p.y * 2, 0.5, 1), k }; }\n"
	    "struct O {\n"];
	for (int k = 0; k < targets; k++)
		[s appendFormat:@"  float4 c%d [[color(%d)]];\n", k, k];
	[s appendString:@"};\nfragment O fs(V i [[stage_in]]) {\n  O o; const float s = saturate(dot(i.uv, i.uv) + 1); // 1, as the compiler cannot know\n"];
	for (int k = 0; k < targets; k++)
		[s appendFormat:@"  o.c%d = float4(%d.0 / 8, 0.5 * s, 0.25, 0.5);\n", k, k + 1];
	[s appendString:@"  return o; }\n"];
	return s;
}

// the largest difference of the pixel's channels from the shader's colour, its red, green and blue times `scale` (alpha is not blended)
static double offBy(const uint8_t *px, MTLPixelFormat format, int k, double scale)
{
	const double want[4] = { (k + 1) / 8.0 * scale, 0.5 * scale, 0.25 * scale, 0.5 };
	double most = 0;
	for (int c = 0; c < 4; c++) {
		if (format == MTLPixelFormatRGB10A2Unorm && c == 3)
			continue;   // (two bits: 0.5 is either of two values)
		const double is = format == MTLPixelFormatRGBA8Unorm ? px[c] / 255.0 : format == MTLPixelFormatBGRA8Unorm ? px[c < 3 ? 2 - c : 3] / 255.0 :
		                  format == MTLPixelFormatRGB10A2Unorm ? (*(const uint32_t *)px >> 10 * c & 1023) / 1023.0 : ((const __fp16 *)px)[c];
		most = fabs(is - want[c]) <= most ? most : fabs(is - want[c]);
	}
	return most;
}

static int byValue(const void *a, const void *b) { return *(const double *)a < *(const double *)b ? -1 : *(const double *)a > *(const double *)b; }

int main(int argc, char **argv)
{
	int frames = argc > 1 ? atoi(argv[1]) : 40, wrong = 0, counted = 0;
	const int only = argc > 2 ? atoi(argv[2]) : -1;   // (in turns, a long case before a short one keeps the card's clock up)
	frames = frames < 1 ? 1 : frames > kMost ? kMost : frames;
	static double times[kCaseCount][Times][kMost];
	id<MTLDevice> device = MTLCreateSystemDefaultDevice();
	id<MTLCommandQueue> queue = [device newCommandQueue];
	static const MTLPixelFormat plain[1] = { MTLPixelFormatRGBA8Unorm };
	static const MTLPixelFormat mixed[4] = { MTLPixelFormatRGBA8Unorm, MTLPixelFormatRGB10A2Unorm, MTLPixelFormatRGBA16Float, MTLPixelFormatBGRA8Unorm };
	id<MTLRenderPipelineState> pipelines[kCaseCount];
	id<MTLTexture> textures[2][8], depth;
	MTLTextureDescriptor *t = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:plain[0] width:kWidth height:kHeight mipmapped:NO];
	t.storageMode = MTLStorageModePrivate, t.usage = MTLTextureUsageRenderTarget;
	for (int k = 0; k < 8; k++) {
		t.pixelFormat = plain[0], textures[0][k] = [device newTextureWithDescriptor:t];
		t.pixelFormat = mixed[k & 3], textures[1][k] = k < 4 ? [device newTextureWithDescriptor:t] : nil;
	}
	t.pixelFormat = MTLPixelFormatDepth32Float, depth = [device newTextureWithDescriptor:t];
	MTLDepthStencilDescriptor *dd = [MTLDepthStencilDescriptor new];
	dd.depthCompareFunction = MTLCompareFunctionLessEqual, dd.depthWriteEnabled = YES;
	id<MTLDepthStencilState> tested = [device newDepthStencilStateWithDescriptor:dd];
	for (int c = 0; c < kCaseCount; c++) {
		NSError *error = nil;
		id<MTLLibrary> library = [device newLibraryWithSource:sourceOf(kCases[c].targets) options:nil error:&error];
		MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
		d.vertexFunction = [library newFunctionWithName:@"vs"], d.fragmentFunction = [library newFunctionWithName:@"fs"];
		if (kCases[c].flags & kGBuffer)
			d.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
		for (int k = 0; k < kCases[c].targets; k++) {
			d.colorAttachments[k].pixelFormat = kCases[c].flags & kGBuffer ? mixed[k] : plain[0];
			d.colorAttachments[k].blendingEnabled = (kCases[c].flags & kBlend) != 0;
			d.colorAttachments[k].sourceRGBBlendFactor = MTLBlendFactorSourceAlpha, d.colorAttachments[k].destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
		}
		pipelines[c] = [device newRenderPipelineStateWithDescriptor:d error:&error];
		if (!pipelines[c]) {
			printf("no pipeline for %s, %d: %s\n", kCases[c].name, kCases[c].targets, error.localizedDescription.UTF8String);
			return 1;
		}
	}
	id<MTLBuffer> back = [device newBufferWithLength:8 * kBackBytes options:MTLResourceStorageModeShared];
	const uint64_t end = clock_gettime_nsec_np(CLOCK_UPTIME_RAW) + kSeconds * NSEC_PER_SEC;
	BOOL last = NO;
	for (int f = -2; !last; f++) {
		last = f == frames - 1 || (f >= 0 && clock_gettime_nsec_np(CLOCK_UPTIME_RAW) > end);
		counted = f + 1;
		for (int c = 0; c < kCaseCount; c++) @autoreleasepool {
			if (only >= 0 && c != only)
				continue;
			const Case *of = &kCases[c];
			id<MTLTexture> __strong *to = textures[of->flags & kGBuffer ? 1 : 0];
			MTLRenderPassDescriptor *r = [MTLRenderPassDescriptor renderPassDescriptor];
			for (int k = 0; k < of->targets; k++)
				r.colorAttachments[k].texture = to[k], r.colorAttachments[k].loadAction = MTLLoadActionClear, r.colorAttachments[k].storeAction = MTLStoreActionStore;
			if (of->flags & kGBuffer)
				r.depthAttachment.texture = depth, r.depthAttachment.loadAction = MTLLoadActionClear, r.depthAttachment.clearDepth = 1;
			const uint64_t begun = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
			id<MTLCommandBuffer> cb = [queue commandBuffer];
			id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:r];
			[e setRenderPipelineState:pipelines[c]];
			if (of->flags & kGBuffer)
				[e setDepthStencilState:tested];
			const uint32_t cells = (of->flags & kGBuffer) && !(of->flags & kWhole) ? 10 : 1;
			[e setVertexBytes:&cells length:4 atIndex:1];
			for (int i = 0; i < (of->flags & kWhole ? kLarge : kSmall); i++) {
				float rect[4] = { 0, 0, 1, 1 };
				if (!(of->flags & kWhole))
					rect[0] = (float)(i % kColumns) / kColumns, rect[1] = (float)(i / kColumns) / kRows, rect[2] = rect[0] + 1.0f / kColumns, rect[3] = rect[1] + 1.0f / kRows;
				[e setVertexBytes:rect length:sizeof rect atIndex:0];
				[e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6 * cells * cells];
			}
			[e endEncoding];
			dispatch_semaphore_t done = dispatch_semaphore_create(0);
			[cb addCompletedHandler:^(id<MTLCommandBuffer> b) { dispatch_semaphore_signal(done); }];
			const uint64_t from = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
			[cb commit];
			if (dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 10 * NSEC_PER_SEC)) || cb.status != MTLCommandBufferStatusCompleted) {
				printf("%s, %d attachments: %s\n", of->name, of->targets, cb.error ? cb.error.localizedDescription.UTF8String : "not done in 10 s: stopped");
				fflush(stdout);
				_exit(1);
			}
			if (f >= 0)
				times[c][Done][f] = (clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - from) / 1e6, times[c][Encode][f] = (from - begun) / 1e6,
				times[c][Gpu][f] = (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
			if (f != -2 && !last)
				continue;
			// a row and a column of each attachment: the colour, half of it where one blended draw covered the pixel
			cb = [queue commandBuffer];
			id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
			for (int k = 0; k < of->targets; k++) {
				[b copyFromTexture:to[k] sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, kY, 0) sourceSize:MTLSizeMake(kWidth, 1, 1) toBuffer:back
				    destinationOffset:(NSUInteger)k * kBackBytes destinationBytesPerRow:kRowBytes destinationBytesPerImage:kRowBytes];
				[b copyFromTexture:to[k] sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(kX, 0, 0) sourceSize:MTLSizeMake(1, kHeight, 1) toBuffer:back
				    destinationOffset:(NSUInteger)k * kBackBytes + kRowBytes destinationBytesPerRow:kColumnBytes destinationBytesPerImage:kColumnBytes * kHeight];
			}
			[b endEncoding];
			[cb commit];
			[cb waitUntilCompleted];
			if (cb.status != MTLCommandBufferStatusCompleted)
				wrong++, printf("WRONG %s %d: not read back\n", of->name, of->targets);
			for (int k = 0; k < of->targets; k++) {
				const uint8_t *row = (const uint8_t *)back.contents + k * kBackBytes, *column = row + kRowBytes;
				const MTLPixelFormat format = to[k].pixelFormat;
				const double scale = (of->flags & kBlend) && !(of->flags & kWhole) ? 0.5 : 1;
				int bad = 0;
				for (int x = 0; x < kWidth; x++)
					bad += !(offBy(row + x * (format == MTLPixelFormatRGBA16Float ? 8 : 4), format, k, scale) < 0.01);
				for (int y = 0; y < kHeight; y++)
					bad += !(offBy(column + y * kColumnBytes, format, k, scale) < 0.01);
				if (bad)
					wrong++, printf("WRONG %s %d: attachment %d, %d of %d pixels\n", of->name, of->targets, k, bad, kWidth + kHeight);
			}
		}
	}
	printf("%dx%d, small: %d draws, whole: %d; milliseconds, median/least/most\n", kWidth, kHeight, kSmall, kLarge);
	for (int c = 0; c < kCaseCount; c++) {
		if (only >= 0 && c != only)
			continue;
		static const char *const names[Times] = { "gpu", "encode", "done" };
		printf("RESULT %s %d n=%d", kCases[c].name, kCases[c].targets, counted);
		for (int k = 0; k < Times; k++) {
			double *v = times[c][k];
			qsort(v, (size_t)counted, sizeof *v, byValue);
			printf(" %s=%.3f/%.3f/%.3f", names[k], v[counted / 2], v[0], v[counted - 1]);
		}
		printf("\n");
	}
	printf("%d attachments wrong\n", wrong);
	return wrong != 0;
}
