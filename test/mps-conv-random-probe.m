// Random MPSGraph convolutions, each against the same sum worked out on the CPU: plain, transposed, and the gradients to the data and to the
// weights; NCHW and NHWC, float and half, kernels 1 to 7 with strides, dilation, uneven padding, groups (one channel each too), batches, weights
// known when the graph is made or not. Metal Performance Shaders has kernels of its own for AMD cards here:
//   - ndArrayWinogradAMD_NCHW steps back from its buffer with a 32-bit index below zero. A translator that takes the index for unsigned reads
//     8 GB past the buffer, which stops the graphics ring until the Mac restarts: run a new translator with MTL_SHADER_VALIDATION=1 first.
//   - depthwiseConv_3x3 has threadgroups as wide as the pipeline's threadExecutionWidth, and overlaps them only for pictures wider than 64.
//   - depthwiseConv3d_gradBackProp makes LLVM warn as it is translated, and the driver took the warning for the number of buffers.
//
//   clang -fobjc-arc -O2 test/mps-conv-random-probe.m -framework Foundation -framework Metal -framework MetalPerformanceShaders \
//       -framework MetalPerformanceShadersGraph -o /tmp/mps-conv-random-probe
//   /tmp/mps-conv-random-probe [first seed] [how many]      (0 and 300 without them)
// An RX 9070 XT gets none of 3,000 wrong. An M5 (macOS 26.5) gave NaNs in two of 3,000, and never again when these were repeated.
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

static uint64_t gSeed;
static int below(int n)
{
	gSeed ^= gSeed << 13, gSeed ^= gSeed >> 7, gSeed ^= gSeed << 17;
	return (int)((gSeed >> 16) % (uint32_t)n);
}
static float *noise(size_t n)
{
	float *p = malloc(n * sizeof *p);
	for (size_t i = 0; i < n; i++)
		p[i] = (below(257) - 128) / 128.f;
	return p;
}
static NSData *packed(const float *p, size_t n, BOOL half)
{
	if (!half)
		return [NSData dataWithBytes:p length:n * 4];
	NSMutableData *d = [NSMutableData dataWithLength:n * 2];
	for (size_t i = 0; i < n; i++)
		((__fp16 *)d.mutableBytes)[i] = p[i];
	return d;
}

enum { kPlain, kTransposed, kDataGradient, kWeightsGradient };
static const char *const kNames[] = { "plain", "transposed", "data gradient", "weights gradient" };

// 1: wrong, 0: right, -1: not run (too much for the CPU)
static int one(id<MTLCommandQueue> queue, int seed)
{
	gSeed = 0x9e3779b97f4a7c15ull * (uint64_t)(seed + 1);
	for (int i = 0; i < 8; i++)
		below(2);
	const int what = below(8) < 5 ? kPlain : 1 + below(3);
	const BOOL big = !below(4), nchw = below(3) != 0, half = below(2), alone = !below(6);
	const int kw = below(3) ? 3 : 1 + below(7), kh = below(3) ? kw : 1 + below(7), sx = below(4) ? 1 : 1 + below(3), sy = below(4) ? sx : 1 + below(3);
	const int dilation = below(5) ? 1 : 2, groups = alone ? 1 + below(6) : below(6) ? 1 : 1 + below(4), most = (big ? 64 : 20) / groups;
	const int cin = groups * (alone ? 1 : 1 + below(most)), cout = groups * (alone ? 1 : 1 + below(most)), n = below(4) ? 1 : 1 + below(3);
	const int left = below(3) ? (kw - 1) * dilation / 2 : below(4), right = below(3) ? left : below(4), top = below(3) ? left : below(4), bottom = below(3) ? top : below(4);
	const int w = MAX(1 + below(big ? 70 : 34), (kw - 1) * dilation + 1), h = MAX(1 + below(big ? 70 : 34), (kh - 1) * dilation + 1);
	const int ow = (w + left + right - (kw - 1) * dilation - 1) / sx + 1, oh = (h + top + bottom - (kh - 1) * dilation - 1) / sy + 1;
	const int each = cin / groups;   // channels an output sees
	if ((size_t)w * h * n * cout * each * kw * kh > 400000000ull)
		return -1;

	const size_t nx = (size_t)n * cin * h * w, ny = (size_t)n * cout * oh * ow, nk = (size_t)cout * each * kh * kw;
	const size_t nr = what == kPlain ? ny : what == kWeightsGradient ? nk : nx;
	float *x = noise(nx), *y = noise(ny), *k = noise(nk);
	double *want = calloc(nr, sizeof *want), *size = calloc(nr, sizeof *size);   // the sum, and that of its terms' magnitudes
	for (int b = 0; b < n; b++)
		for (int o = 0; o < cout; o++)
			for (int c = 0; c < each; c++)
				for (int j = 0; j < oh; j++)
					for (int i = 0; i < ow; i++)
						for (int kj = 0; kj < kh; kj++)
							for (int ki = 0; ki < kw; ki++) {
								const int from = o / (cout / groups) * each + c, v = j * sy + kj * dilation - top, u = i * sx + ki * dilation - left;
								if (u < 0 || v < 0 || u >= w || v >= h)
									continue;
								const size_t ax = nchw ? (((size_t)b * cin + from) * h + v) * w + u : (((size_t)b * h + v) * w + u) * cin + from;
								const size_t ay = nchw ? (((size_t)b * cout + o) * oh + j) * ow + i : (((size_t)b * oh + j) * ow + i) * cout + o;
								const size_t ak = (((size_t)o * each + c) * kh + kj) * kw + ki;
								const double term = what == kPlain ? x[ax] * k[ak] : what == kWeightsGradient ? x[ax] * y[ay] : y[ay] * k[ak];
								const size_t to = what == kPlain ? ay : what == kWeightsGradient ? ak : ax;
								want[to] += term, size[to] += fabs(term);
							}

	MPSGraph *g = [MPSGraph new];
	const MPSDataType type = half ? MPSDataTypeFloat16 : MPSDataTypeFloat32;
	NSArray *shapeX = nchw ? @[ @(n), @(cin), @(h), @(w) ] : @[ @(n), @(h), @(w), @(cin) ];
	NSArray *shapeY = nchw ? @[ @(n), @(cout), @(oh), @(ow) ] : @[ @(n), @(oh), @(ow), @(cout) ];
	NSArray *shapeK = @[ @(cout), @(each), @(kh), @(kw) ];
	MPSGraphConvolution2DOpDescriptor *d = [MPSGraphConvolution2DOpDescriptor
		descriptorWithStrideInX:sx strideInY:sy dilationRateInX:dilation dilationRateInY:dilation groups:groups paddingLeft:left paddingRight:right
		paddingTop:top paddingBottom:bottom paddingStyle:MPSGraphPaddingStyleExplicit
		dataLayout:nchw ? MPSGraphTensorNamedDataLayoutNCHW : MPSGraphTensorNamedDataLayoutNHWC weightsLayout:MPSGraphTensorNamedDataLayoutOIHW];
	const BOOL known = below(2);
	MPSGraphTensor *tx = [g placeholderWithShape:shapeX dataType:type name:nil], *ty = [g placeholderWithShape:shapeY dataType:type name:nil];
	MPSGraphTensor *tk = known ? [g constantWithData:packed(k, nk, half) shape:shapeK dataType:type] : [g placeholderWithShape:shapeK dataType:type name:nil];
	MPSGraphTensor *r = what == kPlain ? [g convolution2DWithSourceTensor:tx weightsTensor:tk descriptor:d name:nil]
		: what == kTransposed ? [g convolutionTranspose2DWithSourceTensor:ty weightsTensor:tk outputShape:shapeX descriptor:d name:nil]
		: what == kDataGradient ? [g convolution2DDataGradientWithIncomingGradientTensor:ty weightsTensor:tk outputShape:shapeX forwardConvolutionDescriptor:d name:nil]
		: [g convolution2DWeightsGradientWithIncomingGradientTensor:ty sourceTensor:tx outputShape:shapeK forwardConvolutionDescriptor:d name:nil];
	MPSGraphDevice *on = [MPSGraphDevice deviceWithMTLDevice:queue.device];
	NSMutableDictionary *feeds = [NSMutableDictionary dictionary];
	if (what == kPlain || what == kWeightsGradient)
		feeds[tx] = [[MPSGraphTensorData alloc] initWithDevice:on data:packed(x, nx, half) shape:shapeX dataType:type];
	if (what != kPlain)
		feeds[ty] = [[MPSGraphTensorData alloc] initWithDevice:on data:packed(y, ny, half) shape:shapeY dataType:type];
	if (what != kWeightsGradient && !known)
		feeds[tk] = [[MPSGraphTensorData alloc] initWithDevice:on data:packed(k, nk, half) shape:shapeK dataType:type];
	MPSGraphTensorData *result = [g runWithMTLCommandQueue:queue feeds:feeds targetTensors:@[ r ] targetOperations:nil][r];
	void *got = calloc(nr, 4);
	[result.mpsndarray readBytes:got strideBytes:nil];

	size_t bad = 0;
	double worst = 0;
	for (size_t i = 0; i < nr; i++) {
		const double off = fabs((half ? ((__fp16 *)got)[i] : ((float *)got)[i]) - want[i]);
		if (!(off <= (half ? .02 + .004 * size[i] : 2e-5 + 4e-6 * size[i])))
			bad++, worst = isnan(off) ? INFINITY : MAX(worst, off);
	}
	if (bad)
		printf("BAD  seed %d, %s %s %s: %zu of %zu values off, by up to %g (batch %d, %dx%d, channels %d to %d, groups %d, kernel %dx%d, stride %d %d, "
		       "dilation %d, padding %d %d %d %d%s)\n", seed, kNames[what], nchw ? "NCHW" : "NHWC", half ? "half" : "float", bad, nr, worst, n, w, h, cin, cout,
		       groups, kw, kh, sx, sy, dilation, left, right, top, bottom, known ? ", weights known" : "");
	free(x), free(y), free(k), free(want), free(size), free(got);
	return bad != 0;
}

int main(int argc, char **argv) { @autoreleasepool {
	setvbuf(stdout, NULL, _IOLBF, 0);
	const int first = argc > 1 ? atoi(argv[1]) : 0, count = argc > 2 ? atoi(argv[2]) : 300;
	id<MTLCommandQueue> queue = [MTLCreateSystemDefaultDevice() newCommandQueue];
	int ran = 0, wrong = 0;
	for (int s = first; s < first + count; s++)
		@autoreleasepool {
			const int r = one(queue, s);
			ran += r >= 0, wrong += r > 0;
		}
	printf("mps-conv-random-probe: %d of %d wrong on %s\n", wrong, ran, queue.device.name.UTF8String);
	return !ran || wrong;
} }
