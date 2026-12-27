// Kernels that take their buffers as an array, as Metal Performance Shaders' MPSNDArray kernels do: the parameter is an array_ref of device
// pointers whose length is a function constant, which Metal turns into one buffer argument each and a local array of their addresses. Then
// MPS's own kernels of that kind through its public classes, each result compared with the same work done on the CPU.
//
//   clang -fobjc-arc -O2 test/buffer-array-probe.m -framework Foundation -framework Metal -framework MetalPerformanceShaders \
//       -framework MetalPerformanceShadersGraph -o /tmp/buffer-array-probe
//   /tmp/buffer-array-probe [first last]
// "list" prints the cases. PROBE_NAMES=1 prints the kernel of each compute pipeline that is made, and the functions linked into it: which of
// its kernels MPS takes on this device. Cases 15 to 19 must not run on a driver whose translator lets a call of an unknown function through:
// MPS's kernel for a long running sum waits with one, and the wave jumps to address 0.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>
#include <objc/runtime.h>
#include <unistd.h>

static NSString *const kHeader = @"#include <metal_stdlib>\n"
"using namespace metal;\n"
"struct Params { uint offset, stride, from, to; };\n"
"struct InOut { array_ref<device void *> buffers; };\n"
"static float take(thread const InOut &io, constant Params *p, uint n, uint i) { return ((device float *)io.buffers[n])[p[n].offset + i * p[n].stride]; }\n"
"static void put(thread const InOut &io, constant Params *p, uint n, uint i, float v) { ((device float *)io.buffers[n])[p[n].offset + i * p[n].stride] = v; }\n"
"[[visible]] float source(thread const InOut &io, constant Params *p, uint i);\n"
"[[visible]] void sink(thread const InOut &io, constant Params *p, uint i, float v);\n";
static NSString *const kKernels =
@"constant uint kFrom [[function_constant(0)]], kTo [[function_constant(1)]];\n"
"#define ARGS device void *b0 [[buffer(0)]], device void *b1 [[buffer(1)]], device void *b2 [[buffer(2)]], device void *b3 [[buffer(3)]], \\\n"
"	device void *b4 [[buffer(4)]], device void *b5 [[buffer(5)]], constant Params *p [[buffer(23)]], uint i [[thread_position_in_grid]]\n"
"#define ARRAY device void *b[6] = {b0, b1, b2, b3, b4, b5}; const InOut io = {array_ref<device void *>(b)};\n"
"kernel void constants(ARGS) { ARRAY put(io, p, kTo, i, 2 * take(io, p, kFrom, i) + 1); }\n"
"kernel void every(ARGS) {\n"
"	ARRAY\n"
"	float sum = 0;\n"
"	for (uint n = 0; n < io.buffers.size() - 1; n++) sum += (n + 1) * take(io, p, n, i);\n"
"	put(io, p, 5, i, sum);\n"
"}\n"
"kernel void picked(ARGS) { ARRAY put(io, p, p->to, i, 2 * take(io, p, p->from, i) + 1); }\n"
"kernel void perThread(ARGS) { ARRAY put(io, p, 5, i, 2 * take(io, p, i % 5, i) + 1); }\n"
"kernel void linked(ARGS) { ARRAY sink(io, p, i, 2 * source(io, p, i) + 1); }\n";
static NSString *const kLinked =
@"[[visible]] float source(thread const InOut &io, constant Params *p, uint i) { return take(io, p, 3, i); }\n"
"[[visible]] void sink(thread const InOut &io, constant Params *p, uint i, float v) { put(io, p, 4, i, v); }\n";

static id<MTLDevice> device;
static id<MTLCommandQueue> queue;

static int wrong(const char *name, const float *got, const float *want, size_t n, float slack)
{
	size_t bad = 0, first = 0;
	for (size_t i = 0; i < n; i++)
		if (!(fabsf(got[i] - want[i]) <= slack * (1 + fabsf(want[i]))) && !bad++)
			first = i;
	if (bad)
		printf("FAIL %s: %zu of %zu values wrong, the first %zu: %g, not %g\n", name, bad, n, first, got[first], want[first]);
	else
		printf("ok   %s: %zu values\n", name, n);
	return bad != 0;
}

static float *numbers(size_t n, unsigned seed)   // small whole numbers: sums and products of them are exact
{
	float *f = malloc(n * 4);
	for (size_t i = 0; i < n; i++)
		f[i] = (float)((int)((seed = seed * 1103515245 + 12345) >> 16 & 15) - 7);
	return f;
}

// ---- kernels of this file: six buffers bound as a range, each at an offset of its own
enum { kThreads = 1000, kBuffers = 6, kFloats = 3 * kThreads + 64 };
typedef struct { uint32_t offset, stride, from, to; } Params;

static int own(const char *name, NSString *kernel, uint32_t from, uint32_t to)
{
	NSError *error = nil;
	id<MTLLibrary> library = [device newLibraryWithSource:[kHeader stringByAppendingString:kKernels] options:nil error:&error];
	MTLFunctionConstantValues *constants = [MTLFunctionConstantValues new];
	[constants setConstantValue:&from type:MTLDataTypeUInt atIndex:0];
	[constants setConstantValue:&to type:MTLDataTypeUInt atIndex:1];
	MTLComputePipelineDescriptor *d = [MTLComputePipelineDescriptor new];
	d.computeFunction = [library newFunctionWithName:kernel constantValues:constants error:&error];
	if ([kernel isEqualToString:@"linked"]) {
		id<MTLLibrary> more = [device newLibraryWithSource:[kHeader stringByAppendingString:kLinked] options:nil error:&error];
		id<MTLFunction> source = [more newFunctionWithName:@"source"], sink = [more newFunctionWithName:@"sink"];
		d.linkedFunctions = [MTLLinkedFunctions linkedFunctions];
		d.linkedFunctions.privateFunctions = source && sink ? @[ source, sink ] : nil;
	}
	id<MTLComputePipelineState> p = d.computeFunction ? [device newComputePipelineStateWithDescriptor:d options:0 reflection:nil error:&error] : nil;
	if (!p) {
		printf("FAIL %s: no pipeline: %s\n", name, error.localizedDescription.UTF8String ?: "no error");
		return 1;
	}
	id<MTLBuffer> b[kBuffers];
	NSUInteger offsets[kBuffers];
	Params params[kBuffers];
	float *want[kBuffers];
	for (unsigned n = 0; n < kBuffers; n++) {
		want[n] = numbers(kFloats, n + 1);
		b[n] = [device newBufferWithBytes:want[n] length:kFloats * 4 options:MTLResourceStorageModeShared];
		offsets[n] = 16 * n;
		params[n] = (Params){n, 1 + n % 3, from, to};
	}
	// element i of buffer n, as the kernels reach it
#define AT(n, i) want[n][offsets[n] / 4 + params[n].offset + (i) * params[n].stride]
	for (unsigned i = 0; i < kThreads; i++) {
		float v = 0;
		if ([kernel isEqualToString:@"every"])
			for (unsigned n = 0; n < 5; n++)
				v += (n + 1) * AT(n, i);
		else
			v = 2 * AT([kernel isEqualToString:@"perThread"] ? i % 5 : from, i) + 1;
		AT(to, i) = v;
	}
	id<MTLCommandBuffer> c = [queue commandBuffer];
	id<MTLComputeCommandEncoder> e = [c computeCommandEncoder];
	[e setComputePipelineState:p];
	[e setBuffers:b offsets:offsets withRange:NSMakeRange(0, kBuffers)];
	[e setBytes:params length:sizeof params atIndex:23];
	[e dispatchThreads:MTLSizeMake(kThreads, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
	[e endEncoding];
	[c commit];
	[c waitUntilCompleted];
	int bad = 0;
	if (c.error)
		printf("FAIL %s: %s\n", name, c.error.localizedDescription.UTF8String), bad = 1;
	for (unsigned n = 0; n < kBuffers && !bad; n++)   // the others too: nothing else may be written
		if (memcmp(b[n].contents, want[n], kFloats * 4))
			bad = wrong([NSString stringWithFormat:@"%s, buffer %u", name, n].UTF8String, b[n].contents, want[n], kFloats, 0);
	if (!bad)
		printf("ok   %s\n", name);
	for (unsigned n = 0; n < kBuffers; n++)
		free(want[n]);
	return bad;
}
static int constants01(void) { return own("indices known when compiled, 0 to 1", @"constants", 0, 1); }
static int constants52(void) { return own("indices known when compiled, 5 to 2", @"constants", 5, 2); }
static int every(void) { return own("a loop over the array", @"every", 0, 5); }
static int picked14(void) { return own("indices from a buffer, 1 to 4", @"picked", 1, 4); }
static int picked50(void) { return own("indices from a buffer, 5 to 0", @"picked", 5, 0); }
static int perThread(void) { return own("another index in each thread", @"perThread", 0, 5); }
static int linked(void) { return own("the array handed to linked functions", @"linked", 3, 4); }

// ---- MPS's
static MPSNDArray *array(MPSDataType type, const void *bytes, NSUInteger columns, NSUInteger rows)
{
	NSUInteger sizes[2] = {columns, rows};
	MPSNDArray *a = [[MPSNDArray alloc] initWithDevice:device descriptor:[MPSNDArrayDescriptor descriptorWithDataType:type dimensionCount:rows ? 2 : 1 dimensionSizes:sizes]];
	if (bytes)
		[a writeBytes:(void *)bytes strideBytes:nil];
	return a;
}

static int run(const char *name, MPSNDArrayMultiaryKernel *kernel, NSArray<MPSNDArray *> *sources, MPSNDArray *to, const float *want, size_t n, BOOL half)
{
	id<MTLCommandBuffer> c = [queue commandBuffer];
	if ([kernel isKindOfClass:MPSNDArrayBinaryKernel.class])   // (MPSNDArrayGather looks at its axis only in this one)
		[(MPSNDArrayBinaryKernel *)kernel encodeToCommandBuffer:c primarySourceArray:sources[0] secondarySourceArray:sources[1] destinationArray:to];
	else
		[kernel encodeToCommandBuffer:c sourceArrays:sources destinationArray:to];
	[to synchronizeOnCommandBuffer:c];
	[c commit];
	[c waitUntilCompleted];
	if (c.error) {
		printf("FAIL %s: %s\n", name, c.error.localizedDescription.UTF8String);
		return 1;
	}
	float *got = calloc(n, 4);
	[to readBytes:got strideBytes:nil];
	if (half)
		for (size_t i = n; i--;)
			got[i] = ((__fp16 *)got)[i];
	const int bad = wrong(name, got, want, n, 0);
	free(got);
	return bad;
}

static int product(const char *name, unsigned rows, unsigned inner, unsigned columns, BOOL half)
{
	float *a = numbers((size_t)rows * inner, 5), *b = numbers((size_t)inner * columns, 6), *want = calloc((size_t)rows * columns, 4);
	for (unsigned y = 0; y < rows; y++)
		for (unsigned k = 0; k < inner; k++)
			for (unsigned x = 0; x < columns; x++)
				want[y * columns + x] += a[y * inner + k] * b[k * columns + x];
	if (half) {
		for (size_t i = 0; i < (size_t)rows * inner; i++) ((__fp16 *)a)[i] = a[i];
		for (size_t i = 0; i < (size_t)inner * columns; i++) ((__fp16 *)b)[i] = b[i];
	}
	const MPSDataType type = half ? MPSDataTypeFloat16 : MPSDataTypeFloat32;
	const int bad = run(name, [[MPSNDArrayMatrixMultiplication alloc] initWithDevice:device sourceCount:2], @[ array(type, a, inner, rows), array(type, b, columns, inner) ],
	                    array(type, NULL, columns, rows), want, (size_t)rows * columns, half);
	free(a), free(b), free(want);
	return bad;
}
static int productFloat(void) { return product("MPSNDArrayMatrixMultiplication, float, 48x40x56", 48, 40, 56, NO); }
static int productHalf(void) { return product("MPSNDArrayMatrixMultiplication, half, 48x40x32", 48, 40, 32, YES); }
static int productVector(void) { return product("MPSNDArrayMatrixMultiplication, float, 1x64x96", 1, 64, 96, NO); }

static int gather(const char *name, NSUInteger axis)
{
	enum { Columns = 24, Rows = 40, Taken = 16 };
	float *in = numbers(Columns * Rows, 7);
	uint32_t at[Taken];
	const NSUInteger columns = axis ? Columns : Taken, rows = axis ? Taken : Rows;
	float *want = calloc(columns * rows, 4);
	for (unsigned i = 0; i < Taken; i++)
		at[i] = (i * 7 + 3) % (axis ? Rows : Columns);
	for (unsigned y = 0; y < rows; y++)
		for (unsigned x = 0; x < columns; x++)
			want[y * columns + x] = in[(axis ? at[y] : y) * Columns + (axis ? x : at[x])];
	MPSNDArrayGather *g = [[MPSNDArrayGather alloc] initWithDevice:device];
	g.axis = axis;
	const int bad = run(name, g, @[ array(MPSDataTypeFloat32, in, Columns, Rows), array(MPSDataTypeUInt32, at, Taken, 0) ],
	                    array(MPSDataTypeFloat32, NULL, columns, rows), want, columns * rows, NO);
	free(in), free(want);
	return bad;
}
static int gatherColumns(void) { return gather("MPSNDArrayGather, columns", 0); }
static int gatherRows(void) { return gather("MPSNDArrayGather, rows", 1); }

static int graph(const char *name, MPSGraph *g, MPSGraphTensor *x, const float *in, MPSGraphTensor *y, const float *want, size_t n, float slack)
{
	size_t count = 1;
	for (NSNumber *s in x.shape)
		count *= s.unsignedLongValue;
	MPSGraphTensorData *data = [[MPSGraphTensorData alloc] initWithDevice:[MPSGraphDevice deviceWithMTLDevice:device] data:[NSData dataWithBytes:in length:count * 4]
	                                                                shape:x.shape dataType:MPSDataTypeFloat32];
	MPSGraphTensorData *r = [g runWithMTLCommandQueue:queue feeds:@{x : data} targetTensors:@[ y ] targetOperations:nil][y];
	float *got = calloc(n, 4);
	[r.mpsndarray readBytes:got strideBytes:nil];
	const int bad = wrong(name, got, want, n, slack);
	free(got);
	return bad;
}

static int top(void)
{
	enum { Rows = 8, Columns = 50, K = 4 };
	float in[Rows * Columns], want[Rows * K];
	for (unsigned i = 0; i < Rows * Columns; i++)
		in[i] = (float)(i * 7919 % 1009);   // (all different)
	for (unsigned y = 0; y < Rows; y++)
		for (unsigned x = 0; x < Columns; x++) {
			unsigned above = 0;
			for (unsigned o = 0; o < Columns; o++)
				above += in[y * Columns + o] > in[y * Columns + x];
			if (above < K)
				want[y * K + above] = in[y * Columns + x];
		}
	MPSGraph *g = [MPSGraph new];
	MPSGraphTensor *x = [g placeholderWithShape:@[ @(Rows), @(Columns) ] dataType:MPSDataTypeFloat32 name:nil];
	return graph("the 4 largest of 50", g, x, in, [g topKWithSourceTensor:x k:K name:nil][0], want, Rows * K, 0);
}

static int fourier(const char *name, unsigned n)   // real to complex, its power spectrum
{
	enum { Rows = 4 };
	const unsigned half = n / 2 + 1;
	float *in = numbers(Rows * n, 9), *want = calloc(Rows * half, 4);
	for (unsigned y = 0; y < Rows; y++)
		for (unsigned k = 0; k < half; k++) {
			double re = 0, im = 0;
			for (unsigned i = 0; i < n; i++) {
				const double a = 2 * M_PI * (k * i % n) / n;
				re += in[y * n + i] * cos(a), im -= in[y * n + i] * sin(a);
			}
			want[y * half + k] = (float)(re * re + im * im);
		}
	int bad = 0;
	if (@available(macOS 14.0, *)) {
		MPSGraph *g = [MPSGraph new];
		MPSGraphTensor *x = [g placeholderWithShape:@[ @(Rows), @(n) ] dataType:MPSDataTypeFloat32 name:nil];
		MPSGraphTensor *f = [g realToHermiteanFFTWithTensor:x axes:@[ @1 ] descriptor:[MPSGraphFFTDescriptor descriptor] name:nil];
		MPSGraphTensor *p = [g additionWithPrimaryTensor:[g squareWithTensor:[g realPartOfTensor:f name:nil] name:nil]
		                                 secondaryTensor:[g squareWithTensor:[g imaginaryPartOfTensor:f name:nil] name:nil] name:nil];
		// (divided by 49 n, so that the powers are around 1 for every n)
		for (unsigned i = 0; i < Rows * half; i++)
			want[i] /= 49.f * n;
		p = [g divisionWithPrimaryTensor:p secondaryTensor:[g constantWithScalar:49.0 * n dataType:MPSDataTypeFloat32] name:nil];
		bad = graph(name, g, x, in, p, want, Rows * half, 1e-4f);
	} else {
		printf("skipped %s: needs macOS 14\n", name);
	}
	free(in), free(want);
	return bad;
}
static int fourier64(void) { return fourier("a Fourier transform of 64", 64); }
static int fourier60(void) { return fourier("a Fourier transform of 60", 60); }

static int runningSum(const char *name, unsigned rows, unsigned columns, NSInteger axis)
{
	const size_t n = (size_t)rows * columns;
	float *in = numbers(n, 11), *want = malloc(n * 4);   // (whole numbers below 2^24: exact in any order)
	for (size_t i = 0; i < n; i++)
		want[i] = in[i] + (axis ? (i % columns ? want[i - 1] : 0) : (i >= columns ? want[i - columns] : 0));
	int bad = 0;
	if (@available(macOS 13.0, *)) {
		MPSGraph *g = [MPSGraph new];
		MPSGraphTensor *x = [g placeholderWithShape:@[ @(rows), @(columns) ] dataType:MPSDataTypeFloat32 name:nil];
		bad = graph(name, g, x, in, [g cumulativeSumWithTensor:x axis:axis name:nil], want, n, 0);
	} else {
		printf("skipped %s: needs macOS 13\n", name);
	}
	free(in), free(want);
	return bad;
}
static int sum100(void) { return runningSum("a running sum of 100", 1, 100, 1); }
static int sumRows(void) { return runningSum("a running sum along 64 rows of 1000", 64, 1000, 1); }
static int sumColumns(void) { return runningSum("a running sum down 64 columns of 1000", 1000, 64, 0); }
static int sum64k(void) { return runningSum("a running sum of 65536", 1, 65536, 1); }
static int sum1M(void) { return runningSum("a running sum of 1000000", 1, 1000000, 1); }

static const struct { const char *name; int (*run)(void); } cases[] = {
	{"constants 0 1", constants01}, {"constants 5 2", constants52}, {"every", every}, {"picked 1 4", picked14}, {"picked 5 0", picked50},
	{"per thread", perThread}, {"linked", linked}, {"product float", productFloat}, {"product half", productHalf},
	{"product vector", productVector}, {"gather columns", gatherColumns}, {"gather rows", gatherRows}, {"top", top}, {"fourier 64", fourier64},
	{"fourier 60", fourier60}, {"sum 100", sum100}, {"sum rows", sumRows}, {"sum columns", sumColumns}, {"sum 65536", sum64k},
	{"sum 1000000", sum1M},
};

// PROBE_NAMES: the calls of the device that make a pipeline from a descriptor, and what they are given
static void printNames(void)
{
	for (NSString *name in @[ @"newComputePipelineStateWithDescriptor:options:reflection:error:", @"newComputePipelineStateWithDescriptor:error:" ]) {
		Method m = class_getInstanceMethod([device class], NSSelectorFromString(name));
		if (!m)
			continue;
		IMP was = method_getImplementation(m);
		const SEL sel = method_getName(m);
		void (^say)(MTLComputePipelineDescriptor *, id) = ^(MTLComputePipelineDescriptor *d, id made) {
			NSMutableArray *with = [NSMutableArray array];
			for (id<MTLFunction> f in [d.linkedFunctions.privateFunctions ?: @[] arrayByAddingObjectsFromArray:d.linkedFunctions.functions ?: @[]])
				[with addObject:f.name];
			printf("     pipeline: %s%s%s%s\n", d.computeFunction.name.UTF8String, with.count ? " with " : "", [with componentsJoinedByString:@", "].UTF8String,
			       made ? "" : ": none made");
		};
		id block = [name containsString:@"options"] ? (id)^id(id self, MTLComputePipelineDescriptor *d, NSUInteger o, void *r, void *e) {
			id made = ((id(*)(id, SEL, id, NSUInteger, void *, void *))was)(self, sel, d, o, r, e);
			say(d, made);
			return made;
		} : (id)^id(id self, MTLComputePipelineDescriptor *d, void *e) {
			id made = ((id(*)(id, SEL, id, void *))was)(self, sel, d, e);
			say(d, made);
			return made;
		};
		class_replaceMethod([device class], sel, imp_implementationWithBlock(block), method_getTypeEncoding(m));
	}
}

int main(int argc, char **argv)
{
	@autoreleasepool {
		setvbuf(stdout, NULL, _IONBF, 0);
		const int count = sizeof cases / sizeof *cases;
		if (argc > 1 && !strcmp(argv[1], "list")) {
			for (int i = 0; i < count; i++)
				printf("%d %s\n", i, cases[i].name);
			return 0;
		}
		alarm(40);
		device = MTLCreateSystemDefaultDevice();
		queue = [device newCommandQueue];
		if (!queue) {
			printf("no Metal device\n");
			return 1;
		}
		if (getenv("PROBE_NAMES"))
			printNames();
		const int first = argc > 1 ? atoi(argv[1]) : 0, last = argc > 2 ? atoi(argv[2]) : argc > 1 ? first : count - 1;
		int bad = 0, ran = 0;
		for (int i = first; i >= 0 && i <= last && i < count; i++, ran++)
			@autoreleasepool {
				printf("%2d ", i);
				bad += cases[i].run();
			}
		printf("%d of %d cases wrong\n", bad, ran);
		return bad != 0;
	}
}
