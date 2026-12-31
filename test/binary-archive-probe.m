// binary-archive-probe: MTLBinaryArchive as apps use it: filled, written to a file, opened again (here and by a second process, which has
// no shader cache), pipelines made from it with MTLPipelineOptionFailOnBinaryArchiveMiss and their results, and what must fail: a miss
// with that option, a file that is no archive, a damaged or missing one, an empty archive written, a pipeline without a function added.
// Kernels with linked functions, mesh pipelines, visible functions (all in the file too) and stitched libraries.
// Prints a line a case and "0 of n cases wrong"; exit 1 when one is.
//
//   clang -arch x86_64 -mmacosx-version-min=13.0 -fobjc-arc -framework Metal -framework Foundation test/binary-archive-probe.m \
//         -o binary-archive-probe
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdio.h>
#include <string.h>

static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static id<MTLLibrary> lib;
static int cases, wrong;

static void result(BOOL ok, NSString *name, NSError *error)
{
	cases++, wrong += !ok;
	printf("%-4s %s%s%s\n", ok ? "ok" : "FAIL", name.UTF8String, error ? ": " : "", error ? error.localizedDescription.UTF8String : "");
	fflush(stdout);
}

static BOOL run(id<MTLCommandBuffer> cb)   // and waited for, at most 5 s
{
	dispatch_semaphore_t done = dispatch_semaphore_create(0);
	[cb addCompletedHandler:^(id<MTLCommandBuffer> b) { dispatch_semaphore_signal(done); }];
	[cb commit];
	if (dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC))) {
		printf("FAIL a command buffer did not complete in 5 s\n");
		exit(2);
	}
	return cb.status == MTLCommandBufferStatusCompleted && !cb.error;
}

static MTLComputePipelineDescriptor *compute(NSString *name, id<MTLBinaryArchive> archive)
{
	MTLComputePipelineDescriptor *d = [MTLComputePipelineDescriptor new];
	d.computeFunction = [lib newFunctionWithName:name];
	d.binaryArchives = archive ? @[ archive ] : nil;
	return d;
}
static MTLRenderPipelineDescriptor *render(NSString *fragment, id<MTLBinaryArchive> archive)
{
	MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
	d.vertexFunction = [lib newFunctionWithName:@"whole"];
	d.fragmentFunction = [lib newFunctionWithName:fragment];
	d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
	d.binaryArchives = archive ? @[ archive ] : nil;
	return d;
}

// `pick` with some of the functions it calls through a table
static MTLComputePipelineDescriptor *linked(NSArray<NSString *> *names, id<MTLBinaryArchive> archive)
{
	MTLComputePipelineDescriptor *d = compute(@"pick", archive);
	NSMutableArray *functions = [NSMutableArray array];
	for (NSString *name in names)
		[functions addObject:[lib newFunctionWithName:name]];
	d.linkedFunctions = [MTLLinkedFunctions new];
	d.linkedFunctions.functions = functions;
	return d;
}
static MTLFunctionDescriptor *visible(NSString *name, id<MTLBinaryArchive> archive) API_AVAILABLE(macos(15.0))
{
	MTLFunctionDescriptor *d = [MTLFunctionDescriptor functionDescriptor];
	d.name = name;
	d.options = MTLFunctionOptionCompileToBinary | (archive ? MTLFunctionOptionFailOnBinaryArchiveMiss : 0);
	d.binaryArchives = archive ? @[ archive ] : nil;
	return d;
}
static MTLMeshRenderPipelineDescriptor *mesh(NSString *fragment, id<MTLBinaryArchive> archive) API_AVAILABLE(macos(15.0))
{
	MTLMeshRenderPipelineDescriptor *d = [MTLMeshRenderPipelineDescriptor new];
	d.objectFunction = [lib newFunctionWithName:@"one"];
	d.meshFunction = [lib newFunctionWithName:@"wholeMesh"];
	d.fragmentFunction = [lib newFunctionWithName:fragment];
	d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
	d.binaryArchives = archive ? @[ archive ] : nil;
	return d;
}
static MTLStitchedLibraryDescriptor *stitched(NSString *function, id<MTLBinaryArchive> archive) API_AVAILABLE(macos(15.0))
{
	MTLStitchedLibraryDescriptor *d = [MTLStitchedLibraryDescriptor new];
	id in = [[MTLFunctionStitchingInputNode alloc] initWithArgumentIndex:0];
	id node = [[MTLFunctionStitchingFunctionNode alloc] initWithName:function arguments:@[ in ] controlDependencies:@[]];
	d.functions = @[ [lib newFunctionWithName:function] ];
	d.functionGraphs = @[ [[MTLFunctionStitchingGraph alloc] initWithFunctionName:@"made" nodes:@[ node ] outputNode:node attributes:@[]] ];
	d.options = archive ? MTLStitchedLibraryOptionFailOnBinaryArchiveMiss : 0;
	d.binaryArchives = archive ? @[ archive ] : nil;
	return d;
}

static BOOL computes(id<MTLComputePipelineState> p, uint32_t factor, uint32_t add)
{
	id<MTLBuffer> b = [dev newBufferWithLength:256 options:MTLResourceStorageModeShared];
	uint32_t *v = b.contents;
	for (uint32_t i = 0; i < 64; i++)
		v[i] = i + 5;
	id<MTLCommandBuffer> cb = [queue commandBuffer];
	id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
	[e setComputePipelineState:p];
	[e setBuffer:b offset:0 atIndex:0];
	id<MTLFunctionHandle> h = [p functionHandleWithFunction:[lib newFunctionWithName:@"thrice"]];
	if (h) {
		MTLVisibleFunctionTableDescriptor *d = [MTLVisibleFunctionTableDescriptor visibleFunctionTableDescriptor];
		d.functionCount = 1;
		id<MTLVisibleFunctionTable> t = [p newVisibleFunctionTableWithDescriptor:d];
		[t setFunction:h atIndex:0];
		[e setVisibleFunctionTable:t atBufferIndex:1];
	}
	[e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
	[e endEncoding];
	BOOL ok = run(cb);
	for (uint32_t i = 0; i < 64; i++)
		ok &= v[i] == (i + 5) * factor + add;
	return ok;
}
static BOOL draws(id<MTLRenderPipelineState> p, uint32_t colour, BOOL meshes)
{
	id<MTLTexture> t = [dev newTextureWithDescriptor:({
		MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:16 height:16 mipmapped:NO];
		d.usage = MTLTextureUsageRenderTarget;
		d.storageMode = MTLStorageModePrivate;
		d;
	})];
	id<MTLBuffer> b = [dev newBufferWithLength:16 * 256 options:MTLResourceStorageModeShared];
	MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
	rp.colorAttachments[0].texture = t;
	rp.colorAttachments[0].loadAction = MTLLoadActionClear;
	rp.colorAttachments[0].storeAction = MTLStoreActionStore;
	id<MTLCommandBuffer> cb = [queue commandBuffer];
	id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:rp];
	[e setRenderPipelineState:p];
	if (meshes)
		[e drawMeshThreadgroups:MTLSizeMake(1, 1, 1) threadsPerObjectThreadgroup:MTLSizeMake(1, 1, 1) threadsPerMeshThreadgroup:MTLSizeMake(1, 1, 1)];
	else
		[e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
	[e endEncoding];
	id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
	[be copyFromTexture:t sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(16, 16, 1) toBuffer:b
	    destinationOffset:0 destinationBytesPerRow:256 destinationBytesPerImage:16 * 256];
	[be endEncoding];
	BOOL ok = run(cb);
	for (int y = 0; y < 16; y++)
		for (int x = 0; x < 16; x++)
			ok &= ((uint32_t *)((uint8_t *)b.contents + 256 * y))[x] == colour;
	return ok;
}

static id<MTLBinaryArchive> open_(NSString *path, NSError **error)
{
	MTLBinaryArchiveDescriptor *d = [MTLBinaryArchiveDescriptor new];
	d.url = path ? [NSURL fileURLWithPath:path] : nil;
	return [dev newBinaryArchiveWithDescriptor:d error:error];
}

// What fill() added used, and what it did not
static void use(id<MTLBinaryArchive> a, NSString *who)
{
	NSString *(^n)(NSString *) = ^(NSString *s) { return [NSString stringWithFormat:@"%@: %@", who, s]; };
	const MTLPipelineOption must = MTLPipelineOptionFailOnBinaryArchiveMiss;
	NSError *error = nil;
	NSDate *start = [NSDate date];
	id<MTLComputePipelineState> c = [dev newComputePipelineStateWithDescriptor:compute(@"triple", a) options:must reflection:nil error:&error];
	const double hit = -start.timeIntervalSinceNow * 1000;
	result(c && computes(c, 3, 1), n(@"an archived kernel, no miss allowed"), error);
	error = nil;
	id<MTLRenderPipelineState> r = [dev newRenderPipelineStateWithDescriptor:render(@"green", a) options:must reflection:nil error:&error];
	result(r && draws(r, 0xff00ff00, NO), n(@"an archived render pipeline, no miss allowed"), error);

	error = nil;
	c = [dev newComputePipelineStateWithDescriptor:compute(@"other", a) options:must reflection:nil error:&error];
	result(!c && error, n(@"a kernel not in it fails when no miss is allowed"), error);
	error = nil;
	r = [dev newRenderPipelineStateWithDescriptor:render(@"blue", a) options:must reflection:nil error:&error];
	result(!r && error, n(@"a fragment function not in it fails so too"), error);
	error = nil;
	c = [dev newComputePipelineStateWithDescriptor:compute(@"triple", nil) options:must reflection:nil error:&error];
	result(c && computes(c, 3, 1), n(@"with no archive given nothing is missed"), error);

	error = nil;
	c = [dev newComputePipelineStateWithDescriptor:linked(@[ @"thrice", @"half_" ], a) options:must reflection:nil error:&error];
	result(c && computes(c, 3, 0), n(@"a kernel with linked functions"), error);
	for (NSArray *others in @[ @[ @"thrice" ], @[] ]) {
		error = nil;
		c = [dev newComputePipelineStateWithDescriptor:linked(others, a) options:must reflection:nil error:&error];
		result(!c && error, n(others.count ? @"with fewer of them it is another kernel" : @"and without them"), error);
	}
	if (@available(macOS 15.0, *)) {
		error = nil;
		r = [dev newRenderPipelineStateWithMeshDescriptor:mesh(@"green", a) options:must reflection:nil error:&error];
		result(r && draws(r, 0xff00ff00, YES), n(@"a mesh pipeline"), error);
		error = nil;
		r = [dev newRenderPipelineStateWithMeshDescriptor:mesh(@"blue", a) options:must reflection:nil error:&error];
		result(!r && error, n(@"with another fragment function it fails"), error);
		error = nil;
		id<MTLFunction> f = [lib newFunctionWithDescriptor:visible(@"thrice", a) error:&error];
		result(f && [f.name isEqualToString:@"thrice"], n(@"a visible function"), error);
		error = nil;
		f = [lib newFunctionWithDescriptor:visible(@"half_", a) error:&error];
		result(!f && error, n(@"one not in it fails"), error);
	}

	if (![dev.name hasPrefix:@"Apple"]) {   // (a miss of that form crashes in the M5's driver)
		dispatch_semaphore_t done = dispatch_semaphore_create(0);
		__block BOOL failed = NO, made = NO;
		MTLNewComputePipelineStateWithReflectionCompletionHandler ofKernel = ^(id<MTLComputePipelineState> p, id refl, NSError *e) {
			failed = !p && e;
			dispatch_semaphore_signal(done);
		};
		MTLNewRenderPipelineStateWithReflectionCompletionHandler ofDraw = ^(id<MTLRenderPipelineState> p, id refl, NSError *e) {
			made = p && !e;
			dispatch_semaphore_signal(done);
		};
		[dev newComputePipelineStateWithDescriptor:compute(@"other", a) options:must completionHandler:ofKernel];
		[dev newRenderPipelineStateWithDescriptor:render(@"green", a) options:must completionHandler:ofDraw];
		const BOOL came = !dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 10 * NSEC_PER_SEC)) &&
		                  !dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 10 * NSEC_PER_SEC));
		result(came && failed && made, n(@"the asynchronous forms"), nil);
	}

	error = nil;
	start = [NSDate date];
	c = [dev newComputePipelineStateWithDescriptor:compute(@"other", a) options:MTLPipelineOptionNone reflection:nil error:&error];
	const double miss = -start.timeIntervalSinceNow * 1000;
	result(c && computes(c, 7, 2), n(@"a miss without the option is compiled"), error);
	printf("     %s: %.1f ms for the archived kernel, %.1f ms for the other\n", who.UTF8String, hit, miss);
}

int main(int argc, char **argv)
{
	@autoreleasepool {
		dev = MTLCreateSystemDefaultDevice();
		queue = [dev newCommandQueue];
		NSError *error = nil;
		lib = [dev newLibraryWithSource:@"#include <metal_stdlib>\nusing namespace metal;\n"
			"kernel void triple(device uint *b [[buffer(0)]], uint i [[thread_position_in_grid]]) { b[i] = b[i] * 3 + 1; }\n"
			"kernel void other(device uint *b [[buffer(0)]], uint i [[thread_position_in_grid]]) { b[i] = b[i] * 7 + 2; }\n"
			"float4 corner(uint i) { return float4(i == 1 ? 3.0 : -1.0, i == 2 ? 3.0 : -1.0, 0.5, 1.0); }\n"
			"vertex float4 whole(uint i [[vertex_id]]) { return corner(i); }\n"
			"[[visible]] uint thrice(uint x) { return x * 3; }\n[[visible]] uint half_(uint x) { return x / 2; }\n"
			"kernel void pick(device uint *b [[buffer(0)]], visible_function_table<uint(uint)> t [[buffer(1)]], uint i [[thread_position_in_grid]]) { b[i] = t[0](b[i]); }\n"
			"[[stitchable]] uint fives(uint x) { return x * 5; }\n[[stitchable]] uint sixes(uint x) { return x * 6; }\n"
			"struct V { float4 p [[position]]; };\nusing Whole = mesh<V, void, 3, 1, topology::triangle>;\n"
			"[[object, max_total_threadgroups_per_mesh_grid(1)]] void one(mesh_grid_properties g) { g.set_threadgroups_per_grid(uint3(1)); }\n"
			"[[mesh]] void wholeMesh(Whole m) { for (uint i = 0; i < 3; i++) { V v; v.p = corner(i); m.set_vertex(i, v); m.set_index(i, i); } m.set_primitive_count(1); }\n"
			"fragment float4 green() { return float4(0, 1, 0, 1); }\n"
			"fragment float4 blue() { return float4(0, 0, 1, 1); }\n" options:nil error:&error];
		if (!queue || !lib) {
			printf("FAIL no device or library: %s\n", error.description.UTF8String);
			return 1;
		}
		if (argc > 1) {   // the second process
			id<MTLBinaryArchive> a = open_(@(argv[1]), &error);
			result(a != nil, @"second process: opened", error);
			if (a)
				use(a, @"second process");
			return wrong;
		}
		printf("device %s\n", dev.name.UTF8String);
		NSString *path = [NSTemporaryDirectory() stringByAppendingPathComponent:[NSString stringWithFormat:@"rdna4-archive-probe-%d", getpid()]];

		id<MTLBinaryArchive> a = open_(nil, &error);
		result(a && a.device == dev, @"an empty archive", error);
		if (!a)
			return 1;
		a.label = @"probe";
		error = nil;
		result(![a serializeToURL:[NSURL fileURLWithPath:path] error:&error] && error, @"an empty one is not written", error);
		error = nil;
		if (![dev.name hasPrefix:@"Apple"])   // (Apple's driver aborts)
			result(![a addComputePipelineFunctionsWithDescriptor:[MTLComputePipelineDescriptor new] error:&error] && error, @"no function: not added", error);
		error = nil;
		result([a addComputePipelineFunctionsWithDescriptor:compute(@"triple", nil) error:&error], @"a kernel added", error);
		error = nil;
		result([a addRenderPipelineFunctionsWithDescriptor:render(@"green", nil) error:&error], @"a render pipeline added", error);
		error = nil;
		result([a addComputePipelineFunctionsWithDescriptor:linked(@[ @"thrice", @"half_" ], nil) error:&error], @"a kernel with linked functions added", error);
		if (@available(macOS 15.0, *)) {
			error = nil;
			result([a addMeshRenderPipelineFunctionsWithDescriptor:mesh(@"green", nil) error:&error], @"a mesh pipeline added", error);
			error = nil;
			result([a addFunctionWithDescriptor:visible(@"thrice", nil) library:lib error:&error], @"a visible function added", error);
			id<MTLBinaryArchive> s = open_(nil, NULL);   // (in memory alone: the M5 does not write such a library)
			error = nil;
			result([s addLibraryWithDescriptor:stitched(@"fives", nil) error:&error], @"a stitched library added", error);
			error = nil;
			id<MTLLibrary> l = [dev newLibraryWithStitchedDescriptor:stitched(@"fives", s) error:&error];
			result([l.functionNames isEqual:@[ @"made" ]], @"and found", error);
			error = nil;
			l = [dev newLibraryWithStitchedDescriptor:stitched(@"sixes", s) error:&error];
			result(!l && error, @"another one is not", error);
		}
		use(a, @"in memory");
		error = nil;
		result([a serializeToURL:[NSURL fileURLWithPath:path] error:&error], @"written", error);
		error = nil;
		id<MTLBinaryArchive> again = open_(path, &error);
		result(again != nil, @"opened again", error);
		if (again)
			use(again, @"opened again");

		NSTask *second = [NSTask new];
		second.executableURL = [NSURL fileURLWithPath:NSProcessInfo.processInfo.arguments[0]];
		second.arguments = @[ path ];
		NSMutableDictionary *environment = [NSProcessInfo.processInfo.environment mutableCopy];
		environment[@"RDNA4_SHADER_CACHE"] = @"0";
		second.environment = environment;
		dispatch_semaphore_t ended = dispatch_semaphore_create(0);
		second.terminationHandler = ^(NSTask *t) { dispatch_semaphore_signal(ended); };
		error = nil;
		BOOL ok = [second launchAndReturnError:&error];
		if (ok && dispatch_semaphore_wait(ended, dispatch_time(DISPATCH_TIME_NOW, 60 * NSEC_PER_SEC))) {
			[second terminate];
			ok = NO;
		}
		result(ok && second.terminationReason == NSTaskTerminationReasonExit && !second.terminationStatus, @"the second process", error);

		NSMutableData *file = [NSMutableData dataWithContentsOfFile:path];
		if (file.length)
			((uint8_t *)file.mutableBytes)[file.length / 2] ^= 1;
		[file writeToFile:path atomically:YES];
		error = nil;
		result(!open_(path, &error) && error, @"a damaged file is refused", error);
		[[@"not an archive" dataUsingEncoding:NSUTF8StringEncoding] writeToFile:path atomically:YES];
		error = nil;
		result(!open_(path, &error) && error, @"another file is refused", error);
		[NSFileManager.defaultManager removeItemAtPath:path error:nil];
		error = nil;
		result(!open_(path, &error) && error, @"a missing file is refused", error);
		printf("%d of %d cases wrong\n", wrong, cases);
	}
	return wrong != 0;
}
