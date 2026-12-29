// Dynamic libraries in render pipelines: vertex and fragment functions that take functions and constants out of MTLDynamicLibrary objects,
// every pixel against the CPU's, and what must be refused: no pipeline, and an error that names what is missing.
//   clang -fobjc-arc -framework Metal -framework Foundation test/render-dynamic-library-probe.m -o render-dynamic-library-probe
//   render-dynamic-library-probe [first [last]]
// It writes into a directory of its own under NSTemporaryDirectory(), which it removes.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <unistd.h>

enum { kSide = 16 };
static id<MTLDevice> gDevice;
static id<MTLCommandQueue> gQueue;
static id<MTLBuffer> gBuffer, gWritten;   // value i = i * 0.5, then gRound; what fragments write, a float a pixel
static const float gRound[3] = { 1 + 0x1p-12f, 1 + 0x1p-12f, -(1 + 0x1p-11f) };   // a * b + c is 0 when a * b is rounded, 2^-24 when not
static id<MTLTexture> gTexture;           // 16 x 16, texel (x, y) = {x, y, x * y, 1}
static NSString *gFolder;
static int gCases, gWrong, gFirst = 1, gLast = 1000, gNumber;

typedef struct { float v[4]; } Pixel;
typedef Pixel (^Want)(int x, int y);
typedef Pixel (^WantOf)(int target, int x, int y);
static const Pixel kClear = { { -1, -2, -3, -4 } };

static void check(NSString *name, NSString *(^body)(void)) {   // nil: right, else what is wrong
	if (++gNumber < gFirst || gNumber > gLast)
		return;
	@autoreleasepool {
		NSString *why = body();
		gCases++, gWrong += why != nil;
		printf("%2d %-62s %s%s\n", gNumber, name.UTF8String, why ? "FAIL  " : "ok", why ? why.UTF8String : "");
		fflush(stdout);
	}
}

static int leave(void) {
	[NSFileManager.defaultManager removeItemAtPath:gFolder error:nil];
	return gWrong != 0;
}
static NSString *text(NSError *error) { return error.localizedDescription ?: @"nil without an error"; }
static NSString *refused(id object, NSError *error, NSString *names) {
	return object ? @"not refused" : !error ? @"nil without an error" : [error.localizedDescription containsString:names] ? nil :
	       [NSString stringWithFormat:@"the error does not name %@: %@", names, error.localizedDescription];
}

static NSString *finish(id<MTLCommandBuffer> cb) {
	dispatch_semaphore_t done = dispatch_semaphore_create(0);
	[cb addCompletedHandler:^(id<MTLCommandBuffer> b) { (void)b; dispatch_semaphore_signal(done); }];
	[cb commit];
	if (dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 10 * NSEC_PER_SEC))) {
		printf("%2d did not finish within 10 s: stopped\n", gNumber);
		gWrong++;
		exit(leave());
	}
	return cb.status == MTLCommandBufferStatusCompleted ? nil : cb.error.localizedDescription ?: @"the command buffer failed";
}

// ---- libraries

static NSString *const kHead = @"#include <metal_stdlib>\nusing namespace metal;\n#define OWN __attribute__((noinline))\n"
                                "struct V { float4 p [[position]]; float v [[flat]]; };\n";
static NSString *const kFull = @"vertex V full(uint i [[vertex_id]]) { V o; o.p = float4(i == 1 ? 3 : -1, i == 2 ? 3 : -1, 0, 1); o.v = 7; return o; }\n";
static id<MTLLibrary> library(NSString *source, MTLCompileOptions *options) {
	NSError *error = nil;
	id<MTLLibrary> l = [gDevice newLibraryWithSource:[kHead stringByAppendingString:source] options:options error:&error];
	if (!l)
		printf("   not compiled: %s\n", error.localizedDescription.UTF8String);
	return l;
}
static NSURL *file(NSString *name) { return [NSURL fileURLWithPath:[gFolder stringByAppendingPathComponent:name]]; }

// A dynamic library, and its file; `against`: the libraries it uses itself (nil: names may stay undefined)
static id<MTLDynamicLibrary> dynamic(NSString *name, NSString *source, NSArray *against) {
	NSError *error = nil;
	MTLCompileOptions *o = [MTLCompileOptions new];
	o.libraryType = MTLLibraryTypeDynamic;
	o.installName = file(name).path;
	o.libraries = against;
	if (@available(macOS 13.3, *))
		o.allowReferencingUndefinedSymbols = !against;
	id<MTLLibrary> l = library(source, o);
	id<MTLDynamicLibrary> d = l ? [gDevice newDynamicLibrary:l error:&error] : nil;
	if (!d || ![d serializeToURL:file(name) error:&error])
		printf("   no dynamic library %s: %s\n", name.UTF8String, error.localizedDescription.UTF8String);
	return d;
}
// The shaders of a pipeline; `against`: their libraries, by install name (nil: names left undefined, for preloaded ones)
static id<MTLLibrary> shaders(NSString *source, NSArray *against) {
	MTLCompileOptions *o = [MTLCompileOptions new];
	o.libraries = against;
	if (@available(macOS 13.3, *))
		o.allowReferencingUndefinedSymbols = !against;
	return library([kFull stringByAppendingString:source], o);
}

// ---- pipelines and draws

static MTLRenderPipelineDescriptor *pipeline(id<MTLLibrary> l, NSString *vertex, NSString *fragment, NSArray *forVertex, NSArray *forFragment) {
	MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
	d.vertexFunction = [l newFunctionWithName:vertex ?: @"full"];
	d.fragmentFunction = [l newFunctionWithName:fragment];
	d.vertexPreloadedLibraries = forVertex ?: @[];
	d.fragmentPreloadedLibraries = forFragment ?: @[];
	d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA32Float;
	return d;
}
static id<MTLRenderPipelineState> made(MTLRenderPipelineDescriptor *d, NSError **error) {
	return d.vertexFunction && d.fragmentFunction ? [gDevice newRenderPipelineStateWithDescriptor:d error:error] : nil;
}

// A pass into `targets` targets with a triangle over all of it for each pipeline, the k-th in columns k * 16 / n ..; `grid`: a mesh pipeline's
static NSString *drawsInto(int targets, NSArray<id<MTLRenderPipelineState>> *states, BOOL grid, WantOf want) {
	MTLTextureDescriptor *t = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float width:kSide height:kSide mipmapped:NO];
	t.usage = MTLTextureUsageRenderTarget;
	t.storageMode = MTLStorageModePrivate;
	enum { kBytes = kSide * kSide * sizeof(Pixel) };
	id<MTLBuffer> back = [gDevice newBufferWithLength:targets * kBytes options:MTLResourceStorageModeShared];
	MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
	for (int k = 0; k < targets; k++) {
		pass.colorAttachments[k].texture = [gDevice newTextureWithDescriptor:t];
		pass.colorAttachments[k].loadAction = MTLLoadActionClear;
		pass.colorAttachments[k].storeAction = MTLStoreActionStore;
		pass.colorAttachments[k].clearColor = MTLClearColorMake(kClear.v[0], kClear.v[1], kClear.v[2], kClear.v[3]);
	}
	id<MTLCommandBuffer> cb = [gQueue commandBuffer];
	id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:pass];
	const NSUInteger wide = kSide / states.count;
	for (NSUInteger k = 0; k < states.count; k++) {
		[e setRenderPipelineState:states[k]];
		[e setScissorRect:(MTLScissorRect){ k * wide, 0, wide, kSide }];
		[e setFragmentBuffer:gBuffer offset:0 atIndex:0];
		[e setFragmentBuffer:gWritten offset:0 atIndex:1];
		[e setFragmentTexture:gTexture atIndex:0];
		if (grid) {
			if (@available(macOS 13.0, *))
				[e drawMeshThreadgroups:MTLSizeMake(1, 1, 1) threadsPerObjectThreadgroup:MTLSizeMake(1, 1, 1) threadsPerMeshThreadgroup:MTLSizeMake(1, 1, 1)];
			continue;
		}
		[e setVertexBuffer:gBuffer offset:0 atIndex:0];
		[e setVertexTexture:gTexture atIndex:0];
		[e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
	}
	[e endEncoding];
	id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
	for (int k = 0; k < targets; k++)
		[b copyFromTexture:pass.colorAttachments[k].texture sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(kSide, kSide, 1)
		          toBuffer:back destinationOffset:k * kBytes destinationBytesPerRow:kSide * sizeof(Pixel) destinationBytesPerImage:kBytes];
	[b endEncoding];
	NSString *why = finish(cb);
	const Pixel *got = (const Pixel *)back.contents;
	for (int i = 0; i < targets * kSide * kSide && !why; i++) {
		const int target = i / (kSide * kSide), x = i % kSide, y = i / kSide % kSide;
		const Pixel w = want(target, x, y), g = got[i];
		if (memcmp(&w, &g, sizeof w))
			why = [NSString stringWithFormat:@"target %d, pixel (%d, %d) is {%g, %g, %g, %g}, not {%g, %g, %g, %g}", target, x, y, g.v[0], g.v[1], g.v[2], g.v[3],
			                                 w.v[0], w.v[1], w.v[2], w.v[3]];
	}
	return why;
}
static NSString *draws(NSArray<id<MTLRenderPipelineState>> *states, Want want) {
	return drawsInto(1, states, NO, ^(int target, int x, int y) { (void)target; return want(x, y); });
}
static NSString *drawn(MTLRenderPipelineDescriptor *d, Want want) {
	NSError *error = nil;
	id<MTLRenderPipelineState> p = made(d, &error);
	return p ? draws(@[ p ], want) : text(error);
}
static NSString *noPipeline(MTLRenderPipelineDescriptor *d, NSString *names) {
	NSError *error = nil;
	id p = made(d, &error);
	return d.vertexFunction && d.fragmentFunction ? refused(p, error, names) : @"not compiled";
}
static Pixel grey(float v) { return (Pixel){ { v, v, v, v } }; }

// ---- the cases

static NSString *const kShade = @"float shade(float);\nfragment float4 f(V in [[stage_in]]) { return shade(floor(in.p.x)); }\n";
static NSString *times(int n) { return [NSString stringWithFormat:@"float shade(float x) { return x * %d + 1; }", n]; }
static Want timed(int n) { return ^(int x, int y) { (void)y; return grey(x * n + 1); }; }

static void stageCases(void) {
	check(@"the device takes dynamic libraries in render pipelines", ^{ return gDevice.supportsRenderDynamicLibraries ? nil : @"it says no"; });
	check(@"a fragment function's library, by its install name", ^{
		id l = dynamic(@"shade2.metallib", times(2), @[]);
		return l ? drawn(pipeline(shaders(kShade, @[ l ]), nil, @"f", nil, nil), timed(2)) : @"no library";
	});
	NSString *const place = @"float2 corner(uint i) { return float2(i == 1 ? 3 : -1, i == 2 ? 3 : -1); }\nfloat hand(uint i) { return 40 + 2; }";
	NSString *const placed = @"float2 corner(uint); float hand(uint);\nvertex V v(uint i [[vertex_id]]) { V o; o.p = float4(corner(i), 0, 1); o.v = hand(i); return o; }\n"
	                          "fragment float4 plain(V in [[stage_in]]) { return in.v; }\n";
	check(@"a vertex function's: the position and a value handed on", ^{
		id l = dynamic(@"place.metallib", place, @[]);
		return l ? drawn(pipeline(shaders(placed, @[ l ]), @"v", @"plain", nil, nil), ^(int x, int y) { return grey(42); }) : @"no library";
	});
	check(@"both, each its own library", ^{
		id a = dynamic(@"place.metallib", place, @[]), b = dynamic(@"shade3.metallib", times(3), @[]);
		return a && b ? drawn(pipeline(shaders([placed stringByAppendingString:kShade], @[ a, b ]), @"v", @"f", nil, nil), timed(3)) : @"no library";
	});
	check(@"both the same library, preloaded", ^{
		id l = dynamic(@"both.metallib", @"float height(float x) { return x * x + 2; }", @[]);
		id<MTLLibrary> s = shaders(@"float height(float);\nvertex V v(uint i [[vertex_id]]) { V o; o.p = float4(i == 1 ? 3 : -1, i == 2 ? 3 : -1, 0, 1); o.v = height(3); return o; }\n"
		                            "fragment float4 f(V in [[stage_in]]) { return in.v + height(floor(in.p.y)); }", nil);
		return l ? drawn(pipeline(s, @"v", @"f", @[ l ], @[ l ]), ^(int x, int y) { return grey(11 + y * y + 2); }) : @"no library";
	});
	check(@"a stage that imports nothing, with a library preloaded", ^{
		id l = dynamic(@"shade2.metallib", times(2), @[]);
		return l ? drawn(pipeline(shaders(@"fragment float4 f(V in [[stage_in]]) { return in.v; }", nil), nil, @"f", @[ l ], @[ l ]), ^(int x, int y) { return grey(7); }) : @"no library";
	});
	check(@"a vertex function's, with a fragment that asks for its primitive", ^{
		id l = dynamic(@"place.metallib", place, @[]);
		id<MTLLibrary> s = shaders([placed stringByAppendingString:@"fragment float4 number(V in [[stage_in]], uint id [[primitive_id]]) { return float4(in.v, id + 5, 0, 1); }"], nil);
		return l ? drawn(pipeline(s, @"v", @"number", @[ l ], nil), ^(int x, int y) { return (Pixel){ { 42, 5, 0, 1 } }; }) : @"no library";
	});
	check(@"an object's, a mesh and a fragment function's", ^{
		if (@available(macOS 13.0, *)) {
			id a = dynamic(@"place.metallib", place, @[]), b = dynamic(@"shade3.metallib", times(3), @[]);
			id<MTLLibrary> s = a && b ? shaders(@"float2 corner(uint); float hand(uint); float shade(float);\nstruct P { float v; };\n"
			                                     "[[object]] void o(object_data P &p [[payload]], mesh_grid_properties g) { p.v = hand(0) + 1; g.set_threadgroups_per_grid(uint3(1, 1, 1)); }\n"
			                                     "[[mesh]] void m(mesh<V, void, 3, 1, topology::triangle> out, const object_data P &p [[payload]]) {\n"
			                                     "for (uint i = 0; i < 3; i++) { V v; v.p = float4(corner(i), 0, 1); v.v = p.v + hand(i); out.set_vertex(i, v); out.set_index(i, i); } out.set_primitive_count(1); }\n"
			                                     "fragment float4 f(V in [[stage_in]]) { return float4(shade(floor(in.p.x)), in.v, 0, 1); }", @[ a, b ]) : nil;
			MTLMeshRenderPipelineDescriptor *d = [MTLMeshRenderPipelineDescriptor new];
			d.objectFunction = [s newFunctionWithName:@"o"], d.meshFunction = [s newFunctionWithName:@"m"], d.fragmentFunction = [s newFunctionWithName:@"f"];
			d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA32Float;
			d.payloadMemoryLength = 16;
			if (!d.objectFunction || !d.meshFunction || !d.fragmentFunction)
				return @"no library";
			NSError *e = nil;
			id<MTLRenderPipelineState> p = [gDevice newRenderPipelineStateWithMeshDescriptor:d options:0 reflection:nil error:&e];
			return p ? drawsInto(1, @[ p ], YES, ^(int target, int x, int y) { return (Pixel){ { x * 3 + 1, 85, 0, 1 } }; }) : text(e);
		}
		return (NSString *)nil;
	});
	check(@"made asynchronously", ^{
		id l = dynamic(@"shade2.metallib", times(2), @[]);
		MTLRenderPipelineDescriptor *d = pipeline(shaders(kShade, nil), nil, @"f", nil, l ? @[ l ] : nil);
		if (!l || !d.fragmentFunction)
			return @"no library";
		dispatch_semaphore_t done = dispatch_semaphore_create(0);
		__block id<MTLRenderPipelineState> p = nil;
		__block NSError *e = nil;
		[gDevice newRenderPipelineStateWithDescriptor:d completionHandler:^(id<MTLRenderPipelineState> s, NSError *why) { p = s, e = why; dispatch_semaphore_signal(done); }];
		return dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 20 * NSEC_PER_SEC)) ? @"its handler was not called" : p ? draws(@[ p ], timed(2)) : text(e);
	});
}

static void nameCases(void) {
	check(@"one function, two libraries with its name: four pipelines", ^{
		id a = dynamic(@"a5.metallib", times(5), @[]), b = dynamic(@"b9.metallib", times(9), @[]);
		if (!a || !b)
			return @"no library";
		NSMutableArray *states = [NSMutableArray array];
		MTLRenderPipelineDescriptor *d = pipeline(shaders(kShade, nil), nil, @"f", nil, nil);   // the same descriptor each time
		for (id l in @[ a, b, a, b ]) {
			NSError *e = nil;
			d.fragmentPreloadedLibraries = @[ l ];
			id p = made(d, &e);
			if (!p)
				return text(e);
			[states addObject:p];
		}
		return draws(states, ^(int x, int y) { return grey(x * (x / 4 % 2 ? 9 : 5) + 1); });
	});
	check(@"one name in both stages, another library in each", ^{
		id a = dynamic(@"a5.metallib", times(5), @[]), b = dynamic(@"b9.metallib", times(9), @[]);
		id<MTLLibrary> s = shaders(@"float shade(float);\nvertex V v(uint i [[vertex_id]]) { V o; o.p = float4(i == 1 ? 3 : -1, i == 2 ? 3 : -1, 0, 1); o.v = shade(10); return o; }\n"
		                            "fragment float4 f(V in [[stage_in]]) { return float4(in.v, shade(10), 0, 1); }", nil);
		return a && b ? drawn(pipeline(s, @"v", @"f", @[ a ], @[ b ]), ^(int x, int y) { return (Pixel){ { 51, 91, 0, 1 } }; }) : @"no library";
	});
	check(@"one descriptor, its library's file replaced in between", ^{
		NSError *e = nil;
		id a = dynamic(@"changes.metallib", times(5), @[]);
		MTLRenderPipelineDescriptor *d = a ? pipeline(shaders(kShade, @[ a ]), nil, @"f", nil, nil) : nil;
		id p = made(d, &e), q = p && dynamic(@"changes.metallib", times(9), @[]) ? made(d, &e) : nil;
		return q ? draws(@[ p, q ], ^(int x, int y) { return grey(x * (x < 8 ? 5 : 9) + 1); }) : text(e);
	});
	check(@"a preloaded library before one named", ^{
		id a = dynamic(@"a5.metallib", times(5), @[]), b = dynamic(@"b9.metallib", times(9), @[]);
		return a && b ? drawn(pipeline(shaders(kShade, @[ a ]), nil, @"f", nil, @[ b ]), timed(9)) : @"no library";
	});
	check(@"two preloaded libraries with one name: the first wins", ^{
		id a = dynamic(@"a5.metallib", times(5), @[]), b = dynamic(@"b9.metallib", times(9), @[]);
		return a && b ? drawn(pipeline(shaders(kShade, nil), nil, @"f", nil, @[ b, a ]), timed(9)) : @"no library";
	});
	check(@"what two libraries and the shader each call `step_by`", ^{
		id a = dynamic(@"own1.metallib", @"OWN float step_by(float x) { return x * x + 11; }\nfloat one(float x) { return step_by(x); }", @[]);
		id b = dynamic(@"own2.metallib", @"OWN float step_by(float x) { return x * x + 22; }\nfloat two(float x) { return step_by(x); }", @[]);
		id<MTLLibrary> s = shaders(@"float one(float); float two(float);\nOWN float step_by(float x) { return x * x + 33; }\n"
		                            "fragment float4 f(V in [[stage_in]]) { float x = floor(in.p.x); return float4(one(x), two(x), step_by(x), 1); }", nil);
		return a && b ? drawn(pipeline(s, nil, @"f", nil, @[ a, b ]), ^(int x, int y) { return (Pixel){ { x * x + 11, x * x + 22, x * x + 33, 1 } }; }) : @"no library";
	});
	check(@"a name the shader has too, used by a library: a library's", ^{
		id a = dynamic(@"own1.metallib", @"OWN float step_by(float x) { return x * x + 11; }", @[]);
		id b = dynamic(@"uses.metallib", @"float step_by(float);\nfloat twice(float x) { return step_by(x) * 2; }", nil);
		id<MTLLibrary> s = shaders(@"float twice(float);\nOWN float step_by(float x) { return x * x + 33; }\n"
		                            "fragment float4 f(V in [[stage_in]]) { float x = floor(in.p.x); return float4(twice(x), step_by(x), 0, 1); }", nil);
		return a && b ? drawn(pipeline(s, nil, @"f", nil, @[ b, a ]), ^(int x, int y) { return (Pixel){ { (x * x + 11) * 2, x * x + 33, 0, 1 } }; }) : @"no library";
	});
}

static void contentCases(void) {
	check(@"structures handed to a library's functions and back", ^{
		NSString *const type = @"struct S { float a; int b; float3 c; };\n";
		id l = dynamic(@"structs.metallib", [type stringByAppendingString:@"OWN S make(float x) { S s; s.a = x; s.b = int(x) * 2; s.c = float3(x, 1, 2); return s; }\n"
		                                                                   "OWN float total(thread const S &s) { return s.a + s.b + s.c.y; }"], @[]);
		id<MTLLibrary> s = shaders([type stringByAppendingString:@"S make(float); float total(thread const S &);\n"
		                            "fragment float4 f(V in [[stage_in]]) { S s = make(floor(in.p.x)); s.c.y += in.v; return float4(total(s), s.c); }"], nil);
		return l ? drawn(pipeline(s, nil, @"f", nil, @[ l ]), ^(int x, int y) { return (Pixel){ { x * 3 + 8, x, 8, 2 } }; }) : @"no library";
	});
	check(@"four colour targets, each from a library", ^{
		id l = dynamic(@"four.metallib", @"OWN float4 part(uint k, float2 p) { return float4(k * 10 + floor(p.x), p.y * 2, k, 1); }", @[]);
		id<MTLLibrary> s = shaders(@"float4 part(uint, float2);\nstruct O { float4 a [[color(0)]], b [[color(1)]], c [[color(2)]], d [[color(3)]]; };\n"
		                            "fragment O f(V in [[stage_in]]) { return { part(0, in.p.xy), part(1, in.p.xy), part(2, in.p.xy), part(3, in.p.xy) }; }", nil);
		MTLRenderPipelineDescriptor *d = pipeline(s, nil, @"f", nil, l ? @[ l ] : nil);
		for (int k = 1; k < 4; k++)
			d.colorAttachments[k].pixelFormat = MTLPixelFormatRGBA32Float;
		NSError *e = nil;
		id p = l ? made(d, &e) : nil;
		return p ? drawsInto(4, @[ p ], NO, ^(int target, int x, int y) { return (Pixel){ { target * 10 + x, y * 2 + 1, target, 1 } }; }) : text(e);
	});
	check(@"three libraries, each using the next", ^{
		id c = dynamic(@"c.metallib", @"OWN float third(float x) { return x + 3; }", @[]);
		id b = c ? dynamic(@"b.metallib", @"float third(float);\nOWN float second(float x) { return third(x) * 4; }", @[ c ]) : nil;
		id a = b ? dynamic(@"a.metallib", @"float second(float); float third(float);\nfloat first(float x) { return second(x) + third(x); }", @[ b, c ]) : nil;
		id<MTLLibrary> s = a ? shaders(@"float first(float);\nfragment float4 f(V in [[stage_in]]) { return first(floor(in.p.x)); }", @[ a ]) : nil;
		return s ? drawn(pipeline(s, nil, @"f", nil, nil), ^(int x, int y) { return grey((x + 3) * 4 + x + 3); }) : @"no library";
	});
	check(@"constants: a library's own table, and one it exports", ^{
		id l = dynamic(@"tables.metallib", @"constant float steps[5] = { 1, 2, 4, 8, 16 };\nextern constant float shades[4];\nconstant float shades[4] = { 3, 5, 7, 11 };\n"
		                                    "float stair(uint i) { return steps[i % 5]; }", @[]);
		id<MTLLibrary> s = shaders(@"float stair(uint); extern constant float shades[4];\nfragment float4 f(V in [[stage_in]]) { uint2 p = uint2(in.p.xy); return float4(stair(p.x), shades[p.y % 4], 0, 1); }", nil);
		return l ? drawn(pipeline(s, nil, @"f", nil, @[ l ]), ^(int x, int y) {
			const float shades[4] = { 3, 5, 7, 11 };
			return (Pixel){ { 1 << x % 5, shades[y % 4], 0, 1 } };
		}) : @"no library";
	});
	NSString *const reach = @"float4 look(texture2d<float> t, uint2 p) { return t.read(p); }\n"
	                         "float4 near(texture2d<float> t, float2 p) { constexpr sampler s(coord::pixel, filter::nearest); return t.sample(s, p, level(0)); }\n"
	                         "float take(device const float *b, uint i) { return b[i]; }\nvoid put(device float *b, uint i, float v) { b[i] = v; }\n";
	NSString *const reached = @"float4 look(texture2d<float> t, uint2 p); float4 near(texture2d<float> t, float2 p); float take(device const float *b, uint i); void put(device float *b, uint i, float v);\n";
	check(@"a fragment's texture, sampler and buffers in a library", ^{
		id l = dynamic(@"reach.metallib", reach, @[]);
		id<MTLLibrary> s = shaders([reached stringByAppendingString:@"fragment float4 f(V in [[stage_in]], texture2d<float> t [[texture(0)]], device const float *b [[buffer(0)]], device float *w [[buffer(1)]]) {\n"
		                            "uint2 p = uint2(in.p.xy); uint i = p.y * 16 + p.x; put(w, i, take(b, i) + 1000); return float4(look(t, p).xy, near(t, in.p.xy).z, take(b, i)); }"], nil);
		if (!l)
			return @"no library";
		memset(gWritten.contents, 0, gWritten.length);
		NSString *why = drawn(pipeline(s, nil, @"f", nil, @[ l ]), ^(int x, int y) { return (Pixel){ { x, y, x * y, (y * 16 + x) * 0.5f } }; });
		for (int i = 0; i < kSide * kSide && !why; i++)
			if (((const float *)gWritten.contents)[i] != i * 0.5f + 1000)
				why = [NSString stringWithFormat:@"written value %d is %g, not %g", i, ((const float *)gWritten.contents)[i], i * 0.5f + 1000];
		return why;
	});
	check(@"a vertex function's texture and buffer in a library", ^{
		id l = dynamic(@"reach.metallib", reach, @[]);
		id<MTLLibrary> s = shaders([reached stringByAppendingString:@"vertex V v(uint i [[vertex_id]], texture2d<float> t [[texture(0)]], device const float *b [[buffer(0)]]) {\n"
		                            "V o; o.p = float4(i == 1 ? 3 : -1, i == 2 ? 3 : -1, 0, 1); o.v = look(t, uint2(5, 9)).z + take(b, 21); return o; }\n"
		                            "fragment float4 f(V in [[stage_in]]) { return in.v; }"], nil);
		return l ? drawn(pipeline(s, @"v", @"f", @[ l ], nil), ^(int x, int y) { return grey(45 + 10.5f); }) : @"no library";
	});
	check(@"derivatives in a library", ^{
		id l = dynamic(@"slopes.metallib", @"float4 slopes(float2 p) { float v = p.x * 3 + p.y * 8; return float4(dfdx(v), dfdy(v), fwidth(v), 1); }", @[]);
		id<MTLLibrary> s = shaders(@"float4 slopes(float2);\nfragment float4 f(V in [[stage_in]]) { return slopes(in.p.xy); }", nil);
		return l ? drawn(pipeline(s, nil, @"f", nil, @[ l ]), ^(int x, int y) { return (Pixel){ { 3, 8, 11, 1 } }; }) : @"no library";
	});
	check(@"pixels a library discards, a derivative before that", ^{
		id l = dynamic(@"holes.metallib", @"OWN float hole(float2 p) { float s = dfdx(p.x * 2); uint2 q = uint2(p); if ((q.x + q.y) % 3 == 0) discard_fragment(); return s; }", @[]);
		id<MTLLibrary> s = shaders(@"float hole(float2);\nfragment float4 f(V in [[stage_in]]) { return float4(floor(in.p.x), hole(in.p.xy), 0, 1); }", nil);
		return l ? drawn(pipeline(s, nil, @"f", nil, @[ l ]), ^(int x, int y) { return (x + y) % 3 ? (Pixel){ { x, 2, 0, 1 } } : kClear; }) : @"no library";
	});
	check(@"imported by a private linked function", ^{
		id l = dynamic(@"shade2.metallib", times(2), @[]);
		id<MTLLibrary> s = shaders(@"[[visible]] float mine(float);\nfragment float4 f(V in [[stage_in]]) { return mine(floor(in.p.x)) + 1; }", nil);
		id<MTLLibrary> m = shaders(@"float shade(float);\n[[visible]] float mine(float x) { return shade(x) * 2; }", nil);
		id<MTLFunction> mine = [m newFunctionWithName:@"mine"];
		if (!l || !mine)
			return @"no library";
		MTLRenderPipelineDescriptor *d = pipeline(s, nil, @"f", nil, @[ l ]);
		d.fragmentLinkedFunctions = [MTLLinkedFunctions new];
		d.fragmentLinkedFunctions.privateFunctions = @[ mine ];
		return drawn(d, ^(int x, int y) { return grey((x * 2 + 1) * 2 + 1); });
	});
	check(@"a function that imports added to a pipeline that does", ^{   // (it keeps its libraries; the added one is not called)
		id l = dynamic(@"shade2.metallib", times(2), @[]);
		id<MTLFunction> more = [shaders(@"float shade(float);\n[[visible]] float more(float x) { return shade(x) * 2; }", nil) newFunctionWithName:@"more"];
		MTLRenderPipelineDescriptor *d = pipeline(shaders(kShade, nil), nil, @"f", nil, l ? @[ l ] : nil);
		d.supportAddingFragmentBinaryFunctions = YES;
		NSError *e = nil;
		id<MTLRenderPipelineState> p = l && more ? made(d, &e) : nil;
		MTLRenderPipelineFunctionsDescriptor *added = [MTLRenderPipelineFunctionsDescriptor new];
		added.fragmentAdditionalBinaryFunctions = more ? @[ more ] : nil;
		p = [p newRenderPipelineStateWithAdditionalBinaryFunctions:added error:&e];
		return p ? draws(@[ p ], timed(2)) : text(e);
	});
	check(@"a library written to a file and read from it", ^{
		NSError *e = nil;
		id<MTLDynamicLibrary> l = dynamic(@"file.metallib", times(6), @[]);
		if (!l || ![l serializeToURL:file(@"other name.metallib") error:&e])
			return text(e);
		id<MTLDynamicLibrary> again = [gDevice newDynamicLibraryWithURL:file(@"other name.metallib") error:&e];
		return again ? drawn(pipeline(shaders(kShade, nil), nil, @"f", nil, @[ again ]), timed(6)) : text(e);
	});
	check(@"exact arithmetic beside a library with fast math", ^{
		id l = dynamic(@"shade2.metallib", times(2), @[]);
		MTLCompileOptions *o = [MTLCompileOptions new];
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
		o.fastMathEnabled = NO;
#pragma clang diagnostic pop
		o.libraries = l ? @[ l ] : nil;
		id<MTLLibrary> s = library([kFull stringByAppendingString:@"float shade(float);\nfragment float4 f(V in [[stage_in]], device const float *b [[buffer(0)]]) { float a = b[256] * b[257]; return float4(a + b[258], shade(3), 0, 1); }"], o);
		return l ? drawn(pipeline(s, nil, @"f", nil, nil), ^(int x, int y) { return (Pixel){ { 0, 7, 0, 1 } }; }) : @"no library";
	});
	check(@"a library with exact arithmetic beside fast math", ^{
		MTLCompileOptions *o = [MTLCompileOptions new];
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
		o.fastMathEnabled = NO;
#pragma clang diagnostic pop
		o.libraryType = MTLLibraryTypeDynamic, o.installName = file(@"exact.metallib").path;
		id<MTLLibrary> exact = library(@"float rest(device const float *b) { float a = b[0] * b[1]; return a + b[2]; }", o);
		NSError *e = nil;
		id l = exact ? [gDevice newDynamicLibrary:exact error:&e] : nil;
		id<MTLLibrary> s = shaders(@"float rest(device const float *);\nfragment float4 f(V in [[stage_in]], device const float *b [[buffer(0)]]) { return rest(b + 256); }", nil);
		return l ? drawn(pipeline(s, nil, @"f", nil, @[ l ]), ^(int x, int y) { return grey(0); }) : text(e);
	});
	check(@"its reflection: the shader's arguments, not the library's", ^{
		id l = dynamic(@"reach.metallib", reach, @[]);
		id<MTLLibrary> s = shaders([reached stringByAppendingString:@"fragment float4 f(V in [[stage_in]], texture2d<float> picture [[texture(0)]], device const float *values [[buffer(3)]]) { return look(picture, uint2(in.p.xy)) + take(values, 0); }"], nil);
		MTLRenderPipelineDescriptor *d = pipeline(s, nil, @"f", nil, l ? @[ l ] : nil);
		NSError *e = nil;
		MTLRenderPipelineReflection *r = nil;
		if (!l || !d.fragmentFunction)
			return @"no library";
		if (![gDevice newRenderPipelineStateWithDescriptor:d options:MTLPipelineOptionBindingInfo reflection:&r error:&e])
			return text(e);
		NSMutableSet *names = [NSMutableSet set];
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
		for (MTLArgument *a in r.fragmentArguments)
			[names addObject:[NSString stringWithFormat:@"%@ %lu", a.name, (unsigned long)a.index]];
#pragma clang diagnostic pop
		return [names isEqual:[NSSet setWithObjects:@"picture 0", @"values 3", nil]] ? nil : [@"it lists " stringByAppendingString:[names.allObjects componentsJoinedByString:@", "]];
	});
}

static void refusedCases(void) {
	NSString *const lost = @"float nowhere(float);\nvertex V v(uint i [[vertex_id]]) { V o; o.p = float4(nowhere(i), 0, 0, 1); o.v = 0; return o; }\n"
	                        "fragment float4 f(V in [[stage_in]]) { return nowhere(in.p.x); }";
	check(@"refused: a name in no library, fragment", ^{ return noPipeline(pipeline(shaders(lost, nil), nil, @"f", nil, nil), @"nowhere"); });
	check(@"refused: the same, vertex, with a library that lacks it", ^{
		id l = dynamic(@"shade2.metallib", times(2), @[]);
		return l ? noPipeline(pipeline(shaders([lost stringByReplacingOccurrencesOfString:@"nowhere(in.p.x)" withString:@"0"], nil), @"v", @"f", @[ l ], @[ l ]), @"nowhere") : @"no library";
	});
	check(@"refused: a library for the other stage only", ^{
		id l = dynamic(@"shade2.metallib", times(2), @[]);
		return l ? noPipeline(pipeline(shaders(kShade, nil), nil, @"f", @[ l ], nil), @"shade") : @"no library";
	});
	check(@"refused: a name a library itself lacks", ^{
		id l = dynamic(@"lacks.metallib", @"float nowhere(float);\nfloat shade(float x) { return nowhere(x); }", nil);
		return l ? noPipeline(pipeline(shaders(kShade, nil), nil, @"f", nil, @[ l ]), @"nowhere") : @"no library";
	});
	check(@"refused: a name a private linked function lacks", ^{   // (made only: were it not refused, it would call address 0)
		id<MTLFunction> mine = [shaders(@"float nowhere(float);\n[[visible]] float mine(float x) { return nowhere(x) * 2; }", nil) newFunctionWithName:@"mine"];
		MTLRenderPipelineDescriptor *d = pipeline(shaders(@"[[visible]] float mine(float);\nfragment float4 f(V in [[stage_in]]) { return mine(in.p.x); }", nil), nil, @"f", nil, nil);
		if (!mine)
			return @"not compiled";
		d.fragmentLinkedFunctions = [MTLLinkedFunctions new];
		d.fragmentLinkedFunctions.privateFunctions = @[ mine ];
		return noPipeline(d, @"nowhere");
	});
	check(@"refused: a constant of another type", ^{
		id l = dynamic(@"types.metallib", @"extern constant int shades[3];\nconstant int shades[3] = { 1, 2, 3 };", @[]);
		id<MTLLibrary> s = shaders(@"extern constant float shades[4];\nfragment float4 f(V in [[stage_in]]) { return shades[uint(in.p.x) % 4]; }", nil);
		return l ? noPipeline(pipeline(s, nil, @"f", nil, @[ l ]), @"shades") : @"no library";
	});
	check(@"refused: a library whose file is gone", ^{
		id l = dynamic(@"gone.metallib", times(2), @[]);
		id<MTLLibrary> s = l ? shaders(kShade, @[ l ]) : nil;
		[NSFileManager.defaultManager removeItemAtURL:file(@"gone.metallib") error:nil];
		return s ? noPipeline(pipeline(s, nil, @"f", nil, nil), @"gone.metallib") : @"no library";
	});
	check(@"refused: a missing name, asynchronously", ^{
		MTLRenderPipelineDescriptor *d = pipeline(shaders(lost, nil), nil, @"f", nil, nil);
		if (!d.fragmentFunction)
			return @"not compiled";
		dispatch_semaphore_t done = dispatch_semaphore_create(0);
		__block id p = nil;
		__block NSError *e = nil;
		[gDevice newRenderPipelineStateWithDescriptor:d completionHandler:^(id<MTLRenderPipelineState> s, NSError *why) { p = s, e = why; dispatch_semaphore_signal(done); }];
		return dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 20 * NSEC_PER_SEC)) ? @"its handler was not called" : refused(p, e, @"nowhere");
	});
	check(@"binary archives: refused, and one without it changes nothing", ^{
		NSError *e = nil;
		id l = dynamic(@"shade2.metallib", times(2), @[]);
		id<MTLBinaryArchive> archive = [gDevice newBinaryArchiveWithDescriptor:[MTLBinaryArchiveDescriptor new] error:&e];
		if (!l || !archive)
			return text(e);
		// a function of the same name that imports nothing goes in; the importing one does not
		if (![archive addRenderPipelineFunctionsWithDescriptor:pipeline(shaders(@"fragment float4 f(V in [[stage_in]]) { return in.v; }", nil), nil, @"f", nil, nil) error:&e])
			return text(e);
		MTLRenderPipelineDescriptor *d = pipeline(shaders(kShade, nil), nil, @"f", nil, @[ l ]);
		e = nil;
		NSString *why = refused([archive addRenderPipelineFunctionsWithDescriptor:d error:&e] ? @1 : nil, e, @"f");
		if (why)
			return why;
		d.binaryArchives = @[ archive ];
		e = nil;
		id p = [gDevice newRenderPipelineStateWithDescriptor:d options:MTLPipelineOptionFailOnBinaryArchiveMiss reflection:nil error:&e];
		return refused(p, e, @"f") ?: drawn(d, timed(2));
	});
}

int main(int argc, char **argv) {
	alarm(40);
	@autoreleasepool {
		if (argc > 1)
			gFirst = gLast = atoi(argv[1]);
		if (argc > 2)
			gLast = atoi(argv[2]);
		gDevice = MTLCreateSystemDefaultDevice();
		if (!gDevice)
			return printf("no Metal device\n"), 1;
		printf("%s\n", gDevice.name.UTF8String);
		gQueue = [gDevice newCommandQueue];
		gFolder = [NSTemporaryDirectory() stringByAppendingPathComponent:[NSString stringWithFormat:@"render-dynamic-library-probe-%d", getpid()]];
		[NSFileManager.defaultManager createDirectoryAtPath:gFolder withIntermediateDirectories:YES attributes:nil error:nil];
		gBuffer = [gDevice newBufferWithLength:kSide * kSide * 4 + sizeof gRound options:MTLResourceStorageModeShared];
		gWritten = [gDevice newBufferWithLength:kSide * kSide * 4 options:MTLResourceStorageModeShared];
		MTLTextureDescriptor *t = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float width:kSide height:kSide mipmapped:NO];
		t.storageMode = MTLStorageModeManaged;
		gTexture = [gDevice newTextureWithDescriptor:t];
		Pixel texels[kSide * kSide];
		for (int i = 0; i < kSide * kSide; i++) {
			((float *)gBuffer.contents)[i] = i * 0.5f;
			texels[i] = (Pixel){ { i % kSide, i / kSide, (i % kSide) * (i / kSide), 1 } };
		}
		memcpy((float *)gBuffer.contents + kSide * kSide, gRound, sizeof gRound);
		[gTexture replaceRegion:MTLRegionMake2D(0, 0, kSide, kSide) mipmapLevel:0 withBytes:texels bytesPerRow:kSide * 16];
		stageCases();
		nameCases();
		contentCases();
		refusedCases();
		leave();
		printf("%d of %d cases wrong\n", gWrong, gCases);
	}
	return gWrong != 0;
}
