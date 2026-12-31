// swizzle-probe: textures and views with a channel swizzle, read and sampled: every one of the 1296 swizzles, then a few (four zeros among them)
// for formats with one to four channels, for each kind of texture, bound and in an argument buffer, given by a view or by the texture's own
// descriptor. What a shader must see follows from the texel and the swizzle. Exit 1 when a case is wrong.
//
//   clang -arch x86_64 -mmacosx-version-min=13.0 -fobjc-arc -framework Metal -framework Foundation test/swizzle-probe.m -o swizzle-probe
//   ./swizzle-probe [first [last]]   (all without)
#import <Metal/Metal.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

static NSString *const kSource = @"#include <metal_stdlib>\n"
"using namespace metal;\n"
"constexpr sampler smooth(coord::normalized, filter::linear, address::clamp_to_edge);\n"
"kernel void many(array<texture2d<float>, 12> t [[texture(0)]], device float4 *out [[buffer(0)]], uint i [[thread_position_in_grid]]) { out[i] = t[i].read(uint2(0)); }\n"
"#define READ(name, type, at) kernel void name(type t [[texture(0)]], device float4 *out [[buffer(0)]]) { out[0] = float4(t.read at); }\n"
"READ(r1, texture1d<float>, (2u)) READ(r2, texture2d<float>, (uint2(2, 1))) READ(r2u, texture2d<uint>, (uint2(2, 1)))\n"
"READ(r2a, texture2d_array<float>, (uint2(2, 1), 1)) READ(r3, texture3d<float>, (uint3(2, 1, 1))) READ(rc, texturecube<float>, (uint2(2, 1), 1))\n"
"struct Args { texture2d<float> t; };\n"
"kernel void argument(constant Args &a [[buffer(1)]], device float4 *out [[buffer(0)]]) { out[0] = a.t.read(uint2(2, 1)); }\n"
"kernel void sampled(texture2d<float> t [[texture(0)]], device float4 *out [[buffer(0)]]) { out[0] = t.sample(smooth, float2(0.5), level(0)); }\n"
"vertex float4 full(uint v [[vertex_id]]) { return float4(float2(v & 1, v >> 1) * 4 - 1, 0, 1); }\n"
"fragment float4 drawn(float4 p [[position]], texture2d<float> t [[texture(0)]]) { return t.sample(smooth, p.xy / 4); }\n";

enum { kZero, kOne, kRed, kGreen, kBlue, kAlpha };   // MTLTextureSwizzle's
enum { kSide = 4 };
static id<MTLDevice> gDevice;
static id<MTLCommandQueue> gQueue;
static id<MTLLibrary> gLibrary;
static int gCase, gFrom = 1, gTo = 1 << 30, gRun, gWrong;

static MTLTextureSwizzleChannels channels(const int s[4]) {
	return MTLTextureSwizzleChannelsMake((MTLTextureSwizzle)s[0], (MTLTextureSwizzle)s[1], (MTLTextureSwizzle)s[2], (MTLTextureSwizzle)s[3]);
}

static NSString *finish(id<MTLCommandBuffer> b) {
	dispatch_semaphore_t done = dispatch_semaphore_create(0);
	[b addCompletedHandler:^(id<MTLCommandBuffer> x) { dispatch_semaphore_signal(done); }];
	[b commit];
	if (dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 10 * NSEC_PER_SEC)))
		return @"did not finish";
	return b.status == MTLCommandBufferStatusCompleted ? nil : b.error.localizedDescription ?: @"failed";
}

// A format, one texel of it, and what a shader reads there without a swizzle
typedef struct { const char *name; MTLPixelFormat format; int bytes; uint8_t texel[16]; float seen[4]; } Format;
static const Format kFormats[] = {
	{ "RGBA8Unorm", MTLPixelFormatRGBA8Unorm, 4, { 51, 102, 153, 204 }, { 0.2f, 0.4f, 0.6f, 0.8f } },
	{ "BGRA8Unorm", MTLPixelFormatBGRA8Unorm, 4, { 153, 102, 51, 204 }, { 0.2f, 0.4f, 0.6f, 0.8f } },
	{ "R8Unorm", MTLPixelFormatR8Unorm, 1, { 51 }, { 0.2f, 0, 0, 1 } },
	{ "RG8Unorm", MTLPixelFormatRG8Unorm, 2, { 51, 102 }, { 0.2f, 0.4f, 0, 1 } },
	{ "R16Snorm", MTLPixelFormatR16Snorm, 2, { 0xff, 0x7f }, { 1, 0, 0, 1 } },
	{ "R32Float", MTLPixelFormatR32Float, 4, { 0, 0, 0x20, 0x41 }, { 10, 0, 0, 1 } },
	{ "RGBA32Float", MTLPixelFormatRGBA32Float, 16, { 0, 0, 0x20, 0x41, 0, 0, 0, 0x40, 0, 0, 0x40, 0x40, 0, 0, 0x80, 0x40 }, { 10, 2, 3, 4 } },
	{ "RGBA8Uint", MTLPixelFormatRGBA8Uint, 4, { 7, 8, 9, 10 }, { 7, 8, 9, 10 } },
};
static const int kSwizzles[][4] = { { kZero, kZero, kZero, kZero }, { kOne, kOne, kOne, kOne }, { kRed, kGreen, kBlue, kAlpha }, { kAlpha, kBlue, kGreen, kRed },
	                                { kZero, kZero, kZero, kOne },  { kRed, kZero, kZero, kZero }, { kRed, kRed, kRed, kRed } };
#define COUNT(a) (int)(sizeof(a) / sizeof *(a))

// Every texel of the texture is the format's
static id<MTLTexture> filled(const Format *f, MTLTextureType type, const int *own) {
	MTLTextureDescriptor *d = [MTLTextureDescriptor new];
	d.textureType = type, d.pixelFormat = f->format, d.width = kSide, d.height = type == MTLTextureType1D ? 1 : kSide;
	d.depth = type == MTLTextureType3D ? 2 : 1, d.arrayLength = type == MTLTextureType2DArray ? 2 : 1;
	d.usage = MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView;
	if (own)
		d.swizzle = channels(own);
	id<MTLTexture> t = [gDevice newTextureWithDescriptor:d];
	uint8_t texels[kSide * kSide * 16];
	for (int i = 0; i < kSide * kSide; i++)
		memcpy(texels + i * f->bytes, f->texel, f->bytes);
	const NSUInteger images = type == MTLTextureType3D || type == MTLTextureType2DArray ? 2 : type == MTLTextureTypeCube ? 6 : 1;
	for (NSUInteger i = 0; i < images; i++)
		[t replaceRegion:type == MTLTextureType3D ? MTLRegionMake3D(0, 0, i, kSide, kSide, 1) : MTLRegionMake2D(0, 0, kSide, d.height) mipmapLevel:0
		           slice:type == MTLTextureType3D ? 0 : i withBytes:texels bytesPerRow:type == MTLTextureType1D ? 0 : kSide * f->bytes
		   bytesPerImage:type == MTLTextureType3D ? kSide * kSide * f->bytes : 0];
	return t;
}

static id<MTLTexture> view(id<MTLTexture> t, const int s[4]) {
	const NSUInteger slices = t.textureType == MTLTextureTypeCube ? 6 : t.arrayLength;
	return [t newTextureViewWithPixelFormat:t.pixelFormat textureType:t.textureType levels:NSMakeRange(0, 1) slices:NSMakeRange(0, slices) swizzle:channels(s)];
}

static NSString *compare(const Format *f, const int s[4], const float got[4], double off) {
	for (int c = 0; c < 4; c++) {
		const double want = s[c] == kZero ? 0 : s[c] == kOne ? 1 : f->seen[s[c] - kRed];
		if (!(fabs(got[c] - want) <= off))
			return [NSString stringWithFormat:@"swizzle %d %d %d %d: (%g, %g, %g, %g), channel %d should be %g", s[0], s[1], s[2], s[3], got[0], got[1], got[2], got[3], c, want];
	}
	return nil;
}

static NSString *all(void) {
	NSError *error = nil;
	id<MTLComputePipelineState> p = [gDevice newComputePipelineStateWithFunction:[gLibrary newFunctionWithName:@"many"] error:&error];
	if (!p)
		return error.localizedDescription;
	id<MTLTexture> t = filled(&kFormats[0], MTLTextureType2D, NULL);
	id<MTLBuffer> out = [gDevice newBufferWithLength:1296 * 16 options:MTLResourceStorageModeShared];
	id<MTLCommandBuffer> b = [gQueue commandBuffer];
	id<MTLComputeCommandEncoder> e = [b computeCommandEncoder];
	[e setComputePipelineState:p];
	#define DIGITS(i) { (i) % 6, (i) / 6 % 6, (i) / 36 % 6, (i) / 216 }
	for (int from = 0; from < 1296; from += 12) {
		for (int i = 0; i < 12; i++) {
			const int s[4] = DIGITS(from + i);
			[e setTexture:view(t, s) atIndex:i];
		}
		[e setBuffer:out offset:from * 16 atIndex:0];
		[e dispatchThreads:MTLSizeMake(12, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
	}
	[e endEncoding];
	NSString *why = finish(b), *first = nil;
	int wrong = 0;
	for (int i = 0; i < 1296 && !why; i++) {
		const int s[4] = DIGITS(i);
		NSString *bad = compare(&kFormats[0], s, (const float *)out.contents + 4 * i, 1e-6);
		wrong += bad != nil, first = first ?: bad;
	}
	return why ?: wrong ? [NSString stringWithFormat:@"%d of 1296 wrong, first %@", wrong, first] : nil;
}

// The swizzles above for one format and kind of texture, by a view or (own) by the texture's descriptor
static NSString *some(const Format *f, MTLTextureType type, NSString *kernel, BOOL own) {
	NSError *error = nil;
	id<MTLComputePipelineState> p = [gDevice newComputePipelineStateWithFunction:[gLibrary newFunctionWithName:kernel] error:&error];
	if (!p)
		return error.localizedDescription;
	id<MTLBuffer> out = [gDevice newBufferWithLength:sizeof kSwizzles options:MTLResourceStorageModeShared];
	id<MTLBuffer> args = [gDevice newBufferWithLength:256 * COUNT(kSwizzles) options:MTLResourceStorageModeShared];
	id<MTLTexture> plain = own ? nil : filled(f, type, NULL);
	id<MTLCommandBuffer> b = [gQueue commandBuffer];
	id<MTLComputeCommandEncoder> e = [b computeCommandEncoder];
	[e setComputePipelineState:p];
	NSString *why = nil;
	for (int i = 0; i < COUNT(kSwizzles); i++) {
		id<MTLTexture> t = own ? filled(f, type, kSwizzles[i]) : view(plain, kSwizzles[i]);
		const MTLTextureSwizzleChannels told = t.swizzle, given = channels(kSwizzles[i]);
		if (told.red != given.red || told.green != given.green || told.blue != given.blue || told.alpha != given.alpha)
			why = why ?: [NSString stringWithFormat:@"swizzle %d: the texture says another one", i];
		if ([kernel isEqual:@"argument"]) {
			*(MTLResourceID *)((uint8_t *)args.contents + 256 * i) = t.gpuResourceID;
			[e useResource:t usage:MTLResourceUsageRead];
			[e setBuffer:args offset:256 * i atIndex:1];
		} else {
			[e setTexture:t atIndex:0];
		}
		[e setBuffer:out offset:16 * i atIndex:0];
		[e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
	}
	[e endEncoding];
	NSString *failed = finish(b);
	for (int i = 0; i < COUNT(kSwizzles) && !failed && !why; i++)
		why = compare(f, kSwizzles[i], (const float *)out.contents + 4 * i, 1e-3);
	return failed ?: why;
}

// The same sampled by a draw
static NSString *draws(const Format *f) {
	NSError *error = nil;
	MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
	d.vertexFunction = [gLibrary newFunctionWithName:@"full"], d.fragmentFunction = [gLibrary newFunctionWithName:@"drawn"];
	d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA32Float;
	id<MTLRenderPipelineState> p = [gDevice newRenderPipelineStateWithDescriptor:d error:&error];
	if (!p)
		return error.localizedDescription;
	id<MTLTexture> plain = filled(f, MTLTextureType2D, NULL);
	for (int i = 0; i < COUNT(kSwizzles); i++) {
		MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float width:kSide height:kSide mipmapped:NO];
		td.usage = MTLTextureUsageRenderTarget, td.storageMode = MTLStorageModePrivate;
		id<MTLTexture> target = [gDevice newTextureWithDescriptor:td];
		id<MTLBuffer> out = [gDevice newBufferWithLength:256 * kSide options:MTLResourceStorageModeShared];
		id<MTLCommandBuffer> b = [gQueue commandBuffer];
		MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
		pass.colorAttachments[0].texture = target, pass.colorAttachments[0].loadAction = MTLLoadActionClear;
		pass.colorAttachments[0].clearColor = MTLClearColorMake(9, 9, 9, 9), pass.colorAttachments[0].storeAction = MTLStoreActionStore;
		id<MTLRenderCommandEncoder> e = [b renderCommandEncoderWithDescriptor:pass];
		[e setRenderPipelineState:p];
		[e setFragmentTexture:view(plain, kSwizzles[i]) atIndex:0];
		[e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
		[e endEncoding];
		id<MTLBlitCommandEncoder> blit = [b blitCommandEncoder];
		[blit copyFromTexture:target sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(kSide, kSide, 1) toBuffer:out
		    destinationOffset:0 destinationBytesPerRow:256 destinationBytesPerImage:256 * kSide];
		[blit endEncoding];
		NSString *why = finish(b);
		for (int k = 0; k < kSide * kSide && !why; k++)
			why = compare(f, kSwizzles[i], (const float *)((const uint8_t *)out.contents + k / kSide * 256) + 4 * (k % kSide), 1e-3);
		if (why)
			return why;
	}
	return nil;
}

// A view of a swizzled view (0), of a swizzled texture (1): its parent's swizzle when it is given none, else its own alone
static NSString *views(BOOL own) {
	NSError *error = nil;
	id<MTLComputePipelineState> p = [gDevice newComputePipelineStateWithFunction:[gLibrary newFunctionWithName:@"r2"] error:&error];
	if (!p)
		return error.localizedDescription;
	const Format *f = &kFormats[0];
	const int first[4] = { kGreen, kBlue, kZero, kRed }, second[4] = { kBlue, kOne, kRed, kGreen };
	id<MTLTexture> v = own ? filled(f, MTLTextureType2D, first) : view(filled(f, MTLTextureType2D, NULL), first);
	const NSRange one = NSMakeRange(0, 1);
	id<MTLTexture> all[] = { [v newTextureViewWithPixelFormat:v.pixelFormat], [v newTextureViewWithPixelFormat:v.pixelFormat textureType:MTLTextureType2D levels:one slices:one], view(v, second) };
	for (int i = 0; i < 3; i++) {
		id<MTLBuffer> out = [gDevice newBufferWithLength:16 options:MTLResourceStorageModeShared];
		id<MTLCommandBuffer> b = [gQueue commandBuffer];
		id<MTLComputeCommandEncoder> e = [b computeCommandEncoder];
		[e setComputePipelineState:p], [e setTexture:all[i] atIndex:0], [e setBuffer:out offset:0 atIndex:0];
		[e dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)], [e endEncoding];
		NSString *why = finish(b) ?: compare(f, i < 2 ? first : second, out.contents, 1e-3);
		if (why)
			return [NSString stringWithFormat:@"view %d: %@", i, why];
	}
	return nil;
}

static void run(NSString *name, NSString *(^one)(void)) {
	if (++gCase < gFrom || gCase > gTo)
		return;
	@autoreleasepool {
		NSString *why = one();
		gRun++, gWrong += why != nil;
		printf("%3d %-44s %s%s\n", gCase, name.UTF8String, why ? "FAIL  " : "ok", why ? why.UTF8String : "");
		fflush(stdout);
	}
}

int main(int argc, char **argv) {
	@autoreleasepool {
		alarm(40);
		if (argc > 1)
			gFrom = atoi(argv[1]), gTo = argc > 2 ? atoi(argv[2]) : gFrom;
		NSError *error = nil;
		gDevice = MTLCreateSystemDefaultDevice(), gQueue = [gDevice newCommandQueue];
		gLibrary = [gDevice newLibraryWithSource:kSource options:nil error:&error];
		printf("%s\n", gDevice.name.UTF8String);
		if (!gLibrary) {
			printf("no library: %s\n", error.localizedDescription.UTF8String);
			return 1;
		}
		run(@"all 1296 swizzles, RGBA8Unorm", ^{ return all(); });
		for (int own = 0; own < 2; own++)
			for (int i = 0; i < COUNT(kFormats); i++) {
				const Format *f = &kFormats[i];
				NSString *kernel = f->format == MTLPixelFormatRGBA8Uint ? @"r2u" : @"r2";
				run([NSString stringWithFormat:@"%s, %s", f->name, own ? "the texture's own" : "a view's"], ^{ return some(f, MTLTextureType2D, kernel, own); });
			}
		static const struct { const char *name; MTLTextureType type; const char *kernel; } kinds[] = {
			{ "1D", MTLTextureType1D, "r1" }, { "2D array", MTLTextureType2DArray, "r2a" }, { "3D", MTLTextureType3D, "r3" }, { "cube", MTLTextureTypeCube, "rc" },
			{ "2D sampled", MTLTextureType2D, "sampled" }, { "2D in an argument buffer", MTLTextureType2D, "argument" },
		};
		for (int k = 0; k < COUNT(kinds); k++)
			for (int i = 0; i < 5; i += 4) {   // RGBA8Unorm, R16Snorm
				const MTLTextureType type = kinds[k].type;
				NSString *kernel = @(kinds[k].kernel);
				run([NSString stringWithFormat:@"%s, %s", kFormats[i].name, kinds[k].name], ^{ return some(&kFormats[i], type, kernel, NO); });
			}
		run(@"RGBA8Unorm, sampled by a draw", ^{ return draws(&kFormats[0]); });
		run(@"R16Snorm, sampled by a draw", ^{ return draws(&kFormats[4]); });
		run(@"views of a swizzled view", ^{ return views(NO); });
		run(@"views of a swizzled texture", ^{ return views(YES); });
		printf("%d of %d cases wrong\n", gWrong, gRun);
	}
	return gWrong != 0;
}
