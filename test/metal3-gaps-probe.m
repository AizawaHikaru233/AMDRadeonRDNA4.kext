// The Metal 3 calls the driver did not answer (2026-12-28): a render pipeline's limits, sampler arrays with LOD clamps for the mesh and the
// object stage, a texture shared with another process, rootResource, setOwnerWithIdentity: and which encoder a command buffer failed in.
//   clang -fobjc-arc -framework Foundation -framework Metal test/metal3-gaps-probe.m -o /tmp/p && /tmp/p     (-arch x86_64 for the rig)
#import <Metal/Metal.h>
#include <bsm/libbsm.h>
#include <mach/mach.h>
#include <servers/bootstrap.h>
#include <spawn.h>
#include <sys/wait.h>
#pragma clang diagnostic ignored "-Wdeprecated-declarations"

@interface NSObject (Handle)   // MTLSharedTextureHandle's, as its NSSecureCoding sends it over XPC
- (mach_port_t)createMachPort;
- (id)initWithMachPort:(mach_port_t)port;
@end

static int bad;
#define CHECK(ok, ...) do { const int k = (ok); bad += !k; printf("%s  ", k ? "ok  " : "BAD "); printf(__VA_ARGS__); puts(""); } while (0)
extern char **environ;

typedef struct { mach_msg_header_t h; mach_msg_body_t body; mach_msg_port_descriptor_t port; mach_msg_trailer_t trailer; } Message;

static id<MTLBuffer> pixels(id<MTLDevice> d, id<MTLTexture> t)
{
	id<MTLBuffer> b = [d newBufferWithLength:256 * t.height options:0];
	id<MTLCommandBuffer> cb = [[d newCommandQueue] commandBuffer];
	id<MTLBlitCommandEncoder> x = [cb blitCommandEncoder];
	[x copyFromTexture:t sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(t.width, t.height, 1) toBuffer:b
	    destinationOffset:0 destinationBytesPerRow:256 destinationBytesPerImage:256 * t.height];
	[x endEncoding];
	[cb commit];
	[cb waitUntilCompleted];
	return b;
}
static void clearTo(id<MTLDevice> d, id<MTLTexture> t, MTLClearColor c)
{
	MTLRenderPassDescriptor *p = [MTLRenderPassDescriptor renderPassDescriptor];
	p.colorAttachments[0].texture = t, p.colorAttachments[0].loadAction = MTLLoadActionClear, p.colorAttachments[0].storeAction = MTLStoreActionStore;
	p.colorAttachments[0].clearColor = c;
	id<MTLCommandBuffer> cb = [[d newCommandQueue] commandBuffer];
	[[cb renderCommandEncoderWithDescriptor:p] endEncoding];
	[cb commit];
	[cb waitUntilCompleted];
}

// The other process: a handle's port from the parent, its texture's pixels checked (red), then drawn blue
static int child(id<MTLDevice> d, const char *name)
{
	mach_port_t to = 0, reply = 0;
	if (bootstrap_look_up(bootstrap_port, name, &to))
		return 2;
	mach_port_allocate(mach_task_self(), MACH_PORT_RIGHT_RECEIVE, &reply);
	Message m = { .h = { MACH_MSGH_BITS(MACH_MSG_TYPE_COPY_SEND, MACH_MSG_TYPE_MAKE_SEND_ONCE), sizeof(mach_msg_header_t), to, reply } };
	if (mach_msg(&m.h, MACH_SEND_MSG | MACH_RCV_MSG | MACH_RCV_TIMEOUT, sizeof(mach_msg_header_t), sizeof m, reply, 10000, 0))
		return 3;
	id<MTLTexture> t = [d newSharedTextureWithHandle:[(id)[MTLSharedTextureHandle alloc] initWithMachPort:m.port.name]];
	if (!t || t.width != 64 || t.height != 48 || t.pixelFormat != MTLPixelFormatRGBA8Unorm || !t.isShareable)
		return 4;
	if (((uint32_t *)pixels(d, t).contents)[64 * 47 + 63] != 0xff0000ff)
		return 5;
	clearTo(d, t, MTLClearColorMake(0, 0, 1, 1));
	return 0;
}

static void shared(id<MTLDevice> d, const char *self)
{
	MTLTextureDescriptor *desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:64 height:48 mipmapped:NO];
	desc.storageMode = MTLStorageModePrivate, desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
	id<MTLTexture> plain = [d newTextureWithDescriptor:desc], t = [d newSharedTextureWithDescriptor:desc];
	t.label = @"mine";
	CHECK(!plain.isShareable && !plain.newSharedTextureHandle && !plain.rootResource, "an ordinary texture cannot be shared");
	CHECK(t && t.isShareable, "a shared texture");
	if (!t)
		return;
	MTLSharedTextureHandle *h = [t newSharedTextureHandle];
	CHECK(h && h.device == d && [h.label isEqual:@"mine"], "its handle: device, label %s", h.label.UTF8String);
	id<MTLTexture> view = [t newTextureViewWithPixelFormat:MTLPixelFormatRGBA8Unorm_sRGB];
	CHECK(view.rootResource == t && !view.isShareable, "a view of it: its root, not shareable");
	desc.storageMode = MTLStorageModeShared;
	CHECK(![d newSharedTextureWithDescriptor:desc], "not one in shared memory");
	id<MTLBuffer> b = [d newBufferWithLength:256 * 48 options:0];
	CHECK([b newTextureWithDescriptor:desc offset:0 bytesPerRow:256].rootResource == b, "the root of a buffer's texture");

	clearTo(d, t, MTLClearColorMake(1, 0, 0, 1));
	char name[64];
	snprintf(name, sizeof name, "org.rdna4.probe.%d", getpid());
	mach_port_t port = 0;
	pid_t pid = 0;
	int status = -1;
	if (bootstrap_check_in(bootstrap_port, name, &port) || posix_spawn(&pid, self, NULL, NULL, (char *[]) { (char *)self, "child", name, NULL }, environ)) {
		CHECK(0, "the other process");
		return;
	}
	Message m = {};
	if (!mach_msg(&m.h, MACH_RCV_MSG | MACH_RCV_TIMEOUT, 0, sizeof m, port, 10000, 0)) {
		Message r = { .h = { MACH_MSGH_BITS(MACH_MSG_TYPE_MOVE_SEND_ONCE, 0) | MACH_MSGH_BITS_COMPLEX, offsetof(Message, trailer), m.h.msgh_remote_port }, .body = { 1 },
			.port = { .name = [(id)h createMachPort], .disposition = MACH_MSG_TYPE_MOVE_SEND, .type = MACH_MSG_PORT_DESCRIPTOR } };
		mach_msg(&r.h, MACH_SEND_MSG, r.h.msgh_size, 0, 0, 0, 0);
	}
	waitpid(pid, &status, 0);
	CHECK(!status, "another process reads it (status 0x%x)", status);
	const uint32_t now = ((uint32_t *)pixels(d, t).contents)[64 * 47 + 63];
	CHECK(now == 0xffff0000, "and draws into it: 0x%08x", now);
}

static NSString *const kSource = @"#include <metal_stdlib>\nusing namespace metal;\n"
	"struct V { float4 p [[position]]; }; struct P { int a; };\n"
	"vertex float4 v() { return 0; } fragment float4 f() { return 1; }\n"
	"[[object, max_total_threads_per_threadgroup(4), max_total_threadgroups_per_mesh_grid(7)]] void o(object_data P &p [[payload]], mesh_grid_properties g,\n"
	"	texture2d<float> t [[texture(0)]], sampler a [[sampler(1)]], sampler b [[sampler(2)]], device float *out [[buffer(0)]])\n"
	"{ p.a = 1; out[0] = t.sample(a, 0.5, level(0)).x; out[1] = t.sample(b, 0.5, level(9)).x; g.set_threadgroups_per_grid(uint3(1)); }\n"
	"[[mesh, max_total_threads_per_threadgroup(20)]] void m(mesh<V, void, 3, 1, topology::triangle> q, object_data const P &p [[payload]],\n"
	"	texture2d<float> t [[texture(0)]], sampler a [[sampler(1)]], sampler b [[sampler(2)]], device float *out [[buffer(0)]])\n"
	"{ q.set_primitive_count(0); out[2] = t.sample(a, 0.5, level(0)).x; out[3] = t.sample(b, 0.5, level(9)).x; }\n"
	"kernel void k(device int *b [[buffer(0)]]) { b[0] = 7; }";

static void meshStages(id<MTLDevice> d, id<MTLLibrary> l)
{
	NSError *e = nil;
	MTLRenderPipelineDescriptor *r = [MTLRenderPipelineDescriptor new];
	r.vertexFunction = [l newFunctionWithName:@"v"], r.fragmentFunction = [l newFunctionWithName:@"f"];
	r.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
	id<MTLRenderPipelineState> p = [d newRenderPipelineStateWithDescriptor:r error:&e];
	CHECK(p && !p.maxTotalThreadsPerThreadgroup && !p.maxTotalThreadgroupsPerMeshGrid && !p.maxTotalThreadsPerMeshThreadgroup && !p.maxTotalThreadsPerObjectThreadgroup &&
	      p.meshThreadExecutionWidth && p.objectThreadExecutionWidth, "an ordinary pipeline's limits");
	if (@available(macOS 15.0, *))
		CHECK(p.shaderValidation == MTLShaderValidationDisabled, "not validated");
	MTLMeshRenderPipelineDescriptor *q = [MTLMeshRenderPipelineDescriptor new];
	q.objectFunction = [l newFunctionWithName:@"o"], q.meshFunction = [l newFunctionWithName:@"m"], q.fragmentFunction = r.fragmentFunction;
	q.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
	p = [d newRenderPipelineStateWithMeshDescriptor:q options:0 reflection:nil error:&e];
	CHECK(p && p.maxTotalThreadsPerMeshThreadgroup >= 20 && p.maxTotalThreadsPerObjectThreadgroup >= 4 && p.maxTotalThreadgroupsPerMeshGrid >= 7, "a mesh pipeline's: %lu %lu %lu",
	      p.maxTotalThreadsPerMeshThreadgroup, p.maxTotalThreadsPerObjectThreadgroup, p.maxTotalThreadgroupsPerMeshGrid);

	MTLTextureDescriptor *desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Float width:16 height:16 mipmapped:YES];
	id<MTLTexture> t = [d newTextureWithDescriptor:desc];
	float level[256];
	for (NSUInteger i = 0; i < t.mipmapLevelCount; i++) {
		for (int k = 0; k < 256; k++)
			level[k] = i;
		[t replaceRegion:MTLRegionMake2D(0, 0, 16 >> i, 16 >> i) mipmapLevel:i withBytes:level bytesPerRow:64];
	}
	MTLSamplerDescriptor *sd = [MTLSamplerDescriptor new];
	sd.mipFilter = MTLSamplerMipFilterNearest;
	id<MTLSamplerState> s = [d newSamplerStateWithDescriptor:sd], both[2] = { s, s };
	desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:16 height:16 mipmapped:NO];
	desc.usage = MTLTextureUsageRenderTarget, desc.storageMode = MTLStorageModePrivate;
	MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
	pass.colorAttachments[0].texture = [d newTextureWithDescriptor:desc];
	id<MTLBuffer> out = [d newBufferWithLength:64 options:0];
	id<MTLCommandBuffer> cb = [[d newCommandQueue] commandBuffer];
	id<MTLRenderCommandEncoder> x = [cb renderCommandEncoderWithDescriptor:pass];
	[x setRenderPipelineState:p];
	[x setObjectTexture:t atIndex:0];
	[x setMeshTexture:t atIndex:0];
	[x setObjectBuffer:out offset:0 atIndex:0];
	[x setMeshBuffer:out offset:0 atIndex:0];
	[x setObjectSamplerStates:both lodMinClamps:(float[]) { 1, 0 } lodMaxClamps:(float[]) { 9, 2 } withRange:NSMakeRange(1, 2)];
	[x setMeshSamplerStates:both lodMinClamps:(float[]) { 3, 0 } lodMaxClamps:(float[]) { 9, 1 } withRange:NSMakeRange(1, 2)];
	[x drawMeshThreadgroups:MTLSizeMake(1, 1, 1) threadsPerObjectThreadgroup:MTLSizeMake(1, 1, 1) threadsPerMeshThreadgroup:MTLSizeMake(1, 1, 1)];
	[x endEncoding];
	[cb commit];
	[cb waitUntilCompleted];
	const float *f = out.contents;
	CHECK(f[0] == 1 && f[1] == 2 && f[2] == 3 && f[3] == 1, "sampler clamps, object %g %g (1 2), mesh %g %g (3 1)", f[0], f[1], f[2], f[3]);
}

static void owner(id<MTLDevice> d)
{
	task_id_token_t token = 0;
	task_create_identity_token(mach_task_self(), &token);
	id<MTLBuffer> b = [d newBufferWithLength:65536 options:0];
	id<MTLTexture> t = [d newTextureWithDescriptor:[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:16 height:16 mipmapped:NO]];
	if (@available(macOS 14.4, *))
		CHECK(![b setOwnerWithIdentity:token] && ![t setOwnerWithIdentity:token] && [b setOwnerWithIdentity:0x1234], "owner: this process, not a bad token");
}

// A parallel encoder ended before one of its encoders fails the command buffer (Apple's stops the program: ours only)
static void failure(id<MTLDevice> d, id<MTLLibrary> l, BOOL asked)
{
	NSError *e = nil;
	id<MTLComputePipelineState> k = [d newComputePipelineStateWithFunction:[l newFunctionWithName:@"k"] error:&e];
	id<MTLBuffer> b[2] = { [d newBufferWithLength:64 options:0], [d newBufferWithLength:64 options:0] };
	MTLCommandBufferDescriptor *cd = [MTLCommandBufferDescriptor new];
	cd.errorOptions = asked ? MTLCommandBufferErrorOptionEncoderExecutionStatus : MTLCommandBufferErrorOptionNone;
	id<MTLCommandBuffer> cb = [[d newCommandQueue] commandBufferWithDescriptor:cd];
	for (int i = 0; i < 3; i++) {
		if (i == 1) {
			MTLTextureDescriptor *desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:16 height:16 mipmapped:NO];
			desc.usage = MTLTextureUsageRenderTarget, desc.storageMode = MTLStorageModePrivate;
			MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
			pass.colorAttachments[0].texture = [d newTextureWithDescriptor:desc];
			id<MTLParallelRenderCommandEncoder> x = [cb parallelRenderCommandEncoderWithDescriptor:pass];
			x.label = @"second";
			id<MTLRenderCommandEncoder> part = [x renderCommandEncoder];
			[part insertDebugSignpost:@"here"];
			[x endEncoding];
			continue;
		}
		id<MTLComputeCommandEncoder> x = [cb computeCommandEncoder];
		[x setComputePipelineState:k];
		[x setBuffer:b[i / 2] offset:0 atIndex:0];
		[x dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
		[x endEncoding];
		x.label = i ? @"third" : @"first";
	}
	[cb commit];
	[cb waitUntilCompleted];
	NSArray<id<MTLCommandBufferEncoderInfo>> *info = cb.error.userInfo[MTLCommandBufferEncoderInfoErrorKey];
	CHECK(cb.status == MTLCommandBufferStatusError && [cb.error.domain isEqual:MTLCommandBufferErrorDomain], "a failed command buffer: %s", cb.error.localizedDescription.UTF8String);
	CHECK(((int *)b[0].contents)[0] == 7 && ((int *)b[1].contents)[0] == 0, "the encoder before ran, the one after did not");
	if (!asked) {
		CHECK(!info, "no encoders in its error unless asked for");
		return;
	}
	CHECK(info.count == 3 && info[0].errorState == MTLCommandEncoderErrorStateCompleted && info[1].errorState == MTLCommandEncoderErrorStateFaulted &&
	      info[2].errorState == MTLCommandEncoderErrorStatePending && [info[0].label isEqual:@"first"] && [info[1].label isEqual:@"second"] &&
	      [info[1].debugSignposts isEqual:@[ @"here" ]] && !info[2].debugSignposts.count, "its error names the encoder: %s", info.description.UTF8String);
}

int main(int c, char **v)
{
	setvbuf(stdout, NULL, _IOLBF, 0);
	@autoreleasepool {
		id<MTLDevice> d = MTLCreateSystemDefaultDevice();
		if (c > 2)
			return child(d, v[2]);
		printf("%s\n", d.name.UTF8String);
		NSError *e = nil;
		id<MTLLibrary> l = [d newLibraryWithSource:kSource options:nil error:&e];
		if (!l)
			return printf("%s\n", e.localizedDescription.UTF8String), 1;
		meshStages(d, l);
		shared(d, v[0]);
		owner(d);
		if ([NSStringFromClass([(id)d class]) hasPrefix:@"RDNA4"]) {
			failure(d, l, YES);
			failure(d, l, NO);
		}
		printf("metal3-gaps-probe: %d wrong\n", bad);
	}
	return bad != 0;
}
