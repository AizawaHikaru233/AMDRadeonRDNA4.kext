// fragment-simd-probe.m: SIMD-group functions in fragment shaders, with pixels missing at edges, discarded, and left out by conditions. The CPU puts
// each group together again from what its pixels report: helper threads count, a discarded pixel counts while its quad has another alive. Then
// writes a pixel makes before its discard. Run on an M5 it is right too.
//   clang -fobjc-arc -framework Foundation -framework Metal test/fragment-simd-probe.m -o fragment-simd-probe && ./fragment-simd-probe [first seed] [count]
#import <Metal/Metal.h>
static uint32_t st; static uint32_t rnd(void) { st ^= st << 13; st ^= st >> 17; st ^= st << 5; return st; } static uint32_t in(uint32_t n) { return (rnd() >> 3) % n; }
static uint32_t mix(uint32_t a, uint32_t b) { uint32_t h = a * 2654435761u ^ b; h ^= h >> 15; h *= 2246822519u; return h ^ h >> 13; }
// a write before the discard stands, though a later one goes to the same place
static int before(id<MTLDevice> d, id<MTLCommandQueue> q) {
	NSError *e;
	id<MTLLibrary> lib = [d newLibraryWithSource:@"#include <metal_stdlib>\nusing namespace metal;\nvertex float4 v(uint i [[vertex_id]]) { return float4(i == 1 ? 3 : -1, i == 2 ? 3 : -1, 0, 1); }\nfragment float4 f(float4 p [[position]], device uint *o [[buffer(0)]]) { uint n = uint(p.y) * 64 + uint(p.x); o[n] = 1; if (n % 5 != 0) discard_fragment(); o[n] = 2; return 1; }" options:nil error:&e];
	MTLRenderPipelineDescriptor *pd = [MTLRenderPipelineDescriptor new];
	pd.vertexFunction = [lib newFunctionWithName:@"v"];
	pd.fragmentFunction = [lib newFunctionWithName:@"f"];
	pd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
	id<MTLRenderPipelineState> ps = [d newRenderPipelineStateWithDescriptor:pd error:&e];
	MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:64 height:64 mipmapped:NO];
	td.usage = MTLTextureUsageRenderTarget;
	td.storageMode = MTLStorageModePrivate;
	MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
	rp.colorAttachments[0].texture = [d newTextureWithDescriptor:td];
	rp.colorAttachments[0].loadAction = MTLLoadActionClear;
	id<MTLBuffer> o = [d newBufferWithLength:64 * 64 * 4 options:0];
	id<MTLCommandBuffer> c = [q commandBuffer];
	id<MTLRenderCommandEncoder> x = [c renderCommandEncoderWithDescriptor:rp];
	[x setRenderPipelineState:ps];
	[x setFragmentBuffer:o offset:0 atIndex:0];
	[x drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
	[x endEncoding];
	[c commit];
	[c waitUntilCompleted];
	int bad = 0;
	for (int i = 0; i < 64 * 64; i++)
		bad += ((uint32_t *)o.contents)[i] != (i % 5 ? 1 : 2);
	printf("writes before a discard: %d of 4096 wrong\n", bad);
	return bad;
}
int main(int argc, char **argv) { @autoreleasepool { id<MTLDevice> d = MTLCreateSystemDefaultDevice(); id<MTLCommandQueue> q = [d newCommandQueue]; const int first = argc > 1 ? atoi(argv[1]) : 0, count = argc > 2 ? atoi(argv[2]) : 60; long seen = 0, groups = 0, part = 0; int wrong = 0, failed = 0; enum { W = 64 }; NSCountedSet *kinds = [NSCountedSet new]; wrong += before(d, q);
	for (int seed = first; seed < first + count; seed++) @autoreleasepool { st = seed * 2654435761u ^ 0xf51; if (!st) st = 1; for (int i = 0; i < 6; i++) rnd(); const int disc = in(3), mod = in(2) ? 2 + in(4) : 1, tris = 1 + in(12); const uint32_t salt = rnd(); NSError *e;
		NSString *s = [NSString stringWithFormat:@"#include <metal_stdlib>\nusing namespace metal;\nuint mix_(uint a, uint b) { uint h = a * 2654435761u ^ b; h ^= h >> 15; h *= 2246822519u; return h ^ h >> 13; }\nstruct V { float4 p [[position]]; uint t [[flat]]; };\nvertex V v(uint i [[vertex_id]], constant float2 *p [[buffer(0)]]) { V o; o.p = float4(p[i], 0, 1); o.t = i / 3; return o; }\nstruct R { uint on, key, lane, sum, inc, exc, prod, mn, mx, x, cnt, lead, any, all, or_, pexc; };\n[[early_fragment_tests]] fragment void f_(V i [[stage_in]]) {}\nfragment float4 f(V i [[stage_in]], device R *o [[buffer(0)]], uint l [[thread_index_in_simdgroup]]) { uint n = i.t * %d + uint(i.p.y) * %d + uint(i.p.x); uint m = mix_(n, %uu); { o[n].key = simd_broadcast_first(n) + 1; o[n].lane = l; o[n].on = 1; } %@ if ((m >> 8) %% %d == 0) { uint v = m >> 20; R r; r.on = 2; r.key = o[n].key; r.lane = l; r.sum = simd_sum(v); r.inc = simd_prefix_inclusive_sum(v); r.exc = simd_prefix_exclusive_sum(v); r.prod = simd_product(v | 1); r.mn = simd_min(v); r.mx = simd_max(v); r.x = simd_xor(v); r.cnt = popcount(uint(simd_vote::vote_t(simd_active_threads_mask()))); r.lead = simd_is_first(); r.any = simd_any(v %% 9 == 0); r.all = simd_all(v %% 9 != 1); r.or_ = simd_or(v); r.pexc = simd_prefix_exclusive_product(v | 1); o[n] = r; } return 1; }\n", W * W, W, salt, disc == 1 ? @"if (m % 3 == 0) discard_fragment();" : disc == 2 ? @"if (m % 5 != 0) discard_fragment();" : @"", mod];
		id<MTLLibrary> lib = [d newLibraryWithSource:s options:nil error:&e]; MTLRenderPipelineDescriptor *pd = [MTLRenderPipelineDescriptor new]; pd.vertexFunction = [lib newFunctionWithName:@"v"]; pd.fragmentFunction = [lib newFunctionWithName:@"f"]; pd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm; id<MTLRenderPipelineState> ps = lib ? [d newRenderPipelineStateWithDescriptor:pd error:&e] : nil; if (!ps) { failed++; printf("%d %.300s\n", seed, e.localizedDescription.UTF8String); continue; }
		MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:W height:W mipmapped:NO]; td.usage = MTLTextureUsageRenderTarget; td.storageMode = MTLStorageModePrivate; id<MTLTexture> t = [d newTextureWithDescriptor:td]; float P[72]; for (int i = 0; i < tris * 6; i++) P[i] = (rnd() >> 8) * 0x1p-24 * 2.4 - 1.2; const NSUInteger len = tris * W * W * 64; id<MTLBuffer> o = [d newBufferWithLength:len options:0]; MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor]; rp.colorAttachments[0].texture = t; rp.colorAttachments[0].loadAction = MTLLoadActionClear; id<MTLCommandBuffer> c = [q commandBuffer]; id<MTLRenderCommandEncoder> x = [c renderCommandEncoderWithDescriptor:rp]; [x setRenderPipelineState:ps]; [x setVertexBytes:P length:tris * 24 atIndex:0]; [x setFragmentBuffer:o offset:0 atIndex:0]; [x drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:tris * 3]; [x endEncoding]; [c commit]; [c waitUntilCompleted]; if (c.error) { failed++; printf("%d ERROR %s\n", seed, c.error.localizedDescription.UTF8String); continue; }
		typedef struct { uint32_t on, f[15]; } R; const R *r = o.contents; const int all = tris * W * W; int *G = malloc(all * 32 * 4); memset(G, -1, all * 128); int said = 0; for (int n = 0; n < all; n++) if (r[n].on) { const uint32_t k = r[n].f[0] - 1, l = r[n].f[1]; if (k >= all || l > 31 || G[k * 32 + l] >= 0) { wrong++; if (!said++) printf("%d pixel %d: group %u lane %u taken or none\n", seed, n, k, l); } else G[k * 32 + l] = n; seen++; }
		int *Q = malloc(all * 32 * 4); memcpy(Q, G, all * 128); for (int k = 0; k < all; k++) for (int l = 0; l < 32; l++) if (G[k * 32 + l] >= 0) { const int n = G[k * 32 + l], j = (n % W & 1) | (n / W % W & 1) << 1; if (j != (l & 3)) { wrong++; if (!said++) printf("%d pixel %d in lane %d\n", seed, n, l); } for (int z = 0; z < 4; z++) { int *at = &Q[k * 32 + (l & ~3) + z]; if (*at < 0) *at = (n & ~(1 | W)) + (z & 1) + (z >> 1) * W; } }
		#define V_(n) (mix(n, salt) >> 20)
		#define GONE(n) (disc == 1 ? mix(n, salt) % 3 == 0 : disc == 2 ? mix(n, salt) % 5 != 0 : 0)
		for (int k = 0; k < all; k++) { uint32_t sum = 0, prod = 1, mn = ~0u, mx = 0, xr = 0, cnt = 0, any = 0, al = 1, orr = 0; int lead = -1; for (int l = 0; l < 32; l++) if (Q[k * 32 + l] >= 0) { const int n_ = Q[k * 32 + l]; const uint32_t v = V_(n_); bool live = false; for (int z = 0; z < 4; z++) { const int g_ = G[k * 32 + (l & ~3) + z]; live |= g_ >= 0 && !GONE(g_); } if (!live || (mix(n_, salt) >> 8) % mod) { Q[k * 32 + l] = -1; continue; } if (lead < 0) lead = l; cnt++; sum += v; prod *= v | 1; mn = MIN(mn, v); mx = MAX(mx, v); xr ^= v; orr |= v; any |= v % 9 == 0; al &= v % 9 != 1; } if (!cnt) continue; groups++; part += cnt < 32; uint32_t run = 0, rp_ = 1; for (int l = 0; l < 32; l++) if (Q[k * 32 + l] >= 0) { const int n_ = Q[k * 32 + l]; const uint32_t v = V_(n_), *f = r[n_].f, w[13] = { sum, run + v, run, prod, mn, mx, xr, cnt, l == lead, any, al, orr, rp_ }; static const char *N[] = { "sum", "inclusive", "exclusive", "product", "min", "max", "xor", "count", "is_first", "any", "all", "or", "exclusive product" }; if (r[n_].on == 2 && G[k * 32 + l] >= 0) for (int j = 0; j < 13; j++) if (f[2 + j] != w[j]) { wrong++; [kinds addObject:@(N[j])]; if (!said++) printf("%d group %d lane %d of %u: %s %u, not %u (discard %d, 1 of %d)\n", seed, k, l, cnt, N[j], f[2 + j], w[j], disc, mod); break; } run += v; rp_ *= v | 1; } } free(G); free(Q); }
	printf("%d from %d on %s: %ld pixels in %ld groups (%ld not full), %d wrong, %d failed;", count, first, d.name.UTF8String, seen, groups, part, wrong, failed); for (NSString *k in kinds) printf(" %s %lu", k.UTF8String, [kinds countForObject:k]); puts(""); return wrong || failed; } }
