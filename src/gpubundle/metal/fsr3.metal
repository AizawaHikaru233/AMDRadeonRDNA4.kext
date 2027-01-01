// fsr3.metal: what MetalFX's scalers need beside AMD's own passes, in the bundle's fsr3.metallib: the temporal one's (RDNA4FXTemporal.mm) clears
// between FSR 3.1's passes and its exposure, the spatial one's (RDNA4MTLDevice.mm) conversions
// (tools/gen/build-fsr3.sh): AMD's backends clear these resources with the API's clears.
#include <metal_stdlib>
using namespace metal;

kernel void fsr3_clear_texture(texture2d<float, access::write> t [[texture(0)]], constant float4 &value [[buffer(0)]],
                               uint2 p [[thread_position_in_grid]])
{
	if (p.x < t.get_width() && p.y < t.get_height())
		t.write(value, p);
}

kernel void fsr3_clear_words(device uint *words [[buffer(0)]], constant uint2 &value [[buffer(1)]], uint i [[thread_position_in_grid]])
{
	if (i < value.y)   // (value.x into words 0 .. value.y - 1)
		words[i] = value.x;
}

// FSR multiplies the colour by its exposure texture's value (0: by 1); MetalFX divides it by preExposure too
kernel void fsr3_exposure(texture2d<float> given [[texture(0)]], texture2d<float, access::write> t [[texture(1)]], constant float &preExposure [[buffer(0)]])
{
	const float e = given.read(uint2(0)).x;
	t.write(float4((e == 0 ? 1 : e) / preExposure), uint2(0));
}

// The spatial scaler's conversions, for the formats that FSR 1's kernels do not read or write: into RGBA16Float, and out of it with a draw
kernel void fx_copy(texture2d<float> from [[texture(0)]], texture2d<float, access::write> to [[texture(1)]], uint2 p [[thread_position_in_grid]])
{
	to.write(from.read(p), p);
}
vertex float4 fx_all(uint i [[vertex_id]]) { return float4(float2(i & 1, i >> 1) * 4 - 1, 0, 1); }
fragment float4 fx_texel(float4 p [[position]], texture2d<float> from [[texture(0)]]) { return from.read(uint2(p.xy)); }
