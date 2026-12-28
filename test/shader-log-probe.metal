// test/shader-log-probe.m's shaders
#include <metal_stdlib>
#include <metal_logging>
using namespace metal;

constant os_log mine("org.rdna4.probe", "cat");

kernel void kinds(device int *o [[buffer(0)]], uint i [[thread_position_in_grid]])
{
	os_log_default.log("all %u %hhu %hd %x %c %f %.1f %f %lu %d", i, uchar(7), short(-3), 255u, 'a', i + 0.5f, 1.5f, 0.25h, (1ul << 33) + i, true);
	os_log_default.log("between");
	mine.log_error("floats %v4hlf after %d", float4(i, 1, 2, 3), 7);
	mine.log_error("ints %v3hld", int3(4, 5, i));
	mine.log_error("halves %v2hf", half2(9, i));
	o[i] = i;
}
kernel void levels(device int *o [[buffer(0)]], uint i [[thread_position_in_grid]])
{
	os_log_default.log_debug("debug");
	os_log_default.log_info("info");
	os_log_default.log("notice");
	os_log_default.log_error("error");
	os_log_default.log_with_type(log_type_fault, "fault");
	o[i] = i;
}
kernel void many(device int *o [[buffer(0)]], uint i [[thread_position_in_grid]])
{
	os_log_default.log("thread %u", i);
	o[i] = i;
}
vertex float4 corner(uint i [[vertex_id]])
{
	os_log_default.log("corner %u", i);
	return float4(i == 1 ? 3 : -1, i == 2 ? 3 : -1, 0, 1);
}
fragment float4 pixel(float4 p [[position]])
{
	os_log_default.log("pixel %f %f", p.x, p.y);
	return 1;
}
