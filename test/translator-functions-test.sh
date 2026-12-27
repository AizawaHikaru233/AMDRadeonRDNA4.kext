#!/bin/sh
# Metal functions that few programs use, through the translator: that each gives a code object, and what it computes where the arguments are
# constants, which the result then is too. $1: the translator (make metal-helper); skipped, loudly, where it was not built. What the card
# computes is test/small-functions-probe.m's.
set -u
TOOL=${1:-Build/m3/x86_64/air2amdgpu}
if ! [ -x "$TOOL" ]; then
	echo "translator-functions-test: SKIPPED ($TOOL not found; make metal-helper, or set AIR2AMDGPU)"
	exit 0
fi
T=$(mktemp -d "${TMPDIR:-/tmp}/rdna4-functions-test.XXXXXX")
trap 'rm -rf "$T"' EXIT
export RDNA4_DRAW_SCRATCH=1   # as the native driver has it
fail=0

# a kernel r[i] = f(i, a texture), the function f from stdin
kernel() {   # name
	cat > "$T/$1.ll" <<'LL'
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v27-apple-macosx15.0.0"
define void @k(ptr addrspace(1) %r, ptr addrspace(1) %t, i32 %i) {
  %at = zext i32 %i to i64
  %p = getelementptr inbounds float, ptr addrspace(1) %r, i64 %at
  %y = call float @f(i32 %i, ptr addrspace(1) %t)
  store float %y, ptr addrspace(1) %p, align 4
  ret void
}
!air.kernel = !{!0}
!0 = !{ptr @k, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"r"}
!4 = !{i32 1, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.arg_type_name", !"texture2d<uint, read_write>", !"air.arg_name", !"t"}
!5 = !{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"i"}
LL
	cat >> "$T/$1.ll"
}
check() {   # name, ok [a word its code has to hold]
	{ perl -e 'alarm 60; exec @ARGV' "$TOOL" "$T/$1.ll" k "$T/$1.out" > "$T/$1.said" 2>&1; } 2> /dev/null
	code=$?
	[ $code = 0 ] && [ -s "$T/$1.out" ] && { [ $# = 2 ] || od -An -v -tx4 "$T/$1.out" | grep -q "$3"; } && return
	echo "translator-functions-test: FAIL: $1: exit code $code, expected: $2 ${3-}: $(head -c 300 "$T/$1.said")"
	fail=1
}

# 3.25 (1064 of 11 bits), 5.5 (1112) and 7.25 (570 of 10 bits): 3.25 + 100 * 5.5 + 10000 * 7.25 = 73053.25
word=$((1064 | 1112 << 11 | 570 << 22))
sum='
  %x = extractelement <3 x float> %v, i64 0
  %y = extractelement <3 x float> %v, i64 1
  %z = extractelement <3 x float> %v, i64 2
  %b = fmul float %y, 100.0
  %c = fmul float %z, 10000.0
  %d = fadd float %x, %b
  %e = fadd float %d, %c
  ret float %e
}'
kernel rg11b10f <<LL
declare <3 x float> @air.unpack.unorm.rg11b10f.v3f32(i32)
define internal float @f(i32 %i, ptr addrspace(1) %t) {
  %v = call <3 x float> @air.unpack.unorm.rg11b10f.v3f32(i32 $word)$sum
LL
check rg11b10f ok 478eaea0

# 300, 5 and 511 times 2^(20 - 24): 18.75 + 100 * 0.3125 + 10000 * 31.9375 = 319425
kernel rgb9e5 <<LL
declare <3 x float> @air.unpack.unorm.rgb9e5.v3f32(i32)
define internal float @f(i32 %i, ptr addrspace(1) %t) {
  %v = call <3 x float> @air.unpack.unorm.rgb9e5.v3f32(i32 $((300 | 5 << 9 | 511 << 18 | 20 << 27)))$sum
LL
check rgb9e5 ok 489bf820

kernel gather <<'LL'
@s = internal addrspace(2) constant i64 -9188470239001476535, align 8
declare { <4 x float>, i8 } @air.gather_texture_2d.v4f32(ptr addrspace(1), ptr addrspace(2), <2 x float>, i1, <2 x i32>, i32, i32)
define internal float @f(i32 %i, ptr addrspace(1) %t) {
  %a = and i32 %i, 7
  %o = insertelement <2 x i32> zeroinitializer, i32 %a, i64 0
  %g = call { <4 x float>, i8 } @air.gather_texture_2d.v4f32(ptr addrspace(1) %t, ptr addrspace(2) @s, <2 x float> zeroinitializer, i1 true, <2 x i32> %o, i32 0, i32 0)
  %v = extractvalue { <4 x float>, i8 } %g, 0
  %x = extractelement <4 x float> %v, i64 2
  ret float %x
}
LL
check gather ok

kernel events <<'LL'
declare ptr @air.get_null_simdgroup_event()
declare void @air.wait_simdgroup_events(i32, ptr)
define internal float @f(i32 %i, ptr addrspace(1) %t) {
  %e = alloca ptr, align 8
  %n = call ptr @air.get_null_simdgroup_event()
  store ptr %n, ptr %e, align 8
  call void @air.wait_simdgroup_events(i32 1, ptr %e)
  ret float 1.0
}
LL
check events ok

[ $fail = 0 ] && echo "translator-functions-test: ok"
exit $fail
