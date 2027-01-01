#!/bin/sh
# The translator's exit code, on which the driver decides whether an app gets a pipeline (translateFunctionNow): 0 with a code object, or
# not 0 with a reason and no file. $1: the translator (make metal-helper); skipped, loudly, where it was not built.
set -u
TOOL=${1:-Build/m3/x86_64/air2amdgpu}
if ! [ -x "$TOOL" ]; then
	echo "translator-test: SKIPPED ($TOOL not found; make metal-helper, or set AIR2AMDGPU)"
	exit 0
fi
T=$(mktemp -d "${TMPDIR:-/tmp}/rdna4-translator-test.XXXXXX")
trap 'rm -rf "$T"' EXIT
unset RDNA4_ALLOW_SCRATCH
fail=0

# a kernel r[i] = f(r[i]) as Metal's compiler writes it, the function f from stdin
kernel() {   # name
	cat > "$T/$1.ll" <<'LL'
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v27-apple-macosx15.0.0"
define void @k(ptr addrspace(1) %r, i32 %i) {
  %at = zext i32 %i to i64
  %p = getelementptr inbounds float, ptr addrspace(1) %r, i64 %at
  %x = load float, ptr addrspace(1) %p, align 4
  %y = call float @f(float %x)
  store float %y, ptr addrspace(1) %p, align 4
  ret void
}
!air.kernel = !{!0}
!0 = !{ptr @k, !1, !2}
!1 = !{}
!2 = !{!3, !4}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"r"}
!4 = !{i32 1, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"i"}
LL
	cat <&3 >> "$T/$1.ll"
}
check() {   # name, ok | refused [what it has to say]
	# (killed after a minute: a translation without an end)
	{ perl -e 'alarm 60; exec @ARGV' "$TOOL" "$T/$1.ll" k "$T/$1.out" > "$T/$1.said" 2>&1; } 2> /dev/null
	code=$?
	if [ "$2" = ok ]; then
		[ $code = 0 ] && [ -s "$T/$1.out" ] && return
	else
		[ $code != 0 ] && ! [ -e "$T/$1.out" ] && grep -q "$3" "$T/$1.said" && return
	fi
	echo "translator-test: FAIL: $1: exit code $code, $([ -e "$T/$1.out" ] && echo a file || echo no file), $2 expected: $(head -c 300 "$T/$1.said")"
	fail=1
}

kernel plain 3<<'LL'
define internal float @f(float %x) {
  %y = fadd float %x, 1.0
  ret float %y
}
LL
check plain ok

# four bytes, 1 the first: LLVM 23 set the third's lowest bit too (v_or_b16 v2.h, v0.l, 1)
kernel halves 3<<'LL'
define internal float @f(float %x) {
  %i = bitcast float %x to i32
  %b = trunc i32 %i to i8
  %v = insertelement <4 x i8> <i8 1, i8 0, i8 poison, i8 1>, i8 %b, i64 2
  %n = lshr i32 %i, 30
  %e = extractelement <4 x i8> %v, i32 %n
  %o = zext i8 %e to i32
  %y = bitcast i32 %o to float
  ret float %y
}
LL
check halves ok
MC=${LLVM_MC:-/opt/homebrew/opt/llvm/bin/llvm-mc} OBJDUMP=$(dirname "${LLVM_MC:-/opt/homebrew/opt/llvm/bin/llvm-mc}")/llvm-objdump
if [ -x "$OBJDUMP" ]; then
	"$OBJDUMP" -d --mcpu=gfx1201 "$T/halves.out" 2> /dev/null | grep -q "v_or_b16.*, 1\b" && echo "translator-test: FAIL: halves: or with 1 in the upper half" && fail=1
fi

# an array read at an index known at run time, for one translator twice: lld puts LLVM's options back after the first, and the second had
# the array in threadgroup memory, which the kext refuses (it asks for a dispatch pointer)
kernel array 3<<'LL'
define internal float @f(float %x) {
  %a = alloca [5 x <4 x i16>], align 8
  %i = bitcast float %x to i32
  %n = urem i32 %i, 5
  %m = lshr i32 %i, 30
  %p = getelementptr [5 x <4 x i16>], ptr %a, i32 0, i32 %n
  %q = getelementptr [5 x <4 x i16>], ptr %a, i32 0, i32 %m, i32 1
  call void @llvm.memset.p0.i64(ptr %a, i8 1, i64 40, i1 false)
  store float %x, ptr %p, align 4
  %y = load float, ptr %q, align 2
  ret float %y
}
declare void @llvm.memset.p0.i64(ptr, i8, i64, i1)
LL
perl -e 'for (@ARGV[1, 2]) { my $r = join("\0", $ARGV[0], "k", $_, "RDNA4_ALLOW_SCRATCH=1", "RDNA4_AIR2AMDGPU_GROUPS=512") . "\0"; print pack("V", length $r), $r }' \
	"$T/array.ll" "$T/array1.out" "$T/array2.out" | perl -e 'alarm 60; exec @ARGV' "$TOOL" --pipe > "$T/array.said" 2>&1
i=0
while [ ! -s "$T/array2.out" ] && [ $((i += 1)) -lt 100 ]; do sleep 0.1; done   # (the one that serves is a child: it is not waited for)
sleep 0.2
[ -s "$T/array1.out" ] && cmp -s "$T/array1.out" "$T/array2.out" || { echo "translator-test: FAIL: array: the second translation is not the first: $(tr '\0' ' ' < "$T/array.said")"; fail=1; }

# (short) half4(1, x, 2, -1) as Metal converts it, the last one, -1: LLVM 23 had |-1| above infinity, a NaN, which gives 0
kernel negative 3<<'LL'
define internal float @f(float %x) {
  %h = fptrunc float %x to half
  %v = insertelement <4 x half> <half 1.0, half poison, half 2.0, half -1.0>, half %h, i64 1
  %p = call <4 x half> @llvm.fabs.v4f16(<4 x half> %v)
  %i = bitcast <4 x half> %p to <4 x i16>
  %nan = icmp samesign ugt <4 x i16> %i, splat (i16 31744)
  %a = call <4 x i32> @llvm.fptosi.sat.v4i32.v4f16(<4 x half> %v)
  %b = trunc <4 x i32> %a to <4 x i16>
  %s = select <4 x i1> %nan, <4 x i16> <i16 poison, i16 poison, i16 poison, i16 0>, <4 x i16> %b
  %e = extractelement <4 x i16> %s, i64 3
  %o = zext i16 %e to i32
  %y = bitcast i32 %o to float
  ret float %y
}
declare <4 x half> @llvm.fabs.v4f16(<4 x half>)
declare <4 x i32> @llvm.fptosi.sat.v4i32.v4f16(<4 x half>)
LL
check negative ok
if [ -x "$OBJDUMP" ]; then
	"$OBJDUMP" -d --mcpu=gfx1201 "$T/negative.out" 2> /dev/null | grep -q "cvt.*-1\.0" || { echo "translator-test: FAIL: negative: the -1 is gone"; fail=1; }
fi

# the dword at p + 4 * i beside bytes at p + 3 * i: LLVM 23 loaded it from (p + 3 * i) + i, whose parts the card rounds down
# on their own, to dwords or, for 16 bits, to 2 bytes
cat > "$T/bytes.ll" <<'LL'
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v27-apple-macosx15.0.0"
define void @k(ptr addrspace(1) %p, ptr addrspace(2) %n, ptr addrspace(1) %o) {
  %i = load i32, ptr addrspace(2) %n, align 4
  %at = zext i32 %i to i64
  %three = mul nuw nsw i64 %at, 3
  %q = getelementptr inbounds i8, ptr addrspace(1) %p, i64 %three
  %b = load i8, ptr addrspace(1) %q, align 1
  %four = shl nuw nsw i64 %at, 2
  %r = getelementptr inbounds i8, ptr addrspace(1) %p, i64 %four
  %d = load i32, ptr addrspace(1) %r, align 4
  %e = zext i8 %b to i32
  %s = add i32 %d, %e
  store i32 %s, ptr addrspace(1) %o, align 4
  ret void
}
!air.kernel = !{!0}
!0 = !{ptr @k, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 1, !"air.arg_type_align_size", i32 1, !"air.arg_type_name", !"uchar", !"air.arg_name", !"p"}
!4 = !{i32 1, !"air.buffer", !"air.buffer_size", i32 4, !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"n"}
!5 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"o"}
LL
sed 's/%d = load i32, ptr addrspace(1) %r, align 4/%h = load i16, ptr addrspace(1) %r, align 4/; s/%e = zext i8 %b to i32/%e = zext i8 %b to i32\
  %d = zext i16 %h to i32/' "$T/bytes.ll" > "$T/bytes16.ll"
for k in bytes bytes16; do
	check $k ok
	[ -x "$OBJDUMP" ] && "$OBJDUMP" -d --mcpu=gfx1201 "$T/$k.out" 2> /dev/null | grep -q "s_load_[bu][13][62] s[0-9]*, s\[[0-9:]*\], s[0-9]" &&
		echo "translator-test: FAIL: $k: an address in parts that are no multiple of the load's size" && fail=1
done

# a count of the group's threads beside a texture read: LLVM 23 put its s_bcnt1 between a compare and the selects that use the answer,
# and it writes SCC too (llvm-wave-reduce-scc.patch). Read from 128, where the code of a shader without scratch starts.
cat > "$T/count.ll" <<'LL'
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v26-apple-macosx14.0.0"
%T = type opaque
define <4 x i32> @k(%T addrspace(1)* %0, <4 x i32> addrspace(1)* %1, <4 x float> %2) {
  %4 = extractelement <4 x float> %2, i64 0
  %5 = call i32 @air.convert.u.i32.f.f32(float %4)
  %6 = zext i32 %5 to i64
  %7 = getelementptr inbounds <4 x i32>, <4 x i32> addrspace(1)* %1, i64 %6
  %8 = load <4 x i32>, <4 x i32> addrspace(1)* %7, align 16
  %9 = load <4 x i32>, <4 x i32> addrspace(1)* %1, align 16
  %10 = extractelement <4 x i32> %9, i64 0
  %11 = extractelement <4 x i32> %8, i64 0
  %12 = add i32 %11, %5
  %13 = trunc i32 %12 to i8
  %14 = insertelement <2 x i32> undef, i32 %10, i64 0
  br label %15
15:
  %16 = phi i8 [ %13, %3 ], [ %29, %32 ]
  %17 = phi i1 [ true, %3 ], [ false, %32 ]
  %18 = phi <4 x i32> [ %8, %3 ], [ %27, %32 ]
  br i1 %17, label %19, label %26
19:
  %20 = call i32 @air.simd_sum.u.i32(i32 1)
  %21 = icmp ugt i32 %20, 32
  %22 = select i1 %21, i32 77, i32 0
  %23 = extractelement <4 x i32> %18, i64 1
  %24 = xor i32 %22, %23
  %25 = insertelement <4 x i32> %18, i32 %24, i64 1
  br label %26
26:
  %27 = phi <4 x i32> [ %25, %19 ], [ %18, %15 ]
  %28 = mul i8 %16, 7
  %29 = add i8 %28, 3
  br i1 %17, label %32, label %30
30:
  %31 = zext i8 %29 to i32
  br label %41
32:
  %33 = zext i8 %29 to i32
  %34 = insertelement <2 x i32> %14, i32 %33, i64 1
  %35 = and <2 x i32> %34, <i32 15, i32 15>
  %36 = call { <4 x i32>, i8 } @air.read_texture_2d.u.v4i32(%T addrspace(1)* %0, <2 x i32> %35, i32 0, i32 0)
  %37 = extractvalue { <4 x i32>, i8 } %36, 0
  %38 = extractelement <4 x i32> %37, i64 0
  %39 = and i32 %38, 1
  %40 = icmp eq i32 %39, 0
  br i1 %40, label %41, label %15
41:
  %42 = phi i32 [ %31, %30 ], [ %33, %32 ]
  %43 = call fast float @air.convert.f.f32.u.i8(i8 %16)
  %44 = bitcast float %43 to i32
  %45 = xor i32 %42, %44
  %46 = extractelement <4 x i32> %27, i64 0
  %47 = extractelement <4 x i32> %27, i64 1
  %48 = xor i32 %46, %47
  %49 = extractelement <4 x i32> %27, i64 2
  %50 = extractelement <4 x i32> %27, i64 3
  %51 = add i32 %49, %50
  %52 = insertelement <4 x i32> <i32 poison, i32 poison, i32 poison, i32 0>, i32 %45, i64 0
  %53 = insertelement <4 x i32> %52, i32 %48, i64 1
  %54 = insertelement <4 x i32> %53, i32 %51, i64 2
  ret <4 x i32> %54
}
declare i32 @air.convert.u.i32.f.f32(float)
declare float @air.convert.f.f32.u.i8(i8)
declare i32 @air.simd_sum.u.i32(i32)
declare { <4 x i32>, i8 } @air.read_texture_2d.u.v4i32(%T addrspace(1)*, <2 x i32>, i32, i32)
!air.fragment = !{!9}
!9 = !{<4 x i32> (%T addrspace(1)*, <4 x i32> addrspace(1)*, <4 x float>)* @k, !10, !12}
!10 = !{!11}
!11 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"uint4"}
!12 = !{!13, !14, !15}
!13 = !{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.sample", !"air.arg_type_name", !"texture2d<uint, sample>", !"air.arg_name", !"t"}
!14 = !{i32 1, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"uint4", !"air.arg_name", !"e"}
!15 = !{i32 2, !"air.position", !"air.center", !"air.no_perspective", !"air.arg_type_name", !"float4", !"air.arg_name", !"q"}
LL
check count ok
[ -x "$MC" ] && tail -c +129 "$T/count.out" | od -An -v -tx1 | sed 's/ \([0-9a-f]\)/ 0x\1/g' | "$MC" -disassemble -triple=amdgcn -mcpu=gfx1201 2> /dev/null |
	awk '/s_bcnt1/ {lost = 1} /s_(cmp|and|or|xor|add|sub|lsh|bitcmp|not)/ {lost = 0} /s_cselect/ && lost {bad = 1} END {exit !bad}' &&
	echo "translator-test: FAIL: count: selects after another instruction wrote SCC" && fail=1

# a fragment shader that writes a texture in a branch, samples (whole quads) and writes again: the texture's descriptor comes out of the
# branch in vector registers, and LLVM 23's loop over it never ended (s_and_not1_wrexec for the live pixels alone), which hung the ring
cat > "$T/quads.ll" <<'LL'
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"
%T = type opaque
%S = type opaque
@s = internal addrspace(2) constant [2 x i64] [i64 34901797601020489, i64 0], align 8
define <4 x float> @k(<4 x float> %0, %T addrspace(1)* %1, %T addrspace(1)* %2) {
  %4 = extractelement <4 x float> %0, i64 0
  %5 = fcmp fast ogt float %4, 8.0
  %6 = shufflevector <4 x float> %0, <4 x float> poison, <2 x i32> <i32 0, i32 1>
  br i1 %5, label %7, label %9
7:
  %8 = call <2 x i32> @air.convert.u.v2i32.f.v2f32(<2 x float> %6)
  call void @air.write_texture_2d.v4f32(%T addrspace(1)* %1, <2 x i32> %8, <4 x float> <float 1.0, float 1.0, float 1.0, float 1.0>, i32 0, i32 2)
  br label %9
9:
  %10 = fmul fast <2 x float> %6, <float 0x3F847AE140000000, float 0x3F847AE140000000>
  %11 = call { <4 x float>, i8 } @air.sample_texture_2d.v4f32(%T addrspace(1)* %2, %S addrspace(2)* bitcast ([2 x i64] addrspace(2)* @s to %S addrspace(2)*), <2 x float> %10, i1 true, <2 x i32> zeroinitializer, i1 false, float 0.0, float 0.0, i32 0)
  %12 = extractvalue { <4 x float>, i8 } %11, 0
  %13 = shufflevector <4 x float> %0, <4 x float> poison, <2 x i32> <i32 1, i32 0>
  %14 = call <2 x i32> @air.convert.u.v2i32.f.v2f32(<2 x float> %13)
  call void @air.write_texture_2d.v4f32(%T addrspace(1)* %1, <2 x i32> %14, <4 x float> %12, i32 0, i32 2)
  %15 = shufflevector <4 x float> %12, <4 x float> poison, <2 x i32> <i32 0, i32 1>
  %16 = call { <4 x float>, i8 } @air.sample_texture_2d.v4f32(%T addrspace(1)* %2, %S addrspace(2)* bitcast ([2 x i64] addrspace(2)* @s to %S addrspace(2)*), <2 x float> %15, i1 true, <2 x i32> zeroinitializer, i1 false, float 0.0, float 0.0, i32 0)
  %17 = extractvalue { <4 x float>, i8 } %16, 0
  ret <4 x float> %17
}
declare <2 x i32> @air.convert.u.v2i32.f.v2f32(<2 x float>)
declare void @air.write_texture_2d.v4f32(%T addrspace(1)*, <2 x i32>, <4 x float>, i32, i32)
declare { <4 x float>, i8 } @air.sample_texture_2d.v4f32(%T addrspace(1)*, %S addrspace(2)*, <2 x float>, i1, <2 x i32>, i1, float, float, i32)
!air.fragment = !{!9}
!air.sampler_states = !{!19}
!10 = !{!11}
!11 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4"}
!12 = !{!13, !14, !15}
!13 = !{i32 0, !"air.position", !"air.center", !"air.no_perspective", !"air.arg_type_name", !"float4", !"air.arg_name", !"p"}
!14 = !{i32 1, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.write", !"air.arg_type_name", !"texture2d<float, write>", !"air.arg_name", !"w"}
!15 = !{i32 2, !"air.texture", !"air.location_index", i32 1, i32 1, !"air.sample", !"air.arg_type_name", !"texture2d<float, sample>", !"air.arg_name", !"t"}
!19 = !{!"air.sampler_state", [2 x i64] addrspace(2)* @s}
!9 = !{<4 x float> (<4 x float>, %T addrspace(1)*, %T addrspace(1)*)* @k, !10, !12}
LL
check quads ok
perl -0777 -ne 'exit(grep({ ($_ & 0xff80fe00) == 0xbe803600 } unpack("V*", $_)) ? 1 : 0)' "$T/quads.out" || { echo "translator-test: FAIL: quads: a loop that may not end"; fail=1; }

# the same shader sampling a level that all pixels share: a loop over the lanes' levels has to end for a wave with no lanes left (a branch
# whose pixels were all discarded), so not on a scalar branch (s_cbranch_scc0/1 backwards)
sed 's/i1 false, float 0.0, float 0.0, i32 0)$/i1 true, float %lod, float 0.0, i32 0)/; s/^define .*%2) {/define <4 x float> @k(<4 x float> %0, %T addrspace(1)* %1, %T addrspace(1)* %2, float addrspace(2)* %3) {\n  %lod = load float, float addrspace(2)* %3/
  s/%4 = extract/%x = extract/; s/float %4,/float %x,/; s/%5/%c5/; s/%6/%c6/g; s/^!12 = .*/!12 = !{!13, !14, !15, !16}\n!16 = !{i32 3, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"l"}/' "$T/quads.ll" > "$T/level.ll"
check level ok
perl -0777 -ne 'exit(grep({ ($_ & 0xfffe8000) == 0xbfa18000 || ($_ & 0xffff8000) == 0xbfa28000 } unpack("V*", $_)) ? 1 : 0)' "$T/level.out" || { echo "translator-test: FAIL: level: a loop that may not end"; fail=1; }

# f(x) = -f(-x) below 0: once
kernel odd 3<<'LL'
define internal float @f(float %x) {
  %below = fcmp olt float %x, 0.0
  br i1 %below, label %minus, label %plus
minus:
  %n = fneg float %x
  %m = call float @f(float %n)
  %o = fneg float %m
  ret float %o
plus:
  %s = fmul float %x, %x
  ret float %s
}
LL
check odd ok

# f(x) = f(x / 2) above 1: as often as the value says
kernel halving 3<<'LL'
define internal float @f(float %x) {
  %above = fcmp ogt float %x, 1.0
  br i1 %above, label %again, label %done
again:
  %h = fmul float %x, 0.5
  %y = call float @f(float %h)
  %z = fdiv float 3.0, %y
  ret float %z
done:
  ret float %x
}
LL
check halving refused "bytes of scratch memory"   # (its stack: the native driver has room for one)
RDNA4_ALLOW_SCRATCH=1 check halving ok

# a call of itself that a constant integer ends: 5 * 4 * 3 * 2 * x
kernel factorial 3<<'LL'
define internal float @g(i32 %n, float %x) {
  %end = icmp sle i32 %n, 1
  br i1 %end, label %done, label %more
more:
  %m = add i32 %n, -1
  %r = call float @g(i32 %m, float %x)
  %k = sitofp i32 %n to float
  %p = fmul float %r, %k
  ret float %p
done:
  ret float %x
}
define internal float @f(float %x) {
  %y = call float @g(i32 5, float %x)
  ret float %y
}
LL
check factorial ok

# an operation the backend cannot make: it ends the process
kernel backend 3<<'LL'
declare ptr @llvm.stacksave.p0()
define internal float @f(float %x) {
  %s = call ptr @llvm.stacksave.p0()
  %n = ptrtoint ptr %s to i32
  %y = uitofp i32 %n to float
  ret float %y
}
LL
check backend refused "LLVM"

# A fragment function that samples at an explicit LOD: of a texture bound to it through the driver's level table, which the object asks for
# (its header's last word, bit 16), of one read from an argument buffer by the hardware (there is no such table around its descriptor).
lod() {   # name, the function's texture parameter, its metadata, what it loads
	cat > "$T/$1.ll" <<LL
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v27-apple-macosx15.0.0"
declare { <4 x float>, i8 } @air.sample_texture_2d.v4f32(ptr addrspace(1), ptr addrspace(2), <2 x float>, i1, <2 x i32>, i1, float, float, i32)
define <4 x float> @k($2, ptr addrspace(2) %s, ptr addrspace(2) %l) {
  %lod = load float, ptr addrspace(2) %l, align 4
  $4
  %r = call { <4 x float>, i8 } @air.sample_texture_2d.v4f32(ptr addrspace(1) %t, ptr addrspace(2) %s, <2 x float> <float 0.5, float 0.5>, i1 true, <2 x i32> zeroinitializer, i1 true, float %lod, float 0.0, i32 0)
  %c = extractvalue { <4 x float>, i8 } %r, 0
  ret <4 x float> %c
}
!air.fragment = !{!0}
!0 = !{ptr @k, !1, !3}
!1 = !{!2}
!2 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4"}
!3 = !{!4, !5, !6}
!4 = !{i32 0, $3}
!5 = !{i32 1, !"air.sampler", !"air.location_index", i32 0, i32 1, !"air.arg_type_name", !"sampler", !"air.arg_name", !"s"}
!6 = !{i32 2, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"l"}
LL
	check "$1" ok
	levels=$(($(od -An -tu4 -j28 -N4 "$T/$1.out" 2> /dev/null || echo 0) >> 16 & 1))
	[ "$levels" = "$5" ] || { echo "translator-test: FAIL: $1: level table $levels, $5 expected"; fail=1; }
}
lod bound "ptr addrspace(1) %t" '!"air.texture", !"air.location_index", i32 0, i32 1, !"air.sample", !"air.arg_type_name", !"texture2d<float, sample>", !"air.arg_name", !"t"' "" 1
lod argument "ptr addrspace(2) %a" '!"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"A", !"air.arg_name", !"a"' \
	'%t = load ptr addrspace(1), ptr addrspace(2) %a, align 8' 0

# A fragment function without a colour that writes through a pointer it reads from an argument buffer: known to write memory (the header's last
# word, bit 17), and not as one that never does (the record "PSFL", bit 1), or the card leaves its pixels out. The same without the store: neither.
writes() {   # name, the store, bit 17, bit 1 of PSFL
	cat > "$T/$1.ll" <<LL
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v27-apple-macosx15.0.0"
define void @k(ptr addrspace(2) %a) {
  %p = load ptr addrspace(1), ptr addrspace(2) %a, align 8
  $2
  ret void
}
!air.fragment = !{!0}
!0 = !{ptr @k, !1, !2}
!1 = !{}
!2 = !{!3}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"A", !"air.arg_name", !"a"}
LL
	check "$1" ok
	said=$(perl -e 'undef $/; $_ = <>; my $h = unpack("V", substr($_, 28, 4)); my $at = index($_, "PSFL");
		print $h >> 17 & 1, " ", $at < 0 ? "none" : unpack("V", substr($_, $at + 4, 4)) >> 1 & 1' "$T/$1.out" 2> /dev/null)
	[ "$said" = "$3 $4" ] || { echo "translator-test: FAIL: $1: writes, keeps: $said, $3 $4 expected"; fail=1; }
}
writes stores "store i32 7, ptr addrspace(1) %p, align 4" 1 0
writes silent "" 0 1

# A fragment function with a [[sample_id]] it does not use translates, and runs once a sample (the record "PSFL", bit 2); without one: once a pixel
samples() {   # name, the argument, its metadata, its node, bit 2 of PSFL
	cat > "$T/$1.ll" <<LL
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v27-apple-macosx15.0.0"
define <4 x float> @k($2) {
  ret <4 x float> <float 1.0, float 0.0, float 0.0, float 1.0>
}
!air.fragment = !{!0}
!0 = !{ptr @k, !1, !3}
!1 = !{!2}
!2 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4"}
!3 = !{$4}
$3
LL
	RDNA4_DRAW_SCRATCH=1 check "$1" ok
	said=$(perl -e 'undef $/; $_ = <>; my $at = index($_, "PSFL"); print $at < 0 ? "none" : unpack("V", substr($_, $at + 4, 4)) >> 2 & 1' "$T/$1.out" 2> /dev/null)
	[ "$said" = "$5" ] || { echo "translator-test: FAIL: $1: once a sample: $said, $5 expected"; fail=1; }
}
samples idUnused "i32 %s" '!4 = !{i32 0, !"air.sample_id", !"air.arg_type_name", !"uint", !"air.arg_name", !"s", !"air.arg_unused"}' '!4' 1
samples noId "" "" "" 0

printf 'no bitcode' > "$T/garbage.ll"
check garbage refused .

# one of Apple's own backend intrinsics (MPS's Winograd convolutions): nothing defines it, and a call of it would jump to address 0
kernel undefined 3<<'LL'
declare float @llvm.agx2.nothing.f32(float)
define internal float @f(float %x) {
  %y = call float @llvm.agx2.nothing.f32(float %x)
  ret float %y
}
LL
check undefined refused "llvm.agx2.nothing.f32 is not supported yet"

# another, which only pauses (MPS's running sums)
kernel yield 3<<'LL'
declare void @llvm.agx3.yield(i16)
define internal float @f(float %x) {
  call void @llvm.agx3.yield(i16 3)
  ret float %x
}
LL
check yield ok
grep -q agx3 "$T/yield.out" && echo "translator-test: FAIL: yield: still a call" && fail=1

# two ray queries one after the other have their way on the card's stack; while one is between the other's steps, neither has
query='%struct.q = type opaque
declare ptr @air.allocate_intersection_query.triangle_data()
declare void @air.deallocate_intersection_query.triangle_data(ptr)
declare void @air.reset_intersection_query.triangle_data(ptr, <3 x float>, <3 x float>, float, float, ptr addrspace(1), i32, i32, i32, i32, i32, i32, i32, i32, i32, i1)
declare i1 @air.next_intersection_query.triangle_data(ptr)
declare float @air.get_committed_distance_intersection_query.triangle_data(ptr)
define internal float @f(float %x) {
  %i = bitcast float %x to i32
  %l = zext i32 %i to i64
  %s = inttoptr i64 %l to ptr addrspace(1)
  %v = insertelement <3 x float> zeroinitializer, float %x, i64 0'
made() { echo "  %$1 = call ptr @air.allocate_intersection_query.triangle_data()
  call void @air.reset_intersection_query.triangle_data(ptr %$1, <3 x float> %v, <3 x float> %v, float 0.0, float 1.0, ptr addrspace(1) %s, i32 0, i32 0, i32 0, i32 0, i32 0, i32 3, i32 -1, i32 -1, i32 0, i1 false)"; }
walked() { echo "  %n$1 = call i1 @air.next_intersection_query.triangle_data(ptr %$1)
  %d$1 = call float @air.get_committed_distance_intersection_query.triangle_data(ptr %$1)
  call void @air.deallocate_intersection_query.triangle_data(ptr %$1)"; }
sum='  %y = fadd float %da, %db
  ret float %y
}'
{ echo "$query"; made a; walked a; made b; walked b; echo "$sum"; } | kernel apart 3<&0
{ echo "$query"; made a; made b; walked a; walked b; echo "$sum"; } | kernel together 3<&0
export RDNA4_AIR2AMDGPU_RAYSTACK=1
check apart ok
check together ok
unset RDNA4_AIR2AMDGPU_RAYSTACK
if [ -x "$OBJDUMP" ]; then
	"$OBJDUMP" -d --mcpu=gfx1201 "$T/apart.out" 2> /dev/null | grep -q ds_bvh_stack || { echo "translator-test: FAIL: apart: not on the card's stack"; fail=1; }
	"$OBJDUMP" -d --mcpu=gfx1201 "$T/together.out" 2> /dev/null | grep -q ds_bvh_stack && echo "translator-test: FAIL: together: both on one stack" && fail=1
fi

[ $fail = 0 ] && echo "translator-test: ok"
exit $fail
