// air2amdgpu: one compute kernel of Apple AIR (the LLVM bitcode Metal compiles to, as metallibs carry it) as an AMDGPU code object for gfx1201
// (M3 of docs/metal-phase-plan.md, track b: AIR -> LLVM AMDGPU). Upstream LLVM reads AIR as it is (air64_v28, Metal 4, tested with LLVM 23):
// buffers are `ptr addrspace(1)` as on AMDGPU, and what makes a function a kernel is only metadata (!air.kernel, one record per argument).
//
//   air2amdgpu <kernel.air, .bc or .metallib> <kernel name> <out.hsaco>
//       prints `<name> <buffers> <write mask>` (bit i: buffer index i is written), for src/gpubundle/helpers/air2amdgpu/build.sh's table
//   air2amdgpu --serve
//       the run-time translator: as root, a user client of the kext (src/kext/include/rdna4mtlc.h) that translates each function the fake paravirtual
//       GPU's host asks for (the guest's metallib) and hands the code object back
//
// The code object holds an amdgpu_kernel of the same name whose kernargs are (the ABI the host fills, src/kext/pvgpu/pvgpu.cpp):
//   +0           a 64-bit buffer address per Metal buffer index, 0 .. the highest index the kernel uses
//   +8 * N       u32 threads per threadgroup x, y, z
//   +8 * N + 12  u32 threads in the grid x, y, z (threads past it do nothing: dispatchThreads need not fill whole groups)
//   +8 * N + 24  u64 the address of the kernel's texture and sampler table (T# n at RDNA4_MTLC_TABLE_TEXTURES + 32 n, S# n at
//                RDNA4_MTLC_TABLE_SAMPLERS + 16 n, src/kext/include/rdna4mtlc.h); always there, 0 without textures
// and for a kernel with a [[stage_in]], [[grid_size]] or [[grid_origin]] (the native driver only, told by the
// words RDNA4_MTLC_STAGE_IN after the code object):
//   +8 * N + 32  u32 the stage-in region's origin x, y, z; u32 its size x, y, z
//   +8 * N + 56  u64 the index buffer's address, u32 1 for 32-bit indices, u32 how many there are
//   +8 * N + 72  for each attribute 0 .. the highest it uses: u64 the address of its element 0 (0: none), u32 stride, u32 how many elements
//                the buffer holds (~0: not checked), u32 format and step function as RDNA4_MTLC_TABLE_ATTRIBUTES has them (MTLStepFunction, 4 bits), u32 step rate
// The descriptor's formats, strides and steps are thereby data, not code: one translation serves every pipeline of the function.
// It computes the AIR function's position arguments from the work-group and work-item ids and calls the AIR function, inlined.
// Supported so far: device and constant buffers, the arguments thread_position_in_grid, thread_position_in_threadgroup,
// threadgroup_position_in_grid, threads_per_threadgroup, threads_per_grid and threadgroups_per_grid (uint, uint2 or uint3; ushort too), thread_index_in_threadgroup and the
// SIMD-group indices (a SIMD group is a wave of 32), a [[stage_in]] with its grid_size and grid_origin, SIMD-group functions (simdOp() below), threadgroup memory (declared, or buffer
// arguments: LDS of the kernel's own) and barriers, local
// arrays (as long as LLVM keeps them out of scratch memory: a kernel that needs it is refused), device and threadgroup atomic
// read-modify-writes, textures and samplers (2D: read, write, sample at level 0), and the math and integer functions of legalize() below.
// Anything else is reported and refused.
#include "lld/Common/Driver.h"
#include "llvm/ADT/EquivalenceClasses.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/Analysis/CFG.h"
#include "llvm/Analysis/ConstantFolding.h"
#include "llvm/Analysis/ScalarEvolution.h"
#include "llvm/Analysis/ScalarEvolutionExpressions.h"
#include "llvm/Analysis/UniformityAnalysis.h"
#include "llvm/Analysis/Utils/Local.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/BinaryFormat/MsgPackDocument.h"
#include "llvm/Bitcode/BitcodeReader.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/CodeGen/Passes.h"
#include "llvm/CodeGen/TargetInstrInfo.h"
#include "llvm/CodeGen/TargetPassConfig.h"
#include "llvm/CodeGen/TargetSubtargetInfo.h"
#include "llvm/Analysis/VectorUtils.h"
#include "llvm/IR/CFG.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/PatternMatch.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/ReplaceConstant.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/IR/DiagnosticHandler.h"
#include "llvm/IR/DiagnosticInfo.h"
#include "llvm/IR/DiagnosticPrinter.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/IntrinsicsAMDGPU.h"
#include "llvm/IR/LegacyPassManager.h"
#include "llvm/IR/MemoryModelRelaxationAnnotations.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Verifier.h"
#include "llvm/IRReader/IRReader.h"
#include "llvm/Linker/Linker.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Object/ELFObjectFile.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Transforms/Utils/LoopUtils.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Support/xxhash.h"
#include "llvm/Target/RegisterTargetPassConfigCallback.h"
#include "llvm/Target/TargetMachine.h"
#include "llvm/TargetParser/Triple.h"
#include "llvm/Transforms/InstCombine/InstCombine.h"
#include "llvm/Transforms/Scalar/EarlyCSE.h"
#include "llvm/Transforms/Scalar/InferAddressSpaces.h"
#include "llvm/Transforms/Scalar/LoopUnrollPass.h"
#include "llvm/Transforms/Scalar/SROA.h"
#include "llvm/Transforms/Utils/BasicBlockUtils.h"
#include "llvm/Transforms/Utils/Cloning.h"
#include "llvm/Transforms/Utils/Local.h"
#include <CoreFoundation/CoreFoundation.h>
#include <IOKit/IOKitLib.h>
#include "gemmlib.h"   // kGemmlib: gemmlib.c, the same way
#include "rtlib.h"   // kRtlib: rtlib.c as gfx1201 bitcode (build.sh)
#include "rtquery.h"
#include <array>
#include <grp.h>
#include <map>
#include <set>
#include <string>
#include <poll.h>
#include <unistd.h>
#include <vector>

#include "rdna4mtlc.h"

LLD_HAS_DRIVER(elf)

using namespace llvm;
using namespace llvm::PatternMatch;

static int fail(const std::string &why) {
	errs() << "air2amdgpu: " << why << "\n";
	return 1;
}

static uint64_t le(StringRef s, size_t at, size_t bytes) {
	uint64_t v = 0;
	for (size_t i = 0; i < bytes && at + i < s.size(); i++)
		v |= uint64_t(uint8_t(s[at + i])) << (8 * i);
	return v;
}

// The named function's bitcode in a metallib (layout measured, docs/m1-stream.md s.5b): header u64 function list offset at 0x18 and bitcode
// section offset at 0x48; the list is u32 count, then per function u32 bytes (counting itself) and tags {char[4], u16 length, data} to ENDT,
// among them NAME (the name, NUL-terminated), OFFT (u64 offsets: public metadata, private metadata, bitcode in its section) and MDSZ (u64
// bitcode bytes). Empty if it is not there or does not fit the file. An empty name asks for the library's only function (the host sends
// one for names longer than its request holds: CoreImage's stitched kernels have names of hundreds of characters); `found` its name.
static StringRef functionBitcode(StringRef lib, StringRef name, std::string &found) {
	const uint64_t list = le(lib, 0x18, 8), section = le(lib, 0x48, 8);
	uint64_t at = list + 4;
	for (uint64_t f = 0, n = le(lib, list, 4); f < n && at + 4 <= lib.size(); f++) {
		const uint64_t end = at + le(lib, at, 4);
		std::string fname;
		uint64_t offset = ~0ull, bytes = 0;
		for (uint64_t t = at + 4; t + 6 <= end && t + 6 <= lib.size() && lib.substr(t, 4) != "ENDT"; t += 6 + le(lib, t + 4, 2)) {
			const StringRef tag = lib.substr(t, 4), data = lib.substr(t + 6, le(lib, t + 4, 2));
			if (tag == "NAME")
				fname = data.split('\0').first.str();
			else if (tag == "OFFT" && data.size() == 24)
				offset = le(data, 16, 8);
			else if (tag == "MDSZ" && data.size() == 8)
				bytes = le(data, 0, 8);
		}
		const bool match = name.empty() ? n == 1 : fname == name;

		if (match && offset != ~0ull && section + offset >= section && section + offset + bytes <= lib.size()) {
			found = fname;

			return lib.substr(section + offset, bytes);
		}
		if (end <= at)
			break;
		at = end;
	}
	return {};
}

static std::string mdString(const MDNode *n, unsigned i) {
	auto *s = i < n->getNumOperands() ? dyn_cast<MDString>(n->getOperand(i)) : nullptr;
	return s ? s->getString().str() : "";
}

static int64_t mdInt(const MDNode *n, unsigned i) {
	auto *c = i < n->getNumOperands() ? mdconst::dyn_extract<ConstantInt>(n->getOperand(i)) : nullptr;
	return c ? c->getSExtValue() : -1;
}

// A buffer's struct as the AIR describes it (air.struct_type_info: offset, size, array count, type name, member name per member, a nested
// struct's own node before its member): "{member|member}", a member "offset,size,count,type,name[,{nested}]" (argumentText)
static std::string structText(const MDNode *n, int depth = 0) {
	std::string s = "{";
	for (unsigned k = 0; n && depth < 8 && k < n->getNumOperands();) {
		const MDNode *nested = nullptr;
		if (mdString(n, k) == "air.struct_type_info") {
			nested = k + 1 < n->getNumOperands() ? dyn_cast<MDNode>(n->getOperand(k + 1)) : nullptr;
			k += 2;
		}
		if (k + 5 > n->getNumOperands() || mdInt(n, k) < 0 || mdString(n, k + 4).empty())
			break;
		if (s.size() > 1)
			s += "|";
		s += std::to_string(mdInt(n, k)) + "," + std::to_string(mdInt(n, k + 1)) + "," + std::to_string(mdInt(n, k + 2)) + "," +
		     mdString(n, k + 3) + "," + mdString(n, k + 4);
		if (nested)
			s += "," + structText(nested, depth + 1);
		k += 5;
	}
	return s + "}";
}

// The function's buffers, textures and samplers as Metal's reflection lists them (the native device's MTLRenderPipelineReflection: a game
// binds what its pipelines' reflection lists, and nothing without it: every draw black, 2026-12-04). A line each, tab-separated:
//   B active location size align name type struct      T active location type access name      S active location name
static std::string argumentText(const MDNode *inputs) {
	std::string out;
	for (const MDOperand &op : inputs->operands()) {
		const auto *a = dyn_cast<MDNode>(op);
		if (!a)
			continue;
		const std::string kind = mdString(a, 1);
		if (kind != "air.buffer" && kind != "air.texture" && kind != "air.sampler")
			continue;
		bool unused = false;
		int64_t location = -1, size = 0, align = 0;
		std::string name, type, access = "sample";
		const MDNode *members = nullptr;
		for (unsigned k = 2; k < a->getNumOperands(); k++) {
			const std::string key = mdString(a, k);
			unused |= key == "air.arg_unused";
			if (key == "air.location_index")
				location = mdInt(a, k + 1);
			else if (key == "air.arg_type_size")
				size = mdInt(a, k + 1);
			else if (key == "air.buffer_size" && !size)
				size = mdInt(a, k + 1);
			else if (key == "air.arg_type_align_size")
				align = mdInt(a, k + 1);
			else if (key == "air.arg_name")
				name = mdString(a, k + 1);
			else if (key == "air.arg_type_name")
				type = mdString(a, k + 1);
			else if (key == "air.struct_type_info")
				members = k + 1 < a->getNumOperands() ? dyn_cast<MDNode>(a->getOperand(k + 1)) : nullptr;
			else if (key == "air.read" || key == "air.write" || key == "air.read_write" || key == "air.sample")
				access = key.substr(4);
		}
		if (location < 0 || name.empty())
			continue;
		const std::string active = unused ? "0" : "1";
		if (kind == "air.buffer")
			out += "B\t" + active + "\t" + std::to_string(location) + "\t" + std::to_string(size) + "\t" + std::to_string(align) + "\t" + name + "\t" +
			       type + "\t" + (members ? structText(members) : "") + "\n";
		else if (kind == "air.texture")
			out += "T\t" + active + "\t" + std::to_string(location) + "\t" + type + "\t" + access + "\t" + name + "\n";
		else
			out += "S\t" + active + "\t" + std::to_string(location) + "\t" + name + "\n";
	}
	return out;
}

// One of the position arguments as the AIR function wants it (uint or ushort, scalar or up to three), from three i32 components.
static Value *asType(IRBuilder<> &b, Type *t, Value *const xyz[3]) {
	auto *v = dyn_cast<FixedVectorType>(t);
	Type *e = v ? v->getElementType() : t;
	if (!(e->isIntegerTy(32) || e->isIntegerTy(16)) || (v && v->getNumElements() > 3))
		return nullptr;
	if (!v)
		return b.CreateZExtOrTrunc(xyz[0], e);
	Value *r = PoisonValue::get(t);
	for (unsigned k = 0; k < v->getNumElements(); k++)
		r = b.CreateInsertElement(r, b.CreateZExtOrTrunc(xyz[k], e), k);
	return r;
}

// sin or cos of q quarter turns and r, |r| up to pi/4 (within 2 ulp)
static Value *quarterWave(IRBuilder<> &b, bool sine, Value *q, Value *r) {
	Type *ft = r->getType(), *it = q->getType();
	auto k = [&](double v) { return ConstantFP::get(ft, v); };
	auto fma = [&](Value *x, Value *y, Value *z) -> Value * { return b.CreateIntrinsic(Intrinsic::fma, {ft}, {x, y, z}); };
	Value *z = b.CreateFMul(r, r);
	Value *s = fma(b.CreateFMul(r, z), fma(z, fma(z, k(-1.9515295891e-4), k(8.3321608736e-3)), k(-1.6666654611e-1)), r);
	Value *c = fma(b.CreateFMul(z, z), fma(z, fma(z, k(2.443315711809948e-5), k(-1.388731625493765e-3)), k(4.166664568298827e-2)), fma(z, k(-0.5), k(1)));
	if (!sine)
		q = b.CreateAdd(q, ConstantInt::get(it, 1));
	auto bit = [&](unsigned v) { return b.CreateICmpNE(b.CreateAnd(q, ConstantInt::get(it, v)), Constant::getNullValue(it)); };
	Value *v = b.CreateSelect(bit(1), c, s);
	return b.CreateSelect(bit(2), b.CreateFNeg(v), v);
}

// The quarter turns in a large x (from 1e5) and what is left of it, by as many digits of 2/pi as that takes: x is m 2^s with m of 24 bits;
// the digits of 2/pi that make multiples of four quarters are left out, and of the next 96 the product with m gives the turns' fraction.
static std::pair<Value *, Value *> quartersOf(IRBuilder<> &b, Value *x) {
	Type *ft = x->getType(), *it = ft->getWithNewType(b.getInt32Ty()), *lt = ft->getWithNewType(b.getInt64Ty());
	auto n = [&](uint32_t v) { return ConstantInt::get(it, v); };
	auto wide = [&](Value *v) { return b.CreateZExt(v, lt); };
	static const uint32_t digits[] = {0, 0xa2f9836e, 0x4e441529, 0xfc2757d1, 0xf534ddc0, 0xdb629599, 0x3c439041, 0xfe5163ab};
	Value *bits = b.CreateBitCast(x, it), *m = b.CreateOr(b.CreateAnd(bits, n(0x7fffff)), n(0x800000));
	Value *from = b.CreateSub(b.CreateAnd(b.CreateLShr(bits, n(23)), n(255)), n(120)), *word = b.CreateLShr(from, n(5)), *shift = b.CreateAnd(from, n(31));
	Value *w[4], *a[3];
	for (unsigned k = 0; k < 4; k++) {
		w[k] = n(digits[k]);
		for (unsigned i = 1; i < 5; i++)
			w[k] = b.CreateSelect(b.CreateICmpEQ(word, n(i)), n(digits[k + i]), w[k]);
	}
	for (unsigned k = 0; k < 3; k++)
		a[k] = b.CreateIntrinsic(Intrinsic::fshl, {it}, {w[k], w[k + 1], shift});
	Value *turn = b.CreateAdd(b.CreateAdd(b.CreateShl(wide(b.CreateMul(m, a[0])), ConstantInt::get(lt, 32)), b.CreateMul(wide(m), wide(a[1]))),
	                          b.CreateLShr(b.CreateMul(wide(m), wide(a[2])), ConstantInt::get(lt, 32)));   // x / 2 pi, its fraction in 64 bits
	Value *q = b.CreateTrunc(b.CreateLShr(b.CreateAdd(turn, ConstantInt::get(lt, 1ull << 61)), ConstantInt::get(lt, 62)), it);
	Value *r = b.CreateFMul(b.CreateSIToFP(b.CreateShl(turn, ConstantInt::get(lt, 2)), ft), ConstantFP::get(ft, 0x1.921fb54442d18p-64));
	Value *negative = b.CreateICmpSLT(bits, n(0));
	r = b.CreateSelect(b.CreateFCmpOEQ(b.CreateUnaryIntrinsic(Intrinsic::fabs, x), ConstantFP::getInfinity(ft)), ConstantFP::getNaN(ft), r);
	return {b.CreateSelect(negative, b.CreateNeg(q), q), b.CreateSelect(negative, b.CreateFNeg(r), r)};
}

// sin(x) or cos(x). Fast math's of a float is the hardware's own, which works in turns: exact enough up to pi (Metal asks no more), less so
// the larger x is. A half's is that of x brought within pi first, as a float: the 16-bit instruction knows 256 turns, coarsely. The precise
// one: x less the nearest multiple of pi/2, taken in three parts (past 1e5: quartersOf), then a polynomial for that quarter.
static Value *trig(IRBuilder<> &b, bool sine, Value *x, bool precise) {
	Type *t = x->getType(), *ft = t->getWithNewType(b.getFloatTy()), *it = t->getWithNewType(b.getInt32Ty());
	const Intrinsic::ID id = sine ? Intrinsic::sin : Intrinsic::cos;
	const bool half = t->getScalarType()->isHalfTy();
	if (!half && !precise)
		return b.CreateIntrinsic(id, {t}, {x});
	auto k = [&](double v) { return ConstantFP::get(ft, v); };
	auto fma = [&](Value *x, Value *y, Value *z) -> Value * { return b.CreateIntrinsic(Intrinsic::fma, {ft}, {x, y, z}); };
	auto nearest = [&](Value *v) -> Value * { return b.CreateIntrinsic(Intrinsic::rint, {ft}, {v}); };
	if (half) {
		Value *wide = b.CreateFPExt(x, ft), *turns = b.CreateFNeg(nearest(b.CreateFMul(wide, k(0.15915494309189535))));
		return b.CreateFPTrunc(b.CreateIntrinsic(id, {ft}, {fma(turns, k(-0x1.777a5cp-23), fma(turns, k(0x1.921fb6p+2), wide))}), t);
	}
	Value *quarters = nearest(b.CreateFMul(x, k(0.6366197723675814))), *n = b.CreateFNeg(quarters);
	Value *r = fma(n, k(-0x1.ee59dap-50), fma(n, k(-0x1.777a5cp-25), fma(n, k(0x1.921fb6p+0), x)));
	Value *q = b.CreateIntrinsic(Intrinsic::fptosi_sat, {it, ft}, {quarters});
	Value *large = b.CreateFCmpOGE(b.CreateUnaryIntrinsic(Intrinsic::fabs, x), k(1e5));
	Instruction *at = &*b.GetInsertPoint(), *then = SplitBlockAndInsertIfThen(t->isVectorTy() ? b.CreateOrReduce(large) : large, at, false);
	BasicBlock *before = then->getParent()->getSinglePredecessor();
	IRBuilder<> l(then);
	auto [lq, lr] = quartersOf(l, x);
	lq = l.CreateSelect(large, lq, q), lr = l.CreateSelect(large, lr, r);
	b.SetInsertPoint(at->getParent(), at->getParent()->begin());
	auto either = [&](Value *v, Value *w) {
		PHINode *phi = b.CreatePHI(v->getType(), 2);
		phi->addIncoming(v, before), phi->addIncoming(w, then->getParent());
		return phi;
	};
	q = either(q, lq), r = either(r, lr);
	b.SetInsertPoint(at);
	return quarterWave(b, sine, q, r);
}

// 2^(whole + rest), the rest up to about 1/2: no digit of it lost to the whole number before it
static Value *exp2Of(IRBuilder<> &b, Value *whole, Value *rest) {
	Type *ft = whole->getType(), *it = ft->getWithNewType(b.getInt32Ty());
	return b.CreateIntrinsic(Intrinsic::ldexp, {ft, it}, {b.CreateUnaryIntrinsic(Intrinsic::exp2, rest), b.CreateIntrinsic(Intrinsic::fptosi_sat, {it, ft}, {whole})});
}

// ax^y, ax not negative, within 3 ulp: y times a logarithm of twice a float's digits (2^128 has 7 bits of its exponent before the point).
// log2(m 2^e) = e + 2/ln 2 (s + s^3/3 + s^5/5 ...), s = (m - 1)/(m + 1), m from sqrt(1/2) to sqrt(2).
static Value *precisePower(IRBuilder<> &b, Value *ax, Value *y) {
	Type *ft = ax->getType(), *it = ft->getWithNewType(b.getInt32Ty());
	auto k = [&](double v) -> Value * { return ConstantFP::get(ft, v); };
	auto fma = [&](Value *x, Value *y, Value *z) -> Value * { return b.CreateIntrinsic(Intrinsic::fma, {ft}, {x, y, z}); };
	auto less = [&](Value *v) { return b.CreateFNeg(v); };
	Value *both = b.CreateIntrinsic(Intrinsic::frexp, {ft, it}, {ax}), *m = b.CreateExtractValue(both, 0), *e = b.CreateSIToFP(b.CreateExtractValue(both, 1), ft);
	Value *low = b.CreateFCmpOLT(m, k(M_SQRT1_2));
	m = b.CreateSelect(low, b.CreateFMul(m, k(2)), m), e = b.CreateSelect(low, b.CreateFSub(e, k(1)), e);
	Value *n = b.CreateFSub(m, k(1)), *d = b.CreateFAdd(m, k(1)), *dl = b.CreateFSub(m, b.CreateFSub(d, k(1)));
	Value *over = b.CreateFDiv(k(1), d), *s = b.CreateFMul(n, over), *sl = b.CreateFMul(fma(less(s), dl, fma(less(s), d, n)), over);
	Value *z = b.CreateFMul(s, s), *p = k(1.0 / 11);
	for (double a : {1.0 / 9, 1.0 / 7, 1.0 / 5, 1.0 / 3})
		p = fma(p, z, k(a));
	Value *ch = k(0x1.715476p+1), *t = b.CreateFMul(ch, s);   // 2/ln 2 and the rest of it
	Value *tl = b.CreateFAdd(fma(ch, s, less(t)), fma(ch, fma(s, b.CreateFMul(z, p), sl), b.CreateFMul(s, k(0x1.4ae0cp-25))));
	Value *lh = b.CreateFAdd(e, t), *ll = b.CreateFAdd(b.CreateFSub(t, b.CreateFSub(lh, e)), tl);
	Value *v = b.CreateFMul(y, lh), *whole = b.CreateUnaryIntrinsic(Intrinsic::rint, v);
	Value *rest = b.CreateFAdd(b.CreateFSub(v, whole), fma(y, ll, fma(y, lh, less(v))));
	Value *fine = b.CreateAnd(b.CreateFCmpOLT(b.CreateUnaryIntrinsic(Intrinsic::fabs, v), k(300)),
	                          b.CreateAnd(b.CreateFCmpOGT(ax, k(0)), b.CreateFCmpOLT(ax, ConstantFP::getInfinity(ft))));
	return b.CreateSelect(fine, exp2Of(b, whole, rest), b.CreateUnaryIntrinsic(Intrinsic::exp2, b.CreateFMul(y, b.CreateUnaryIntrinsic(Intrinsic::log2, ax))));
}

// asin(x), or acos(x): up to 1/2 a polynomial, above it by asin(x) = pi/2 - 2 asin(sqrt((1 - x) / 2)) (within 3 ulp). Outside [-1, 1] a NaN,
// but fast math's as at the end, which a value a rounding error too large then is.
static Value *arcSine(IRBuilder<> &b, bool sine, Value *x, bool precise) {
	Type *t = x->getType();
	auto k = [&](double v) { return ConstantFP::get(t, v); };
	Value *ax = b.CreateUnaryIntrinsic(Intrinsic::fabs, x);
	if (!precise)
		ax = b.CreateBinaryIntrinsic(Intrinsic::minnum, ax, k(1));
	Value *steep = b.CreateFCmpOGT(ax, k(0.5)), *rest = b.CreateFMul(b.CreateFSub(k(1), ax), k(0.5));
	Value *z = b.CreateSelect(steep, rest, b.CreateFMul(ax, ax)), *u = b.CreateSelect(steep, b.CreateUnaryIntrinsic(Intrinsic::sqrt, rest), ax);
	Value *p = k(4.2163199048e-2);
	for (double a : {2.4181311049e-2, 4.5470025998e-2, 7.4953002686e-2, 1.6666752422e-1})
		p = b.CreateFAdd(b.CreateFMul(p, z), k(a));
	Value *small = b.CreateFAdd(u, b.CreateFMul(b.CreateFMul(u, z), p)), *twice = b.CreateFMul(small, k(2));   // asin(u)
	auto signOfX = [&](Value *v) { return b.CreateBinaryIntrinsic(Intrinsic::copysign, v, x); };
	if (sine)
		return signOfX(b.CreateSelect(steep, b.CreateFSub(k(M_PI / 2), twice), small));
	Value *behind = b.CreateSelect(b.CreateFCmpOLT(x, k(0)), b.CreateFSub(k(M_PI), twice), twice);
	return b.CreateSelect(steep, behind, b.CreateFSub(k(M_PI / 2), signOfX(small)));
}

// The AIR math functions the AMD backend has neither an instruction nor an expansion for, built from the ones it has; computed in float (a
// half is widened). A series near zero, where the closed form cancels; a few ulp, as fast math. (MPS's AMD convolution with a tanh after
// it: Geekbench 7.) nullptr, nothing made, for any other function.
static Value *derivedMath(IRBuilder<> &b, StringRef op, CallInst *c, bool precise) {
	static const StringRef known[] = {"exp10", "log10", "tan", "sinpi", "cospi", "sinh", "cosh", "tanh", "asinh", "acosh", "atanh", "tanpi"};
	if (!is_contained(known, op) || c->arg_size() != 1 || !c->getType()->isFPOrFPVectorTy() || c->getArgOperand(0)->getType() != c->getType())
		return nullptr;
	Type *t = c->getType(), *ft = b.getFloatTy();
	if (auto *v = dyn_cast<FixedVectorType>(t))
		ft = FixedVectorType::get(ft, v->getNumElements());
	Value *x = t == ft ? c->getArgOperand(0) : b.CreateFPExt(c->getArgOperand(0), ft);
	auto k = [&](double v) -> Value * { return ConstantFP::get(ft, v); };
	auto of = [&](Intrinsic::ID id, Value *v) -> Value * { return b.CreateIntrinsic(id, {ft}, {v}); };
	auto signOfX = [&](Value *v) -> Value * { return b.CreateIntrinsic(Intrinsic::copysign, {ft}, {v, x}); };
	auto poly = [&](Value *z, std::initializer_list<double> highestFirst) {
		Value *p = nullptr;
		for (double a : highestFirst)
			p = p ? b.CreateFAdd(b.CreateFMul(p, z), k(a)) : k(a);
		return p;
	};
	Value *ax = of(Intrinsic::fabs, x), *xx = b.CreateFMul(x, x), *r;
	// log(v + sqrt(w)), and for a v whose square overflows log(2 v)
	auto logSum = [&](Value *v, Value *w) {
		return b.CreateSelect(b.CreateFCmpOGT(v, k(1e18)), b.CreateFAdd(of(Intrinsic::log, v), k(0.69314718055994531)),
		                      of(Intrinsic::log, b.CreateFAdd(v, of(Intrinsic::sqrt, w))));
	};
	auto log1p = [&](Value *v) {   // log(1 + v): what 1 + v lost of v made up for
		Value *w = b.CreateFAdd(v, k(1.0));
		return b.CreateSelect(b.CreateFCmpOEQ(w, k(1.0)), v, b.CreateFMul(of(Intrinsic::log, w), b.CreateFDiv(v, b.CreateFSub(w, k(1.0)))));
	};
	auto halfExp = [&] {   // e^|x| / 2, for an |x| whose e^|x| is too large as well
		Value *e = of(Intrinsic::exp, b.CreateFMul(ax, k(0.5)));
		return b.CreateFMul(b.CreateFMul(e, k(0.5)), e);
	};
	Value *huge = b.CreateFCmpOGT(ax, k(1e18));
	if (precise && op == "exp10") {   // 2^(x log2 10), log2 10 in two parts
		Value *v = b.CreateSelect(b.CreateFCmpOGT(x, k(60)), k(60), b.CreateSelect(b.CreateFCmpOLT(x, k(-60)), k(-60), x));
		Value *whole = of(Intrinsic::rint, b.CreateFMul(v, k(0x1.a934fp+1)));
		auto fma = [&](Value *x, Value *y, Value *z) { return b.CreateIntrinsic(Intrinsic::fma, {ft}, {x, y, z}); };
		r = exp2Of(b, whole, fma(v, k(3.3219280948873622 - 0x1.a934fp+1), fma(v, k(0x1.a934fp+1), b.CreateFNeg(whole))));
		r = b.CreateSelect(b.CreateFCmpUNO(x, x), x, r);
	} else if (precise && (op == "sinpi" || op == "cospi")) {   // of x less the even number nearest it, then less the nearest half: both exact
		Value *near = b.CreateFMul(of(Intrinsic::rint, b.CreateFMul(x, k(0.5))), k(2.0)), *rest = b.CreateFSub(x, near);
		Value *quarters = of(Intrinsic::rint, b.CreateFMul(rest, k(2.0))), *part = b.CreateFSub(rest, b.CreateFMul(quarters, k(0.5)));
		Type *it = ft->getWithNewType(b.getInt32Ty());
		r = quarterWave(b, op == "sinpi", b.CreateIntrinsic(Intrinsic::fptosi_sat, {it, ft}, {quarters}),
		                b.CreateIntrinsic(Intrinsic::fma, {ft}, {part, k(0x1.921fb6p+1), b.CreateFMul(part, k(-0x1.777a5cp-24))}));
	} else if (precise && op == "asinh") {
		Value *v = b.CreateFAdd(ax, b.CreateFDiv(xx, b.CreateFAdd(of(Intrinsic::sqrt, b.CreateFAdd(xx, k(1.0))), k(1.0))));
		r = signOfX(b.CreateSelect(huge, b.CreateFAdd(of(Intrinsic::log, ax), k(0.69314718055994531)), log1p(v)));
	} else if (precise && op == "acosh") {
		Value *v = b.CreateFSub(x, k(1.0)), *w = b.CreateFAdd(v, of(Intrinsic::sqrt, b.CreateFMul(v, b.CreateFAdd(v, k(2.0)))));
		r = b.CreateSelect(huge, b.CreateFAdd(of(Intrinsic::log, x), k(0.69314718055994531)), log1p(w));
		r = b.CreateSelect(b.CreateFCmpOLT(x, k(1.0)), ConstantFP::getNaN(ft), r);
	} else if (op == "exp10") {
		r = of(Intrinsic::exp2, b.CreateFMul(x, k(3.3219280948873622)));
	} else if (op == "log10") {
		r = b.CreateFMul(of(Intrinsic::log2, x), k(0.30102999566398120));
	} else if (op == "tan") {
		Value *of = c->getArgOperand(0);   // (a half: each rounded to one, then their quotient)
		r = b.CreateFDiv(trig(b, true, of, precise), trig(b, false, of, precise));
		if (t != ft)
			return r;
	} else if (op == "sinpi" || op == "cospi") {   // of x less the even number nearest it
		Value *near = b.CreateFMul(of(Intrinsic::floor, b.CreateFAdd(b.CreateFMul(x, k(0.5)), k(0.5))), k(2.0));
		r = of(op == "sinpi" ? Intrinsic::sin : Intrinsic::cos, b.CreateFMul(b.CreateFSub(x, near), k(3.141592653589793)));
	} else if (op == "cosh") {
		r = b.CreateFMul(b.CreateFAdd(of(Intrinsic::exp, x), of(Intrinsic::exp, b.CreateFNeg(x))), k(0.5));
		if (precise)
			r = b.CreateSelect(b.CreateFCmpOGT(ax, k(88.0)), halfExp(), r);
	} else if (op == "sinh") {
		Value *series = b.CreateFMul(x, poly(xx, {1.0 / 362880, 1.0 / 5040, 1.0 / 120, 1.0 / 6, 1.0}));
		Value *large = b.CreateFMul(b.CreateFSub(of(Intrinsic::exp, ax), of(Intrinsic::exp, b.CreateFNeg(ax))), k(0.5));
		if (precise)
			large = b.CreateSelect(b.CreateFCmpOGT(ax, k(88.0)), halfExp(), large);
		r = b.CreateSelect(b.CreateFCmpOLT(ax, k(1.0)), series, signOfX(large));
	} else if (op == "tanh") {
		Value *series = b.CreateFMul(x, poly(xx, {-1382.0 / 155925, 62.0 / 2835, -17.0 / 315, 2.0 / 15, -1.0 / 3, 1.0}));
		Value *e = of(Intrinsic::exp, b.CreateFMul(ax, k(-2.0)));
		r = b.CreateSelect(b.CreateFCmpOLT(ax, k(0.35)), series, signOfX(b.CreateFDiv(b.CreateFSub(k(1.0), e), b.CreateFAdd(k(1.0), e))));
	} else if (op == "asinh") {
		Value *series = b.CreateFMul(x, poly(xx, {-63.0 / 2816, 35.0 / 1152, -5.0 / 112, 3.0 / 40, -1.0 / 6, 1.0}));
		r = b.CreateSelect(b.CreateFCmpOLT(ax, k(0.35)), series, signOfX(logSum(ax, b.CreateFAdd(xx, k(1.0)))));
	} else if (op == "acosh") {
		r = logSum(x, b.CreateFMul(b.CreateFSub(x, k(1.0)), b.CreateFAdd(x, k(1.0))));
	} else if (op == "tanpi") {
		// Precise too (Metal: 6 ulp, a half's 1): |x| less the whole number nearest it is exact, as is 1/2 less that above 1/4, where the
		// tangent is one over that of the rest. The tangent up to pi/4 is u (pi + u^2 q(u^2)), pi in two parts: 1.8 ulp over every float.
		FastMathFlags f = b.getFastMathFlags();
		f.setNoNaNs(false), f.setNoInfs(false);   // (one half: infinity)
		b.setFastMathFlags(f);
		auto fma = [&](Value *x, Value *y, Value *z) { return b.CreateIntrinsic(Intrinsic::fma, {ft}, {x, y, z}); };
		Value *part = b.CreateFSub(ax, of(Intrinsic::rint, ax)), *u = of(Intrinsic::fabs, part);
		Value *steep = b.CreateFCmpOGT(u, k(0.25));
		u = b.CreateSelect(steep, b.CreateFSub(k(0.5), u), u);
		Value *z = b.CreateFMul(u, u), *q = k(23968.9727);
		for (double a : {1498.06555, 690.523438, 162.41272, 40.8058281, 10.3354225, -8.74227766e-08})
			q = fma(q, z, k(a));
		r = fma(u, k(3.14159274), b.CreateFMul(u, q));
		r = b.CreateSelect(steep, b.CreateFDiv(k(1.0), r), r);
		r = b.CreateIntrinsic(Intrinsic::copysign, {ft}, {r, part});
		r = b.CreateFMul(r, signOfX(k(1.0)));
	} else {   // atanh
		Value *series = b.CreateFMul(x, poly(xx, {1.0 / 13, 1.0 / 11, 1.0 / 9, 1.0 / 7, 1.0 / 5, 1.0 / 3, 1.0}));
		Value *whole = b.CreateFMul(of(Intrinsic::log, b.CreateFDiv(b.CreateFAdd(k(1.0), x), b.CreateFSub(k(1.0), x))), k(0.5));
		r = b.CreateSelect(b.CreateFCmpOLT(ax, k(0.35)), series, whole);
	}
	return t == ft ? r : b.CreateFPTrunc(r, t);
}

// Metal's unpack_<unorm|snorm><4x8|2x16|10a2>_to_float, unpack_unorm565_to_float and unpack_unorm4x8_srgb_to_float (an integer into float2
// to float4, or half) and pack_float_to_<...> (back, rounded to nearest, a NaN as 0); null for the others. The first component is in the
// lowest bits, the 565's too (as Apple's compiler for its AMD cards has it). And reads of rg11b10f<T> and rgb9e5<T>, floats for all that AIR
// calls them unorm: 11, 11 and 10 bits as a half's without its sign and lowest bits; three 9-bit integers times 2^(the top 5 bits - 24).
static Value *packOp(IRBuilder<> &b, StringRef op, CallInst *c) {
	const bool unpack = op.consume_front("unpack.");

	if (!unpack && !op.consume_front("pack."))
		return nullptr;
	if (unpack && (op == "unorm.rg11b10f" || op == "unorm.rgb9e5")) {
		Value *bits = c->getArgOperand(0), *r = PoisonValue::get(c->getType());
		auto *vt = dyn_cast<FixedVectorType>(c->getType());
		if (!vt || vt->getNumElements() != 3 || !bits->getType()->isIntegerTy(32))
			return nullptr;
		const bool shared = op.ends_with("e5");
		Value *scale = b.CreateBitCast(b.CreateShl(b.CreateAdd(b.CreateLShr(bits, 27), b.getInt32(127 - 24)), 23), b.getFloatTy());
		for (unsigned k = 0; k < 3; k++) {
			Value *v;
			if (shared) {
				v = b.CreateFMul(b.CreateUIToFP(b.CreateAnd(b.CreateLShr(bits, 9 * k), 0x1ff), b.getFloatTy()), scale);
			} else {
				Value *half = k < 2 ? b.CreateShl(b.CreateAnd(b.CreateLShr(bits, 11 * k), 0x7ff), 4) : b.CreateShl(b.CreateLShr(bits, 22), 5);
				v = b.CreateBitCast(b.CreateTrunc(half, b.getInt16Ty()), b.getHalfTy());
			}
			r = b.CreateInsertElement(r, b.CreateFPCast(v, vt->getElementType()), k);
		}
		return r;
	}

	const bool srgb = op.consume_back(".srgb"), snorm = op.consume_front("snorm");

	if (!snorm && !op.consume_front("unorm"))
		return nullptr;

	SmallVector<unsigned, 4> widths;   // the components' bits
	if (op == "4x8")
		widths = {8, 8, 8, 8};
	else if (op == "2x16")
		widths = {16, 16};
	else if (op == ".rgb10a2")
		widths = {10, 10, 10, 2};
	else if (op == ".rgb565" && !snorm)
		widths = {5, 6, 5};

	const unsigned lanes = widths.size();
	Value *from = c->getArgOperand(0);
	auto *result = dyn_cast<FixedVectorType>(unpack ? c->getType() : from->getType());
	Type *whole = unpack ? from->getType() : c->getType();

	if (!lanes || (srgb && lanes != 4) || !result || result->getNumElements() != lanes || !whole->isIntegerTy(lanes == 3 ? 16 : 32))
		return nullptr;

	const bool even = lanes == 2 || widths[3 % lanes] == 8;   // lanes of a byte or a word: a vector's bits
	auto *floats = FixedVectorType::get(b.getFloatTy(), lanes), *words = FixedVectorType::get(b.getInt32Ty(), lanes);
	auto *ints = FixedVectorType::get(b.getIntNTy(widths[0]), lanes);
	SmallVector<Constant *, 4> scales, parts, shifts, tops, rests, masks;
	for (unsigned l = 0, at = 0; l < lanes; at += widths[l++]) {
		const double scale = snorm ? (1u << (widths[l] - 1)) - 1 : (1u << widths[l]) - 1;
		scales.push_back(ConstantFP::get(b.getFloatTy(), scale));
		parts.push_back(ConstantFP::get(b.getFloatTy(), 1.0 / scale));
		shifts.push_back(b.getInt32(at));
		tops.push_back(b.getInt32(32 - at - widths[l]));
		rests.push_back(b.getInt32(32 - widths[l]));
		masks.push_back(b.getInt32((1u << widths[l]) - 1));
	}
	// the colours of `v` replaced by `curve` of them, the fourth component kept
	auto colours = [&](Value *v, Value *low, Value *limit, bool orEqual, Value *curve) {
		Value *straight = orEqual ? b.CreateFCmpOLE(v, limit) : b.CreateFCmpOLT(v, limit);
		return b.CreateShuffleVector(b.CreateSelect(straight, low, curve), v, ArrayRef<int>{0, 1, 2, 7});
	};
	auto k = [&](double v) -> Constant * { return ConstantFP::get(floats, v); };
	auto power = [&](Value *v, double e) {
		return b.CreateIntrinsic(Intrinsic::exp2, {floats}, {b.CreateFMul(b.CreateIntrinsic(Intrinsic::log2, {floats}, {v}), k(e))});
	};

	if (unpack) {
		Value *v;
		if (even) {
			v = b.CreateBitCast(from, ints);
		} else {
			v = b.CreateVectorSplat(lanes, b.CreateZExt(from, b.getInt32Ty()));
			v = snorm ? b.CreateAShr(b.CreateShl(v, ConstantVector::get(tops)), ConstantVector::get(rests))
			          : b.CreateAnd(b.CreateLShr(v, ConstantVector::get(shifts)), ConstantVector::get(masks));
		}
		v = snorm ? b.CreateSIToFP(v, floats) : b.CreateUIToFP(v, floats);
		v = b.CreateFMul(v, ConstantVector::get(parts));

		if (snorm)
			v = b.CreateIntrinsic(Intrinsic::maxnum, {floats}, {v, k(-1.0)});
		if (srgb)
			v = colours(v, b.CreateFMul(v, k(1.0 / 12.92)), k(0.04045), true,
			            power(b.CreateFMul(b.CreateFAdd(v, k(0.055)), k(1.0 / 1.055)), 2.4));

		return b.CreateFPCast(v, c->getType());
	}

	Value *v = b.CreateFPCast(from, floats);
	if (snorm)
		v = b.CreateSelect(b.CreateFCmpUNO(v, v), k(0.0), v);   // (the maximum below is -1 for it)
	v = b.CreateIntrinsic(Intrinsic::maxnum, {floats}, {v, k(snorm ? -1.0 : 0.0)});
	v = b.CreateIntrinsic(Intrinsic::minnum, {floats}, {v, k(1.0)});
	if (srgb)
		v = colours(v, b.CreateFMul(v, k(12.92)), k(0.0031308), false, b.CreateFSub(b.CreateFMul(power(v, 1.0 / 2.4), k(1.055)), k(0.055)));
	v = b.CreateIntrinsic(Intrinsic::rint, {floats}, {b.CreateFMul(v, ConstantVector::get(scales))});
	if (even)
		return b.CreateBitCast(snorm ? b.CreateFPToSI(v, ints) : b.CreateFPToUI(v, ints), c->getType());

	v = snorm ? b.CreateFPToSI(v, words) : b.CreateFPToUI(v, words);
	v = b.CreateShl(b.CreateAnd(v, ConstantVector::get(masks)), ConstantVector::get(shifts));

	return b.CreateTrunc(b.CreateOrReduce(v), c->getType());
}

// nextafter(x, y) on the bits, so that denormals count whatever the mode: y when the two are equal (0 and -0 are), a NaN when either is.
static Value *nextAfter(IRBuilder<> &b, Value *x, Value *y) {
	Type *t = x->getType(), *it = t->getWithNewType(b.getIntNTy(t->getScalarSizeInBits()));
	const unsigned bits = t->getScalarSizeInBits();
	Constant *sign = ConstantInt::get(it, APInt::getSignMask(bits)), *magnitude = ConstantInt::get(it, APInt::getSignedMaxValue(bits));
	Constant *zero = Constant::getNullValue(it), *one = ConstantInt::get(it, 1), *back = Constant::getAllOnesValue(it);
	Constant *infinity = ConstantInt::get(it, APFloat::getInf(t->getScalarType()->getFltSemantics()).bitcastToAPInt());
	Value *ix = b.CreateBitCast(x, it), *iy = b.CreateBitCast(y, it);
	auto order = [&](Value *i) { return b.CreateSelect(b.CreateICmpSLT(i, zero), b.CreateSub(sign, i), i); };   // as integers compare
	auto nan = [&](Value *i) { return b.CreateICmpUGT(b.CreateAnd(i, magnitude), infinity); };
	Value *ox = order(ix), *oy = order(iy), *away = b.CreateICmpEQ(b.CreateICmpSLT(ox, oy), b.CreateICmpSGE(ix, zero));
	Value *r = b.CreateAdd(ix, b.CreateSelect(away, one, back));
	r = b.CreateSelect(b.CreateICmpEQ(ox, zero), b.CreateOr(b.CreateAnd(iy, sign), one), r);
	r = b.CreateSelect(b.CreateICmpEQ(ox, oy), iy, r);
	r = b.CreateSelect(nan(iy), iy, r);
	r = b.CreateSelect(nan(ix), ix, r);
	return b.CreateBitCast(r, t);
}

// Whether every use of `v` ends in an llvm.assume, directly or through phis (the compiler merges two promises into one).
static bool onlyAssumed(Value *v) {
	SmallPtrSet<Value *, 8> seen;
	SmallVector<Value *, 8> next{v};
	while (!next.empty())
		for (User *u : next.pop_back_val()->users())
			if (isa<PHINode>(u)) {
				if (seen.insert(u).second)
					next.push_back(u);
			} else if (!isa<AssumeInst>(u)) {
				return false;
			}
	return true;
}

// A Metal SIMD-group function (simd_<op>[.u|.s], quad_shuffle_xor) on a wave of 32, Metal's SIMD-group width; null if not supported. Measured on Apple's
// GPU: a shuffle up or down past the group's edge keeps the lane's own value; reductions, ballots and any/all see the active lanes only.
// Prefix sums shuffle upwards, so they are right when the inactive lanes are the top ones (a group cut by the grid's edge).
static Value *simdOp(IRBuilder<> &b, StringRef op, CallInst *c) {
	Type *t = c->getType();
	Value *x = c->arg_size() ? c->getArgOperand(0) : nullptr;
	Value *lane = b.CreateIntrinsic(Intrinsic::amdgcn_mbcnt_lo, {}, {b.getInt32(-1), b.getInt32(0)});
	auto index = [&]() { return b.CreateZExtOrTrunc(c->getArgOperand(1), b.getInt32Ty()); };
	std::function<Value *(Value *, Value *)> shuffle = [&](Value *v, Value *from) -> Value * {
		// lane `from`'s v: 32-bit types directly, smaller ones through i32, vectors by element
		Type *vt = v->getType();
		if (auto *vec = dyn_cast<FixedVectorType>(vt)) {
			Value *r = PoisonValue::get(vt);
			for (unsigned e = 0; e < vec->getNumElements(); e++) {
				Value *s = shuffle(b.CreateExtractElement(v, e), from);
				if (!s)
					return nullptr;
				r = b.CreateInsertElement(r, s, e);
			}
			return r;
		}
		const unsigned bits = vt->getPrimitiveSizeInBits();
		if (bits == 32)
			return b.CreateIntrinsic(Intrinsic::amdgcn_wave_shuffle, {vt}, {v, from});
		if (bits != 16 && bits != 8)
			return nullptr;
		Value *w = b.CreateZExt(b.CreateBitCast(v, b.getIntNTy(bits)), b.getInt32Ty());
		w = b.CreateIntrinsic(Intrinsic::amdgcn_wave_shuffle, {b.getInt32Ty()}, {w, from});
		return b.CreateBitCast(b.CreateTrunc(w, b.getIntNTy(bits)), vt);
	};
	const bool fragment = c->getFunction()->getCallingConv() == CallingConv::AMDGPU_PS;
	auto ballot = [&](Value *cond) -> Value * {   // (a fragment's with the helper lanes' votes, as Apple's GPUs: in whole-quad mode)
		Value *v = b.CreateIntrinsic(Intrinsic::amdgcn_ballot, {b.getInt32Ty()}, {cond});
		return fragment ? b.CreateIntrinsic(Intrinsic::amdgcn_wqm, {b.getInt32Ty()}, {v}) : v;
	};
	const auto [what, sign] = op.drop_front(5).split('.');   // "sum" and "u", "max" and "", ...
	const bool fp = t->isFPOrFPVectorTy();
	if (what == "vote_any")   // (votes as the ballot gave them)
		return b.CreateICmpNE(x, Constant::getNullValue(x->getType()));
	if (what == "vote_all") {   // every active thread's is there
		Value *active = ballot(b.getTrue()), *votes = b.CreateZExtOrTrunc(x, b.getInt32Ty());
		if (op.starts_with("quad_"))
			active = b.CreateAnd(b.CreateLShr(active, b.CreateAnd(lane, ~3u)), 15);
		return b.CreateICmpEQ(b.CreateAnd(votes, active), active);
	}
	if (op.starts_with("quad_") && (what == "broadcast" || what == "shuffle"))   // lane `index` (0-3) of the caller's quad, lanes 4n .. 4n + 3 (MPS's AMD convolution kernels)
		return shuffle(x, b.CreateOr(b.CreateAnd(lane, ~3u), b.CreateAnd(index(), 3)));
	if (op.starts_with("quad_") && (what == "sum" || what == "product" || what == "min" || what == "max" || what == "and" || what == "or" || what == "xor")) {
		// over the active ones of the quad's four lanes, each read by all four
		const bool u = sign == "u";
		Value *active = ballot(b.getTrue()), *quad = b.CreateAnd(lane, ~3u), *r = nullptr;
		for (unsigned k = 0; k < 4; k++) {
			Value *from = b.CreateOr(quad, k), *v = shuffle(x, from);
			if (!v)
				return nullptr;
			const unsigned bits = t->getScalarSizeInBits();
			Constant *none = what == "product" ? (fp ? ConstantFP::get(t, 1.0) : ConstantInt::get(t, 1))
			                 : what == "min"   ? (fp ? ConstantFP::getInfinity(t) : ConstantInt::get(t, u ? APInt::getMaxValue(bits) : APInt::getSignedMaxValue(bits)))
			                 : what == "max"   ? (fp ? ConstantFP::getInfinity(t, true) : ConstantInt::get(t, u ? APInt::getMinValue(bits) : APInt::getSignedMinValue(bits)))
			                 : what == "and"   ? ConstantInt::getAllOnesValue(t) : Constant::getNullValue(t);
			v = b.CreateSelect(b.CreateTrunc(b.CreateLShr(active, from), b.getInt1Ty()), v, none);
			r = !r                  ? v
			    : what == "sum"     ? (fp ? b.CreateFAdd(r, v) : b.CreateAdd(r, v))
			    : what == "product" ? (fp ? b.CreateFMul(r, v) : b.CreateMul(r, v))
			    : what == "min"     ? b.CreateBinaryIntrinsic(fp ? Intrinsic::minnum : u ? Intrinsic::umin : Intrinsic::smin, r, v)
			    : what == "max"     ? b.CreateBinaryIntrinsic(fp ? Intrinsic::maxnum : u ? Intrinsic::umax : Intrinsic::smax, r, v)
			    : what == "and"     ? b.CreateAnd(r, v) : what == "or" ? b.CreateOr(r, v) : b.CreateXor(r, v);
		}
		return r;
	}
	if (op.starts_with("quad_") && what != "shuffle_xor" && !what.starts_with("shuffle_and_fill_")) {
		// the others: q, the lane within its quad (0-3); a shuffle past the quad's edge keeps the lane's own value, votes see its active lanes
		Value *q = b.CreateAnd(lane, 3), *base = b.CreateAnd(lane, ~3u);
		auto at = [&](Value *k) { return b.CreateOr(base, b.CreateAnd(k, 3)); };
		auto votes = [&](Value *cond) { return b.CreateAnd(b.CreateLShr(ballot(cond), base), 15); };
		if (what == "shuffle_rotate_up" || what == "shuffle_rotate_down")
			return shuffle(x, at(what.ends_with("up") ? b.CreateSub(q, index()) : b.CreateAdd(q, index())));
		if (what == "shuffle_up" || what == "shuffle_down") {
			const bool up = what.ends_with("up");
			Value *d = index(), *from = up ? b.CreateSub(q, d) : b.CreateAdd(q, d);
			Value *v = shuffle(x, at(from));
			return v ? b.CreateSelect(up ? b.CreateICmpUGE(q, d) : b.CreateICmpULT(from, b.getInt32(4)), v, x) : nullptr;
		}
		if (what == "ballot" || what == "active_threads_mask")
			return b.CreateZExtOrTrunc(votes(x ? x : b.getTrue()), t);
		if (what == "any")
			return b.CreateICmpNE(votes(x), b.getInt32(0));
		if (what == "all")
			return b.CreateICmpEQ(votes(x), votes(b.getTrue()));
		if (what == "is_first" || what == "broadcast_first") {   // the quad's lowest active lane
			Value *first = b.CreateBinaryIntrinsic(Intrinsic::cttz, votes(b.getTrue()), b.getTrue());
			return what == "is_first" ? b.CreateICmpEQ(first, q) : shuffle(x, b.CreateOr(base, first));
		}
		const bool mul = what.ends_with("_product");
		if (what != "prefix_inclusive_sum" && what != "prefix_exclusive_sum" && what != "prefix_inclusive_product" && what != "prefix_exclusive_product")
			return nullptr;
		Constant *none = !mul ? Constant::getNullValue(t) : fp ? ConstantFP::get(t, 1.0) : ConstantInt::get(t, 1);
		Value *scan = what.starts_with("prefix_inclusive_") ? x : none, *active = votes(b.getTrue());   // and the active lanes of the quad below this one
		for (unsigned k = 0; k < 3; k++) {
			Value *v = shuffle(x, b.CreateOr(base, k));
			if (!v)
				return nullptr;
			v = b.CreateSelect(b.CreateAnd(b.CreateICmpULT(b.getInt32(k), q), b.CreateTrunc(b.CreateLShr(active, k), b.getInt1Ty())), v, none);
			scan = mul ? (fp ? b.CreateFMul(scan, v) : b.CreateMul(scan, v)) : fp ? b.CreateFAdd(scan, v) : b.CreateAdd(scan, v);
		}
		return scan;
	}
	if (what == "shuffle_rotate_up" || what == "shuffle_rotate_down")
		return shuffle(x, b.CreateAnd(what.ends_with("up") ? b.CreateSub(lane, index()) : b.CreateAdd(lane, index()), 31));
	if (what == "shuffle" || what == "broadcast")
		return shuffle(x, index());
	if (what == "shuffle_xor")
		return shuffle(x, b.CreateXor(lane, index()));
	if (what == "shuffle_down" || what == "shuffle_up") {
		Value *d = index();
		Value *from = what == "shuffle_down" ? b.CreateAdd(lane, d) : b.CreateSub(lane, d);
		Value *inside = what == "shuffle_down" ? b.CreateICmpULT(from, b.getInt32(32)) : b.CreateICmpUGE(lane, d);
		Value *v = shuffle(x, b.CreateAnd(from, 31));
		return v ? b.CreateSelect(inside, v, x) : nullptr;
	}
	if (what == "shuffle_and_fill_up" || what == "shuffle_and_fill_down") {
		// (data, filling, delta[, modulo: 32, a quad's 4]): data shuffled within each `modulo` lanes, and past their edge the filling's lanes from the other
		// end: one long row of data and filling, moved by delta
		const bool up = what.ends_with("up");
		Value *d = b.CreateZExtOrTrunc(c->getArgOperand(2), b.getInt32Ty());
		Value *m = c->arg_size() > 3 ? b.CreateZExtOrTrunc(c->getArgOperand(3), b.getInt32Ty()) : b.getInt32(op.starts_with("quad_") ? 4 : 32);
		Value *at = b.CreateURem(op.starts_with("quad_") ? b.CreateAnd(lane, 3) : lane, m), *first = b.CreateSub(lane, at);
		Value *to = up ? b.CreateSub(at, d) : b.CreateAdd(at, d);
		Value *inside = up ? b.CreateICmpUGE(at, d) : b.CreateICmpULT(to, m);
		Value *wrapped = b.CreateAdd(first, b.CreateSelect(inside, to, up ? b.CreateAdd(to, m) : b.CreateSub(to, m)));
		wrapped = b.CreateAnd(wrapped, 31);
		Value *own = shuffle(x, wrapped), *fill = shuffle(c->getArgOperand(1), wrapped);
		return own && fill ? b.CreateSelect(inside, own, fill) : nullptr;
	}
	if (what == "ballot" || what == "active_threads_mask")
		return b.CreateZExt(ballot(x ? x : b.getTrue()), t);
	if (what == "any")
		return b.CreateICmpNE(ballot(x), b.getInt32(0));
	if (what == "all")
		return b.CreateICmpEQ(ballot(x), ballot(b.getTrue()));
	if (what == "is_first")   // the lowest active lane (Quake II's per-group atomics)
		return b.CreateICmpEQ(b.CreateBinaryIntrinsic(Intrinsic::cttz, ballot(b.getTrue()), b.getTrue()), lane);
	if (what == "broadcast_first")   // the lowest active lane's value
		return t->getPrimitiveSizeInBits() == 32 && !t->isVectorTy() ? b.CreateIntrinsic(Intrinsic::amdgcn_readfirstlane, {t}, {x})
		       : shuffle(x, b.CreateBinaryIntrinsic(Intrinsic::cttz, ballot(b.getTrue()), b.getTrue()));
	// All lanes' product: hardware and LLVM have none. The prefix product of the highest active lane, right as prefixes are.
	const bool product = what == "product";
	if (product || what == "prefix_inclusive_sum" || what == "prefix_exclusive_sum" || what == "prefix_inclusive_product" || what == "prefix_exclusive_product") {
		const bool mul = what.ends_with("product");
		// Of the active lanes alone: each adds the sum of the next active one below, then of that one's next, and so on, twice as far every time
		Value *sum = x, *active = ballot(b.getTrue()), *none = b.getInt32(-1);
		auto highest = [&](Value *lanes) { return b.CreateSub(b.getInt32(31), b.CreateBinaryIntrinsic(Intrinsic::ctlz, lanes, b.getFalse())); };   // -1 of 0
		auto at = [&](Value *v, Value *from) { return shuffle(v, b.CreateAnd(from, 31)); };
		Value *next = highest(b.CreateAnd(active, b.CreateNot(b.CreateShl(none, lane)))), *from = next;
		for (unsigned k = 0; k < 5; k++) {
			Value *below = at(sum, from), *any = b.CreateICmpNE(from, none);
			if (!below)
				return nullptr;
			Value *added = mul ? (fp ? b.CreateFMul(sum, below) : b.CreateMul(sum, below)) : fp ? b.CreateFAdd(sum, below) : b.CreateAdd(sum, below);
			sum = b.CreateSelect(any, added, sum);
			if (k < 4)
				from = b.CreateSelect(any, at(from, from), none);
		}
		if (product)
			return shuffle(sum, highest(active));
		if (what.starts_with("prefix_inclusive_"))
			return sum;
		Constant *first = !mul ? Constant::getNullValue(t) : fp ? ConstantFP::get(t, 1.0) : ConstantInt::get(t, 1);
		return b.CreateSelect(b.CreateICmpEQ(next, none), first, at(sum, next));
	}
	static const std::map<std::string, std::array<Intrinsic::ID, 3>> reduce = {   // float, signed, unsigned
		{"sum", {Intrinsic::amdgcn_wave_reduce_fadd, Intrinsic::amdgcn_wave_reduce_add, Intrinsic::amdgcn_wave_reduce_add}},
		{"max", {Intrinsic::amdgcn_wave_reduce_fmax, Intrinsic::amdgcn_wave_reduce_max, Intrinsic::amdgcn_wave_reduce_umax}},
		{"min", {Intrinsic::amdgcn_wave_reduce_fmin, Intrinsic::amdgcn_wave_reduce_min, Intrinsic::amdgcn_wave_reduce_umin}},
		{"and", {Intrinsic::not_intrinsic, Intrinsic::amdgcn_wave_reduce_and, Intrinsic::amdgcn_wave_reduce_and}},
		{"or", {Intrinsic::not_intrinsic, Intrinsic::amdgcn_wave_reduce_or, Intrinsic::amdgcn_wave_reduce_or}},
		{"xor", {Intrinsic::not_intrinsic, Intrinsic::amdgcn_wave_reduce_xor, Intrinsic::amdgcn_wave_reduce_xor}}};
	const auto it = reduce.find(what.str());
	const unsigned bits = t->getScalarSizeInBits();
	if (it == reduce.end() || (bits != 32 && bits != 16 && bits != 8))
		return nullptr;
	const Intrinsic::ID id = it->second[fp ? 0 : sign == "u" ? 2 : 1];
	if (id == Intrinsic::not_intrinsic)
		return nullptr;
	Type *wide = fp ? b.getFloatTy() : b.getInt32Ty();   // narrower types in 32 bits: exact but for a half's sum, which then rounds once
	auto one = [&](Value *v) {
		Type *vt = v->getType();
		v = fp ? b.CreateFPCast(v, wide) : b.CreateIntCast(v, wide, sign != "u");
		v = b.CreateIntrinsic(id, {wide}, {v, b.getInt32(0)});
		return fp ? b.CreateFPCast(v, vt) : b.CreateIntCast(v, vt, false);
	};
	auto *vec = dyn_cast<FixedVectorType>(t);
	if (!vec)
		return one(x);
	Value *r = PoisonValue::get(t);   // a vector's elements one by one
	for (unsigned e = 0; e < vec->getNumElements(); e++)
		r = b.CreateInsertElement(r, one(b.CreateExtractElement(x, e)), e);
	return r;
}

// An integer operand as the type `t` (its element type, splatted for a vector): bit-field offsets and counts may be of any integer width
// in SPIR-V (SPIRV-Cross keeps them), and the shifts and compares below need the value's own type.
static Value *sameIntType(IRBuilder<> &b, Value *v, Type *t)
{
	Type *et = t->getScalarType();
	if (v->getType()->getScalarType() != et)
		v = b.CreateZExtOrTrunc(v, v->getType()->isVectorTy() ? static_cast<Type *>(VectorType::get(et, cast<VectorType>(v->getType())->getElementCount())) : et);
	if (t->isVectorTy() && !v->getType()->isVectorTy())
		v = b.CreateVectorSplat(cast<FixedVectorType>(t)->getNumElements(), v);
	return v;
}

// simdgroup_matrix_8x8_multiply_accumulate(A, B, C) = A x B + C, 8x8 matrices spread over the 32 lanes of a SIMD group: a lane's <64 x T>
// holds its own two elements at 0 and 1 (thread_elements), row fm and columns fn, fn + 1 with fm = 4 b4 + 2 b2 + b1, fn = 4 b3 + 2 b0 for
// lane bits b4..b0 (Apple's layout, as MLX's steel/gemm/mma.h reads it). Each lane gathers its row of A (4 lanes) and its two columns of
// B (8 lanes) by shuffles and sums in float: 24 shuffles, 16 FMAs. A, B and C may be float, half or bfloat (D is C's type). For what does
// not fit the matrix units (matrixUnits below).
static Value *matrixMultiplyAccumulate(IRBuilder<> &b, CallInst *c) {
	Type *f32 = b.getFloatTy();
	Value *lane = b.CreateIntrinsic(Intrinsic::amdgcn_mbcnt_lo, {}, {b.getInt32(-1), b.getInt32(0)});
	// the lane holding A[own row][2p] is this one with p in bits 3 and 0, the one holding B[k][own columns] this one with k in bits 4, 2, 1
	auto laneWith = [&](unsigned own, unsigned other) { return b.CreateOr(b.CreateAnd(lane, own), other); };
	auto element = [&](Value *m, unsigned e) -> Value * {   // a lane's own element e, as float
		Value *x = b.CreateExtractElement(m, uint64_t(e));
		return x->getType()->isFloatTy() ? x : b.CreateFPExt(x, f32);
	};
	auto from = [&](Value *x, Value *l) { return b.CreateIntrinsic(Intrinsic::amdgcn_wave_shuffle, {f32}, {x, l}); };
	Value *a[2] = {element(c->getArgOperand(0), 0), element(c->getArgOperand(0), 1)};
	Value *bm[2] = {element(c->getArgOperand(1), 0), element(c->getArgOperand(1), 1)};
	Value *d[2] = {element(c->getArgOperand(2), 0), element(c->getArgOperand(2), 1)};
	for (unsigned k = 0; k < 8; k++) {
		Value *ak = from(a[k & 1], laneWith(0x16, (k & 4) << 1 | (k & 2) >> 1));   // A[fm][k]
		Value *holder = laneWith(9, (k & 4) << 2 | (k & 3) << 1);     // B[k][fn], B[k][fn + 1]
		for (unsigned e = 0; e < 2; e++)
			d[e] = b.CreateIntrinsic(Intrinsic::fma, {f32}, {ak, from(bm[e], holder), d[e]});
	}
	auto *vt = cast<FixedVectorType>(c->getType());
	Value *r = PoisonValue::get(vt);
	for (unsigned e = 0; e < 2; e++)
		r = b.CreateInsertElement(r, vt->getElementType()->isFloatTy() ? d[e] : b.CreateFPTrunc(d[e], vt->getElementType()), uint64_t(e));
	return r;
}

// simdgroup_matrix_8x8_load / _store ([matrix,] pointer, <2 x i64> the memory's extent, elements from a column and from a row to the next,
// origin column and row; Apple's compiler gives transposed ones with the two swapped): each lane its own two elements, as matrixMultiplyAccumulate has them.
static Value *matrixMemory(IRBuilder<> &b, CallInst *c, bool store) {
	const unsigned first = store;
	Value *lane = b.CreateIntrinsic(Intrinsic::amdgcn_mbcnt_lo, {}, {b.getInt32(-1), b.getInt32(0)});
	auto bit = [&](unsigned k) { return b.CreateAnd(b.CreateLShr(lane, k), 1); };
	Type *i64 = b.getInt64Ty();
	Value *row = b.CreateZExt(b.CreateOr(b.CreateOr(b.CreateShl(bit(4), 2), b.CreateShl(bit(2), 1)), bit(1)), i64);
	Value *column = b.CreateZExt(b.CreateOr(b.CreateShl(bit(3), 2), b.CreateShl(bit(0), 1)), i64);
	Value *strides = c->getArgOperand(first + 2), *origin = c->getArgOperand(first + 3);
	auto *vt = cast<FixedVectorType>(store ? c->getArgOperand(0)->getType() : c->getType());
	Type *t = vt->getElementType();
	Value *r = store ? nullptr : Constant::getNullValue(vt);
	for (unsigned e = 0; e < 2; e++) {
		auto along = [&](Value *v, uint64_t axis) {
			return b.CreateMul(b.CreateAdd(v, b.CreateExtractElement(origin, axis)), b.CreateExtractElement(strides, axis));
		};
		Value *at = b.CreateGEP(t, c->getArgOperand(first), b.CreateAdd(along(b.CreateAdd(column, b.getInt64(e)), 0), along(row, 1)));
		const Align align(t->getPrimitiveSizeInBits() / 8);
		if (store)
			b.CreateAlignedStore(b.CreateExtractElement(c->getArgOperand(0), uint64_t(e)), at, align);
		else
			r = b.CreateInsertElement(r, b.CreateAlignedLoad(t, at, align), uint64_t(e));
	}
	return r;
}

// Whether the multiply-accumulates stay calls of kMatrixMark through the optimiser, for matrixUnits(); false: spelled out as above.
static bool gMatrixUnits = false;
static bool gDiscards = false;   // the fragment shader has a discard
static const char kMatrixMark[] = "rdna4.mma8";
static const char kNotForUnits[] = "not for the matrix units";   // compile()'s answer: again, with gMatrixUnits off

// The multiply-accumulate as a call of kMatrixMark on each lane's own two elements of A, B and C (C and the result as float).
static Value *matrixMark(IRBuilder<> &b, CallInst *c) {
	Value *x[3];
	for (unsigned i = 0; i < 3; i++)
		x[i] = b.CreateShuffleVector(c->getArgOperand(i), ArrayRef<int>{0, 1});
	auto *f2 = FixedVectorType::get(b.getFloatTy(), 2);
	x[2] = b.CreateFPExt(x[2], f2);   // (as it is when it is float already)
	auto name = [](Type *t) { return t->getScalarType()->isHalfTy() ? ".f16" : t->getScalarType()->isBFloatTy() ? ".bf16" : ".f32"; };
	Module &m = *c->getModule();
	FunctionCallee f = m.getOrInsertFunction((kMatrixMark + Twine(name(x[0]->getType())) + name(x[1]->getType())).str(), f2, x[0]->getType(),
	                                         x[1]->getType(), f2);
	auto *fn = cast<Function>(f.getCallee());
	fn->setMemoryEffects(MemoryEffects::none());
	for (Attribute::AttrKind k : {Attribute::Convergent, Attribute::NoUnwind, Attribute::WillReturn, Attribute::NoCallback, Attribute::NoFree})
		fn->addFnAttr(k);
	auto *vt = cast<FixedVectorType>(c->getType());
	Value *r = b.CreateFPTrunc(b.CreateCall(f, x), FixedVectorType::get(vt->getElementType(), 2));
	SmallVector<int, 64> wide(vt->getNumElements(), PoisonMaskElem);
	wide[0] = 0;
	wide[1] = 1;
	return b.CreateShuffleVector(r, wide);
}

// What a lane reads through the loads `from` as a table: the bytes from *anchor (some load's own address in that lane) to each of them in
// each of the 32 lanes. The addresses must be a value the whole wave shares plus what follows from the lane's number alone.
struct LaneTables {
	Function &k;
	ScalarEvolution &se;
	UniformityInfo &same;
	DominatorTree &dt;
	LoopInfo &loops;
	std::map<std::pair<Value *, unsigned>, Constant *> known;   // values made of the lane's number and constants only, by lane
	std::map<LoadInst *, std::array<const SCEV *, 32>> seen;

	static bool isLane(const Value *v) {
		auto *i = dyn_cast<IntrinsicInst>(v);
		return i && i->getIntrinsicID() == Intrinsic::amdgcn_mbcnt_lo && match(i->getArgOperand(0), m_AllOnes()) && match(i->getArgOperand(1), m_Zero());
	}
	Constant *at(Value *v, unsigned lane, unsigned deep = 0) {
		if (auto *c = dyn_cast<Constant>(v))
			return c;
		if (isLane(v))
			return ConstantInt::get(v->getType(), lane);
		auto *i = dyn_cast<Instruction>(v);
		if (!i || deep > 24 || !v->getType()->isIntegerTy() || !(isa<BinaryOperator>(i) || isa<CastInst>(i) || isa<CmpInst>(i) || isa<SelectInst>(i)))
			return nullptr;
		const auto [it, fresh] = known.insert({{v, lane}, nullptr});
		if (!fresh)
			return it->second;
		SmallVector<Constant *, 3> ops;
		for (Value *o : i->operands()) {
			ops.push_back(at(o, lane, deep + 1));
			if (!ops.back())
				return nullptr;
		}
		Constant *c = isa<CmpInst>(i) ? ConstantFoldCompareInstOperands(cast<CmpInst>(i)->getPredicate(), ops[0], ops[1], k.getDataLayout())
		                              : ConstantFoldInstOperands(i, ops, k.getDataLayout());
		return known[{v, lane}] = c && isa<ConstantInt>(c) ? c : nullptr;
	}
	struct Fix : SCEVRewriteVisitor<Fix> {
		LaneTables &t;
		LoadInst *user;
		unsigned lane;
		bool shared = true;
		Fix(LaneTables &t, LoadInst *user, unsigned lane) : SCEVRewriteVisitor(t.se), t(t), user(user), lane(lane) {}
		// what a loop left behind is the wave's only if all lanes left it together
		void leaves(const Loop *l) {
			SmallVector<BasicBlock *, 4> exits;
			for (; l && !l->contains(user); l = l->getParentLoop())
				l->getExitingBlocks(exits);
			shared &= none_of(exits, [&](BasicBlock *b) { return t.same.hasDivergentTerminator(*b); });
		}
		const SCEV *visitAddRecExpr(const SCEVAddRecExpr *r) {
			leaves(r->getLoop());
			return SCEVRewriteVisitor<Fix>::visitAddRecExpr(r);
		}
		const SCEV *visitUnknown(const SCEVUnknown *u) {
			if (Constant *c = u->getType()->isIntegerTy() ? t.at(u->getValue(), lane) : nullptr)
				return SE.getConstant(cast<ConstantInt>(c));
			shared &= t.same.isUniformAtDef(u->getValue());
			if (auto *i = dyn_cast<Instruction>(u->getValue()))
				leaves(t.loops.getLoopFor(i->getParent()));
			return u;
		}
	};
	const std::array<const SCEV *, 32> &address(LoadInst *l) {   // (null: not of that form)
		const auto [it, fresh] = seen.insert({l, {}});
		if (fresh)
			for (unsigned lane = 0; lane < 32; lane++) {
				Fix f(*this, l, lane);
				const SCEV *a = f.visit(se.getSCEV(l->getPointerOperand()));
				if (!f.shared || isa<SCEVCouldNotCompute>(a)) {
					it->second = {};
					break;
				}
				it->second[lane] = a;
			}
		return it->second;
	}
	bool offsets(LoadInst *anchor, LoadInst *l, std::array<int64_t, 32> &out) {   // l's address in each lane - the anchor's in lane 0
		const auto &a = address(anchor), &b = address(l);
		if (!a[31] || !b[31] || anchor->getPointerAddressSpace() != l->getPointerAddressSpace())
			return false;
		for (unsigned lane = 0; lane < 32; lane++) {
			auto *d = dyn_cast<SCEVConstant>(se.getMinusSCEV(b[lane], a[0]));
			if (!d || !d->getAPInt().isSignedIntN(24))
				return false;
			out[lane] = d->getAPInt().getSExtValue();
		}
		return true;
	}
};

// The marked multiply-accumulates of an optimised kernel on gfx12's matrix units: V_WMMA_F32_16X16X16_F16 / _BF16 does D = A x B + C on
// 16x16 matrices of a whole wave of 32 (RDNA4 ISA 7.12), here two by two tiles of 8x8 and two steps of depth at a time. For a GEMM's shape
// only (MLX's steel kernels, ggml's mul_mm): the last block of a loop (which may be all of it; ggml unpacks its weights in blocks before),
// whose multiplies are every row tile with every column tile (an odd last one alone, with
// what does not count beside it: still a fraction of the shuffles), A and B widened from half or bfloat (the units take no float), the sums kept
// in the loop's phis. False, nothing changed that counts, for anything else.
//
// The matrices change layout on the way. Metal's: lane bits 4..0 = r2 c2 r1 r0 c1, the lane's two elements c0. The units number rows,
// columns and depth freely as long as A, B and C agree, so the numbering is the one with the fewest moves:
//   A: lane = k2 r2 r1 r0 t (t: which row tile), dword = step k1, half k0
//   B: lane = k2 c2 u c0 c1 (u: which column tile), dword = step k1, half k0
//   C: lane = r2 c2 u c0 c1, VGPR = r1 r0 t
// B and C stay within their row of 16 lanes; A crosses once. A and B that come straight from memory do not move at all: each lane loads
// what its units take (`direct` below), the two halves of a dword at once where they are neighbours in memory.
// `straight`: the same without a loop, from sums that come from anywhere (ggml's attention, whose loop over the depth is unrolled whole).
static bool matrixUnitsLoop(ArrayRef<CallInst *> marks, bool straight, FunctionAnalysisManager &fam, bool &loaded) {
	BasicBlock *loop = marks[0]->getParent();
	Function &k = *loop->getParent();
	auto *br = dyn_cast<BranchInst>(loop->getTerminator());
	BasicBlock *head = nullptr;   // the loop's first block, where the sums' phis are
	for (CallInst *c : marks)
		if (auto *phi = dyn_cast<PHINode>(c->getArgOperand(2)); phi && !head)
			head = phi->getParent();
	if (!straight && (!br || !br->isConditional() || !head || (br->getSuccessor(0) == head) == (br->getSuccessor(1) == head)))
		return false;
	BasicBlock *exit = straight ? nullptr : br->getSuccessor(br->getSuccessor(0) == head);
	// Other loops that lead to the same place (MLX's quantized products have four, for blocks at the edges and not) would have to bring
	// their sums there in the units' layout, converted each turn and then no loops for the units themselves: a block of this one's own.
	if (exit && !exit->getSinglePredecessor())
		exit = SplitEdge(loop, exit);
	Instruction *spot = loop->getTerminator();   // where the products are
	if (straight)
		spot = *max_element(marks, [](CallInst *x, CallInst *y) { return x->comesBefore(y); });

	// The chains: a sum's multiplies in order, each one's C the result of the one before.
	struct Chain { SmallVector<Value *, 4> a, b; PHINode *in = nullptr, *out = nullptr; Value *from = nullptr; CallInst *last = nullptr; };
	SmallVector<Chain, 32> chains;
	size_t steps = 0;
	for (CallInst *c : marks) {
		Chain ch;
		ch.from = c->getArgOperand(2);
		auto *phi = dyn_cast<PHINode>(ch.from);
		if (straight ? is_contained(marks, ch.from) : !phi)
			continue;
		if (!straight && (phi->getParent() != head || !phi->hasOneUse()))
			return false;
		ch.in = phi;
		for (CallInst *at = c;; ) {
			ch.a.push_back(at->getArgOperand(0));
			ch.b.push_back(at->getArgOperand(1));
			if (at->hasOneUse())
				if (auto *next = dyn_cast<CallInst>(*at->user_begin()); next && is_contained(marks, next) && next->getArgOperand(2) == at) {
					at = next;
					continue;
				}
			ch.last = at;
			if (straight) {
				if (any_of(at->users(), [&](User *u) { return cast<Instruction>(u)->getParent() == loop && !isa<PHINode>(u) && !spot->comesBefore(cast<Instruction>(u)); }))
					return false;
				break;
			}
			if (phi->getIncomingValueForBlock(loop) != at || any_of(at->users(), [&](User *u) { return u != phi && is_contained({loop, head}, cast<Instruction>(u)->getParent()); }))
				return false;
			// out of the loop through one phi of its exit: made here where only the loop leads there (an unrolled loop's rest follows it)
			for (User *u : at->users())
				if (auto *out = dyn_cast<PHINode>(u); out && out->getParent() == exit)
					ch.out = out;
			if (ch.out ? !at->hasNUses(2) : exit->getSinglePredecessor() != loop)
				return false;
			if (!ch.out) {
				ch.out = PHINode::Create(at->getType(), 1, "", exit->begin());
				at->replaceUsesWithIf(ch.out, [&](Use &u) {   // (not the sum's own phi, which in a loop of several blocks is outside `loop`)
					return u.getUser() != phi && cast<Instruction>(u.getUser())->getParent() != loop;
				});
				ch.out->addIncoming(at, loop);
			}
			break;
		}
		steps += ch.a.size();
		chains.push_back(std::move(ch));
	}
	SmallVector<SmallVector<Value *, 4>, 8> rows, cols;
	std::map<std::pair<size_t, size_t>, Chain *> tile;
	auto place = [](SmallVectorImpl<SmallVector<Value *, 4>> &list, const SmallVector<Value *, 4> &key) {
		const size_t at = find(list, key) - list.begin();
		if (at == list.size())
			list.push_back(key);
		return at;
	};
	for (Chain &ch : chains) {
		const size_t r = place(rows, ch.a), c = place(cols, ch.b);
		tile[{r, c}] = &ch;
	}
	const size_t depth = chains.empty() ? 0 : chains[0].a.size();
	if (steps != marks.size() || tile.size() != chains.size() || chains.empty() || rows.size() * cols.size() != chains.size() ||
	    any_of(chains, [&](const Chain &ch) { return ch.a.size() != depth; }))
		return false;

	LaneTables tables {k, fam.getResult<ScalarEvolutionAnalysis>(k), fam.getResult<UniformityInfoAnalysis>(k),
	                   fam.getResult<DominatorTreeAnalysis>(k), fam.getResult<LoopAnalysis>(k), {}, {}};
	IRBuilder<> b(k.getContext());
	Type *i32 = b.getInt32Ty(), *small = nullptr;
	// a lane's two elements of a tile as one dword of the type they were widened from; null when they were not
	auto narrow = [&](Value *v) -> Value * {
		Value *h[2];
		for (unsigned e = 0; e < 2; e++) {
			Value *x = findScalarElement(v, e);
			if (x && x->getType()->isFloatTy())
				x = isa<FPExtInst>(x) ? cast<FPExtInst>(x)->getOperand(0) : nullptr;
			if (!x || !(x->getType()->isHalfTy() || x->getType()->isBFloatTy()) || (small && small != x->getType()))
				return nullptr;
			small = x->getType();
			h[e] = x;
		}
		Value *p = b.CreateInsertElement(PoisonValue::get(FixedVectorType::get(small, 2)), h[0], uint64_t(0));
		return b.CreateBitCast(b.CreateInsertElement(p, h[1], uint64_t(1)), i32);
	};
	b.SetInsertPoint(k.getEntryBlock().getFirstInsertionPt());
	Value *lane = b.CreateIntrinsic(Intrinsic::amdgcn_mbcnt_lo, {}, {b.getInt32(-1), b.getInt32(0)});
	auto bit = [&](unsigned n) { return b.CreateICmpNE(b.CreateAnd(lane, 1u << n), b.getInt32(0)); };
	Value *const set[2] = {bit(0), bit(1)}, *const across = b.CreateXor(bit(4), bit(3));
	Value *const halves = b.CreateSelect(set[1], b.getInt32(0x03020706), b.getInt32(0x05040100));   // V_PERM_B32: bytes 0-3 own, 4-7 the other lane's

	// lanes that differ in bit n (0-2) swap: x of the other one, or `old` in the lanes the bank mask leaves out
	auto other = [&](Value *x, unsigned n, Value *old, unsigned banks) {
		return b.CreateIntrinsic(Intrinsic::amdgcn_update_dpp, {i32}, {old, x, b.getInt32(0x160 | 1u << n), b.getInt32(15), b.getInt32(banks), b.getFalse()});
	};
	// lane bit n and the bit that tells x0 from x1 change places (its own inverse)
	auto exchange = [&](Value *&x0, Value *&x1, unsigned n) {
		Value *y0, *y1;
		if (n == 2) {   // a bank of the bank mask is four lanes in a row (ISA 7.9): one move each
			y0 = other(x1, n, x0, 0xa);
			y1 = other(x0, n, x1, 0x5);
		} else {
			y0 = b.CreateSelect(set[n], other(x1, n, PoisonValue::get(i32), 15), x0);
			y1 = b.CreateSelect(set[n], x1, other(x0, n, PoisonValue::get(i32), 15));
		}
		x0 = y0;
		x1 = y1;
	};
	auto *f2 = FixedVectorType::get(b.getFloatTy(), 2), *f8 = FixedVectorType::get(b.getFloatTy(), 8);
	// C from Metal's layout (four tiles, t * 2 + u) to the units'
	auto toUnits = [&](ArrayRef<Value *> c) -> Value * {
		if (all_of(c, [](Value *v) { return isa<Constant>(v) && cast<Constant>(v)->isNullValue(); }))
			return Constant::getNullValue(f8);
		Value *x[8], *w = PoisonValue::get(FixedVectorType::get(i32, 8));
		for (unsigned i = 0; i < 8; i++)
			x[i] = b.CreateBitCast(b.CreateExtractElement(c[i / 2], uint64_t(i % 2)), i32);
		for (unsigned t = 0; t < 2; t++) {
			for (unsigned e = 0; e < 2; e++)
				exchange(x[t * 4 + e], x[t * 4 + 2 + e], 2);   // u and r1
			for (unsigned r1 = 0; r1 < 2; r1++)
				exchange(x[t * 4 + r1 * 2], x[t * 4 + r1 * 2 + 1], 1);   // c0 and r0
			for (unsigned r = 0; r < 4; r++)
				w = b.CreateInsertElement(w, x[t * 4 + r], uint64_t(r * 2 + t));
		}
		return b.CreateBitCast(w, f8);
	};
	auto fromUnits = [&](Value *w, MutableArrayRef<Value *> c) {
		for (unsigned t = 0; t < 2; t++) {
			Value *x[4];
			for (unsigned r = 0; r < 4; r++)
				x[r] = b.CreateBitCast(b.CreateExtractElement(w, uint64_t(r * 2 + t)), i32);
			for (unsigned r1 = 0; r1 < 2; r1++)
				exchange(x[r1 * 2], x[r1 * 2 + 1], 1);
			for (unsigned e = 0; e < 2; e++)
				exchange(x[e], x[2 + e], 2);
			for (unsigned u = 0; u < 2; u++) {
				Value *v = PoisonValue::get(f2);
				for (unsigned e = 0; e < 2; e++)
					v = b.CreateInsertElement(v, b.CreateBitCast(x[u * 2 + e], b.getFloatTy()), uint64_t(e));
				c[t * 2 + u] = v;
			}
		}
	};

	// Two tiles' step of A or B, loaded as the units take them: dword k1 in x. False: not plain loads whose addresses are known by lane.
	SmallVector<LoadInst *, 4> anchors;
	std::map<std::array<int64_t, 6>, Value *> laneOffsets;   // by the bytes each bit of the lane's number adds, and the index's width
	auto direct = [&](ArrayRef<Value *> tiles, bool isA, Value *(&x)[2]) {
		LoadInst *from[2][2], *first = nullptr, *last = nullptr;
		for (unsigned t = 0; t < 2; t++)
			for (unsigned e = 0; e < 2; e++) {
				Value *v = findScalarElement(tiles[t], e);
				if (auto *wide = dyn_cast_or_null<FPExtInst>(v))
					v = wide->getOperand(0);
				auto *l = dyn_cast_or_null<LoadInst>(v);
				if (!l || !l->isSimple() || !(l->getType()->isHalfTy() || l->getType()->isBFloatTy()) || (small && small != l->getType()) ||
				    (first && l->getParent() != first->getParent()))
					return false;
				small = l->getType();
				from[t][e] = l;
				first = !first || l->comesBefore(first) ? l : first;
				last = !last || last->comesBefore(l) ? l : last;
			}
		for (Instruction *i = first; i != last; i = i->getNextNode())   // all four at the place of the last
			if (i->mayWriteToMemory())
				return false;
		LoadInst *anchor = nullptr;
		std::array<int64_t, 32> own[2][2], base;
		auto fits = [&](LoadInst *a) {
			for (unsigned t = 0; t < 2; t++)
				for (unsigned e = 0; e < 2; e++)
					if (!tables.offsets(a, from[t][e], own[t][e]))
						return false;
			return tables.offsets(a, a, base);
		};
		for (LoadInst *a : anchors)
			if (a->getPointerAddressSpace() == first->getPointerAddressSpace() && tables.dt.dominates(a, last) && fits(a)) {
				anchor = a;
				break;
			}
		if (!anchor) {
			if (!fits(first))
				return false;
			anchors.push_back(anchor = first);
		}
		// where the element k0 of dword k1 of a lane in the units' layout is: which tile, element and lane of Metal's
		auto need = [&](unsigned l, unsigned k1, unsigned k0) {
			auto bitOf = [&](unsigned n) { return (l >> n) & 1; };
			return isA ? own[bitOf(0)][k0][bitOf(3) << 4 | bitOf(4) << 3 | (l & 6) | k1] : own[bitOf(2)][bitOf(1)][(l & 0x18) | k1 << 2 | k0 << 1 | bitOf(0)];
		};
		IRBuilder<> at(last);
		at.SetCurrentDebugLocation(DebugLoc());
		Type *index = k.getDataLayout().getIndexType(last->getPointerOperandType());
		// loads `t` at table[lane] bytes; null: not a sum over the bits of the lane's number
		auto read = [&](Type *t, const std::array<int64_t, 32> &table) -> Value * {
			std::array<int64_t, 6> by {};
			by[5] = index->getIntegerBitWidth();
			for (unsigned n = 0; n < 5; n++)
				by[n] = table[1u << n] - table[0];
			for (unsigned l = 0; l < 32; l++) {
				int64_t sum = table[0];
				for (unsigned n = 0; n < 5; n++)
					sum += (l >> n) & 1 ? by[n] : 0;
				if (sum != table[l])
					return nullptr;
			}
			Value *&off = laneOffsets[by];
			if (!off) {
				IRBuilder<> first(cast<Instruction>(across)->getParent()->getTerminator());
				Value *sum = first.getInt32(0);
				for (unsigned n = 0; n < 5; n++)
					sum = first.CreateAdd(sum, first.CreateMul(first.CreateAnd(first.CreateLShr(lane, n), 1), ConstantInt::getSigned(i32, by[n])));
				off = first.CreateSExt(sum, index);
			}
			Value *p = at.CreateGEP(at.getInt8Ty(), at.CreateGEP(at.getInt8Ty(), anchor->getPointerOperand(), off), ConstantInt::getSigned(index, table[0]));
			const uint32_t low = tables.se.getMinTrailingZeros(tables.address(from[0][0])[0]);
			return at.CreateAlignedLoad(t, p, Align(low >= 2 && t == i32 && all_of(table, [&](int64_t v) { return (v - table[0]) % 4 == 0; }) &&
			                                               (table[0] + base[0] - own[0][0][0]) % 4 == 0 ? 4 : 2));
		};
		for (unsigned k1 = 0; k1 < 2; k1++) {
			std::array<int64_t, 32> half[2], turned[2];
			for (unsigned l = 0; l < 32; l++)
				for (unsigned h = 0; h < 2; h++) {
					half[h][l] = need(l, k1, h) - base[l];
					turned[h][l] = need((l & ~2u) | h << 1, k1, (l >> 1) & 1) - base[l];
				}
			auto neighbours = [](const std::array<int64_t, 32> (&t)[2]) {
				for (unsigned l = 0; l < 32; l++)
					if (t[1][l] != t[0][l] + 2)
						return false;
				return true;
			};
			x[k1] = nullptr;
			if (neighbours(half))
				x[k1] = read(i32, half[0]);
			else if (neighbours(turned)) {   // k0 and lane bit 1 the wrong way round: one exchange with the lane two on
				if ((x[k1] = read(i32, turned[0]))) {
					Value *theirs = at.CreateIntrinsic(Intrinsic::amdgcn_update_dpp, {i32}, {PoisonValue::get(i32), x[k1], at.getInt32(0x162), at.getInt32(15),
					                                                                      at.getInt32(15), at.getFalse()});
					x[k1] = at.CreateIntrinsic(Intrinsic::amdgcn_perm, {}, {theirs, x[k1], halves});
				}
			}
			if (!x[k1]) {
				Value *lo = read(small, half[0]), *hi = lo ? read(small, half[1]) : nullptr;
				if (!hi)
					return false;
				lo = at.CreateInsertElement(PoisonValue::get(FixedVectorType::get(small, 2)), lo, uint64_t(0));
				x[k1] = at.CreateBitCast(at.CreateInsertElement(lo, hi, uint64_t(1)), i32);
			}
		}
		return loaded = true;
	};

	// A and B, two steps at a time (an odd last one with zeros)
	b.SetInsertPoint(spot);
	static const char *const directEnv = getenv("RDNA4_AIR2AMDGPU_WMMALOAD");   // 0: A and B loaded in Metal's layout, then rearranged
	const bool asIs = !directEnv || atoi(directEnv);
	auto gather = [&](SmallVectorImpl<SmallVector<Value *, 4>> &tiles, size_t at, size_t step, bool isA) -> Value * {
		Value *w = PoisonValue::get(FixedVectorType::get(i32, 4));
		for (unsigned s = 0; s < 2; s++) {
			Value *x[2] = {b.getInt32(0), b.getInt32(0)};
			if (asIs && step + s < depth && direct({tiles[at][step + s], tiles[std::min(at + 1, tiles.size() - 1)][step + s]}, isA, x)) {
				for (unsigned k1 = 0; k1 < 2; k1++)
					w = b.CreateInsertElement(w, x[k1], uint64_t(s * 2 + k1));
				continue;
			}
			x[0] = x[1] = b.getInt32(0);
			if (step + s < depth)
				for (unsigned t = 0; t < 2 && at + t < tiles.size(); t++)
					if (!(x[t] = narrow(tiles[at + t][step + s])))
						return nullptr;
			exchange(x[0], x[1], isA ? 0 : 2);   // A: t and k1; B: u and k1
			for (unsigned k1 = 0; k1 < 2; k1++) {
				if (isA) {   // lane bits 4 and 3 change places: the lanes where they differ read the other row
					Value *y = b.CreateIntrinsic(Intrinsic::amdgcn_permlanex16, {i32}, {PoisonValue::get(i32), x[k1], b.getInt32(0xfedcba98u),
					                                                                b.getInt32(0x76543210u), b.getTrue(), b.getFalse()});
					x[k1] = b.CreateSelect(across, y, x[k1]);
				} else {   // c0 and k0: the halves of lanes that differ in bit 1
					x[k1] = b.CreateIntrinsic(Intrinsic::amdgcn_perm, {}, {other(x[k1], 1, PoisonValue::get(i32), 15), x[k1], halves});
				}
				w = b.CreateInsertElement(w, x[k1], uint64_t(s * 2 + k1));
			}
		}
		return b.CreateBitCast(w, FixedVectorType::get(small->isHalfTy() ? small : b.getInt16Ty(), 8));   // (bfloat goes as i16)
	};
	std::map<std::pair<size_t, size_t>, Value *> as, bs;
	for (size_t step = 0; step < depth; step += 2) {
		for (size_t r = 0; r < rows.size(); r += 2)
			if (!(as[{r, step}] = gather(rows, r, step, true)))
				return false;
		for (size_t c = 0; c < cols.size(); c += 2)
			if (!(bs[{c, step}] = gather(cols, c, step, false)))
				return false;
	}
	const Intrinsic::ID wmma = small->isHalfTy() ? Intrinsic::amdgcn_wmma_f32_16x16x16_f16 : Intrinsic::amdgcn_wmma_f32_16x16x16_bf16;
	for (size_t r = 0; r < rows.size(); r += 2) {
		for (size_t c = 0; c < cols.size(); c += 2) {
			Chain *t[4] = {tile[{r, c}], tile[{r, c + 1}], tile[{r + 1, c}], tile[{r + 1, c + 1}]};   // (null: past an odd last row or column)
			auto product = [&](Value *d) {
				for (size_t step = 0; step < depth; step += 2)
					d = b.CreateIntrinsic(wmma, {f8, as[{r, step}]->getType()}, {as[{r, step}], bs[{c, step}], d});
				return d;
			};
			Value *result[4];
			if (straight) {
				Value *in[4];
				for (unsigned i = 0; i < 4; i++)
					in[i] = t[i] ? t[i]->from : Constant::getNullValue(f2);
				fromUnits(product(toUnits(in)), result);
				for (unsigned i = 0; i < 4; i++)
					if (t[i])
						t[i]->last->replaceAllUsesWith(result[i]);
				continue;
			}
			// the sums around the loop and out of it in the units' layout: converted where they come from other blocks, and after the loop
			auto carried = [&](PHINode *Chain::*which) {
				PHINode *like = t[0]->*which, *w = PHINode::Create(f8, like->getNumIncomingValues(), "", like->getIterator());
				for (BasicBlock *from : like->blocks()) {
					if (from == loop)
						continue;
					Value *in[4];
					for (unsigned i = 0; i < 4; i++)
						in[i] = t[i] ? (t[i]->*which)->getIncomingValueForBlock(from) : Constant::getNullValue(f2);
					b.SetInsertPoint(from->getTerminator());
					w->addIncoming(toUnits(in), from);
				}
				return w;
			};
			PHINode *in = carried(&Chain::in), *out = carried(&Chain::out);
			b.SetInsertPoint(loop->getTerminator());
			Value *d = product(in);
			in->addIncoming(d, loop);
			out->addIncoming(d, loop);
			b.SetInsertPoint(exit->getFirstInsertionPt());
			fromUnits(out, result);
			for (unsigned i = 0; i < 4; i++)
				if (t[i])
					t[i]->out->replaceAllUsesWith(result[i]);
		}
	}
	for (Chain &ch : chains) {
		if (straight)
			break;
		ch.out->eraseFromParent();
		ch.in->replaceAllUsesWith(PoisonValue::get(f2));
		ch.in->eraseFromParent();
	}
	for (CallInst *c : reverse(marks))
		c->eraseFromParent();
	return true;
}

// A short loop that fills or reads a local array of halves (or smaller) one element a turn (ggml's dequantize_q4_K: sixteen) is unrolled
// whole, so every index is a constant and the array becomes registers. Unrolled in part, the array became a vector written at an index known
// only at run time, which for such elements is a store to and a load from scratch memory. Arrays of 32-bit elements are left alone: the card
// indexes registers of those, and whole loops of them only spilled (ggml's mul_mv_mma: up to 1 KiB a lane).
static void unrollArrayLoops(Module &m, FunctionAnalysisManager &fam) {
	auto small = [](Type *t) {   // an array of 8- or 16-bit numbers
		while (t->isArrayTy() || (t->isStructTy() && t->getStructNumElements()))
			t = t->isArrayTy() ? t->getArrayElementType() : t->getStructElementType(0);
		const unsigned bits = t->getScalarSizeInBits();
		return bits >= 8 && bits < 32;
	};
	for (Function &f : m) {
		if (f.isDeclaration())
			continue;
		LoopInfo &li = fam.getResult<LoopAnalysis>(f);
		ScalarEvolution &se = fam.getResult<ScalarEvolutionAnalysis>(f);
		for (Loop *l : li.getLoopsInPreorder()) {
			const unsigned turns = l->isInnermost() ? se.getSmallConstantTripCount(l) : 0;
			if (turns < 2 || turns > 16)
				continue;
			const bool array = any_of(l->blocks(), [&](BasicBlock *bb) {
				return any_of(*bb, [&](Instruction &i) {
					auto *g = dyn_cast<GetElementPtrInst>(&i);
					auto *a = g ? dyn_cast<AllocaInst>(getUnderlyingObject(g)) : nullptr;
					return a && small(a->getAllocatedType()) && any_of(g->indices(), [&](Value *x) { return !l->isLoopInvariant(x); });
				});
			});
			if (array)
				addStringMetadataToLoop(l, "llvm.loop.unroll.full");
		}
	}
}

// An optimised kernel's marked multiplies: its loops on the matrix units where they fit, the rest as shuffles. False when none fitted.
static bool matrixUnits(Function &k, FunctionAnalysisManager &fam) {
	MapVector<BasicBlock *, SmallVector<CallInst *, 64>> marks;
	for (Instruction &i : instructions(k))
		if (auto *c = dyn_cast<CallInst>(&i); c && c->getCalledFunction() && c->getCalledFunction()->getName().starts_with(kMatrixMark))
			marks[c->getParent()].push_back(c);
	bool any = false, left = false, loaded = false;
	for (auto &[block, calls] : marks) {
		fam.invalidate(k, PreservedAnalyses::none());   // (of the blocks before)
		if (matrixUnitsLoop(calls, false, fam, loaded)) {
			any = true;
			continue;
		}
		// no such loop: each set of products that share operands or sums by itself
		EquivalenceClasses<Value *> sets;
		for (CallInst *c : calls)
			for (Value *v : {c->getArgOperand(0), c->getArgOperand(1), c->getArgOperand(2)})
				if (!isa<Constant>(v) && (v != c->getArgOperand(2) || is_contained(calls, v)))
					sets.unionSets(c, v);
				else
					sets.insert(c);
		MapVector<Value *, SmallVector<CallInst *, 64>> parts;
		for (CallInst *c : calls)
			parts[sets.getLeaderValue(c)].push_back(c);
		for (auto &[leader, part] : parts) {
			fam.invalidate(k, PreservedAnalyses::none());
			if (matrixUnitsLoop(part, true, fam, loaded)) {
				any = true;
				continue;
			}
			left = true;
			for (CallInst *c : part) {
				IRBuilder<> b(c);
				c->replaceAllUsesWith(matrixMultiplyAccumulate(b, c));
				c->eraseFromParent();
			}
		}
	}
	if (any && (left || loaded)) {
		FunctionPassManager tidy;
		tidy.addPass(EarlyCSEPass());
		tidy.addPass(InstCombinePass());
		tidy.run(k, fam);
	}
	return any;
}

// What AIR leaves in the inlined kernel that AMDGPU does not take, rewritten; the reason when something cannot be.
//  - AIR's constant address space (2) is AMDGPU's GDS: constant buffers become global memory (1) again.
//  - local arrays: AMDGPU's allocas live in address space 5 (private), seen through a flat pointer.
//  - air.* functions: LLVM intrinsics, fences and barriers, atomics.
// A Metal sampler as gfx12's sampler descriptor (S#, SQ_IMG_SAMP_WORD0-3), from AIR's packed constexpr sampler state (measured against the
// Metal compiler, 2026-10-22): address s [2:0], t [5:3], r [8:6] (0 zero/border, 1 edge, 2 repeat, 3 mirror), mag [10:9], min [12:11] (0
// nearest, 1 linear, 2 bicubic: bicubicSample, else as linear), mip
// [14:13] (0 none, 1 nearest, 2 linear), pixel coordinates [15], compare function [19:16] (MSL's order: 1 less .. 7 always, 8 never and
// the default), anisotropy [23:19] = 2n - 1, min / max LOD halves at [39:24] / [55:40], border colour [57:56],
// reduction [59:58] (0 the weighted average, 1 the minimum, 2 the maximum); in a second word `more` the LOD bias, a half.
static uint32_t lod48(uint16_t half) {   // a half's value as gfx12's 4.8 fixed LOD, clamped to [0, 15.996]
	const int e = (half >> 10) & 31, m = half & 1023;
	if ((half & 0x8000) || !e)
		return 0;
	const double v = (1.0 + m / 1024.0) * double(1u << e) / 32768.0;
	return v >= 15.996 ? 0xfff : static_cast<uint32_t>(v * 256 + 0.5);
}

// A constant int2 offset as the hardware takes it: x [5:0], y [13:8], 6-bit signed.
static uint32_t packedOffset(Constant *offset) {
	uint32_t packed = 0;
	for (unsigned i = 0; i < 2; i++)
		if (auto *e = dyn_cast_or_null<ConstantInt>(offset->getAggregateElement(i)))
			packed |= (static_cast<uint32_t>(e->getSExtValue()) & 0x3f) << (8 * i);
	return packed;
}

// A direction as the hardware's cube coordinates, as Mesa's ac_prepare_cube_coords: s, t = sc, tc / |ma| + 1.5 (cubema is twice the major
// axis) and the face (cubeid), of cube `slice` of an array (null: none) slice * 8 + cubeid.
static std::array<Value *, 3> cubeCoords(IRBuilder<> &b, Value *dir, Value *slice) {
	Type *ft = b.getFloatTy();
	Value *x = b.CreateExtractElement(dir, uint64_t(0)), *y = b.CreateExtractElement(dir, 1), *z = b.CreateExtractElement(dir, 2);
	Value *ma = b.CreateIntrinsic(Intrinsic::amdgcn_cubema, {}, {x, y, z});
	Value *invma = b.CreateFDiv(ConstantFP::get(ft, 1.0), b.CreateUnaryIntrinsic(Intrinsic::fabs, ma));
	Value *bias15 = ConstantFP::get(ft, 1.5);
	Value *sc = b.CreateFAdd(b.CreateFMul(b.CreateIntrinsic(Intrinsic::amdgcn_cubesc, {}, {x, y, z}), invma), bias15);
	Value *tc = b.CreateFAdd(b.CreateFMul(b.CreateIntrinsic(Intrinsic::amdgcn_cubetc, {}, {x, y, z}), invma), bias15);
	Value *face = b.CreateIntrinsic(Intrinsic::amdgcn_cubeid, {}, {x, y, z});
	if (slice)
		face = b.CreateFAdd(b.CreateFMul(b.CreateUIToFP(slice, ft), ConstantFP::get(ft, 8.0)), face);
	return {sc, tc, face};
}

// How the face coordinates (cubeCoords) of direction `dir` change with it by `d`: with s = sc / |2 ma|, ds = (dsc - 2 dma s) / |2 ma|, the
// derivatives' own components picked and signed as the direction's are (Mesa's ac_nir_lower_tex_coords.c does the same).
static SmallVector<Value *, 2> cubeSlope(IRBuilder<> &b, Value *dir, Value *d) {
	Type *ft = b.getFloatTy();
	Value *v[3], *g[3], *one = ConstantFP::get(ft, 1.0), *zero = Constant::getNullValue(ft);
	for (uint64_t i = 0; i < 3; i++)
		v[i] = b.CreateExtractElement(dir, i), g[i] = b.CreateExtractElement(d, i);
	Value *ma = b.CreateIntrinsic(Intrinsic::amdgcn_cubema, {}, {v[0], v[1], v[2]}), *face = b.CreateIntrinsic(Intrinsic::amdgcn_cubeid, {}, {v[0], v[1], v[2]});
	Value *scale = b.CreateFDiv(one, b.CreateUnaryIntrinsic(Intrinsic::fabs, ma)), *sign = b.CreateSelect(b.CreateFCmpOGE(ma, zero), one, b.CreateFNeg(one));
	Value *isZ = b.CreateFCmpOGE(face, ConstantFP::get(ft, 4.0)), *isY = b.CreateAnd(b.CreateFCmpOGE(face, ConstantFP::get(ft, 2.0)), b.CreateNot(isZ));
	auto pick = [&](Value *x, Value *y, Value *z) { return b.CreateSelect(isZ, z, b.CreateSelect(isY, y, x)); };   // by the major axis
	Value *s = b.CreateFMul(b.CreateIntrinsic(Intrinsic::amdgcn_cubesc, {}, {v[0], v[1], v[2]}), scale);
	Value *t = b.CreateFMul(b.CreateIntrinsic(Intrinsic::amdgcn_cubetc, {}, {v[0], v[1], v[2]}), scale);
	Value *ds = pick(b.CreateFNeg(b.CreateFMul(sign, g[2])), g[0], b.CreateFMul(sign, g[0]));
	Value *dt = pick(b.CreateFNeg(g[1]), b.CreateFMul(sign, g[2]), b.CreateFNeg(g[1]));
	Value *grow = b.CreateFMul(b.CreateFMul(pick(g[0], g[1], g[2]), sign), ConstantFP::get(ft, 2.0));   // how |2 ma| does
	return {b.CreateFMul(b.CreateFSub(ds, b.CreateFMul(grow, s)), scale), b.CreateFMul(b.CreateFSub(dt, b.CreateFMul(grow, t)), scale)};
}

// A fine derivative inside the pixel quad (lanes 0 1 / 2 3 in raster order): x = lane | 1 - lane & ~1, y = lane | 2 - lane & ~2, through DPP
// quad_perm in whole-quad mode
static Value *quadSlope(IRBuilder<> &b, Value *x, bool dy) {
	Type *t = x->getType(), *i32 = b.getInt32Ty(), *f32 = b.getFloatTy();
	Value *f = b.CreateBitCast(t->isHalfTy() ? b.CreateFPExt(x, f32) : x, i32);
	auto lane = [&](uint32_t perm) {
		return b.CreateBitCast(b.CreateIntrinsic(Intrinsic::amdgcn_update_dpp, {i32}, {PoisonValue::get(i32), f, b.getInt32(perm), b.getInt32(15), b.getInt32(15), b.getFalse()}), f32);
	};
	Value *d = b.CreateFSub(lane(dy ? 0xee : 0xf5), lane(dy ? 0x44 : 0xa0));   // quad_perm (2,3,2,3)-(0,1,0,1), (1,1,3,3)-(0,0,2,2)
	d = b.CreateIntrinsic(Intrinsic::amdgcn_wqm, {f32}, {d});
	return t->isHalfTy() ? b.CreateFPTrunc(d, t) : d;
}

// Any call on a texture whose T# is the hardware's own (the native driver's: its mip chains, 1D images, arrays and cubes), by the pattern all
// of AIR's texture calls follow, as the image intrinsic of that name: what the cases in translate() written for one call each leave.
// `name`: without "air."; operands: texture, [sampler], [i32: a depth texture's], coordinates, [cube face of a read or write], [array slice],
// then what the operation takes. False: a form not known. `r`: its result, null for a write.
static bool imageCall(IRBuilder<> &b, CallInst *c, StringRef name, bool quads, function_ref<Value *(unsigned operand, unsigned dwords)> descriptor,
                      function_ref<Value *(Value *)> wrapTexel, Value *&r) {
	enum { Sample, Gather, Lod, Read, Write, Atomic } what;
	StringRef s = name, atomic;
	bool compare = false, unclamped = false;
	if (s.consume_front("sample_compare_") || s.consume_front("sample_"))
		what = Sample, compare = name.starts_with("sample_compare_");
	else if (s.consume_front("gather_compare_") || s.consume_front("gather_"))
		what = Gather, compare = name.starts_with("gather_compare_");
	else if (s.consume_front("calculate_clamped_lod_") || s.consume_front("calculate_unclamped_lod_"))
		what = Lod, unclamped = name.starts_with("calculate_un");
	else if (s.consume_front("read_"))
		what = Read;
	else if (s.consume_front("write_"))
		what = Write;
	else if (s.consume_front("atomic_") && s.contains("_explicit_")) {
		what = Atomic;
		std::tie(atomic, s) = s.split("_explicit_");
	} else
		return false;
	const bool depth = s.consume_front("depth_");
	if (!depth && !s.consume_front("texture_"))
		return false;
	std::string shape = s.take_until([](char ch) { return ch == '.'; }).str();   // "2d_array_grad"
	const StringRef texel = s.drop_front(shape.size());                          // ".u.v4i32"
	const bool isSigned = texel.contains(".s."), isFloat = !isSigned && !texel.contains(".u.");
	const bool wide = texel.contains(".v4i64");   // texture<ulong> over RG32Uint: one value of 64 bits, its low half in red
	auto strip = [&](StringRef end) {
		if (!StringRef(shape).ends_with(end))
			return false;
		shape.resize(shape.size() - end.size());
		return true;
	};
	const bool grad = strip("_grad"), array = strip("_array"), ms = strip("_ms");
	const bool cube = shape == "cube", buffer = shape == "buffer_1d";
	const unsigned dims = buffer || shape == "1d" ? 1 : shape == "2d" || cube ? 2 : shape == "3d" ? 3 : 0;   // of a texel's place in a slice
	const bool sampled = what == Sample || what == Gather || what == Lod;
	if (!dims || (sampled && (ms || buffer || wide)) || (what == Gather && dims != 2))
		return false;

	unsigned at = 1;
	auto take = [&](auto fits) -> Value * { return at < c->arg_size() && fits(c->getArgOperand(at)->getType()) ? c->getArgOperand(at++) : nullptr; };
	auto isInt = [](Type *t) { return t->isIntegerTy(); };
	auto isFlag = [](Type *t) { return t->isIntegerTy(1); };
	auto isReal = [](Type *t) { return t->isFloatTy(); };
	auto isPointer = [](Type *t) { return t->isPointerTy(); };
	auto isVector = [](unsigned n, bool real) {
		return [=](Type *t) {
			return n == 1 ? (real ? t->isFloatTy() : t->isIntegerTy())
			              : isa<FixedVectorType>(t) && cast<FixedVectorType>(t)->getNumElements() == n && t->getScalarType()->isFloatTy() == real &&
			                    t->isIntOrIntVectorTy() != real;
		};
	};
	auto element = [&](Value *v, unsigned i) { return v->getType()->isVectorTy() ? b.CreateExtractElement(v, uint64_t(i)) : v; };
	Type *ft = b.getFloatTy(), *it = b.getInt32Ty(), *v4f = FixedVectorType::get(ft, 4), *v4i = FixedVectorType::get(it, 4);
	const unsigned samplerAt = at;
	const bool sampler = take(isPointer);   // (a read's, in some AIR: not used, but then an offset comes too)
	if (sampled && !sampler)
		return false;
	if (depth && what != Lod && !take(isInt))
		return false;
	Value *t = descriptor(0, 8), *rounding = b.getInt32(0);

	if (!sampled) {
		Value *stored = what == Atomic && atomic == "store" ? take(isVector(4, false)) : nullptr;   // (before the place)
		Value *xy = take(isVector(dims, false)), *face = cube ? take(isInt) : nullptr, *slice = array ? take(isInt) : nullptr;
		if (!xy || (cube && !face) || (array && !slice))
			return false;
		SmallVector<Value *, 6> coords;
		for (unsigned i = 0; i < dims; i++)
			coords.push_back(b.CreateZExtOrTrunc(element(xy, i), it));
		// a constant or run-time offset, added (a read's comes with its sampler, but in 1D the sampler comes alone)
		const bool offsets = !cube && !ms && !buffer &&
		                     (what == Read ? sampler && c->arg_size() - at > 2 : what == Atomic && at < c->arg_size() && (atomic == "load" || stored ? c->arg_size() - at > 2 : c->getArgOperand(at)->getType()->isIntOrIntVectorTy() && !isVector(4, false)(c->getArgOperand(at)->getType())));
		if (offsets) {
			Value *offset = take(isVector(dims, false));
			if (!offset)
				return false;
			for (unsigned i = 0; i < dims; i++)
				coords[i] = b.CreateAdd(coords[i], b.CreateSExtOrTrunc(element(offset, i), it));
		}
		if (buffer)   // rows of 16384 texels (read_texture_buffer_1d in translate())
			coords = {b.CreateAnd(coords[0], 16383), b.CreateLShr(coords[0], 14)};
		if (slice || face) {
			Value *layer = b.CreateZExtOrTrunc(slice ? slice : face, it);
			if (slice && face)
				layer = b.CreateAdd(b.CreateMul(layer, b.getInt32(6)), b.CreateZExtOrTrunc(face, it));
			coords.push_back(layer);
		}
		if (cube)   // its faces as an array's slices: the T#'s type 2D_ARRAY (word 3 [31:28])
			t = b.CreateInsertElement(t, b.CreateOr(b.CreateAnd(b.CreateExtractElement(t, 3), 0x0fffffff), b.getInt32(13u << 28)), uint64_t(3));
		const std::string dim = ms ? array ? "2darraymsaa" : "2dmsaa" : buffer ? "2d" : cube ? "2darray" : shape + (array ? "array" : "");
		SmallVector<Value *, 12> args;
		if (stored) {   // (relaxed as Metal's texture atomics are: an ordinary store)
			args = {b.CreateBitCast(b.CreateZExtOrTrunc(stored, v4i), v4f), b.getInt32(15)};
			args.append(coords);
			args.append({t, rounding, rounding});
			const Intrinsic::ID id = Intrinsic::lookupIntrinsicID("llvm.amdgcn.image.store." + dim);
			if (!id || !stored->getType()->getScalarType()->isIntegerTy(32))
				return false;
			b.CreateIntrinsic(b.getVoidTy(), id, args);
			return true;
		}
		if (what == Atomic && atomic == "compare_exchange_weak") {   // (..., what is expected there and gets what was, the new value, ...): whether it was
			Value *expected = take(isPointer), *value = take(isVector(4, false));
			const Intrinsic::ID id = Intrinsic::lookupIntrinsicID("llvm.amdgcn.image.atomic.cmpswap." + dim);
			if (!expected || !value || !id || !value->getType()->getScalarType()->isIntegerTy(32))
				return false;
			Value *want = b.CreateLoad(it, expected);
			args = {b.CreateExtractElement(value, uint64_t(0)), want};
			args.append(coords);
			args.append({t, rounding, rounding});
			Value *old = b.CreateIntrinsic(it, id, args);
			b.CreateStore(b.CreateInsertElement(ConstantVector::get({b.getInt32(0), b.getInt32(0), b.getInt32(0), b.getInt32(1)}), old, uint64_t(0)), expected);
			r = b.CreateICmpEQ(old, want);
			return true;
		}
		if (what == Atomic && wide && (atomic == "min" || atomic == "max")) {
			Value *value = take(isVector(4, false));
			const Intrinsic::ID id = Intrinsic::lookupIntrinsicID("llvm.amdgcn.image.atomic.u" + atomic.str() + "." + dim);
			if (!value || !id)
				return false;
			args = {b.CreateExtractElement(value, uint64_t(0))};
			args.append(coords);
			args.append({t, rounding, rounding});
			b.CreateIntrinsic(b.getInt64Ty(), id, args);
			return true;
		}
		if (what == Atomic) {
			const std::string op = atomic == "exchange" ? "swap" : atomic == "load" ? "" : StringSwitch<StringRef>(atomic)
			    .Case("fetch_add", "add").Case("fetch_sub", "sub").Case("fetch_and", "and").Case("fetch_or", "or").Case("fetch_xor", "xor")
			    .Case("fetch_min", isSigned ? "smin" : "umin").Case("fetch_max", isSigned ? "smax" : "umax").Default("?").str();
			auto *vt = dyn_cast<FixedVectorType>(c->getType());
			if (!vt || !vt->getElementType()->isIntegerTy(32))
				return false;
			Value *old;
			if (op.empty()) {
				args = {b.getInt32(1)};
				args.append(coords);
				args.append({t, rounding, rounding});
				const Intrinsic::ID id = Intrinsic::lookupIntrinsicID("llvm.amdgcn.image.load." + dim);
				if (!id)
					return false;
				old = b.CreateBitCast(b.CreateIntrinsic(ft, id, args), it);
			} else {
				Value *value = take(isVector(4, false));
				const Intrinsic::ID id = Intrinsic::lookupIntrinsicID("llvm.amdgcn.image.atomic." + op + "." + dim);
				if (!value || !id)
					return false;
				args = {b.CreateExtractElement(value, uint64_t(0))};
				args.append(coords);
				args.append({t, rounding, rounding});
				old = b.CreateIntrinsic(it, id, args);
			}
			r = b.CreateInsertElement(ConstantVector::get({b.getInt32(0), b.getInt32(0), b.getInt32(0), b.getInt32(1)}), old, uint64_t(0));   // (as a read's)
			return true;
		}
		Value *value = nullptr;
		if (what == Write) {
			if (!(value = take([](Type *t) { return isa<FixedVectorType>(t) && cast<FixedVectorType>(t)->getNumElements() == 4; })))
				return false;
			// (an integer texel as the bits of a float4: the intrinsic takes float data only)
			if (wide)
				value = b.CreateShuffleVector(b.CreateBitCast(value, FixedVectorType::get(it, 8)), ArrayRef<int>{0, 1, 2, 3});
			value = isFloat ? b.CreateFPCast(value, v4f) : b.CreateBitCast(b.CreateIntCast(value, v4i, isSigned), v4f);
			args.push_back(value);
		}
		args.push_back(b.getInt32(depth ? 1 : 15));
		args.append(coords);
		Value *lod = buffer ? nullptr : take(isInt);   // (a multisampled texture's: the sample)
		const bool mip = lod && !ms && !match(lod, m_Zero());
		if (mip || ms)
			args.push_back(lod ? b.CreateZExtOrTrunc(lod, it) : b.getInt32(0));
		args.append({t, rounding, rounding});
		const Intrinsic::ID id = Intrinsic::lookupIntrinsicID(std::string("llvm.amdgcn.image.") + (what == Write ? "store." : "load.") + (mip ? "mip." : "") + dim);
		if (!id)
			return false;
		if (what == Write) {
			b.CreateIntrinsic(b.getVoidTy(), id, args);
			return true;
		}
		r = b.CreateIntrinsic(depth ? ft : v4f, id, args);
	} else {
		const unsigned comps = cube ? 3 : dims;
		Value *xy = take(isVector(comps, true)), *slice = array && what != Lod ? take(isInt) : nullptr, *ref = compare ? take(isReal) : nullptr;
		if (!xy || (array && what != Lod && !slice) || (compare && !ref))
			return false;
		Value *d[2] = {}, *offset = nullptr, *level = nullptr, *value = nullptr, *minLod = nullptr;
		if (grad && (!(d[0] = take(isVector(comps, true))) || !(d[1] = take(isVector(comps, true))) || !(minLod = take(isReal))))
			return false;
		if (what != Lod && !cube && (!take(isFlag) || !(offset = take(isVector(dims, false)))))
			return false;
		if (what == Sample && !grad) {
			if (!(level = take(isFlag)) || !(value = take(isReal)) || !isa<ConstantInt>(level))
				return false;
			minLod = take(isReal);   // (older AIR: none)
		}
		SmallVector<Value *, 6> coords, slopes;
		if (cube) {
			const auto [sc, tc, side] = cubeCoords(b, xy, slice);
			coords = {sc, tc, side};
			for (unsigned i = 0; grad && i < 2; i++)
				slopes.append(cubeSlope(b, xy, d[i]));
		} else {
			for (unsigned i = 0; i < dims; i++)
				coords.push_back(element(xy, i));
			for (unsigned i = 0; grad && i < 2; i++)
				for (unsigned k = 0; k < dims; k++)
					slopes.push_back(element(d[i], k));
			if (array)
				coords.push_back(slice ? b.CreateUIToFP(slice, ft) : Constant::getNullValue(ft));
		}
		const std::string dim = shape + (array && !cube ? "array" : "");
		Value *sm = descriptor(samplerAt, 4);
		SmallVector<Value *, 16> args;
		std::string op;
		if (what == Lod) {
			if (!quads) {   // (no derivatives: a kernel's answer is undefined)
				r = Constant::getNullValue(c->getType());
				return true;
			}
			op = "getlod";
			args = {b.getInt32(unclamped ? 2 : 1)};
			args.append(coords);
		} else {
			Value *packed = nullptr;   // x [5:0], y [13:8], z [21:16], 6-bit signed
			if (offset && !match(offset, m_Zero())) {
				packed = b.getInt32(0);
				for (unsigned i = 0; i < dims; i++)
					packed = b.CreateOr(packed, b.CreateShl(b.CreateAnd(b.CreateSExtOrTrunc(element(offset, i), it), 0x3f), 8 * i));
			}
			unsigned mask = depth ? 1 : 15;
			const char *mode = "";
			bool clamp = false;
			if (what == Gather) {
				if (!depth) {
					auto *component = dyn_cast_or_null<ConstantInt>(take(isInt));
					if (!component || component->getZExtValue() > 3)
						return false;
					mask = 1u << component->getZExtValue();
				}
				mode = ".lz";
			} else {
				clamp = minLod && !match(minLod, m_AnyZeroFP());
				const bool lod = !grad && cast<ConstantInt>(level)->isOne();
				if (!grad && (lod || !quads)) {   // no derivatives outside a fragment shader: an implicit LOD (and a bias) there is level 0
					if (!lod)
						value = Constant::getNullValue(ft);
					if (clamp)
						value = b.CreateBinaryIntrinsic(Intrinsic::maxnum, value, minLod);
					clamp = false;
					mode = match(value, m_AnyZeroFP()) ? ".lz" : ".l";
				} else
					mode = grad ? ".d" : match(value, m_AnyZeroFP()) ? "" : ".b";
			}
			op = std::string(what == Gather ? "gather4" : "sample") + (compare ? ".c" : "") + mode + (clamp ? ".cl" : "") + (packed ? ".o" : "");
			args = {b.getInt32(mask)};
			if (packed)
				args.push_back(packed);
			if (StringRef(mode) == ".b")
				args.push_back(value);
			if (compare)
				args.push_back(ref);
			args.append(slopes);
			args.append(coords);
			if (StringRef(mode) == ".l")
				args.push_back(value);
			if (clamp)
				args.push_back(minLod);
		}
		args.append({t, sm, b.getFalse(), rounding, rounding});
		const Intrinsic::ID id = Intrinsic::lookupIntrinsicID("llvm.amdgcn.image." + op + "." + dim);
		if (!id)
			return false;
		r = b.CreateIntrinsic(what == Lod || (depth && what == Sample) ? ft : v4f, id, args);
		if (what == Lod && unclamped) {   // the hardware says 0 for coordinates that are the same in the whole quad (Mesa: lower_lod_zero_width)
			Value *still = b.getTrue();
			for (unsigned i = 0; i < comps; i++)
				for (const bool dy : {false, true})
					still = b.CreateAnd(still, b.CreateFCmpOEQ(quadSlope(b, element(xy, i), dy), ConstantFP::get(ft, 0)));
			r = b.CreateSelect(still, ConstantFP::get(ft, -128), r);   // (as Apple's GPUs)
		}
		if (what == Lod)
			return true;
	}
	Type *want = c->getType()->isStructTy() ? cast<StructType>(c->getType())->getElementType(0) : c->getType();
	if (wide) {
		Value *x = b.CreateExtractElement(b.CreateBitCast(r, FixedVectorType::get(b.getInt64Ty(), 2)), uint64_t(0));
		r = wrapTexel(b.CreateInsertElement(ConstantVector::get({b.getInt64(0), b.getInt64(0), b.getInt64(0), b.getInt64(1)}), x, uint64_t(0)));
		return true;
	}
	r = wrapTexel(want->isIntOrIntVectorTy() ? b.CreateIntCast(b.CreateBitCast(r, v4i), want, isSigned) : b.CreateFPCast(r, want));
	return true;
}

// An explicit LOD as the sampler `sm` (its S#) takes it, for levels each sampled as an image of its own, where the hardware's clamps and mip
// filter see one level: clamped to MIN_LOD and MAX_LOD (word 1, [12:0] and [25:13], in 256ths), then rounded for a nearest mip filter
// (word 2, [27:26]: 1). ponytail: without a mip filter it keeps its level, as before
static Value *samplerLod(IRBuilder<> &b, Value *sm, Value *lod) {
	Type *ft = b.getFloatTy();
	auto clamp = [&](unsigned shift) {
		Value *bits = b.CreateAnd(b.CreateLShr(b.CreateExtractElement(sm, uint64_t(1)), shift), b.getInt32(0x1fff));
		return b.CreateFMul(b.CreateUIToFP(bits, ft), ConstantFP::get(ft, 1.0 / 256));
	};
	lod = b.CreateBinaryIntrinsic(Intrinsic::minnum, b.CreateBinaryIntrinsic(Intrinsic::maxnum, lod, clamp(0)), clamp(13));
	Value *filter = b.CreateAnd(b.CreateLShr(b.CreateExtractElement(sm, uint64_t(2)), 26), b.getInt32(3));
	return b.CreateSelect(b.CreateICmpEQ(filter, b.getInt32(1)), b.CreateUnaryIntrinsic(Intrinsic::floor, b.CreateFAdd(lod, ConstantFP::get(ft, 0.5))), lod);
}
static Constant *airSampler(LLVMContext &ctx, uint64_t st, uint64_t more = 0) {
	static const uint32_t clamp[4] = {6, 2, 0, 1};   // zero -> CLAMP_BORDER, edge -> CLAMP_LAST_TEXEL, repeat -> WRAP, mirror -> MIRROR
	// less, less_equal, greater, greater_equal, equal, not_equal, always, never -> SQ_TEX_DEPTH_COMPARE
	static const uint32_t compare[16] = {0, 1, 3, 4, 6, 2, 5, 7, 0};
	const uint32_t aniso = ((st >> 19) & 31) / 2 + 1, ratio = aniso >= 16 ? 4 : aniso >= 8 ? 3 : aniso >= 4 ? 2 : aniso >= 2 ? 1 : 0;
	APFloat half(APFloat::IEEEhalf(), APInt(16, more & 0xffff));
	bool lost;
	half.convert(APFloat::IEEEdouble(), APFloat::rmNearestTiesToEven, &lost);
	const uint32_t bias = static_cast<uint32_t>(static_cast<int>(std::clamp(half.convertToDouble(), -32.0, 31.0) * 256)) & 0x3fff;   // LOD_BIAS
	const uint32_t w[4] = {
		clamp[st & 3] | clamp[(st >> 3) & 3] << 3 | clamp[(st >> 6) & 3] << 6 | ratio << 9 | ratio >> 1 << 16 | ratio << 21 | compare[(st >> 16) & 15] << 12 |
			uint32_t((st >> 15) & 1) << 15 | (st >> 9 & 15 || ratio ? 0 : 1u << 27) | uint32_t((st >> 58) & 3) << 29,   // TRUNC_COORD, FILTER_MODE
		lod48(uint16_t(st >> 24)) | lod48(uint16_t(st >> 40)) << 13,
		bias | uint32_t(((st >> 9) & 3) != 0) << 20 | uint32_t(((st >> 11) & 3) != 0) << 22 | uint32_t((st >> 13) & 3) << 26 | (ratio ? 2u << 20 | 2u << 22 : 0),   // XY filters ANISO_*
		uint32_t((st >> 56) & 3) << 30};   // BORDER_COLOR_TYPE: 0 transparent black, 1 opaque black, 2 opaque white
	Type *i32 = Type::getInt32Ty(ctx);
	return ConstantVector::get({ConstantInt::get(i32, w[0]), ConstantInt::get(i32, w[1]), ConstantInt::get(i32, w[2]), ConstantInt::get(i32, w[3])});
}

// `t` with AIR's constant address space (2) replaced by the global one in pointers inside structs, arrays and vectors as well: CoreImage
// carries a texture and its sampler in a struct (coreimage::Sampler), whose pointer fields must change with the values put into them, or
// insertvalue and extractvalue no longer match (ci_lanczosDown2: "the retargeted module does not verify", blank app icons).
static Type *globalType(Type *t, std::map<Type *, Type *> &done) {
	if (auto it = done.find(t); it != done.end())
		return it->second;

	Type *r = t;

	if (t->isPointerTy() && t->getPointerAddressSpace() == 2) {
		r = PointerType::get(t->getContext(), 4);
	} else if (auto *st = dyn_cast<StructType>(t); st && !st->isOpaque()) {
		SmallVector<Type *, 8> el;
		bool changed = false;

		for (Type *e : st->elements()) {
			el.push_back(globalType(e, done));
			changed |= el.back() != e;
		}

		if (changed)
			r = st->isLiteral() ? StructType::get(t->getContext(), el, st->isPacked())
			                    : StructType::create(t->getContext(), el, (st->getName() + ".global").str(), st->isPacked());
	} else if (auto *at = dyn_cast<ArrayType>(t)) {
		Type *e = globalType(at->getElementType(), done);

		r = e != at->getElementType() ? ArrayType::get(e, at->getNumElements()) : t;
	} else if (auto *vt = dyn_cast<FixedVectorType>(t)) {
		Type *e = globalType(vt->getElementType(), done);

		r = e != vt->getElementType() ? FixedVectorType::get(e, vt->getNumElements()) : t;
	}

	done[t] = r;

	return r;
}

// Whether nothing writes to the global at `v`, as far as its address is followed: a load, a comparison, a place to keep the address in are fine.
static bool neverWritten(const Value &v, SmallPtrSetImpl<const Value *> &seen) {
	return all_of(v.users(), [&](const User *u) {
		if (isa<GEPOperator>(u) || isa<SelectInst>(u) || isa<PHINode>(u))
			return !seen.insert(u).second || neverWritten(*u, seen);
		const auto *s = dyn_cast<StoreInst>(u);
		return isa<LoadInst>(u) || isa<ICmpInst>(u) || isa<InsertValueInst>(u) || isa<ConstantAggregate>(u) || (s && s->getPointerOperand() != &v);
	});
}

// Constant tables (an initialized global in AIR's constant address space: kitty's quad corners through AppleMetalOpenGLRenderer,
// 2026-11-12): each load from one becomes the value, chosen by the index with selects when one index is not constant. A graphics
// shader's code is copied out of its object without data or relocations, so a table cannot stay in memory. Up to 64 entries, in a shader
// also by several such indices (SPIRV-Cross's arrays of arrays); any other use stays (true) and is refused below.
static bool lowerTables(Function &k) {
	const DataLayout &dl = k.getParent()->getDataLayout();
	SmallVector<GlobalVariable *, 4> tables;

	for (GlobalVariable &g : k.getParent()->globals())
		if (g.getAddressSpace() == 2 && g.hasInitializer()) {
			// one the compiler did not mark constant is one all the same when this module alone sees it and only loads it: Metal's
			// __metal_implicit_attr_int_expr, an attribute's value from function constants (MPS's depthwise convolution, Geekbench)
			SmallPtrSet<const Value *, 8> seen;
			if (!g.isConstant() && g.hasLocalLinkage() && !g.isExternallyInitialized() && neverWritten(g, seen))
				g.setConstant(true);
			if (g.isConstant())
				tables.push_back(&g);
		}
	for (GlobalVariable *g : tables) {
		convertUsersOfConstantsToInstructions({g}, &k);

		SmallVector<Instruction *, 8> gone;
		const SmallVector<User *, 8> users(g->users());

		for (User *u : users) {
			auto *gep = dyn_cast<GetElementPtrInst>(u);
			auto *direct = dyn_cast<LoadInst>(u);

			if ((gep ? gep->getFunction() : direct ? direct->getFunction() : nullptr) != &k)
				continue;

			// the dynamic indices, if any: one at most in a kernel
			SmallVector<unsigned, 2> dynamicAt;
			bool ok = true;

			if (gep)
				for (unsigned i = 1; i < gep->getNumOperands(); i++)
					if (!isa<ConstantInt>(gep->getOperand(i)))
						dynamicAt.push_back(i);
			ok = dynamicAt.size() < 2 || k.getCallingConv() != CallingConv::AMDGPU_KERNEL;

			const SmallVector<User *, 8> loads(gep ? SmallVector<User *, 8>(gep->users()) : SmallVector<User *, 8>{direct});

			for (User *lu : loads)
				ok = ok && isa<LoadInst>(lu) && cast<LoadInst>(lu)->getPointerOperand() == (gep ? static_cast<Value *>(gep) : g);

			// the elements a dynamic index chooses among: the array it indexes
			SmallVector<uint64_t, 2> counts;
			uint64_t all = 1;

			for (unsigned at : dynamicAt) {
				uint64_t n = 0;
				if (at == 1) {
					// the index steps over the pointer itself (what the function pipeline of S8 leaves: getelementptr [4 x i8], @table, i): the
					// entries are the table's size over the step. (Taken as an index into the step's own array it chose among 4 of 16 entries:
					// iq4_nl, mxfp4, iq4_xs, nvfp4 wrong under S8.)
					const uint64_t step = dl.getTypeAllocSize(gep->getSourceElementType()), whole = dl.getTypeAllocSize(g->getValueType());

					n = step && whole % step == 0 ? whole / step : 0;
					ok &= n && n <= 64;
				} else {
					SmallVector<Value *, 4> head(gep->idx_begin(), gep->idx_begin() + (at - 1));
					auto *array = dyn_cast<ArrayType>(GetElementPtrInst::getIndexedType(gep->getSourceElementType(), head));

					n = array ? array->getNumElements() : 0;
					ok &= n && n <= 256;
				}
				counts.push_back(n);
				all *= n;
			}
			if (!ok || (counts.size() > 1 && all > 64))
				continue;

			for (User *lu : loads) {
				auto *l = cast<LoadInst>(lu);
				IRBuilder<> b(l);
				SmallVector<uint64_t, 2> chosen(counts.size());
				std::function<Value *(unsigned)> entry = [&](unsigned d) -> Value * {   // the one at chosen[0 .. d - 1] and the indices after
					if (d < counts.size()) {
						Value *index = gep->getOperand(dynamicAt[d]), *v = nullptr;
						for (uint64_t i = counts[d]; i-- > 0;) {
							chosen[d] = i;
							Value *e = entry(d + 1);
							if (!e)
								return nullptr;
							v = v ? b.CreateSelect(b.CreateICmpEQ(index, ConstantInt::get(index->getType(), i)), e, v) : e;
						}
						return v;
					}
					if (!gep)
						return ConstantFoldLoadFromConstPtr(g, l->getType(), dl);

					SmallVector<Constant *, 4> idx;

					for (Use &o : gep->indices())
						idx.push_back(dyn_cast<Constant>(o.get()));
					for (unsigned k = 0; k < counts.size(); k++)
						idx[dynamicAt[k] - 1] = ConstantInt::get(gep->getOperand(dynamicAt[k])->getType(), chosen[k]);
					return ConstantFoldLoadFromConstPtr(ConstantExpr::getGetElementPtr(gep->getSourceElementType(), g, idx), l->getType(), dl);
				};
				Value *v = entry(0);

				if (!v)
					continue;
				l->replaceAllUsesWith(v);
				gone.push_back(l);
			}
		}
		for (Instruction *i : gone)
			i->eraseFromParent();

		SmallVector<Instruction *, 8> deadGeps;   // the loads were all they had
		for (User *u : SmallVector<User *, 8>(g->users()))
			if (auto *gep = dyn_cast<GetElementPtrInst>(u); gep && gep->use_empty() && gep->getFunction() == &k)
				deadGeps.push_back(gep);
		for (Instruction *i : deadGeps)
			i->eraseFromParent();
	}
	return any_of(tables, [&](GlobalVariable *g) {
		return any_of(g->users(), [&](User *u) { return isa<Instruction>(u) && cast<Instruction>(u)->getFunction() == &k; });
	});
}

// What tables lowerTables() leaves in a kernel (not a shader), read from memory: a kernel is loaded with its object's data, reached from its
// code (codeobj.hpp's Image). In AMDGPU's constant address space; the uses keep AIR's until legalize() changes them.
static void tablesInMemory(Function &k) {
	Module &m = *k.getParent();
	for (GlobalVariable &g : make_early_inc_range(m.globals())) {
		if (g.getAddressSpace() != 2 || !g.isConstant() || !g.hasInitializer() || g.use_empty() || g.getValueType()->isPointerTy())
			continue;
		convertUsersOfConstantsToInstructions({&g}, &k);
		auto *data = new GlobalVariable(m, g.getValueType(), true, GlobalValue::InternalLinkage, g.getInitializer(), g.getName() + ".data", nullptr,
		                                GlobalValue::NotThreadLocal, 4);
		data->setAlignment(g.getAlign());
		IRBuilder<> b(&*k.getEntryBlock().getFirstInsertionPt());
		Value *at = b.Insert(new AddrSpaceCastInst(data, g.getType()));   // (an instruction: the builder would fold it into a constant)
		g.replaceUsesWithIf(at, [&](Use &u) { auto *i = dyn_cast<Instruction>(u.getUser()); return i && i->getFunction() == &k && i != at; });
	}
}

// Loops over a few entries of a table step a pointer through it, which lowerTables() cannot follow (MLX's random numbers: threefry's
// rotations): unrolled, each load has its own index.
static void unrollLoops(Function &k) {
	LoopAnalysisManager lam;
	FunctionAnalysisManager fam;
	CGSCCAnalysisManager cgam;
	ModuleAnalysisManager mam;
	PassBuilder pb;
	pb.registerModuleAnalyses(mam);
	pb.registerCGSCCAnalyses(cgam);
	pb.registerFunctionAnalyses(fam);
	pb.registerLoopAnalyses(lam);
	pb.crossRegisterProxies(lam, fam, cgam, mam);
	FunctionPassManager unroll;
	unroll.addPass(SROAPass(SROAOptions::ModifyCFG));
	unroll.addPass(LoopUnrollPass(LoopUnrollOptions(3).setPartial(false).setRuntime(false).setPeeling(false)));
	unroll.addPass(InstCombinePass());
	unroll.run(k, fam);
}

// Loads of a shader through a select between a constant table and other memory, which may not be there when the table is chosen (RealityKit:
// a setting's default where the address of the settings is null), as a load on each side of a branch: the table's is lowerTables()' then.
static void loadsThroughSelects(Function &k) {
	SmallVector<LoadInst *, 16> loads;
	for (Instruction &i : instructions(k))
		if (auto *l = dyn_cast<LoadInst>(&i); l && l->isSimple())
			loads.push_back(l);
	while (!loads.empty()) {
		LoadInst *l = loads.pop_back_val();
		auto *gep = dyn_cast<GetElementPtrInst>(l->getPointerOperand());
		auto *s = dyn_cast<SelectInst>(gep ? gep->getPointerOperand() : l->getPointerOperand());
		if (!s || s->getCondition()->getType()->isVectorTy() || none_of(s->operands(), [](const Use &u) { return isa<GlobalVariable>(getUnderlyingObject(u.get())); }))
			continue;
		Instruction *ends[2];
		IRBuilder<> b(l);
		SplitBlockAndInsertIfThenElse(b.CreateFreeze(s->getCondition()), l, &ends[0], &ends[1]);
		b.SetInsertPoint(l);
		PHINode *both = b.CreatePHI(l->getType(), 2);
		for (unsigned side = 0; side < 2; side++) {
			Value *from = s->getOperand(1 + side);
			if (gep) {
				Instruction *at = gep->clone();
				at->setOperand(0, from);
				at->insertBefore(ends[side]->getIterator());
				from = at;
			}
			auto *one = cast<LoadInst>(l->clone());
			one->setOperand(0, from);
			one->insertBefore(ends[side]->getIterator());
			both->addIncoming(one, ends[side]->getParent());
			loads.push_back(one);
		}
		l->replaceAllUsesWith(both);
		l->eraseFromParent();
		if (gep && gep->use_empty())
			gep->eraseFromParent();
		if (s->use_empty())
			s->eraseFromParent();
	}
}

// An intersector's or a query's settings as rtlib.c takes them (RtHow in rtquery.h), from the call's nine words before its last one or two
// flags: winding, triangle cull mode, geometry cull mode, opacity cull mode, forced opacity, the geometry's types, then curves' (promises, not kept).
// With instances the first flag is identity transforms; accept any intersection is the last.
static constexpr struct RtSetting { unsigned mask, shift; } kRtSettings[] = {{1, 1}, {3, kRtCullShift}, {7, kRtGeometryShift}, {3, kRtOpacityShift}, {3, kRtForcedShift}, {7, kRtTypeShift}};
// What the tags in the name of an intersection say of it (.instancing.triangle_data...). known: no others. extended_limits is one that needs
// nothing: every structure here has them.
struct RayTags { bool instances = false, levels = false, triangles = false, curves = false, world = false, moves = false, instancesMove = false, known = true; };
static RayTags rayTags(StringRef tags) {
	RayTags t;
	SmallVector<StringRef, 8> each;
	tags.split(each, '.', -1, false);
	for (StringRef tag : each) {
		bool *const is = StringSwitch<bool *>(tag).Cases({"instancing", "multi_level_instancing"}, &t.instances).Case("triangle_data", &t.triangles)
		                     .Case("curve_data", &t.curves).Case("world_space_data", &t.world).Case("primitive_motion", &t.moves)
		                     .Case("instance_motion", &t.instancesMove).Default(nullptr);
		if (is)
			*is = true;
		else if (tag != "extended_limits")
			t.known = false;
		t.levels |= tag == "multi_level_instancing";
	}
	return t;
}

static Value *raySettings(IRBuilder<> &b, CallInst *c, const RayTags &tags) {
	const bool curves = tags.curves, instances = tags.instances;
	const unsigned last = c->arg_size() - 1, first = last - (instances ? 1 : 0) - 9;
	Value *how = b.CreateZExt(c->getArgOperand(last), b.getInt32Ty());
	for (unsigned i = 0; i < 6; i++)
		how = b.CreateOr(how, b.CreateShl(b.CreateAnd(c->getArgOperand(first + i), kRtSettings[i].mask), kRtSettings[i].shift));
	how = b.CreateOr(how, (tags.moves ? kRtPrimitiveMotion : 0) | (tags.instancesMove ? kRtInstanceMotion : 0));
	how = b.CreateOr(how, curves ? b.getInt32(kRtCurves) : b.CreateShl(b.CreateAnd(c->getArgOperand(first + 5), 4), 13));
	return instances ? b.CreateOr(how, b.CreateShl(b.CreateZExt(c->getArgOperand(last - 1), b.getInt32Ty()), kRtIdentityShift)) : how;
}

// The ray, its distances, the structure, the settings, the instance mask and the time: what rdna4_rt_intersect and rdna4_rq_reset take. at: the
// call's origin; its direction, minimum and maximum distance, structure and, with instancing, mask and, with motion, time follow. Empty for
// another shape.
static SmallVector<Value *, 12> rayArguments(IRBuilder<> &b, CallInst *c, unsigned at, const RayTags &tags) {
	const bool instances = tags.instances, moves = tags.moves || tags.instancesMove;
	const unsigned when = at + 5 + (instances ? 1 : 0);
	Type *f32 = b.getFloatTy(), *i32 = b.getInt32Ty(), *v3 = FixedVectorType::get(f32, 3);
	const unsigned last = c->arg_size() - 1;
	auto type = [&](unsigned i) { return c->getArgOperand(i)->getType(); };
	if (c->arg_size() < at + 5 + 11 + (instances ? 1 : 0) - 1 || type(at) != v3 || type(at + 1) != v3 || type(at + 2) != f32 || type(at + 3) != f32 ||
	    !type(at + 4)->isPointerTy() || (instances && type(at + 5) != i32) || !type(last)->isIntegerTy(1) || (instances && !type(last - 1)->isIntegerTy(1)) ||
	    (moves && type(when) != f32))
		return {};
	for (unsigned i = 0; i < 9; i++)
		if (type(last - (instances ? 1 : 0) - 9 + i) != i32)
			return {};
	SmallVector<Value *, 12> args;
	for (unsigned v = 0; v < 2; v++)
		for (unsigned i = 0; i < 3; i++)
			args.push_back(b.CreateExtractElement(c->getArgOperand(at + v), i));
	args.append({c->getArgOperand(at + 2), c->getArgOperand(at + 3), b.CreatePointerCast(c->getArgOperand(at + 4), PointerType::get(b.getContext(), 1)),
	             raySettings(b, c, tags), instances ? c->getArgOperand(at + 5) : b.getInt32(~0u), moves ? c->getArgOperand(when) : ConstantFP::get(f32, 0)});
	return args;
}

static Value *callRtlib(IRBuilder<> &b, const char *name, Type *result, ArrayRef<Value *> args) {
	SmallVector<Type *, 12> types;
	for (Value *a : args)
		types.push_back(a->getType());
	return b.CreateCall(b.GetInsertBlock()->getModule()->getOrInsertFunction(name, FunctionType::get(result, types, false)), args);
}

static Value *lanes3(IRBuilder<> &b, Value *v, int first) { return b.CreateShuffleVector(v, {first, first + 1, first + 2}); }

// Metal's ray query (air.intersect with rayTags' but for levels: rayArguments, then the intersection function table,
// which is null: the only one taken) as a call of rtlib.c's rdna4_rt_intersect, which linkRayQueries links in after retargeting; its
// lanes into AIR's result {i32 type, float distance, i32 primitive id, i32 geometry index, ptr primitive data}, then with instancing
// {i32 instance id, i32 user instance id}, with triangle data {<2 x float> barycentrics, i1 front facing}, with curve data {float curve parameter}, with world space data the hit
// instance's world-to-object and object-to-world transforms as 4 + 4 float3 columns. Null for another shape.
static Value *rayQuery(IRBuilder<> &b, CallInst *c, StringRef name) {
	Type *f32 = b.getFloatTy(), *i32 = b.getInt32Ty();
	auto *st = dyn_cast<StructType>(c->getType());
	auto *v2 = FixedVectorType::get(f32, 2), *v3 = FixedVectorType::get(f32, 3), *v16 = FixedVectorType::get(f32, 16);
	const RayTags tags = rayTags(name.drop_front(strlen("intersect")));
	const bool instances = tags.instances, triangles = tags.triangles, curves = tags.curves, world = tags.world;
	if (!tags.known || tags.levels)
		return nullptr;
	const unsigned at = instances ? 7 : 5, more = at + (triangles ? 2 : 0), matrices = more + (curves ? 1 : 0);   // the triangle data's first field, the curve's, the transforms'
	const unsigned fields = matrices + (world ? 8 : 0);
	if (!st || st->getNumElements() != fields || st->getElementType(0) != i32 || st->getElementType(1) != f32 || !st->getElementType(4)->isPointerTy() ||
	    (instances && (st->getElementType(5) != i32 || st->getElementType(6) != i32)) ||
	    (triangles && (st->getElementType(at) != v2 || !st->getElementType(at + 1)->isIntegerTy(1))) || (curves && st->getElementType(more) != f32))
		return nullptr;
	for (unsigned i = matrices; i < fields; i++)
		if (st->getElementType(i) != v3)
			return nullptr;
	const SmallVector<Value *, 12> args = rayArguments(b, c, 0, tags);
	if (args.empty())
		return nullptr;
	Value *h = callRtlib(b, "rdna4_rt_intersect", v16, args);
	auto lane = [&](unsigned i) { return b.CreateExtractElement(h, i); };
	auto bitsOf = [&](unsigned i) { return b.CreateBitCast(lane(i), i32); };
	Value *data = b.CreateBitCast(b.CreateShuffleVector(h, {9, 10}), b.getInt64Ty());
	Value *r = PoisonValue::get(st);
	r = b.CreateInsertValue(r, bitsOf(0), 0);
	r = b.CreateInsertValue(r, lane(1), 1);
	r = b.CreateInsertValue(r, bitsOf(2), 2);
	r = b.CreateInsertValue(r, bitsOf(3), 3);
	r = b.CreateInsertValue(r, b.CreateIntToPtr(data, st->getElementType(4)), 4);
	if (instances)   // the instance hit, and its user id
		r = b.CreateInsertValue(b.CreateInsertValue(r, bitsOf(7), 5), bitsOf(8), 6);
	if (triangles)
		r = b.CreateInsertValue(b.CreateInsertValue(r, b.CreateShuffleVector(h, {4, 5}), at), b.CreateTrunc(bitsOf(6), b.getInt1Ty()), at + 1);
	if (curves)
		r = b.CreateInsertValue(r, b.CreateSelect(b.CreateICmpEQ(bitsOf(0), b.getInt32(3)), lane(4), ConstantFP::get(f32, 0)), more);
	if (world) {
		const char *names[2] = {"rdna4_rt_world_to_object", "rdna4_rt_object_to_world"};
		for (unsigned t = 0; t < 2; t++) {
			Value *mat = callRtlib(b, names[t], v16, {args[8], bitsOf(7), args[9], args[11]});
			for (unsigned col = 0; col < 4; col++)
				r = b.CreateInsertValue(r, lanes3(b, mat, 3 * col), matrices + 4 * t + col);
		}
	}
	return r;
}

// A function of Metal's intersection_query (air.<function>_intersection_query with rayTags', its first argument the query, but the number of levels
// for an allocate)
// on an RtQuery (rtquery.h): what walks is rtlib.c's, what asks for a field reads it. Null for one that is not supported.
static Value *rayQueryCall(IRBuilder<> &b, CallInst *c, StringRef name) {
	LLVMContext &ctx = b.getContext();
	auto [function, tagged] = name.split("_intersection_query");
	const RayTags tags = rayTags(tagged);
	if (!tags.known)
		return nullptr;
	const bool instances = tags.instances;
	Type *f32 = b.getFloatTy(), *i32 = b.getInt32Ty(), *none = b.getVoidTy(), *v16 = FixedVectorType::get(f32, 16);
	PointerType *priv = PointerType::get(ctx, 5);
	// max_levels counts the primitive structure too (an argument of an allocate and of a next, a constant)
	auto levelsAt = [&](unsigned i) { return tags.levels && i < c->arg_size() && isa<ConstantInt>(c->getArgOperand(i)) ? std::max<unsigned>(cast<ConstantInt>(c->getArgOperand(i))->getZExtValue(), 2) - 1 : 0; };
	if (function == "allocate") {
		const unsigned levels = levelsAt(0);
		if (tags.levels && !levels)
			return nullptr;
		IRBuilder<> entry(&*c->getFunction()->getEntryBlock().begin());
		AllocaInst *made = entry.CreateAlloca(ArrayType::get(i32, (sizeof(RtQuery) + levels * sizeof(RtLevel)) / 4), 5);
		if (levels)
			made->setAlignment(Align(8));
		b.CreateStore(b.getInt32(1), b.CreateConstInBoundsGEP1_32(i32, made, offsetof(RtQuery, done) / 4));   // (next before a reset: none)
		return entry.CreateAddrSpaceCast(made, c->getType());
	}
	if (!c->arg_size() || !c->getArgOperand(0)->getType()->isPointerTy())
		return nullptr;
	if (function == "deallocate")
		return PoisonValue::get(i32);
	Value *q = b.CreateAddrSpaceCast(c->getArgOperand(0), priv);
	auto field = [&](size_t offset, Type *type) { return b.CreateLoad(type, b.CreateConstInBoundsGEP1_32(i32, q, offset / 4)); };
	auto three = [&](size_t offset) {
		Value *v = PoisonValue::get(FixedVectorType::get(f32, 3));
		for (unsigned i = 0; i < 3; i++)
			v = b.CreateInsertElement(v, field(offset + 4 * i, f32), i);
		return v;
	};
	if (function == "reset") {
		SmallVector<Value *, 12> args = rayArguments(b, c, 1, tags);
		if (args.empty())
			return nullptr;
		args.insert(args.begin(), q);
		return callRtlib(b, "rdna4_rq_reset", none, args);
	}
	if (function == "next" && tags.levels)
		return b.CreateTrunc(callRtlib(b, "rdna4_rq_next_levels", i32, {q, b.getInt32(std::max(levelsAt(1), 1u))}), b.getInt1Ty());
	const char *const commit = tags.levels ? "rdna4_rq_commit_levels" : "rdna4_rq_commit";
	if (function == "next")
		return b.CreateTrunc(callRtlib(b, "rdna4_rq_next", i32, {q}), b.getInt1Ty());
	if (function == "commit_triangle_intersection" || function == "commit_curve_intersection")
		return callRtlib(b, commit, none, {q, ConstantFP::get(f32, 0)});
	if (function == "commit_bounding_box_intersection")
		return callRtlib(b, commit, none, {q, c->getArgOperand(1)});
	if (function == "abort")
		return b.CreateStore(b.getInt32(1), b.CreateConstInBoundsGEP1_32(i32, q, offsetof(RtQuery, done) / 4));
	if (function == "get_time")   // (lowerIntersectionTables' own, and the next three)
		return field(offsetof(RtQuery, time), f32);
	if (function == "get_keyframes" || function == "get_motion_start" || function == "get_motion_end")
		return b.CreateBitCast(callRtlib(b, "rdna4_rq_motion", i32, {q, b.getInt32(function == "get_keyframes" ? 0 : function == "get_motion_start" ? 1 : 2)}), c->getType());
	if (function == "get_ray_min_distance")
		return field(offsetof(RtQuery, nearest), f32);
	if (function == "get_world_space_ray_origin")
		return three(offsetof(RtQuery, origin));
	if (function == "get_world_space_ray_direction")
		return three(offsetof(RtQuery, direction));
	if (function == "get_intersection_params") {   // raySettings' words and flags again; curves' are 0, as on an M5
		auto *st = dyn_cast<StructType>(c->getType());
		if (!st || st->getNumElements() != (instances ? 11 : 10))
			return nullptr;
		Value *how = field(offsetof(RtQuery, how), i32), *r = Constant::getNullValue(st);
		for (unsigned i = 0; i < 6; i++)
			r = b.CreateInsertValue(r, b.CreateAnd(b.CreateLShr(how, kRtSettings[i].shift), kRtSettings[i].mask), i);
		if (instances)
			r = b.CreateInsertValue(r, b.CreateTrunc(b.CreateLShr(how, kRtIdentityShift), b.getInt1Ty()), 9);
		return b.CreateInsertValue(r, b.CreateTrunc(how, b.getInt1Ty()), instances ? 10 : 9);
	}
	const bool committed = function.contains("_committed_");
	if (!committed && !function.contains("_candidate_"))
		return nullptr;
	const size_t hit = committed ? offsetof(RtQuery, committed) : offsetof(RtQuery, candidate);
	const StringRef what = function.split(committed ? "_committed_" : "_candidate_").second;
	static const std::map<std::string, size_t> words = {   // (each of the type the call returns: a word or a float)
		{"intersection_type", offsetof(RtHit, type)}, {"distance", offsetof(RtHit, distance)}, {"triangle_distance", offsetof(RtHit, distance)}, {"curve_distance", offsetof(RtHit, distance)}, {"curve_parameter", offsetof(RtHit, u)},
		{"primitive_id", offsetof(RtHit, primitive)}, {"geometry_id", offsetof(RtHit, geometry)}, {"instance_id", offsetof(RtHit, instance)},
		{"user_instance_id", offsetof(RtHit, user)}};
	if (tags.levels && what == "instance_count")
		return b.CreateTrunc(field(hit + offsetof(RtHit, instance), i32), c->getType());
	if (tags.levels && what == "instances")   // (lowerIntersectionTables' own: all of them, to two arrays)
		return callRtlib(b, "rdna4_rq_instances", none, {q, b.getInt32(committed), c->getArgOperand(1), c->getArgOperand(2)});
	if (tags.levels && (what == "instance_id" || what == "user_instance_id"))
		return callRtlib(b, what[0] == 'i' ? "rdna4_rq_instance" : "rdna4_rq_user", i32, {q, b.getInt32(committed), c->getArgOperand(1)});
	if (auto at = words.find(what.str()); at != words.end() && (c->getType() == i32 || c->getType() == f32))
		return field(hit + at->second, c->getType());
	if (what == "geometry_function" || what == "instance_function")   // (lowerIntersectionTables' own two, and the next)
		return callRtlib(b, tags.levels ? "rdna4_rq_function_levels" : "rdna4_rq_function", i32, {q, b.getInt32(what[0] == 'i')});
	if (what == "opaque")
		return b.CreateICmpNE(field(hit + offsetof(RtHit, opaque), i32), b.getInt32(0));
	if (what == "triangle_front_facing")
		return b.CreateTrunc(field(hit + offsetof(RtHit, front), i32), b.getInt1Ty());
	if (what == "non_opaque_bounding_box")
		return b.CreateAnd(b.CreateICmpEQ(field(hit + offsetof(RtHit, type), i32), b.getInt32(2)),
		                   b.CreateICmpEQ(field(hit + offsetof(RtHit, opaque), i32), b.getInt32(0)));
	if (what == "triangle_barycentric_coord")
		return b.CreateInsertElement(b.CreateInsertElement(PoisonValue::get(FixedVectorType::get(f32, 2)), field(hit + offsetof(RtHit, u), f32), uint64_t(0)),
		                             field(hit + offsetof(RtHit, v), f32), 1);
	if (what == "primitive_data")
		return b.CreateIntToPtr(field(hit + offsetof(RtHit, data), b.getInt64Ty()), c->getType());
	if (what == "ray_origin" || what == "ray_direction")
		return lanes3(b, callRtlib(b, tags.levels ? "rdna4_rq_ray_levels" : "rdna4_rq_ray", v16, {q, b.getInt32(committed)}), what == "ray_origin" ? 0 : 4);
	if (what == "object_to_world_transform" || what == "world_to_object_transform") {
		Value *as = b.CreateIntToPtr(field(offsetof(RtQuery, as), b.getInt64Ty()), PointerType::get(ctx, 1));
		Value *mat = tags.levels ? callRtlib(b, what[0] == 'o' ? "rdna4_rq_object_to_world" : "rdna4_rq_world_to_object", v16, {q, b.getInt32(committed)})
		                         : callRtlib(b, what[0] == 'o' ? "rdna4_rt_object_to_world" : "rdna4_rt_world_to_object", v16,
		                                     {as, field(hit + offsetof(RtHit, instance), i32), field(offsetof(RtQuery, how), i32), field(offsetof(RtQuery, time), f32)});
		Value *r = PoisonValue::get(c->getType());
		for (unsigned col = 0; col < 4; col++)
			r = b.CreateInsertValue(r, lanes3(b, mat, 3 * col), col);
		return r;
	}
	return nullptr;
}

// Whether the function, or one it calls, asks for intersections (AIR's calls), and never while a query is under way: from its allocate to its
// deallocate no other one is reset or walked, nothing is intersected and no function that does is called. Then all can have the one stack.
static bool oneRayAtATime(const Function &entry) {
	auto walks = [](const CallInst &c, const Value *but) {
		const Function *f = c.getCalledFunction();
		const StringRef name = f ? f->getName() : "";
		if (name.contains("multi_level_instancing"))   // (its way is in the query)
			return false;
		return name.starts_with("air.intersect.") ||
		       ((name.starts_with("air.reset_intersection_query") || name.starts_with("air.next_intersection_query")) && c.getArgOperand(0) != but);
	};
	SetVector<const Function *> reached;
	reached.insert(&entry);
	for (size_t k = 0; k < reached.size(); k++)
		for (const Instruction &i : instructions(*reached[k]))
			if (auto *c = dyn_cast<CallInst>(&i); c && c->getCalledFunction())
				reached.insert(c->getCalledFunction());
	SmallPtrSet<const Function *, 8> asking;
	for (bool more = true; more;) {
		more = false;
		for (const Function *f : reached)
			if (!asking.count(f) && any_of(instructions(*f), [&](const Instruction &i) {
				    auto *c = dyn_cast<CallInst>(&i);
				    return c && (walks(*c, nullptr) || asking.count(c->getCalledFunction()));
			    })) {
				asking.insert(f);
				more = true;
			}
	}
	for (const Function *f : asking)
		for (const Instruction &i : instructions(*f)) {
			auto *made = dyn_cast<CallInst>(&i);
			if (!made || !made->getCalledFunction() || !made->getCalledFunction()->getName().starts_with("air.allocate_intersection_query"))
				continue;
			SmallPtrSet<const BasicBlock *, 16> seen;
			SmallVector<const Instruction *, 16> from = {made->getNextNode()};
			while (!from.empty()) {
				const Instruction *at = from.pop_back_val();
				const BasicBlock *block = at->getParent();
				bool over = false;
				for (; at && !over; at = at->getNextNode())
					if (auto *c = dyn_cast<CallInst>(at)) {
						const Function *to = c->getCalledFunction();
						over = to && to->getName().starts_with("air.deallocate_intersection_query") && c->getArgOperand(0) == made;
						if (walks(*c, made) || asking.count(to))
							return false;
					}
				if (!over)
					for (const BasicBlock *next : successors(block))
						if (seen.insert(next).second)
							from.push_back(&next->front());
			}
		}
	return !asking.empty();
}

// Its rays walk on the card's own stack: the driver gives a shader that has one the memory (RDNA4_MTLC_RAY_STACK_BYTES a wave of 32)
static bool rayStackWanted(const Function &entry) {
	const char *const env = getenv("RDNA4_AIR2AMDGPU_RAYSTACK");
	return env && atoi(env) && oneRayAtATime(entry);
}

static bool isRtlib(const Function &f) { return f.getName().starts_with("rdna4_rt_") || f.getName().starts_with("rdna4_rq_"); }

// rtlib.c into a module that calls it (rayQuery, rayQueryCall), as gfx1201 bitcode of the same LLVM; the optimiser inlines it. "" or the
// reason.
static std::string linkRayQueries(Module &m) {
	if (none_of(m, isRtlib))
		return "";
	SMDiagnostic diag;
	std::unique_ptr<Module> lib = parseIR(MemoryBufferRef(StringRef(reinterpret_cast<const char *>(kRtlib), sizeof(kRtlib)), "rtlib"), diag, m.getContext());
	if (!lib)
		return "the ray query library does not load: " + diag.getMessage().str();
	lib->setTargetTriple(m.getTargetTriple());
	lib->setDataLayout(m.getDataLayout());
	if (Linker::linkModules(m, std::move(lib), Linker::LinkOnlyNeeded))
		return "the ray query library does not link";
	// A lane's place on the card's traversal stack, in words: after the kernel's own threadgroup memory, where the driver gives every wave of 32
	// RDNA4_MTLC_RAY_STACK_BYTES, or at the start of a fragment shader's wave's own (EXTRA_LDS_SIZE: translateShader); ~0 (registers instead) in a
	// shader that has none
	if (Function *stack = m.getFunction("rdna4_ray_stack")) {
		for (User *u : make_early_inc_range(stack->users())) {
			auto *c = cast<CallInst>(u);
			IRBuilder<> b(c);
			Value *at = b.getInt32(~0u);
			const auto with = find_if(m, [](const Function &f) { return f.hasFnAttribute("rdna4-ray-stack"); });
			if (with != m.end() && with->getCallingConv() == CallingConv::AMDGPU_PS) {
				at = b.CreateIntrinsic(Intrinsic::amdgcn_mbcnt_lo, {}, {b.getInt32(-1), b.getInt32(0)});
			} else if (with != m.end()) {
				Value *own = b.CreateAnd(b.CreateAdd(b.CreateIntrinsic(b.getInt32Ty(), Intrinsic::amdgcn_groupstaticsize, {}), b.getInt32(15)), ~15u);
				Value *wave = b.CreateMul(b.CreateIntrinsic(b.getInt32Ty(), Intrinsic::amdgcn_wave_id, {}), b.getInt32(RDNA4_MTLC_RAY_STACK_BYTES / 4));
				Value *lane = b.CreateIntrinsic(Intrinsic::amdgcn_mbcnt_lo, {}, {b.getInt32(-1), b.getInt32(0)});
				at = b.CreateAnd(b.CreateAdd(b.CreateAdd(b.CreateLShr(own, 2), wave), lane), 0x3fff);   // (not ~0 for certain: only the one walk is compiled)
			}
			c->replaceAllUsesWith(at);
			c->eraseFromParent();
		}
		stack->eraseFromParent();
	}
	// inlined here and gone: a shader is one function, its entry at the start of its code (fragment shadow rays, MetalQuake)
	for (Function &linked : make_early_inc_range(m)) {
		if (!isRtlib(linked))
			continue;
		for (User *u : make_early_inc_range(linked.users()))
			if (auto *call = dyn_cast<CallBase>(u)) {
				InlineFunctionInfo info;
				if (InlineResult done = InlineFunction(*call, info); !done.isSuccess())
					return std::string("a ray query does not inline: ") + done.getFailureReason();
			}
		if (linked.use_empty())
			linked.eraseFromParent();
	}
	return "";
}

// (translateShader) a draw's explicit LODs read the host's level table (RDNA4_MTLC_LEVEL_FIRST); off: level 0, as kernels' do. gTableArg:
// the entry's first user SGPR holding the stage's table address (its low half; the high half after it).
static bool gLevelTables = true;
static unsigned gTableArg = 0;
// The host fills textures 16-30's level T#s too (RDNA4_MTLC_LEVEL_SLOT): said by the native driver with the argument "levels-high" after the
// output file. Without it (an older driver, the kext's serve mode) a shader that reads textures 16-30 samples explicit LODs at level 0: a
// host that does not fill them leaves zeros there, and an all-zero T# can stall the texture unit (a translator installed under a running
// WindowServer of the driver before hung the gfx ring, 2026-12-04).
static bool gHighLevels = false;

// Apple's GPUs keep infinities as they are in fast maths too, and a comparison there knows a NaN: `best < INFINITY` after a search that found
// nothing is false (LLVM takes the flags' word: true), !(x < 1) of a NaN true. So those promises go; the others stay (x * 0 is 0).
static void keepInfinities(Module &m) {
	for (Function &f : m) {
		f.removeFnAttr("no-infs-fp-math");
		f.removeFnAttr("no-nans-fp-math");
		for (Instruction &i : instructions(f))
			if (isa<FPMathOperator>(i)) {
				i.setHasNoInfs(false);
				if (isa<FCmpInst>(i))
					i.setHasNoNaNs(false);
			}
	}
}

// A 2D texture's sample (air.sample_texture_2d[_array].v4f*) with a bicubic constexpr sampler of state `st`, which the hardware has no filter
// for: the 4 x 4 texels around the place, each a sample by `st` with the nearest filter (so the address modes are its own), weighted as
// Catmull and Rom's spline, as an M5 does (which takes the linear filter for 32-bit floats). Such a sampler has no mip filter: level 0.
// ponytail: 3D, cube and depth textures are filtered linearly
static void bicubicSample(CallInst *c, uint64_t st, std::map<CallInst *, Value *> &constSampler) {
	Module *m = c->getModule();
	IRBuilder<> b(c);
	b.setFastMathFlags(FastMathFlags::getFast());
	Type *ft = b.getFloatTy(), *it = b.getInt32Ty(), *v2 = FixedVectorType::get(ft, 2);
	auto k = [&](Type *t, double v) { return ConstantFP::get(t, v); };
	Value *size = k(v2, 1);
	const StringRef shape = c->getCalledFunction()->getName().contains("_2d_array.") ? "_texture_2d_array" : "_texture_2d";
	for (uint64_t i = 0; !(st >> 15 & 1) && i < 2; i++) {   // (not pixel coordinates)
		FunctionCallee of = m->getOrInsertFunction(("air.get_" + Twine(i ? "height" : "width") + shape).str(), it, c->getArgOperand(0)->getType(), it);
		size = b.CreateInsertElement(size, b.CreateUIToFP(b.CreateCall(of, {c->getArgOperand(0), b.getInt32(0)}), ft), i);
	}
	unsigned offsetAt = 3;
	while (!c->getArgOperand(offsetAt)->getType()->isVectorTy())
		offsetAt++;
	Value *place = b.CreateFSub(b.CreateFMul(c->getArgOperand(2), size), k(v2, 0.5)), *first = b.CreateUnaryIntrinsic(Intrinsic::floor, place);
	Value *t = b.CreateFSub(place, first), *tt = b.CreateFMul(t, t), *centre = b.CreateFDiv(b.CreateFAdd(first, k(v2, 0.5)), size);
	auto line = [&](Value *x, double a, double d) { return b.CreateFAdd(b.CreateFMul(x, k(v2, a)), k(v2, d)); };   // a x + d
	Value *weights[4] = {b.CreateFMul(b.CreateFAdd(b.CreateFMul(line(t, -0.5, 1), t), k(v2, -0.5)), t), b.CreateFAdd(b.CreateFMul(line(t, 1.5, -2.5), tt), k(v2, 1)),
	                     b.CreateFMul(b.CreateFAdd(b.CreateFMul(line(t, -1.5, 2), t), k(v2, 0.5)), t), b.CreateFMul(line(t, 0.5, -0.5), tt)};
	Value *sum = nullptr, *last = nullptr;
	Type *texel = c->getType()->isStructTy() ? c->getType()->getStructElementType(0) : c->getType(), *wide = texel->getWithNewType(ft);
	for (unsigned n = 0; n < 16; n++) {
		CallInst *one = cast<CallInst>(b.Insert(c->clone()));
		Value *offset = c->getArgOperand(offsetAt);
		one->setArgOperand(2, centre);
		one->setArgOperand(offsetAt, b.CreateAdd(offset, ConstantVector::get({b.getInt32(n % 4 - 1), b.getInt32(n / 4 - 1)})));
		one->moveBefore(b.GetInsertPoint());
		constSampler[one] = airSampler(b.getContext(), st & ~(uint64_t(63) << 9));
		last = one;
		Value *weight = b.CreateFMul(b.CreateExtractElement(weights[n % 4], uint64_t(0)), b.CreateExtractElement(weights[n / 4], 1));
		Value *part = b.CreateFMul(b.CreateFPCast(c->getType()->isStructTy() ? b.CreateExtractValue(one, 0) : one, wide), b.CreateVectorSplat(4, weight));
		sum = sum ? b.CreateFAdd(sum, part) : part;
	}
	sum = b.CreateFPCast(sum, texel);
	c->replaceAllUsesWith(c->getType()->isStructTy() ? b.CreateInsertValue(last, sum, 0) : sum);
	constSampler.erase(c);
	c->eraseFromParent();
}

static std::string legalize(Function &k) {
	LLVMContext &ctx = k.getContext();
	PointerType *global = PointerType::get(ctx, 1);
	SmallVector<Instruction *, 32> gone;
	// Constexpr samplers first: their state global (AIR's constant address space) becomes the S# constant of the call. Every sampling call's,
	// depth ones too (MetalGraphicsPlayground's shadow lookups: air.sample_depth_2d refused as "a constant table", 2026-11-24).
	std::map<CallInst *, Value *> constSampler;
	auto literalState = [](Value *v) -> std::optional<std::pair<uint64_t, uint64_t>> {
		if (auto *g = dyn_cast<GlobalVariable>(v->stripPointerCasts()); g && g->hasInitializer()) {
			// The state word: an i64, or the first of an array of them (both seen from the Metal compiler).
			auto *a = dyn_cast<ConstantDataArray>(g->getInitializer());
			auto *one = dyn_cast<ConstantInt>(g->getInitializer());
			if ((a && a->getNumElements() >= 1 && a->getElementType()->isIntegerTy(64)) || (one && one->getBitWidth() == 64))
				return std::pair(a ? a->getElementAsInteger(0) : one->getZExtValue(), a && a->getNumElements() > 1 ? a->getElementAsInteger(1) : 0);
		} else if (auto *e = dyn_cast<ConstantExpr>(v); e && e->getOpcode() == Instruction::IntToPtr) {
			// older AIR's literal sampler (Cubase's blits): the state word itself as the pointer, bit 63 set
			if (auto *word = dyn_cast<ConstantInt>(e->getOperand(0)); word && word->getBitWidth() == 64)
				return std::pair(word->getZExtValue(), uint64_t(0));
		}
		return std::nullopt;
	};
	std::function<Value *(Value *, IRBuilder<> &)> literalSampler = [&](Value *v, IRBuilder<> &b) -> Value * {
		if (const auto state = literalState(v)) {
			return airSampler(ctx, state->first, state->second);
		} else if (auto *s = dyn_cast<SelectInst>(v)) {   // one of two (linear or nearest: RealityKit's crop)
			Value *one = literalSampler(s->getTrueValue(), b), *other = one ? literalSampler(s->getFalseValue(), b) : nullptr;
			return other ? b.CreateSelect(s->getCondition(), one, other) : nullptr;
		}
		return nullptr;
	};
	SmallVector<WeakTrackingVH, 8> unused;   // the selects between samplers
	SmallVector<std::pair<CallInst *, uint64_t>, 2> bicubic;
	for (Instruction &i : instructions(k))
		if (auto *c = dyn_cast<CallInst>(&i); c && c->getCalledFunction() && c->arg_size() > 1 &&
		                                        (c->getCalledFunction()->getName().starts_with("air.sample_") ||
		                                         c->getCalledFunction()->getName().starts_with("air.calculate_") ||
		                                         c->getCalledFunction()->getName().starts_with("air.gather_"))) {
			IRBuilder<> b(c);
			if (Value *literal = literalSampler(c->getArgOperand(1), b)) {
				if (const auto state = literalState(c->getArgOperand(1)); state && (state->first >> 9 & 3) == 2 && c->getCalledFunction()->getName().starts_with("air.sample_texture_2d") &&
				                                                          c->getCalledFunction()->getName().contains(".v4f"))
					bicubic.push_back({c, state->first});
				unused.push_back(c->getArgOperand(1));
				constSampler[c] = literal;
				c->setArgOperand(1, ConstantPointerNull::get(cast<PointerType>(c->getArgOperand(1)->getType())));
			}
		}
	RecursivelyDeleteTriviallyDeadInstructionsPermissive(unused);
	for (auto [c, state] : bicubic)
		bicubicSample(c, state, constSampler);
	if (lowerTables(k)) {   // after the samplers: theirs are constant globals too
		unrollLoops(k);
		if (lowerTables(k)) {
			if (k.getCallingConv() == CallingConv::AMDGPU_KERNEL) {
				tablesInMemory(k);
			} else {
				loadsThroughSelects(k);
				lowerTables(k);
			}
		}
	}
	std::map<Type *, Type *> globalTypes;
	for (Instruction &i : instructions(k)) {
		for (Use &u : i.operands()) {
			Type *from = u->getType(), *to = globalType(from, globalTypes);

			if (from == to || !isa<Constant>(u.get()))
				continue;

			if (isa<ConstantPointerNull>(u.get()) || isa<ConstantAggregateZero>(u.get()))
				u.set(Constant::getNullValue(to));
			else if (isa<PoisonValue>(u.get()))
				u.set(PoisonValue::get(to));
			else if (isa<UndefValue>(u.get()))
				u.set(from->isPointerTy() ? static_cast<Value *>(PoisonValue::get(to)) : UndefValue::get(to));
			else {
				std::string what;
				raw_string_ostream os(what);
				os << "data in AIR's constant address space (a constant table) is not supported yet: ";
				u.get()->printAsOperand(os, false);
				os << " in";
				i.print(os);
				return os.str();
			}
		}

		if (Type *to = globalType(i.getType(), globalTypes); to != i.getType())
			i.mutateType(to);
		// The types a GEP steps through and an alloca holds as well: AMDGPU's address space 2 has 32-bit pointers, so a struct of AIR's
		// constant pointers kept its layout's offsets halved (MoltenVK's argument buffers: a vertex shader read its UBO's address from
		// offset 4 of spvDescriptorSetBuffer2 instead of 8 and hung the gfx ring, vkQuake 2026-11-21).
		if (auto *gep = dyn_cast<GetElementPtrInst>(&i)) {
			gep->setSourceElementType(globalType(gep->getSourceElementType(), globalTypes));
			gep->setResultElementType(globalType(gep->getResultElementType(), globalTypes));
		} else if (auto *a = dyn_cast<AllocaInst>(&i)) {
			a->setAllocatedType(globalType(a->getAllocatedType(), globalTypes));
		}
	}
	for (Instruction &i : instructions(k))
		if (auto *c = dyn_cast<AddrSpaceCastInst>(&i); c && c->getSrcAddressSpace() == c->getDestAddressSpace()) {
			c->replaceAllUsesWith(c->getOperand(0));
			gone.push_back(c);
		} else if (auto *m = dyn_cast<MemTransferInst>(&i); m && m->getRawSource()->getType() != m->getCalledFunction()->getArg(1)->getType()) {
			IRBuilder<> b(m);
			b.CreateMemCpy(m->getRawDest(), m->getDestAlign(), m->getRawSource(), m->getSourceAlign(), m->getLength(), m->isVolatile());
			gone.push_back(m);
		} else if (auto *a = dyn_cast<AllocaInst>(&i); a && a->getAddressSpace() != 5) {
			IRBuilder<> b(a);
			auto *priv = b.CreateAlloca(a->getAllocatedType(), 5, a->getArraySize());
			priv->setAlignment(a->getAlign());
			a->replaceAllUsesWith(b.CreateAddrSpaceCast(priv, a->getType()));
			gone.push_back(a);
		} else if (auto *l = dyn_cast<LifetimeIntrinsic>(&i)) {
			// They must name an alloca directly; the ones moved above are cast. Kept for arrays of more than 32 words, which stay in scratch
			// (constantArrays): those never in use at the same time then share their place. (Blender's Cycles has a 768-byte stack in each
			// of its ray queries, twelve once inlined.)
			auto *cast = dyn_cast<AddrSpaceCastInst>(l->getArgOperand(0));
			auto *array = cast ? dyn_cast<AllocaInst>(cast->getPointerOperand()) : nullptr;
			if (array && array->isStaticAlloca() && array->getAllocatedType()->isArrayTy() &&
			    k.getParent()->getDataLayout().getTypeAllocSize(array->getAllocatedType()) > 128) {
				IRBuilder<> b(l);
				l->getIntrinsicID() == Intrinsic::lifetime_start ? b.CreateLifetimeStart(array) : b.CreateLifetimeEnd(array);
			}
			gone.push_back(l);
		}
	for (Instruction *i : gone)
		i->eraseFromParent();
	gone.clear();

	// air.[fast_]<function>.<type>: the same function as an LLVM intrinsic of the call's type, or rewritten below.
	static const std::map<std::string, Intrinsic::ID> same = {
		{"sqrt", Intrinsic::sqrt}, {"exp", Intrinsic::exp}, {"exp2", Intrinsic::exp2}, {"log", Intrinsic::log}, {"log2", Intrinsic::log2},
		{"sin", Intrinsic::sin}, {"cos", Intrinsic::cos}, {"fabs", Intrinsic::fabs}, {"floor", Intrinsic::floor}, {"ceil", Intrinsic::ceil},
		{"trunc", Intrinsic::trunc}, {"rint", Intrinsic::rint}, {"round", Intrinsic::round}, {"fmax", Intrinsic::maxnum},
		{"fmin", Intrinsic::minnum}, {"fma", Intrinsic::fma}, {"popcount", Intrinsic::ctpop}, {"min.s", Intrinsic::smin},
		{"min.u", Intrinsic::umin}, {"max.s", Intrinsic::smax}, {"max.u", Intrinsic::umax}, {"reverse_bits", Intrinsic::bitreverse},
		{"add_sat.s", Intrinsic::sadd_sat}, {"add_sat.u", Intrinsic::uadd_sat}, {"sub_sat.s", Intrinsic::ssub_sat}, {"sub_sat.u", Intrinsic::usub_sat}};
	static const std::map<std::string, std::pair<Intrinsic::ID, Intrinsic::ID>> clampOps = {   // clamp: its max and min
		{"clamp", {Intrinsic::maxnum, Intrinsic::minnum}}, {"clamp.s", {Intrinsic::smax, Intrinsic::smin}}, {"clamp.u", {Intrinsic::umax, Intrinsic::umin}}};
	static const std::map<std::string, AtomicRMWInst::BinOp> rmw = {
		{"add", AtomicRMWInst::Add}, {"sub", AtomicRMWInst::Sub}, {"and", AtomicRMWInst::And}, {"or", AtomicRMWInst::Or},
		{"xor", AtomicRMWInst::Xor}, {"xchg", AtomicRMWInst::Xchg}, {"min.s", AtomicRMWInst::Min}, {"max.s", AtomicRMWInst::Max},
		{"min.u", AtomicRMWInst::UMin}, {"max.u", AtomicRMWInst::UMax}};
	SmallVector<CallInst *, 64> airCalls;   // (taken first: an explicit-LOD sample splits its block, perLevel)
	for (Instruction &i : instructions(k))
		if (auto *c = dyn_cast<CallInst>(&i); c && c->getCalledFunction() && c->getCalledFunction()->getName().starts_with("air."))
			airCalls.push_back(c);
	for (Instruction &i : instructions(k))
		if (auto *c = dyn_cast<CallInst>(&i); c && c->getCalledFunction() && c->getCalledFunction()->getName() == "llvm.agx3.yield") {
			// a pause in a loop that waits for another threadgroup (MPS's decoupledLookback_scan_*): of 64 clocks or so here
			IRBuilder<>(c).CreateIntrinsic(Intrinsic::amdgcn_s_sleep, {}, {ConstantInt::get(Type::getInt32Ty(c->getContext()), 1)});
			gone.push_back(c);
		} else if (c && c->getCalledFunction() && (c->getCalledFunction()->getName().starts_with("___metal_frexp_") ||
		                                           c->getCalledFunction()->getName().starts_with("___metal_ilogb_"))) {
			// frexp(x, &exponent) and ilogb(x, fast): the exponent for a mantissa of [0.5, 1), or of [1, 2) and Metal's own for 0, infinity and NaN
			IRBuilder<> b(c);
			Value *x = c->getArgOperand(0), *r;
			Type *exponents = x->getType()->getWithNewType(b.getInt32Ty());
			Value *both = b.CreateIntrinsic(Intrinsic::frexp, {x->getType(), exponents}, {x}), *exponent = b.CreateExtractValue(both, 1);
			if (c->getType()->isIntOrIntVectorTy()) {
				Value *finite = b.CreateFCmpOLT(b.CreateUnaryIntrinsic(Intrinsic::fabs, x), ConstantFP::getInfinity(x->getType()));
				r = b.CreateSelect(finite, b.CreateSub(exponent, ConstantInt::get(exponents, 1)), ConstantInt::get(exponents, INT_MAX));
				r = b.CreateSelect(b.CreateFCmpOEQ(x, Constant::getNullValue(x->getType())), ConstantInt::get(exponents, INT_MIN, true), r);
			} else {
				b.CreateStore(exponent, c->getArgOperand(1));
				r = b.CreateExtractValue(both, 0);
			}
			c->replaceAllUsesWith(r);
			gone.push_back(c);
		}
	// A half's of these as a float's: 16 bits are too few for the steps in between. (Its sine by fast math: trig)
	for (CallInst *&c : airCalls) {
		static const StringRef wider[] = {"acos", "asin", "atan", "atan2", "pow", "powr", "sin", "cos", "tan"};
		const auto [op, type] = c->getCalledFunction()->getName().drop_front(4).rsplit('.');
		const bool fast = c->getFastMathFlags().noNaNs() && op != "atan2";   // (whose zeros' signs Apple's keeps)
		if (!type.ends_with("f16") || type.contains("bf16") || !is_contained(wider, op) || (fast && (op == "sin" || op == "cos" || op == "tan")))
			continue;
		IRBuilder<> b(c);
		Type *ft = c->getType()->getWithNewType(b.getFloatTy());
		SmallVector<Value *, 2> args;
		for (Value *v : c->args())
			args.push_back(b.CreateFPExt(v, ft));
		const std::string name = (Twine(fast ? "air.fast_" : "air.") + op + "." + type.drop_back(2) + "32").str();
		CallInst *wide = b.CreateCall(k.getParent()->getOrInsertFunction(name, FunctionType::get(ft, SmallVector<Type *, 2>(args.size(), ft), false)), args);
		wide->copyFastMathFlags(c);
		c->replaceAllUsesWith(b.CreateFPTrunc(wide, c->getType()));
		gone.push_back(c);
		c = wide;
	}
	for (CallInst *c : airCalls) {
		Function *f = c->getCalledFunction();
		StringRef name = f->getName().drop_front(4);
		const bool fast = name.consume_front("fast_");
		IRBuilder<> b(c);
		FastMathFlags fmf = c->getFastMathFlags();
		if (fast)
			fmf.setFast();
		b.setFastMathFlags(fmf);
		Value *r = nullptr;
		const auto [op, type] = name.rsplit('.');   // e.g. "min.s" and "i32", "sqrt" and "f32", "wg" and "barrier"
		if (static const StringRef exact[] = {"acos", "asin", "atan", "atan2", "pow", "powr", "fmod", "fract", "rsqrt", "sin", "cos", "sincos", "tan", "sinpi", "cospi", "exp10",
		                                      "sinh", "cosh", "asinh", "acosh"};
		    !fast && type.ends_with("f32") && is_contained(exact, op))
			b.clearFastMathFlags();   // (their precise forms: NaN and infinity are among what they take, and their steps are to stay as they are)
		// no intersection functions: rtlib.c's traversal takes none. A null texture: what MPS's depthwise convolution fills the slots of
		// a texture array it does not use with.
		// A null event: every event is one, as what makes others (simdgroup_async_copy) is refused, and waiting for them is nothing.
		if (name == "wait_simdgroup_events") {
			gone.push_back(c);
			continue;
		}
		if (name == "get_null_intersection_function_table" || name.starts_with("get_null_texture") || name == "get_null_instance_acceleration_structure" ||
		    name == "get_null_primitive_acceleration_structure" || name == "get_null_simdgroup_event") {
			c->replaceAllUsesWith(ConstantPointerNull::get(cast<PointerType>(c->getType())));
			gone.push_back(c);
			continue;
		}
		if (const bool query = name.contains("_intersection_query"); query || name == "intersect" || name.starts_with("intersect.")) {
			Value *hit = query ? rayQueryCall(b, c, name) : rayQuery(b, c, name);
			if (!hit)
				return f->getName().str() + " of a form not supported yet";
			if (!c->getType()->isVoidTy())
				c->replaceAllUsesWith(hit);
			gone.push_back(c);
			continue;
		}
		if (name == "get_instance_count_instance_acceleration_structure" || name == "get_primitive_acceleration_structure_instance_acceleration_structure") {
			const bool counts = name.starts_with("get_instance_count");
			SmallVector<Value *, 2> args(c->args());
			c->replaceAllUsesWith(callRtlib(b, counts ? "rdna4_rt_instances" : "rdna4_rt_instance", c->getType(), args));
			gone.push_back(c);
			continue;
		}
		// A descriptor (T# 8 dwords, S# 4) at the handle's address, through the constant address space so it lands in SGPRs.
		auto descriptor = [&](Value *handle, unsigned dwords) {
			Value *at = b.CreateIntToPtr(b.CreatePtrToInt(handle, b.getInt64Ty()), PointerType::get(ctx, 4));
			return b.CreateAlignedLoad(FixedVectorType::get(b.getInt32Ty(), dwords), at, Align(16));
		};
		// Whether a texture is bound: an unbound slot holds the spare T#, of a pitch no real 1x1 texture has (RDNA4_MTLC_SPARE_PITCH).
		// get_null_texture's null is null outright (Weather's wind map shaders test an optional texture, and their draws were left out).
		// ponytail: a null that reaches here through a select or phi is loaded from; none seen.
		if (name.starts_with("is_null_texture")) {
			Value *t = c->getArgOperand(0)->stripPointerCasts();
			auto *g = dyn_cast<CallInst>(t);
			if (isa<ConstantPointerNull>(t) || (g && g->getCalledFunction() && g->getCalledFunction()->getName().starts_with("air.get_null_texture"))) {
				r = b.getTrue();
			} else {
				Value *d = descriptor(c->getArgOperand(0), 8);
				Value *pitch = b.CreateICmpEQ(b.CreateAnd(b.CreateExtractElement(d, 4), b.getInt32(0xffff)), b.getInt32(0xffff));
				Value *size = b.CreateICmpEQ(b.CreateExtractElement(d, 2), b.getInt32(0));
				r = b.CreateAnd(pitch, size);
			}
			c->replaceAllUsesWith(b.CreateZExtOrTrunc(r, c->getType()));
			gone.push_back(c);
			continue;
		}
		// Level `level` (0-7) of a draw's texture as an image of its own: its level 0 T#, else the host's level table entry past it
		// (RDNA4_MTLC_LEVEL_FIRST; the shader marked rdna4-levels so the host writes it). Draws' shaders only: kernels' tables have none.
		const bool drawStage = (k.getCallingConv() == CallingConv::AMDGPU_PS || k.getCallingConv() == CallingConv::AMDGPU_GS) && gLevelTables;
		// Whether texture `t` has its levels in that table. One read from memory (an argument buffer's) has not: it is a slot of the device's
		// handle pool, and a level's place past it is another texture's T# or none. Its own T# has all its levels, for the hardware's LOD.
		auto hasLevelTable = [&](Value *t) {
			SmallVector<Value *, 4> from = {t};
			SmallPtrSet<Value *, 8> seen;
			while (drawStage && !from.empty()) {
				auto *u = dyn_cast<User>(from.pop_back_val());
				if (!u || !seen.insert(u).second)
					continue;
				if (isa<LoadInst>(u))
					return false;
				if (auto *select = dyn_cast<SelectInst>(u))
					from.append({select->getTrueValue(), select->getFalseValue()});
				else if (auto *phi = dyn_cast<PHINode>(u))
					from.append(phi->value_op_begin(), phi->value_op_end());
				else if (isa<GEPOperator, ExtractValueInst, ExtractElementInst, FreezeInst>(u) || Operator::getOpcode(u) == Instruction::IntToPtr ||
				         Operator::getOpcode(u) == Instruction::PtrToInt || Operator::getOpcode(u) == Instruction::BitCast ||
				         Operator::getOpcode(u) == Instruction::AddrSpaceCast)
					from.push_back(u->getOperand(0));
			}
			return drawStage;
		};
		// Textures 16-30 (their T#s from RDNA4_MTLC_TABLE_TEXTURES_HIGH of the table): their levels at RDNA4_MTLC_LEVEL_FIRST_HIGH, a
		// fragment shader's level 7 of them as level 6 (src/kext/include/rdna4mtlc.h RDNA4_MTLC_LEVEL_SLOT). Which range: the T#'s place in the table.
		// A word of the fragment stage's table
		auto fragmentWord = [&](uint64_t offset, Type *type) -> Value * {
			Value *table = b.CreateOr(b.CreateZExt(k.getArg(gTableArg), b.getInt64Ty()), b.CreateShl(b.CreateZExt(k.getArg(gTableArg + 1), b.getInt64Ty()), 32));
			return b.CreateAlignedLoad(type, b.CreateIntToPtr(b.CreateAdd(table, b.getInt64(offset)), PointerType::get(k.getContext(), 4)), Align(4));
		};
		// The samples of the pass's targets, from the fragment stage's table (the PV host leaves them out: 1)
		auto passSamples = [&]() -> Value * {
			if (k.getCallingConv() != CallingConv::AMDGPU_PS)
				return b.getInt32(1);
			return b.CreateBinaryIntrinsic(Intrinsic::umax, b.CreateLShr(fragmentWord(RDNA4_MTLC_TABLE_ALPHA_TO_COVERAGE, b.getInt32Ty()), 8), b.getInt32(1));
		};
		auto levelDescriptor = [&](Value *texture, Value *level) {
			k.addFnAttr("rdna4-levels");
			Value *table = b.CreateOr(b.CreateZExt(k.getArg(gTableArg), b.getInt64Ty()), b.CreateShl(b.CreateZExt(k.getArg(gTableArg + 1), b.getInt64Ty()), 32));
			Value *high = b.CreateICmpUGE(b.CreateSub(b.CreatePtrToInt(texture, b.getInt64Ty()), table), b.getInt64(RDNA4_MTLC_TABLE_TEXTURES_HIGH));
			if (k.getCallingConv() == CallingConv::AMDGPU_PS)
				level = b.CreateSelect(high, b.CreateBinaryIntrinsic(Intrinsic::umin, level, b.getInt32(RDNA4_MTLC_LEVELS - 2)), level);
			Value *first = b.CreateSelect(high, b.getInt32(static_cast<uint32_t>(RDNA4_MTLC_LEVEL_FIRST_HIGH)), b.getInt32(RDNA4_MTLC_LEVEL_FIRST));
			Value *past = b.CreateAdd(b.CreateMul(level, b.getInt32(RDNA4_MTLC_LEVEL_STRIDE)), b.CreateSub(first, b.getInt32(RDNA4_MTLC_LEVEL_STRIDE)));
			Value *at = b.CreateSelect(b.CreateICmpEQ(level, b.getInt32(0)), b.getInt32(0), past);
			return descriptor(b.CreateGEP(b.getInt8Ty(), texture, b.CreateSExt(at, b.getInt64Ty())), 8);
		};
		// sampleAt(level) for a level that may differ between a wave's lanes, one level at a time: each pass takes the first remaining
		// lane's level (readfirstlane), so the level's T# is loaded as a scalar, and samples for the lanes at that level. Left to the
		// backend, the per-lane T# became a waterfall loop around the sample that SIWholeQuadMode then broke: it saved EXEC for WQM right
		// after the loop, where EXEC is 0, and later restored that 0, so the rest of the shader ran for no lane (Core Animation's Lanczos
		// downscale: a Dock icon gone while its menu was open, issue #131).
		auto perLevel = [&](Value *level, function_ref<Value *(Value *)> sampleAt) -> Value * {
			BasicBlock *head = b.GetInsertBlock();
			BasicBlock *after = head->splitBasicBlock(b.GetInsertPoint(), "level.after");
			BasicBlock *loop = BasicBlock::Create(ctx, "level.loop", &k, after), *one = BasicBlock::Create(ctx, "level.one", &k, after);
			BasicBlock *next = BasicBlock::Create(ctx, "level.next", &k, after);
			head->getTerminator()->setSuccessor(0, loop);
			b.SetInsertPoint(loop);
			Value *first = b.CreateIntrinsic(Intrinsic::amdgcn_readfirstlane, {b.getInt32Ty()}, {level});
			Value *mine = b.CreateICmpEQ(level, first);
			b.CreateCondBr(mine, one, next);
			b.SetInsertPoint(one);
			Value *texel = sampleAt(first);
			BasicBlock *sampled = b.GetInsertBlock();
			b.CreateBr(next);
			b.SetInsertPoint(next);
			PHINode *got = b.CreatePHI(texel->getType(), 2);
			got->addIncoming(PoisonValue::get(texel->getType()), loop);
			got->addIncoming(texel, sampled);
			b.CreateCondBr(mine, after, loop);
			b.SetInsertPoint(after, after->begin());
			return got;
		};
		// An explicit LOD sampled as levels floor(lod) and the next, each at its level 0, blended by the LOD's fraction (a linear mip filter).
		// The callers give the LOD as the sampler takes it (samplerLod). Integer texels are not blended: they are of one level (Metal filters
		// none), and their bits are not floats (a negative one's are a NaN, and the sum took the next level's: -4 for -3).
		auto sampleLevels = [&](Value *lod, function_ref<Value *(Value *)> sampleAt, bool integers = false) -> Value * {
			Type *ft = b.getFloatTy();
			Value *l = b.CreateBinaryIntrinsic(Intrinsic::minnum, b.CreateBinaryIntrinsic(Intrinsic::maxnum, lod, ConstantFP::get(ft, 0.0)),
			                                   ConstantFP::get(ft, RDNA4_MTLC_LEVELS - 1.0));
			Value *whole = b.CreateUnaryIntrinsic(Intrinsic::floor, l), *fraction = b.CreateFSub(l, whole);
			Value *l0 = b.CreateFPToUI(whole, b.getInt32Ty());
			if (integers)
				return perLevel(l0, sampleAt);
			Value *l1 = b.CreateBinaryIntrinsic(Intrinsic::umin, b.CreateAdd(l0, b.getInt32(1)), b.getInt32(RDNA4_MTLC_LEVELS - 1));
			Value *s0 = perLevel(l0, sampleAt), *s1 = perLevel(l1, sampleAt);
			return b.CreateFAdd(s0, b.CreateFMul(b.CreateFSub(s1, s0), b.CreateVectorSplat(4, fraction)));
		};
		// What a texture call returns: {texel, i8 0}, or in older AIR the texel alone (a game's shaders, macOS 10.11 AIR,
		// 2026-12-04). texelType: the texel's type either way.
		auto texelType = [&]() -> Type * { return c->getType()->isStructTy() ? cast<StructType>(c->getType())->getElementType(0) : c->getType(); };
		auto wrapTexel = [&](Value *texel) -> Value * {
			return c->getType()->isStructTy() ? b.CreateInsertValue(b.CreateInsertValue(PoisonValue::get(c->getType()), texel, 0), b.getInt8(0), 1)
			                                  : texel;
		};
		// Between a texture call's shape and its texel stand its qualifiers: ".device_coherent" (Metal 3.2's memory_coherence_device), the
		// plain access here, as a release fence at agent scope orders the writes; then ".i16", ushort coordinates, which every case below
		// widens. Dropped for every shape: what follows the shape is then the texel, whose ".s." or ".u." says how a short one widens.
		std::string texName = name.str();
		if (name.contains("texture_") || name.contains("depth_"))
			for (const StringRef qualifier : {".device_coherent.", ".i16."})
				if (const size_t dot = texName.find('.'); dot != std::string::npos && StringRef(texName).substr(dot).starts_with(qualifier))
					texName.erase(dot, qualifier.size() - 1);
		const StringRef tex = texName;
		// A depth texture call's shape: 1 depth2d, 2 depth2d_array, 3 depthcube(_array), 0 none. The paravirtual host (without
		// RDNA4_DRAW_SCRATCH) keeps the first slice of an array or a cube only: those stay refused there.
		struct {
			unsigned shape;
			bool array, cube;
		} depth = {0, tex.contains("_array."), tex.contains("_depth_cube")};
		if (!tex.contains("_grad.") && (tex.contains("_depth_2d.") || tex.contains("_depth_2d_array.") || depth.cube) &&
		    (getenv("RDNA4_DRAW_SCRATCH") || !(depth.array || depth.cube)))
			depth.shape = depth.cube ? 3 : depth.array ? 2 : 1;
		auto depthCoords = [&](unsigned at) -> std::array<Value *, 3> {   // operand `at` on: the coordinates, an array's slice; the last null in 2D
			Value *xy = c->getArgOperand(at), *slice = depth.array ? c->getArgOperand(at + 1) : nullptr;
			if (depth.cube)
				return cubeCoords(b, xy, slice);
			return {b.CreateExtractElement(xy, uint64_t(0)), b.CreateExtractElement(xy, 1), slice ? b.CreateUIToFP(slice, b.getFloatTy()) : nullptr};
		};
		// (an integer texture's sample too: the hardware gives the stored integers as they are, filtering off; Geekbench 7's path tracer
		// samples a uint sky)
		const bool readInt = tex.starts_with("read_texture_2d.u.v4i") || tex.starts_with("read_texture_2d.s.v4i") ||
		                     tex.starts_with("sample_texture_2d.u.v4i") || tex.starts_with("sample_texture_2d.s.v4i");
		// The general case (imageCall), of the native driver only: for a call none of the cases below knows, and for forms they refuse
		auto image = [&]() {
			return getenv("RDNA4_DRAW_SCRATCH") &&
			       imageCall(b, c, tex, k.getCallingConv() == CallingConv::AMDGPU_PS,
			                 [&](unsigned operand, unsigned dwords) -> Value * {
				                 return operand && constSampler.count(c) ? static_cast<Value *>(constSampler[c]) : descriptor(c->getArgOperand(operand), dwords);
			                 },
			                 wrapTexel, r);
		};
		auto refused = [&]() {   // a write to another level; a sample's minimum LOD, run-time offset, or any offset into an array; a gather's
			const unsigned n = c->arg_size();
			if (tex.starts_with("gather_") && !tex.contains("_cube"))   // (.., i1, offset, [component], access)
				return n > 4 && !isa<Constant>(c->getArgOperand(n - (tex.contains("texture_") ? 3 : 2)));
			if (tex.starts_with("write_texture_"))   // (.., value, level, access)
				return n > 2 && !tex.contains("_buffer_") && !match(c->getArgOperand(n - 2), m_Zero());
			if (!tex.starts_with("sample_") || tex.starts_with("sample_texture_2d.") || n < 7)
				return false;
			if (tex.starts_with("sample_texture_2d_grad."))   // (.., minimum LOD, i1, offset, access)
				return n > 8 && (!isa<Constant>(c->getArgOperand(7)) || !match(c->getArgOperand(5), m_AnyZeroFP()));
			// (.., [i1, offset], i1 level, bias or LOD, minimum LOD, access)
			Value *minLod = c->getArgOperand(n - 2), *offset = c->getArgOperand(n - 6)->getType()->isIntegerTy(1) ? c->getArgOperand(n - 5) : nullptr;
			return (minLod->getType()->isFloatTy() && c->getArgOperand(n - 3)->getType()->isFloatTy() && !match(minLod, m_AnyZeroFP())) ||
			       (offset && (!isa<Constant>(offset) || (tex.contains("_array.") && !match(offset, m_Zero()))));
		};
		const bool wide = tex.contains("texture_") && tex.contains(".v4i64");   // (the cases below would lose the upper halves)
		if ((wide || refused()) && image()) {
		} else if (wide) {
			return f->getName().str() + " is not supported yet";
		} else if (tex.starts_with("sample_texture_2d.v4f") || tex.starts_with("sample_texture_3d.v4f") || tex.starts_with("read_texture_2d.v4f") || readInt) {
			// sample (texture, sampler, float2 coord, i1, int2 offset, i1 level, float bias or LOD, float min LOD, i32) / read (texture,
			// sampler, uint2, int2, lod, i32), or without the sampler and the offset (texture, uint2, lod, i32: WindowServer's). A sample's
			// level false: the float is a bias (0: none); true: an explicit LOD. Float or half texels. A 3D texture's sample: float3, int3.
			const bool sample = tex.starts_with("sample"), cube = tex.starts_with("sample_texture_3d");
			const bool half = tex.starts_with(sample ? (cube ? "sample_texture_3d.v4f16" : "sample_texture_2d.v4f16") : "read_texture_2d.v4f16");
			const bool samplerless = !sample && c->arg_size() >= 3 && c->getArgOperand(1)->getType()->isVectorTy();
			Value *t = descriptor(c->getArgOperand(0), 8), *xy = c->getArgOperand(samplerless ? 1 : 2);
			Value *x = b.CreateExtractElement(xy, uint64_t(0)), *y = b.CreateExtractElement(xy, 1);
			Type *v4f = FixedVectorType::get(b.getFloatTy(), 4);
			Value *texel;
			if (sample) {
				// (the oldest AIR, Cubase's: seven operands, ending with the bias or LOD)
				Value *offset = c->arg_size() > 6 ? c->getArgOperand(4) : nullptr;
				auto *level = c->arg_size() > 6 ? dyn_cast<ConstantInt>(c->getArgOperand(5)) : nullptr;
				Value *value = c->arg_size() > 6 ? c->getArgOperand(6) : nullptr;
				if (!offset || !level)
					return f->getName().str() + " of a level kind not supported yet";
				// A minimum LOD (min_lod_clamp): the _cl forms for an implicit LOD or a bias, an explicit LOD raised to it; outside a fragment
				// shader (level 0 otherwise) the minimum itself as the explicit LOD. Older AIR (Waves' plugin windows) has no minimum: its
				// eighth operand is the trailing i32, and it returns the texel alone.
				Value *minLod = c->arg_size() > 7 ? c->getArgOperand(7) : nullptr;
				const bool clamped = minLod && minLod->getType()->isFloatTy() && !match(minLod, m_AnyZeroFP()),
				           fragment = k.getCallingConv() == CallingConv::AMDGPU_PS;
				if (clamped && (level->isOne() || !fragment)) {
					value = level->isOne() ? b.CreateBinaryIntrinsic(Intrinsic::maxnum, value, minLod) : minLod;
					level = b.getTrue();
				}
				// The offset as the hardware takes it: x [5:0], y [13:8], 6-bit signed; at run time too (MPS's Lanczos scale steps through its
				// taps with one: Weather's wind map), of the level sampled.
				Value *packed = nullptr;
				if (!match(offset, m_Zero())) {
					packed = b.getInt32(0);
					for (unsigned k = 0; k < (cube ? 3u : 2u); k++)
						packed = b.CreateOr(packed, b.CreateShl(b.CreateAnd(b.CreateSExtOrTrunc(b.CreateExtractElement(offset, k), b.getInt32Ty()), 0x3f), 8 * k));
				}
				const bool zero = match(value, m_AnyZeroFP()), lod = level->isOne(), bias = !lod && !zero;
				static const Intrinsic::ID ids[2][2][4] = {   // [3D][offset][plain, bias, lod, lod zero]
					{{Intrinsic::amdgcn_image_sample_2d, Intrinsic::amdgcn_image_sample_b_2d, Intrinsic::amdgcn_image_sample_l_2d, Intrinsic::amdgcn_image_sample_lz_2d},
					 {Intrinsic::amdgcn_image_sample_o_2d, Intrinsic::amdgcn_image_sample_b_o_2d, Intrinsic::amdgcn_image_sample_l_o_2d, Intrinsic::amdgcn_image_sample_lz_o_2d}},
					{{Intrinsic::amdgcn_image_sample_3d, Intrinsic::amdgcn_image_sample_b_3d, Intrinsic::amdgcn_image_sample_l_3d, Intrinsic::amdgcn_image_sample_lz_3d},
					 {Intrinsic::amdgcn_image_sample_o_3d, Intrinsic::amdgcn_image_sample_b_o_3d, Intrinsic::amdgcn_image_sample_l_o_3d, Intrinsic::amdgcn_image_sample_lz_o_3d}}};
				// Only a fragment shader has pixel quads to take derivatives from: elsewhere (vertex shaders, kernels) implicit-LOD samples
				// (and biases) read level 0.
				const bool quads = k.getCallingConv() == CallingConv::AMDGPU_PS;
				const unsigned mode = !quads && !(lod && !zero) ? 3 : bias ? 1 : lod ? (zero ? 3 : 2) : 0;
				const bool cl = clamped && mode < 2;   // (an implicit LOD or a bias in a fragment shader, its minimum after the coordinates)
				static const Intrinsic::ID clIds[2][2][2] = {   // [3D][offset][plain, bias]
					{{Intrinsic::amdgcn_image_sample_cl_2d, Intrinsic::amdgcn_image_sample_b_cl_2d},
					 {Intrinsic::amdgcn_image_sample_cl_o_2d, Intrinsic::amdgcn_image_sample_b_cl_o_2d}},
					{{Intrinsic::amdgcn_image_sample_cl_3d, Intrinsic::amdgcn_image_sample_b_cl_3d},
					 {Intrinsic::amdgcn_image_sample_cl_o_3d, Intrinsic::amdgcn_image_sample_b_cl_o_3d}}};
				Value *sm = constSampler.count(c) ? static_cast<Value *>(constSampler[c]) : descriptor(c->getArgOperand(1), 4);
				SmallVector<Type *, 5> types = {v4f};   // the overloads: the texel, [the bias], the coordinates, the descriptors
				SmallVector<Value *, 11> args = {b.getInt32(15)};
				if (packed)
					args.push_back(packed);
				if (mode == 1) {
					types.push_back(b.getFloatTy());
					args.push_back(value);
				}
				types.push_back(b.getFloatTy());
				args.append({x, y});
				if (cube)
					args.push_back(b.CreateExtractElement(xy, 2));
				if (mode == 2)
					args.push_back(value);
				if (cl)
					args.push_back(minLod);
				types.append({t->getType(), sm->getType()});
				args.append({t, sm, b.getFalse(), b.getInt32(0), b.getInt32(0)});
				if (mode == 2 && !cube && hasLevelTable(c->getArgOperand(0))) {
					// An explicit LOD in a draw's shader (WindowServer's glass blurs each level from the one before, Tahoe); kernels'
					// explicit LODs read level 0 as before
					texel = sampleLevels(samplerLod(b, sm, value), [&](Value *level) -> Value * {
						Value *lt = levelDescriptor(c->getArgOperand(0), level);
						SmallVector<Value *, 10> la = {b.getInt32(15)};
						if (packed)
							la.push_back(packed);
						la.append({x, y, lt, sm, b.getFalse(), b.getInt32(0), b.getInt32(0)});
						return b.CreateIntrinsic(ids[0][packed != nullptr][3], {v4f, b.getFloatTy(), lt->getType(), sm->getType()}, la);
					}, readInt);
				} else
					texel = b.CreateIntrinsic(cl ? clIds[cube][packed != nullptr][mode] : ids[cube][packed != nullptr][mode], types, args);
			} else {
				// The offset is added to the coordinates; a level other than 0 reads that mip level (image_load_mip).
				if (!samplerless && c->arg_size() < 5)
					return f->getName().str() + " without an offset and a LOD is not known";
				Value *offset = samplerless ? ConstantAggregateZero::get(xy->getType()) : c->getArgOperand(3);
				Value *lod = c->getArgOperand(samplerless ? 2 : 4);
				x = b.CreateZExt(x, b.getInt32Ty());   // uint or ushort
				y = b.CreateZExt(y, b.getInt32Ty());

				if (!isa<ConstantAggregateZero>(offset)) {
					x = b.CreateAdd(x, b.CreateSExtOrTrunc(b.CreateExtractElement(offset, uint64_t(0)), b.getInt32Ty()));
					y = b.CreateAdd(y, b.CreateSExtOrTrunc(b.CreateExtractElement(offset, 1), b.getInt32Ty()));
				}

				if (match(lod, m_Zero()))
					texel = b.CreateIntrinsic(Intrinsic::amdgcn_image_load_2d, {v4f, b.getInt32Ty(), t->getType()},
					                          {b.getInt32(15), x, y, t, b.getInt32(0), b.getInt32(0)});
				else
					texel = b.CreateIntrinsic(Intrinsic::amdgcn_image_load_mip_2d, {v4f, b.getInt32Ty(), t->getType()},
					                          {b.getInt32(15), x, y, b.CreateZExtOrTrunc(lod, b.getInt32Ty()), t, b.getInt32(0), b.getInt32(0)});
			}
			if (half)
				texel = b.CreateFPTrunc(texel, FixedVectorType::get(b.getHalfTy(), 4));
			// an integer texture's uint4 / int4 (or ushort4 / short4): the loaded float4's bits, as integer texels are stored. The call
			// returns {texel, i8} or, in older AIR, the texel alone (a game's shaders, 2026-12-04)
			if (readInt)
				texel = b.CreateIntCast(b.CreateBitCast(texel, FixedVectorType::get(b.getInt32Ty(), 4)),
				                        texelType(), tex.starts_with("read_texture_2d.s") || tex.starts_with("sample_texture_2d.s"));
			// {texel, i8 0}, or older AIR's texel alone
			r = wrapTexel(texel);
		} else if (tex.starts_with("sample_texture_2d_grad.v4f")) {
			// (texture, sampler, float2 coord, float2 dPdx, float2 dPdy, float min LOD, i1, int2 offset, i32): explicit gradients
			// (Unity's xlatMtlMain shaders, Daggerfall Unity) as image_sample_d: dsdh, dtdh = dPdx, dsdv, dtdv = dPdy.
			// (older AIR, SDL3's precompiled SDL_Copy_fragment in Steam: seven operands, without the minimum LOD and the i32)
			const bool older = c->arg_size() < 9;
			auto *offset = dyn_cast<Constant>(c->getArgOperand(older ? 6 : 7));

			if (!offset || (!older && !match(c->getArgOperand(5), m_AnyZeroFP())))
				return f->getName().str() + " with a run-time offset or a minimum LOD is not supported yet";
			uint32_t packed = 0;
			for (unsigned i = 0; i < 2; i++)
				if (auto *e = dyn_cast_or_null<ConstantInt>(offset->getAggregateElement(i)))
					packed |= (static_cast<uint32_t>(e->getSExtValue()) & 0x3f) << (8 * i);
			Value *t = descriptor(c->getArgOperand(0), 8);
			Value *sm = constSampler.count(c) ? static_cast<Value *>(constSampler[c]) : descriptor(c->getArgOperand(1), 4);
			Value *xy = c->getArgOperand(2), *dx = c->getArgOperand(3), *dy = c->getArgOperand(4);
			Type *ft = b.getFloatTy(), *v4f = FixedVectorType::get(ft, 4);
			SmallVector<Value *, 13> args = {b.getInt32(15)};
			if (packed)
				args.push_back(b.getInt32(packed));
			args.append({b.CreateExtractElement(dx, uint64_t(0)), b.CreateExtractElement(dx, 1), b.CreateExtractElement(dy, uint64_t(0)),
			             b.CreateExtractElement(dy, 1), b.CreateExtractElement(xy, uint64_t(0)), b.CreateExtractElement(xy, 1), t, sm,
			             b.getFalse(), b.getInt32(0), b.getInt32(0)});
			Value *texel = b.CreateIntrinsic(packed ? Intrinsic::amdgcn_image_sample_d_o_2d : Intrinsic::amdgcn_image_sample_d_2d,
			                                 {v4f, ft, ft, t->getType(), sm->getType()}, args);
			if (tex.starts_with("sample_texture_2d_grad.v4f16"))
				texel = b.CreateFPTrunc(texel, FixedVectorType::get(b.getHalfTy(), 4));
			r = wrapTexel(texel);
		} else if (!depth.shape && tex.starts_with("sample_compare_depth_cube.f32")) {
			r = wrapTexel(ConstantFP::get(b.getFloatTy(), 1.0));   // (the paravirtual host's cubes: nothing to compare with, lit)
		} else if (depth.shape && (tex.starts_with("sample_depth_") || tex.starts_with("sample_compare_depth_"))) {
			// depth2d: sample (texture, sampler, i32, float2 coord, i1, int2 offset, i1 level, float bias or LOD, float min LOD, i32) and
			// sample_compare with the reference after the coordinates (the sampler's DEPTH_COMPARE_FUNC: ref OP texel, 1.0 or 0.0). An array's
			// slice (uint) comes after the coordinates; a cube's have no i1 and offset. The texture's T# is its depth as 32_FLOAT, 64KB_2D
			// (RDNA4MTLTexture descriptor:). Shadow maps (Daggerfall Unity), cascades and point lights' cubes.
			const bool compare = tex.starts_with("sample_compare");
			const unsigned at = 4 + depth.array + compare;                // after the coordinates, the slice and the reference
			const unsigned levelAt = depth.cube ? at : at + 2;            // the i1 level kind, then its value
			if (c->arg_size() < levelAt + 2)
				return f->getName().str() + " with fewer operands than known";
			auto *offset = depth.cube ? nullptr : dyn_cast<Constant>(c->getArgOperand(at + 1));
			auto *level = dyn_cast<ConstantInt>(c->getArgOperand(levelAt));
			Value *value = c->getArgOperand(levelAt + 1);
			// (older AIR, a game's shadow maps: nothing after the value, no minimum LOD and no i32)
			if ((!offset && !depth.cube) || !level || (c->arg_size() > levelAt + 2 && !match(c->getArgOperand(levelAt + 2), m_AnyZeroFP())))
				return f->getName().str() + " with a run-time offset or level kind, or a minimum LOD, is not supported yet";
			const uint32_t packed = offset ? packedOffset(offset) : 0;
			const bool zero = match(value, m_AnyZeroFP()), lod = level->isOne(), bias = !lod && !zero;
			const bool quads = k.getCallingConv() == CallingConv::AMDGPU_PS;   // implicit LODs need pixel quads (as the 2D case)
			// plain, bias (GL's shadow lookups through Apple's GL-on-Metal renderer: OpenMW's shadows), explicit LOD, LOD 0
			const unsigned mode = lod && !zero ? 2 : lod || !quads ? 3 : bias ? 1 : 0;
#define DEPTH_SAMPLES(c, o, shape) {Intrinsic::amdgcn_image_sample_##c##o##shape, Intrinsic::amdgcn_image_sample_##c##b_##o##shape, \
                                    Intrinsic::amdgcn_image_sample_##c##l_##o##shape, Intrinsic::amdgcn_image_sample_##c##lz_##o##shape}
#define DEPTH_SHAPE(shape) {{DEPTH_SAMPLES(, , shape), DEPTH_SAMPLES(, o_, shape)}, {DEPTH_SAMPLES(c_, , shape), DEPTH_SAMPLES(c_, o_, shape)}}
			static const Intrinsic::ID ids[3][2][2][4] = {   // [2D, 2D array, cube][compare][offset][plain, bias, lod, lod zero]
				DEPTH_SHAPE(2d), DEPTH_SHAPE(2darray), DEPTH_SHAPE(cube)};
#undef DEPTH_SHAPE
#undef DEPTH_SAMPLES
			Value *t = descriptor(c->getArgOperand(0), 8);
			Value *sm = constSampler.count(c) ? static_cast<Value *>(constSampler[c]) : descriptor(c->getArgOperand(1), 4);
			Type *ft = b.getFloatTy();
			SmallVector<Value *, 12> args = {b.getInt32(1)};
			if (packed)
				args.push_back(b.getInt32(packed));
			if (mode == 1)   // (LLVM's order: offset, bias, compare value, coordinates)
				args.push_back(value);
			if (compare)
				args.push_back(c->getArgOperand(at - 1));
			for (Value *v : depthCoords(3))
				if (v)
					args.push_back(v);
			if (mode == 2)
				args.push_back(value);
			args.append({t, sm, b.getFalse(), b.getInt32(0), b.getInt32(0)});
			SmallVector<Type *, 5> types = {ft};
			if (mode == 1)
				types.push_back(ft);   // the bias's own overload
			types.append({ft, t->getType(), sm->getType()});
			r = wrapTexel(b.CreateIntrinsic(ids[depth.shape - 1][compare][packed != 0][mode], types, args));
		} else if (depth.shape && (tex.starts_with("gather_depth_") || tex.starts_with("gather_compare_depth_"))) {
			// (texture, sampler, i32, coord[, slice][, reference][, i1, int2 offset], i32): the four depths around the coordinate, or how each
			// compares, at level 0 (image_gather4_lz, _c_lz), in the colour gather's order
			const bool compare = tex.starts_with("gather_compare");
			const unsigned at = 4 + depth.array + compare;
			if (c->arg_size() < at + (depth.cube ? 0 : 2))
				return f->getName().str() + " with fewer operands than known";
			auto *offset = depth.cube ? nullptr : dyn_cast<Constant>(c->getArgOperand(at + 1));
			if (!offset && !depth.cube)
				return f->getName().str() + " with a run-time offset is not supported yet";
			const uint32_t packed = offset ? packedOffset(offset) : 0;
#define DEPTH_GATHERS(shape) {{Intrinsic::amdgcn_image_gather4_lz_##shape, Intrinsic::amdgcn_image_gather4_lz_o_##shape}, \
                              {Intrinsic::amdgcn_image_gather4_c_lz_##shape, Intrinsic::amdgcn_image_gather4_c_lz_o_##shape}}
			static const Intrinsic::ID ids[3][2][2] = {DEPTH_GATHERS(2d), DEPTH_GATHERS(2darray), DEPTH_GATHERS(cube)};   // [shape][compare][offset]
#undef DEPTH_GATHERS
			Value *t = descriptor(c->getArgOperand(0), 8);
			Value *sm = constSampler.count(c) ? static_cast<Value *>(constSampler[c]) : descriptor(c->getArgOperand(1), 4);
			SmallVector<Value *, 12> args = {b.getInt32(1)};
			if (packed)
				args.push_back(b.getInt32(packed));
			if (compare)
				args.push_back(c->getArgOperand(at - 1));
			for (Value *v : depthCoords(3))
				if (v)
					args.push_back(v);
			args.append({t, sm, b.getFalse(), b.getInt32(0), b.getInt32(0)});
			r = wrapTexel(b.CreateIntrinsic(ids[depth.shape - 1][compare][packed != 0],
			                                {FixedVectorType::get(b.getFloatTy(), 4), b.getFloatTy(), t->getType(), sm->getType()}, args));
		} else if (tex.starts_with("read_depth_2d.f32") || (depth.shape == 2 && tex.starts_with("read_depth_2d_array.f32"))) {
			// depth2d read (texture, sampler, i32, uint2 or ushort2, int2 offset, lod, i32): its depth as 32_FLOAT (as the sample
			// above) through image_load(_mip). G-buffer depth in Quake II's ray-traced effects (BeauBender/quake2's ref_metal). Without the
			// sampler: (texture, i32, coord, lod, i32), no offset (MetalGraphicsPlayground's SSAO kernels).
			const bool samplerless = !c->getArgOperand(1)->getType()->isPointerTy();
			Value *t = descriptor(c->getArgOperand(0), 8), *xy = c->getArgOperand(samplerless ? 2 : 3);
			// (an array's slice after the coordinates)
			const unsigned next = (samplerless ? 3 : 4) + depth.array;
			Value *offset = samplerless ? ConstantAggregateZero::get(xy->getType()) : c->getArgOperand(next), *lod = c->getArgOperand(samplerless ? next : next + 1);
			Value *x = b.CreateZExt(b.CreateExtractElement(xy, uint64_t(0)), b.getInt32Ty());
			Value *y = b.CreateZExt(b.CreateExtractElement(xy, 1), b.getInt32Ty());
			if (!isa<ConstantAggregateZero>(offset)) {
				x = b.CreateAdd(x, b.CreateSExtOrTrunc(b.CreateExtractElement(offset, uint64_t(0)), b.getInt32Ty()));
				y = b.CreateAdd(y, b.CreateSExtOrTrunc(b.CreateExtractElement(offset, 1), b.getInt32Ty()));
			}
			SmallVector<Value *, 8> args = {b.getInt32(1), x, y};
			if (depth.array)
				args.push_back(b.CreateZExtOrTrunc(c->getArgOperand(next - 1), b.getInt32Ty()));
			const bool mip = !match(lod, m_Zero());
			if (mip)
				args.push_back(b.CreateZExtOrTrunc(lod, b.getInt32Ty()));
			args.append({t, b.getInt32(0), b.getInt32(0)});
			static const Intrinsic::ID ids[2][2] = {{Intrinsic::amdgcn_image_load_2d, Intrinsic::amdgcn_image_load_mip_2d},
			                                        {Intrinsic::amdgcn_image_load_2darray, Intrinsic::amdgcn_image_load_mip_2darray}};
			Value *d = b.CreateIntrinsic(ids[depth.array][mip], {b.getFloatTy(), b.getInt32Ty(), t->getType()}, args);
			r = wrapTexel(d);
		} else if (tex.starts_with("sample_texture_cube.v4f") || tex.starts_with("sample_texture_cube_array.v4f")) {
			// (texture, sampler, float3 direction, i1 level, float bias or LOD, float min LOD, i32): vkQuake's sky through MoltenVK
			// (2026-11-21). A cube array's (a game's reflections, 2026-12-04): the uint slice after the direction (the texture's slices are
			// its cubes' faces, 6 each, and its T# typed CUBE).
			const bool array = tex.starts_with("sample_texture_cube_array");
			const unsigned at = array ? 4 : 3;   // the i1 level kind
			if (c->arg_size() < at + 2)
				return f->getName().str() + " with fewer operands than known";
			auto *level = dyn_cast<ConstantInt>(c->getArgOperand(at));
			Value *value = c->getArgOperand(at + 1);
			if (!level || (c->arg_size() > at + 2 && !match(c->getArgOperand(at + 2), m_AnyZeroFP())))   // (older AIR: no minimum LOD)
				return f->getName().str() + " with a run-time level kind or a minimum LOD is not supported yet";
			Value *t = descriptor(c->getArgOperand(0), 8), *dir = c->getArgOperand(2);
			Value *sm = constSampler.count(c) ? static_cast<Value *>(constSampler[c]) : descriptor(c->getArgOperand(1), 4);
			Type *ft = b.getFloatTy(), *v4f = FixedVectorType::get(ft, 4);
			const auto [sc, tc, face] = cubeCoords(b, dir, array ? c->getArgOperand(3) : nullptr);
			const bool zero = match(value, m_AnyZeroFP()), lod = level->isOne(), bias = !lod && !zero;
			const bool quads = k.getCallingConv() == CallingConv::AMDGPU_PS;   // implicit LODs need pixel quads (as the 2D case)
			const unsigned mode = !quads && !(lod && !zero) ? 3 : bias ? 1 : lod ? (zero ? 3 : 2) : 0;
			static const Intrinsic::ID ids[4] = {Intrinsic::amdgcn_image_sample_cube, Intrinsic::amdgcn_image_sample_b_cube,
			                                     Intrinsic::amdgcn_image_sample_l_cube, Intrinsic::amdgcn_image_sample_lz_cube};
			SmallVector<Type *, 5> types = {v4f};
			SmallVector<Value *, 10> args = {b.getInt32(15)};
			if (mode == 1) {
				types.push_back(ft);
				args.push_back(value);
			}
			types.push_back(ft);
			args.append({sc, tc, face});
			if (mode == 2)
				args.push_back(value);
			types.append({t->getType(), sm->getType()});
			args.append({t, sm, b.getFalse(), b.getInt32(0), b.getInt32(0)});
			// an explicit LOD in a draw's shader: the cube's levels as the 2D case's (MetalGraphicsPlayground's prefiltered environment)
			Value *texel = mode == 2 && hasLevelTable(c->getArgOperand(0)) ? sampleLevels(samplerLod(b, sm, value), [&](Value *level) -> Value * {
				Value *lt = levelDescriptor(c->getArgOperand(0), level);
				return b.CreateIntrinsic(ids[3], {v4f, ft, lt->getType(), sm->getType()},
				                         {b.getInt32(15), sc, tc, face, lt, sm, b.getFalse(), b.getInt32(0), b.getInt32(0)});
			})
			                                      : b.CreateIntrinsic(ids[mode], types, args);
			if (tex.starts_with("sample_texture_cube.v4f16") || tex.starts_with("sample_texture_cube_array.v4f16"))
				texel = b.CreateFPTrunc(texel, FixedVectorType::get(b.getHalfTy(), 4));
			r = wrapTexel(texel);   // {texel, i8 0}
		} else if (tex.starts_with("gather_texture_2d.v4f")) {
			// (texture, sampler, float2 coord, i1, int2 offset, i32 component, i32): one component of the four texels around the coordinate
			// (MoltenVK's shaders from vkQuake, 2026-11-17), image_gather4 at level 0 with that component's dmask; the order of the four is
			// Metal's and the hardware's alike. A constant offset only.
			auto *offset = dyn_cast<Constant>(c->getArgOperand(4));
			auto *component = dyn_cast<ConstantInt>(c->getArgOperand(5));
			if (!offset || !component || component->getZExtValue() > 3)
				return f->getName().str() + " with a run-time offset or component is not supported yet";
			uint32_t packed = 0;
			for (unsigned k = 0; k < 2; k++)
				if (auto *e = dyn_cast_or_null<ConstantInt>(offset->getAggregateElement(k)))
					packed |= (static_cast<uint32_t>(e->getSExtValue()) & 0x3f) << (8 * k);
			Value *t = descriptor(c->getArgOperand(0), 8), *xy = c->getArgOperand(2);
			Value *sm = constSampler.count(c) ? static_cast<Value *>(constSampler[c]) : descriptor(c->getArgOperand(1), 4);
			Type *v4f = FixedVectorType::get(b.getFloatTy(), 4);
			SmallVector<Value *, 10> args = {b.getInt32(1u << component->getZExtValue())};
			if (packed)
				args.push_back(b.getInt32(packed));
			args.append({b.CreateExtractElement(xy, uint64_t(0)), b.CreateExtractElement(xy, 1), t, sm, b.getFalse(), b.getInt32(0), b.getInt32(0)});
			Value *texel = b.CreateIntrinsic(packed ? Intrinsic::amdgcn_image_gather4_lz_o_2d : Intrinsic::amdgcn_image_gather4_lz_2d,
			                                 {v4f, b.getFloatTy(), t->getType(), sm->getType()}, args);
			if (tex.starts_with("gather_texture_2d.v4f16"))
				texel = b.CreateFPTrunc(texel, FixedVectorType::get(b.getHalfTy(), 4));
			r = wrapTexel(texel);   // {texel, i8 0}
		} else if (tex.starts_with("sample_texture_2d_array.v4f")) {
			// (texture, sampler, float2 coord, uint slice, i1, int2 offset, i1 level, float bias or LOD, float min LOD, i32): kitty's glyph
			// atlas through AppleMetalOpenGLRenderer (2026-11-12). The slice is the T#'s array layer, given as a float. An explicit LOD as
			// given; else, in a fragment shader, from its quads (with the bias), elsewhere level 0.
			const bool half = tex.starts_with("sample_texture_2d_array.v4f16");
			// (older AIR, Cubase's text: eight operands, without the minimum LOD and the i32)
			auto *level = c->arg_size() >= 8 ? dyn_cast<ConstantInt>(c->getArgOperand(6)) : nullptr;
			Value *minLod = c->arg_size() >= 10 ? c->getArgOperand(8) : nullptr;
			if (!level || !match(c->getArgOperand(5), m_Zero()) || (minLod && !match(minLod, m_AnyZeroFP())))
				return f->getName().str() + " with an offset, a minimum LOD or a run-time level flag is not supported yet";
			Value *t = descriptor(c->getArgOperand(0), 8), *xy = c->getArgOperand(2), *value = c->getArgOperand(7);
			Value *sm = constSampler.count(c) ? static_cast<Value *>(constSampler[c]) : descriptor(c->getArgOperand(1), 4);
			Value *x = b.CreateExtractElement(xy, uint64_t(0)), *y = b.CreateExtractElement(xy, 1);
			Value *slice = b.CreateUIToFP(c->getArgOperand(3), b.getFloatTy());
			const bool zero = match(value, m_AnyZeroFP()), lod = level->isOne(), quads = k.getCallingConv() == CallingConv::AMDGPU_PS;
			Type *v4f = FixedVectorType::get(b.getFloatTy(), 4), *fl = b.getFloatTy();
			Value *texel;
			if (lod && !zero)
				texel = b.CreateIntrinsic(Intrinsic::amdgcn_image_sample_l_2darray, {v4f, fl, t->getType(), sm->getType()},
				                          {b.getInt32(15), x, y, slice, value, t, sm, b.getFalse(), b.getInt32(0), b.getInt32(0)});
			else if (!lod && !zero && quads)
				texel = b.CreateIntrinsic(Intrinsic::amdgcn_image_sample_b_2darray, {v4f, fl, fl, t->getType(), sm->getType()},
				                          {b.getInt32(15), value, x, y, slice, t, sm, b.getFalse(), b.getInt32(0), b.getInt32(0)});
			else if (!lod && quads)
				texel = b.CreateIntrinsic(Intrinsic::amdgcn_image_sample_2darray, {v4f, fl, t->getType(), sm->getType()},
				                          {b.getInt32(15), x, y, slice, t, sm, b.getFalse(), b.getInt32(0), b.getInt32(0)});
			else
				texel = b.CreateIntrinsic(Intrinsic::amdgcn_image_sample_lz_2darray, {v4f, fl, t->getType(), sm->getType()},
				                          {b.getInt32(15), x, y, slice, t, sm, b.getFalse(), b.getInt32(0), b.getInt32(0)});
			if (half)
				texel = b.CreateFPTrunc(texel, FixedVectorType::get(b.getHalfTy(), 4));
			// {texel, i8 0}, or older AIR's texel alone
			r = wrapTexel(texel);
		} else if (tex.starts_with("read_texture_2d_array.v4f")) {
			// AIR uses either (texture, xy, slice, lod, ...) or (texture, sampler, xy, slice, offset, lod, ...).
			const bool half = tex.starts_with("read_texture_2d_array.v4f16");
			const bool sampler = c->arg_size() > 1 && c->getArgOperand(1)->getType()->isPointerTy();
			unsigned coord = sampler ? 2 : 1;
			auto isPair = [](Type *ty) {
				auto *v = dyn_cast<FixedVectorType>(ty);
				return v && v->getNumElements() == 2 && v->getElementType()->isIntegerTy();
			};
			if (c->arg_size() <= (sampler ? 5u : 3u) || !isPair(c->getArgOperand(coord)->getType()) ||
			    !c->getArgOperand(coord + 1)->getType()->isIntegerTy() || (sampler && !isPair(c->getArgOperand(4)->getType())) ||
			    !c->getArgOperand(sampler ? 5 : 3)->getType()->isIntegerTy())
				return f->getName().str() + " has an unknown array read signature";
			Value *t = descriptor(c->getArgOperand(0), 8), *xy = c->getArgOperand(coord), *lod = c->getArgOperand(sampler ? 5 : 3);
			auto axis = [&](uint64_t i) {
				Value *v = b.CreateZExtOrTrunc(b.CreateExtractElement(xy, i), b.getInt32Ty());
				if (sampler)
					v = b.CreateAdd(v, b.CreateSExtOrTrunc(b.CreateExtractElement(c->getArgOperand(4), i), b.getInt32Ty()));
				return v;
			};
			Value *x = axis(0), *y = axis(1);
			Value *slice = b.CreateZExtOrTrunc(c->getArgOperand(coord + 1), b.getInt32Ty());
			Type *v4f = FixedVectorType::get(b.getFloatTy(), 4);
			Value *texel = match(lod, m_Zero())
			                   ? b.CreateIntrinsic(Intrinsic::amdgcn_image_load_2darray, {v4f, b.getInt32Ty(), t->getType()},
			                                       {b.getInt32(15), x, y, slice, t, b.getInt32(0), b.getInt32(0)})
			                   : b.CreateIntrinsic(Intrinsic::amdgcn_image_load_mip_2darray, {v4f, b.getInt32Ty(), t->getType()},
			                                       {b.getInt32(15), x, y, slice, b.CreateZExtOrTrunc(lod, b.getInt32Ty()), t, b.getInt32(0), b.getInt32(0)});
			if (half)
				texel = b.CreateFPTrunc(texel, FixedVectorType::get(b.getHalfTy(), 4));
			r = wrapTexel(texel);   // {texel, i8 0}
		} else if (tex.starts_with("atomic_fetch_") && tex.contains("_explicit_texture_2d.") && !tex.contains(".v4i64")) {
			// atomic_fetch_<op>_explicit_texture_2d.{u,s}.v4i32 (texture, uint2 coord, int2 offset, uint4 value, i32 order, i32 scope): the old texel in x;
			// an older form is without the offset
			// (vkQuake's depth pyramid ORs into an R32Uint image); the image atomic on .x, relaxed as Metal's texture atomics are
			static const std::map<std::string, Intrinsic::ID> ops = {
				{"or", Intrinsic::amdgcn_image_atomic_or_2d}, {"and", Intrinsic::amdgcn_image_atomic_and_2d},
				{"xor", Intrinsic::amdgcn_image_atomic_xor_2d}, {"add", Intrinsic::amdgcn_image_atomic_add_2d},
				{"sub", Intrinsic::amdgcn_image_atomic_sub_2d}, {"min", Intrinsic::amdgcn_image_atomic_umin_2d},
				{"max", Intrinsic::amdgcn_image_atomic_umax_2d}};
			StringRef rest = tex.drop_front(strlen("atomic_fetch_"));
			const std::string what = rest.substr(0, rest.find("_explicit")).str();
			auto it = ops.find(what);
			auto *vt = dyn_cast<FixedVectorType>(c->getType());
			if (it == ops.end() || !vt || !vt->getElementType()->isIntegerTy(32) || c->arg_size() < 3)
				return f->getName().str() + " is not supported yet";
			Intrinsic::ID op = it->second;   // an int texture's min and max are signed
			if (tex.contains("_texture_2d.s.") && what == "min")
				op = Intrinsic::amdgcn_image_atomic_smin_2d;
			else if (tex.contains("_texture_2d.s.") && what == "max")
				op = Intrinsic::amdgcn_image_atomic_smax_2d;
			Value *t = descriptor(c->getArgOperand(0), 8), *xy = c->getArgOperand(1);
			Value *x = b.CreateZExtOrTrunc(b.CreateExtractElement(xy, uint64_t(0)), b.getInt32Ty());
			Value *y = b.CreateZExtOrTrunc(b.CreateExtractElement(xy, 1), b.getInt32Ty());
			const unsigned valueAt = c->arg_size() >= 6 ? 3 : 2;
			if (valueAt == 3) {
				x = b.CreateAdd(x, b.CreateSExtOrTrunc(b.CreateExtractElement(c->getArgOperand(2), uint64_t(0)), b.getInt32Ty()));
				y = b.CreateAdd(y, b.CreateSExtOrTrunc(b.CreateExtractElement(c->getArgOperand(2), 1), b.getInt32Ty()));
			}
			Value *value = b.CreateExtractElement(c->getArgOperand(valueAt), uint64_t(0));
			Value *old = b.CreateIntrinsic(op, {b.getInt32Ty(), b.getInt32Ty(), t->getType()},
			                               {value, x, y, t, b.getInt32(0), b.getInt32(0)});
			r = b.CreateInsertElement(ConstantVector::get({b.getInt32(0), b.getInt32(0), b.getInt32(0), b.getInt32(1)}), old, uint64_t(0));
		} else if (tex.starts_with("read_texture_buffer_1d.v4f") || tex.starts_with("read_texture_buffer_1d.u.v4i") ||
		           tex.starts_with("read_texture_buffer_1d.s.v4i")) {
			// (texture, uint coord, i32), or (texture, sampler, uint coord, i32) from newer compilers (AIR 2.8, macOS Tahoe 26.7): a texture
			// made from a buffer (vkQuake's palette, Sublime Text's GL buffer textures), which the host gives as one linear row, or as rows
			// of 16384 texels when longer (a T# holds at most 16384): texel x at (x % 16384, x / 16384). The sampler is not used.
			const bool half = tex.starts_with("read_texture_buffer_1d.v4f16");
			const unsigned coord = c->getArgOperand(1)->getType()->isPointerTy() ? 2 : 1;
			Value *t = descriptor(c->getArgOperand(0), 8), *x = b.CreateZExtOrTrunc(c->getArgOperand(coord), b.getInt32Ty());
			Type *v4f = FixedVectorType::get(b.getFloatTy(), 4);
			Value *texel = b.CreateIntrinsic(Intrinsic::amdgcn_image_load_2d, {v4f, b.getInt32Ty(), t->getType()},
			                                 {b.getInt32(15), b.CreateAnd(x, 16383), b.CreateLShr(x, 14), t, b.getInt32(0), b.getInt32(0)});
			if (half)
				texel = b.CreateFPTrunc(texel, FixedVectorType::get(b.getHalfTy(), 4));
			// an integer buffer's (GL's isamplerBuffer and usamplerBuffer): the loaded float4's bits, as read_texture_2d's above
			if (!tex.starts_with("read_texture_buffer_1d.v4f"))
				texel = b.CreateIntCast(b.CreateBitCast(texel, FixedVectorType::get(b.getInt32Ty(), 4)),
				                        texelType(), tex.starts_with("read_texture_buffer_1d.s"));
			r = wrapTexel(texel);   // {texel, i8 0}
		} else if (tex.starts_with("sample_texture_1d_array.v4f")) {
			// (texture, sampler, float x, uint slice, i1, int offset, i1 level, float bias or LOD, float min LOD, i32): WindowServer's colour
			// lookup tables, one mip level, so read at level 0 (sample_lz); the slice is the T#'s array layer, given as a float.
			const bool half = tex.starts_with("sample_texture_1d_array.v4f16");
			if (c->arg_size() < 10 || !match(c->getArgOperand(5), m_Zero()) || !match(c->getArgOperand(8), m_AnyZeroFP()))
				return f->getName().str() + " with an offset or a minimum LOD is not supported yet";
			Value *t = descriptor(c->getArgOperand(0), 8);
			Value *sm = constSampler.count(c) ? static_cast<Value *>(constSampler[c]) : descriptor(c->getArgOperand(1), 4);
			Value *slice = b.CreateUIToFP(c->getArgOperand(3), b.getFloatTy());
			Type *v4f = FixedVectorType::get(b.getFloatTy(), 4);
			Value *texel = b.CreateIntrinsic(Intrinsic::amdgcn_image_sample_lz_1darray, {v4f, b.getFloatTy(), t->getType(), sm->getType()},
			                                 {b.getInt32(15), c->getArgOperand(2), slice, t, sm, b.getFalse(), b.getInt32(0), b.getInt32(0)});
			if (half)
				texel = b.CreateFPTrunc(texel, FixedVectorType::get(b.getHalfTy(), 4));
			r = wrapTexel(texel);   // {texel, i8 0}
		} else if (tex.starts_with("write_texture_2d.v4f") || tex.starts_with("write_texture_2d.u.v4i") || tex.starts_with("write_texture_2d.s.v4i")) {
			// (texture, uint2 or ushort2 coord, float4 or half4 value, i32 lod, i32 access); or an integer texture's uint4 / int4 (or
			// ushort4 / short4) value (VideoToolbox's VTMTSComputeFunction), stored as the bits of a float4 as Mesa does: the intrinsic
			// takes float data only, and the T#'s integer format writes the bits
			if (c->arg_size() < 4 || !match(c->getArgOperand(3), m_Zero()))
				return f->getName().str() + " to a level other than 0 is not supported yet";
			Value *t = descriptor(c->getArgOperand(0), 8), *xy = c->getArgOperand(1), *value = c->getArgOperand(2);
			Type *v4f = FixedVectorType::get(b.getFloatTy(), 4), *v4i = FixedVectorType::get(b.getInt32Ty(), 4);
			if (!tex.starts_with("write_texture_2d.v4f"))
				value = b.CreateBitCast(b.CreateIntCast(value, v4i, tex.starts_with("write_texture_2d.s")), v4f);
			else if (value->getType() != v4f)
				value = b.CreateFPExt(value, v4f);
			Value *x = b.CreateZExt(b.CreateExtractElement(xy, uint64_t(0)), b.getInt32Ty()), *y = b.CreateZExt(b.CreateExtractElement(xy, 1), b.getInt32Ty());
			b.CreateIntrinsic(Intrinsic::amdgcn_image_store_2d, {v4f, b.getInt32Ty(), t->getType()}, {value, b.getInt32(15), x, y, t, b.getInt32(0), b.getInt32(0)});
		} else if (tex.starts_with("write_texture_3d.") || tex.starts_with("write_texture_2d_array.")) {
			// 3D: (texture, uint3 coord, value, i32 lod, i32 access); 2D array: (texture, uint2 coord, uint slice, value, i32 lod, i32
			// access). Float or half texels, or an integer texture's bits as write_texture_2d's. Unity's post-processing bakes its colour
			// grading table into a 3D texture this way (Daggerfall Unity, 2026-11-22). Level 0 only.
			const bool array = tex.starts_with("write_texture_2d_array.");
			const unsigned vi = array ? 3 : 2;
			if (c->arg_size() < vi + 2 || !match(c->getArgOperand(vi + 1), m_Zero()))
				return f->getName().str() + " to a level other than 0 is not supported yet";
			const StringRef kind = tex.drop_front(array ? strlen("write_texture_2d_array.") : strlen("write_texture_3d."));
			Value *t = descriptor(c->getArgOperand(0), 8), *xyz = c->getArgOperand(1), *value = c->getArgOperand(vi);
			Type *v4f = FixedVectorType::get(b.getFloatTy(), 4), *v4i = FixedVectorType::get(b.getInt32Ty(), 4);
			if (!kind.starts_with("v4f"))
				value = b.CreateBitCast(b.CreateIntCast(value, v4i, kind.starts_with("s.")), v4f);
			else if (value->getType() != v4f)
				value = b.CreateFPExt(value, v4f);
			auto coord = [&](Value *v, unsigned i) { return b.CreateZExtOrTrunc(b.CreateExtractElement(v, uint64_t(i)), b.getInt32Ty()); };
			Value *z = array ? b.CreateZExtOrTrunc(c->getArgOperand(2), b.getInt32Ty()) : coord(xyz, 2);
			b.CreateIntrinsic(array ? Intrinsic::amdgcn_image_store_2darray : Intrinsic::amdgcn_image_store_3d, {v4f, b.getInt32Ty(), t->getType()},
			                  {value, b.getInt32(15), coord(xyz, 0), coord(xyz, 1), z, t, b.getInt32(0), b.getInt32(0)});
		} else if (tex.starts_with("read_texture_3d.v4f") || tex.starts_with("read_texture_3d.u.v4i") || tex.starts_with("read_texture_3d.s.v4i")) {
			// (texture, sampler, uint3 coord, int3 offset, i32 lod, i32): the offset added, a level other than 0 through image_load_mip.
			// Older AIR has no sampler and no offset: (texture, uint3 coord, i32 lod) (a game's, 2026-12-04). An integer texture's
			// uint4 / int4: the loaded float4's bits, as the 2D case.
			const bool samplerless = c->arg_size() >= 3 && c->getArgOperand(1)->getType()->isVectorTy();
			if (c->arg_size() < (samplerless ? 3u : 5u))
				return f->getName().str() + " with fewer operands than known";
			Value *t = descriptor(c->getArgOperand(0), 8), *xyz = c->getArgOperand(samplerless ? 1 : 2);
			Value *lod = c->getArgOperand(samplerless ? 2 : 4);
			Value *offset = samplerless ? ConstantAggregateZero::get(xyz->getType()) : c->getArgOperand(3);
			Value *v[3];
			for (unsigned i = 0; i < 3; i++) {
				v[i] = b.CreateZExtOrTrunc(b.CreateExtractElement(xyz, uint64_t(i)), b.getInt32Ty());
				if (!isa<ConstantAggregateZero>(offset))
					v[i] = b.CreateAdd(v[i], b.CreateSExtOrTrunc(b.CreateExtractElement(offset, uint64_t(i)), b.getInt32Ty()));
			}
			Type *v4f = FixedVectorType::get(b.getFloatTy(), 4);
			Value *texel = match(lod, m_Zero())
			                   ? b.CreateIntrinsic(Intrinsic::amdgcn_image_load_3d, {v4f, b.getInt32Ty(), t->getType()},
			                                       {b.getInt32(15), v[0], v[1], v[2], t, b.getInt32(0), b.getInt32(0)})
			                   : b.CreateIntrinsic(Intrinsic::amdgcn_image_load_mip_3d, {v4f, b.getInt32Ty(), t->getType()},
			                                       {b.getInt32(15), v[0], v[1], v[2], b.CreateZExtOrTrunc(lod, b.getInt32Ty()), t, b.getInt32(0),
			                                        b.getInt32(0)});
			if (tex.starts_with("read_texture_3d.v4f16"))
				texel = b.CreateFPTrunc(texel, FixedVectorType::get(b.getHalfTy(), 4));
			else if (!tex.starts_with("read_texture_3d.v4f"))
				texel = b.CreateIntCast(b.CreateBitCast(texel, FixedVectorType::get(b.getInt32Ty(), 4)), texelType(), tex.starts_with("read_texture_3d.s"));
			r = wrapTexel(texel);   // {texel, i8 0}
		} else if (tex.starts_with("gather_texture_2d_array.v4f")) {
			// (texture, sampler, float2 coord, uint slice, i1, int2 offset, i32 component, i32): as gather_texture_2d's, the slice the
			// T#'s array layer as a float
			auto *offset = dyn_cast<Constant>(c->getArgOperand(5));
			auto *component = dyn_cast<ConstantInt>(c->getArgOperand(6));
			if (!offset || !component || component->getZExtValue() > 3)
				return f->getName().str() + " with a run-time offset or component is not supported yet";
			uint32_t packed = 0;
			for (unsigned i = 0; i < 2; i++)
				if (auto *e = dyn_cast_or_null<ConstantInt>(offset->getAggregateElement(i)))
					packed |= (static_cast<uint32_t>(e->getSExtValue()) & 0x3f) << (8 * i);
			Value *t = descriptor(c->getArgOperand(0), 8), *xy = c->getArgOperand(2);
			Value *sm = constSampler.count(c) ? static_cast<Value *>(constSampler[c]) : descriptor(c->getArgOperand(1), 4);
			Type *v4f = FixedVectorType::get(b.getFloatTy(), 4);
			SmallVector<Value *, 11> args = {b.getInt32(1u << component->getZExtValue())};
			if (packed)
				args.push_back(b.getInt32(packed));
			args.append({b.CreateExtractElement(xy, uint64_t(0)), b.CreateExtractElement(xy, 1), b.CreateUIToFP(c->getArgOperand(3), b.getFloatTy()),
			             t, sm, b.getFalse(), b.getInt32(0), b.getInt32(0)});
			Value *texel = b.CreateIntrinsic(packed ? Intrinsic::amdgcn_image_gather4_lz_o_2darray : Intrinsic::amdgcn_image_gather4_lz_2darray,
			                                 {v4f, b.getFloatTy(), t->getType(), sm->getType()}, args);
			if (tex.starts_with("gather_texture_2d_array.v4f16"))
				texel = b.CreateFPTrunc(texel, FixedVectorType::get(b.getHalfTy(), 4));
			r = wrapTexel(texel);   // {texel, i8 0}
		} else if (name.starts_with("fence_texture_")) {   // the thread's texture writes seen by its reads after: their memory, in order
			b.CreateFence(AtomicOrdering::AcquireRelease, ctx.getOrInsertSyncScopeID("agent"));
		} else if (name == "rdna4_log") {   // (lowerLogs) the address of the command buffer's log, from the stage's table
			static const bool native = getenv("RDNA4_DRAW_SCRATCH") != nullptr;   // (the paravirtual host's tables have none)
			unsigned sizes = 0;
			if (!native) {
				r = b.getInt64(0);
			} else if (k.getCallingConv() == CallingConv::AMDGPU_PS) {   // (a helper lane's writes are dropped, so are its logs)
				r = b.CreateSelect(b.CreateIntrinsic(Intrinsic::amdgcn_ps_live, {}), fragmentWord(RDNA4_MTLC_STATE_LOG - 0x800u, b.getInt64Ty()), b.getInt64(0));
			} else if (!k.getFnAttribute("rdna4-size-x-arg").getValueAsString().getAsInteger(10, sizes)) {
				Value *at = b.CreateIntToPtr(b.CreateAdd(k.getArg(sizes + 6), b.getInt64(RDNA4_MTLC_KERNEL_TABLE_LOG)), PointerType::get(ctx, 4));
				r = b.CreateAlignedLoad(b.getInt64Ty(), at, Align(8));
			} else {
				r = fragmentWord(RDNA4_MTLC_STATE_LOG - 0x400u, b.getInt64Ty());   // (the vertex stage's table)
			}
		} else if (name == "rdna4_checks") {   // (AccessChecks) the address of the encoder's block, from the stage's table
			unsigned sizes = 0;
			if (k.getCallingConv() == CallingConv::AMDGPU_PS)
				r = fragmentWord(RDNA4_MTLC_STATE_CHECKS - 0x800u, b.getInt64Ty());
			else if (!k.getFnAttribute("rdna4-size-x-arg").getValueAsString().getAsInteger(10, sizes))
				r = b.CreateAlignedLoad(b.getInt64Ty(), b.CreateIntToPtr(b.CreateAdd(k.getArg(sizes + 6), b.getInt64(RDNA4_MTLC_KERNEL_TABLE_CHECKS)),
				                                                         PointerType::get(ctx, 4)), Align(8));
			else
				r = fragmentWord(RDNA4_MTLC_STATE_CHECKS - 0x400u, b.getInt64Ty());
		} else if (name == "rdna4_group_bytes") {   // (AccessChecks) a kernel's: of its threadgroup buffer n
			unsigned sizes = 0;
			if (k.getFnAttribute("rdna4-size-x-arg").getValueAsString().getAsInteger(10, sizes))
				return "a threadgroup buffer outside a kernel";
			Value *at = b.CreateAdd(k.getArg(sizes + 6), b.CreateZExt(b.CreateShl(c->getArgOperand(0), 2), b.getInt64Ty()));
			r = b.CreateAlignedLoad(b.getInt32Ty(), b.CreateIntToPtr(b.CreateAdd(at, b.getInt64(RDNA4_MTLC_KERNEL_TABLE_GROUP_BYTES)), PointerType::get(ctx, 4)), Align(4));
		} else if (name.starts_with("get_sample_position.")) {   // the pass's, as the rasteriser has them (RDNA4_MTLC_TABLE_SAMPLE_POSITIONS)
			Value *all = k.getCallingConv() == CallingConv::AMDGPU_PS ? fragmentWord(RDNA4_MTLC_TABLE_SAMPLE_POSITIONS, b.getInt64Ty()) : b.getInt64(0);
			Value *sample = b.CreateShl(b.CreateAnd(c->getArgOperand(0), 7), 3);
			Value *xy = b.CreateTrunc(b.CreateLShr(all, b.CreateZExt(sample, b.getInt64Ty())), b.getInt32Ty());
			r = PoisonValue::get(c->getType());
			for (unsigned axis = 0; axis < 2; axis++) {
				Value *at = b.CreateXor(b.CreateAnd(b.CreateLShr(xy, 4 * axis), 15), 8);   // + 8: from the pixel's corner
				r = b.CreateInsertElement(r, b.CreateFMul(b.CreateUIToFP(at, b.getFloatTy()), ConstantFP::get(b.getFloatTy(), 1.0 / 16)), axis);
			}
		} else if (name.starts_with("simdgroup_matrix_8x8_init_filled.")) {   // (every element the same: also those of a lane's 64 that are not its own)
			r = b.CreateVectorSplat(cast<FixedVectorType>(c->getType())->getElementCount(), c->getArgOperand(0));
		} else if (name.starts_with("simdgroup_matrix_8x8_init_diag.")) {   // a lane's own two elements (matrixMultiplyAccumulate): row and columns
			Value *lane = b.CreateIntrinsic(Intrinsic::amdgcn_mbcnt_lo, {}, {b.getInt32(-1), b.getInt32(0)}), *x = c->getArgOperand(0);
			auto bit = [&](unsigned k, unsigned to) { return b.CreateShl(b.CreateAnd(b.CreateLShr(lane, k), 1), to); };
			Value *row = b.CreateOr(b.CreateOr(bit(4, 2), bit(2, 1)), bit(1, 0)), *column = b.CreateOr(bit(3, 2), bit(0, 1));
			r = Constant::getNullValue(c->getType());
			for (unsigned e = 0; e < 2; e++)
				r = b.CreateInsertElement(r, b.CreateSelect(b.CreateICmpEQ(row, b.CreateOr(column, e)), x, Constant::getNullValue(x->getType())), uint64_t(e));
		} else if (name.starts_with("simdgroup_matrix_8x8_load.") || name.starts_with("simdgroup_matrix_8x8_store.")) {
			r = matrixMemory(b, c, name.starts_with("simdgroup_matrix_8x8_store."));
		} else if (name.starts_with("get_simdgroup_size.")) {   // (such a kernel stays in waves of 32: compile's simdArgs)
			r = ConstantInt::get(c->getType(), 32);
		} else if (name.starts_with("get_thread_index_in_simdgroup.")) {   // (as [[thread_index_in_simdgroup]]; waves of 32 too)
			r = b.CreateZExtOrTrunc(b.CreateIntrinsic(Intrinsic::amdgcn_mbcnt_lo, {}, {b.getInt32(-1), b.getInt32(0)}), c->getType());
		} else if (name == "atomic.fence" || name.starts_with("load.system_coherent.") || name.starts_with("store.system_coherent.")) {
			// MLX's fences between the CPU and the card (fence.metal): coherent(system) memory, atomic at the system's scope
			if (name == "atomic.fence") {
				// (mem_flags, order, scope): order 0 relaxed, nothing to do; scope 1 threadgroup, 2 device, 4 SIMD group, else the system's
				const auto *order = dyn_cast<ConstantInt>(c->getArgOperand(1)), *scope = dyn_cast<ConstantInt>(c->getArgOperand(2));
				const uint64_t of = scope ? scope->getZExtValue() : 0;
				if (!order || order->getZExtValue())
					b.CreateFence(AtomicOrdering::SequentiallyConsistent, of == 1   ? ctx.getOrInsertSyncScopeID("workgroup")
					                                                      : of == 2 ? ctx.getOrInsertSyncScopeID("agent")
					                                                      : of == 4 ? ctx.getOrInsertSyncScopeID("wavefront")
					                                                                : static_cast<SyncScope::ID>(SyncScope::System));
			} else if (name.starts_with("load.")) {
				LoadInst *l = b.CreateAlignedLoad(c->getType(), c->getArgOperand(0), Align(c->getType()->getPrimitiveSizeInBits() / 8), true);
				l->setAtomic(AtomicOrdering::SequentiallyConsistent, SyncScope::System);
				r = l;
			} else {
				Value *v = c->getArgOperand(0), *to = c->getArgOperand(1);
				if (v->getType()->isPointerTy())
					std::swap(v, to);
				b.CreateAlignedStore(v, to, Align(v->getType()->getPrimitiveSizeInBits() / 8), true)->setAtomic(AtomicOrdering::SequentiallyConsistent, SyncScope::System);
			}
		} else if (name == "simd_is_helper_thread") {
			r = b.CreateNot(b.CreateIntrinsic(b.getInt1Ty(), Intrinsic::amdgcn_live_mask, {}));
		} else if (name == "discard_fragment") {   // fragment only: the lane is demoted, its export and writes are dropped
			// (the fence is for LLVM alone and makes no code: a write before the discard stands, though one after it goes to the same place)
			b.CreateFence(AtomicOrdering::SequentiallyConsistent, SyncScope::SingleThread);
			b.CreateIntrinsic(Intrinsic::amdgcn_wqm_demote, {}, {b.getFalse()});
		} else if (name == "get_read_sampler") {
			r = PoisonValue::get(c->getType());   // read_texture's sampler operand: unused
		} else if (op.starts_with("unpack.") || op.starts_with("pack.")) {
			r = packOp(b, op, c);
			if (!r)
				return f->getName().str() + " is not supported yet";
		} else if (name.starts_with("simdgroup_matrix_8x8_multiply_accumulate.")) {
			r = gMatrixUnits ? matrixMark(b, c) : matrixMultiplyAccumulate(b, c);
		} else if (op.starts_with("simd_") || op.starts_with("quad_")) {   // (a quad's xor: index 0-3 keeps the lane in its quad)
			const bool fragment = c->getFunction()->getCallingConv() == CallingConv::AMDGPU_PS;
			// A quad whose pixels are all discarded leaves the group, as on Apple's GPUs. Its helper lanes, which did not run the discard, are
			// still there: a demote that takes no pixel puts EXEC right.
			if (fragment && gDiscards && op.starts_with("simd_"))
				b.CreateIntrinsic(Intrinsic::amdgcn_wqm_demote, {}, {b.CreateIntrinsic(b.getInt1Ty(), Intrinsic::amdgcn_live_mask, {})});
			r = simdOp(b, op, c);
			if (!r)
				return f->getName().str() + " is not supported yet";
			if (fragment && c->getType()->getScalarSizeInBits() <= 32) {   // over the quad's helper lanes too, as Apple's GPUs: in whole-quad mode
				auto *vt = dyn_cast<FixedVectorType>(r->getType());
				Value *whole = vt ? PoisonValue::get(vt) : nullptr;
				for (unsigned k = 0; k < (vt ? vt->getNumElements() : 1); k++) {
					Value *e = vt ? b.CreateExtractElement(r, k) : r;
					Type *t = e->getType(), *bits = b.getIntNTy(t->getPrimitiveSizeInBits());
					e = b.CreateIntrinsic(Intrinsic::amdgcn_wqm, {b.getInt32Ty()}, {b.CreateZExt(b.CreateBitCast(e, bits), b.getInt32Ty())});
					e = b.CreateBitCast(b.CreateTrunc(e, bits), t);
					whole = vt ? b.CreateInsertElement(whole, e, k) : e;
				}
				r = whole;
			}
		} else if (op == "is_uniform" && onlyAssumed(c)) {
			// a promise to the compiler that a value is the same across the SIMD group (MPS's AMD convolution kernels): dropped, as
			// assume(true). Any other use of the answer is still refused below.
			r = b.getTrue();
		} else if (name == "wg.barrier") {
			// (memory flags: 1 device, 2 threadgroup, 4 texture; scope): fence, the hardware barrier, fence. A texture write is memory the
			// device sees too (a barrier after one orders it at the agent's scope, as Metal's mem_texture says). One that provably orders
			// LDS alone is relaxed after optimisation by relaxLocalBarriers() below, never here: the optimiser must not move a load of
			// memory a device sees across a barrier that is still that.
			const SyncScope::ID scope = ctx.getOrInsertSyncScopeID(cast<ConstantInt>(c->getArgOperand(0))->getZExtValue() & (1 | 4) ? "agent" : "workgroup");
			b.CreateFence(AtomicOrdering::Release, scope);
			b.CreateIntrinsic(Intrinsic::amdgcn_s_barrier, {});
			b.CreateFence(AtomicOrdering::Acquire, scope);
		} else if (name == "simdgroup.barrier") {
			// (the same): a SIMD group is one wave, which runs in step: only the fence, at the wave's scope (device memory: the agent's).
			// CoreImage's 4:2:0 kernels (ci_writeTG_420_*) were not translated without it.
			const bool device = cast<ConstantInt>(c->getArgOperand(0))->getZExtValue() & 1;
			b.CreateFence(AtomicOrdering::AcquireRelease, ctx.getOrInsertSyncScopeID(device ? "agent" : "wavefront"));
		} else if (name.starts_with("store.device_coherent.") || name.starts_with("load.device_coherent.")) {
			// coherent(device) buffer access (Metal 3.2): volatile, which the AMDGPU backend sends past the caches (sc0 sc1).
			const bool store = name.starts_with("store.");
			Value *ptr = c->getArgOperand(store ? 1 : 0);
			const MaybeAlign given = c->getParamAlign(store ? 1 : 0);
			if (store) {
				StoreInst *st = b.CreateAlignedStore(c->getArgOperand(0), ptr, given ? *given : Align(4));
				st->setVolatile(true);
			} else {
				LoadInst *ld = b.CreateAlignedLoad(c->getType(), ptr, given ? *given : Align(4));
				ld->setVolatile(true);
				r = ld;
			}
		} else if (name.starts_with("convert.")) {   // convert.<to kind>.<to type>.<from kind>.<from type>; kinds f, s, u
			SmallVector<StringRef, 5> k;
			name.split(k, '.');
			if (k.size() != 5)
				return f->getName().str() + " is not supported yet";
			Value *v = c->getArgOperand(0);
			Type *to = c->getType();
			// to bool: x != 0, as Metal's bool(x) (RenderBox's even-odd resolve converts a winding of -1: saturated, it was false)
			if (to->isIntOrIntVectorTy(1) && k[1] != "f")
				r = k[3] == "f" ? b.CreateFCmpUNE(v, Constant::getNullValue(v->getType())) : b.CreateICmpNE(v, Constant::getNullValue(v->getType()));
			else if (k[1] == "f" && k[3] == "f")
				// (half and bfloat, as wide as each other, through float)
				r = b.CreateFPCast(v->getType()->getScalarSizeInBits() == to->getScalarSizeInBits() && v->getType() != to
				                       ? b.CreateFPExt(v, to->getWithNewType(b.getFloatTy())) : v, to);
			else if (k[3] == "f") {   // float to integer: saturating
				if (v->getType()->getScalarType()->isBFloatTy())   // (LLVM takes 32 bits for enough for any 16-bit float's)
					v = b.CreateFPExt(v, to->getWithNewType(b.getFloatTy()));
				r = b.CreateIntrinsic(k[1] == "s" ? Intrinsic::fptosi_sat : Intrinsic::fptoui_sat, {to, v->getType()}, {v});
			} else if (k[1] == "f")
				r = k[3] == "s" ? b.CreateSIToFP(v, to) : b.CreateUIToFP(v, to);
			else
				r = b.CreateIntCast(v, to, k[3] == "s");
		} else if (name.consume_front("atomic.global.") || name.consume_front("atomic.local.")) {
			// (pointer, value, memory order, scope, volatile), a load without the value: Metal's are relaxed; device or threadgroup scope by
			// the memory.
			const SyncScope::ID scope = ctx.getOrInsertSyncScopeID(f->getName().contains(".local.") ? "workgroup" : "agent");
			if (name.starts_with("load.")) {   // (Quake II's water lists)
				LoadInst *l = b.CreateAlignedLoad(c->getType(), c->getArgOperand(0), Align(c->getType()->getPrimitiveSizeInBits() / 8));
				l->setAtomic(AtomicOrdering::Monotonic, scope);
				r = l;
			} else if (name.starts_with("store.")) {
				Value *v = c->getArgOperand(1);
				b.CreateAlignedStore(v, c->getArgOperand(0), Align(v->getType()->getPrimitiveSizeInBits() / 8))->setAtomic(AtomicOrdering::Monotonic, scope);
			} else if (name.starts_with("cmpxchg.")) {
				// cmpxchg.{weak,strong}.<type> (pointer, pointer to the expected value, desired, order on success, on failure, scope, volatile):
				// the old value back (Metal's header compares it with what it expected) and written to *expected, as a failed one does; after a
				// success it is what was there. Strong for both; atomic<float> as its bits.
				Type *t = c->getType();
				if (c->arg_size() < 3 || !(t->isIntegerTy(32) || t->isIntegerTy(64) || t->isFloatTy()))
					return f->getName().str() + " is not supported yet";
				Type *bits = t->isFloatTy() ? b.getInt32Ty() : t;
				const Align align(t->getPrimitiveSizeInBits() / 8);
				Value *want = b.CreateAlignedLoad(bits, c->getArgOperand(1), align);
				Value *pair = b.CreateAtomicCmpXchg(c->getArgOperand(0), want, b.CreateBitCast(c->getArgOperand(2), bits), MaybeAlign(),
				                                    AtomicOrdering::Monotonic, AtomicOrdering::Monotonic, scope);
				r = b.CreateBitCast(b.CreateExtractValue(pair, 0), t);
				b.CreateAlignedStore(r, c->getArgOperand(1), align);
			} else {
				auto it = rmw.find(name.rsplit('.').first.str());   // "add.u" -> "add"/"min.u"
				if (c->getType()->isFloatingPointTy() && (name.starts_with("min.") || name.starts_with("max.")))   // (min.f32: no sign in the name)
					it = rmw.find(name.starts_with("min.") ? "min.s" : "max.s");
				if (it == rmw.end())
					it = rmw.find(name.rsplit('.').first.rsplit('.').first.str());
				if (it == rmw.end())
					return f->getName().str() + " is not supported yet";
				AtomicRMWInst::BinOp what = it->second;
				if (c->getType()->isFloatingPointTy())   // atomic<float> (MLX's scatter)
					what = what == AtomicRMWInst::Add ? AtomicRMWInst::FAdd : what == AtomicRMWInst::Sub ? AtomicRMWInst::FSub
					       : what == AtomicRMWInst::Max ? AtomicRMWInst::FMax : what == AtomicRMWInst::Min ? AtomicRMWInst::FMin : what;
				r = b.CreateAtomicRMW(what, c->getArgOperand(0), c->getArgOperand(1), MaybeAlign(), AtomicOrdering::Monotonic, scope);
			}
		} else if (op == "sin" || op == "cos") {
			r = trig(b, op == "sin", c->getArgOperand(0), !fast);
		} else if (op == "exp" && c->getType()->getScalarType()->isHalfTy()) {   // (as a float: a half's x log2(e) is too coarse)
			Value *x = b.CreateFPExt(c->getArgOperand(0), c->getType()->getWithNewType(b.getFloatTy()));
			r = b.CreateFPTrunc(b.CreateUnaryIntrinsic(Intrinsic::exp, x), c->getType());
		} else if (same.count(op.str())) {
			SmallVector<Value *, 3> args;   // one to three operands of the call's type; AIR's i1 flags have no counterpart
			for (Value *v : c->args())
				if (!v->getType()->isIntegerTy(1))
					args.push_back(v);
			r = b.CreateIntrinsic(same.at(op.str()), {c->getType()}, args);
		} else if (op == "get_num_samples") {   // ANGLE's (WebGL)
			r = passSamples();
		} else if (op == "get_num_patch_control_points" && k.getCallingConv() != CallingConv::AMDGPU_KERNEL) {   // the patches' block, its fourth word
			Value *patches = b.CreateIntToPtr(fragmentWord(RDNA4_MTLC_TABLE_PATCHES, b.getInt64Ty()), PointerType::get(ctx, 4));
			r = b.CreateZExtOrTrunc(b.CreateAlignedLoad(b.getInt32Ty(), b.CreateConstInBoundsGEP1_32(b.getInt32Ty(), patches, 3), Align(4)), c->getType());
		} else if (op == "acos" || op == "asin") {
			r = arcSine(b, op == "asin", c->getArgOperand(0), !fast && !c->getType()->getScalarType()->isHalfTy());
		} else if (op == "ldexp") {   // (x, n): x * 2^n (Dawn's, Chrome's compositor)
			r = b.CreateIntrinsic(Intrinsic::ldexp, {c->getType(), c->getArgOperand(1)->getType()}, {c->getArgOperand(0), c->getArgOperand(1)});
		} else if (name.starts_with("map_screen_to_physical_coordinates.") || name.starts_with("map_physical_to_screen_coordinates.")) {
			r = c->getArgOperand(0);   // (every rate map of this driver's is the full rate: RDNA4MTLRateMap)
		} else if (op == "clz" || op == "ctz") {   // (x, is zero poison)
			r = b.CreateIntrinsic(op == "clz" ? Intrinsic::ctlz : Intrinsic::cttz, {c->getType()}, {c->getArgOperand(0), b.getFalse()});
		} else if (op == "extract_bits.u" || op == "extract_bits.s") {   // (x, offset, bits): bits 0 -> 0 (SPIRV-Cross's MSL, FSR 3)
			// the field shifted to the top, then down to bit 0 (sign-filled for .s); shifts of the full width are poison: selects
			Type *t = c->getType();
			Value *x = c->getArgOperand(0), *off = sameIntType(b, c->getArgOperand(1), t), *bits = sameIntType(b, c->getArgOperand(2), t);
			Value *width = ConstantInt::get(t, t->getScalarSizeInBits()), *zero = ConstantInt::get(t, 0);
			auto shift = [&](Value *n) { return b.CreateSelect(b.CreateICmpUGE(n, width), zero, n); };
			Value *top = b.CreateShl(x, shift(b.CreateSub(b.CreateSub(width, off), bits)));
			Value *down = shift(b.CreateSub(width, bits));
			Value *field = op == "extract_bits.s" ? b.CreateAShr(top, down) : b.CreateLShr(top, down);
			r = b.CreateSelect(b.CreateICmpEQ(bits, zero), zero, field);
		} else if (op == "insert_bits.u" || op == "insert_bits.s") {   // (base, insert, offset, bits): bits 0 -> base
			Type *t = c->getType();
			Value *base = c->getArgOperand(0), *ins = c->getArgOperand(1), *off = sameIntType(b, c->getArgOperand(2), t), *bits = sameIntType(b, c->getArgOperand(3), t);
			Value *width = ConstantInt::get(t, t->getScalarSizeInBits()), *zero = ConstantInt::get(t, 0);
			Value *ones = b.CreateLShr(Constant::getAllOnesValue(t), b.CreateSelect(b.CreateICmpEQ(bits, zero), zero, b.CreateSub(width, bits)));
			Value *mask = b.CreateSelect(b.CreateICmpEQ(bits, zero), zero, b.CreateShl(ones, off));
			r = b.CreateOr(b.CreateAnd(base, b.CreateNot(mask)), b.CreateAnd(b.CreateShl(ins, off), mask));
		} else if (name == "get_depth_texture_3d" || ((name.starts_with("get_width_") || name.starts_with("get_height_")) &&
		           (name.contains("texture_1d") || name.contains("texture_buffer_1d") || name.contains("texture_2d") || name.contains("depth_2d") || name.contains("texture_cube") || name.contains("depth_cube") || name.contains("texture_3d")))) {
			// (texture, lod), a depth or cube texture's too (the same fields): from the T# the host wrote (src/kext/pvgpu/pvgpu.cpp): width - 1 in word1 [31:30]
			// and word2 [13:0] << 2, height - 1 in word2 [27:14]; then >> lod, at least 1.
			Value *t = descriptor(c->getArgOperand(0), 8), *size;
			if (name == "get_depth_texture_3d") {
				size = b.CreateAnd(b.CreateExtractElement(t, 4), 0x3fff);   // depth - 1, see pvdraw.hpp
			} else {
				Value *w1 = b.CreateExtractElement(t, 1), *w2 = b.CreateExtractElement(t, 2);
				size = name.starts_with("get_width") ? b.CreateOr(b.CreateLShr(w1, 30), b.CreateShl(b.CreateAnd(w2, 0x3fff), 2))
				                                     : b.CreateAnd(b.CreateLShr(w2, 14), 0x3fff);
			}
			if (name == "get_width_texture_buffer_1d") {   // word 7, not the hardware's, has the width of one in rows of 16384 texels (RDNA4MTLDevice.mm)
				Value *all = b.CreateExtractElement(t, 7);
				size = b.CreateSelect(b.CreateICmpNE(all, b.getInt32(0)), b.CreateSub(all, b.getInt32(1)), size);
			}
			// a multisampled texture's (get_width_texture_2d_ms) has no LOD: level 0
			Value *lod = c->arg_size() > 1 ? c->getArgOperand(1) : b.getInt32(0);
			// A T# of a mip chain carries the root's size and its first visible level (0 in every other).
			lod = b.CreateAdd(lod, b.CreateAnd(b.CreateLShr(b.CreateExtractElement(t, 1), 25), 31));
			r = b.CreateIntrinsic(Intrinsic::umax, {b.getInt32Ty()}, {b.CreateLShr(b.CreateAdd(size, b.getInt32(1)), lod), b.getInt32(1)});
		} else if (name.starts_with("get_num_mip_levels_")) {
			// (texture): in a draw's shader, 1 plus the levels of the host's level table whose address differs from the level before
			// (past the last, it repeats the last). A native chain instead carries the visible level range in its T#.
			r = b.getInt32(1);
			if (hasLevelTable(c->getArgOperand(0))) {
				Value *before = b.CreateExtractElement(levelDescriptor(c->getArgOperand(0), b.getInt32(0)), uint64_t(0));
				for (unsigned l = 1; l < RDNA4_MTLC_LEVELS; l++) {
					Value *base = b.CreateExtractElement(levelDescriptor(c->getArgOperand(0), b.getInt32(l)), uint64_t(0));
					r = b.CreateAdd(r, b.CreateZExt(b.CreateICmpNE(base, before), b.getInt32Ty()));
					before = base;
				}
			}
			{
				Value *t = descriptor(c->getArgOperand(0), 8);
				Value *first = b.CreateAnd(b.CreateLShr(b.CreateExtractElement(t, 1), 25), 31);
				Value *last = b.CreateAnd(b.CreateLShr(b.CreateExtractElement(t, 3), 15), 31);
				r = b.CreateSelect(b.CreateICmpNE(last, b.getInt32(0)), b.CreateAdd(b.CreateSub(last, first), b.getInt32(1)), r);
			}
		} else if (name.starts_with("get_array_size_texture_1d_array") || name.starts_with("get_array_size_texture_2d_array") ||
		           name.starts_with("get_array_size_texture_2d_ms_array") || name.starts_with("get_array_size_depth_2d_ms_array") ||
		           name.starts_with("get_array_size_depth_2d_array") || name.starts_with("get_array_size_texture_cube_array") ||
		           name.starts_with("get_array_size_depth_cube_array")) {
			// (texture): the T#'s layers - 1 in word4 [13:0] (pvdraw.hpp linearArray1d / linearArray2d), plus one (Quake II's water); six a cube
			Value *t = descriptor(c->getArgOperand(0), 8);
			r = b.CreateAdd(b.CreateAnd(b.CreateExtractElement(t, 4), 0x3fff), b.getInt32(1));
			// (a 2D texture seen as an array of one: its T# is SQ_RSRC_IMG_2D, whose word4 holds the row pitch)
			r = b.CreateSelect(b.CreateICmpEQ(b.CreateLShr(b.CreateExtractElement(t, 3), 28), b.getInt32(9)), b.getInt32(1), r);
			if (name.contains("_cube_"))
				r = b.CreateUDiv(r, b.getInt32(6));
		} else if (name.starts_with("get_num_samples_texture_2d_ms") || name.starts_with("get_num_samples_depth_2d_ms")) {
			// (texture): 1 << LAST_LEVEL, which holds a multisampled image's log2 of its samples (word3 [19:15], as Mesa's
			// ac_build_gfx12_texture_descriptor)
			Value *w3 = b.CreateExtractElement(descriptor(c->getArgOperand(0), 8), 3);
			r = b.CreateShl(b.getInt32(1), b.CreateAnd(b.CreateLShr(w3, 15), 0x1f));
		} else if (tex.starts_with("read_texture_2d_ms.v4f") || tex.starts_with("read_texture_2d_ms.u.v4i") || tex.starts_with("read_texture_2d_ms.s.v4i")) {
			// (texture, sampler, uint2 coord, uint sample, i32), or without the sampler (MoltenVK's, 2026-11-17): that sample of the texel,
			// float or half (the resolve the host runs for a pass's multisampled attachment, and shaders reading a texture2d_ms); an integer
			// texture's as the bits (vkQuake's entity mask), as read_texture_2d's
			Type *v4f = FixedVectorType::get(b.getFloatTy(), 4);
			const unsigned at = c->getArgOperand(1)->getType()->isVectorTy() ? 1 : 2;   // the coordinate's operand
			Value *t = descriptor(c->getArgOperand(0), 8), *xy = c->getArgOperand(at);
			Value *x = b.CreateZExt(b.CreateExtractElement(xy, uint64_t(0)), b.getInt32Ty()), *y = b.CreateZExt(b.CreateExtractElement(xy, 1), b.getInt32Ty());
			Value *texel = b.CreateIntrinsic(Intrinsic::amdgcn_image_load_2dmsaa, {v4f, b.getInt32Ty(), t->getType()},
			                                 {b.getInt32(15), x, y, b.CreateZExtOrTrunc(c->getArgOperand(at + 1), b.getInt32Ty()), t, b.getInt32(0), b.getInt32(0)});
			if (tex.starts_with("read_texture_2d_ms.v4f16"))
				texel = b.CreateFPTrunc(texel, FixedVectorType::get(b.getHalfTy(), 4));
			else if (!tex.starts_with("read_texture_2d_ms.v4f"))
				texel = b.CreateIntCast(b.CreateBitCast(texel, FixedVectorType::get(b.getInt32Ty(), 4)),
				                        texelType(), tex.starts_with("read_texture_2d_ms.s"));
			r = wrapTexel(texel);   // {texel, i8 0}
		} else if (auto cl = clampOps.find(op.str()); cl != clampOps.end()) {   // (x, low, high): min(max(x, low), high)
			Value *lo = b.CreateIntrinsic(cl->second.first, {c->getType()}, {c->getArgOperand(0), c->getArgOperand(1)});
			r = b.CreateIntrinsic(cl->second.second, {c->getType()}, {lo, c->getArgOperand(2)});
		} else if (op == "saturate") {   // min(max(x, 0), 1)
			r = b.CreateIntrinsic(Intrinsic::minnum, {c->getType()},
			                      {b.CreateIntrinsic(Intrinsic::maxnum, {c->getType()}, {c->getArgOperand(0), ConstantFP::get(c->getType(), 0.0)}),
			                       ConstantFP::get(c->getType(), 1.0)});
		} else if (op == "mul_hi.u" || op == "mul_hi.s") {
			Type *t = c->getType();
			const unsigned bits = t->getScalarSizeInBits();
			Type *wideScalar = b.getIntNTy(bits * 2);
			Type *wide = t->isVectorTy()
			    ? static_cast<Type *>(FixedVectorType::get(wideScalar, cast<FixedVectorType>(t)->getNumElements()))
			    : wideScalar;
			const bool isSigned = op == "mul_hi.s";
			Value *a = isSigned ? b.CreateSExt(c->getArgOperand(0), wide) : b.CreateZExt(c->getArgOperand(0), wide);
			Value *v = isSigned ? b.CreateSExt(c->getArgOperand(1), wide) : b.CreateZExt(c->getArgOperand(1), wide);
			r = b.CreateTrunc(b.CreateLShr(b.CreateMul(a, v), ConstantInt::get(wide, bits)), t);
		} else if (op == "hadd.u" || op == "hadd.s" || op == "rhadd.u" || op == "rhadd.s") {   // (x + y [+ 1]) >> 1 without the carry out
			Type *t = c->getType();
			const unsigned bits = t->getScalarSizeInBits();
			Type *wideScalar = b.getIntNTy(bits + 1);
			Type *wide = t->isVectorTy()
			    ? static_cast<Type *>(FixedVectorType::get(wideScalar, cast<FixedVectorType>(t)->getNumElements()))
			    : wideScalar;
			const bool isSigned = op.ends_with(".s");
			Value *a = isSigned ? b.CreateSExt(c->getArgOperand(0), wide) : b.CreateZExt(c->getArgOperand(0), wide);
			Value *v = isSigned ? b.CreateSExt(c->getArgOperand(1), wide) : b.CreateZExt(c->getArgOperand(1), wide);
			Value *sum = b.CreateAdd(a, v);
			if (op.starts_with("rhadd"))
				sum = b.CreateAdd(sum, ConstantInt::get(wide, 1));
			r = b.CreateTrunc(isSigned ? b.CreateAShr(sum, ConstantInt::get(wide, 1)) : b.CreateLShr(sum, ConstantInt::get(wide, 1)), t);
		} else if (op == "mad_hi.u" || op == "mad_hi.s") {   // mul_hi(x, y) + z
			Type *t = c->getType();
			const unsigned bits = t->getScalarSizeInBits();
			Type *wideScalar = b.getIntNTy(bits * 2);
			Type *wide = t->isVectorTy()
			    ? static_cast<Type *>(FixedVectorType::get(wideScalar, cast<FixedVectorType>(t)->getNumElements()))
			    : wideScalar;
			const bool isSigned = op == "mad_hi.s";
			Value *a = isSigned ? b.CreateSExt(c->getArgOperand(0), wide) : b.CreateZExt(c->getArgOperand(0), wide);
			Value *v = isSigned ? b.CreateSExt(c->getArgOperand(1), wide) : b.CreateZExt(c->getArgOperand(1), wide);
			r = b.CreateAdd(b.CreateTrunc(b.CreateLShr(b.CreateMul(a, v), ConstantInt::get(wide, bits)), t), c->getArgOperand(2));
		} else if (op == "mad_sat.u" || op == "mad_sat.s") {   // x * y + z, saturated (the product and the sum in twice the width)
			Type *t = c->getType();
			const unsigned bits = t->getScalarSizeInBits();
			Type *wideScalar = b.getIntNTy(bits * 2);
			Type *wide = t->isVectorTy()
			    ? static_cast<Type *>(FixedVectorType::get(wideScalar, cast<FixedVectorType>(t)->getNumElements()))
			    : wideScalar;
			const bool isSigned = op == "mad_sat.s";
			auto ext = [&](Value *x) { return isSigned ? b.CreateSExt(x, wide) : b.CreateZExt(x, wide); };
			Value *full = b.CreateAdd(b.CreateMul(ext(c->getArgOperand(0)), ext(c->getArgOperand(1))), ext(c->getArgOperand(2)));
			APInt lo = isSigned ? APInt::getSignedMinValue(bits) : APInt::getZero(bits), hi = isSigned ? APInt::getSignedMaxValue(bits) : APInt::getMaxValue(bits);
			Value *loW = ConstantInt::get(wide, isSigned ? lo.sext(bits * 2) : lo.zext(bits * 2));
			Value *hiW = ConstantInt::get(wide, isSigned ? hi.sext(bits * 2) : hi.zext(bits * 2));
			Value *lt = isSigned ? b.CreateICmpSLT(full, loW) : b.CreateICmpULT(full, loW), *gt = isSigned ? b.CreateICmpSGT(full, hiW) : b.CreateICmpUGT(full, hiW);
			r = b.CreateTrunc(b.CreateSelect(gt, hiW, b.CreateSelect(lt, loW, full)), t);
		} else if (op == "sign") {   // 1, -1 or 0 (NaN: 0)
			Value *x = c->getArgOperand(0), *zero = ConstantFP::get(c->getType(), 0.0);
			r = b.CreateSelect(b.CreateFCmpOGT(x, zero), ConstantFP::get(c->getType(), 1.0),
			                   b.CreateSelect(b.CreateFCmpOLT(x, zero), ConstantFP::get(c->getType(), -1.0), zero));
		} else if (op == "any" || op == "all") {   // of a bool vector
			Value *v = c->getArgOperand(0);
			// Three as four, the last one neutral: LLVM reduces <3 x i1> as an i3, and has 8 bytes of stack for that which nothing uses
			if (auto *t = dyn_cast<FixedVectorType>(v->getType()); t && t->getNumElements() == 3)
				v = b.CreateShuffleVector(v, op == "any" ? Constant::getNullValue(t) : Constant::getAllOnesValue(t), ArrayRef<int>{0, 1, 2, 3});
			r = b.CreateIntrinsic(op == "any" ? Intrinsic::vector_reduce_or : Intrinsic::vector_reduce_and, {v->getType()}, {v});
		} else if (op == "dfdx" || op == "dfdy" || op == "fwidth") {   // each component; fwidth = |dfdx| + |dfdy|
			Value *x = c->getArgOperand(0);
			auto *vt = dyn_cast<FixedVectorType>(x->getType());
			r = vt ? PoisonValue::get(vt) : nullptr;
			for (unsigned k = 0; k < (vt ? vt->getNumElements() : 1); k++) {
				Value *e = vt ? b.CreateExtractElement(x, k) : x, *v;
				if (op == "fwidth")
					v = b.CreateFAdd(b.CreateIntrinsic(Intrinsic::fabs, {e->getType()}, {quadSlope(b, e, false)}),
					                 b.CreateIntrinsic(Intrinsic::fabs, {e->getType()}, {quadSlope(b, e, true)}));
				else
					v = quadSlope(b, e, op == "dfdy");
				r = vt ? b.CreateInsertElement(r, v, k) : v;
			}
		} else if (op == "mix") {   // (x, y, a): x + (y - x) * a
			r = b.CreateFAdd(c->getArgOperand(0), b.CreateFMul(b.CreateFSub(c->getArgOperand(1), c->getArgOperand(0)), c->getArgOperand(2)));
		} else if (op == "dot") {   // (a, b) of a float vector type: the sum of the products
			Value *p = b.CreateFMul(c->getArgOperand(0), c->getArgOperand(1));
			r = b.CreateExtractElement(p, uint64_t(0));
			for (unsigned k = 1; k < cast<FixedVectorType>(p->getType())->getNumElements(); k++)
				r = b.CreateFAdd(r, b.CreateExtractElement(p, k));
		} else if (op == "fmod") {   // C's fmod, as Metal's: x - y * trunc(x / y) (16-bit ones: remaindersOf16)
			Value *x = c->getArgOperand(0), *y = c->getArgOperand(1);
			r = b.CreateFRem(x, y);   // (the precise one: LLVM's own expansion, exact)
		} else if (op == "rsqrt") {
			Type *t = c->getType(), *st = t->getScalarType();
			if (st->isFloatTy() || st->isHalfTy()) {
				if (auto *vt = dyn_cast<FixedVectorType>(t)) {
					r = PoisonValue::get(vt);
					for (unsigned k = 0; k < vt->getNumElements(); k++) {
						Value *v = b.CreateIntrinsic(Intrinsic::amdgcn_rsq, {st}, {b.CreateExtractElement(c->getArgOperand(0), k)});
						r = b.CreateInsertElement(r, v, k);
					}
				} else {
					r = b.CreateIntrinsic(Intrinsic::amdgcn_rsq, {t}, {c->getArgOperand(0)});
				}
			} else {
				r = b.CreateFDiv(ConstantFP::get(t, 1.0), b.CreateIntrinsic(Intrinsic::sqrt, {t}, {c->getArgOperand(0)}));
			}
			if (!fast && st->isFloatTy()) {   // correctly rounded: plus r (1 - x r^2) / 2, that by fused operations (of 0 and infinity: as it was)
				auto fma = [&](Value *x, Value *y, Value *z) { return b.CreateIntrinsic(Intrinsic::fma, {t}, {x, y, z}); };
				Value *x = c->getArgOperand(0), *h = b.CreateFMul(x, r), *hl = fma(x, r, b.CreateFNeg(h));
				Value *off = b.CreateFSub(fma(b.CreateFNeg(h), r, ConstantFP::get(t, 1.0)), b.CreateFMul(hl, r));
				r = b.CreateSelect(b.CreateFCmpORD(off, off), fma(b.CreateFMul(r, ConstantFP::get(t, 0.5)), off, r), r);
			}
		} else if (op == "sincos") {   // (x, ptr cos): the sine returned, the cosine stored (the Sequoia wallpaper's drawVertex)
			b.CreateStore(trig(b, false, c->getArgOperand(0), !fast), c->getArgOperand(1));
			r = trig(b, true, c->getArgOperand(0), !fast);
		} else if (op == "pow" || op == "powr") {   // fast math's x^y = 2^(y log2 x); integer pow exact & safe for negative/zero bases
			Value *base = c->getArgOperand(0), *exp = c->getArgOperand(1);
			Type *t = c->getType();
			ConstantFP *cfp = dyn_cast<ConstantFP>(exp);
			if (!cfp)
				if (auto *cv = dyn_cast<Constant>(exp))
					cfp = dyn_cast_or_null<ConstantFP>(cv->getSplatValue());
			int intExp = 0;
			if (op == "pow" && cfp) {
				APFloat ap = cfp->getValueAPF();
				bool ignored = false;
				ap.convert(APFloat::IEEEdouble(), APFloat::rmNearestTiesToEven, &ignored);
				const double d = ap.convertToDouble();
				if (d >= 1.0 && d <= 8.0 && d == static_cast<double>(static_cast<int>(d)))
					intExp = static_cast<int>(d);
			}
			if (intExp > 0) {
				Value *acc = nullptr, *cur = base;
				for (unsigned e = static_cast<unsigned>(intExp); e; e >>= 1) {
					if (e & 1)
						acc = acc ? b.CreateFMul(acc, cur) : cur;
					if (e > 1)
						cur = b.CreateFMul(cur, cur);
				}
				r = acc;
			} else {
				// |x|^y, for a pow of a negative x the sign of an odd y; for another y (and any powr of a negative x) Metal's precise ones
				// return a NaN, fast math's here 0
				const bool powr = op == "powr", strict = !fast;
				const double e = cfp ? [&] { bool lost; APFloat v = cfp->getValueAPF(); v.convert(APFloat::IEEEdouble(), APFloat::rmNearestTiesToEven, &lost); return v.convertToDouble(); }() : 0;
				const bool never = powr || (cfp && e != std::trunc(e));   // no y a negative x has a power for
				Value *zero = Constant::getNullValue(t), *other = !strict ? zero : ConstantFP::getNaN(t);
				Value *ax = never && !strict ? b.CreateBinaryIntrinsic(Intrinsic::maxnum, base, zero) : b.CreateUnaryIntrinsic(Intrinsic::fabs, base);
				r = strict ? precisePower(b, ax, exp) : b.CreateUnaryIntrinsic(Intrinsic::exp2, b.CreateFMul(exp, b.CreateUnaryIntrinsic(Intrinsic::log2, ax)));
				auto whole = [&](Value *v) { return b.CreateFCmpOEQ(b.CreateUnaryIntrinsic(Intrinsic::trunc, v), v); };
				if (!never) {
					r = b.CreateSelect(b.CreateFCmpOEQ(exp, zero), ConstantFP::get(t, 1.0), r);   // (0 to the 0th)
					if (strict)
						r = b.CreateSelect(b.CreateFCmpOEQ(ax, ConstantFP::get(t, 1.0)), ax, r);   // (1 to an infinity)
					Value *odd = b.CreateAnd(whole(exp), b.CreateNot(whole(b.CreateFMul(exp, ConstantFP::get(t, 0.5)))));
					r = b.CreateSelect(odd, b.CreateBinaryIntrinsic(Intrinsic::copysign, r, base), r);
				}
				if (!never || strict)
					r = b.CreateSelect(b.CreateFCmpOLT(base, zero), never ? other : b.CreateSelect(strict ? b.CreateOr(whole(exp), b.CreateFCmpOEQ(ax, ConstantFP::getInfinity(t))) : whole(exp), r, other), r);
			}
		} else if (op == "fmax3" || op == "fmin3") {   // (a, b, c): the largest or smallest of the three
			const Intrinsic::ID id = op == "fmax3" ? Intrinsic::maxnum : Intrinsic::minnum;
			Type *t = c->getType();
			r = b.CreateIntrinsic(id, {t}, {b.CreateIntrinsic(id, {t}, {c->getArgOperand(0), c->getArgOperand(1)}), c->getArgOperand(2)});
		} else if (op == "fmedian3") {   // max(min(a, b), min(max(a, b), c))
			Type *t = c->getType();
			Value *a = c->getArgOperand(0), *v = c->getArgOperand(1);
			Value *hi = b.CreateIntrinsic(Intrinsic::minnum, {t}, {b.CreateIntrinsic(Intrinsic::maxnum, {t}, {a, v}), c->getArgOperand(2)});
			r = b.CreateIntrinsic(Intrinsic::maxnum, {t}, {b.CreateIntrinsic(Intrinsic::minnum, {t}, {a, v}), hi});
		} else if (op == "fract") {   // x - floor(x), below 1 (Metal's: at most 0x1.fffffep-1)
			Type *t = c->getType();
			Value *x = c->getArgOperand(0);
			r = b.CreateFSub(x, b.CreateIntrinsic(Intrinsic::floor, {t}, {x}));
			if (!fast)   // (of an infinity: 0)
				r = b.CreateSelect(b.CreateFCmpOEQ(b.CreateUnaryIntrinsic(Intrinsic::fabs, x), ConstantFP::getInfinity(t)), Constant::getNullValue(t), r);
			Value *below = ConstantFP::get(t, t->getScalarType()->isHalfTy() ? 0.99951171875 : 0.99999994039535522);
			r = fast ? b.CreateBinaryIntrinsic(Intrinsic::minnum, r, below) : b.CreateSelect(b.CreateFCmpOGT(r, below), below, r);   // (a NaN: itself)
		} else if (op == "atan2" || op == "atan") {
			// atan(min / max) of |y|, |x| as a polynomial (error 1.1e-7, fitted for the least), then moved to its octant and quadrant; atan(x) is
			// atan2(x, 1). The precise one takes infinities, NaN and the sign of a zero x as C's does.
			Type *t = c->getType();
			const bool precise = !fast && !t->getScalarType()->isHalfTy();
			auto k = [&](double v) -> Value * { return ConstantFP::get(t, v); };
			Value *y = c->getArgOperand(0), *x = op == "atan" ? k(1) : c->getArgOperand(1);
			Value *ax = b.CreateUnaryIntrinsic(Intrinsic::fabs, x), *ay = b.CreateUnaryIntrinsic(Intrinsic::fabs, y);
			Value *hi = b.CreateBinaryIntrinsic(Intrinsic::maxnum, ax, ay), *lo = b.CreateBinaryIntrinsic(Intrinsic::minnum, ax, ay);
			Value *a = b.CreateSelect(b.CreateFCmpOEQ(hi, k(0)), k(0), b.CreateFDiv(lo, hi));
			if (precise)
				a = b.CreateSelect(b.CreateFCmpOEQ(lo, ConstantFP::getInfinity(t)), k(1), a);
			Value *sq = b.CreateFMul(a, a), *p = k(-0.00482253451);
			for (double v : {0.0247340649, -0.0602031313, 0.0996847302, -0.140413284, 0.199742138, -0.333323926})
				p = b.CreateFAdd(b.CreateFMul(p, sq), k(v));
			r = b.CreateFAdd(b.CreateFMul(b.CreateFMul(p, sq), a), a);
			r = b.CreateSelect(b.CreateFCmpOGT(ay, ax), b.CreateFSub(k(M_PI / 2), r), r);
			Value *side = precise ? b.CreateBinaryIntrinsic(Intrinsic::copysign, k(1), x) : x;
			r = b.CreateSelect(b.CreateFCmpOLT(side, k(0)), b.CreateFSub(k(M_PI), r), r);
			if (precise)
				r = b.CreateSelect(b.CreateFCmpUNO(x, y), ConstantFP::getNaN(t), r);
			r = b.CreateBinaryIntrinsic(Intrinsic::copysign, r, y);
		} else if (op == "max3.u" || op == "max3.s" || op == "min3.u" || op == "min3.s" || op == "median3.u" || op == "median3.s") {
			// (a, b, c) of integers; the median: max(min(a, b), min(max(a, b), c))
			const bool u = op.ends_with(".u");
			const Intrinsic::ID lower = u ? Intrinsic::umin : Intrinsic::smin, upper = u ? Intrinsic::umax : Intrinsic::smax;
			Value *x = c->getArgOperand(0), *y = c->getArgOperand(1), *z = c->getArgOperand(2);
			auto of = [&](Intrinsic::ID id, Value *v, Value *w) { return b.CreateBinaryIntrinsic(id, v, w); };
			r = op.starts_with("max3") ? of(upper, of(upper, x, y), z) : op.starts_with("min3") ? of(lower, of(lower, x, y), z)
			                                                           : of(upper, of(lower, x, y), of(lower, of(upper, x, y), z));
		} else if (op == "mul24.u" || op == "mul24.s" || op == "mad24.u" || op == "mad24.s") {   // the low 24 bits' product[, + z]
			auto low = [&](Value *v) {
				Constant *eight = ConstantInt::get(v->getType(), 8);
				return op.ends_with(".s") ? b.CreateAShr(b.CreateShl(v, eight), eight) : b.CreateAnd(v, ConstantInt::get(v->getType(), 0xffffff));
			};
			r = b.CreateMul(low(c->getArgOperand(0)), low(c->getArgOperand(1)));
			if (op.starts_with("mad24"))
				r = b.CreateAdd(r, c->getArgOperand(2));
		} else if (op == "rotate") {   // (v, i): to the left, by i modulo the width
			r = b.CreateIntrinsic(Intrinsic::fshl, {c->getType()}, {c->getArgOperand(0), c->getArgOperand(0), c->getArgOperand(1)});
		} else if (op == "nextafter") {
			r = nextAfter(b, c->getArgOperand(0), c->getArgOperand(1));
		} else if (op == "abs.u") {
			r = c->getArgOperand(0);
		} else if (op == "abs.s") {
			r = b.CreateIntrinsic(Intrinsic::abs, {c->getType()}, {c->getArgOperand(0), b.getFalse()});
		} else if (Value *derived = derivedMath(b, op, c, !fast)) {
			r = derived;
		} else if (op == "abs_diff.s" || op == "abs_diff.u") {
			// Metal absdiff(a, b): unsigned |a - b| without signed overflow (AppleGVAHEVCEncoder's frameStats16x16Tex)
			Value *a = c->getArgOperand(0), *bv = c->getArgOperand(1);
			Value *ge = op == "abs_diff.s" ? b.CreateICmpSGE(a, bv) : b.CreateICmpUGE(a, bv);
			r = b.CreateSelect(ge, b.CreateSub(a, bv), b.CreateSub(bv, a));
		} else if (!image()) {
			return f->getName().str() + " is not supported yet";
		}
		if (r)
			c->replaceAllUsesWith(r);
		gone.push_back(c);
	}
	for (Instruction *i : gone)
		i->eraseFromParent();
	return "";
}

// The entry (a kernel or shader wrapping the AIR function `air`) as an object for gfx1201: the AIR function inlined, legalised, optimised.
// A small local array read or written at an index known only at run time (SPIR-V's through MoltenVK: a matrix's column, an array of float3s):
// each access made into one at every constant index, the right one chosen by selects (a store: each element written with itself or the
// value), so that SROA keeps the array in registers; AMDGPU's promotion leaves such arrays in scratch (padded float3s, a matrix's columns).
// Arrays of at most 16 elements, accessed by plain loads and stores only.
static void constantIndices(Function &f) {
	SmallVector<GetElementPtrInst *, 16> geps;
	for (Instruction &i : instructions(f))
		if (auto *g = dyn_cast<GetElementPtrInst>(&i); g && isa<AllocaInst>(g->getPointerOperand()->stripPointerCasts()))
			geps.push_back(g);
	const DataLayout &dl = f.getParent()->getDataLayout();
	for (GetElementPtrInst *g : geps) {
		unsigned variable = 0, at = 0;
		for (unsigned k = 1; k < g->getNumOperands(); k++)
			if (!isa<Constant>(g->getOperand(k))) {
				variable++;
				at = k;
			}
		if (variable != 1)
			continue;
		// the elements: of the array the index selects in, or (O2's canonical form, `gep [16 x i8], %array, %j`) the alloca's size over the
		// stride of the first index, the GEP on the alloca itself
		uint64_t elements = 0;
		if (at >= 2) {
			SmallVector<Value *, 4> before(g->op_begin() + 2, g->op_begin() + at);
			if (auto *array = dyn_cast_or_null<ArrayType>(GetElementPtrInst::getIndexedType(g->getSourceElementType(), before));
			    array && isa<Constant>(g->getOperand(1)))
				elements = array->getNumElements();
		} else if (auto *a = dyn_cast<AllocaInst>(g->getPointerOperand()); a && a->getAllocationSize(dl)) {
			const uint64_t stride = dl.getTypeAllocSize(g->getSourceElementType()).getFixedValue();
			elements = stride ? a->getAllocationSize(dl)->getFixedValue() / stride : 0;
		}
		// the accesses: plain loads and stores of the element, or of a part of it at a constant offset (a matrix's column)
		auto direct = [](User *u, Value *p) {
			return (isa<LoadInst>(u) && cast<LoadInst>(u)->isSimple()) ||
			       (isa<StoreInst>(u) && cast<StoreInst>(u)->isSimple() && cast<StoreInst>(u)->getPointerOperand() == p);
		};
		SmallVector<std::pair<Instruction *, uint64_t>, 8> accesses;   // the load or store, the offset in the element
		bool plain = elements && elements <= 16;
		for (User *u : g->users()) {
			auto *part = dyn_cast<GetElementPtrInst>(u);
			if (direct(u, g))
				accesses.push_back({cast<Instruction>(u), 0});
			else if (part && part->getSourceElementType()->isIntegerTy(8) && part->getNumIndices() == 1 && isa<ConstantInt>(part->getOperand(1)) &&
			         all_of(part->users(), [&](User *v) { return direct(v, part); }))
				for (User *v : part->users())
					accesses.push_back({cast<Instruction>(v), cast<ConstantInt>(part->getOperand(1))->getZExtValue()});
			else
				plain = false;
		}
		if (!plain)
			continue;
		Value *index = g->getOperand(at);
		for (auto [i, offset] : accesses) {
			IRBuilder<> b(i);
			auto element = [&](uint64_t k) {
				SmallVector<Value *, 6> indices(g->op_begin() + 1, g->op_end());
				indices[at - 1] = ConstantInt::get(index->getType(), k);
				Value *p = b.CreateInBoundsGEP(g->getSourceElementType(), g->getPointerOperand(), indices);
				return offset ? b.CreateInBoundsGEP(b.getInt8Ty(), p, b.getInt64(offset)) : p;
			};
			if (auto *load = dyn_cast<LoadInst>(i)) {
				Value *v = b.CreateAlignedLoad(load->getType(), element(0), load->getAlign());
				for (uint64_t k = 1; k < elements; k++)
					v = b.CreateSelect(b.CreateICmpEQ(index, ConstantInt::get(index->getType(), k)),
					                   b.CreateAlignedLoad(load->getType(), element(k), load->getAlign()), v);
				load->replaceAllUsesWith(v);
			} else {
				auto *store = cast<StoreInst>(i);
				Value *value = store->getValueOperand();
				for (uint64_t k = 0; k < elements; k++) {
					Value *p = element(k), *old = b.CreateAlignedLoad(value->getType(), p, store->getAlign());
					b.CreateAlignedStore(b.CreateSelect(b.CreateICmpEQ(index, ConstantInt::get(index->getType(), k)), value, old), p, store->getAlign());
				}
			}
			i->eraseFromParent();
		}
		for (User *u : make_early_inc_range(g->users()))   // the parts' GEPs, used no more
			if (u->use_empty())
				cast<Instruction>(u)->eraseFromParent();
		if (g->use_empty())
			g->eraseFromParent();
	}
}

// A load through a global address below 4 GiB, where no client's address space holds anything (a null pointer, or a small offset from
// one: an argument buffer's slot that was never bound; Apple's GPUs read such a load as zeros), stalled the gfx queue for good on this
// card: the wave waited for a load that never came back, the dummy page for faulting accesses did not answer it, and the ring could not
// be reset (2026-12-06: a vertex shader of Firefox's WebRender read a float4x4 through a null pointer on Home Assistant's settings page).
// Such a load reads the stage's table instead and gives zero. Vertex and fragment stages (see the call in translateShader), not kernels,
// and loads only, not stores or atomics. RDNA4_AIR2AMDGPU_NOGUARD=1: no guard.
static void guardNullLoads(Function &k, unsigned tableArg) {
	LLVMContext &ctx = k.getContext();
	Type *i64 = Type::getInt64Ty(ctx);
	IRBuilder<> eb(&*k.getEntryBlock().getFirstInsertionPt());
	Value *tableAddr = eb.CreateOr(eb.CreateZExt(k.getArg(tableArg), i64), eb.CreateShl(eb.CreateZExt(k.getArg(tableArg + 1), i64), 32));
	Value *table = eb.CreateIntToPtr(tableAddr, PointerType::get(ctx, 1));
	Value *tableConst = eb.CreateIntToPtr(tableAddr, PointerType::get(ctx, 4));
	SmallVector<LoadInst *, 64> loads;
	for (Instruction &i : instructions(k))
		if (auto *l = dyn_cast<LoadInst>(&i); l && l->isSimple() && (l->getPointerAddressSpace() == 1 || l->getPointerAddressSpace() == 4) &&
		                                        !l->getType()->isAggregateType())
			loads.push_back(l);
	for (LoadInst *l : loads) {
		IRBuilder<> b(l);
		Value *null = b.CreateICmpEQ(b.CreateLShr(b.CreatePtrToInt(l->getPointerOperand(), i64), 32), ConstantInt::get(i64, 0));
		Value *fallback = l->getPointerAddressSpace() == 4 ? tableConst : table;
		l->setOperand(l->getPointerOperandIndex(), b.CreateSelect(null, fallback, l->getPointerOperand()));
		b.SetInsertPoint(l->getNextNode());
		auto *r = cast<Instruction>(b.CreateSelect(null, Constant::getNullValue(l->getType()), l));
		l->replaceAllUsesWith(r);
		r->setOperand(2, l);   // (replaceAllUsesWith took the select's own use too)
	}
}

// A workgroup fence on gfx12 waits on the wave's global operations and invalidates the L0 of the WGP's two CUs (each CU has its own L0 and
// a group's waves run on both: SIGfx12CacheControl::insertWait and insertAcquire in the backend). A kernel that tiles through LDS and whose
// barriers order nothing but LDS (MPS's AMD convolution, Geekbench 7's particle solver) pays that at every iteration of every loop for
// memory no wave could see; !mmra amdgpu-synchronize-as=local makes the backend emit s_wait_dscnt 0 alone. A barrier is relaxed only when
// no store to memory a device sees can reach it: not earlier in its own block (no branch goes around it) and not in any block a path from
// it arrives from (a loop's own store reaches every barrier of the loop). Attached after the optimiser, so that the optimiser itself never
// moves a global load across a barrier that is still a workgroup one. RDNA4_AIR2AMDGPU_LOCAL_BARRIER=0: none relaxed.
// Whether a kernel reads or writes LDS (threadgroup memory).
static bool accessesLds(Function &k) {
	for (Instruction &i : instructions(k)) {
		unsigned as = ~0u;
		if (auto *l = dyn_cast<LoadInst>(&i))
			as = l->getPointerAddressSpace();
		else if (auto *st = dyn_cast<StoreInst>(&i))
			as = st->getPointerAddressSpace();
		else if (auto *m = dyn_cast<MemIntrinsic>(&i))
			as = m->getDestAddressSpace();
		else if (auto *r = dyn_cast<AtomicRMWInst>(&i))
			as = r->getPointerAddressSpace();
		else if (auto *x = dyn_cast<AtomicCmpXchgInst>(&i))
			as = x->getPointerAddressSpace();
		if (as == 3)
			return true;
	}
	return false;
}

// Threadgroup-array reads of what another lane of the same row of 16 wrote, as DPP row shares instead of LDS loads (Mesa's
// nir_opt_shared_vars_to_subgroup does the same for RADV). A tiled kernel's ta[l.y * 16 + l.x] = v; barrier; ... ta[l.y * 16 + k]
// reads v of lane k of its row when the threadgroup is 16 wide: the hardware packs a group into waves x fastest, so a row of 16 lanes
// is one l.y. Metal gives the width only at dispatch, so the block that holds the store and the reads is versioned on it: a copy that
// shares from registers when it is 16, the original otherwise. Taken only when the array has that one store and every read of it is
// in the store's block after a barrier (the same lanes active at both), at an offset from the store's that is a constant 0-15
// elements once l.x is taken out, the rest the same across a row (l.y, l.z, uniform values). The f32 tiled GEMM read half its LDS
// traffic this way (2026-12-21).
static void ldsRowShare(Function &k, FunctionAnalysisManager &fam) {
	unsigned sizeArg;
	if (!k.hasFnAttribute("rdna4-size-x-arg") || k.getFnAttribute("rdna4-size-x-arg").getValueAsString().getAsInteger(10, sizeArg))
		return;
	auto isItem = [](const Value *v, Intrinsic::ID id) { auto *c = dyn_cast<IntrinsicInst>(v); return c && c->getIntrinsicID() == id; };
	Value *itemX = nullptr;
	for (Instruction &i : instructions(k))
		if (isItem(&i, Intrinsic::amdgcn_workitem_id_x))
			itemX = &i;
	if (!itemX)
		return;
	ScalarEvolution &se = fam.getResult<ScalarEvolutionAnalysis>(k);
	UniformityInfo &ui = fam.getResult<UniformityInfoAnalysis>(k);
	struct Share { StoreInst *store; SmallVector<std::pair<LoadInst *, unsigned>, 16> reads; };
	SmallVector<Share, 2> shares;
	SmallVector<Share, 2> columns;   // arrays of halves read down their columns: `reads` are (load, row)
	for (GlobalVariable &g : k.getParent()->globals()) {
		if (g.getAddressSpace() != 3)
			continue;
		SmallVector<StoreInst *, 2> stores;
		SmallVector<LoadInst *, 16> loads;
		bool plain = true;
		SmallVector<Use *, 16> work;
		for (Use &u : g.uses())
			work.push_back(&u);
		while (!work.empty() && plain) {
			Use *u = work.pop_back_val();
			User *user = u->getUser();
			if (isa<GEPOperator>(user) && u->getOperandNo() == 0) {
				for (Use &v : user->uses())
					work.push_back(&v);
			} else if (auto *l = dyn_cast<LoadInst>(user); l && l->isSimple() && l->getFunction() == &k) {
				loads.push_back(l);
			} else if (auto *st = dyn_cast<StoreInst>(user); st && st->isSimple() && st->getFunction() == &k &&
			                                                u->getOperandNo() == StoreInst::getPointerOperandIndex()) {
				stores.push_back(st);
			} else {
				plain = false;
			}
		}
		if (!plain || stores.size() != 1 || loads.empty())
			continue;
		StoreInst *st = stores[0];
		Type *t = st->getValueOperand()->getType();
		const unsigned elem = t->getPrimitiveSizeInBits() / 8;
		if ((elem != 2 && elem != 4) || !t->isSingleValueType() || t->isVectorTy() || t->isPointerTy())
			continue;
		// in the store's block, after it and a barrier
		bool barrier = false, ordered = true;
		SmallPtrSet<LoadInst *, 16> after;
		for (Instruction *i = st->getNextNode(); i; i = i->getNextNode()) {
			if (isItem(i, Intrinsic::amdgcn_s_barrier))
				barrier = true;
			else if (auto *l = dyn_cast<LoadInst>(i); l && barrier)
				after.insert(l);
		}
		for (LoadInst *l : loads)
			ordered &= after.contains(l) && l->getType() == t;
		if (!ordered)
			continue;
		// offsets: the store's = rest + elem * l.x, the rest the same across a row; each read's = rest + elem * lane
		const SCEV *base = se.getSCEV(&g), *x = se.getSCEV(itemX);
		auto offset = [&](Value *ptr) { return se.getMinusSCEV(se.getSCEV(ptr), base); };
		const SCEV *at = offset(st->getPointerOperand());
		if (isa<SCEVCouldNotCompute>(at) || at->getType() != x->getType())
			continue;
		const SCEV *rest = se.getMinusSCEV(at, se.getMulExpr(se.getConstant(x->getType(), elem), x));
		bool ok = !SCEVExprContains(rest, [&](const SCEV *e) {
			auto *u = dyn_cast<SCEVUnknown>(e);
			return e == x || (u && !isItem(u->getValue(), Intrinsic::amdgcn_workitem_id_y) && !isItem(u->getValue(), Intrinsic::amdgcn_workitem_id_z) &&
			                  ui.isDivergentAtDef(u->getValue()));
		});
		if (Share column{st, {}}; elem == 2 && k.getParent()->getDataLayout().getTypeAllocSize(g.getValueType()) % 64 == 0) {
			const SCEV *lane = se.getMulExpr(se.getConstant(x->getType(), elem), x);
			for (LoadInst *l : loads) {
				auto *c = dyn_cast<SCEVConstant>(se.getMinusSCEV(offset(l->getPointerOperand()), lane));
				const int64_t o = c ? c->getAPInt().getSExtValue() : -1;
				if (o < 0 || o % 32)
					break;
				column.reads.push_back({l, static_cast<unsigned>(o / 32)});
			}
			if (column.reads.size() == loads.size()) {
				columns.push_back(column);
				continue;
			}
		}
		Share share{st, {}};
		for (LoadInst *l : loads) {
			auto *c = dyn_cast<SCEVConstant>(se.getMinusSCEV(offset(l->getPointerOperand()), rest));
			const int64_t o = c ? c->getAPInt().getSExtValue() : -1;
			if (o < 0 || o >= 16 * (int64_t)elem || o % elem) {
				ok = false;
				break;
			}
			share.reads.push_back({l, static_cast<unsigned>(o / elem)});
		}
		if (ok)
			shares.push_back(share);
	}
	// version each block once: head (its phis) -> sixteen ? shared : original -> tail (the terminator, phis of what leaves the block)
	MapVector<BasicBlock *, SmallVector<Share *, 2>> blocks;
	for (Share &share : shares)
		blocks[share.store->getParent()].push_back(&share);
	for (auto &[original, here] : blocks) {
		BasicBlock *body = original->splitBasicBlock(original->getFirstNonPHIIt(), original->getName() + ".rows");
		BasicBlock *tail = body->splitBasicBlock(body->getTerminator()->getIterator(), original->getName() + ".rowsjoin");
		ValueToValueMapTy map;
		BasicBlock *shared = CloneBasicBlock(body, map, ".shared", &k);
		for (Instruction &i : *shared)
			RemapInstruction(&i, map, RF_IgnoreMissingLocals | RF_NoModuleLevelChanges);
		IRBuilder<> b(original->getTerminator());
		b.CreateCondBr(b.CreateICmpEQ(k.getArg(sizeArg), b.getInt32(16)), shared, body);
		original->getTerminator()->eraseFromParent();
		b.SetInsertPoint(tail, tail->begin());
		for (Instruction &i : *body) {
			if (all_of(i.users(), [&](User *u) { return cast<Instruction>(u)->getParent() == body; }))
				continue;
			PHINode *phi = b.CreatePHI(i.getType(), 2);
			i.replaceUsesWithIf(phi, [&](Use &u) { return cast<Instruction>(u.getUser())->getParent() != body; });
			phi->addIncoming(&i, body);
			phi->addIncoming(map[&i], shared);
		}
		// Halves, with a column array beside the row shares: two products an instruction (V_DOT2_F32_F16, the same additions in the same
		// order) and one LDS load for both. Rows 2j and 2j + 1 of the column array share words, element (row, x) in word (row / 2, x),
		// and a lane shares its row value and its neighbour's in one word. A tiled f16 GEMM waits for its LDS loads (1.9 of its 2.4 ms,
		// 2026-12-22).
		Type *i32 = b.getInt32Ty(), *half2 = FixedVectorType::get(b.getHalfTy(), 2);
		auto dpp = [&](Value *word, unsigned control) {
			return b.CreateIntrinsic(Intrinsic::amdgcn_update_dpp, {i32}, {PoisonValue::get(i32), word, b.getInt32(control), b.getInt32(0xf), b.getInt32(0xf), b.getTrue()});
		};
		// each read of `share` in the copy made half (n & 1) of pair(n / 2), which is built where the first of its reads was
		auto readPairs = [&](Share &share, function_ref<Value *(unsigned)> pair) {
			std::map<unsigned, Value *> made;
			for (Instruction &i : make_early_inc_range(*shared)) {
				auto read = find_if(share.reads, [&](auto &r) { return map.lookup(r.first) == &i; });
				if (read == share.reads.end())
					continue;
				b.SetInsertPoint(&i);
				Value *&two = made[read->second / 2];
				if (!two)
					two = pair(read->second / 2);
				i.replaceAllUsesWith(b.CreateExtractElement(two, read->second & 1));
				i.eraseFromParent();
			}
		};
		bool pairs = false;
		for (Share &column : columns) {
			if (column.store->getParent() != body || !column.store->getValueOperand()->getType()->isHalfTy() ||
			    none_of(here, [](Share *share) { return share->store->getValueOperand()->getType()->isHalfTy(); }))
				continue;
			pairs = true;
			auto *st = cast<StoreInst>(map[column.store]);
			auto *array = cast<GlobalVariable>(getUnderlyingObject(st->getPointerOperand()));
			b.SetInsertPoint(st);
			Value *at = b.CreateLShr(b.CreateSub(b.CreatePtrToInt(st->getPointerOperand(), i32), b.CreatePtrToInt(array, i32)), 1);   // row * 16 + x
			Value *to = b.CreateOr(b.CreateOr(b.CreateShl(b.CreateLShr(at, 5), 6), b.CreateShl(b.CreateAnd(at, 15), 2)), b.CreateAnd(b.CreateLShr(at, 3), 2));
			st->setOperand(StoreInst::getPointerOperandIndex(), b.CreateInBoundsGEP(b.getInt8Ty(), array, to));
			readPairs(column, [&](unsigned j) {
				return b.CreateAlignedLoad(half2, b.CreateInBoundsGEP(i32, array, b.CreateAdd(itemX, b.getInt32(j * 16))), Align(4));
			});
		}
		for (Share *share : here) {
			Value *stored = share->store->getValueOperand();
			if (Value *m = map.lookup(stored))
				stored = m;
			auto *st = cast<Instruction>(map[share->store]);
			Type *t = stored->getType(), *bits = b.getIntNTy(t->getPrimitiveSizeInBits());
			if (pairs && t->isHalfTy()) {
				b.SetInsertPoint(st);
				Value *word = b.CreateZExt(b.CreateBitCast(stored, bits), i32);
				word = b.CreateOr(word, b.CreateShl(dpp(word, 0xb1), 16));   // its neighbour's (a quad's [1, 0, 3, 2]) above it: read of even lanes
				readPairs(*share, [&](unsigned j) { return b.CreateBitCast(dpp(word, 0x150 + 2 * j), half2); });
				// first in its products: a DPP share folds into the dot product's first operand alone (the instruction is not commutable
				// for LLVM)
				auto shareOf = [](Value *v) {
					Value *two;
					return match(v, m_FPExt(m_ExtractElt(m_Value(two), m_Value()))) && match(two, m_BitCast(m_Intrinsic<Intrinsic::amdgcn_update_dpp>()));
				};
				for (Instruction &i : *shared) {
					auto *ii = dyn_cast<IntrinsicInst>(&i);
					const bool product = i.getOpcode() == Instruction::FMul ||
					                     (ii && (ii->getIntrinsicID() == Intrinsic::fmuladd || ii->getIntrinsicID() == Intrinsic::fma));
					if (product && shareOf(i.getOperand(1)) && !shareOf(i.getOperand(0)))
						i.getOperandUse(0).swap(i.getOperandUse(1));
				}
			} else {
				for (auto [l, lane] : share->reads) {
					auto *copy = cast<LoadInst>(map[l]);
					b.SetInsertPoint(copy);
					Value *word = b.CreateZExtOrBitCast(b.CreateBitCast(stored, bits), i32);
					copy->replaceAllUsesWith(b.CreateBitCast(b.CreateTruncOrBitCast(dpp(word, 0x150 + lane), bits), t));
					copy->eraseFromParent();
				}
			}
			st->eraseFromParent();   // (nothing in the shared copy reads it)
		}
	}
	if (!shares.empty())
		fam.invalidate(k, PreservedAnalyses::none());
}

static void relaxLocalBarriers(Function &k) {
	const char *off = getenv("RDNA4_AIR2AMDGPU_LOCAL_BARRIER");
	if (off && off[0] && !atoi(off))
		return;
	LLVMContext &ctx = k.getContext();
	const SyncScope::ID wg = ctx.getOrInsertSyncScopeID("workgroup");
	// A write of memory another workgroup or the host can see: not LDS (3), not the wave's own scratch (5), and not a local object.
	auto visible = [](const Instruction &i) {
		unsigned as = ~0u;
		const Value *p = nullptr;
		if (auto *st = dyn_cast<StoreInst>(&i)) {
			as = st->getPointerAddressSpace(), p = st->getPointerOperand();
		} else if (auto *m = dyn_cast<MemIntrinsic>(&i)) {
			as = m->getDestAddressSpace(), p = m->getRawDest();
		} else if (auto *r = dyn_cast<AtomicRMWInst>(&i)) {
			as = r->getPointerAddressSpace(), p = r->getPointerOperand();
		} else if (auto *x = dyn_cast<AtomicCmpXchgInst>(&i)) {
			as = x->getPointerAddressSpace(), p = x->getPointerOperand();
		} else if (auto *c = dyn_cast<CallBase>(&i)) {
			if (!c->mayWriteToMemory() || isa<DbgInfoIntrinsic>(c))
				return false;
			if (auto *ii = dyn_cast<IntrinsicInst>(c))   // (a barrier, a lifetime marker, an assume: no memory of its own)
				switch (ii->getIntrinsicID()) {
				case Intrinsic::amdgcn_s_barrier: case Intrinsic::assume: case Intrinsic::lifetime_start: case Intrinsic::lifetime_end:
				case Intrinsic::invariant_start: case Intrinsic::invariant_end: case Intrinsic::experimental_noalias_scope_decl:
					return false;
				default:
					break;
				}
			return true;   // a texture's store or atomic, a buffer's store, or a call not known: memory a device sees
		} else {
			return false;
		}
		if (as == 3 || as == 5)
			return false;
		if (as == 0 && isa<AllocaInst>(getUnderlyingObject(p)))
			return false;
		return true;
	};
	SmallVector<FenceInst *, 8> fences;
	for (Instruction &i : instructions(k))
		if (auto *f = dyn_cast<FenceInst>(&i); f && f->getSyncScopeID() == wg)
			fences.push_back(f);
	if (fences.empty() || !accessesLds(k))   // (no LDS: such a barrier could only order memory a device sees)
		return;
	// The blocks a path from a visible write arrives at: its successors', through the CFG, loops included.
	SmallPtrSet<const BasicBlock *, 32> written;
	SmallVector<const BasicBlock *, 16> work;
	for (BasicBlock &bb : k)
		if (any_of(bb, visible))
			for (const BasicBlock *sb : successors(&bb))
				if (written.insert(sb).second)
					work.push_back(sb);
	while (!work.empty()) {
		const BasicBlock *bb = work.pop_back_val();
		for (const BasicBlock *sb : successors(bb))
			if (written.insert(sb).second)
				work.push_back(sb);
	}
	MDTuple *local = MMRAMetadata::getTagMD(ctx, "amdgpu-synchronize-as", "local");
	for (FenceInst *f : fences) {
		bool reaches = written.count(f->getParent()) != 0;
		if (!reaches)   // the same block: nothing before it can be reached around
			for (const Instruction &i : *f->getParent()) {
				if (&i == f)
					break;
				reaches |= visible(i);
			}
		if (!reaches)
			f->setMetadata(LLVMContext::MD_mmra, local);
	}
}

// A kernel's descriptor in a compiled object (gfx12's <kernel>.kd): the bytes of scratch a lane needs (private_segment_fixed_size, +4),
// compute_pgm_rsrc1 (+48, the VGPR blocks in [5:0], 8 a block in waves of 32) and kernel_code_properties (+56, bit 10 ENABLE_WAVEFRONT_SIZE32).
// False when the object holds no such symbol or it does not fit; `why` says which.
static bool kernelDesc(const Function &entry, const SmallVectorImpl<char> &object, uint32_t &scratch, uint32_t &rsrc1, uint32_t &props,
                       std::string &why) {
	scratch = 0, rsrc1 = 0, props = 0;
	auto obj = object::ObjectFile::createObjectFile(MemoryBufferRef(StringRef(object.data(), object.size()), "kernel"));
	if (!obj) {
		consumeError(obj.takeError());
		why = "the kernel object cannot be read";
		return false;
	}
	bool found = false;
	for (const object::SymbolRef &sym : (*obj)->symbols()) {
		auto name = sym.getName();
		auto sec = sym.getSection();
		if (!name || *name != (entry.getName() + ".kd").str() || !sec || *sec == (*obj)->section_end()) {
			if (!name) consumeError(name.takeError());
			if (!sec) consumeError(sec.takeError());
			continue;
		}
		auto bytes = (*sec)->getContents();
		auto at = sym.getValue();
		if (!bytes || !at || *at + 58 > bytes->size()) {
			if (!bytes) consumeError(bytes.takeError());
			if (!at) consumeError(at.takeError());
			why = "the kernel's descriptor cannot be read";
			return false;
		}
		const char *p = bytes->data() + *at;
		memcpy(&scratch, p + 4, 4);
		memcpy(&rsrc1, p + 48, 4);
		props = uint32_t(uint8_t(p[56])) | uint32_t(uint8_t(p[57])) << 8;
		found = true;
	}
	if (!found)
		why = "the kernel's descriptor is not there";
	return found;
}

// Loops of a fragment shader whose waves can run code with EXEC at 0: LLVM goes on with a branch after all its pixels were discarded, or
// after it left out the helper pixels for a write. A condition all lanes share is a scalar there, and one worked out in vector registers
// is read from a lane that nothing wrote: the loop did not end and the graphics ring hung (2026-12-30: a sample's level, the same for all
// pixels, never equal to the first lane's). Compared lane by lane, a loop ends when no lane is left. Loops that count to a constant end.
static void loopsEndWithoutLanes(Function &k, FunctionAnalysisManager &fam) {
	fam.invalidate(k, PreservedAnalyses::none());
	ScalarEvolution &se = fam.getResult<ScalarEvolutionAnalysis>(k);
	const UniformityInfo &lanes = fam.getResult<UniformityInfoAnalysis>(k);
	SmallSetVector<Instruction *, 8> exits;
	for (Loop *l : fam.getResult<LoopAnalysis>(k).getLoopsInPreorder()) {
		SmallVector<BasicBlock *, 4> leave;
		l->getExitingBlocks(leave);
		if (any_of(leave, [&](BasicBlock *bb) { return se.getSmallConstantTripCount(l, bb); }))
			continue;
		for (BasicBlock *bb : leave)
			if (auto *br = dyn_cast<CondBrInst>(bb->getTerminator()); br && lanes.isUniformAtDef(br->getCondition()))
				exits.insert(br);
	}
	for (Instruction *br : exits) {
		IRBuilder<> b(br);
		Value *c = b.CreateZExt(cast<CondBrInst>(br)->getCondition(), b.getInt32Ty());
		InlineAsm *copy = InlineAsm::get(FunctionType::get(b.getInt32Ty(), {b.getInt32Ty()}, false), "", "=v,0", false);
		cast<CondBrInst>(br)->setCondition(b.CreateICmpNE(b.CreateCall(copy, {c}), b.getInt32(0)));
	}
}

// LLVM samples through a descriptor that differs between a wave's lanes in a loop (a waterfall loop), which leaves EXEC at 0. Where a scalar
// condition is needed on both sides of the loop, the block after it restores SCC first (s_cmp_lg_u32) and EXEC second. SIWholeQuadMode,
// which must not cut through SCC's live range, then puts what an attribute load after the loop needs (EXEC saved, whole quads) before that
// compare: it saves 0 and restores it later, and the rest of a fragment shader runs for no lane (what issue #131 saw). Neither
// instruction reads what the other writes, so EXEC goes first here, right after instruction selection made the loops.
struct ExecBeforeScc : MachineFunctionPass {
	static char ID;
	ExecBeforeScc() : MachineFunctionPass(ID) {}
	bool runOnMachineFunction(MachineFunction &f) override {
		if (f.getFunction().getCallingConv() != CallingConv::AMDGPU_PS)
			return false;
		const TargetInstrInfo &tii = *f.getSubtarget().getInstrInfo();
		const TargetRegisterInfo &tri = *f.getSubtarget().getRegisterInfo();
		bool changed = false;
		for (MachineBasicBlock &bb : f) {
			auto cmp = bb.begin();
			if (cmp == bb.end() || tii.getName(cmp->getOpcode()) != "S_CMP_LG_U32")
				continue;
			auto mov = std::next(cmp);
			if (mov == bb.end() || !tii.getName(mov->getOpcode()).starts_with("S_MOV_B") || !mov->getOperand(0).getReg().isPhysical() ||
			    !StringRef(tri.getName(mov->getOperand(0).getReg())).starts_with("EXEC"))
				continue;
			bb.splice(cmp, &bb, mov);
			changed = true;
		}
		return changed;
	}
};
char ExecBeforeScc::ID;

// Whether the kernel means a wave of 32: Metal's SIMD-group functions (a lane's index, a ballot, a shuffle, a reduction, a quad's broadcast)
// and `quad_shuffle_xor` are built for one, and so is a `simdgroup.barrier` (translated to a wavefront fence: a wave of 64 would fence half
// of what the kernel means). Plain per-thread work is not: as waves of 64 the same kernel runs twice the threads a SIMD of the same VGPRs
// holds (16 waves of 64 = 1024 lanes against 512), which is what Geekbench 7's image filters and its pressure solver spend their time on
// (2026-12-11). The ray traversal of rtlib.c is kept wave-of-32 too, but by hasRayQuery in compile(): linking rtlib.c inlines and erases
// rdna4_rt_intersect, so it is no longer visible here.
static uint64_t shaderScratch(ArrayRef<char> object);
static bool waveOf32(const Function &k) {
	const bool fragment = k.getCallingConv() == CallingConv::AMDGPU_PS;
	static const StringRef prefixes[] = {"llvm.amdgcn.wave.", "llvm.amdgcn.mbcnt.", "llvm.amdgcn.ballot", "llvm.amdgcn.permlane",
	                                     "llvm.amdgcn.readfirstlane", "llvm.amdgcn.readlane", "llvm.amdgcn.update.dpp",
	                                     "llvm.amdgcn.mov.dpp", "llvm.amdgcn.ds.bpermute", "llvm.amdgcn.ds.swizzle",
	                                     "llvm.amdgcn.wqm", "llvm.amdgcn.quad", "llvm.amdgcn.s.wait.event"};
	if (k.hasFnAttribute("rdna4-waves-of-32"))
		return true;
	const SyncScope::ID wavefront = k.getContext().getOrInsertSyncScopeID("wavefront");
	for (const Instruction &i : instructions(k)) {
		if (auto *f = dyn_cast<FenceInst>(&i); f && f->getSyncScopeID() == wavefront)
			return true;
		// (ldsRowShare's own row shares of 16 lanes, and a shuffle within a quad, DPP control below 0x100, read the same in either wave)
		if (auto *d = dyn_cast<IntrinsicInst>(&i); d && d->getIntrinsicID() == Intrinsic::amdgcn_update_dpp)
			if (const uint64_t ctrl = cast<ConstantInt>(d->getArgOperand(2))->getZExtValue(); ctrl < 0x100 || (ctrl & ~0xfull) == 0x150)
				continue;
		if (auto *c = dyn_cast<CallBase>(&i); c && c->getCalledFunction())
			for (const StringRef p : prefixes)
				// (a fragment shader's whole-quad mode and its loops over the descriptors its lanes hold are right in either wave)
				if (c->getCalledFunction()->getName().starts_with(p) &&
				    !(fragment && (p.ends_with("wqm") || p.ends_with("quad") || p.ends_with("readfirstlane"))))
					return true;
	}
	return false;
}

// Metal Performance Shaders takes an AMD card's SIMD groups for 64 lanes whatever the pipeline's threadExecutionWidth says, and these kernels
// count on it: one SIMD group's sum is a vector product's whole row, and attention has threadgroup memory for its threads / 64 partial sums.
// In waves of 32 half the row was missing, and the other sums were written over each other (2026-12-31).
static bool wavesOf64(StringRef kernel) {
	return is_contained({"sdpa_fwdNew", "sdpa_scaled_reductionNew", "NDArrayVectorMatrixMultiply_1_4", "LORADOWN_gemv_kernel"}, kernel);
}

// Whether `f` can come to call itself.
static bool recursive(Function *f) {
	SmallPtrSet<Function *, 16> seen;
	SmallVector<Function *, 16> next{f};
	while (!next.empty())
		for (Instruction &i : instructions(*next.pop_back_val()))
			if (auto *c = dyn_cast<CallInst>(&i); c && c->getCalledFunction() && !c->getCalledFunction()->isDeclaration()) {
				if (c->getCalledFunction() == f)
					return true;
				if (seen.insert(c->getCalledFunction()).second)
					next.push_back(c->getCalledFunction());
			}
	return false;
}

// Whether the comparisons of one float with constants on the way to `c` exclude each other. PyTorch's gamma(x) from 12 up is
// exp(log_gamma(x)), and its log_gamma(x) below 12 is log(gamma(x)): inlined into each other they never end, but the third is behind
// x < 12 and x >= 12.
static bool neverReached(CallInst *c) {
	Function &f = *c->getFunction();
	DominatorTree dt(f);
	MapVector<Value *, SmallVector<std::pair<FCmpInst *, bool>, 4>> known;   // the comparisons of a value, and their outcomes
	for (BasicBlock &bb : f) {
		Instruction *end = bb.getTerminator();
		Value *condition;
		BasicBlock *yes, *no;
		if (!match(end, m_Br(m_Value(condition), yes, no)) || yes == no)
			continue;
		auto *cmp = dyn_cast<FCmpInst>(condition);
		if (!cmp || !isa<ConstantFP>(cmp->getOperand(1)))
			continue;
		for (BasicBlock *to : {yes, no})
			if (dt.dominates(BasicBlockEdge(&bb, to), c->getParent()))
				known[cmp->getOperand(0)].push_back({cmp, to == yes});
	}
	for (auto &comparisons : known) {
		const auto &all = comparisons.second;
		// The outcomes change only at the constants: them, their neighbours, the infinities and NaN tried stand for every value.
		const fltSemantics &type = comparisons.first->getType()->getFltSemantics();
		SmallVector<APFloat, 16> tries{APFloat::getInf(type), APFloat::getInf(type, true)};
		if (none_of(all, [](const auto &k) { return k.first->hasNoNaNs(); }))
			tries.push_back(APFloat::getNaN(type));
		for (const auto &k : all) {
			const APFloat at = cast<ConstantFP>(k.first->getOperand(1))->getValueAPF();
			APFloat below = at, above = at;
			below.next(true), above.next(false);
			tries.append({at, below, above});
		}
		if (none_of(tries, [&](const APFloat &v) {
			    return all_of(all, [&](const auto &k) {
				    return FCmpInst::compare(v, cast<ConstantFP>(k.first->getOperand(1))->getValueAPF(), k.first->getPredicate()) == k.second;
			    });
		    }))
			return true;
	}
	return false;
}

// Every call in `entry` inlined, and in what that brings; `recurses`: which functions it called can come to call themselves. An error: more than
// `most` calls of those.
static std::string inlineCalls(Function &entry, unsigned most, std::map<Function *, bool> &recurses) {
	unsigned deep = 0;
	for (bool again = true; again;) {
		again = false;
		for (Instruction &i : instructions(entry))
			if (auto *c = dyn_cast<CallInst>(&i); c && c->getCalledFunction() && !c->getCalledFunction()->isDeclaration()) {
				Function *callee = c->getCalledFunction();
				if (!recurses.count(callee))
					recurses[callee] = recursive(callee);
				if (recurses[callee]) {
					if (neverReached(c)) {
						if (!c->getType()->isVoidTy())
							c->replaceAllUsesWith(PoisonValue::get(c->getType()));
						c->eraseFromParent();
						again = true;
						break;
					}
					if (++deep > most)
						return callee->getName().str() + " calls itself without a known end, which is not supported yet";
				}
				InlineFunctionInfo ifi;
				if (!InlineFunction(*c, ifi).isSuccess())
					return "cannot inline " + callee->getName().str();
				again = true;
				break;
			}
	}
	return "";
}

// Whether inlining every call in `f` finds no end, tried on a copy
static bool endless(Function *f) {
	ValueToValueMapTy copies;
	Function *tried = CloneFunction(f, copies);
	std::map<Function *, bool> recurses;
	const bool is = !inlineCalls(*tried, 64, recurses).empty();
	tried->eraseFromParent();
	return is;
}

// `f`, which calls itself, as a loop over a stack of its own: every call here is inlined, so a call back into it cannot be one. Each depth
// has a frame: what the calls after it need (its variables, the values used past a call of itself), its arguments and where it goes on. A
// call fills the next frame and starts over; a return leaves its result, goes a frame back and on from there. The arguments every call
// passes on as they are stay arguments. All of these, and the repeats of a loop with a call in it, go through one block (`head`): a loop
// entered in its middle, by a return, never ended on the card where lanes went different ways. A lane's stack is `bytes` long; deeper than
// that a call returns 0 (Metal leaves it undefined).
static std::string onFrames(Function *f, uint64_t bytes) {
	LLVMContext &ctx = f->getContext();
	const DataLayout &dl = f->getParent()->getDataLayout();
	Type *i32 = Type::getInt32Ty(ctx);
	SmallVector<CallInst *, 8> calls;
	for (Instruction &i : make_early_inc_range(instructions(*f))) {
		if (auto *c = dyn_cast<CallInst>(&i); c && c->getCalledFunction() == f)
			calls.push_back(c);
		if (i.isLifetimeStartOrEnd())
			i.eraseFromParent();
	}
	BasicBlock *body = f->getEntryBlock().splitBasicBlock(f->getEntryBlock().getFirstNonPHIOrDbgOrAlloca(), "enter"), *entry = &f->getEntryBlock();
	SmallVector<BasicBlock *, 8> after;   // where `head` goes on: behind the calls, then the loops' first blocks
	IRBuilder<> b(entry->getTerminator());
	AllocaInst *back = b.CreateAlloca(i32), *deep = b.CreateAlloca(i32), *where = b.CreateAlloca(i32);
	AllocaInst *result = f->getReturnType()->isVoidTy() ? nullptr : b.CreateAlloca(f->getReturnType());
	b.CreateStore(b.getInt32(0), deep);
	b.CreateStore(b.getInt32(0), where);
	for (CallInst *c : calls) {
		after.push_back(c->getParent()->splitBasicBlock(c->getNextNode(), "after"));
		b.SetInsertPoint(&after.back()->front());
		if (result)
			c->replaceAllUsesWith(b.CreateLoad(c->getType(), result));
	}
	SmallVector<AllocaInst *, 32> kept;   // each frame's
	for (Instruction &i : instructions(*f))
		if (auto *a = dyn_cast<AllocaInst>(&i)) {
			if (!a->isStaticAlloca())
				return f->getName().str() + " calls itself and has an array of a size known at run time, which is not supported yet";
			if (a != deep && a != where && a != result)
				kept.push_back(a);
		}
	DominatorTree dt(*f);
	LoopInfo loops(dt);
	SmallVector<std::pair<BasicBlock *, BasicBlock *>, 8> repeats;   // a loop's last block and its first
	for (Loop *l : loops.getLoopsInPreorder())
		if (any_of(calls, [&](CallInst *c) { return l->contains(c); })) {
			SmallVector<BasicBlock *, 4> last;
			l->getLoopLatches(last);
			for (BasicBlock *bb : last)
				repeats.push_back({bb, l->getHeader()});
			after.push_back(l->getHeader());
			while (auto *phi = dyn_cast<PHINode>(&l->getHeader()->front()))
				kept.push_back(DemotePHIToStack(phi, entry->getTerminator()->getIterator()));
		}
	// The values some path from behind a call reads without passing where they are made (again: a PHI in memory leaves one load of it)
	auto isAcross = [&](Instruction &i) {
		if (isa<AllocaInst>(i) || i.getType()->isVoidTy())
			return false;
		SmallPtrSet<BasicBlock *, 8> reads, seen{i.getParent()};
		for (Use &use : i.uses())
			reads.insert(isa<PHINode>(use.getUser()) ? cast<PHINode>(use.getUser())->getIncomingBlock(use) : cast<Instruction>(use.getUser())->getParent());
		SmallVector<BasicBlock *, 16> next(after.begin(), after.end());
		while (!next.empty()) {
			BasicBlock *bb = next.pop_back_val();
			if (!seen.insert(bb).second)
				continue;
			if (reads.count(bb))
				return true;
			append_range(next, successors(bb));
		}
		return false;
	};
	for (bool again = true; again;) {
		SmallVector<Instruction *, 32> across;
		for (Instruction &i : instructions(*f))
			if (isAcross(i))
				across.push_back(&i);
		again = !across.empty();
		for (Instruction *i : across)
			kept.push_back(isa<PHINode>(i) ? DemotePHIToStack(cast<PHINode>(i), entry->getTerminator()->getIterator()) : DemoteRegToStack(*i, false, entry->getTerminator()->getIterator()));
	}
	std::vector<AllocaInst *> passed(f->arg_size(), nullptr);
	for (Argument &a : f->args()) {
		if (all_of(calls, [&](CallInst *c) { return c->getArgOperand(a.getArgNo()) == &a; }))
			continue;
		b.SetInsertPoint(entry->getTerminator());
		AllocaInst *slot = passed[a.getArgNo()] = b.CreateAlloca(a.getType());
		for (Use &u : make_early_inc_range(a.uses())) {
			auto *user = cast<Instruction>(u.getUser());
			b.SetInsertPoint(isa<PHINode>(user) ? cast<PHINode>(user)->getIncomingBlock(u)->getTerminator() : user);
			u.set(b.CreateLoad(a.getType(), slot));
		}
		b.SetInsertPoint(entry->getTerminator());
		b.CreateStore(&a, slot);
		kept.push_back(slot);
	}
	SmallVector<Type *, 32> fields;
	for (AllocaInst *a : kept)
		fields.push_back(ArrayType::get(a->getAllocatedType(), cast<ConstantInt>(a->getArraySize())->getZExtValue()));
	StructType *frame = StructType::get(ctx, fields);
	const uint64_t most = bytes / dl.getTypeAllocSize(frame);
	if (most < 2)
		return f->getName().str() + " calls itself with " + std::to_string(dl.getTypeAllocSize(frame).getFixedValue()) + " bytes of variables, which is not supported yet";
	b.SetInsertPoint(&entry->front());
	AllocaInst *frames = b.CreateAlloca(ArrayType::get(frame, most), nullptr, "frames");
	frames->setAlignment(Align(16));
	DenseMap<AllocaInst *, unsigned> field;
	for (unsigned k = 0; k < kept.size(); k++)
		field[kept[k]] = k;
	auto at = [&](AllocaInst *a, Value *depth) { return b.CreateInBoundsGEP(frames->getAllocatedType(), frames, {b.getInt32(0), depth, b.getInt32(field[a])}); };

	SmallVector<ReturnInst *, 8> returns;
	for (BasicBlock &bb : *f)
		if (auto *ret = dyn_cast<ReturnInst>(bb.getTerminator()))
			returns.push_back(ret);
	BasicBlock *leave = BasicBlock::Create(ctx, "return", f), *done = BasicBlock::Create(ctx, "done", f), *on = BasicBlock::Create(ctx, "resume", f);
	BasicBlock *head = BasicBlock::Create(ctx, "head", f, body);
	entry->getTerminator()->setSuccessor(0, head);
	b.SetInsertPoint(head);
	SwitchInst *to = b.CreateSwitch(b.CreateLoad(i32, where), body);
	for (unsigned k = 0; k < after.size(); k++)
		to->addCase(b.getInt32(k + 1), after[k]);
	for (auto [last, first] : repeats) {
		BasicBlock *again = BasicBlock::Create(ctx, "again", f);
		last->getTerminator()->replaceSuccessorWith(first, again);
		b.SetInsertPoint(again);
		b.CreateStore(b.getInt32(1 + (find(after, first) - after.begin())), where);
		b.CreateBr(head);
	}
	for (ReturnInst *ret : returns) {
		b.SetInsertPoint(ret);
		if (result)
			b.CreateStore(ret->getReturnValue(), result);
		b.CreateBr(leave);
		ret->eraseFromParent();
	}
	b.SetInsertPoint(leave);
	Value *depth = b.CreateLoad(i32, deep);
	b.CreateCondBr(b.CreateICmpEQ(depth, b.getInt32(0)), done, on);
	b.SetInsertPoint(done);
	result ? b.CreateRet(b.CreateLoad(result->getAllocatedType(), result)) : b.CreateRetVoid();
	b.SetInsertPoint(on);
	depth = b.CreateSub(depth, b.getInt32(1));
	b.CreateStore(depth, deep);
	b.CreateStore(b.CreateLoad(i32, at(back, depth)), where);
	b.CreateBr(head);
	for (unsigned k = 0; k < calls.size(); k++) {
		CallInst *c = calls[k];
		BasicBlock *from = c->getParent(), *deeper = BasicBlock::Create(ctx, "deeper", f);
		b.SetInsertPoint(from->getTerminator());
		Value *now = b.CreateLoad(i32, deep), *next = b.CreateAdd(now, b.getInt32(1));
		if (result)
			b.CreateStore(Constant::getNullValue(result->getAllocatedType()), result);
		Value *fits = b.CreateICmpULT(next, b.getInt32(most));
		b.CreateStore(b.CreateSelect(fits, b.getInt32(0), b.getInt32(k + 1)), where);
		b.CreateCondBr(fits, deeper, head);
		from->getTerminator()->eraseFromParent();
		b.SetInsertPoint(deeper);
		b.CreateStore(b.getInt32(k + 1), at(back, now));
		for (unsigned n = 0; n < passed.size(); n++)
			if (passed[n])
				b.CreateStore(c->getArgOperand(n), at(passed[n], next));
		b.CreateStore(next, deep);
		b.CreateBr(head);
		c->eraseFromParent();
	}
	for (AllocaInst *a : kept) {
		for (Use &u : make_early_inc_range(a->uses())) {
			auto *user = cast<Instruction>(u.getUser());
			b.SetInsertPoint(isa<PHINode>(user) ? cast<PHINode>(user)->getIncomingBlock(u)->getTerminator() : user);
			u.set(at(a, b.CreateLoad(i32, deep)));
		}
		a->eraseFromParent();
	}
	f->removeFnAttr(Attribute::Memory);
	return "";
}

// The compiler does not know how deep a function that calls itself goes, and every call is inlined. PyTorch's bessel_j1(x) does it once:
// below 0 it is -bessel_j1(-x). The call gets a copy of the function without the branches its argument cannot take: those the comparisons
// with constants on the way to the call decide, of the argument or of what it is the negative of. A copy that would still call the
// function: onFrames.
static std::string endSelfCalls(Function *root, uint64_t stack) {
	SetVector<Function *> framed;
	SetVector<Function *> reached;
	SmallVector<CallInst *, 4> calls;
	reached.insert(root);
	for (unsigned n = 0; n < reached.size(); n++)
		for (Instruction &i : instructions(*reached[n]))
			if (auto *c = dyn_cast<CallInst>(&i); c && c->getCalledFunction() && !c->getCalledFunction()->isDeclaration()) {
				reached.insert(c->getCalledFunction());
				if (c->getCalledFunction() == reached[n])
					calls.push_back(c);
			}
	// The block's end as a branch on a comparison of `v` with a constant (no denormal: a kernel may take those for 0).
	auto branchOn = [](BasicBlock &bb, const Value *v) -> const FCmpInst * {
		Value *condition;
		BasicBlock *yes, *no;
		if (!match(bb.getTerminator(), m_Br(m_Value(condition), yes, no)) || yes == no)
			return nullptr;
		auto *cmp = dyn_cast<FCmpInst>(condition);
		auto *k = cmp && cmp->getOperand(0) == v ? dyn_cast<ConstantFP>(cmp->getOperand(1)) : nullptr;
		return k && !k->getValueAPF().isDenormal() ? cmp : nullptr;
	};
	auto outcome = [](const FCmpInst *cmp, const APFloat &v) {
		return FCmpInst::compare(v, cast<ConstantFP>(cmp->getOperand(1))->getValueAPF(), cmp->getPredicate());
	};
	for (CallInst *c : calls) {
		Function *f = c->getFunction();
		DominatorTree dt(*f);
		ValueToValueMapTy copies;
		Function *copy = CloneFunction(f, copies);
		for (Argument &a : f->args()) {
			Value *from = c->getArgOperand(a.getArgNo());
			const bool negative = match(from, m_FNeg(m_Value(from)));
			if (!a.getType()->isFloatingPointTy())
				continue;
			SmallVector<std::pair<const FCmpInst *, bool>, 4> known;   // of `from`, on the way to the call
			SmallVector<BasicBlock *, 8> open;                         // of the argument
			// The outcomes change only at the constants: them, their neighbours, the infinities and NaN tried stand for every value.
			const fltSemantics &type = a.getType()->getFltSemantics();
			SmallVector<APFloat, 32> tries{APFloat::getInf(type), APFloat::getInf(type, true), APFloat::getNaN(type)};
			auto tryAround = [&](const FCmpInst *cmp) {
				APFloat at = cast<ConstantFP>(cmp->getOperand(1))->getValueAPF();
				for (unsigned sign : {0u, 1u}) {
					APFloat below = at, above = at;
					below.next(true), above.next(false);
					tries.append({at, below, above});
					at.changeSign();
				}
			};
			for (BasicBlock &bb : *f) {
				if (const FCmpInst *cmp = branchOn(bb, &a)) {
					open.push_back(&bb);
					tryAround(cmp);
				}
				if (const FCmpInst *cmp = branchOn(bb, from)) {
					for (unsigned way : {0u, 1u})
						if (dt.dominates(BasicBlockEdge(&bb, bb.getTerminator()->getSuccessor(way)), c->getParent()))
							known.push_back({cmp, !way});
					tryAround(cmp);
				}
			}
			erase_if(tries, [&](const APFloat &v) {
				return any_of(known, [&](const auto &k) { return outcome(k.first, v) != k.second || (v.isNaN() && k.first->hasNoNaNs()); });
			});
			for (BasicBlock *bb : open) {
				const FCmpInst *cmp = branchOn(*bb, &a);
				auto goes = [&](const APFloat &v) { return outcome(cmp, negative ? neg(v) : v); };
				if (const bool always = all_of(tries, goes); always || none_of(tries, goes)) {
					auto *in = cast<BasicBlock>(copies[bb]);
					in->getTerminator()->setOperand(0, ConstantInt::getBool(f->getContext(), always));
					ConstantFoldTerminator(in);
				}
			}
		}
		removeUnreachableBlocks(*copy);
		if (any_of(instructions(*copy), [&](Instruction &i) { return isa<CallInst>(i) && cast<CallInst>(i).getCalledFunction() == f; })) {
			copy->eraseFromParent();
			// (called with a constant integer, f(5): the inliner may fold its way to the end)
			if (any_of(f->users(), [&](User *u) {
				    auto *from = dyn_cast<CallInst>(u);
				    return from && from->getFunction() != f && any_of(from->args(), [](const Use &a) { return isa<ConstantInt>(a); });
			    }) && !endless(root))
				continue;
			framed.insert(f);
			continue;
		}
		c->setCalledFunction(copy);
	}
	for (Function *f : framed)
		if (std::string why = onFrames(f, stack); !why.empty())
			return why;
	return "";
}

// A local array that only ever holds constants, all stored before any is read, as a constant table, which a kernel reads from its code
// object (tablesInMemory). PyTorch's igamma has a float[25][25] of coefficients: Metal's compiler stores its 625 numbers one by one, each
// lane made them anew in scratch, and every inlined call had an array of its own. Only arrays read at an index known at run time and of
// more than 32 words, the most a vector of registers holds: smaller ones AMDGPU can keep in registers.
static void constantArrays(Function &f) {
	const DataLayout &dl = f.getParent()->getDataLayout();
	SmallVector<AllocaInst *, 4> arrays;
	for (Instruction &i : f.getEntryBlock())
		if (auto *a = dyn_cast<AllocaInst>(&i); a && a->isStaticAlloca() && a->getAllocationSize(dl) && a->getAllocationSize(dl)->getFixedValue() > 128)
			arrays.push_back(a);
	if (arrays.empty())
		return;
	DominatorTree dt(f);
	for (AllocaInst *a : arrays) {
		SmallVector<std::pair<Instruction *, int64_t>, 8> pointers{{a, 0}};   // and their offsets (-1: known at run time)
		SmallVector<std::pair<StoreInst *, int64_t>, 64> stores;
		SmallVector<LoadInst *, 8> loads;
		SmallVector<Instruction *, 4> marks;   // the array's lifetime
		SmallVector<uint8_t, 0> bytes(a->getAllocationSize(dl)->getFixedValue());
		bool plain = true, indexed = false;
		for (unsigned n = 0; n < pointers.size() && plain; n++) {
			auto [p, offset] = pointers[n];
			for (User *u : p->users()) {
				auto *g = dyn_cast<GetElementPtrInst>(u);
				auto *l = dyn_cast<LoadInst>(u);
				auto *s = dyn_cast<StoreInst>(u);
				if (isa<BitCastInst>(u) && u->getType()->isPointerTy()) {   // (to the same type: AIR has them)
					pointers.push_back({cast<Instruction>(u), offset});
				} else if (g && g->getType()->isPointerTy()) {
					APInt by(dl.getIndexTypeSizeInBits(g->getType()), 0);
					const bool fixed = offset >= 0 && g->accumulateConstantOffset(dl, by) && !by.isNegative();
					indexed |= !fixed;
					pointers.push_back({g, fixed ? offset + by.getSExtValue() : -1});
				} else if (l && l->isSimple()) {
					loads.push_back(l);
				} else if (s && s->isSimple() && s->getPointerOperand() == p && offset >= 0 && (stores.empty() || s->getParent() == stores[0].first->getParent()) &&
				           (isa<ConstantFP>(s->getValueOperand()) || isa<ConstantInt>(s->getValueOperand())) &&
				           offset + dl.getTypeStoreSize(s->getValueOperand()->getType()).getFixedValue() <= bytes.size()) {
					stores.push_back({s, offset});
				} else if (isa<LifetimeIntrinsic>(u)) {
					marks.push_back(cast<Instruction>(u));
				} else {
					plain = false;
				}
			}
		}
		if (!plain || !indexed || stores.empty())
			continue;
		llvm::sort(stores, [](const auto &x, const auto &y) { return x.first->comesBefore(y.first); });
		if (!all_of(loads, [&](LoadInst *l) { return dt.dominates(stores.back().first, l); }))
			continue;
		for (auto [s, offset] : stores) {
			auto *number = dyn_cast<ConstantFP>(s->getValueOperand());
			const APInt bits = number ? number->getValueAPF().bitcastToAPInt() : cast<ConstantInt>(s->getValueOperand())->getValue();
			for (unsigned k = 0; k < dl.getTypeStoreSize(s->getValueOperand()->getType()).getFixedValue(); k++)
				bytes[offset + k] = static_cast<uint8_t>(bits.lshr(8 * k).zextOrTrunc(8).getZExtValue());
			s->eraseFromParent();
		}
		for (Instruction *i : marks)
			i->eraseFromParent();
		Constant *numbers = ConstantDataArray::get(f.getContext(), ArrayRef<uint8_t>(bytes));
		auto *table = new GlobalVariable(*f.getParent(), numbers->getType(), true, GlobalValue::InternalLinkage, numbers, a->getName() + ".table", nullptr,
		                                 GlobalValue::NotThreadLocal, 4);
		table->setAlignment(a->getAlign());
		for (auto [p, offset] : drop_begin(pointers))
			p->mutateType(table->getType());
		a->mutateType(table->getType());
		a->replaceAllUsesWith(table);
		a->mutateType(PointerType::get(f.getContext(), dl.getAllocaAddrSpace()));
		a->eraseFromParent();
	}
}

// A fragment shader's writes to device memory made by the pixels it covers only, not by the helper lanes that fill up their quads: LLVM leaves
// whole-quad mode for texture and buffer-resource writes but not for these (Mesa's nir_lower_helper_writes), so a pixel on an edge shared by
// two triangles counted twice as soon as the shader used an interpolated value. An atomic gives a helper lane zero. (Not a flat pointer: it is
// a local array's, which helper lanes need for their quad's derivatives.)
static void noHelperWrites(Function &f) {
	SmallVector<Instruction *, 8> writes;
	for (Instruction &i : instructions(f)) {
		unsigned space = 0;
		if (auto *s = dyn_cast<StoreInst>(&i))
			space = s->getPointerAddressSpace();
		else if (auto *a = dyn_cast<AtomicRMWInst>(&i))
			space = a->getPointerAddressSpace();
		else if (auto *x = dyn_cast<AtomicCmpXchgInst>(&i))
			space = x->getPointerAddressSpace();
		else if (auto *c = dyn_cast<AnyMemIntrinsic>(&i))
			space = c->getDestAddressSpace();
		if (space == 1)
			writes.push_back(&i);
	}
	for (Instruction *w : writes) {
		IRBuilder<> b(w);
		Value *covered = b.CreateIntrinsic(Intrinsic::amdgcn_live_mask, ArrayRef<Type *>(), ArrayRef<Value *>());
		BasicBlock *before = w->getParent();
		Instruction *end = SplitBlockAndInsertIfThen(covered, w->getIterator(), false);
		BasicBlock *after = w->getParent();
		w->moveBefore(end->getIterator());
		if (w->use_empty())
			continue;
		PHINode *r = PHINode::Create(w->getType(), 2, "", after->begin());
		w->replaceAllUsesWith(r);
		r->addIncoming(w, end->getParent());
		r->addIncoming(Constant::getNullValue(w->getType()), before);
	}
}

// The remainders of 16-bit floats, which the optimiser also makes of a float's between conversions (MLX's and PyTorch's fmod of bfloats).
// Of bfloats the backend has none (it asked for a library's and left the result undefined): as a float's, which holds it exactly.
// Of halves its short form divides in half: the quotient rounded up to a whole number (2y less one ulp by y) or past 65504 gave a wrong
// remainder, and Metal wants 0 ulp. In float: first by 2^20 y, then by y, each quotient (2^20 at most) one off at the worst, and then one
// y more or less: right for every pair of halves. After the optimiser, which would narrow them again.
static void remaindersOf16(Function &f) {
	SmallVector<BinaryOperator *, 8> found;
	for (Instruction &i : instructions(f))
		if (auto *o = dyn_cast<BinaryOperator>(&i); o && o->getOpcode() == Instruction::FRem && o->getType()->getScalarType()->is16bitFPTy())
			found.push_back(o);
	for (BinaryOperator *o : found) {
		IRBuilder<> b(o);
		Type *wide = o->getType()->getWithNewType(b.getFloatTy());
		Value *x = b.CreateFPExt(o->getOperand(0), wide), *y = b.CreateFPExt(o->getOperand(1), wide), *r;
		if (o->getType()->getScalarType()->isBFloatTy()) {
			r = b.CreateFRemFMF(x, y, o);
		} else {
			auto k = [&](double v) { return ConstantFP::get(wide, v); };
			auto less = [&](Value *v, Value *q, Value *by) {   // v - trunc(q) * by
				q = b.CreateFNeg(b.CreateUnaryIntrinsic(Intrinsic::trunc, q));
				return b.CreateIntrinsic(Intrinsic::fma, {wide}, {q, by, v});
			};
			Value *ax = b.CreateUnaryIntrinsic(Intrinsic::fabs, x), *ay = b.CreateUnaryIntrinsic(Intrinsic::fabs, y);
			FastMathFlags approx;
			approx.setApproxFunc(), approx.setAllowReciprocal();   // (one ulp off: the instruction alone)
			b.setFastMathFlags(approx);
			Value *inverse = b.CreateFDiv(k(1.0), ay);
			b.clearFastMathFlags();
			r = less(ax, b.CreateFMul(ax, b.CreateFMul(inverse, k(0x1p-20))), b.CreateFMul(ay, k(0x1p20)));
			r = less(r, b.CreateFMul(r, inverse), ay);
			r = b.CreateSelect(b.CreateFCmpOLT(r, k(0.0)), b.CreateFAdd(r, ay), r);
			r = b.CreateSelect(b.CreateFCmpOGE(r, ay), b.CreateFSub(r, ay), r);
			r = b.CreateSelect(b.CreateFCmpOLT(ax, ay), ax, r);   // (y infinite too)
			r = b.CreateIntrinsic(Intrinsic::copysign, {wide}, {r, x});
		}
		o->replaceAllUsesWith(b.CreateFPTrunc(r, o->getType()));
		o->eraseFromParent();
	}
}

// Functions that call each other without a known end: the others inlined into the first the kernel or shader reaches, which then calls itself
// (endSelfCalls goes on from there).
static std::string joinCycles(Function *root) {
	SetVector<Function *> reached;
	reached.insert(root);
	for (unsigned n = 0; n < reached.size(); n++) {
		Function *f = reached[n];
		auto calls = [](Function *in, Function *to) { return any_of(instructions(*in), [&](Instruction &i) { return isa<CallInst>(i) && cast<CallInst>(i).getCalledFunction() == to; }); };
		if (n && !calls(f, f) && recursive(f) && endless(f)) {
			for (unsigned round = 0;; round++) {
				CallInst *next = nullptr;
				for (Instruction &i : instructions(*f))
					if (auto *c = dyn_cast<CallInst>(&i); c && c->getCalledFunction() && !c->getCalledFunction()->isDeclaration() && c->getCalledFunction() != f && recursive(c->getCalledFunction()))
						next = c;
				if (!next)
					break;
				InlineFunctionInfo ifi;
				if (round == 64 || calls(next->getCalledFunction(), next->getCalledFunction()) || !InlineFunction(*next, ifi).isSuccess())
					return f->getName().str() + " and others call each other in more than one way, which is not supported yet";
			}
		}
		for (Instruction &i : instructions(*f))
			if (auto *c = dyn_cast<CallInst>(&i); c && c->getCalledFunction() && !c->getCalledFunction()->isDeclaration())
				reached.insert(c->getCalledFunction());
	}
	return "";
}

// The first error LLVM reports in a translation: it goes on after one ("no libcall available for frem", an operation it cannot make, no
// registers left) and gives code that computes something else, which must not be run. Warnings are printed, as without this.
struct LlvmErrors : DiagnosticHandler {
	std::string first;
	bool handleDiagnostics(const DiagnosticInfo &info) override {
		if (info.getSeverity() != DS_Error)
			return true;   // (a warning, "loop not unrolled", is no part of the answer)
		if (first.empty()) {
			raw_string_ostream out(first);
			DiagnosticPrinterRawOStream printer(out);
			info.print(printer);
		}
		return true;
	}
};

// A texel written to an sRGB texture as sRGB, as Apple's GPUs do: the card's image stores leave the encoding out. The descriptor says which
// it is (SQ_IMG_RSRC_WORD1 FORMAT: 64 8_SRGB, 65 8_8_SRGB, 66 8_8_8_8_SRGB); the alpha stays linear.
static void encodeSrgbWrites(Function &f) {
	SmallVector<IntrinsicInst *, 8> stores;
	for (Instruction &i : instructions(f))
		if (auto *c = dyn_cast<IntrinsicInst>(&i); c && c->getCalledFunction()->getName().starts_with("llvm.amdgcn.image.store."))
			if (c->getArgOperand(0)->getType() == FixedVectorType::get(Type::getFloatTy(f.getContext()), 4))
				stores.push_back(c);
	for (IntrinsicInst *c : stores) {
		IRBuilder<> b(c);
		Value *texel = c->getArgOperand(0), *t = c->getArgOperand(c->arg_size() - 3);
		Value *format = b.CreateAnd(b.CreateLShr(b.CreateExtractElement(t, 1), 17), 255);
		BasicBlock *before = c->getParent();
		Instruction *then = SplitBlockAndInsertIfThen(b.CreateICmpULT(b.CreateSub(format, b.getInt32(64)), b.getInt32(3)), c, false);
		b.SetInsertPoint(then);
		Type *v3 = FixedVectorType::get(b.getFloatTy(), 3), *v4 = texel->getType();
		auto k = [&](double x) { return ConstantFP::get(v3, x); };
		Value *v = b.CreateShuffleVector(texel, ArrayRef<int>{0, 1, 2});
		v = b.CreateMinNum(b.CreateMaxNum(v, k(0)), k(1));   // (0 for a NaN)
		Value *curve = b.CreateUnaryIntrinsic(Intrinsic::exp2, b.CreateFMul(b.CreateUnaryIntrinsic(Intrinsic::log2, v), k(1 / 2.4)));
		v = b.CreateSelect(b.CreateFCmpOLT(v, k(0.0031308)), b.CreateFMul(v, k(12.92)), b.CreateFSub(b.CreateFMul(curve, k(1.055)), k(0.055)));
		Value *encoded = b.CreateShuffleVector(b.CreateShuffleVector(v, ArrayRef<int>{0, 1, 2, -1}), texel, ArrayRef<int>{0, 1, 2, 7});
		b.SetInsertPoint(c);
		PHINode *stored = b.CreatePHI(v4, 2);
		stored->addIncoming(texel, before);
		stored->addIncoming(encoded, then->getParent());
		c->setArgOperand(0, stored);
	}
}

// Metal Performance Shaders' convolutions for AMD cards (ndArrayWinogradAMD_NCHW and three more) step back from a buffer with a 32-bit index
// below zero and forward again in the next step: Apple's driver for those cards had 32-bit offsets, where that wraps. In 64 bits the index
// lost its sign, 8 GB past the buffer (Vision's barcode network hung the gfx ring, 2026-12-31): it keeps it here.
static void signedOffsets(Module &m) {
	for (Function &f : m)
		for (Instruction &i : make_early_inc_range(instructions(f)))
			if (auto *g = dyn_cast<GetElementPtrInst>(&i); g && g->getPointerAddressSpace() == 1)
				for (Use &index : g->indices())
					if (auto *z = dyn_cast<ZExtInst>(index); z && z->getSrcTy()->isIntegerTy(32)) {
						index.set(IRBuilder<>(g).CreateSExt(z->getOperand(0), z->getType()));
						g->setNoWrapFlags(GEPNoWrapFlags::none());
					}
}

static std::string compile(Module &m, Function *entry, Function *air, bool pal, SmallVectorImpl<char> &object, bool *localArrays = nullptr,
                           unsigned guardTable = ~0u, unsigned guardMaxInstrs = ~0u, bool *guarded = nullptr, bool allowWave64 = false) {
	auto *errors = new LlvmErrors;   // (the context's; a copy of the module compiled later brings its own)
	m.getContext().setDiagnosticHandler(std::unique_ptr<DiagnosticHandler>(errors));
	// The AIR function and whatever it calls inlined into the entry; the module's other entry points go (they need not translate).
	for (const char *list : {"air.kernel", "air.vertex", "air.fragment"})
		for (unsigned i = 0; m.getNamedMetadata(list) && i < m.getNamedMetadata(list)->getNumOperands(); i++)
			if (auto *k = mdconst::dyn_extract_or_null<Function>(m.getNamedMetadata(list)->getOperand(i)->getOperand(0)); k && k != air) {
				k->replaceAllUsesWith(PoisonValue::get(k->getType()));
				k->eraseFromParent();
			}
	if (air->getName().contains("AMD"))
		signedOffsets(m);
	if (std::string why = joinCycles(air); !why.empty())
		return why;
	if (std::string why = endSelfCalls(air, pal ? 1920 : 7680); !why.empty())   // (two of them fit what a lane gets: draws RDNA4_MTLC_DRAW_SCRATCH)
		return why;
	if (!pal)
		for (Function &f : m)
			if (!f.isDeclaration())
				constantArrays(f);
	// Threadgroup variables have no initial value in Metal, but AIR can carry one (vkQuake's SPIRV-Cross light_mask: zeros), which
	// AMDGPU refuses for LDS: dropped.
	for (GlobalVariable &g : m.globals())
		if (g.getAddressSpace() == 3 && g.hasInitializer() && !isa<UndefValue>(g.getInitializer()))
			g.setInitializer(UndefValue::get(g.getValueType()));
	// ... and 16-byte aligned (AIR says the element's): the backend then reads four consecutive words with one ds_load_b128, not two
	// ds_load_2addr_b32 (a tiled GEMM's row of its LDS tile, 2026-12-21)
	for (GlobalVariable &g : m.globals())
		if (g.getAddressSpace() == 3 && g.getAlign().valueOrOne() < Align(16) && m.getDataLayout().getTypeAllocSize(g.getValueType()) >= 16)
			g.setAlignment(Align(16));
	std::map<Function *, bool> recurses;
	if (std::string why = inlineCalls(*entry, 256, recurses); !why.empty())
		return why;
	// Inlined functions go (the AIR function too): their original bodies would only have to be legalised as well. Those that call each
	// other have no other user left, but keep each other: without their bodies first (PyTorch's gamma has a local array: no pipeline).
	for (Function &f : m)
		if (&f != entry && !f.isDeclaration() && recursive(&f))
			f.deleteBody();
	for (bool again = true; again;) {
		again = false;
		for (Function &f : make_early_inc_range(m))
			if (&f != entry && !f.isDeclaration() && f.use_empty()) {
				f.eraseFromParent();
				again = true;
			}
	}
	if (std::string why = legalize(*entry); !why.empty())
		return why;
	encodeSrgbWrites(*entry);

	// Retarget: AMDGPU's triple (HSA for kernels, PAL for shaders: its metadata carries their register values) and data layout, no AIR
	// metadata.
	const Triple triple(pal ? "amdgcn-amd-amdpal" : "amdgcn-amd-amdhsa");
	std::string err;
	const Target *target = TargetRegistry::lookupTarget(triple, err);
	if (!target)
		return "no AMDGPU target in this LLVM: " + err;
	bool denormsDisable = false, fastMathEnable = false;
	if (NamedMDNode *opts = m.getNamedMetadata("air.compile_options")) {
		auto check = [&](const MDString *s) {
			if (!s)
				return;
			if (s->getString() == "air.compile.denorms_disable")
				denormsDisable = true;
			else if (s->getString() == "air.compile.fast_math_enable")
				fastMathEnable = true;
		};
		for (const MDNode *n : opts->operands()) {
			for (const MDOperand &op : n->operands()) {
				check(dyn_cast<MDString>(op));
				if (auto *sub = dyn_cast<MDNode>(op))
					for (const MDOperand &sop : sub->operands())
						check(dyn_cast<MDString>(sop));
			}
		}
	}
	TargetOptions topt;
	if (fastMathEnable) {
		topt.AllowFPOpFusion = FPOpFusion::Fast;
		if (!pal)
			topt.NoTrappingFPMath = true;
	}
	// A kernel that uses LDS runs a workgroup's waves on one CU (WGP_MODE 0), as RADV runs it: LDS spread over a WGP's two CUs made a
	// tiled GEMM 1.4x slower (2026-12-21). (Compiled so too: the backend then knows the waves share one L0.)
	const std::string cuMode = !pal && (accessesLds(*entry) || entry->hasFnAttribute("rdna4-ray-stack")) ? ",+cumode" : "";
	// No registers' halves of their own ("real true16", LLVM 23's default here): with them it makes y << 16 | 1 of a 16-bit y into (y | 1) << 16 | 1
	// (test/translator-test.sh, "halves")
	const std::string features = "-real-true16" + cuMode;
	std::unique_ptr<TargetMachine> tm(target->createTargetMachine(triple, "gfx1201", features, topt, std::nullopt, std::nullopt,
	                                                              pal ? CodeGenOptLevel::Default : CodeGenOptLevel::Aggressive));
	if (!pal && denormsDisable)
		entry->addFnAttr("denormal-fp-math-f32", "preserve-sign,preserve-sign");
	if (!pal && fastMathEnable) {
		entry->addFnAttr("no-signed-zeros-fp-math", "true");
		entry->addFnAttr("approx-func-fp-math", "true");
		entry->addFnAttr("unsafe-fp-math", "true");
	}
	m.setTargetTriple(triple);
	m.setDataLayout(tm->createDataLayout());
	// (before linkRayQueries inlines it and erases the call: compile() keeps a ray-query kernel in waves of 32, its traversal's masks)
	const bool hasRayQuery = any_of(m, isRtlib);
	if (std::string why = linkRayQueries(m); !why.empty())
		return why;
	SmallVector<NamedMDNode *, 8> airMd;
	for (NamedMDNode &n : m.named_metadata())
		if (n.getName().starts_with("air."))
			airMd.push_back(&n);
	for (NamedMDNode *n : airMd)
		m.eraseNamedMetadata(n);
	if (verifyModule(m, &errs()))
		return "the retargeted module does not verify";
	if (guardTable != ~0u && !getenv("RDNA4_AIR2AMDGPU_NOGUARD")) {
		const unsigned n = entry->getInstructionCount();
		if (getenv("RDNA4_AIR2AMDGPU_GUARDLOG"))
			errs() << "guard: " << n << " IR instructions, cap " << guardMaxInstrs << (n <= guardMaxInstrs ? ": guarded\n" : ": left alone\n");
		if (n <= guardMaxInstrs) {
			guardNullLoads(*entry, guardTable);
			if (guarded)
				*guarded = true;
		}
	}

	// Only the new kernel stays visible: the module's other AIR kernels and functions go unless it uses them.
	for (Function &f : m)
		if (&f != entry && !f.isDeclaration())
			f.setLinkage(GlobalValue::InternalLinkage);

	// A local struct reached only through GEPs of a constant field, as an alloca for each field: one field indexed at run time keeps SROA
	// off the whole struct (Cubase's dashed lines: a copy of {float4, ..., float[12], float, [12 x i8] padding}, its float[12] indexed),
	// and the field alone AMDGPU keeps in registers.
	SmallVector<AllocaInst *, 8> structs;   // (collected first: a split erases the instruction after the alloca too)
	for (Function &f : m)
		for (Instruction &i : instructions(f))
			if (auto *a = dyn_cast<AllocaInst>(&i); a && a->isStaticAlloca() && a->getAllocatedType()->isStructTy())
				structs.push_back(a);
	const DataLayout &dl = m.getDataLayout();
	for (AllocaInst *a : structs) {
		auto *st = cast<StructType>(a->getAllocatedType());
		if (st->isPacked() || a->use_empty())
			continue;
		// (reached through the flat cast legalize gave it, or directly)
		auto *flat = a->hasOneUse() ? dyn_cast<AddrSpaceCastInst>(*a->user_begin()) : nullptr;
		Value *base = flat ? static_cast<Value *>(flat) : a;
		const uint64_t first = st->getNumElements() ? dl.getTypeStoreSize(st->getElementType(0)) : 0;
		auto fieldAccess = [&](User *u) {
			// a load or store through the struct's own pointer: its first field (whose GEP folds away)
			if (auto *l = dyn_cast<LoadInst>(u))
				return l->isSimple() && dl.getTypeStoreSize(l->getType()) <= first;
			if (auto *w = dyn_cast<StoreInst>(u))
				return w->isSimple() && w->getPointerOperand() == base && dl.getTypeStoreSize(w->getValueOperand()->getType()) <= first;
			auto *g = dyn_cast<GetElementPtrInst>(u);
			return g && g->getPointerOperand() == base && g->getSourceElementType() == st && g->getNumIndices() >= 2 &&
			       match(g->getOperand(1), m_Zero()) && isa<ConstantInt>(g->getOperand(2));
		};
		if (base->use_empty() || !all_of(base->users(), fieldAccess))
			continue;
		IRBuilder<> fb(a);
		SmallVector<Value *, 16> fields;   // each field's alloca, as base's pointer type
		for (Type *t : st->elements()) {
			Value *field = fb.CreateAlloca(t, a->getAddressSpace());
			fields.push_back(flat ? fb.CreateAddrSpaceCast(field, flat->getType()) : field);
		}
		for (User *u : make_early_inc_range(base->users())) {
			auto *g = dyn_cast<GetElementPtrInst>(u);
			if (!g) {   // a load or store of the first field
				cast<Instruction>(u)->replaceUsesOfWith(base, fields[0]);
				continue;
			}
			const uint64_t n = cast<ConstantInt>(g->getOperand(2))->getZExtValue();
			Value *to = fields[n];
			if (g->getNumIndices() > 2) {
				SmallVector<Value *, 4> rest = {ConstantInt::get(g->getOperand(1)->getType(), 0)};
				rest.append(g->idx_begin() + 2, g->idx_end());
				IRBuilder<> gb(g);
				to = gb.CreateGEP(st->getElementType(n), fields[n], rest, "", g->isInBounds());
			}
			g->replaceAllUsesWith(to);
			g->eraseFromParent();
		}
		if (flat)
			flat->eraseFromParent();
		a->eraseFromParent();
	}

	// A local struct of 32-bit fields and arrays of them (Quake II's shadow lights: {float key[4]; uint idx[4]}) as an array of i32s:
	// AMDGPU's promotion takes arrays only, and a struct written at an index known only at run time stays in scratch otherwise. The
	// accesses are byte offsets on an opaque pointer, so only the alloca's type changes.
	std::function<bool(Type *)> words = [&](Type *t) {
		if (t->isFloatTy() || t->isIntegerTy(32))
			return true;
		if (auto *a = dyn_cast<ArrayType>(t))
			return words(a->getElementType());
		auto *s = dyn_cast<StructType>(t);
		return s && !s->isPacked() && all_of(s->elements(), words);
	};
	for (Function &f : m)
		for (Instruction &i : make_early_inc_range(instructions(f)))
			if (auto *a = dyn_cast<AllocaInst>(&i); a && a->getAllocatedType()->isStructTy() && a->isStaticAlloca() &&
			                                        words(a->getAllocatedType()))
				a->setAllocatedType(ArrayType::get(Type::getInt32Ty(m.getContext()), m.getDataLayout().getTypeAllocSize(a->getAllocatedType()) / 4));

	// Optimise (inlines the AIR function), then refuse what AMDGPU cannot take as AIR leaves it.
	LoopAnalysisManager lam;
	FunctionAnalysisManager fam;
	CGSCCAnalysisManager cam;
	ModuleAnalysisManager mam;
	keepInfinities(m);   // (what the translation made has the calls' flags)
	PassBuilder pb(tm.get());
	pb.registerModuleAnalyses(mam);
	pb.registerCGSCCAnalyses(cam);
	pb.registerFunctionAnalyses(fam);
	pb.registerLoopAnalyses(lam);
	pb.crossRegisterProxies(lam, fam, cam, mam);
	if (!pal)
		unrollArrayLoops(m, fam);
	pb.buildPerModuleDefaultPipeline(pal ? OptimizationLevel::O2 : OptimizationLevel::O3).run(m, mam);

	// A local array read at an index known only at run time (a shader's table of colours) stays an alloca, reached through flat pointers
	// (legalize's casts) that keep AMDGPU from promoting it into registers: for a shader, the pointers are made private again and the
	// backend promotes it. One whose array still needs scratch (which draws do not have) is refused after code generation by its stages'
	// .scratch_memory_size (*localArrays). Only shaders with such an array: run on all of them, the passes gave one of WindowServer's 16
	// bytes of scratch, and the size is set without any scratch used in 29 of WindowServer's that run (2026-11-17).
	const bool allocas = any_of(instructions(*entry), [](const Instruction &i) { return isa<AllocaInst>(i); });

	if (localArrays)
		*localArrays = allocas;
	if (allocas) {
		FunctionPassManager infer, split;
		infer.addPass(InferAddressSpacesPass(0));
		infer.run(*entry, fam);
		constantIndices(*entry);
		split.addPass(SROAPass(SROAOptions::ModifyCFG));
		split.addPass(InstCombinePass());
		split.run(*entry, fam);
	}
	if (gMatrixUnits && !matrixUnits(*entry, fam))
		return kNotForUnits;
	if (!pal) {
		relaxLocalBarriers(*entry);
		static const char *const rowsEnv = getenv("RDNA4_AIR2AMDGPU_ROWSHARE");
		if (!rowsEnv || atoi(rowsEnv))
			ldsRowShare(*entry, fam);
	}
	if (entry->getCallingConv() == CallingConv::AMDGPU_PS)
		noHelperWrites(*entry);
	remaindersOf16(*entry);
	if (!errors->first.empty())
		return "LLVM cannot compile it: " + errors->first;
	// A call of something that has no code: built, it would jump to address 0 and hang the ring. Apple's own backend intrinsics too
	// (llvm.agx2.f32matmad4x4 in MPS's Winograd convolutions): isIntrinsic() goes by the "llvm." of the name alone.
	for (Function &f : m)
		for (Instruction &i : instructions(f))
			if (auto *c = dyn_cast<CallBase>(&i))
				if (auto *callee = dyn_cast<Function>(c->getCalledOperand()->stripPointerCasts()); callee && callee->isDeclaration() && callee->getIntrinsicID() == Intrinsic::not_intrinsic)
					return callee->getName().str() + " is not supported yet";
	if (getenv("RDNA4_AIR2AMDGPU_IR"))   // the module as it goes to the code generator (llc takes it)
		entry->getParent()->print(errs(), nullptr);

	// Waves of 64 where a kernel is plain per-thread work (waveOf32), and only if it fits: no scratch, 32 VGPRs or fewer as waves of 32.
	// Compiled again from a clone (the code generator takes the module), and kept when the wave-of-64 build fits too (16 waves of 64 a
	// SIMD, 48 VGPRs each: twice the lanes a SIMD holds in waves of 32). RDNA4_AIR2AMDGPU_WAVE64=0: never.
	// (64 VGPRs as waves of 32 and 72 as waves of 64 admitted more kernels, and scored 216,372 against 219,633: 2D kernels lose more
	// to strips of 64 than the occupancy gains, 2026-12-12.)
	// (a ray query's traversal is waves of 32 too: hasRayQuery, captured before linkRayQueries inlines and erases it.)
	static const char *const w64Env = getenv("RDNA4_AIR2AMDGPU_WAVE64");
	const bool only64 = !pal && wavesOf64(entry->getName());
	const bool wave32 = !only64 && (pal || !allowWave64 || hasRayQuery || waveOf32(*entry) || (w64Env && w64Env[0] && !atoi(w64Env)));
	std::unique_ptr<Module> m64 = wave32 ? nullptr : CloneModule(m);
	if (entry->getCallingConv() == CallingConv::AMDGPU_PS)
		for (const Instruction &i : instructions(*entry)) {
			const auto *k = dyn_cast<IntrinsicInst>(&i);
			const StringRef name = k ? k->getCalledFunction()->getName() : "";
			if (k && (k->getIntrinsicID() == Intrinsic::amdgcn_kill || k->getIntrinsicID() == Intrinsic::amdgcn_wqm_demote))
				entry->addFnAttr("rdna4-kills");
			const auto *store = dyn_cast<StoreInst>(&i);
			if ((store && store->getPointerAddressSpace() != 5) || i.isAtomic() || name.contains("image.store") || name.contains("image.atomic") ||
			    name.contains("buffer.store") || name.contains("buffer.atomic"))
				entry->addFnAttr("rdna4-writes");
		}
	if (entry->hasFnAttribute("rdna4-kills") || entry->hasFnAttribute("rdna4-writes"))
		loopsEndWithoutLanes(*entry, fam);
	// (here, not at namespace scope: LLVM's list of these callbacks is a global of its own, which may be constructed later)
	static const RegisterTargetPassConfigCallback execFirst([](TargetMachine &, PassManagerBase &, TargetPassConfig *config) {
		config->insertPass(&FinalizeISelID, new ExecBeforeScc);
	});
	// A fragment shader for the native driver, its pixels in waves of 64 as Mesa's: into a tiled target waves of 32 filled 205 Gpixel/s, these
	// 411 (2026-12-24). With scratch in waves of 32 again: the ring's slot is a wave of 32's.
	static const char *const psEnv = getenv("RDNA4_AIR2AMDGPU_PSWAVE64");
	if (entry->getCallingConv() == CallingConv::AMDGPU_PS && getenv("RDNA4_DRAW_SCRATCH") && !(psEnv && psEnv[0] == '0') && !hasRayQuery &&
	    !waveOf32(*entry)) {
		std::unique_ptr<TargetMachine> tm64(target->createTargetMachine(triple, "gfx1201", "+wavefrontsize64," + features, topt, std::nullopt, std::nullopt,
		                                                              CodeGenOptLevel::Default));
		std::unique_ptr<Module> wide = CloneModule(m);
		legacy::PassManager cg;
		raw_svector_ostream out(object);
		if (tm64 && !tm64->addPassesToEmitFile(cg, out, nullptr, CodeGenFileType::ObjectFile)) {
			cg.run(*wide);
			if (errors->first.empty() && !shaderScratch(object))
				return "";
		}
		object.clear();
		errors->first.clear();
	}
	// A kernel for groups of up to 1024 threads has 96 VGPRs with LDS (192 without), so that all of a group's waves fit a CU at once. One that
	// spills with those is compiled again for groups of up to RDNA4_AIR2AMDGPU_GROUPS (512: twice the VGPRs), and that kept if it spills less:
	// MLX's f32 products of a matrix that is not transposed, 5.5 -> 15 TFLOP/s (2026-12-26). Only for a driver that says so, as it then has
	// to keep larger groups from this code (RDNA4MTLDevice.mm's -forLargeGroups).
	const char *const smaller = getenv("RDNA4_AIR2AMDGPU_GROUPS");
	std::unique_ptr<Module> again = !pal && smaller && atoi(smaller) > 0 && atoi(smaller) < 1024 &&
	                                        entry->getFnAttribute("amdgpu-flat-work-group-size").getValueAsString() == "1,1024" ? CloneModule(m) : nullptr;
	const auto emit = [&](Module &from, SmallVectorImpl<char> &to) {
		raw_svector_ostream objectOut(to);
		legacy::PassManager cg;
		if (tm->addPassesToEmitFile(cg, objectOut, nullptr, CodeGenFileType::ObjectFile))
			return false;
		cg.run(from);
		return true;
	};
	if (!emit(m, object))
		return "this LLVM cannot emit an AMDGPU object";
	if (!errors->first.empty())
		return "LLVM cannot compile it: " + errors->first;
	if (again) {
		std::string desc;
		uint32_t scratch = 0, fewer = 0, rsrc1 = 0, props = 0;
		if (kernelDesc(*entry, object, scratch, rsrc1, props, desc) && scratch) {
			SmallVector<char, 0> roomy;
			again->getFunction(entry->getName())->addFnAttr("amdgpu-flat-work-group-size", (Twine("1,") + smaller).str());
			if (emit(*again, roomy) && errors->first.empty() && kernelDesc(*entry, roomy, fewer, rsrc1, props, desc) && fewer < scratch)
				object = std::move(roomy);
			errors->first.clear();
		}
	}
	// A kernel that needs scratch (a local array not kept in registers, or spills): refused unless the driver says the kext runs them
	// (RDNA4_ALLOW_SCRATCH, from the kext's RDNA4_FLAG_SCRATCH). A kext without the flag sizes scratch as WAVES waves in all, but the
	// register counts them per shader engine: the kernel wrote past the buffer (a VM failure), the dispatches after it timed out and
	// the compute queues stayed dead until a restart (2026-12-05, a 64-float array indexed at run time). By its descriptor's
	// private_segment_fixed_size (<kernel>.kd + 4). With the flag, more than the kext gives a lane is refused here, where the app is told why:
	// its kernelFits only answers that the kernel is unsupported.
	if (!pal) {   // (all kernels: a spill takes scratch too, with no local array in sight)
		auto obj = object::ObjectFile::createObjectFile(MemoryBufferRef(StringRef(object.data(), object.size()), "kernel"));
		if (!obj) {
			consumeError(obj.takeError());
			return "the kernel object cannot be read";
		}
		for (const object::SymbolRef &sym : (*obj)->symbols()) {
			auto name = sym.getName();
			auto sec = sym.getSection();
			if (!name || *name != (entry->getName() + ".kd").str() || !sec || *sec == (*obj)->section_end()) {
				if (!name) consumeError(name.takeError());
				if (!sec) consumeError(sec.takeError());
				continue;
			}
			auto bytes = (*sec)->getContents();
			auto at = sym.getValue();
			uint32_t scratch = 0;
			if (!bytes || !at || *at + 8 > bytes->size()) {
				if (!bytes) consumeError(bytes.takeError());
				if (!at) consumeError(at.takeError());
				return "the kernel's descriptor cannot be read";
			}
			memcpy(&scratch, bytes->data() + *at + 4, 4);
			if (scratch && !getenv("RDNA4_ALLOW_SCRATCH"))
				return "the kernel needs " + std::to_string(scratch) + " bytes of scratch memory (a local array not kept in registers)";
			if (scratch > 16384)   // kMaxPrivatePerLane (src/kext/amdgpu/gfxregs.hpp)
				return "the kernel needs " + std::to_string(scratch) + " bytes of scratch memory a lane, and a lane gets 16384 at most";
		}
	}
	// The same kernel as waves of 64, kept only when it fits as well: no scratch (its ring is sized in waves of 32: twice as much a wave) and
	// 48 VGPRs or fewer (16 waves of 64 a SIMD of 768).
	if (m64) {
		std::string desc;
		uint32_t scratch = 0, rsrc1 = 0, props = 0;
		if (only64 || (kernelDesc(*entry, object, scratch, rsrc1, props, desc) && !scratch && (rsrc1 & 0x3fu) <= 3u)) {
			std::unique_ptr<TargetMachine> tm64(target->createTargetMachine(triple, "gfx1201", "+wavefrontsize64," + features, topt, std::nullopt, std::nullopt,
			                                                              CodeGenOptLevel::Aggressive));
			SmallVector<char, 0> object64;
			bool emitted = false;
			if (tm64) {
				raw_svector_ostream out64(object64);
				legacy::PassManager cg64;
				if (!tm64->addPassesToEmitFile(cg64, out64, nullptr, CodeGenFileType::ObjectFile)) {
					cg64.run(*m64);
					emitted = errors->first.empty();
				}
			}
			uint32_t scratch64 = 0, rsrc1_64 = 0, props64 = 0;
			if (emitted && kernelDesc(*entry, object64, scratch64, rsrc1_64, props64, desc) && !scratch64 && !(props64 & 1u << 10) &&
			    (only64 || (rsrc1_64 & 0x3fu) <= 11u))
				object = std::move(object64);
			else if (only64)
				return "it counts on SIMD groups of 64, and does not fit waves of 64";
		}
	}
	return "";
}

static bool gLldSpent;   // lld said it cannot be run again in this process: --serve exits after its reply (launchd starts a new one)

struct Kernel {
	std::string hsaco;   // the linked code object
	unsigned buffers;
	uint32_t written;
	uint32_t texturesWritten;   // bit i: texture index i is written (or read and written)
};

// OpenGL's `discard` ends its pixel: `if (c) { discard_fragment(); unreachable }`. The pixel goes on along the other branch instead, as after
// Metal's discard: the rest of its quad takes derivatives there, which need this pixel's values. (Not in a loop, which its discard may be the
// only way out of.)
static void goOnAfterDiscard(BasicBlock &bb) {
	for (BasicBlock *from : SmallVector<BasicBlock *, 4>(predecessors(&bb))) {
		auto *branch = dyn_cast<CondBrInst>(from->getTerminator());
		if (!branch || branch->getSuccessor(0) == branch->getSuccessor(1))
			continue;
		const unsigned side = branch->getSuccessor(1) == &bb;
		BasicBlock *on = branch->getSuccessor(!side);
		if (isPotentiallyReachable(on, from))
			continue;
		ValueToValueMapTy map;
		BasicBlock *own = CloneBasicBlock(&bb, map, ".discard", bb.getParent());
		for (PHINode &phi : make_early_inc_range(bb.phis())) {
			map[&phi] = phi.getIncomingValueForBlock(from);
			cast<PHINode>(own->front()).eraseFromParent();
		}
		for (Instruction &i : *own)
			RemapInstruction(&i, map, RF_NoModuleLevelChanges | RF_IgnoreMissingLocals);
		own->getTerminator()->eraseFromParent();
		UncondBrInst::Create(on, own);
		for (PHINode &phi : on->phis())
			phi.addIncoming(phi.getIncomingValueForBlock(from), own);
		bb.removePredecessor(from);
		branch->setSuccessor(side, own);
	}
}

// A discard's path made to return, before the shader is inlined into its entry, so that the entry's one `done` export comes after every
// discard. Left `unreachable`, the export sat on the other branch: a wave whose lanes all died on this path had exported `done` already,
// and the discard's early exit exported `done` again, an illegal instruction that stops the wave for good and hung the gfx ring (OpenMW's
// alpha-tested draws, 2026-11-23).
static void returnAfterDiscards(Module &m) {
	gDiscards = any_of(m, [](Function &f) { return f.getName().starts_with("air.") && f.getName().ends_with("discard_fragment") && !f.use_empty(); });
	for (Function &f : m)
		for (BasicBlock &bb : f) {
			auto *end = dyn_cast<UnreachableInst>(bb.getTerminator());
			const bool discards = end && any_of(bb, [](Instruction &i) {
				auto *c = dyn_cast<CallInst>(&i);
				Function *callee = c ? c->getCalledFunction() : nullptr;
				return callee && callee->getName().starts_with("air.") && callee->getName().ends_with("discard_fragment");
			});
			if (!discards)
				continue;
			goOnAfterDiscard(bb);
			Type *type = f.getReturnType();
			ReturnInst::Create(m.getContext(), type->isVoidTy() ? nullptr : PoisonValue::get(type), end->getIterator());
			end->eraseFromParent();
		}
}

// Whether a fragment argument the shader may write is in a [[raster_order_group(n)]], itself or as a member of an argument buffer. (Not
// [[color(0)]]: what an earlier fragment of the same draw put there is still in the colour block when the image load reads the target.)
static bool rasterOrdered(const MDNode *argument) {
	SmallPtrSet<const MDNode *, 8> seen;
	SmallVector<const MDNode *, 8> work{argument};
	while (!work.empty()) {
		const MDNode *a = work.pop_back_val();
		if (!seen.insert(a).second)
			continue;
		bool group = false, writes = false;
		for (const MDOperand &op : a->operands()) {
			if (const auto *inner = dyn_cast_or_null<MDNode>(op.get()))
				work.push_back(inner);
			const auto *s = dyn_cast_or_null<MDString>(op.get());
			group |= s && s->getString() == "air.raster_order_group";
			writes |= s && (s->getString() == "air.read_write" || s->getString() == "air.write");
		}
		if (group && writes)
			return true;
	}
	return false;
}

// The bytes of scratch a lane of a shader object's hardware stages reserves (PAL metadata); 0 for none, or an object that cannot be read.
static uint64_t shaderScratch(ArrayRef<char> object) {
	uint64_t scratch = 0;
	auto obj = object::ObjectFile::createObjectFile(MemoryBufferRef(StringRef(object.data(), object.size()), "shader"));
	if (!obj) {
		consumeError(obj.takeError());
		return 0;
	}
	auto *elf = dyn_cast<object::ELF64LEObjectFile>(obj->get());
	if (!elf)
		return 0;
	const auto &ef = elf->getELFFile();
	auto shdrs = ef.sections();
	if (!shdrs) {
		consumeError(shdrs.takeError());
		return 0;
	}
	for (const auto &sh : *shdrs) {
		if (sh.sh_type != ELF::SHT_NOTE)
			continue;
		Error err = Error::success();
		for (const auto &note : ef.notes(sh, err)) {
			msgpack::Document doc;
			if (note.getName() != "AMDGPU" || note.getType() != ELF::NT_AMDGPU_METADATA || !doc.readFromBlob(toStringRef(note.getDesc(4)), false))
				continue;
			msgpack::DocNode &pipes = doc.getRoot().getMap(true)["amdpal.pipelines"];
			if (!pipes.isArray() || pipes.getArray().size() < 1)
				continue;
			for (auto &stage : pipes.getArray()[0].getMap(true)[".hardware_stages"].getMap(true))
				if (stage.second.isMap())
					if (auto &size = stage.second.getMap(true)[".scratch_memory_size"]; size.getKind() == msgpack::Type::UInt)
						scratch = std::max<uint64_t>(scratch, size.getUInt());
		}
		consumeError(std::move(err));
	}
	return scratch;
}

// A vertex function's name + this: the same function, which writes each primitive's number for a fragment function's [[primitive_id]] too;
// and the name of a mesh function's own among the values between the stages.
static const char kPrimitiveId[] = ":primitive-id";
// The layer and the viewport that a vertex function picks, among those values as well, for a fragment function that asks where it is drawn
static const char *const kPlace[2] = {":layer", ":viewport"};

// An interpolant<T, P> argument, a pointer in AIR, as kPulledWords floats by value: the four parameters as they come from the hardware, i and j
// at the centre and at the centroid, and at the centre i / w, j / w and 1 / w, which are linear over the screen: a place's from the centre's and
// their derivatives, as Mesa's interpolateAtOffset. The function is made anew with such arguments and its calls on them computed from those.
static const unsigned kPulledWords = 11;
static std::string lowerInterpolants(Module &m, Function *&air, ArrayRef<unsigned> pulled) {
	if (pulled.empty())
		return "";
	Type *words = ArrayType::get(Type::getFloatTy(m.getContext()), kPulledWords);
	SmallVector<Type *, 8> types;
	for (Argument &a : air->args())
		types.push_back(is_contained(pulled, a.getArgNo()) ? words : a.getType());
	Function *made = Function::Create(FunctionType::get(air->getReturnType(), types, false), air->getLinkage(), "", &m);
	made->takeName(air);
	made->splice(made->begin(), air);
	for (Argument &a : air->args())
		if (!is_contained(pulled, a.getArgNo()))
			a.replaceAllUsesWith(made->getArg(a.getArgNo()));
	for (unsigned k : pulled)
		for (User *u : make_early_inc_range(air->getArg(k)->users())) {
			auto *c = dyn_cast<CallInst>(u);
			const StringRef name = c && c->getCalledFunction() ? c->getCalledFunction()->getName() : "";
			auto *vt = c ? dyn_cast<FixedVectorType>(c->getType()) : nullptr;
			Type *f32 = Type::getFloatTy(m.getContext()), *e = c ? c->getType()->getScalarType() : nullptr;
			if (!name.starts_with("air.interpolate_") || (e != f32 && !e->isHalfTy()) || (vt && vt->getNumElements() > 4))
				return "an interpolant used other than by its interpolate_at functions, or not of floats or halves, is not supported yet";
			const StringRef where = name.drop_front(strlen("air.interpolate_"));
			IRBuilder<> b(c);
			auto word = [&](unsigned at) { return b.CreateExtractValue(made->getArg(k), at); };
			Value *i, *j;
			if (where.starts_with("center") || where.starts_with("centroid")) {
				const unsigned at = where.starts_with("center") ? 4 : 6;
				i = word(at), j = word(at + 1);
			} else if (where.starts_with("offset") || where.starts_with("sample")) {   // from the pixel's corner
				Type *v2 = FixedVectorType::get(f32, 2), *i32 = b.getInt32Ty();
				Value *to = c->getArgOperand(1), *at[3];
				if (where.starts_with("sample"))
					to = b.CreateCall(m.getOrInsertFunction("air.get_sample_position.v2f32", FunctionType::get(v2, {i32, i32}, false)),
					                  {b.CreateZExtOrTrunc(to, i32), b.getInt32(0)});
				to = b.CreateFSub(b.CreateFPCast(to, v2), ConstantFP::get(v2, 0.5));
				for (unsigned n = 0; n < 3; n++) {
					Value *here = at[n] = word(8 + n);
					for (unsigned axis = 0; axis < 2; axis++) {
						FunctionCallee slope = m.getOrInsertFunction(axis ? "air.dfdy.f32" : "air.dfdx.f32", FunctionType::get(f32, {f32}, false));
						at[n] = b.CreateFAdd(at[n], b.CreateFMul(b.CreateCall(slope, {here}), b.CreateExtractElement(to, axis)));
					}
				}
				i = b.CreateFDiv(at[0], at[2]), j = b.CreateFDiv(at[1], at[2]);
			} else {
				return name.str() + " is not supported yet";
			}
			Value *r = PoisonValue::get(c->getType());
			for (unsigned n = 0; n < (vt ? vt->getNumElements() : 1); n++) {
				Value *p = word(n);
				Value *x = b.CreateIntrinsic(Intrinsic::amdgcn_interp_inreg_p2, {}, {p, j, b.CreateIntrinsic(Intrinsic::amdgcn_interp_inreg_p10, {}, {p, i, p})});
				x = b.CreateFPCast(b.CreateIntrinsic(Intrinsic::amdgcn_wqm, {f32}, {x}), e);
				r = vt ? b.CreateInsertElement(r, x, n) : x;
			}
			c->replaceAllUsesWith(r);
			c->eraseFromParent();
		}
	air = made;
	return "";
}

// The attribute at `start` as the argument's type t: `count` components (0: none, then nothing is taken from there, but it is read) of `kind`
// (RDNA4_MTLC_TABLE_ATTRIBUTES), `last` the last one's number. Each component is read from the dword holding it; those past the format's are
// (0, 0, 0, 1). skew: how far into start's dword the attribute begins, for components below 32 bits (nullptr: at its start).
static Value *convertAttribute(IRBuilder<> &b, Value *start, Value *skew, Value *kind, Value *count, Value *last, Value *bgra, Type *t) {
	LLVMContext &ctx = b.getContext();
	Type *i32 = b.getInt32Ty(), *f32 = b.getFloatTy();
	// log2 of a component's bytes by kind, two bits each: float 2, half 1, the 8-bit ones 0, the 16-bit ones 1, the 32-bit integers 2
	Value *shift = b.CreateAnd(b.CreateLShr(b.getInt32(0xa55006), b.CreateShl(kind, 1)), 3);
	Value *fv[4], *iv[4];
	for (unsigned c = 0; c < 4; c++) {
		Value *cc = b.CreateSelect(b.CreateICmpULT(b.getInt32(c), count), b.getInt32(c), last);
		Value *byte = b.CreateShl(cc, shift);
		if (skew)
			byte = b.CreateAdd(byte, skew);
		Value *ptr = b.CreateIntToPtr(b.CreateAdd(start, b.CreateZExt(b.CreateAnd(byte, ~3u), b.getInt64Ty())), PointerType::get(ctx, 1));
		Value *bits = b.CreateLShr(b.CreateAlignedLoad(i32, ptr, Align(4)), b.CreateShl(b.CreateAnd(byte, 3), 3));
		Value *u8 = b.CreateAnd(bits, 255), *u16 = b.CreateAnd(bits, 0xffff);
		Value *s8 = b.CreateAShr(b.CreateShl(bits, 24), 24), *s16 = b.CreateAShr(b.CreateShl(bits, 16), 16);
		auto fk = [&](unsigned k) { return b.CreateICmpEQ(kind, b.getInt32(k)); };
		Value *half = b.CreateFPExt(b.CreateBitCast(b.CreateTrunc(bits, b.getInt16Ty()), b.getHalfTy()), f32);
		Value *minusOne = ConstantFP::get(f32, -1.0);
		Value *f = b.CreateBitCast(bits, f32);
		f = b.CreateSelect(fk(1), half, f);
		f = b.CreateSelect(fk(2), b.CreateFMul(b.CreateUIToFP(u8, f32), ConstantFP::get(f32, 1.0 / 255)), f);
		f = b.CreateSelect(fk(3), b.CreateMaxNum(b.CreateFMul(b.CreateSIToFP(s8, f32), ConstantFP::get(f32, 1.0 / 127)), minusOne), f);
		f = b.CreateSelect(fk(4), b.CreateUIToFP(u8, f32), f);
		f = b.CreateSelect(fk(5), b.CreateSIToFP(s8, f32), f);
		f = b.CreateSelect(fk(6), b.CreateFMul(b.CreateUIToFP(u16, f32), ConstantFP::get(f32, 1.0 / 65535)), f);
		f = b.CreateSelect(fk(7), b.CreateMaxNum(b.CreateFMul(b.CreateSIToFP(s16, f32), ConstantFP::get(f32, 1.0 / 32767)), minusOne), f);
		f = b.CreateSelect(fk(8), b.CreateUIToFP(u16, f32), f);
		f = b.CreateSelect(fk(9), b.CreateSIToFP(s16, f32), f);
		f = b.CreateSelect(fk(10), b.CreateSIToFP(bits, f32), f);
		f = b.CreateSelect(fk(11), b.CreateUIToFP(bits, f32), f);
		Value *n = b.CreateFPToSI(f, i32);   // an integer input of a float format (not Metal's), then the integer formats as they are
		n = b.CreateSelect(b.CreateOr(fk(4), fk(8)), b.CreateSelect(fk(4), u8, u16), n);
		n = b.CreateSelect(b.CreateOr(fk(5), fk(9)), b.CreateSelect(fk(5), s8, s16), n);
		n = b.CreateSelect(b.CreateOr(fk(10), fk(11)), bits, n);
		Value *present = b.CreateICmpULT(b.getInt32(c), count);
		fv[c] = b.CreateSelect(present, f, ConstantFP::get(f32, c == 3 ? 1.0 : 0.0));
		iv[c] = b.CreateSelect(present, n, b.getInt32(c == 3 ? 1 : 0));
	}
	for (Value **v : {fv, iv}) {   // BGRA formats: the first and third components swapped
		Value *x = v[0];
		v[0] = b.CreateSelect(bgra, v[2], v[0]);
		v[2] = b.CreateSelect(bgra, x, v[2]);
	}
	auto *vt = dyn_cast<FixedVectorType>(t);
	Type *e = vt ? vt->getElementType() : t;
	if (!e->isIntegerTy()) {   // a format whose components share a dword (none are integers): the same for a whole draw, so a branch
		Function *f = b.GetInsertBlock()->getParent();
		BasicBlock *from = b.GetInsertBlock(), *packed = BasicBlock::Create(ctx, "", f), *next = BasicBlock::Create(ctx, "", f);
		b.CreateCondBr(b.CreateAnd(b.CreateICmpUGE(kind, b.getInt32(12)), b.CreateICmpNE(count, b.getInt32(0))), packed, next);
		b.SetInsertPoint(packed);
		Value *word = b.CreateAlignedLoad(i32, b.CreateIntToPtr(start, PointerType::get(ctx, 1)), Align(4));
		Value *isSigned = b.CreateICmpEQ(kind, b.getInt32(12)), *isTens = b.CreateICmpULE(kind, b.getInt32(13)), *isSmall = b.CreateICmpEQ(kind, b.getInt32(14));
		auto field = [&](unsigned at, unsigned bits) { return b.CreateAnd(b.CreateLShr(word, at), (1u << bits) - 1); };
		Value *scale = b.CreateLdexp(ConstantFP::get(f32, 1.0), b.CreateSub(field(27, 5), b.getInt32(24)));   // (RGB9E5's: 15 the bias, 9 the mantissa's bits)
		Value *pv[4];
		for (unsigned c = 0; c < 4; c++) {
			const unsigned bits = c == 3 ? 2 : 10, most = (1u << bits) - 1, half = most >> 1;
			Value *u = field(10 * c, bits), *s = b.CreateAShr(b.CreateShl(u, 32 - bits), 32 - bits);
			Value *tens = b.CreateSelect(isSigned, b.CreateMaxNum(b.CreateFMul(b.CreateSIToFP(s, f32), ConstantFP::get(f32, 1.0 / half)), ConstantFP::get(f32, -1.0)),
			                             b.CreateFMul(b.CreateUIToFP(u, f32), ConstantFP::get(f32, 1.0 / most)));
			Value *other = ConstantFP::get(f32, 1.0);
			if (c < 3) {   // 11, 11 and 10 bits: a half's without its sign and its last 4 or 5 bits; or 9 bits times the shared scale
				Value *small = b.CreateShl(field(11 * c, c == 2 ? 10 : 11), c == 2 ? 5 : 4);
				small = b.CreateFPExt(b.CreateBitCast(b.CreateTrunc(small, b.getInt16Ty()), b.getHalfTy()), f32);
				other = b.CreateSelect(isSmall, small, b.CreateFMul(b.CreateUIToFP(field(9 * c, 9), f32), scale));
			}
			pv[c] = b.CreateSelect(isTens, tens, other);
		}
		b.CreateBr(next);
		b.SetInsertPoint(next);
		for (unsigned c = 0; c < 4; c++) {
			PHINode *p = b.CreatePHI(f32, 2);
			p->addIncoming(fv[c], from), p->addIncoming(pv[c], packed);
			fv[c] = p;
		}
	}
	Value *r = vt ? PoisonValue::get(t) : nullptr;
	for (unsigned k = 0; k < (vt ? vt->getNumElements() : 1) && k < 4; k++) {
		Value *x = e->isIntegerTy() ? b.CreateTrunc(iv[k], e) : e->isHalfTy() ? b.CreateFPTrunc(fv[k], e) : fv[k];
		r = vt ? b.CreateInsertElement(r, x, k) : x;
	}
	return r;
}

// What a kernel's [[stage_in]] is read by, after its other kernargs (this file's head): the region, the index buffer, a record an attribute.
struct StageIn {
	Value *origin[3], *size[3], *indices, *wide, *indexCount;
	struct Attribute { Value *address, *stride, *elements, *info, *rate; };
	SmallVector<Attribute, 31> attributes;
};

// Attribute `a` of the thread at `pos`, as Metal's own vertex fetch for kernels makes it: the grid position in X or Y over the step rate,
// clamped to the region's size (0: not), through the index buffer if the step function says so, then the region's origin added. Past the end
// of a buffer: index 0, and the components a missing attribute has. `mapped`: an address that can always be read.
static Value *stageInAttribute(IRBuilder<> &b, const StageIn &in, unsigned a, Value *const pos[3], Value *mapped, Type *t) {
	LLVMContext &ctx = b.getContext();
	Function *f = b.GetInsertBlock()->getParent();
	Type *i32 = b.getInt32Ty(), *i64 = b.getInt64Ty();
	const StageIn::Attribute &r = in.attributes[a];
	Value *zero = b.getInt32(0), *one = b.getInt32(1);
	// `make` where `when` (the same for a whole dispatch, so a branch: most have no step rate and no indices), else `other`
	auto only = [&](Value *when, Value *other, auto make) -> Value * {
		BasicBlock *from = b.GetInsertBlock(), *then = BasicBlock::Create(ctx, "", f), *next = BasicBlock::Create(ctx, "", f);
		b.CreateCondBr(when, then, next);
		b.SetInsertPoint(then);
		Value *made = make();
		BasicBlock *end = b.GetInsertBlock();
		b.CreateBr(next);
		b.SetInsertPoint(next);
		PHINode *p = b.CreatePHI(other->getType(), 2);
		p->addIncoming(other, from), p->addIncoming(made, end);
		return p;
	};
	Value *step = b.CreateAnd(b.CreateLShr(r.info, 16), 15);   // MTLStepFunction: 0 constant, 5 X, 6 Y, 7 X indexed, 8 Y indexed
	Value *alongY = b.CreateICmpEQ(b.CreateAnd(step, 1), zero);
	Value *p = b.CreateSelect(alongY, pos[1], pos[0]), *size = b.CreateSelect(alongY, in.size[1], in.size[0]);
	Value *origin = b.CreateSelect(alongY, in.origin[1], in.origin[0]);
	p = only(b.CreateICmpUGT(r.rate, one), p, [&] { return b.CreateUDiv(p, r.rate); });
	p = b.CreateBinaryIntrinsic(Intrinsic::umin, p, b.CreateSub(size, one));   // (size 0: no limit)
	p = only(b.CreateICmpUGE(step, b.getInt32(7)), p, [&]() -> Value * {
		Value *valid = b.CreateICmpULT(p, in.indexCount);
		Value *at = b.CreateAdd(in.indices, b.CreateShl(b.CreateZExt(p, i64), b.CreateZExt(b.CreateAdd(in.wide, one), i64)));
		at = b.CreateSelect(valid, at, mapped);
		Value *word = b.CreateAlignedLoad(i32, b.CreateIntToPtr(b.CreateAnd(at, ~3ull), PointerType::get(ctx, 1)), Align(4));
		Value *half = b.CreateAnd(b.CreateLShr(word, b.CreateShl(b.CreateAnd(b.CreateTrunc(at, i32), 2), 3)), 0xffff);
		return b.CreateSelect(valid, b.CreateSelect(b.CreateICmpNE(in.wide, zero), word, half), zero);
	});
	Value *element = b.CreateSelect(b.CreateICmpEQ(step, zero), zero, b.CreateAdd(p, origin));
	Value *kind = b.CreateAnd(b.CreateLShr(r.info, 8), 15), *count = b.CreateAnd(b.CreateLShr(r.info, 12), 7);
	// (none without a record or a buffer; ~0: any, a stride of 0)
	Value *valid = b.CreateOr(b.CreateICmpULT(element, r.elements), b.CreateICmpEQ(r.elements, b.getInt32(~0u)));
	Value *start = b.CreateAdd(r.address, b.CreateMul(b.CreateZExt(element, i64), b.CreateZExt(r.stride, i64)));
	start = b.CreateSelect(valid, start, mapped);
	// A component of 8 or 16 bits is taken from its aligned dword: an attribute at the very end of a buffer, 2 bytes into a dword, was else
	// read past it.
	Value *whole = b.CreateOr(b.CreateICmpEQ(kind, zero), b.CreateICmpUGE(kind, b.getInt32(10)));
	Value *skew = b.CreateSelect(whole, zero, b.CreateAnd(b.CreateTrunc(start, i32), 3));
	start = b.CreateSub(start, b.CreateZExt(skew, i64));
	count = b.CreateSelect(valid, count, zero);
	Value *last = b.CreateSelect(valid, b.CreateSub(count, one), zero);
	return convertAttribute(b, start, skew, kind, count, last, b.CreateICmpNE(b.CreateAnd(r.info, 1u << 15), zero), t);
}

// A vertex or fragment function as a gfx12 shader with the hardware ABI of the kext's hand-written triangle shaders, for the host's draws
// (src/kext/pvgpu/pvgpu.cpp), as an RGFX blob: {char[4] "RGFX", u32 stage (1 vertex, 2 fragment), u32 code bytes, u32 SPI_SHADER_PGM_RSRC1, u32 RSRC2,
// u32 SPI_PS_INPUT_ENA, u32 SPI_PS_INPUT_ADDR, u32 attributes (bits 0-15 the values between the stages; bit 16 its textures' levels read
// (RDNA4_MTLC_LEVEL_FIRST); bit 17 it writes a buffer/texture or reads colour attachment 0 (framebuffer fetch); bit 18 dual-source blending (the colour and [[color(0), index(1)]] to the dual-source targets); bit 19 the depth
// exported (MRTZ, 32_R); bits 20-27 the colour attachments
// written when several, chosen by the host, or a vertex function's number of clip distances (bits 20-23) and whether it reads an attribute past 15 (bit 24); bits 28-30 the one attachment other than 0 written; bit 31: a fragment shader without a colour)}, then the code
// (relocation-free, the entry at its start), then per attribute
// {u32 hash of its AIR name (FNV-1a), u32 flags: bit 0 flat, bit 1 the point's coordinate (no name), bit 2 the primitive's id}: the vertex function's outputs in ring-slot order, the fragment function's
// inputs in hardware-input order; the host matches them by name (SPI_PS_INPUT_CNTL_n). Then {"TXRD", u32 bit n: texture n is used}, and for a
// vertex shader whose position is a buffer's float4x4 times an attribute, {"POSM", u32 the attribute, u32 the buffer}; for a fragment shader
// that exports each attachment it writes to its own target (only when asked: RDNA4_AIR2AMDGPU_MRT), {"MRTS", u32 the exports' bits, 0..n-1};
// for a shader that uses scratch, {"SCRT", u32 its bytes a lane}; last, for a fragment shader with raster order
// groups, {"ROGS", u32 the dword of the code that is its s_wait_event}, which the host sets to wait (RDNA4_MTLC_WAIT_EVENT).
// Both stages get two user SGPRs, the address of the stage's table (the host's): 64-bit buffer addresses by Metal buffer index at +0, and in
// both stages the textures' T#s (8 dwords) at +64 + 32 n and the samplers' S#s (4 dwords) at +576 + 16 n (n 0-15).
//   vertex   amdgpu_gs, an NGG shader as src/kext/shaders/nggcol.s: s3 = merged_wave_info ([7:0] vertices, [15:8] primitives, [27:24] wave in
//            the subgroup), s5 = gs_attr_offset (s0-s7 are the merged stage's system SGPRs), s8-s9 the table, s10 the first vertex
//            (added to VertexID, as RADV's base vertex), s11 the base instance (added to InstanceID), v0 = the packed primitive, v3 = VertexID,
//            v4 = InstanceID (gfx12; the host sets ES_VGPR_COMP_CNT 1, as RADV); the position goes out as pos0, the primitive
//            as prim, the other outputs to the attribute ring, output n in slot n (buffer_store_b128 at index = thread in the subgroup,
//            offset 16 n, soffset = gs_attr_offset << 9, scope device; the ring's descriptor from the literals 0xc01a0001-3, which the
//            host patches, as nggcol.s and Mesa's ac_nir_store_parameters_to_attr_ring). So far: vertex_id, instance_id, buffers.
//   fragment amdgpu_ps exporting render target 0 as four floats (SPI_SHADER_COL_FORMAT 32_ABGR), or as four halves (FP16_ABGR) when the host
//            sets bit 0 of the literal RDNA4_MTLC_HALF_EXPORTS in the code (bit n: export n; untouched, all as floats), s0-s1 the table,
//            PrimMask in s2;
//            buffers, textures, samplers, the position, the point coordinate and inputs, input n from hardware input n: interpolated at the centre, the
//            sample or the centroid (for the PV host all at the centre), with or without perspective (ds_param_load + v_interp_p10/p2, as pscol.s), or flat (ds_param_load and quad lane 0,
//            the provoking vertex's value, as ACO's emit_interp_mov_instr).
// A value between the stages is up to four 32-bit words: float, half, int, short, char or bool, scalar or vector (half widened to float,
// smaller integers zero-extended).
// primitiveId: a vertex function that hands a fragment function its [[primitive_id]] (below).
static std::string translateShader(Module &m, Function *air, const MDNode *md, bool vertex, Kernel &out, bool primitiveId = false) {
	if (!vertex)
		returnAfterDiscards(m);
	LLVMContext &ctx = m.getContext();
	Type *i32 = Type::getInt32Ty(ctx), *f32 = Type::getFloatTy(ctx);
	const auto *outputs = md->getNumOperands() > 1 ? dyn_cast<MDNode>(md->getOperand(1)) : nullptr;
	const auto *inputs = md->getNumOperands() > 2 ? dyn_cast<MDNode>(md->getOperand(2)) : nullptr;
	if (!outputs || !inputs)
		return "the AIR shader's metadata is not as expected";
	// The inputs: index -> where its value comes from (-1: unused, poison).
	// 0 vertex id, 1 instance id, 2 base instance, 3 the fragment's position, 4 colour attachment 0, 5 front facing, 6 sample id (0),
	// 7 base vertex, 100 + n buffer n, 200 + n texture n, 300 + n sampler n,
	// 400 + n input n
	std::map<unsigned, int> from;
	// A value between the stages (index: its argument or member); sprite: the point's coordinate, which the hardware makes (no name)
	struct Var { unsigned index; uint32_t hash; bool flat; unsigned bary; bool sprite = false, primitive = false, pulled = false; };
	std::vector<Var> vars;
	uint32_t written = 0;   // bit n: buffer n is device memory the shader may write (the host maps it for writing)
	bool writesTexture = false, readsFramebuffer = false;
	uint32_t fragmentWrites[RDNA4_MTLC_MAX_TEXTURES / 32] = {};
	const bool samples = getenv("RDNA4_DRAW_SCRATCH") != nullptr;   // the host is the native driver, which sets a draw up for what follows
	// a post-tessellation function: its patch, {"air.patch", "quad" or "triangle", ...}; a vertex is one of a patch's (RDNA4_MTLC_TABLE_PATCHES)
	const auto *patch = vertex && md->getNumOperands() > 3 ? dyn_cast<MDNode>(md->getOperand(3)) : nullptr;
	if (patch && (patch->getNumOperands() < 2 || mdString(patch, 0) != "air.patch"))
		patch = nullptr;
	if (patch && !samples)
		return "tessellation is not supported here";
	const int attributes = samples ? RDNA4_MTLC_ATTRIBUTES : RDNA4_MTLC_MAX_ATTRIBUTES;
	bool highAttributes = false;   // it reads one of 16-30 (RDNA4_MTLC_TABLE_ATTRIBUTES_HIGH)
	const MDNode *controlPoints = nullptr;   // its patch_control_point input: the function that reads one, and what of it
	// fragment, what the native driver says of the pipeline ($RDNA4_AIR2AMDGPU_ALPHA): 'o' alpha to one; 'z' alpha to coverage takes the alpha
	// from MRTZ, as MRT0's is not the first colour's own (alpha to one, a draw into another attachment, none); '2' its blending takes the
	// second source (its [[color(0), index(1)]] is ignored without)
	const char *const alphaEnv = vertex ? nullptr : getenv("RDNA4_AIR2AMDGPU_ALPHA");
	const bool alphaToOne = alphaEnv && strchr(alphaEnv, 'o'), alphaInZ = alphaEnv && strchr(alphaEnv, 'z');
	const bool secondSource = !getenv("RDNA4_DRAW_SCRATCH") || (alphaEnv && strchr(alphaEnv, '2'));   // (the PV host never says)
	bool perSample = false;      // fragment: [[sample_id]], used or not, or a value at the sample: run once a sample (record "PSFL")
	uint32_t texturesRead = 0;   // bit n: texture n is an argument the shader uses (the blob's "TXRD" record)
	bool ordered = false;   // it has raster order groups: overlapping fragments take turns (the wait before callAir below)
	auto fnv = [](const std::string &name) {
		uint32_t h = 2166136261u;
		for (unsigned char c : name)
			h = (h ^ c) * 16777619u;
		return h;
	};
	int primitiveArgument = -1;   // fragment: its [[primitive_id]]
	bool waveArgs = false;        // fragment: told its lane or how many there are: kept in waves of 32, as such kernels are
	int placeArgument[2] = {-1, -1};   // fragment: its [[render_target_array_index]], [[viewport_array_index]]
	for (const MDOperand &op : inputs->operands()) {
		const auto *a = cast<MDNode>(op);
		const unsigned index = static_cast<unsigned>(mdInt(a, 0));
		const std::string kind = mdString(a, 1);
		bool unused = false;
		for (unsigned k = 2; k < a->getNumOperands(); k++)
			unused |= mdString(a, k) == "air.arg_unused";
		ordered |= !vertex && !unused && rasterOrdered(a);
		if (vertex && kind == "air.vertex_id")
			from[index] = 0;
		else if (vertex && (kind == "air.vertex_input" || kind == "air.patch_input") && !unused) {   // [[stage_in]]: fetched as the pipeline's vertex descriptor says
			int location = -1;
			for (unsigned k = 2; k + 1 < a->getNumOperands(); k++)
				if (mdString(a, k) == "air.location_index")
					location = static_cast<int>(mdInt(a, k + 1));
			if (location < 0 || location >= attributes)
				return "vertex input " + std::to_string(index) + ": only attributes 0-" + std::to_string(attributes - 1) + " so far";
			from[index] = 500 + location;
			highAttributes |= location >= 16;
		}
		else if (vertex && kind == "air.instance_id")
			from[index] = 1;
		else if (patch && kind == "air.patch_id")
			from[index] = 9;
		else if (patch && kind == "air.position_in_patch" && !unused)
			from[index] = 10;
		else if (patch && kind == "air.patch_control_point_input" && !unused && a->getNumOperands() > 3) {
			from[index] = 11;
			controlPoints = a;
		}
		else if (vertex && kind == "air.base_instance")   // ANGLE's vertex shaders (WebGL) read it
			from[index] = 2;
		else if (vertex && kind == "air.base_vertex")   // the draw's base vertex (vertexStart without indices): the first vertex, s10
			from[index] = 7;   // (a game's vertex shaders, SPIRV-Cross's for BaseVertex: 67 of them refused, 2026-12-04)
		else if (!vertex && (kind == "air.fragment_input" || (kind == "air.barycentric_coord" && samples)) && !unused) {
			// The interpolation: air.flat, or air.center / air.centroid with air.perspective / air.no_perspective; the hardware's
			// barycentric inputs PERSP_CENTER 4 and LINEAR_CENTER 8, the one before each at the sample, the one after at the centroid (the arguments below).
			bool flat = false, centroid = false, linear = false, center = false, sample = false, pulled = false;
			for (unsigned k = kind == "air.fragment_input" ? 3 : 2; k < a->getNumOperands(); k++) {
				const std::string q = mdString(a, k);
				flat |= q == "air.flat";
				centroid |= q == "air.centroid";
				center |= q == "air.center";
				sample |= q == "air.sample";   // (Cubase's line caps)
				linear |= q == "air.no_perspective";
				pulled |= q == "air.interpolation_function" && samples;   // interpolant<T, P>: where, the function's calls say
			}
			if (!flat && !center && !centroid && !sample && !pulled)
				return "fragment input " + std::to_string(index) + ": only center, centroid or flat interpolation so far";
			from[index] = 400 + static_cast<int>(vars.size());
			sample &= !flat && samples;
			centroid &= !flat && samples;   // (the PV host's: at the centre)
			perSample |= sample;
			const unsigned bary = (linear ? 8u : 4u) - sample + centroid;
			if (kind == "air.fragment_input")
				vars.push_back({index, fnv(mdString(a, 2)), flat, bary, false, false, pulled});
			else
				from[index] = 16 + static_cast<int>(bary);   // [[barycentric_coord]]: 1 - i - j, i, j
		}
		else if (!vertex && kind == "air.point_coord" && !unused) {
			// [[point_coord]]: an input the SPI fills with the point sprite's S, T (PT_SPRITE_TEX); undefined for lines and triangles
			from[index] = 400 + static_cast<int>(vars.size());
			vars.push_back({index, 0, false, 4u, true});
		}
		else if (!vertex && kind == "air.primitive_id" && !unused && samples)
			primitiveArgument = static_cast<int>(index);
		else if (!vertex && kind == "air.position" && !unused)
			from[index] = 3;
		else if (!vertex && kind == "air.front_facing" && !unused)
			from[index] = 5;   // FRONT_FACE: > 0 for a front-facing primitive (Mesa's ac_nir_lower_intrinsics_to_args)
		else if (!vertex && kind == "air.sample_id") {   // (vkQuake's transparency resolve)
			// An unused one asks for a run a sample all the same: so do MoltenVK's shaders for Vulkan's sampleShadingEnable
			from[index] = unused ? -1 : 6;
			perSample = samples;
		} else if (!vertex && kind == "air.sample_mask_in" && !unused && samples)
			from[index] = 8;   // SAMPLE_COVERAGE: the pixel's samples the primitive covers, all of them also when run for each (as Apple's GPUs)
		else if (!vertex && kind == "air.render_target" && !unused && mdInt(a, 2) == 0) {
			from[index] = 4;   // colour attachment 0 as it is (programmable blending): read at the pixel from the host's staged target
			readsFramebuffer = true;
		}
		// An argument buffer (air.indirect_buffer; MoltenVK's descriptor sets) is a buffer of 8-byte handles: a buffer's address, a texture's or
		// sampler's gpuResourceID = the address of its T# or S# (RDNA4MTLDevice), which the shader loads and passes on as handles.
		// An acceleration structure (ray queries in a fragment shader: MetalQuake's shadow rays) by its address, as a buffer.
		else if ((kind == "air.buffer" || kind == "air.indirect_buffer" || kind == "air.primitive_acceleration_structure" ||
		          kind == "air.instance_acceleration_structure" || kind == "air.visible_function_table" || kind == "air.intersection_function_table") && !unused) {
			int location = -1;
			bool writes = false;
			for (unsigned k = 2; k < a->getNumOperands(); k++) {
				if (k + 1 < a->getNumOperands() && mdString(a, k) == "air.location_index")
					location = static_cast<int>(mdInt(a, k + 1));
				writes |= mdString(a, k) == "air.read_write" || mdString(a, k) == "air.write";
			}
			Type *argType = index < air->arg_size() ? air->getArg(index)->getType() : nullptr;
			if (location < 0 || location >= static_cast<int>(RDNA4_MTLC_MAX_BUFFERS) || !argType ||
			    (argType != PointerType::get(ctx, 1) && argType != PointerType::get(ctx, 2))) {
				// its address space in the message (99: not a pointer, ?: no such argument)
				const std::string space = !argType ? "?" : std::to_string(argType->isPointerTy() ? argType->getPointerAddressSpace() : 99u);
				return "buffer argument " + std::to_string(index) + " (index " + std::to_string(location) + ", " + space +
				       "): only device and constant buffers at indices 0-30 so far";
			}
			from[index] = 100 + location;
			written |= writes ? 1u << location : 0;
		} else if ((kind == "air.texture" || kind == "air.sampler") && !unused) {
			int location = -1, count = 1;   // count: of an array (array<texture2d, n>), its n
			for (unsigned k = 2; k + 1 < a->getNumOperands(); k++)
				if (mdString(a, k) == "air.location_index") {
					location = static_cast<int>(mdInt(a, k + 1));
					count = k + 2 < a->getNumOperands() ? static_cast<int>(mdInt(a, k + 2)) : 1;
				}
			const bool texture = kind == "air.texture";   // textures 0-30 (an array within 0-15 or 16-30: src/kext/include/rdna4mtlc.h), samplers 0-15
			// past 30, or an array across those ranges: through the stage's texture handles (the native device's; textures 0-127)
			const bool handles = texture && (location + count > static_cast<int>(RDNA4_MTLC_TEXTURES) || (location < 16 && location + count > 16));
			if (location < 0 || count < 1 || location + count > (!texture ? 16 : handles ? static_cast<int>(RDNA4_MTLC_MAX_TEXTURES)
			                                                                             : static_cast<int>(RDNA4_MTLC_TEXTURES)) ||
			    (!texture && location < 16 && location + count > 16))
				return kind + " argument " + std::to_string(index) + ": only indices 0-" + (texture ? "127" : "15") + " so far";
			bool writable = false;
			for (unsigned k = 2; texture && k < a->getNumOperands(); k++)
				writable |= mdString(a, k) == "air.read_write" || mdString(a, k) == "air.write";
			writesTexture |= writable;
			if (!vertex && writable)
				for (int n = location; n < location + count; n++)
					fragmentWrites[n / 32] |= 1u << (n % 32);
			from[index] = (handles ? 1000 : texture ? 200 : 300) + location;   // (1000: past the attributes' 500 + n)
			for (int n = location; texture && n < location + count && n < static_cast<int>(RDNA4_MTLC_TEXTURES); n++)
				texturesRead |= 1u << n;   // (the handles of 0-30 are their T#s' places in the table: those filled too)
			texturesRead |= handles ? RDNA4_MTLC_TXRD_HANDLES : 0;
		}
		else if (unused)
			from[index] = -1;
		else if (kind == "air.amplification_id")
			from[index] = 12;
		else if (kind == "air.amplification_count")
			from[index] = 13;
		else if (!vertex && (kind == "air.thread_index_in_simdgroup" || kind == "air.thread_index_in_quadgroup" || kind == "air.threads_per_simdgroup")) {
			from[index] = kind == "air.threads_per_simdgroup" ? 34 : kind == "air.thread_index_in_simdgroup" ? 32 : 33;
			waveArgs = true;
		}
		else if (!vertex && (kind == "air.render_target_array_index" || kind == "air.viewport_array_index")) {
			const bool viewport = kind == "air.viewport_array_index";
			placeArgument[viewport] = static_cast<int>(index);
			from[index] = 400 + static_cast<int>(vars.size());
			vars.push_back({index, fnv(kPlace[viewport]), true, 0});
		}
		else
			return std::string(vertex ? "vertex" : "fragment") + " input " + kind + " is not supported yet";
	}
	// [[primitive_id]]: the last input, as the hardware has those that are a primitive's. A mesh function's own comes under this name as a
	// vertex's value; else the host asks for the vertex function that writes the primitive's number (kPrimitiveId).
	if (primitiveArgument >= 0) {
		from[static_cast<unsigned>(primitiveArgument)] = 400 + static_cast<int>(vars.size());
		vars.push_back({static_cast<unsigned>(primitiveArgument), fnv(kPrimitiveId), true, 0, false, true});
	}
	if (from.size() != air->arg_size())
		return "not every argument of the AIR shader is described";
	SmallVector<unsigned, 4> pulled;
	for (const Var &v : vars)
		if (v.pulled)
			pulled.push_back(v.index);
	if (const std::string why = lowerInterpolants(m, air, pulled); !why.empty())
		return why;
	// Either may also write through a pointer or a texture in an argument buffer (MoltenVK's descriptor sets), which no argument tells
	bool writesThroughPointer = false;
	SmallVector<Function *, 8> bodies = {air};   // (and the functions it calls, not inlined yet)
	SmallPtrSet<Function *, 8> looked = {air};
	while (!bodies.empty())
		for (Instruction &i : instructions(*bodies.pop_back_val())) {
			if (auto *store = dyn_cast<StoreInst>(&i))
				writesThroughPointer |= store->getPointerAddressSpace() == 1;
			auto *call = dyn_cast<CallBase>(&i);
			if (!call)
				continue;
			Function *callee = call->getCalledFunction();
			if (callee && !callee->isDeclaration()) {
				if (looked.insert(callee).second)
					bodies.push_back(callee);
				continue;
			}
			// (of AIR's functions a fragment function calls, those that write by their name: a sample need not be declared as a mere read)
			const StringRef name = callee ? callee->getName() : StringRef();
			if (!vertex && name.starts_with("air.") && !name.starts_with("air.atomic") && !name.starts_with("air.write_"))
				continue;
			if (name == "rdna4_rt_report")   // (shader validation's own, no reason to run for a hidden pixel)
				continue;
			if (call->mayWriteToMemory())
				for (Value *v : call->args())
					writesThroughPointer |= v->getType()->isPointerTy() && v->getType()->getPointerAddressSpace() == 1;
		}
	// A fragment function's colour: float or half, scalar or up to four, alone or as the struct member that is colour attachment 0, or the
	// first other attachment it writes (below). The host draws into one attachment: other attachments' values are dropped (CoreAnimation's mask
	// blit writes the same value to two).
	unsigned colourMember = 0;
	auto colourType = [&](Type *t) {
		if (auto *st = dyn_cast<StructType>(t))
			t = colourMember < st->getNumElements() ? st->getElementType(colourMember) : nullptr;
		auto *vt = t ? dyn_cast<FixedVectorType>(t) : nullptr;
		Type *e = vt ? vt->getElementType() : t;
		// or 32-bit integers (WindowServer's brim_init_lpf/brim_jump_lpf on Tahoe: int2 into an RG32 integer target): their bits exported
		// as they are, the host's SPI_SHADER_COL_FORMAT and CB format saying integer
		// or 16-bit ones (MoltenVK's clears of RGBA8 and RGBA16 integer targets return ushort4, short4): widened (toVec4)
		return e && (e == f32 || e->isHalfTy() || e == i32 || e->isIntegerTy(16)) && (!vt || vt->getNumElements() <= 4);
	};
	// (Read now: compile() below deletes the AIR function once it is inlined.)
	bool noColour = !vertex && air->getReturnType()->isVoidTy();
	int position = -1, maskMember = -1;
	bool colourZero = false;
	// Its colour attachment: 0 when it writes that one, else the lowest other it writes (CoreGraphics' path coverage and a CoreAnimation
	// mask write a half2 to attachment 1 only, Tahoe 26.6.2; MoltenVK's and Apple's OpenGL renderer's clears write the targets they clear):
	// the host draws into that attachment's texture, and into those of the others one after another (`writes`).
	int attachment = -1;
	unsigned others = 0;
	int memberOf[8] = {-1, -1, -1, -1, -1, -1, -1, -1};   // the struct member of each colour attachment it writes
	// Dual-source blending: [[color(0), index(1)]], the blend's second source (Sublime Text's subpixel text through AppleMetalOpenGLRenderer
	// blends with Source1Color): exported beside the colour (header bit 18), not as it
	int dualMember = -1;
	int layerMember = -1;   // the vertex output that is [[render_target_array_index]] (header bit 18; RDNA4_MTLC_TABLE_LAYER)
	int viewportMember = -1;   // the vertex output that is [[viewport_array_index]] (header bit 29; RDNA4_MTLC_TABLE_VIEWPORT)
	int pointSizeMember = -1;   // the vertex output that is [[point_size]] (header bit 30): exported to pos1.x
	int clipMember = -1;   // the vertex output that is [[clip_distance]] (their number in header bits 20-23): exported after the point size
	unsigned clipDistances = 0;
	int depthMember = -1;   // the struct member that is the fragment's depth
	int stencilMember = -1;   // and that is its stencil reference
	for (unsigned k = 0; k < outputs->getNumOperands(); k++) {
		const auto *o = cast<MDNode>(outputs->getOperand(k));
		const std::string kind = mdString(o, 0);
		if (vertex && kind == "air.position")
			position = static_cast<int>(k);
		else if (vertex && kind == "air.vertex_output")
			vars.push_back({k, fnv(mdString(o, 1)), false, 0});
		// (exported for the native driver only, which asks for scratch in draws too: the PV host reads the header's bits 16-31 as more values
		// than there are, and refused the draw)
		else if (vertex && kind == "air.point_size")
			pointSizeMember = getenv("RDNA4_DRAW_SCRATCH") ? static_cast<int>(k) : -1;
		else if (vertex && kind == "air.clip_distance") {   // (for the native driver only, as the point size)
			if (getenv("RDNA4_DRAW_SCRATCH"))
				clipMember = static_cast<int>(k);
		}
		// The layer: exported for the hardware, for the native driver only (as the point size); a primitive of a layer the host's draw does
		// not go into is put outside the view (MetalGraphicsPlayground's cube faces, a draw of six instances)
		else if (vertex && kind == "air.render_target_array_index")
			layerMember = static_cast<int>(k);
		// the viewport likewise
		else if (vertex && kind == "air.viewport_array_index")
			viewportMember = static_cast<int>(k);
		// [[sample_mask]]: exported (MRTZ's third channel; vkQuake's ambient-occlusion pass on MSAA)
		else if (!vertex && kind == "air.sample_mask")
			maskMember = static_cast<int>(k);
		else if (!vertex && kind == "air.render_target" && mdInt(o, 1) == 0 && o->getNumOperands() > 2 && mdInt(o, 2) == 1)
			dualMember = secondSource ? static_cast<int>(k) : -1;
		else if (!vertex && kind == "air.render_target" && mdInt(o, 1) == 0) {
			memberOf[0] = static_cast<int>(k);
			colourMember = k;
			colourZero = colourType(air->getReturnType());
			attachment = 0;
		} else if (!vertex && kind == "air.render_target" && mdInt(o, 1) > 0 && mdInt(o, 1) < 8) {
			others++;
			memberOf[mdInt(o, 1)] = static_cast<int>(k);
		} else if (!vertex && kind == "air.depth") {
			// [[depth(any)]] (vkQuake's gl_FragDepth through MoltenVK): exported to MRTZ before the colour, header bit 19 (the host sets
			// SPI_SHADER_Z_FORMAT 32_R and DB_SHADER_CONTROL's Z_EXPORT_ENABLE, late Z)
			depthMember = static_cast<int>(k);
			continue;
		} else if (!vertex && kind == "air.stencil" && samples) {   // exported to MRTZ's second channel (record "PSFL", bit 4)
			stencilMember = static_cast<int>(k);
			continue;
		} else if (!(!vertex && kind == "air.render_target")) {
			return std::string(vertex ? "vertex" : "fragment") + " output " + kind + " is not supported yet";
		}
	}
	// A position that is a float4x4 in a buffer times a [[stage_in]] attribute (Core Animation's mvp_matrix * position, and SkyLight's 2D/3D
	// variants where col3 is added bare for w = 1): {"POSM", attribute, buffer} after the TXRD record, for the native device to bound the
	// draw's pixels from its vertices (the rows a draw reading its own target needs copied: Core Animation's menu-bar blends are quads of
	// the bar's rows with a scissor of the whole 4K target, 2026-11-20).
	uint32_t posm[3] = {};
	const bool exportsIndices = (layerMember >= 0 || viewportMember >= 0) && getenv("RDNA4_DRAW_SCRATCH");   // (header bit 19)
	if (vertex && position >= 0)
		for (BasicBlock &bb : *air)
			if (auto *ret = dyn_cast<ReturnInst>(bb.getTerminator()); ret && ret->getReturnValue()) {
				Value *pos = ret->getReturnValue();
				while (auto *iv = dyn_cast<InsertValueInst>(pos))   // the struct's position member
					pos = iv->getIndices()[0] == static_cast<unsigned>(position) ? iv->getInsertedValueOperand() : iv->getAggregateOperand();
				if (isa<StructType>(pos->getType()))
					continue;
				struct PosTerm { Value *a, *b; };   // b == nullptr: bare LoadInst for w = 1 translation column (col3)
				SmallVector<Value *, 8> work{pos};
				SmallVector<PosTerm, 8> terms;
				while (!work.empty() && terms.size() <= 4) {
					Value *v = work.pop_back_val();
					if (auto *add = dyn_cast<BinaryOperator>(v); add && add->getOpcode() == Instruction::FAdd) {
						work.append({add->getOperand(0), add->getOperand(1)});
					} else if (auto *ii = dyn_cast<IntrinsicInst>(v); ii && ii->getIntrinsicID() == Intrinsic::fmuladd) {
						work.push_back(ii->getOperand(2));
						terms.push_back({ii->getOperand(0), ii->getOperand(1)});
					} else if (auto *mul = dyn_cast<BinaryOperator>(v); mul && mul->getOpcode() == Instruction::FMul) {
						terms.push_back({mul->getOperand(0), mul->getOperand(1)});
					} else {
						terms.push_back({v, nullptr});
					}
				}
				unsigned seen = 0, matched = 0;
				const Argument *buf = nullptr, *attr = nullptr;
				for (const PosTerm &t : terms) {
					if (!t.b) {
						auto *col = dyn_cast<LoadInst>(t.a);
						if (!col || !col->getType()->isVectorTy() || (seen & (1u << 3)))
							break;
						APInt off(64, 0);
						const auto *base = dyn_cast<Argument>(col->getPointerOperand()->stripAndAccumulateConstantOffsets(m.getDataLayout(), off, true));
						if (!base || off != 48 || (buf && buf != base))
							break;
						buf = base, seen |= 1u << 3, matched++;
						continue;
					}
					Value *ops[2] = {t.a, t.b};
					bool ok = false;
					for (unsigned o = 0; o < 2; o++) {   // column c of the matrix times a splat of the attribute's component c, either way round
						auto *col = dyn_cast<LoadInst>(ops[o]);
						auto *splat = dyn_cast<ShuffleVectorInst>(ops[1 - o]);
						if (!col || !splat || !col->getType()->isVectorTy() || splat->getShuffleMask().size() != 4)
							continue;
						const int c = splat->getShuffleMask()[0];
						bool same = c >= 0 && c < 4;
						for (int e : splat->getShuffleMask())
							same &= e == c;
						APInt off(64, 0);
						const auto *base = dyn_cast<Argument>(col->getPointerOperand()->stripAndAccumulateConstantOffsets(m.getDataLayout(), off, true));
						const auto *a = dyn_cast<Argument>(splat->getOperand(0));
						if (!same || !base || !a || off != 16 * c || (buf && buf != base) || (attr && attr != a) || (seen & (1u << c)))
							continue;
						buf = base, attr = a, seen |= 1u << c, matched++, ok = true;
						break;
					}
					if (!ok)
						break;
				}
				auto *attrVec = attr ? dyn_cast<FixedVectorType>(attr->getType()) : nullptr;
				const unsigned attrComps = attrVec ? attrVec->getNumElements() : 0;
				const bool shapeOk = (seen == 15 && terms.size() == 4 && (attrComps == 3 || attrComps == 4)) ||
				                     (seen == 11 && terms.size() == 3 && attrComps == 2);
				const int b = buf ? from[buf->getArgNo()] : -1, v = attr ? from[attr->getArgNo()] : -1;
				if (shapeOk && matched == terms.size() && b >= 100 && b < 100 + static_cast<int>(RDNA4_MTLC_MAX_BUFFERS) && v >= 500 && v < 500 + attributes)
					posm[0] = 0x4d534f50 /* "POSM" */, posm[1] = static_cast<uint32_t>(v - 500), posm[2] = static_cast<uint32_t>(b - 100);
				break;
			}
	// No colour output at all, only [[sample_mask]] and/or [[depth]] (a stencil pass, Cursor's; issue 51): no colour export, as void
	noColour |= !vertex && attachment < 0 && others == 0 && dualMember < 0;
	if (!vertex && !noColour && attachment < 0 && others) {
		attachment = 1;
		while (memberOf[attachment] < 0)
			attachment++;
		colourMember = static_cast<unsigned>(memberOf[attachment]);
		colourZero = colourType(air->getReturnType());
	}
	// Several attachments of colour types (RenderBox's paint shaders on Tahoe write a colour and a coverage; the pipeline may mask either
	// off): each exported as the host says (RDNA4_MTLC_TABLE_ATTACHMENT), into that attachment's texture; header bits 20-27.
	uint32_t writes = 0;
	if (!vertex && !noColour && air->getReturnType()->isStructTy()) {
		const unsigned chosen = colourMember;
		for (unsigned n = 0; n < 8; n++) {
			colourMember = memberOf[n] < 0 ? ~0u : static_cast<unsigned>(memberOf[n]);
			writes |= memberOf[n] >= 0 && colourType(air->getReturnType()) ? 1u << n : 0;
		}
		colourMember = chosen;
		writes = __builtin_popcount(writes) > 1 ? writes : 0;
	}
	// All at once, for a host that asks (RDNA4_AIR2AMDGPU_MRT: the native driver; 1, or n > 1 when the pipeline draws into attachments
	// below n only): each from 1 on also exported to its own target, beside export 0, which the table still picks; the host draws them in
	// one draw, or a target at a time with the others' targets masked off (record "MRTS": targets 0..n-1). One the function does not write
	// between two it does is exported too, as zeros, for the host to mask off: the hardware takes no hole in SPI_SHADER_COL_FORMAT.
	const char *const asked = getenv("RDNA4_AIR2AMDGPU_MRT");
	const unsigned below = asked ? static_cast<unsigned>(strtoul(asked, nullptr, 10)) : 0;
	const uint32_t several = !asked || dualMember >= 0 ? 0 : below > 1 && below < 8 ? writes & ((1u << below) - 1) : writes;
	const uint32_t together = __builtin_popcount(several) > 1 ? (2u << (31 - __builtin_clz(several))) - 1 : 0;
	if (!vertex && !noColour && !colourZero) {
		// what the function returns and each output's kind and index, for adding the case
		std::string what, type;
		raw_string_ostream ts(type);

		air->getReturnType()->print(ts);
		for (unsigned k = 0; k < outputs->getNumOperands(); k++) {
			const auto *o = cast<MDNode>(outputs->getOperand(k));

			what += " " + mdString(o, 0) + (o->getNumOperands() > 1 && isa<ConstantAsMetadata>(o->getOperand(1)) ? "(" + std::to_string(mdInt(o, 1)) + ")" : "");
		}

		return "fragment output: colour attachment " + std::to_string(std::max(attachment, 0)) + " is not up to four floats, halves or integers of 16 or 32 bits; it returns " + ts.str() + ", outputs:" + what;
	}
	// A vertex function that returns nothing only writes memory (Metal has its pipeline's rasterization off): its primitives are put outside
	// the view.
	const bool noPosition = vertex && air->getReturnType()->isVoidTy();
	if (vertex && position < 0 && !noPosition)
		return "the vertex function has no position";
	for (unsigned n = 20; n < vars.size(); n++)   // the point's coordinate past input 19 (SPI_PS_INPUT_CNTL_20-31 have no PT_SPRITE_TEX): input 0
		if (vars[n].sprite) {
			std::swap(vars[0], vars[n]);
			std::swap(from[vars[0].index], from[vars[n].index]);
			break;
		}
	// (a primitive's number is a value too; behind 32 of the vertices' its OFFSET would be 0x20, which reads DEFAULT_VAL)
	if (const unsigned most = samples ? RDNA4_MTLC_VALUES : 16, count = static_cast<unsigned>(vars.size()) + primitiveId; count > most)
		return "more than " + std::to_string(most) + " values between the stages (so far): " + std::to_string(count);
	// A value's type: up to four floats, halves or integers of up to 32 bits (bool included); integers only flat.
	for (const Var &v : vars) {
		if (v.pulled)
			continue;
		Type *t = vertex ? cast<StructType>(air->getReturnType())->getElementType(v.index) : air->getArg(v.index)->getType();
		auto *vt = dyn_cast<FixedVectorType>(t);
		Type *e = vt ? vt->getElementType() : t;
		if ((vt && vt->getNumElements() > 4) || !(e == f32 || e->isHalfTy() || (e->isIntegerTy() && e->getIntegerBitWidth() <= 32)))
			return "a value between the stages is not up to four floats, halves or 32-bit integers (so far)";
		if (!vertex && e->isIntegerTy() && !v.flat)
			return "an integer fragment input that is not flat";
	}
	if (exportsIndices)
		for (const int member : {layerMember, viewportMember})
			if (member >= 0 && vars.size() + primitiveId < RDNA4_MTLC_VALUES)
				vars.push_back({static_cast<unsigned>(member), fnv(kPlace[member == viewportMember]), false, 0});
	if (primitiveId && patch)   // a patch's triangles have its number
		vars.push_back({0, fnv(kPrimitiveId), false, 0, false, true});

	// The shader.
	// vertex: s0-s5, v0-v3; fragment: PrimMask (s0), then the hardware's pixel inputs in their order up to the position (one argument each:
	// PERSP_SAMPLE, PERSP_CENTER, PERSP_CENTROID, PERSP_PULL_MODEL, LINEAR_SAMPLE, LINEAR_CENTER, LINEAR_CENTROID, LINE_STIPPLE, POS_X, POS_Y,
	// POS_Z, POS_W, FRONT_FACE, ANCILLARY, SAMPLE_COVERAGE); LLVM enables the ones used and reports them (SPI_PS_INPUT_ENA/ADDR).
	Type *v2f32 = FixedVectorType::get(f32, 2), *v3f32 = FixedVectorType::get(f32, 3), *v4f32 = FixedVectorType::get(f32, 4);
	// (after those another SGPR, s3: where each quad's triangle has its first corner, 2 bits a quad, loaded for barycentrics() only)
	SmallVector<Type *, 19> params = vertex ? SmallVector<Type *, 19>(17, i32)   // s0-s7, s8-s11, v0-v4
	                                        : SmallVector<Type *, 19>{i32, i32, i32, v2f32, v2f32, v2f32, v3f32, v2f32, v2f32, v2f32, f32, f32, f32, f32, f32, f32, i32, i32, i32};
	// The arguments by name: vertex s3, s5, s8-s9, s10, s11, v0, v3; fragment s0-s1, s2, POS_X (the barycentrics: Var::bary).
	const unsigned kInfo = 3, kAttrOffset = 5, kFirstVertex = 10, kBaseInstance = 11, kPrim = 12, kVertexId = 15, kInstanceId = 16, kPrimMask = 2,
	               kPull = 6, kPosX = 11, kFrontFace = 15, kAncillary = 16, kCoverage = 17, kFirstCorner = 18;
	const unsigned kTable = vertex ? 8 : 0;
	Function *f = Function::Create(FunctionType::get(Type::getVoidTy(ctx), params, false), GlobalValue::ExternalLinkage, vertex ? "vs" : "ps", &m);
	f->setCallingConv(vertex ? CallingConv::AMDGPU_GS : CallingConv::AMDGPU_PS);
	if (!vertex && rayStackWanted(*air))
		f->addFnAttr("rdna4-ray-stack");
	if (waveArgs)
		f->addFnAttr("rdna4-waves-of-32");
	for (unsigned k = 0; k < (vertex ? 12u : 3u); k++)
		f->addParamAttr(k, Attribute::InReg);
	if (!vertex)
		f->addParamAttr(kFirstCorner, Attribute::InReg);
	IRBuilder<> b(BasicBlock::Create(ctx, "entry", f));
	// A value as four floats' bits (missing components 0, w 1 as Metal's vertex outputs have none) and back; for float4 the identity.
	auto components = [](Type *t) { auto *vt = dyn_cast<FixedVectorType>(t); return vt ? vt->getNumElements() : 1u; };
	// (a fragment output of short is widened with its sign: an SINT target takes the 32 bits)
	std::vector<bool> signedOut;
	for (unsigned k = 0; outputs && k < outputs->getNumOperands(); k++) {
		const auto *o = cast<MDNode>(outputs->getOperand(k));
		signedOut.push_back(false);
		for (unsigned j = 0; j + 1 < o->getNumOperands(); j++)
			if (mdString(o, j) == "air.arg_type_name")
				signedOut[k] = mdString(o, j + 1).rfind("short", 0) == 0;
	}
	auto toVec4 = [&](Value *v, int member = -1) -> Value * {
		const bool sign = member >= 0 && static_cast<size_t>(member) < signedOut.size() && signedOut[member];
		Value *r = ConstantVector::get({ConstantFP::get(f32, 0.0), ConstantFP::get(f32, 0.0), ConstantFP::get(f32, 0.0), ConstantFP::get(f32, 1.0)});
		const bool vec = v->getType()->isVectorTy();
		for (unsigned k = 0; k < components(v->getType()); k++) {
			Value *x = vec ? b.CreateExtractElement(v, k) : v;
			if (x->getType()->isHalfTy())
				x = b.CreateFPExt(x, f32);
			else if (x->getType()->isIntegerTy())
				x = b.CreateBitCast(sign ? b.CreateSExt(x, i32) : b.CreateZExt(x, i32), f32);
			r = b.CreateInsertElement(r, x, k);
		}
		return r;
	};
	auto fromVec4 = [&](Value *v4, Type *t) -> Value * {
		auto *vt = dyn_cast<FixedVectorType>(t);
		Type *e = vt ? vt->getElementType() : t;
		Value *r = vt ? PoisonValue::get(t) : nullptr;
		for (unsigned k = 0; k < components(t); k++) {
			Value *x = b.CreateExtractElement(v4, k);
			if (e->isHalfTy())
				x = b.CreateFPTrunc(x, e);
			else if (e->isIntegerTy())
				x = b.CreateTrunc(b.CreateBitCast(x, i32), e);
			r = vt ? b.CreateInsertElement(r, x, k) : x;
		}
		return r;
	};
	std::vector<Value *> inValues;   // fragment: input n's value as four floats' bits
	Value *tableIs = nullptr, *patchIs = nullptr;   // the table's address and the patch, in a function other than the entry
	Value *uv = nullptr, *ofInstance = nullptr;     // (tessellated) the vertex's place in its patch, the instance past the draw's first
	auto table = [&]() -> Value * {   // the stage's table address, from its two user SGPRs
		if (tableIs)
			return tableIs;
		return b.CreateOr(b.CreateZExt(f->getArg(kTable), b.getInt64Ty()), b.CreateShl(b.CreateZExt(f->getArg(kTable + 1), b.getInt64Ty()), 32));
	};
	// buffer n's place in the stage's table (28-30 past both tables: RDNA4_MTLC_HIGH_BUFFERS, from the vertex table at +0x400 of the state
	// page or the fragment table at +0x800)
	const uint64_t high = vertex ? RDNA4_MTLC_HIGH_BUFFERS - 0x400 : RDNA4_MTLC_HIGH_BUFFERS + 0x20 - 0x800;
	auto bufferSlot = [&](unsigned n) -> uint64_t { return n < 8 ? 8 * n : n < 28 ? RDNA4_MTLC_TABLE_MORE_BUFFERS + 8 * (n - 8) : high + 8 * (n - 28); };
	auto buffer = [&](unsigned n, Type *t) -> Value * {   // buffer n's address from the stage's table (constant memory, scalar loads)
		Value *at = b.CreateIntToPtr(b.CreateAdd(table(), b.getInt64(bufferSlot(n))), PointerType::get(ctx, 4));
		const unsigned space = t->isPointerTy() && t->getPointerAddressSpace() == 2 ? 4 : 1;
		Value *address = b.CreateIntToPtr(b.CreateAlignedLoad(b.getInt64Ty(), at, Align(8)), PointerType::get(ctx, space));
		return t == address->getType() ? address : b.CreateAddrSpaceCast(address, t);   // constant (AS 4) or global (AS 1) after legalize()
	};
	// A texture or sampler handle: the address of its T# (table + 64 + 32 n) or S# (table + 576 + 16 n), which legalize() loads.
	auto handle = [&](uint64_t offset, Type *t) -> Value * { return b.CreateIntToPtr(b.CreateAdd(table(), b.getInt64(offset)), t); };
	// fragment: the pixel's window position x, y, depth z and 1 / w (POS_X..W_FLOAT, whose last is w)
	auto fragPosition = [&]() {
		Value *r = PoisonValue::get(v4f32);
		for (unsigned c = 0; c < 3; c++)
			r = b.CreateInsertElement(r, f->getArg(kPosX + c), c);
		return b.CreateInsertElement(r, b.CreateUnaryIntrinsic(Intrinsic::amdgcn_rcp, f->getArg(kPosX + 3)), 3);
	};
	auto framebuffer = [&]() -> Value * {   // fragment: colour attachment 0 at this pixel (image.load from the T# at its place in the table)
		Value *at = b.CreateIntToPtr(b.CreateAdd(table(), b.getInt64(RDNA4_MTLC_TABLE_FRAMEBUFFER)), PointerType::get(ctx, 4));
		Value *t = b.CreateAlignedLoad(FixedVectorType::get(i32, 8), at, Align(16));
		return b.CreateIntrinsic(Intrinsic::amdgcn_image_load_2d, {v4f32, i32, t->getType()},
		                         {b.getInt32(15), b.CreateFPToUI(f->getArg(kPosX), i32), b.CreateFPToUI(f->getArg(kPosX + 1), i32), t, b.getInt32(0),
		                          b.getInt32(0)});
	};
	// Vertex input `location` of vertex `vid` (instance: InstanceID + base instance) as the AIR argument's type t: its record in the table
	// (RDNA4_MTLC_TABLE_ATTRIBUTES) gives the buffer, offset, stride, step and the format as a kind and a component count. Each component is
	// read from the dword holding it (offsets and strides are multiples of 4); components past the format's are (0, 0, 0, 1).
	// Of a tessellated patch: step 3 by the patch, 4 by the control point `point`.
	auto attribute = [&](unsigned location, Value *vid, Value *instance, Type *t, Value *point = nullptr) -> Value * {
		Value *at = b.CreateIntToPtr(b.CreateAdd(table(), b.getInt64(RDNA4_MTLC_ATTRIBUTE_AT(location))), PointerType::get(ctx, 4));
		Value *rec = b.CreateAlignedLoad(FixedVectorType::get(i32, 4), at, Align(16));
		Value *offset = b.CreateExtractElement(rec, uint64_t(0)), *stride = b.CreateExtractElement(rec, 1), *info = b.CreateExtractElement(rec, 2);
		Value *rate = b.CreateExtractElement(rec, 3);
		Value *slot = b.CreateAnd(info, 31), *kind = b.CreateAnd(b.CreateLShr(info, 8), 15), *count = b.CreateAnd(b.CreateLShr(info, 12), 7);
		Value *bgra = b.CreateICmpNE(b.CreateAnd(info, 1u << 15), b.getInt32(0)), *step = b.CreateAnd(b.CreateLShr(info, 16), 7);
		// the buffer's address: indices 0-7 at +8 n, 8-27 at RDNA4_MTLC_TABLE_MORE_BUFFERS, 28-30 at RDNA4_MTLC_HIGH_BUFFERS (MoltenVK binds
		// vertex buffers from 30 down)
		Value *slotAt = b.CreateSelect(b.CreateICmpULT(slot, b.getInt32(8)), b.CreateShl(slot, 3),
		                               b.CreateSelect(b.CreateICmpULT(slot, b.getInt32(28)),
		                                              b.CreateAdd(b.getInt32(RDNA4_MTLC_TABLE_MORE_BUFFERS - 64), b.CreateShl(slot, 3)),
		                                              b.CreateAdd(b.getInt32(static_cast<uint32_t>(high) - 8 * 28), b.CreateShl(slot, 3))));
		Value *base = b.CreateAlignedLoad(b.getInt64Ty(), b.CreateIntToPtr(b.CreateAdd(table(), b.CreateZExt(slotAt, b.getInt64Ty())),
		                                                                  PointerType::get(ctx, 4)), Align(8));
		// the element: per vertex, per instance (step rate 0: always the first), or constant
		// The rate counts from the base instance: base + (instance - base) / rate.
		Value *first = point ? static_cast<Value *>(b.getInt32(0)) : f->getArg(kBaseInstance);   // (a control point's is read in a function of its own)
		Value *steps = b.CreateUDiv(b.CreateSub(instance, first), b.CreateSelect(b.CreateICmpEQ(rate, b.getInt32(0)), b.getInt32(1), rate));
		Value *perInstance = b.CreateSelect(b.CreateICmpEQ(rate, b.getInt32(0)), b.getInt32(0), b.CreateAdd(first, steps));
		Value *element = b.CreateSelect(b.CreateICmpEQ(step, b.getInt32(1)), vid, b.CreateSelect(b.CreateICmpEQ(step, b.getInt32(2)), perInstance,
		                                                                                         b.getInt32(0)));
		if (patchIs)
			element = b.CreateSelect(b.CreateICmpEQ(step, b.getInt32(3)), patchIs, element);
		if (point)
			element = b.CreateSelect(b.CreateICmpEQ(step, b.getInt32(4)), point, element);
		Value *start = b.CreateAdd(base, b.CreateZExt(b.CreateAdd(b.CreateMul(element, stride), offset), b.getInt64Ty()));
		// An attribute without a record (not in the descriptor, or of a format not handled) or whose buffer is not bound reads the
		// table, which is always mapped, and gets the defaults: an unbound buffer's address is 0, and a load from there faults the GPU.
		Value *valid = b.CreateAnd(b.CreateICmpNE(count, b.getInt32(0)), b.CreateICmpNE(base, b.getInt64(0)));
		start = b.CreateSelect(valid, start, table());
		count = b.CreateSelect(valid, count, b.getInt32(0));
		Value *last = b.CreateSelect(valid, b.CreateSub(count, b.getInt32(1)), b.getInt32(0));
		return convertAttribute(b, start, nullptr, kind, count, last, bgra, t);
	};
	// A texture or sampler argument: its handle, the address of its T# or S# in the table. An array of them (array<texture2d, n>: AIR passes a
	// pointer to n handles, byval) as such an array, made here: MetalQuake's UI shader picks one of 16 by a vertex value, and with the first
	// T#'s address in its place it read the T#'s bytes as handles and faulted at 0, the ring with it (2026-11-17).
	auto resource = [&](unsigned k, uint64_t at, uint64_t stride) -> Value * {
		auto *array = air->getArg(k)->hasByValAttr() ? dyn_cast<ArrayType>(air->getParamByValType(k)) : nullptr;

		if (!array)
			return handle(at, air->getArg(k)->getType());

		IRBuilder<> entry(&f->getEntryBlock(), f->getEntryBlock().getFirstInsertionPt());
		AllocaInst *handles = entry.CreateAlloca(array);

		for (unsigned i = 0; i < array->getNumElements(); i++)
			b.CreateStore(handle(at + stride * i, array->getElementType()), b.CreateConstInBoundsGEP2_32(array, handles, 0, i));
		return handles;
	};
	// A texture or an array of them through the stage's texture handles (RDNA4_MTLC_TABLE_TEXTURE_HANDLES): one, its handle loaded from there;
	// an array, a pointer into them for the shader to index (not copied: byval dropped, an array of 128 would need scratch memory, which draws
	// have none of).
	auto throughHandles = [&](unsigned k, unsigned n) -> Value * {
		const uint64_t at = RDNA4_MTLC_TABLE_TEXTURE_HANDLES + 8 * n;
		if (air->getArg(k)->hasByValAttr()) {
			air->removeParamAttr(k, Attribute::ByVal);
			return b.CreateIntToPtr(b.CreateAdd(table(), b.getInt64(at)), air->getArg(k)->getType());
		}
		Value *slot = b.CreateIntToPtr(b.CreateAdd(table(), b.getInt64(at)), PointerType::get(ctx, 4));
		return b.CreateIntToPtr(b.CreateAlignedLoad(b.getInt64Ty(), slot, Align(8)), air->getArg(k)->getType());
	};
	// The patches' block (RDNA4_MTLC_TABLE_PATCHES): the word, address or words at `at` in it
	auto ofPatches = [&](uint64_t at, Type *t) -> Value * {
		auto load = [&](Value *address, Type *type) { return b.CreateAlignedLoad(type, b.CreateIntToPtr(address, PointerType::get(ctx, 4)), Align(4)); };
		return load(b.CreateAdd(load(b.CreateAdd(table(), b.getInt64(RDNA4_MTLC_TABLE_PATCHES)), b.getInt64Ty()), b.getInt64(at)), t);
	};
	// The body of the function by which the shader reads control point n of its patch, both told where the table is and which patch it is
	auto defineControlPoints = [&]() -> std::string {
		const auto *named = dyn_cast<MDNode>(controlPoints->getOperand(2));
		Function *read = named && named->getNumOperands() > 1 ? mdconst::dyn_extract<Function>(named->getOperand(1)) : nullptr;
		if (!read || read->arg_size() != 2)
			return "control points read in a way not known here";
		read->setSection("");
		read->setLinkage(GlobalValue::InternalLinkage);
		read->removeFnAttr(Attribute::NoInline);
		read->addFnAttr(Attribute::AlwaysInline);
		IRBuilder<>::InsertPointGuard back(b);
		b.SetInsertPoint(BasicBlock::Create(ctx, "", read));
		tableIs = b.CreateLoad(b.getInt64Ty(), read->getArg(1));
		patchIs = b.CreateLoad(i32, b.CreateConstInBoundsGEP1_32(b.getInt8Ty(), read->getArg(1), 8));
		Value *address = ofPatches(0, b.getInt64Ty()), *bytes = ofPatches(8, i32);
		Value *n = b.CreateAdd(b.CreateMul(patchIs, ofPatches(12, i32)), b.CreateZExtOrTrunc(read->getArg(0), i32));
		Value *plain = b.CreateICmpEQ(bytes, b.getInt32(0));   // no index buffer (the table read in its place)
		Value *at = b.CreateSelect(plain, table(), b.CreateAdd(address, b.CreateZExt(b.CreateMul(n, bytes), b.getInt64Ty())));
		Value *word = b.CreateAlignedLoad(i32, b.CreateIntToPtr(b.CreateAnd(at, ~3ull), PointerType::get(ctx, 1)), Align(4));
		Value *half = b.CreateAnd(b.CreateLShr(word, b.CreateShl(b.CreateTrunc(b.CreateAnd(at, 3), i32), 3)), 0xffff);
		n = b.CreateSelect(plain, n, b.CreateSelect(b.CreateICmpEQ(bytes, b.getInt32(2)), half, word));
		auto *members = dyn_cast<StructType>(read->getReturnType());
		Value *all = PoisonValue::get(read->getReturnType());
		for (unsigned k = 0; k < (members ? members->getNumElements() : 1); k++) {
			const auto *member = 3 + k < controlPoints->getNumOperands() ? dyn_cast<MDNode>(controlPoints->getOperand(3 + k)) : nullptr;
			const int64_t location = member && member->getNumOperands() > 1 && mdString(member, 0) == "air.location_index" ? mdInt(member, 1) : -1;
			if (location < 0 || location >= attributes)
				return "a control point's member " + std::to_string(k) + ": only attributes 0-" + std::to_string(attributes - 1) + " so far";
			highAttributes |= location >= 16;
			Value *v = attribute(static_cast<unsigned>(location), b.getInt32(0), b.getInt32(0), members ? members->getElementType(k) : read->getReturnType(), n);
			all = members ? b.CreateInsertValue(all, v, k) : v;
		}
		b.CreateRet(all);
		tableIs = patchIs = nullptr;
		return "";
	};
	auto patchHandle = [&]() -> Value * {   // what the shader hands that function: {the table, the patch}
		IRBuilder<> entry(&f->getEntryBlock(), f->getEntryBlock().getFirstInsertionPt());
		AllocaInst *a = entry.CreateAlloca(StructType::get(b.getInt64Ty(), i32));
		b.CreateStore(table(), a);
		b.CreateStore(patchIs, b.CreateConstInBoundsGEP1_32(b.getInt8Ty(), a, 8));
		return a;
	};
	auto patchPlace = [&](Type *t) -> Value * {   // [[position_in_patch]]: u, v and a triangle's w
		Value *u = b.CreateExtractElement(uv, uint64_t(0)), *v = b.CreateExtractElement(uv, 1), *r = b.CreateInsertElement(PoisonValue::get(t), u, uint64_t(0));
		r = b.CreateInsertElement(r, v, 1);
		return components(t) > 2 ? b.CreateInsertElement(r, b.CreateFSub(b.CreateFSub(ConstantFP::get(f32, 1.0), u), v), 2) : r;
	};
	auto instanceId = [&]() -> Value * {   // with the base instance
		Value *i = b.CreateAdd(f->getArg(kInstanceId), f->getArg(kBaseInstance));
		return ofInstance ? b.CreateAdd(i, ofInstance) : i;
	};
	auto ofView = [&](int what, Type *t) {   // 12-15: which view of an amplified draw's this is, of how many; what its mapping adds to the layer and the viewport
		const uint64_t at = (what < 14 ? RDNA4_MTLC_STATE_VIEW : RDNA4_MTLC_STATE_INTO + 4 * (what - 14)) - (vertex ? 0x400 : 0x800);
		Value *v = b.CreateAlignedLoad(i32, b.CreateIntToPtr(b.CreateAdd(table(), b.getInt64(at)), PointerType::get(ctx, 4)), Align(4));
		v = what == 12 ? b.CreateAnd(v, 0xffff) : what == 13 ? b.CreateBinaryIntrinsic(Intrinsic::umax, b.CreateLShr(v, 16), b.getInt32(1)) : v;
		return b.CreateZExtOrTrunc(v, t);
	};
	auto barycentrics = [&](unsigned argument, Type *t) {   // the weights of the primitive's first, second and third corner
		Value *i = b.CreateExtractElement(f->getArg(argument), uint64_t(0)), *j = b.CreateExtractElement(f->getArg(argument), 1);
		// The rasterizer turns a triangle's corners round as it likes: i and j are its second and third's, the first of ours is its `first`th
		// (RADV's lower_triangle).
		Value *w[3] = {b.CreateFSub(b.CreateFSub(ConstantFP::get(f32, 1.0), i), j), i, j};
		Value *lane = b.CreateIntrinsic(Intrinsic::amdgcn_mbcnt_lo, {}, {b.getInt32(-1), b.getInt32(0)});
		Value *first = b.CreateAnd(b.CreateLShr(f->getArg(kFirstCorner), b.CreateShl(b.CreateLShr(lane, 2), 1)), 3);
		Value *r = PoisonValue::get(v3f32);
		for (unsigned k = 0; k < 3; k++)
			r = b.CreateInsertElement(r, b.CreateSelect(b.CreateICmpEQ(first, b.getInt32(2)), w[(k + 2) % 3],
			                                            b.CreateSelect(b.CreateICmpEQ(first, b.getInt32(1)), w[(k + 1) % 3], w[k])), k);
		return b.CreateFPCast(r, t);
	};
	auto callAir = [&](Value *vid) {
		SmallVector<Value *, 4> args;
		for (unsigned k = 0; k < air->arg_size(); k++)
			args.push_back(from[k] >= 1000 ? throughHandles(k, static_cast<unsigned>(from[k] - 1000))
			               : from[k] >= 500 ? attribute(static_cast<unsigned>(from[k] - 500), vid, instanceId(),
			                                          air->getArg(k)->getType())
			               : from[k] == 0 ? b.CreateZExtOrTrunc(vid, air->getArg(k)->getType())   // uint or ushort
			               : from[k] == 1 ? b.CreateZExtOrTrunc(instanceId(), air->getArg(k)->getType())
			               : from[k] == 2 ? b.CreateZExtOrTrunc(f->getArg(kBaseInstance), air->getArg(k)->getType())
			               : from[k] == 7 ? b.CreateZExtOrTrunc(f->getArg(kFirstVertex), air->getArg(k)->getType())
			               : from[k] >= 400 && vars[static_cast<unsigned>(from[k] - 400)].pulled ? inValues[static_cast<unsigned>(from[k] - 400)]
			               : from[k] >= 400 ? fromVec4(inValues[static_cast<unsigned>(from[k] - 400)], air->getArg(k)->getType())
			               : from[k] == 3 ? fromVec4(fragPosition(), air->getArg(k)->getType())
			               : from[k] == 4 ? fromVec4(framebuffer(), air->getArg(k)->getType())
			               : from[k] == 5 ? b.CreateZExtOrTrunc(b.CreateFCmpOGT(f->getArg(kFrontFace), ConstantFP::get(f32, 0.0)), air->getArg(k)->getType())
			               : from[k] == 6 && !samples ? Constant::getNullValue(air->getArg(k)->getType())
			               : from[k] == 6 ? b.CreateZExtOrTrunc(b.CreateAnd(b.CreateLShr(f->getArg(kAncillary), 8), 15), air->getArg(k)->getType())
			               : from[k] == 8 ? b.CreateZExtOrTrunc(f->getArg(kCoverage), air->getArg(k)->getType())
			               : from[k] == 9 ? b.CreateZExtOrTrunc(patchIs, air->getArg(k)->getType())
			               : from[k] == 10 ? patchPlace(air->getArg(k)->getType())
			               : from[k] == 11 ? patchHandle()
			               : from[k] >= 12 && from[k] <= 15 ? ofView(from[k], air->getArg(k)->getType())
			               : from[k] == 32 ? b.CreateZExtOrTrunc(b.CreateIntrinsic(Intrinsic::amdgcn_mbcnt_lo, {}, {b.getInt32(-1), b.getInt32(0)}), air->getArg(k)->getType())
			               : from[k] == 33 ? b.CreateZExtOrTrunc(b.CreateAnd(b.CreateIntrinsic(Intrinsic::amdgcn_mbcnt_lo, {}, {b.getInt32(-1), b.getInt32(0)}), 3), air->getArg(k)->getType())
			               : from[k] == 34 ? ConstantInt::get(air->getArg(k)->getType(), 32)
			               : from[k] >= 16 && from[k] < 32 ? barycentrics(static_cast<unsigned>(from[k] - 16), air->getArg(k)->getType())
			               : from[k] >= 300 ? resource(k, RDNA4_MTLC_TABLE_SAMPLERS + 16 * static_cast<unsigned>(from[k] - 300), 16)
			               : from[k] >= 200 ? resource(k, RDNA4_MTLC_TEXTURE_AT(static_cast<unsigned>(from[k] - 200)), 32)
			               : from[k] >= 100 ? buffer(static_cast<unsigned>(from[k] - 100), air->getArg(k)->getType())
			                              : PoisonValue::get(air->getArg(k)->getType()));
		for (int k = 0; k < 2; k++)
			if (const int at = placeArgument[k]; at >= 0)
				args[static_cast<unsigned>(at)] = b.CreateAdd(args[static_cast<unsigned>(at)], ofView(14 + k, air->getArg(static_cast<unsigned>(at))->getType()));
		return b.CreateCall(air, args);
	};
	auto exportF32 = [&](unsigned target, Value *v4, bool vm, bool done = true) {
		Value *c[4];
		for (unsigned k = 0; k < 4; k++)
			c[k] = b.CreateExtractElement(v4, k);
		b.CreateIntrinsic(Intrinsic::amdgcn_exp, {f32}, {b.getInt32(target), b.getInt32(15), c[0], c[1], c[2], c[3], b.getInt1(done), b.getInt1(vm)});
	};
	auto literal = [&](uint32_t marker) {   // s_mov_b32 with the marker as its literal, for the host to patch
		InlineAsm *mov = InlineAsm::get(FunctionType::get(i32, false), "s_mov_b32 $0, " + std::to_string(marker), "=s", true);
		return b.CreateCall(mov);
	};
	// A colour: as halves, packed two to a word, when the host's literal says so for this target, else as floats. Halves are cut short (as
	// Mesa's, and as an M5 stores them in a target of halves), or rounded for a normalised target, which came out darker than an M5's. The
	// card blends 8 and 8_8 targets right only from halves (issue 136), and takes a target of 32 bits a pixel or less faster from them. Both
	// sources of dual-source blending (targets 21 and 22) as the first target; from floats the alpha's equation went to the green or nowhere.
	// Those in whole-quad mode, as ACO: a pixel whose neighbour is not covered has half of its values in that one's lane.
	Value *halves = nullptr, *even = nullptr;
	auto exportColour = [&](unsigned target, Value *v4, bool last) {
		BasicBlock *asEven = BasicBlock::Create(ctx, "even", f), *notEven = BasicBlock::Create(ctx, "not_even", f);
		BasicBlock *asHalves = BasicBlock::Create(ctx, "halves", f), *asFloats = BasicBlock::Create(ctx, "floats", f), *after = BasicBlock::Create(ctx, "exported", f);
		halves = halves ?: literal(RDNA4_MTLC_HALF_EXPORTS), even = even ?: literal(RDNA4_MTLC_EVEN_EXPORTS);
		auto everyLane = [&](Value *x) -> Value * { return target < 21 ? x : b.CreateIntrinsic(Intrinsic::amdgcn_wqm, {f32}, {x}); };
		for (unsigned k = 0; k < 4 && target >= 21; k++)
			v4 = b.CreateInsertElement(v4, everyLane(b.CreateExtractElement(v4, k)), k);
		auto when = [&](Value *targets, BasicBlock *yes, BasicBlock *no) {
			b.CreateCondBr(b.CreateICmpNE(b.CreateAnd(targets, target < 21 ? 1u << target : 1u), b.getInt32(0)), yes, no);
		};
		auto exportHalves = [&](BasicBlock *here, function_ref<Value *(Value *)> pack) {   // two floats as two halves
			b.SetInsertPoint(here);
			Value *two[2], *undef = PoisonValue::get(f32);
			for (int k = 0; k < 2; k++)
				two[k] = everyLane(b.CreateBitCast(pack(b.CreateShuffleVector(v4, {2 * k, 2 * k + 1})), f32));
			b.CreateIntrinsic(Intrinsic::amdgcn_exp, {f32}, {b.getInt32(target), b.getInt32(3), two[0], two[1], undef, undef, b.getInt1(last), b.getInt1(last)});
			b.CreateBr(after);
		};
		when(even, asEven, notEven);
		exportHalves(asEven, [&](Value *v) { return b.CreateFPTrunc(v, FixedVectorType::get(b.getHalfTy(), 2)); });
		b.SetInsertPoint(notEven);
		when(halves, asHalves, asFloats);
		exportHalves(asHalves, [&](Value *v) {
			return b.CreateIntrinsic(Intrinsic::amdgcn_cvt_pkrtz, {}, {b.CreateExtractElement(v, uint64_t(0)), b.CreateExtractElement(v, 1)});
		});
		b.SetInsertPoint(asFloats);
		exportF32(target, v4, last, last);
		b.CreateBr(after);
		b.SetInsertPoint(after);
	};
	if (vertex) {
		b.CreateIntrinsic(Intrinsic::amdgcn_init_exec, {}, {b.getInt64(-1)});
		Value *lane = b.CreateIntrinsic(Intrinsic::amdgcn_mbcnt_lo, {}, {b.getInt32(-1), b.getInt32(0)});
		Value *info = f->getArg(kInfo), *vertices = b.CreateAnd(info, 255);
		BasicBlock *entry = b.GetInsertBlock(), *pos = BasicBlock::Create(ctx, "pos", f), *afterPos = BasicBlock::Create(ctx, "after_pos", f);
		BasicBlock *prim = BasicBlock::Create(ctx, "prim", f), *afterPrim = BasicBlock::Create(ctx, "after_prim", f);
		BasicBlock *done = BasicBlock::Create(ctx, "done", f);
		auto toRing = [&](const std::vector<Value *> &values, unsigned slot) {   // to the attribute ring, a lane's from slot `slot` on
			Value *rsrc = PoisonValue::get(FixedVectorType::get(i32, 4));
			Value *dw[4] = {literal(0xc01a0001u), literal(0xc01a0002u), literal(0xc01a0003u), b.getInt32(0x0043ffac)};   // dword3 as nggcol.s
			for (unsigned k = 0; k < 4; k++)
				rsrc = b.CreateInsertElement(rsrc, dw[k], k);
			Value *thread = b.CreateIntrinsic(Intrinsic::amdgcn_mbcnt_lo, {}, {b.getInt32(-1), b.CreateShl(b.CreateAnd(b.CreateLShr(info, 24), 15), 5)});
			Value *soffset = b.CreateShl(b.CreateAnd(f->getArg(kAttrOffset), 0x7fff), 9);
			for (unsigned n = 0; n < values.size(); n++)   // slot n at offset 16 n, scope device
				b.CreateIntrinsic(Intrinsic::amdgcn_struct_buffer_store, {v4f32}, {values[n], rsrc, thread, b.getInt32(16 * (slot + n)), soffset, b.getInt32(2 << 3)});
		};
		b.CreateCondBr(b.CreateICmpULT(lane, vertices), pos, afterPos);
		b.SetInsertPoint(pos);
		Value *vid = b.CreateAdd(f->getArg(kVertexId), f->getArg(kFirstVertex)), *patchPlaceIs = nullptr;
		if (controlPoints)
			if (const std::string why = defineControlPoints(); !why.empty())
				return why;
		if (patch) {   // which patch of the draw's and which point of it: {the patch's first point, the patch, the instance, its place in the draw}, {u, v}
			auto at = [&](uint64_t list, Value *n, uint64_t bytes, Type *t) {
				Value *address = b.CreateAdd(ofPatches(list, b.getInt64Ty()), b.CreateMul(b.CreateZExt(n, b.getInt64Ty()), b.getInt64(bytes)));
				return b.CreateAlignedLoad(t, b.CreateIntToPtr(address, PointerType::get(ctx, 1)), Align(4));
			};
			Value *record = at(24, b.CreateLShr(vid, RDNA4_MTLC_PATCH_POINT_BITS), 16, FixedVectorType::get(i32, 4));
			Value *point = b.CreateAnd(vid, (1u << RDNA4_MTLC_PATCH_POINT_BITS) - 1);
			patchIs = b.CreateExtractElement(record, 1), ofInstance = b.CreateExtractElement(record, 2);
			patchPlaceIs = b.CreateExtractElement(record, 3);
			uv = at(16, b.CreateAdd(b.CreateExtractElement(record, uint64_t(0)), point), 8, FixedVectorType::get(f32, 2));
		}
		Value *r = callAir(vid);
		if (noPosition)
			r = ConstantVector::get({ConstantFP::get(f32, 2.0), ConstantFP::get(f32, 2.0), ConstantFP::get(f32, 2.0), ConstantFP::get(f32, 1.0)});
		Value *p = r->getType()->isStructTy() ? b.CreateExtractValue(r, static_cast<unsigned>(position)) : r;
		Value *indices = b.getInt32(0);   // the layer | the viewport << 16, each less the host's first
		for (const auto &[member, slot] : {std::pair<int, uint32_t>{layerMember, RDNA4_MTLC_TABLE_LAYER}, {viewportMember, RDNA4_MTLC_TABLE_VIEWPORT}}) {
			if (member < 0)
				continue;
			// of another layer or viewport than the host's: outside the view (x, y, z = 2w)
			Value *at = b.CreateIntToPtr(b.CreateAdd(table(), b.getInt64(slot)), PointerType::get(ctx, 4));
			Value *drawn = b.CreateAlignedLoad(b.getInt32Ty(), at, Align(4));
			Value *mine = b.CreateZExtOrTrunc(b.CreateExtractValue(r, static_cast<unsigned>(member)), b.getInt32Ty());
			mine = b.CreateSub(mine, b.CreateAnd(drawn, 0xffff));
			Value *inside = b.CreateICmpULT(mine, b.CreateLShr(drawn, 16)), *other = b.CreateAnd(b.CreateICmpNE(drawn, b.getInt32(0)), b.CreateNot(inside));
			mine = b.CreateSelect(inside, mine, b.getInt32(0));
			indices = b.CreateOr(indices, member == viewportMember ? b.CreateShl(mine, 16) : mine);
			Value *w = b.CreateExtractElement(p, 3), *away = b.CreateFMul(w, ConstantFP::get(b.getFloatTy(), 2.0));
			Value *outside = b.CreateInsertElement(b.CreateVectorSplat(4, away), w, 3);
			p = b.CreateSelect(other, outside, p);
		}
		std::vector<Value *> positions {p};   // pos0, then those there are of: the point size and the indices, clip distances 0-3, 4-7
		if (pointSizeMember >= 0) {   // x: a point's diameter in pixels
			Value *size = b.CreateFPExt(b.CreateExtractValue(r, static_cast<unsigned>(pointSizeMember)), b.getFloatTy());
			positions.push_back(b.CreateInsertElement(ConstantAggregateZero::get(v4f32), size, uint64_t(0)));
		}
		if (exportsIndices) {   // z: the layer in bits 0-10, the viewport in bits 16-19 (Mesa's ac_nir_export_position, gfx9+)
			if (pointSizeMember < 0)
				positions.push_back(ConstantAggregateZero::get(v4f32));
			positions.back() = b.CreateInsertElement(positions.back(), b.CreateBitCast(indices, b.getFloatTy()), 2);
		}
		if (clipMember >= 0) {
			Value *all = b.CreateExtractValue(r, static_cast<unsigned>(clipMember));
			clipDistances = all->getType()->isArrayTy() ? static_cast<unsigned>(all->getType()->getArrayNumElements()) : 1;
			for (unsigned k = 0; k < clipDistances; k++) {
				if (k % 4 == 0)
					positions.push_back(ConstantAggregateZero::get(v4f32));
				Value *distance = all->getType()->isArrayTy() ? b.CreateExtractValue(all, k) : all;
				positions.back() = b.CreateInsertElement(positions.back(), distance, uint64_t(k % 4));
			}
		}
		for (unsigned k = 0; k < positions.size(); k++)
			exportF32(12 + k, positions[k], false, k + 1 == positions.size());
		std::vector<Value *> values;
		for (const Var &v : vars)
			values.push_back(toVec4(v.primitive ? patchPlaceIs : b.CreateExtractValue(r, v.index)));
		pos = b.GetInsertBlock();   // (an attribute may have made more blocks)
		b.CreateBr(afterPos);
		b.SetInsertPoint(afterPos);
		for (Value *&v : values) {   // the padding lanes store zeros
			PHINode *phi = b.CreatePHI(v4f32, 2);
			phi->addIncoming(v, pos);
			phi->addIncoming(Constant::getNullValue(v4f32), entry);
			v = phi;
		}
		b.CreateCondBr(b.CreateICmpULT(lane, b.CreateAnd(b.CreateLShr(info, 8), 255)), prim, afterPrim);
		b.SetInsertPoint(prim);
		Value *undef = PoisonValue::get(i32);
		b.CreateIntrinsic(Intrinsic::amdgcn_exp, {i32}, {b.getInt32(20), b.getInt32(1), f->getArg(kPrim), undef, undef, undef, b.getTrue(), b.getFalse()});
		b.CreateBr(afterPrim);
		b.SetInsertPoint(afterPrim);
		if (values.empty()) {
			b.CreateBr(done);
		} else {   // lanes [0, (vertices + 7) & ~7): whole vec4s in groups of 8 lanes (nggcol.s)
			BasicBlock *store = BasicBlock::Create(ctx, "store", f, done);
			b.CreateCondBr(b.CreateICmpULT(lane, b.CreateAnd(b.CreateAdd(vertices, b.getInt32(7)), b.getInt32(~7u))), store, done);
			b.SetInsertPoint(store);
			toRing(values, 0);
			b.CreateBr(done);
		}
		b.SetInsertPoint(done);
		if (primitiveId && !patch) {   // each primitive's number (v1) into the slot after the vertices' values, of which the hardware has one at least
			BasicBlock *store = BasicBlock::Create(ctx, "store_primitive", f), *end = BasicBlock::Create(ctx, "end", f);
			Value *primitives = b.CreateAnd(b.CreateLShr(info, 8), 255);
			b.CreateCondBr(b.CreateICmpULT(lane, b.CreateAnd(b.CreateAdd(primitives, b.getInt32(7)), b.getInt32(~7u))), store, end);
			b.SetInsertPoint(store);
			Value *number = b.CreateBitCast(f->getArg(kPrim + 1), f32);
			toRing({b.CreateInsertElement(ConstantAggregateZero::get(v4f32), number, uint64_t(0))}, std::max<unsigned>(static_cast<unsigned>(values.size()), 1));
			b.CreateBr(end);
			b.SetInsertPoint(end);
		}
	} else {
		for (unsigned n = 0; n < vars.size(); n++) {   // input n's used components: P0 + P10 * i + P20 * j (pscol.s), or P0 if flat
			if (vars[n].pulled) {   // what its calls need (lowerInterpolants)
				const bool linear = vars[n].bary == 8;
				Value *centre = f->getArg(vars[n].bary), *centroid = f->getArg(vars[n].bary + 1), *words[kPulledWords];
				for (unsigned c = 0; c < 4; c++)
					words[c] = b.CreateIntrinsic(Intrinsic::amdgcn_lds_param_load, {}, {b.getInt32(c), b.getInt32(n), f->getArg(kPrimMask)});
				for (unsigned c = 0; c < 2; c++)
					words[4 + c] = b.CreateExtractElement(centre, c), words[6 + c] = b.CreateExtractElement(centroid, c);
				for (unsigned c = 0; c < 3; c++)   // i / w, j / w and 1 / w
					words[8 + c] = !linear ? b.CreateExtractElement(f->getArg(kPull), c) : c < 2 ? words[4 + c] : ConstantFP::get(f32, 1.0);
				Value *all = PoisonValue::get(ArrayType::get(f32, kPulledWords));
				for (unsigned c = 0; c < kPulledWords; c++)
					all = b.CreateInsertValue(all, words[c], c);
				inValues.push_back(all);
				continue;
			}
			Value *v = PoisonValue::get(v4f32);
			for (unsigned c = 0; c < components(air->getArg(vars[n].index)->getType()); c++) {
				Value *p = b.CreateIntrinsic(Intrinsic::amdgcn_lds_param_load, {}, {b.getInt32(c), b.getInt32(n), f->getArg(kPrimMask)});
				Value *x;
				if (vars[n].flat) {   // quad lane 0 holds P0 (DPP quad_perm 0, 0, 0, 0), in whole-quad mode as ACO: lane 0 can be uncovered
					Value *mov = b.CreateIntrinsic(Intrinsic::amdgcn_update_dpp, {i32}, {PoisonValue::get(i32), b.CreateBitCast(p, i32), b.getInt32(0),
					                                                                     b.getInt32(15), b.getInt32(15), b.getFalse()});
					x = b.CreateBitCast(b.CreateIntrinsic(Intrinsic::amdgcn_wqm, {i32}, {mov}), f32);
				} else {
					Value *bary = f->getArg(vars[n].bary), *i = b.CreateExtractElement(bary, uint64_t(0)), *j = b.CreateExtractElement(bary, 1);
					x = b.CreateIntrinsic(Intrinsic::amdgcn_interp_inreg_p2, {}, {p, j, b.CreateIntrinsic(Intrinsic::amdgcn_interp_inreg_p10, {}, {p, i, p})});
					x = b.CreateIntrinsic(Intrinsic::amdgcn_wqm, {f32}, {x});   // in whole-quad mode too, as ACO
				}
				v = b.CreateInsertElement(v, x, c);
			}
			inValues.push_back(v);
		}
		// Raster order groups, as RADV's fragment shader interlock on gfx12 (ACO's pops_await_overlapped_waves). With DB_SHADER_CONTROL's
		// PRIMITIVE_ORDERED_PIXEL_SHADER a wave may export once the earlier waves that cover one of its pixels have made their `done`
		// export: s_wait_event waits for that, and this wave's own `done` export lets the next one in. No wave waits for a later one, and
		// every way out of the shader makes that export, a discard's too. As translated it waits for nothing: a host that does not set the
		// draw up for it (the PV host: no export format for a shader without a colour) could wait forever. Around the section fences of the
		// device's scope: the earlier waves' writes read from L2 (each CU has its own L0), this wave's there before it exports. A wave whose
		// lanes are all discarded exports from the discard, so a fence before each. The groups' numbers would only let a later group start
		// sooner. ponytail: the whole function is the section; from the first access of a group on when overdraw's cost shows.
		const SyncScope::ID agent = ctx.getOrInsertSyncScopeID("agent");
		if (ordered) {
			SmallVector<CallInst *, 4> discards;
			for (Function &fn : m)
				for (Instruction &i : instructions(fn))
					if (auto *c = dyn_cast<CallInst>(&i); c && c->getCalledFunction() && c->getCalledFunction()->getName().starts_with("air.") &&
					                                      c->getCalledFunction()->getName().ends_with("discard_fragment"))
						discards.push_back(c);
			for (CallInst *c : discards)
				new FenceInst(ctx, AtomicOrdering::Release, agent, c->getIterator());
			b.CreateIntrinsic(Intrinsic::amdgcn_s_wait_event, {}, {b.getInt16(0)});
			b.CreateFence(AtomicOrdering::Acquire, agent);
		}
		Value *colour = callAir(nullptr);
		if (ordered)
			b.CreateFence(AtomicOrdering::Release, agent);
		Value *mask = maskMember >= 0 ? b.CreateExtractValue(colour, static_cast<unsigned>(maskMember)) : nullptr;
		if (mask && !samples) {   // ponytail: for the PV host only as "none": a pixel whose mask is 0 is discarded, the others write every sample
			b.CreateIntrinsic(Intrinsic::amdgcn_kill, {}, {b.CreateICmpNE(mask, b.getInt32(0))});
			mask = nullptr;
		}
		Value *stencil = stencilMember >= 0 ? b.CreateBitCast(b.CreateAnd(b.CreateZExtOrTrunc(b.CreateExtractValue(colour, static_cast<unsigned>(stencilMember)), i32), 255), f32) : nullptr;
		// mrtz: the depth in x, the stencil in y, the sample mask in z, and where there is a colour its alpha in w, which alpha to coverage takes from there
		// when there is such an export (gfx11+, RADV's alpha_to_coverage_via_mrtz)
		auto exportDepth = [&](int depth, Value *alpha, bool done) {
			Value *undef = PoisonValue::get(f32);
			b.CreateIntrinsic(Intrinsic::amdgcn_exp, {f32},
			                  {b.getInt32(8), b.getInt32((depth >= 0 ? 1 : 0) | (stencil ? 2 : 0) | (mask ? 4 : 0) | (alpha ? 8 : 0)),
			                   depth >= 0 ? b.CreateExtractValue(colour, static_cast<unsigned>(depth)) : undef, stencil ? stencil : undef, mask ? b.CreateBitCast(mask, f32) : undef,
			                   alpha ? alpha : undef, b.getInt1(done), b.getTrue()});
		};
		if (noColour) {   // no colour (it writes textures, say): an mrt0 export with no channels ends the shader (gfx11+ has no null
			Value *undef = PoisonValue::get(f32);   // target; the host sets SPI_SHADER_COL_FORMAT to none), or the depth's mrtz export
			if (depthMember >= 0 || stencil || mask)
				exportDepth(depthMember, nullptr, true);
			else
				b.CreateIntrinsic(Intrinsic::amdgcn_exp, {f32}, {b.getInt32(0), b.getInt32(0), undef, undef, undef, undef, b.getTrue(), b.getTrue()});
		} else {
			Value *out = colour->getType()->isStructTy() ? toVec4(b.CreateExtractValue(colour, colourMember), static_cast<int>(colourMember)) : toVec4(colour, 0);
			if (!colour->getType()->isStructTy() || static_cast<unsigned>(depthMember) == colourMember)
				depthMember = -1;
			Value *alpha = b.CreateExtractElement(out, 3);   // the first colour's, for alpha to coverage, whichever attachment is drawn
			// alpha to one, after alpha to coverage took the shader's: attachment 0's only, and not its second source's (the M5's). An
			// integer's fourth component is no alpha
			Type *t = colour->getType()->isStructTy() ? cast<StructType>(colour->getType())->getElementType(colourMember) : colour->getType();
			if (alphaToOne && attachment == 0 && !t->isIntOrIntVectorTy())
				out = b.CreateInsertElement(out, ConstantFP::get(f32, 1.0), uint64_t(3));
			if (writes) {   // the attachment the host draws into, from the table
				Value *at = b.CreateIntToPtr(b.CreateAdd(table(), b.getInt64(RDNA4_MTLC_TABLE_ATTACHMENT)), PointerType::get(ctx, 4));
				Value *sel = b.CreateAlignedLoad(i32, at, Align(4));
				for (unsigned n = 0; n < 8; n++)
					if ((writes >> n & 1) && static_cast<unsigned>(memberOf[n]) != colourMember)
						out = b.CreateSelect(b.CreateICmpEQ(sel, b.getInt32(n)),
						                     toVec4(b.CreateExtractValue(colour, static_cast<unsigned>(memberOf[n])), memberOf[n]), out);
			}
			{   // alpha to coverage, one sample a pixel: kept when the table's flag is 0 or the alpha is more than 0.5 (bit 0; the M5's)
				Value *at = b.CreateIntToPtr(b.CreateAdd(table(), b.getInt64(RDNA4_MTLC_TABLE_ALPHA_TO_COVERAGE)), PointerType::get(ctx, 4));
				Value *on = b.CreateICmpNE(b.CreateAnd(b.CreateAlignedLoad(i32, at, Align(4)), 1), b.getInt32(0));
				b.CreateIntrinsic(Intrinsic::amdgcn_kill, {}, {b.CreateOr(b.CreateNot(on), b.CreateFCmpOGT(alpha, ConstantFP::get(f32, 0.5)))});
			}
			// (behind that discard: a pixel it drops writes no depth, stencil or sample mask either)
			if (depthMember >= 0 || stencil || mask || alphaInZ)
				exportDepth(depthMember, samples ? alpha : nullptr, false);
			if (dualMember >= 0 && colour->getType()->isStructTy()) {
				// Both sources to the dual-source targets (21, 22), swizzled as gfx11+ wants them: Mesa's ac_build_dual_src_blend_swizzle (the
				// first source's odd and even lanes swapped, the even lanes swapped between the sources, the first's lanes swapped back)
				Value *second = toVec4(b.CreateExtractValue(colour, static_cast<unsigned>(dualMember)));
				Value *lane = b.CreateIntrinsic(Intrinsic::amdgcn_mbcnt_hi, {}, {b.getInt32(-1), b.CreateIntrinsic(Intrinsic::amdgcn_mbcnt_lo, {}, {b.getInt32(-1), b.getInt32(0)})});
				Value *even = b.CreateICmpEQ(b.CreateAnd(lane, 1), b.getInt32(0));
				auto swapPairs = [&](Value *v) { return b.CreateIntrinsic(Intrinsic::amdgcn_mov_dpp8, {i32}, {v, b.getInt32(0xde54c1)}); };
				Value *first = PoisonValue::get(v4f32), *other = first;
				for (unsigned k = 0; k < 4; k++) {
					Value *s0 = swapPairs(b.CreateBitCast(b.CreateExtractElement(out, k), i32)), *s1 = b.CreateBitCast(b.CreateExtractElement(second, k), i32);
					Value *t0 = s0;
					s0 = b.CreateSelect(even, s1, s0);
					s1 = b.CreateSelect(even, t0, s1);
					first = b.CreateInsertElement(first, b.CreateBitCast(swapPairs(s0), f32), k);
					other = b.CreateInsertElement(other, b.CreateBitCast(s1, f32), k);
				}
				exportColour(21, first, false);
				exportColour(22, other, true);
			} else if (together) {   // mrt0 .. mrtn-1; done and the valid mask on the last only
				const unsigned targets = __builtin_popcount(together);
				for (unsigned n = 0; n < targets; n++)
					exportColour(n, !n ? out : several >> n & 1 ? toVec4(b.CreateExtractValue(colour, static_cast<unsigned>(memberOf[n])), memberOf[n])
					                                            : Constant::getNullValue(v4f32), n + 1 == targets);
			} else {
				exportColour(0, out, true);   // mrt0 (missing components 0, alpha 1)
			}
		}
	}
	b.CreateRetVoid();

	SmallVector<char, 0> object;
	bool localArrays = false;
	// Levels through the host's level table for textures 0-30; a shader that reads textures through handles (31-127, or an array across
	// the ranges) has no level T#s for them: it samples every explicit LOD at its texture's level 0, as kernels do (before, refused).
	// (the native driver's T# has every level: the card samples the LOD itself, with the sampler's own filters)
	gLevelTables = !getenv("RDNA4_DRAW_SCRATCH") && !(texturesRead & RDNA4_MTLC_TXRD_HANDLES) && (gHighLevels || !(texturesRead >> 16));
	gTableArg = kTable;
	// The null-load guard on every vertex stage, and on fragment stages up to a size: it adds instructions to each load, and a fragment shader
	// of WindowServer's (Xgc) grew from 489944 to 546520 bytes with it, past the 523264 the pixel shader's slot holds
	// (RDNA4_TRI_CODE_BYTES - RDNA4_TRI_PS_OFFSET - the padding); the driver failed the pipeline and Core Animation aborted WindowServer at
	// every start (2026-12-06). Small fragment shaders keep it: a build that guarded vertex stages only hung on Home Assistant's map page.
	unsigned fragmentCap = 20000;   // IR instructions after inlining; Xgc has 30120
	if (const char *e = getenv("RDNA4_AIR2AMDGPU_FRAGCAP"))
		fragmentCap = static_cast<unsigned>(strtoul(e, nullptr, 10));
	// A guarded shader that comes out near its slot's size (130048 bytes of vertex code, 523264 of fragment code), or with a local array in
	// scratch (the guard's instructions can take a loop past what LLVM unrolls, which leaves the array's indices to run time: vkQuake's MD5
	// vertex shader), is compiled again without the guard, from a copy made before the first compile: the guard must never be what keeps a
	// shader from drawing.
	const std::string entryName = f->getName().str(), airName = air->getName().str();
	std::unique_ptr<Module> pristine;
	if (!getenv("RDNA4_AIR2AMDGPU_NOGUARD"))
		pristine = CloneModule(m);
	bool guarded = false;
	if (std::string why = compile(m, f, air, true, object, &localArrays, kTable, vertex ? ~0u : fragmentCap, &guarded); !why.empty())
		return why;
	const bool tooLong = guarded && object.size() > (vertex ? 100000u : 480000u);
	const bool arrayInScratch = guarded && !tooLong && localArrays && shaderScratch(object);
	if (tooLong || arrayInScratch) {
		if (getenv("RDNA4_AIR2AMDGPU_GUARDLOG")) {
			if (tooLong)
				errs() << "guard: " << object.size() << " bytes with it, too near the slot: compiled again without\n";
			else
				errs() << "guard: a local array in scratch with it: compiled again without\n";
		}
		Function *pf = pristine->getFunction(entryName), *pa = pristine->getFunction(airName);
		if (!pf || !pa)
			return "the unguarded copy of the shader has lost its functions";
		object.clear();
		localArrays = false;
		if (std::string why = compile(*pristine, pf, pa, true, object, &localArrays); !why.empty())
			return why;
	}
	// The code and the registers LLVM chose (PAL metadata: amdpal.pipelines[0].registers, register number -> value).
	auto obj = object::ObjectFile::createObjectFile(MemoryBufferRef(StringRef(object.data(), object.size()), "shader"));
	auto *elf = obj ? dyn_cast<object::ELF64LEObjectFile>(obj->get()) : nullptr;
	if (!elf) {
		if (!obj)
			consumeError(obj.takeError());
		return "the shader object cannot be read";
	}
	StringRef code;
	for (const object::SectionRef &sec : elf->sections()) {
		auto name = sec.getName();
		if (name && *name == ".text") {
			if (sec.relocations().begin() != sec.relocations().end())
				return "the shader needs relocations";
			if (auto c = sec.getContents())
				code = *c;
		}
	}
	for (const object::SymbolRef &sym : elf->symbols())
		if (auto name = sym.getName(); name && *name == f->getName())
			if (auto v = sym.getValue(); !v || *v != 0)
				return "the shader's entry is not at the start of its code";
	uint32_t regs[5] = {};   // RSRC1, RSRC2, SPI_PS_INPUT_ENA, SPI_PS_INPUT_ADDR, SPI_PS_IN_CONTROL (PS_W32_EN, bit 15)
	const uint64_t scratch = shaderScratch(object);   // the bytes of scratch a lane of its stages reserves
	const uint64_t want[5] = {vertex ? 0x2c8au : 0x2c0au, vertex ? 0x2c8bu : 0x2c0bu, 0xa1b3, 0xa1b4, 0xa1b6};
	const auto &ef = elf->getELFFile();
	if (auto shdrs = ef.sections())
		for (const auto &sh : *shdrs) {
			if (sh.sh_type != ELF::SHT_NOTE)
				continue;
			Error err = Error::success();
			for (const auto &note : ef.notes(sh, err)) {
				msgpack::Document doc;
				if (note.getName() != "AMDGPU" || note.getType() != ELF::NT_AMDGPU_METADATA || !doc.readFromBlob(toStringRef(note.getDesc(4)), false))
					continue;
				msgpack::DocNode &pipes = doc.getRoot().getMap(true)["amdpal.pipelines"];
				if (!pipes.isArray() || pipes.getArray().size() < 1)
					continue;
				for (auto &kv : pipes.getArray()[0].getMap(true)[".registers"].getMap(true))
					for (unsigned k = 0; k < 5; k++)
						if (kv.first.getKind() == msgpack::Type::UInt && kv.first.getUInt() == want[k])
								regs[k] = static_cast<uint32_t>(kv.second.getUInt());
			}
			consumeError(std::move(err));
		}
	if (code.empty() || !regs[0])
		return "no code or no register values in the shader object";
	if (!vertex && !f->getArg(kFirstCorner)->use_empty())
		regs[0] |= 1u << 27;   // SPI_SHADER_PGM_RSRC1_PS.LOAD_PROVOKING_VTX
	if (f->hasFnAttribute("rdna4-ray-stack"))
		regs[1] |= RDNA4_MTLC_RAY_STACK_BYTES / 1024 << 8;   // SPI_SHADER_PGM_RSRC2_PS.EXTRA_LDS_SIZE: 1 KiB each
	// (the native driver's draws have a scratch ring, the paravirtual host's have none)
	if (localArrays && scratch > (getenv("RDNA4_DRAW_SCRATCH") ? RDNA4_MTLC_DRAW_SCRATCH : 0u))
		return "the shader needs " + std::to_string(scratch) + " bytes of scratch memory (a local array not kept in registers)";
	if (f->hasFnAttribute("rdna4-levels") && (texturesRead & RDNA4_MTLC_TXRD_HANDLES))
		return "explicit LODs with textures through handles: their levels have no T#s";
	const uint32_t head[8] = {0x58464752 /* "RGFX" */, vertex ? 1u : 2u, static_cast<uint32_t>(code.size()), regs[0], regs[1], regs[2], regs[3],
	                          static_cast<uint32_t>(vars.size()) | (highAttributes ? 1u << 24 : 0) | writes << 20 | (attachment > 0 ? static_cast<uint32_t>(attachment) << 28 : 0) |
	                          (noColour ? 1u << 31 : 0) | (f->hasFnAttribute("rdna4-levels") ? 1u << 16 : 0) | (dualMember >= 0 || layerMember >= 0 ? 1u << 18 : 0) |
	                          (viewportMember >= 0 ? 1u << 29 : 0) | (pointSizeMember >= 0 ? 1u << 30 : 0) | clipDistances << 20 | (depthMember >= 0 ? 1u << 19 : 0) |
	                          (writesThroughPointer || (!vertex && written) || writesTexture || readsFramebuffer || ordered ? 1u << 17 : 0)};
	out.hsaco.assign(reinterpret_cast<const char *>(head), sizeof(head));
	out.hsaco += code.str();
	if (exportsIndices)   // bit 19 of the last word, a fragment stage's depth
		out.hsaco[30] |= 8;
	for (const Var &v : vars) {
		const uint32_t entry[2] = {v.hash, (v.flat ? 1u : 0u) | (v.sprite ? 2u : 0u) | (v.primitive ? 4u : 0u)};
		out.hsaco.append(reinterpret_cast<const char *>(entry), sizeof(entry));
	}
	// after the values: {"TXRD", u32 the textures it uses}: the native device copies or waits for those only (a texture left bound from an
	// earlier draw, Core Animation's own target, cost a copy of it a draw, 2026-11-20); the PV host reads up to the values only
	const uint32_t reads[2] = {0x44525854 /* "TXRD" */, texturesRead};
	out.hsaco.append(reinterpret_cast<const char *>(reads), sizeof(reads));
	if (!vertex && writesTexture) {
		const uint32_t tag = 0x52575854;   // "TXWR": writable fragment texture arguments, including arrays and handle slots
		out.hsaco.append(reinterpret_cast<const char *>(&tag), sizeof(tag));
		out.hsaco.append(reinterpret_cast<const char *>(fragmentWrites), sizeof(fragmentWrites));
	}
	if (posm[0])
		out.hsaco.append(reinterpret_cast<const char *>(posm), sizeof(posm));
	if (together) {
		const uint32_t exported[2] = {0x5354524d /* "MRTS" */, together};
		out.hsaco.append(reinterpret_cast<const char *>(exported), sizeof(exported));
	}
	// then {"ARGR", u32 bytes, argumentText padded to 4 bytes}: the arguments for the native device's reflection (older drivers stop at POSM)
	std::string args = argumentText(inputs);
	args.resize((args.size() + 3) & ~size_t(3), '\0');
	const uint32_t argr[2] = {0x52475241 /* "ARGR" */, static_cast<uint32_t>(args.size())};
	out.hsaco.append(reinterpret_cast<const char *>(argr), sizeof(argr));
	out.hsaco += args;
	// for a shader that spills into scratch: {"SCRT", u32 the bytes of scratch a lane of its stages reserves}; the native device
	// refuses a draw whose lanes need more than its scratch ring holds
	if (scratch) {
		const uint32_t scrt[2] = {0x54524353 /* "SCRT" */, static_cast<uint32_t>(scratch)};
		out.hsaco.append(reinterpret_cast<const char *>(scrt), sizeof(scrt));
	}
	if (patch) {   // {"TESS", the corners of its patches | the control points it says they have << 8 (0: it does not say)}
		const uint32_t tess[2] = {0x53534554 /* "TESS" */, (mdString(patch, 1) == "quad" ? 4u : 3u) |
		                          (patch->getNumOperands() > 3 ? static_cast<uint32_t>(mdInt(patch, 3)) << 8 : 0)};
		out.hsaco.append(reinterpret_cast<const char *>(tess), sizeof(tess));
	}
	if (!vertex) {   // bit 0: its code is for waves of 64 pixels; 1: it never discards one, nor writes memory; 2: run for each sample; 3: exports a sample mask; 4: a stencil;
		// 5: exports alpha to coverage's alpha to MRTZ; 6: it discards pixels, but writes no memory; 7: [[early_fragment_tests]];
		// 8: it writes memory or a texture, through a pointer or a handle too
		const bool checked = getenv("RDNA4_AIR2AMDGPU_CHECK");   // (its reports are writes in the code)
		const bool stores = (f->hasFnAttribute("rdna4-writes") && !checked) || writesThroughPointer;
		const bool kills = f->hasFnAttribute("rdna4-kills"), aside = ordered || stores || maskMember >= 0;
		const bool keeps = !kills && !aside && !written && !writesTexture;
		bool early = false;
		for (unsigned k = 3; k < md->getNumOperands(); k++)
			early |= mdString(md, k) == "early_fragment_tests";
		const uint32_t psfl[2] = {0x4c465350 /* "PSFL" */,
		                          (regs[4] & 0x8000u ? 0u : 1u) | (keeps ? 2u : 0u) | (perSample ? 4u : 0u) | (maskMember >= 0 && samples ? 8u : 0u) | (stencilMember >= 0 ? 16u : 0u) |
		                          (alphaInZ && !noColour ? 32u : 0u) | (kills && !aside ? 64u : 0u) | (early ? 128u : 0u) | (stores ? 256u : 0u)};
		out.hsaco.append(reinterpret_cast<const char *>(psfl), sizeof(psfl));
	}
	if (ordered) {   // last: where its s_wait_event is, the one dword of that value (a literal like it: refused)
		uint32_t rogs[2] = {0x53474f52 /* "ROGS" */, 0}, found = 0;
		for (uint32_t at = 0; at < code.size() / 4; at++)
			if (support::endian::read32le(code.data() + 4 * at) == RDNA4_MTLC_WAIT_EVENT)
				rogs[1] = at, found++;
		if (found != 1)
			return "raster order groups: " + std::to_string(found) + " places in the code look like the wait";
		out.hsaco.append(reinterpret_cast<const char *>(rogs), sizeof(rogs));
	}
	out.buffers = 0;
	out.written = written;
	out.texturesWritten = 0;
	return "";
}

// A render pipeline's linked functions (src/gpubundle/driver/RDNA4MTLDevice.mm, its MTLLinkedFunctions): "RDLK", u32 count, then per entry
// {u32 name bytes, the name, u32 data bytes, AIR bitcode or a metallib}: the function to translate first, then the functions it calls through
// `X.MTL_VISIBLE_FN_REF` (RenderBox's custom shaders call their private `custom_fn` so: Tahoe's icons). An entry without a name
// is a dynamic library's whole module (linkLibraries). Empty when malformed.
struct LinkEntry { StringRef name, data; };

static std::vector<LinkEntry> linkEntries(StringRef in) {
	std::vector<LinkEntry> out;
	const uint64_t n = in.size() >= 8 ? le(in, 4, 4) : 0;
	size_t at = 8;
	for (uint64_t i = 0; i < n; i++) {
		LinkEntry e;
		for (StringRef *part : {&e.name, &e.data}) {
			const uint64_t bytes = at + 4 <= in.size() ? le(in, at, 4) : ~0ull;
			if (bytes > in.size() - at - 4)
				return {};
			*part = in.substr(at + 4, bytes);
			at += 4 + bytes;
		}
		out.push_back(e);
	}
	return out;
}

// Two types laid out alike, though perhaps two named structs (each linked module brings its own)
static bool sameShape(Type *a, Type *b) {
	return a == b || (a->getTypeID() == b->getTypeID() && (a->isStructTy() || a->isArrayTy() || a->isFunctionTy()) &&
	                  a->getNumContainedTypes() == b->getNumContainedTypes() &&
	                  (!a->isArrayTy() || a->getArrayNumElements() == b->getArrayNumElements()) &&
	                  std::equal(a->subtype_begin(), a->subtype_end(), b->subtype_begin(), sameShape));
}

// A table's first word's answer for an index: whether its tag is this translation's and the index below its size (undefined ones frozen)
static Value *tableHas(IRBuilder<> &b, Value *head, Value *index, uint32_t tag) {
	return b.CreateAnd(b.CreateICmpEQ(b.CreateLShr(head, 32), b.getInt64(tag)), b.CreateICmpULT(index, b.CreateAnd(head, b.getInt64(UINT32_MAX))));
}

// Where an intersection function table (src/kext/include/rdna4mtlc.h) has the address of its buffer `index`
static Value *tableBuffer(IRBuilder<> &b, Value *table, Value *index) {
	return b.CreateConstInBoundsGEP1_32(b.getInt64Ty(), b.CreateGEP(b.getInt64Ty(), table, b.CreateZExt(index, b.getInt64Ty())), 1);
}

// A shader's own look into a function table: its size, an intersection function table's buffers, setting one, and whether any table or
// acceleration structure is there: not at address 0 (an argument buffer's) or in the zeros of an unbound slot. "" or why not.
static std::string lowerTableAccess(CallInst *c) {
	const StringRef name = c->getCalledFunction()->getName().drop_front(4);
	IRBuilder<> b(c);
	Value *table = c->getArgOperand(0);
	if (name.starts_with("is_null_")) {
		Value *any = b.CreateIsNotNull(table);
		BasicBlock *before = c->getParent();
		Instruction *then = SplitBlockAndInsertIfThen(any, c, false);
		Value *empty = IRBuilder<>(then).CreateICmpEQ(IRBuilder<>(then).CreateLoad(b.getInt32Ty(), table), b.getInt32(0));
		b.SetInsertPoint(c);
		PHINode *null = b.CreatePHI(b.getInt1Ty(), 2);
		null->addIncoming(b.getTrue(), before);
		null->addIncoming(empty, then->getParent());
		c->replaceAllUsesWith(null);
	} else if (name == "get_size_intersection_function_table" || name == "get_size_visible_function_table")
		c->replaceAllUsesWith(b.CreateLoad(b.getInt32Ty(), table));
	else if (name.starts_with("get_buffer_"))
		c->replaceAllUsesWith(b.CreateIntToPtr(b.CreateLoad(b.getInt64Ty(), tableBuffer(b, table, c->getArgOperand(1))), c->getType()));
	else if (name.starts_with("set_buffer_"))
		b.CreateStore(b.CreatePtrToInt(c->getArgOperand(1), b.getInt64Ty()), tableBuffer(b, table, c->getArgOperand(2)));
	else
		return c->getCalledFunction()->getName().str() + " is not supported yet";
	c->eraseFromParent();
	return "";
}

// Intersections with an intersection function table, as Metal's own intersection_query (rayQueryCall): its walk stops at every box and every
// triangle or curve that is not opaque, and there the function the table has for it (src/kext/include/rdna4mtlc.h) says whether it is hit, in a
// switch as lowerFunctionTables'. `targets`: the linked functions by their numbers.
static std::string lowerIntersectionTables(Module &m, ArrayRef<std::pair<uint64_t, Function *>> targets, uint32_t tag) {
	LLVMContext &ctx = m.getContext();
	Type *f32 = Type::getFloatTy(ctx), *i1 = Type::getInt1Ty(ctx), *i32 = Type::getInt32Ty(ctx), *i64 = Type::getInt64Ty(ctx), *none = Type::getVoidTy(ctx);
	Type *v2 = FixedVectorType::get(f32, 2), *v3 = FixedVectorType::get(f32, 3), *columns = StructType::get(ctx, {v3, v3, v3, v3}), *device = PointerType::get(ctx, 1);
	auto concernsTable = [](StringRef name) {
		return name.starts_with("air.intersect") || name.contains("_intersection_function_table") || name == "air.get_size_visible_function_table" ||
		       (name.starts_with("air.is_null_") && (name.ends_with("_acceleration_structure") || name.ends_with("_function_table")));
	};
	SmallVector<CallInst *, 8> calls;
	for (Function &f : m)
		for (Instruction &i : instructions(f))
			if (auto *c = dyn_cast<CallInst>(&i); c && c->getCalledFunction() && concernsTable(c->getCalledFunction()->getName()))
				calls.push_back(c);
	std::map<Function *, const MDNode *> described;
	if (const NamedMDNode *all = m.getNamedMetadata("air.intersection"))
		for (const MDNode *md : all->operands())
			if (auto *f = md->getNumOperands() >= 4 ? mdconst::dyn_extract_or_null<Function>(md->getOperand(0)) : nullptr)
				described[f] = md;
	for (CallInst *c : calls) {
		const StringRef name = c->getCalledFunction()->getName().drop_front(4);
		IRBuilder<> b(c);
		if (name == "get_null_intersection_function_table")
			continue;
		if (!name.starts_with("intersect")) {
			if (const std::string why = lowerTableAccess(c); !why.empty())
				return why;
			continue;
		}
		const std::string tags = name.drop_front(strlen("intersect")).str();
		const RayTags tagged = rayTags(tags);
		const bool instances = tagged.instances, triangles = tagged.triangles, curves = tagged.curves, world = tagged.world, levels = tagged.levels;
		// the table; its payload and the payload's size follow, then with levels their number and where the hit's instances and their user IDs go
		const unsigned at = 5 + (instances ? 1 : 0) + (tagged.moves || tagged.instancesMove ? 1 : 0), settings = at + (levels ? 6 : 3);
		auto *result = dyn_cast<StructType>(c->getType());
		if (!tagged.known || c->arg_size() < settings + 10 || !result || (levels && !isa<ConstantInt>(c->getArgOperand(at + 3))))
			return "the ray query " + c->getCalledFunction()->getName().str() + " is not supported yet";
		auto *t = dyn_cast<CallInst>(c->getArgOperand(at)->stripPointerCasts());
		const bool noTable = t && t->getCalledFunction() && t->getCalledFunction()->getName() == "air.get_null_intersection_function_table";
		if (noTable && !levels)
			continue;   // (rayQuery's)
		Value *q = nullptr;
		auto call = [&](IRBuilder<> &b, const Twine &function, Type *type, ArrayRef<Value *> more = {}) -> Value * {
			SmallVector<Value *, 24> args;
			if (q)
				args.push_back(q);
			append_range(args, more);
			SmallVector<Type *, 24> types;
			for (Value *a : args)
				types.push_back(a->getType());
			return b.CreateCall(m.getOrInsertFunction(("air." + function + "_intersection_query" + tags).str(), FunctionType::get(type, types, false)), args);
		};
		SmallVector<Value *, 24> ray(c->arg_begin(), c->arg_begin() + at);
		ray.append(c->arg_begin() + settings, c->arg_end());
		if (noTable)   // (every triangle and curve is opaque then, as rdna4_rt_intersect has it)
			ray[at + 4] = b.getInt32(1);
		SmallVector<Value *, 1> deepest;
		if (levels)
			deepest.push_back(c->getArgOperand(at + 3));
		q = call(b, "allocate", PointerType::get(ctx, 0), deepest);
		call(b, "reset", none, ray);
		AllocaInst *ids = nullptr, *users = nullptr;   // a candidate's, for the functions
		if (levels)
			for (AllocaInst **p : {&ids, &users})
				*p = IRBuilder<>(&*c->getFunction()->getEntryBlock().begin()).CreateAlloca(i32, 5, b.CreateZExt(deepest[0], i32));
		Value *table = c->getArgOperand(at), *payload = b.CreatePointerBitCastOrAddrSpaceCast(c->getArgOperand(at + 1), PointerType::get(ctx, 5));
		Value *head = noTable ? nullptr : b.CreateAlignedLoad(i64, table, Align(8));

		BasicBlock *before = c->getParent(), *after = before->splitBasicBlock(c, "ray.after");
		Function *f = before->getParent();
		auto block = [&](const char *n) { return BasicBlock::Create(ctx, n, f, after); };
		BasicBlock *loop = block("ray.next"), *test = block("ray.test"), *opaque = block("ray.opaque");
		before->getTerminator()->eraseFromParent();
		IRBuilder<>(before).CreateBr(loop);
		b.SetInsertPoint(loop);
		b.CreateCondBr(call(b, "next", i1, deepest), test, after);
		b.SetInsertPoint(test);
		Value *kind = call(b, "get_candidate_intersection_type", i32), *geometry = call(b, "get_candidate_geometry_function", i32),
		      *instance = call(b, "get_candidate_instance_function", i32);
		Value *number = b.getInt64(0);   // (none)
		if (!noTable) {
			Value *index = b.CreateZExt(b.CreateAdd(geometry, instance), i64), *has = tableHas(b, head, index, tag);
			Value *slot = b.CreateGEP(i64, table, b.CreateSelect(has, b.CreateAdd(index, b.getInt64(RDNA4_MTLC_ITABLE_FUNCTIONS / 8)), b.getInt64(0)));
			number = b.CreateSelect(has, b.CreateAlignedLoad(i64, slot, Align(8)), b.getInt64(0));
		}
		SwitchInst *which = b.CreateSwitch(number, opaque);
		b.SetInsertPoint(opaque);
		BasicBlock *take = block("ray.take");
		b.CreateCondBr(b.CreateICmpNE(kind, b.getInt32(2)), take, loop);
		b.SetInsertPoint(take);
		call(b, "commit_triangle_intersection", none);
		b.CreateBr(loop);

		for (const auto &[n, fn] : targets) {
			const auto md = described.find(fn);
			if (md == described.end())
				continue;
			const std::string named = "the intersection function " + fn->getName().str();
			const std::string of = mdString(md->second, 3);
			const unsigned takes = of == "air.triangle" ? 1 : of == "air.bounding_box" ? 2 : of == "air.curve" ? 3 : 0;   // (RtHit's type)
			if (!takes)
				return named + " is for " + of + ", which is not supported yet";
			const bool box = takes == 2;
			BasicBlock *begin = block("ray.function"), *body = block("ray.call"), *accepted = block("ray.accepted"), *went = block("ray.went");
			which->addCase(b.getInt64(n), begin);
			b.SetInsertPoint(begin);
			b.CreateCondBr(b.CreateICmpEQ(kind, b.getInt32(takes)), body, loop);
			b.SetInsertPoint(body);
			SmallVector<Value *, 16> args(fn->arg_size(), nullptr);
			if (levels)
				call(b, "get_candidate_instances", none, {ids, users});
			Value *nearest = call(b, "get_ray_min_distance", f32), *farthest = call(b, "get_committed_distance", f32);
			for (const MDOperand &op : cast<MDNode>(md->second->getOperand(2))->operands()) {
				const auto *a = cast<MDNode>(op);
				const unsigned i = static_cast<unsigned>(mdInt(a, 0));
				const std::string is = mdString(a, 1);
				static const std::map<std::string, std::pair<const char *, char>> asked = {   // (the query's function, and its type)
					{"air.origin", {"get_candidate_ray_origin", '3'}}, {"air.direction", {"get_candidate_ray_direction", '3'}},
					{"air.world_space_origin", {"get_world_space_ray_origin", '3'}}, {"air.world_space_direction", {"get_world_space_ray_direction", '3'}},
					{"air.primitive_id", {"get_candidate_primitive_id", 'i'}}, {"air.geometry_id", {"get_candidate_geometry_id", 'i'}},
					{"air.instance_id", {"get_candidate_instance_id", 'i'}}, {"air.user_instance_id", {"get_candidate_user_instance_id", 'i'}},
					{"air.geometry_intersection_function_table_offset", {"get_candidate_geometry_function", 'i'}},
					{"air.instance_intersection_function_table_offset", {"get_candidate_instance_function", 'i'}},
					{"air.distance", {"get_candidate_triangle_distance", 'f'}}, {"air.barycentric_coord", {"get_candidate_triangle_barycentric_coord", '2'}},
					{"air.curve_parameter", {"get_candidate_curve_parameter", 'f'}},
					{"air.front_facing", {"is_candidate_triangle_front_facing", 'b'}}, {"air.opaque_primitive", {"is_candidate_opaque", 'b'}},
					{"air.time", {"get_time", 'f'}}, {"air.motion_start_time", {"get_motion_start", 'f'}}, {"air.motion_end_time", {"get_motion_end", 'f'}},
					{"air.key_frame_count", {"get_keyframes", 'i'}},
					{"air.primitive_data", {"get_candidate_primitive_data", 'p'}},
					{"air.object_to_world_transform", {"get_candidate_object_to_world_transform", 'm'}},
					{"air.world_to_object_transform", {"get_candidate_world_to_object_transform", 'm'}}};
				if (i >= args.size())
					return named + "'s arguments are not as described";
				Type *type = fn->getArg(i)->getType();
				if (levels && (is == "air.instance_id" || is == "air.user_instance_id")) {   // (all of them, as an array)
					args[i] = b.CreatePointerBitCastOrAddrSpaceCast(is == "air.instance_id" ? ids : users, type);
				} else if (is == "air.instance_id_count" || is == "air.user_instance_id_count") {
					args[i] = call(b, "get_candidate_instance_count", type);
				} else if (const auto what = asked.find(is); what != asked.end()) {
					const char t = what->second.second;
					Value *v = call(b, what->second.first, t == '3' ? v3 : t == '2' ? v2 : t == 'i' ? i32 : t == 'f' ? f32 : t == 'b' ? i1 : t == 'p' ? device : columns);
					if (t == 'm' && type->isPointerTy()) {   // (byval, as four columns)
						Value *mem = IRBuilder<>(&*f->getEntryBlock().begin()).CreateAlloca(ArrayType::get(v3, 4));
						for (unsigned col = 0; col < 4; col++)
							b.CreateStore(b.CreateExtractValue(v, col), b.CreateConstInBoundsGEP1_32(v3, mem, col));
						v = mem;
					}
					args[i] = type->isPointerTy() ? b.CreatePointerBitCastOrAddrSpaceCast(v, type) : v;
				} else if (is == "air.min_distance" || is == "air.max_distance") {
					args[i] = is == "air.min_distance" ? nearest : farthest;
				} else if (is == "air.payload") {
					args[i] = b.CreatePointerBitCastOrAddrSpaceCast(payload, type);
				} else if (type->isPointerTy() && (type->getPointerAddressSpace() == 1 || type->getPointerAddressSpace() == 2)) {   // one of the table's buffers
					int location = -1;
					for (unsigned k = 2; k + 1 < a->getNumOperands(); k++)
						if (mdString(a, k) == "air.location_index")
							location = static_cast<int>(mdInt(a, k + 1));
					if (location < 0 || location >= static_cast<int>(RDNA4_MTLC_ITABLE_BUFFERS))
						return named + " takes a buffer without a place";
					args[i] = b.CreateIntToPtr(b.CreateLoad(i64, tableBuffer(b, table, b.getInt32(location))), type);
				}
				if (!args[i] || args[i]->getType() != type)
					return named + " takes " + is + ", which is not supported yet";
			}
			if (is_contained(args, nullptr))
				return named + "'s arguments are not all described";
			Value *r = b.CreateCall(fn, args), *accept = b.getTrue(), *more = b.getTrue(), *distance = nullptr;
			const auto *returns = cast<MDNode>(md->second->getOperand(1));
			for (unsigned i = 0; i < returns->getNumOperands(); i++) {
				const std::string is = mdString(cast<MDNode>(returns->getOperand(i)), 0);
				Value *v = r->getType()->isStructTy() ? b.CreateExtractValue(r, i) : r;
				(is == "air.accept_intersection" ? accept : is == "air.continue_search" ? more : distance) = v;
			}
			if (box) {
				if (!distance || distance->getType() != f32)
					return named + " returns no distance";
				accept = b.CreateAnd(accept, b.CreateAnd(b.CreateFCmpOGE(distance, nearest), b.CreateFCmpOLE(distance, farthest)));
			}
			b.CreateCondBr(accept, accepted, went);
			b.SetInsertPoint(accepted);
			box ? call(b, "commit_bounding_box_intersection", none, {distance}) : call(b, "commit_triangle_intersection", none);
			b.CreateBr(went);
			b.SetInsertPoint(went);
			if (more == b.getTrue()) {
				b.CreateBr(loop);
				continue;
			}
			BasicBlock *stop = block("ray.stop");
			b.CreateCondBr(more, loop, stop);
			b.SetInsertPoint(stop);
			call(b, "abort", none);
			b.CreateBr(loop);
		}

		b.SetInsertPoint(c);   // the call's answer (rayQuery's fields)
		Value *r = PoisonValue::get(result);
		unsigned field = 0;
		auto put = [&](Value *v) { r = b.CreateInsertValue(r, v, field++); };
		put(call(b, "get_committed_intersection_type", i32));
		put(call(b, "get_committed_distance", f32));
		put(call(b, "get_committed_primitive_id", i32));
		put(call(b, "get_committed_geometry_id", i32));
		put(call(b, "get_committed_primitive_data", result->getElementType(field)));
		if (levels) {
			put(call(b, "get_committed_instance_count", result->getElementType(field)));
			Value *to[2];
			for (unsigned i = 0; i < 2; i++)
				to[i] = b.CreatePointerBitCastOrAddrSpaceCast(c->getArgOperand(at + 4 + i), PointerType::get(ctx, 5));
			call(b, "get_committed_instances", none, to);
		} else if (instances) {
			put(call(b, "get_committed_instance_id", i32));
			put(call(b, "get_committed_user_instance_id", i32));
		}
		if (triangles) {
			put(call(b, "get_committed_triangle_barycentric_coord", v2));
			put(call(b, "is_committed_triangle_front_facing", i1));
		}
		if (curves)
			put(b.CreateSelect(b.CreateICmpEQ(b.CreateExtractValue(r, 0), b.getInt32(3)), call(b, "get_committed_curve_parameter", f32), ConstantFP::get(f32, 0)));
		for (const char *matrix : {"get_committed_world_to_object_transform", "get_committed_object_to_world_transform"})
			for (unsigned col = 0; world && col < 4; col++)
				put(b.CreateExtractValue(call(b, matrix, columns), col));
		if (field != result->getNumElements())
			return "the ray query " + c->getCalledFunction()->getName().str() + " answers in an unknown way";
		call(b, "deallocate", none);   // (oneRayAtATime)
		c->replaceAllUsesWith(r);
		c->eraseFromParent();
	}
	return "";
}

// Calls through a visible function table (air.get_function_pointer_visible_function_table(table, index), then a call of the pointer) as plain
// calls: a pipeline can only call the functions it was linked with, `targets` by their numbers, so the pointer is a function's number out of
// the table's memory (src/kext/include/rdna4mtlc.h) and the call a switch over the numbers of those of its signature. No code address is ever read
// from memory, and there is no calling convention and no stack: the functions are inlined as other linked ones are. Metal leaves open what
// becomes of a call through an empty entry, an index past the table's end or a table of a pipeline with other linked functions. Here it does
// nothing and returns zeros: only an index below the table's size is read.
static std::string lowerFunctionTables(Module &m, ArrayRef<std::pair<uint64_t, Function *>> targets, uint32_t tag) {
	if (const std::string why = lowerIntersectionTables(m, targets, tag); !why.empty())
		return why;
	Function *get = m.getFunction("air.get_function_pointer_visible_function_table");
	if (!get)
		return "";
	for (User *u : make_early_inc_range(get->users())) {
		auto *c = dyn_cast<CallInst>(u);
		if (!c || c->getCalledFunction() != get)
			return "a visible function table read in an unknown way";
		IRBuilder<> b(c);
		Value *table = c->getArgOperand(0), *none = b.getInt64(0);
		// (frozen: an undefined index may otherwise be one value in the comparison and another in the address)
		Value *index = b.CreateZExtOrTrunc(b.CreateFreeze(c->getArgOperand(1)), b.getInt64Ty());
		Value *known = tableHas(b, b.CreateAlignedLoad(b.getInt64Ty(), table, Align(8)), index, tag);
		Value *slot = b.CreateGEP(b.getInt64Ty(), table, b.CreateSelect(known, b.CreateAdd(index, b.getInt64(1)), none));
		Value *number = b.CreateSelect(known, b.CreateAlignedLoad(b.getInt64Ty(), slot, Align(8)), none);
		c->replaceAllUsesWith(b.CreateIntToPtr(number, c->getType()));
		c->eraseFromParent();
	}
	SmallVector<CallInst *, 8> calls;
	for (Function &f : m)
		for (Instruction &i : instructions(f))
			if (auto *c = dyn_cast<CallInst>(&i); c && !c->isInlineAsm() && !isa<Function>(c->getCalledOperand()->stripPointerCasts()))
				calls.push_back(c);
	for (CallInst *c : calls) {
		FunctionType *type = c->getFunctionType();
		Value *number = IRBuilder<>(c).CreatePtrToInt(c->getCalledOperand(), Type::getInt64Ty(m.getContext()));
		BasicBlock *head = c->getParent(), *after = head->splitBasicBlock(c, "table.after");
		BasicBlock *none = BasicBlock::Create(m.getContext(), "table.none", head->getParent(), after);
		IRBuilder<>(none).CreateBr(after);
		head->getTerminator()->eraseFromParent();
		SwitchInst *which = IRBuilder<>(head).CreateSwitch(number, none);
		PHINode *result = type->getReturnType()->isVoidTy() ? nullptr : PHINode::Create(type->getReturnType(), 1, "", after->begin());
		if (result)
			result->addIncoming(Constant::getNullValue(type->getReturnType()), none);
		const SmallVector<Value *, 8> args(c->args());
		for (const auto &[n, f] : targets) {
			if (!sameShape(f->getFunctionType(), type))
				continue;
			if (f->getFunctionType() != type)
				return "the linked function " + f->getName().str() + " and its call have different structs";
			BasicBlock *call = BasicBlock::Create(m.getContext(), "table.call", head->getParent(), after);
			IRBuilder<> b(call);
			Value *v = b.CreateCall(f, args);
			b.CreateBr(after);
			which->addCase(b.getInt64(n), call);
			if (result)
				result->addIncoming(v, call);
		}
		if (result)
			c->replaceAllUsesWith(result);
		c->eraseFromParent();
	}
	// A function that comes back to itself, through a table or not, cannot be inlined.
	std::map<Function *, bool> done;   // (false: being looked at)
	std::function<bool(Function *)> returns = [&](Function *f) {
		if (const auto [at, first] = done.insert({f, false}); !first)
			return !at->second;
		for (Instruction &i : instructions(*f))
			if (auto *c = dyn_cast<CallInst>(&i); c && c->getCalledFunction() && returns(c->getCalledFunction()))
				return true;
		done[f] = true;
		return false;
	};
	for (Function &f : m)
		if (returns(&f))
			return "the function " + f.getName().str() + " calls itself through a visible function table";
	return "";
}

// The tables by which Metal's own loader finds a module's dynamic libraries: gone, linkLibraries goes by the names. (Every function of a
// metallib built against a library has them, one that imports nothing too, and the object writer refuses them.) Whether there were any.
static bool dropImportTables(Module &m) {
	bool any = false;
	for (const char *table : {"air.dyld_lib_table", "air.dyld_str_table", "air.dyld_flat_table"})
		any |= m.getNamedGlobal(table) != nullptr;
	if (!any)
		return false;
	for (const char *list : {"llvm.used", "llvm.compiler.used"})
		if (GlobalVariable *g = m.getNamedGlobal(list))
			g->eraseFromParent();
	for (const char *table : {"air.dyld_flat_table", "air.dyld_lib_table", "air.dyld_str_table"})
		if (GlobalVariable *g = m.getNamedGlobal(table)) {
			g->removeDeadConstantUsers();
			if (!g->use_empty())
				g->replaceAllUsesWith(PoisonValue::get(g->getType()));
			g->eraseFromParent();
		}
	return true;
}

// The linked functions of `linked` (after the first, the translated one) linked into `m`, and each call through `X.MTL_VISIBLE_FN_REF` made
// a call of X and inlined: the module as plain AIR again, which is what the rest of the translation knows. `kept`: the translated one.
// `imports`: set when one of them takes names from dynamic libraries.
static std::string linkFunctions(Module &m, const std::vector<LinkEntry> &linked, StringRef kept, bool &imports) {
	if (linked.size() < 2)
		return lowerFunctionTables(m, {}, RDNA4_MTLC_TABLE_TAG);
	SmallVector<std::pair<uint64_t, Function *>, 16> targets;
	uint32_t tag = RDNA4_MTLC_TABLE_TAG;
	bool added = false;   // from the entry "+" without data on: to a finished pipeline
	SmallVector<Function *, 16> defs;
	for (size_t i = 1; i < linked.size(); i++) {
		std::string fn = linked[i].name.str();
		if (fn == "+" && linked[i].data.empty()) {
			added = true;
			continue;
		}
		if (!added)
			tag = rdna4_mtlc_table_tag(tag, fn.c_str());
		const StringRef bitcode = linked[i].data.starts_with("MTLB") ? functionBitcode(linked[i].data, linked[i].name, fn) : linked[i].data;
		if (bitcode.empty())
			return "no linked function " + fn;
		SMDiagnostic diag;
		std::unique_ptr<Module> other = parseIR(MemoryBufferRef(bitcode, "linked"), diag, m.getContext());
		if (!other)
			return "cannot read the linked function " + fn + ": " + diag.getMessage().str();
		imports |= dropImportTables(*other);
		other->setTargetTriple(m.getTargetTriple());
		other->setDataLayout(m.getDataLayout());
		if (Linker::linkModules(m, std::move(other)))
			return "the linked function " + fn + " does not link";
		Function *def = m.getFunction(fn);
		if (!def || def->isDeclaration()) {
			if (m.getFunction("air.get_function_pointer_visible_function_table"))   // (a call through its handle would do nothing)
				return "no linked function " + fn + " in its AIR";
			continue;
		}
		defs.push_back(def);
		targets.push_back({i, def});
	}
	// Once all are in: one linked before another may be called by it (MPS's scan_add takes a postfixPrimary_f that calls postfixPrimary_u8,
	// and its sorts ran without their prefix sums and hung the gfx ring, 2026-12-31).
	for (Function *def : defs) {
		const std::string fn = def->getName().str();
		Function *ref = m.getFunction(fn + ".MTL_VISIBLE_FN_REF");
		if (!ref)
			continue;
		for (User *u : make_early_inc_range(ref->users()))
			if (auto *c = dyn_cast<CallInst>(u); c && c->getCalledFunction() == ref) {
				if (c->getFunctionType() == def->getFunctionType()) {
					c->setCalledFunction(def);
					continue;
				}
				// A stitched function takes the inputs its graph names, and the kernel may pass more after them, which go unused: MPS's
				// stitched reduction hands write_fn the element count, and a softmax's write_fn takes none (Geekbench).
				FunctionType *takes = def->getFunctionType();
				bool leading = c->getType() == takes->getReturnType() && !takes->isVarArg() && takes->getNumParams() < c->arg_size();
				for (unsigned a = 0; leading && a < takes->getNumParams(); a++)
					leading = c->getArgOperand(a)->getType() == takes->getParamType(a);
				if (!leading)
					return "a call of the linked function " + fn + " with another signature";
				const SmallVector<Value *, 8> args(c->arg_begin(), c->arg_begin() + takes->getNumParams());
				CallInst *shorter = IRBuilder<>(c).CreateCall(def, args);
				c->replaceAllUsesWith(shorter);
				c->eraseFromParent();
			}
		if (ref->use_empty())
			ref->eraseFromParent();
	}
	if (const std::string why = lowerFunctionTables(m, targets, tag); !why.empty())
		return why;
	// Inlined once all are in: one linked function may call another (a few rounds; Metal's visible functions here do not recurse).
	bool more = true;
	for (int round = 0; more && round < 16; round++) {
		more = false;
		for (Function *def : defs)
			for (User *u : make_early_inc_range(def->users()))
				if (auto *c = dyn_cast<CallInst>(u); c && c->getCalledFunction() == def) {
					InlineFunctionInfo ifi;
					if (!InlineFunction(*c, ifi).isSuccess())
						return "the linked function " + def->getName().str() + " cannot be inlined";
					more = true;
				}
	}
	// Whatever nothing calls goes: functions a kernel does not use (MPS links the same set into all its convolutions) and the linked
	// modules' own helpers, which their llvm.compiler.used lists keep, would be compiled too, with loads the translation leaves as AIR's.
	for (const char *list : {"llvm.used", "llvm.compiler.used"})
		if (GlobalVariable *g = m.getNamedGlobal(list))
			g->eraseFromParent();
	for (more = true; more;) {
		more = false;
		for (Function &f : make_early_inc_range(m)) {
			f.removeDeadConstantUsers();
			if (!f.isDeclaration() && f.getName() != kept && f.use_empty()) {
				f.eraseFromParent();
				more = true;
			}
		}
	}
	return "";
}

// The compile options of `m` with `lib`'s functions in it: its own, but no fast math over all of it if the library was compiled without
// (each instruction that may be fused still says so itself).
static void compileOptions(Module &m, Module &lib) {
	auto has = [](const NamedMDNode *options, StringRef what) {
		return options && any_of(options->operands(), [&](const MDNode *n) { return n->getNumOperands() && mdString(n, 0) == what; });
	};
	NamedMDNode *own = m.getNamedMetadata("air.compile_options"), *its = lib.getNamedMetadata("air.compile_options");
	if (own && has(its, "air.compile.fast_math_disable")) {
		SmallVector<MDNode *, 4> kept;
		for (MDNode *n : own->operands())
			if (!n->getNumOperands() || mdString(n, 0) != "air.compile.fast_math_enable")
				kept.push_back(n);
		own->clearOperands();
		for (MDNode *n : kept)
			own->addOperand(n);
	}
	if (its)
		lib.eraseNamedMetadata(its);
}

// What `m` imports, out of the dynamic libraries in their order (the pipeline's preloaded ones first, so that theirs win): the functions and
// constants it names, those these name in turn, and no more. From there on they are the module's own functions, which compile() inlines.
// What a library defines for itself stays its own: two may each have a function of one name, and neither calls the other's.
static std::string linkLibraries(Module &m, const std::vector<StringRef> &libraries, StringRef kept) {
	auto imported = [](const GlobalValue &g) {
		const StringRef n = g.getName();
		if (!g.isDeclaration())
			return false;
		g.removeDeadConstantUsers();
		return !g.use_empty() && !n.starts_with("air.") && !n.starts_with("llvm.") &&
		       !n.contains(".MTL_");   // (a visible function's reference, a patch's control points: the rest of the translation knows them)
	};
	for (bool more = true; more;) {
		more = false;
		for (const StringRef bitcode : libraries) {
			SMDiagnostic diag;
			std::unique_ptr<Module> lib = parseIR(MemoryBufferRef(bitcode, "library"), diag, m.getContext());
			if (!lib)
				return "cannot read a dynamic library: " + diag.getMessage().str();
			std::set<std::string> takes;
			for (const GlobalValue &g : m.global_values())
				if (const GlobalValue *def = imported(g) ? lib->getNamedValue(g.getName()) : nullptr; def && !def->isDeclaration() && !def->hasLocalLinkage()) {
					if (!sameShape(def->getValueType(), g.getValueType()))
						return "the dynamic library's " + g.getName().str() + " has another type";
					takes.insert(g.getName().str());
				}
			if (takes.empty())
				continue;
			dropImportTables(*lib);
			for (GlobalValue &g : lib->global_values())
				if (!g.isDeclaration() && !g.hasLocalLinkage() && !g.hasAppendingLinkage() && !takes.count(g.getName().str()))
					g.setLinkage(GlobalValue::InternalLinkage);
			compileOptions(m, *lib);
			lib->setTargetTriple(m.getTargetTriple());
			lib->setDataLayout(m.getDataLayout());
			if (Linker::linkModules(m, std::move(lib), Linker::LinkOnlyNeeded))
				return "the dynamic library with " + *takes.begin() + " does not link";
			for (const std::string &name : takes)
				if (const GlobalValue *def = m.getNamedValue(name); !def || def->isDeclaration())
					return "the dynamic library's " + name + " does not link";
			more = true;
		}
	}
	// Only what the function to translate reaches must be there: the module may have other functions.
	SmallPtrSet<const Function *, 16> reached;
	SmallVector<const Function *, 16> next;
	if (const Function *k = m.getFunction(kept))
		reached.insert(k), next.push_back(k);
	while (!next.empty())
		for (const Instruction &i : instructions(*next.pop_back_val()))
			if (const auto *c = dyn_cast<CallBase>(&i); c && c->getCalledFunction() && !c->getCalledFunction()->isDeclaration() && reached.insert(c->getCalledFunction()).second)
				next.push_back(c->getCalledFunction());
	for (const GlobalValue &g : m.global_values())
		if (imported(g))
			for (const User *u : g.users())
				if (const auto *i = dyn_cast<Instruction>(u); !i || reached.count(i->getFunction()))
					return "undefined symbol " + g.getName().str() + ": in no dynamic library of the pipeline";
	return "";
}

// Whether `f` or a function it calls takes a device pointer out of memory (an argument buffer's, a table's): what it writes through one is
// in no argument's description.
static bool loadsPointers(const Function *f, SmallPtrSetImpl<const Function *> &seen) {
	if (!seen.insert(f).second)
		return false;
	std::function<bool(Type *)> device = [&](Type *t) {
		if (const auto *p = dyn_cast<PointerType>(t))
			return p->getAddressSpace() == 1;
		return any_of(t->subtypes(), device);
	};
	for (const Instruction &i : instructions(*f)) {
		if ((isa<LoadInst>(i) || isa<IntToPtrInst>(i)) && device(i.getType()))
			return true;
		if (const auto *c = dyn_cast<CallBase>(&i))
			if (const Function *callee = c->getCalledFunction(); callee ? loadsPointers(callee, seen) : !c->isInlineAsm())
				return true;
	}
	return false;
}

// A kernel's arguments by what they are, for gemmlib.c's in its place: buffers by their index, with the size of what they point to
struct GemmArguments {
	Argument *buffers[16] = {}, *lane = nullptr, *wave = nullptr, *group = nullptr;
	int64_t bytes[16] = {};

	bool find(Function *air, const MDNode *args) {
		for (const MDOperand &op : args->operands()) {
			const auto *a = cast<MDNode>(op);
			const unsigned index = static_cast<unsigned>(mdInt(a, 0));
			const std::string kind = mdString(a, 1);
			if (index >= air->arg_size())
				return false;
			Argument *arg = air->getArg(index);
			if (kind == "air.thread_index_in_simdgroup")
				lane = arg;
			else if (kind == "air.simdgroup_index_in_threadgroup")
				wave = arg;
			else if (kind == "air.threadgroup_position_in_grid")
				group = arg;
			if (kind != "air.buffer")
				continue;
			int at = -1;
			int64_t size = 0;
			for (unsigned k = 2; k + 1 < a->getNumOperands(); k++) {
				if (mdString(a, k) == "air.location_index")
					at = static_cast<int>(mdInt(a, k + 1));
				else if (mdString(a, k) == "air.arg_type_size")
					size = mdInt(a, k + 1);
			}
			if (at < 0 || at > 15)
				return false;
			buffers[at] = arg, bytes[at] = size;
		}
		Type *i32 = Type::getInt32Ty(air->getContext());
		return lane && wave && group && lane->getType() == i32 && wave->getType() == i32 && group->getType() == FixedVectorType::get(i32, 3);
	}
};

// `air`'s body replaced with a call of gemmlib.c's `entry`: `first` (made by it, in the new body), the group's place, the lane, the wave, `last`
static bool callGemmlib(Module &m, Function *air, const char *entry, const GemmArguments &a, function_ref<void(IRBuilder<> &, SmallVectorImpl<Value *> &)> first,
                        ArrayRef<int> last) {
	SMDiagnostic diag;
	std::unique_ptr<Module> lib = parseIR(MemoryBufferRef(StringRef(reinterpret_cast<const char *>(kGemmlib), sizeof(kGemmlib)), "gemmlib"), diag, m.getContext());
	if (!lib)
		return false;
	air->deleteBody();
	air->setLinkage(GlobalValue::ExternalLinkage);
	IRBuilder<> b(BasicBlock::Create(m.getContext(), "", air));
	SmallVector<Value *, 20> call;
	first(b, call);
	for (unsigned k = 0; k < 3; k++)
		call.push_back(b.CreateExtractElement(a.group, k));
	call.append({a.lane, a.wave});
	for (int v : last)
		call.push_back(b.getInt32(v));
	Function *f = Function::Create(cast<Function>(lib->getFunction(entry))->getFunctionType(), GlobalValue::ExternalLinkage, entry, m);
	b.CreateCall(f, call);
	b.CreateRetVoid();
	lib->setTargetTriple(m.getTargetTriple());
	lib->setDataLayout(m.getDataLayout());
	return !Linker::linkModules(m, std::move(lib), Linker::LinkOnlyNeeded);
}

// MLX's product with a matrix quantized to 4 or 8 bits (affine_qmm_t_[splitk_]<type>_t_gs_<group>_b_<bits>[_hgs_0]_alN_.._batch_0[_bm_32_bn_32]):
// on the matrix units too, where MLX's own is plain multiply-adds. As knownGemm(), which asks it.
static bool knownQuantized(Module &m, Function *air, StringRef rest, const MDNode *args) {
	const bool split = rest.consume_front("splitk_"), bf16 = rest.consume_front("bfloat16_t_gs_");
	int size = 0, bits = 0;
	if ((!bf16 && !rest.consume_front("float16_t_gs_")) || rest.consumeInteger(10, size) || !rest.consume_front("_b_") || rest.consumeInteger(10, bits) ||
	    (size != 32 && size != 64 && size != 128) || (bits != 4 && bits != 8))
		return false;
	rest.consume_front("_hgs_0");   // (a global scale, and block sizes: since MLX 0.33)
	rest.consume_back("_bm_32_bn_32");
	if (!is_contained({"_alN_true_batch_0", "_alN_false_batch_0", "_alN_1_batch_0", "_alN_0_batch_0", "_alN_true", "_alN_false"}, rest))
		return false;
	GemmArguments a;
	if (!a.find(air, args))
		return false;
	for (unsigned k = 0; k < (split ? 10 : 8); k++)   // w, scales, biases, x, y (a part's sums are floats); K, N, M; depths a part, their distance
		if (!a.buffers[k] || a.bytes[k] != (k == 0 || k > 4 || (k == 4 && split) ? 4 : 2))
			return false;
	return callGemmlib(m, air, "rdna4_qmm", a, [&](IRBuilder<> &b, SmallVectorImpl<Value *> &call) {
		for (unsigned k = 0; k < 5; k++)
			call.push_back(b.CreateAddrSpaceCast(a.buffers[k], PointerType::get(m.getContext(), 1)));
		for (unsigned k = 5; k < 10; k++)
			call.push_back(k < 8 || split ? static_cast<Value *>(b.CreateLoad(b.getInt32Ty(), a.buffers[k])) : b.getInt32(0));
	}, {split, size, bits, bf16});
}

// A GEMM of MLX's that gemmlib.c does better, by its name (steel_gemm_fused_<nt><nt>_<type>_<type>_bm.._bn.._bk.._wm2_wn2_has_batch_..):
// `air`'s body replaced with a call of gemmlib.c's. False, nothing changed, for any other function, one with batch dimensions of its own,
// or one whose arguments are not those of the MLX that gemmlib.c was written for (0.29 to 0.32; its parameters' sizes too).
// RDNA4_AIR2AMDGPU_GEMMLIB=0: never.
static bool knownGemm(Module &m, Function *air, StringRef name, const MDNode *args) {
	static const char *const env = getenv("RDNA4_AIR2AMDGPU_GEMMLIB");
	StringRef rest = name;
	if (env && !strcmp(env, "0"))
		return false;
	if (rest.consume_front("affine_qmm_t_"))
		return knownQuantized(m, air, rest, args);
	if (!rest.consume_front("steel_gemm_fused_") || rest.size() < 3)
		return false;
	const bool ta = rest[0] == 't', tb = rest[1] == 't';
	rest = rest.drop_front(2);
	const bool bf16 = rest.starts_with("_bfloat16_bfloat16_"), f32 = rest.starts_with("_float32_float32_");
	if (!rest.consume_front(bf16 ? "_bfloat16_bfloat16_" : f32 ? "_float32_float32_" : "_float16_float16_"))
		return false;
	const char *entry = rest.starts_with("bm64_bn64_bk16_wm2_wn2_") ? (f32 ? "rdna4_gemm32_64" : "rdna4_gemm16_64")
	                    : rest.starts_with("bm32_bn32_bk16_wm2_wn2_") ? (f32 ? "rdna4_gemm32_32" : "rdna4_gemm16_32") : nullptr;
	if (!entry || !rest.contains("_has_batch_n_"))
		return false;

	GemmArguments a;
	if (!a.find(air, args))
		return false;
	const bool add = a.buffers[2] && a.buffers[5];
	if (!a.buffers[0] || !a.buffers[1] || !a.buffers[3] || !a.buffers[4] || a.buffers[6] || a.buffers[7] || (a.buffers[2] && !add) ||
	    a.bytes[4] != 72 || (a.buffers[5] && a.bytes[5] != 24))   // GEMMParams, GEMMAddMMParams
		return false;
	SmallVector<int, 3> last = {ta, tb};
	if (!f32)
		last.push_back(bf16);
	return callGemmlib(m, air, entry, a, [&](IRBuilder<> &b, SmallVectorImpl<Value *> &call) {
		PointerType *global = PointerType::get(m.getContext(), 1);
		for (unsigned k = 0; k < 6; k++)
			call.push_back(!a.buffers[k] ? static_cast<Value *>(ConstantPointerNull::get(global)) : b.CreateAddrSpaceCast(a.buffers[k], global));
	}, last);
}

#include "mesh.hpp"

// The kernel `fname` of `input` (AIR bitcode, or a metallib holding it, or a container of linked functions) as a code object; the reason
// when it cannot be translated.
// Commands encoded by a shader (metal_command_buffer): stores into the command's record (RDNA4_MTLC_ICB_*), which the host replays. Done first,
// so that everything after sees plain memory accesses through the command_buffer handle. A command belongs to one thread at a time (Metal's
// rule), so the masks are read and written back. Returns what is wrong with a call, empty: nothing.
static std::string lowerIndirectCommands(Module &m) {
	std::vector<CallInst *> calls;
	for (Function &f : m)
		if (f.getName().starts_with("air.") && (f.getName().contains("_render_command") || f.getName().contains("_compute_command") ||
		                                        f.getName().starts_with("air.get_size_command_buffer")))
			for (User *u : f.users())
				if (auto *c = dyn_cast<CallInst>(u); c && c->getCalledFunction() == &f)
					calls.push_back(c);
	for (CallInst *c : calls) {
		StringRef name = c->getCalledFunction()->getName().drop_front(4);
		name = name.substr(0, name.find('.'));
		IRBuilder<> b(c);
		Type *const u32 = b.getInt32Ty(), *const u64 = b.getInt64Ty();
		if (name == "get_size_command_buffer") {
			c->replaceAllUsesWith(b.CreateZExtOrTrunc(b.CreateAlignedLoad(u32, c->getArgOperand(0), Align(4)), c->getType()));
			c->eraseFromParent();
			continue;
		}
		if (!name.consume_back("_render_command"))
			name.consume_back("_compute_command");
		auto arg = [&](unsigned i) { return c->getArgOperand(i); };
		auto record = [&](unsigned i) {
			Value *at = b.CreateAdd(b.CreateMul(b.CreateZExt(arg(i + 1), u64), b.getInt64(RDNA4_MTLC_ICB_RECORD)), b.getInt64(RDNA4_MTLC_ICB_HEADER));
			return b.CreateGEP(b.getInt8Ty(), arg(i), at);
		};
		Value *const r = record(0);
		auto word = [&](unsigned i) { return b.CreateConstGEP1_64(u32, r, i); };
		auto put = [&](unsigned i, Value *v) {   // u32, a float, or a pointer's 64 bits
			if (v->getType()->isPointerTy())
				v = b.CreatePtrToInt(v, u64);
			b.CreateAlignedStore(v, word(i), Align(v->getType()->getScalarSizeInBits() / 8));
		};
		auto put3 = [&](unsigned i, Value *v) {
			for (unsigned k = 0; k < 3; k++)
				put(i + k, b.CreateExtractElement(v, k));
		};
		auto mark = [&](unsigned i, Value *bit) {
			b.CreateAlignedStore(b.CreateOr(b.CreateAlignedLoad(u32, word(i), Align(4)), b.CreateShl(b.getInt32(1), bit)), word(i), Align(4));
		};
		auto element = [&](unsigned i, Value *index, unsigned words) { return b.CreateGEP(u32, word(i), b.CreateZExt(b.CreateMul(index, b.getInt32(words)), u64)); };
		auto bind = [&](unsigned table, Value *pointer, Value *index, Value *stride) {
			index = b.CreateBinaryIntrinsic(Intrinsic::umin, index, b.getInt32(30));
			b.CreateAlignedStore(b.CreatePtrToInt(pointer, u64), element(RDNA4_MTLC_ICB_BUFFERS + 62 * table, index, 2), Align(8));
			if (stride)
				b.CreateAlignedStore(b.CreateTrunc(stride, u32), element(RDNA4_MTLC_ICB_STRIDES, index, 1), Align(4));
			mark(RDNA4_MTLC_ICB_SET + table, index);
		};
		static const std::map<std::string, unsigned> states = {{"set_cull_mode", RDNA4_MTLC_ICB_CULL}, {"set_front_facing_winding", RDNA4_MTLC_ICB_WINDING},
			{"set_depth_clip_mode", RDNA4_MTLC_ICB_CLIP}, {"set_triangle_fill_mode", RDNA4_MTLC_ICB_FILL}, {"set_depth_bias", RDNA4_MTLC_ICB_BIAS}};
		if (name == "reset") {
			b.CreateMemSet(r, b.getInt8(0), 4 * RDNA4_MTLC_ICB_CLEARED, Align(8));
		} else if (name == "copy") {
			b.CreateMemCpy(r, Align(8), record(2), Align(8), RDNA4_MTLC_ICB_RECORD);
		} else if (name == "set_pipeline_state") {
			put(RDNA4_MTLC_ICB_PIPELINE, arg(2));
		} else if (name == "set_depth_stencil_state") {
			put(RDNA4_MTLC_ICB_DEPTH_STATE, arg(2));
		} else if (auto s = states.find(name.str()); s != states.end()) {
			for (unsigned i = 2; i < c->arg_size(); i++)
				put(s->second + i - 2, arg(i));
			mark(RDNA4_MTLC_ICB_OWN, b.getInt32(s->second - RDNA4_MTLC_ICB_CULL));
		} else if (name == "set_vertex_buffer" || name == "set_kernel_buffer" || name == "set_mesh_buffer") {
			bind(0, arg(2), arg(c->arg_size() - 1), c->arg_size() > 4 ? arg(3) : b.getInt64(~0ull));
		} else if (name == "set_fragment_buffer") {
			bind(1, arg(2), arg(3), nullptr);
		} else if (name == "set_object_buffer") {
			bind(2, arg(2), arg(3), nullptr);
		} else if (name == "set_threadgroup_memory_length" || name == "set_object_threadgroup_memory_length") {
			Value *index = b.CreateBinaryIntrinsic(Intrinsic::umin, arg(3), b.getInt32(15));
			b.CreateAlignedStore(arg(2), element(RDNA4_MTLC_ICB_MEMORY, index, 1), Align(4));
			mark(RDNA4_MTLC_ICB_SET + 3, index);
		} else if (name == "draw_primitives") {   // type, first vertex, vertices, instances, base instance
			const unsigned to[] = {RDNA4_MTLC_ICB_TYPE, RDNA4_MTLC_ICB_START, RDNA4_MTLC_ICB_COUNT, RDNA4_MTLC_ICB_INSTANCES, RDNA4_MTLC_ICB_BASE_INSTANCE};
			for (unsigned i = 0; i < 5; i++)
				put(to[i], arg(2 + i));
			put(RDNA4_MTLC_ICB_KIND, b.getInt32(RDNA4_MTLC_ICB_DRAW));
		} else if (name == "draw_indexed_primitives") {   // type, indices, their address, instances, base vertex, base instance
			const unsigned to[] = {RDNA4_MTLC_ICB_TYPE, RDNA4_MTLC_ICB_COUNT, RDNA4_MTLC_ICB_INDICES, RDNA4_MTLC_ICB_INSTANCES, RDNA4_MTLC_ICB_START,
			                       RDNA4_MTLC_ICB_BASE_INSTANCE};
			for (unsigned i = 0; i < 6; i++)
				put(to[i], arg(2 + i));
			put(RDNA4_MTLC_ICB_INDEX_BYTES, b.getInt32(c->getCalledFunction()->getName().ends_with("i16") ? 2 : 4));
			put(RDNA4_MTLC_ICB_KIND, b.getInt32(RDNA4_MTLC_ICB_DRAW_INDEXED));
		} else if (name == "concurrent_dispatch_threadgroups" || name == "concurrent_dispatch_threads") {
			put3(RDNA4_MTLC_ICB_GRID, arg(2));
			put3(RDNA4_MTLC_ICB_GROUP, arg(3));
			put(RDNA4_MTLC_ICB_KIND, b.getInt32(name.ends_with("threads") ? RDNA4_MTLC_ICB_THREADS : RDNA4_MTLC_ICB_GROUPS));
		} else if (name == "set_stage_in_region") {
			put3(RDNA4_MTLC_ICB_REGION, arg(2));
			put3(RDNA4_MTLC_ICB_REGION + 3, arg(3));
			mark(RDNA4_MTLC_ICB_OWN, b.getInt32(31));
		} else if (name == "set_barrier" || name == "clear_barrier") {
			put(RDNA4_MTLC_ICB_BARRIER, b.getInt32(name == "set_barrier"));
		} else if (name == "draw_patches" || name == "draw_indexed_patches") {
			// control points, first patch, patches, patch indices, (the control points' indices,) instances, base instance, factors, stride, scale
			const unsigned to[] = {RDNA4_MTLC_ICB_TYPE, RDNA4_MTLC_ICB_START, RDNA4_MTLC_ICB_COUNT, RDNA4_MTLC_ICB_PATCHES_AT, RDNA4_MTLC_ICB_INDICES,
			                       RDNA4_MTLC_ICB_INSTANCES, RDNA4_MTLC_ICB_BASE_INSTANCE, RDNA4_MTLC_ICB_FACTORS, RDNA4_MTLC_ICB_FACTOR_STRIDE,
			                       RDNA4_MTLC_ICB_FACTOR_SCALE};
			const bool indexed = name == "draw_indexed_patches";
			for (unsigned i = 0, from = 2; i < 10; i++)
				put(to[i], to[i] == RDNA4_MTLC_ICB_INDICES && !indexed ? b.getInt64(0) : arg(from++));
			put(RDNA4_MTLC_ICB_KIND, b.getInt32(RDNA4_MTLC_ICB_PATCHES));
		} else if (name == "draw_mesh_threadgroups" || name == "draw_mesh_threads") {   // grid, an object threadgroup's threads, a mesh one's
			put3(RDNA4_MTLC_ICB_GRID, arg(2));
			put3(RDNA4_MTLC_ICB_OBJECT_GROUP, arg(3));
			put3(RDNA4_MTLC_ICB_GROUP, arg(4));
			put(RDNA4_MTLC_ICB_KIND, b.getInt32(name.ends_with("threads") ? RDNA4_MTLC_ICB_MESH_THREADS : RDNA4_MTLC_ICB_MESH_GROUPS));
		} else if (!name.starts_with("set_")) {   // (else set for those, or for kernels no pipeline here is made from: imageblocks)
			return c->getCalledFunction()->getName().str() + " is not supported yet";
		}
		c->eraseFromParent();
	}
	return "";
}

// Shader logging (metal_logging, -fmetal-enable-logging): os_log's methods take their arguments as a C variadic function does and give
// them to air.os_log. Each call becomes a record in the command buffer's log (RDNA4_MTLC_LOG_*; air.rdna4_log is its address, 0 none),
// laid out as Metal's own decoder reads it: {u32 bytes, u32 bytes of arguments, u32 os_log type, u8 1: the default logger, u8 written,
// u16 0}, then the logger's subsystem and category (not the default one's) and the format as C strings, then the arguments, each at its
// natural alignment from the first. "" or why not.
static std::string lowerLogs(Module &m) {
	Function *log = m.getFunction("air.os_log");
	if (!log)
		return "";
	const DataLayout &dl = m.getDataLayout();
	SmallVector<Function *, 6> methods;
	for (User *u : log->users())
		if (auto *c = dyn_cast<CallInst>(u); c && c->getCalledFunction() == log && c->getFunction()->isVarArg() && c->arg_size() == 6)
			methods.push_back(c->getFunction());
		else
			return "a log call of a form not supported yet";
	FunctionCallee address = m.getOrInsertFunction("air.rdna4_log", Type::getInt64Ty(m.getContext()));
	for (Function *f : methods) {
		const CallInst *inner = nullptr;
		for (const Instruction &i : instructions(*f))
			if (auto *c = dyn_cast<CallInst>(&i); c && c->getCalledFunction() == log)
				inner = c;
		for (User *u : make_early_inc_range(f->users())) {
			auto *c = dyn_cast<CallInst>(u);
			if (!c || c->getCalledFunction() != f)
				return "a log method used as a pointer is not supported";
			// what the method gives air.os_log: a constant, or an argument of its own
			auto given = [&](unsigned i) -> Value * {
				Value *v = inner->getArgOperand(i)->stripPointerCasts();
				auto *a = dyn_cast<Argument>(v);
				return a ? c->getArgOperand(a->getArgNo()) : isa<Constant>(v) ? v : nullptr;
			};
			auto *logger = dyn_cast<GlobalVariable>(c->getArgOperand(0)->stripPointerCasts());
			if (!logger)
				return "a log through a logger that is not one of the program's is not supported";
			const auto *names = logger->hasInitializer() ? dyn_cast<ConstantStruct>(logger->getInitializer()) : nullptr;
			Value *type = given(2);
			const auto *size = dyn_cast_or_null<ConstantInt>(given(5));
			StringRef strings[3];   // the subsystem, the category, the format
			if (!type || !given(3) || !getConstantStringInfo(given(3), strings[2]))
				return "a log whose format is not a literal is not supported";
			for (unsigned i = 0; names && i < 2; i++)
				if (!getConstantStringInfo(names->getOperand(i), strings[i]))
					names = nullptr;
			if (logger->getName().contains("os_log_disabled")) {
				c->eraseFromParent();
				continue;
			}
			IRBuilder<> b(c);
			Type *const u8 = b.getInt8Ty(), *const u32 = b.getInt32Ty(), *const u64 = b.getInt64Ty();
			SmallVector<Value *, 128> bytes(16, b.getInt8(0));
			bytes[12] = b.getInt8(!names), bytes[13] = b.getInt8(1);
			for (unsigned i = names ? 0 : 2; i < 3; i++) {
				for (const char ch : strings[i])
					bytes.push_back(b.getInt8(static_cast<uint8_t>(ch)));
				bytes.push_back(b.getInt8(0));
			}
			const size_t first = bytes.size();
			for (unsigned i = f->arg_size(); i < c->arg_size(); i++) {
				Value *v = c->getArgOperand(i);
				bytes.resize(first + alignTo(bytes.size() - first, dl.getABITypeAlign(v->getType())), b.getInt8(0));
				const size_t end = bytes.size() + dl.getTypeAllocSize(v->getType());
				Type *whole = b.getIntNTy(static_cast<unsigned>(dl.getTypeSizeInBits(v->getType())));
				v = v->getType()->isPointerTy() ? b.CreatePtrToInt(v, whole) : b.CreateBitCast(v, whole);
				for (unsigned bit = 0; bit < whole->getIntegerBitWidth(); bit += 8)
					bytes.push_back(b.CreateZExtOrTrunc(b.CreateLShr(v, bit), u8));
				bytes.resize(end, b.getInt8(0));
			}
			const uint32_t arguments = static_cast<uint32_t>(bytes.size() - first);
			if (size && size->getZExtValue() != arguments && !size->isMinusOne())
				return "a log's arguments of a type not supported yet";
			bytes.resize((bytes.size() + 4) & ~size_t(3), b.getInt8(0));
			const uint32_t total = static_cast<uint32_t>(bytes.size());

			Value *at = b.CreateCall(address);
			b.SetInsertPoint(SplitBlockAndInsertIfThen(b.CreateICmpNE(at, b.getInt64(0)), c, false));
			auto word = [&](Value *offset) { return b.CreateIntToPtr(b.CreateAdd(at, b.CreateZExt(offset, u64)), PointerType::get(m.getContext(), 1)); };
			auto read = [&](unsigned offset) { return b.CreateAlignedLoad(u32, word(b.getInt32(offset)), Align(4)); };
			// from debug (2) through info (1), default (0) and error (16) to fault (17): 0 to 4
			type = b.CreateZExtOrTrunc(type, u32);
			Value *level = b.CreateSelect(b.CreateICmpUGE(type, b.getInt32(16)), b.CreateSub(type, b.getInt32(13)), b.CreateSub(b.getInt32(2), type));
			Value *capacity = read(RDNA4_MTLC_LOG_CAPACITY);
			Value *wanted = b.CreateAnd(b.CreateICmpUGE(level, read(RDNA4_MTLC_LOG_LEVEL)), b.CreateICmpULT(read(RDNA4_MTLC_LOG_USED), capacity));
			b.SetInsertPoint(SplitBlockAndInsertIfThen(wanted, b.GetInsertPoint(), false));
			Value *used = b.CreateAtomicRMW(AtomicRMWInst::Add, word(b.getInt32(RDNA4_MTLC_LOG_USED)), b.getInt32(total), Align(4), AtomicOrdering::Monotonic,
			                                m.getContext().getOrInsertSyncScopeID("agent"));
			b.SetInsertPoint(SplitBlockAndInsertIfThen(b.CreateICmpULE(b.CreateAdd(used, b.getInt32(total)), capacity), b.GetInsertPoint(), false));
			for (uint32_t i = 0; i < total; i += 4) {
				Value *w = i == 0 ? b.getInt32(total) : i == 4 ? b.getInt32(arguments) : i == 8 ? type : nullptr;
				for (unsigned k = 0; k < 4 && i >= 12; k++) {
					Value *one = b.CreateShl(b.CreateZExt(bytes[i + k], u32), 8 * k);
					w = w ? b.CreateOr(w, one) : one;
				}
				b.CreateAlignedStore(w, word(b.CreateAdd(used, b.getInt32(RDNA4_MTLC_LOG_RECORDS + i))), Align(4));
			}
			c->eraseFromParent();
		}
		f->eraseFromParent();
	}
	log->eraseFromParent();
	return "";
}

// Shader validation (MTL_SHADER_VALIDATION; RDNA4_AIR2AMDGPU_CHECK from the native driver, whose tables have the encoder's block). An access
// outside its buffer or to a null texture is left out, a load gives 0, and it is reported with its place in the source, as Metal does: its checks are
// put in by Apple's compiler, which does not make our code. The pointer an access starts from is looked up once in the list of the buffers
// (rtlib.c); what is made of it, through phis and selects too, keeps that buffer's range. A program's own arrays have theirs in their type; a
// function's local ones are not checked (nor are they by Metal's).
// ponytail: an address in no known buffer (a freed one's, an acceleration structure's) is let through, and so are matrix and tensor loads.
class AccessChecks {
	Module &m;
	const DataLayout &dl;
	Function *const entry;
	const uint32_t number;
	unsigned sites = 0;
	std::string text;
	DenseMap<const Argument *, unsigned> groupBuffers;
	DenseMap<Value *, Value *> ranges;
	DenseMap<Function *, Value *> blocks;

	static Value *under(Value *v) {
		for (;;)
			if (auto *g = dyn_cast<GEPOperator>(v))
				v = g->getPointerOperand();
			else if (Operator::getOpcode(v) == Instruction::BitCast || Operator::getOpcode(v) == Instruction::AddrSpaceCast)
				v = cast<Operator>(v)->getOperand(0);
			else
				return v;
	}
	static BasicBlock::iterator start(Function *f) { return f->getEntryBlock().getFirstNonPHIOrDbgOrAlloca(); }
	Value *block(Function *f) {
		Value *&at = blocks[f];
		if (!at)
			at = CallInst::Create(m.getOrInsertFunction("air.rdna4_checks", Type::getInt64Ty(m.getContext())), "checks", start(f));
		return at;
	}
	Value *pair(IRBuilder<> &b, Value *from, Value *to) {
		Value *v = PoisonValue::get(FixedVectorType::get(b.getInt64Ty(), 2));
		return b.CreateInsertElement(b.CreateInsertElement(v, from, uint64_t(0)), to, 1);
	}
	Value *range(Value *p, Function *f) {
		Value *const v = under(p);
		if (Value *known = ranges.lookup(v))
			return known;
		IRBuilder<> b(m.getContext());
		if (auto *phi = dyn_cast<PHINode>(v)) {
			b.SetInsertPoint(phi);
			PHINode *r = b.CreatePHI(FixedVectorType::get(b.getInt64Ty(), 2), phi->getNumIncomingValues());
			ranges[v] = r;
			for (unsigned i = 0; i < phi->getNumIncomingValues(); i++)
				r->addIncoming(range(phi->getIncomingValue(i), f), phi->getIncomingBlock(i));
			return r;
		}
		if (auto *s = dyn_cast<SelectInst>(v)) {
			Value *yes = range(s->getTrueValue(), f), *no = range(s->getFalseValue(), f);
			b.SetInsertPoint(s->getNextNode());
			return ranges[v] = b.CreateSelect(s->getCondition(), yes, no);
		}
		if (isa<GlobalVariable>(v))
			return ranges[v] = pair(b, b.getInt64(0), b.getInt64(~0ull));
		auto *made = dyn_cast<Instruction>(v);
		blocks.count(f) || block(f);
		if (made)
			b.SetInsertPoint(made->getNextNode());
		else
			b.SetInsertPoint(cast<Instruction>(block(f))->getNextNode());
		if (v->getType()->getPointerAddressSpace() == 3) {
			auto *a = dyn_cast<Argument>(v);
			if (!a || !groupBuffers.count(a))
				return ranges[v] = pair(b, b.getInt64(0), b.getInt64(~0ull));
			Value *at = b.CreatePtrToInt(v, b.getInt64Ty());
			Value *bytes = b.CreateCall(m.getOrInsertFunction("air.rdna4_group_bytes", b.getInt32Ty(), b.getInt32Ty()), {b.getInt32(groupBuffers[a])});
			Value *off = b.CreateICmpEQ(block(f), b.getInt64(0));   // (a table without the lengths either)
			return ranges[v] = pair(b, b.CreateSelect(off, b.getInt64(0), at), b.CreateSelect(off, b.getInt64(~0ull), b.CreateAdd(at, b.CreateZExt(bytes, b.getInt64Ty()))));
		}
		return ranges[v] = callRtlib(b, "rdna4_rt_buffer_of", FixedVectorType::get(b.getInt64Ty(), 2), {block(f), b.CreatePtrToInt(v, b.getInt64Ty())});
	}
	// Whether the `bytes` at p are in what p points into, nullptr: they are; from its start, and p as an address of the same kind
	Value *inside(IRBuilder<> &b, Value *p, Value *bytes, Value *&from, Value *&at) {
		Value *const v = under(p);
		uint64_t size = 0;
		if (!is_contained({1u, 2u, 3u}, v->getType()->getPointerAddressSpace()))
			return nullptr;
		if (auto *g = dyn_cast<GlobalVariable>(v)) {
			size = dl.getTypeAllocSize(g->getValueType());
			from = b.getInt64(0), at = b.getInt64(0);
			for (Value *q = p; q != v; q = cast<Operator>(q)->getOperand(0))
				if (auto *g = dyn_cast<GEPOperator>(q))
					at = b.CreateAdd(at, b.CreateSExtOrTrunc(emitGEPOffset(&b, dl, g), b.getInt64Ty()));
			Value *in = b.CreateAnd(b.CreateICmpULE(at, b.getInt64(size)), b.CreateICmpULE(bytes, b.CreateSub(b.getInt64(size), at)));
			return isa<ConstantInt>(in) && cast<ConstantInt>(in)->isOne() ? nullptr : in;
		}
		Value *const r = range(p, b.GetInsertBlock()->getParent());
		from = b.CreateExtractElement(r, uint64_t(0));
		at = b.CreatePtrToInt(p, b.getInt64Ty());
		Value *const to = b.CreateExtractElement(r, 1);
		return b.CreateAnd(b.CreateAnd(b.CreateICmpUGE(at, from), b.CreateICmpULE(at, to)), b.CreateICmpULE(bytes, b.CreateSub(to, at)));
	}
	uint32_t site(const Instruction &i, const char *what, unsigned space) {
		const DILocation *at = i.getDebugLoc().get();
		while (at && at->getInlinedAt() && at->getFilename().contains("/include/metal/"))   // (atomic_fetch_add_explicit's: where it is called)
			at = at->getInlinedAt();
		const DISubprogram *in = at ? at->getScope()->getSubprogram() : nullptr;
		SmallString<128> file(at ? at->getFilename() : "");
		if (at && !sys::path::is_absolute(file)) {
			file = at->getDirectory().empty() ? "/" : at->getDirectory();
			sys::path::append(file, at->getFilename());
		}
		text += (Twine(what) + "\t" + (space == 3 ? "threadgroup" : "device") + "\t" + Twine(at ? at->getLine() : 0) + "\t" +
		         Twine(at ? at->getColumn() : 0) + "\t" + (in ? in->getName() : entry->getName()) + "\t" + file + "\n").str();
		return sites++;
	}
	// i only where `in` holds, 0 in its place and a report elsewhere
	void onlyIf(Instruction *i, Value *in, uint32_t place, Value *from, Value *at) {
		Instruction *yes = nullptr, *no = nullptr;
		SplitBlockAndInsertIfThenElse(in, i->getIterator(), &yes, &no);
		BasicBlock *const after = i->getParent();
		IRBuilder<> b(no);
		callRtlib(b, "rdna4_rt_report", b.getVoidTy(), {block(i->getFunction()), b.getInt32(number), b.getInt32(place), from, at});
		if (!i->getType()->isVoidTy()) {
			PHINode *r = PHINode::Create(i->getType(), 2, "", after->begin());
			i->replaceAllUsesWith(r);
			r->addIncoming(i, yes->getParent());
			r->addIncoming(Constant::getNullValue(i->getType()), no->getParent());
			if (Value *known = ranges.lookup(i))
				ranges[r] = known;
		}
		i->moveBefore(yes->getIterator());
	}
	// i only where all of its accesses are inside
	struct Access { Value *at; Value *bytes; const char *what; };
	void guard(Instruction *i, ArrayRef<Access> accesses) {
		for (const Access &a : accesses) {
			IRBuilder<> b(i);
			Value *from = nullptr, *at = nullptr, *in = inside(b, a.at, a.bytes, from, at);
			if (in)
				onlyIf(i, in, site(*i, a.what, under(a.at)->getType()->getPointerAddressSpace()), from, at);
		}
	}
	// A handle from an array of textures (a byval argument): past its end a null one, for guardTexture to report
	bool guardHandle(LoadInst *l) {
		auto *a = dyn_cast<Argument>(under(l->getPointerOperand()));
		if (!a || !a->hasByValAttr() || !l->getType()->isPointerTy())
			return false;
		IRBuilder<> b(l);
		Value *at = b.getInt64(0);
		for (Value *q = l->getPointerOperand(); q != a; q = cast<Operator>(q)->getOperand(0))
			if (auto *g = dyn_cast<GEPOperator>(q))
				at = b.CreateAdd(at, b.CreateSExtOrTrunc(emitGEPOffset(&b, dl, g), b.getInt64Ty()));
		Value *in = b.CreateICmpULE(at, b.getInt64(dl.getTypeAllocSize(a->getParamByValType()) - dl.getPointerSize()));
		if (isa<Constant>(in) && cast<Constant>(in)->isOneValue())
			return true;
		l->setOperand(0, b.CreateSelect(in, l->getPointerOperand(), a));
		b.SetInsertPoint(l->getNextNode());
		auto *s = cast<SelectInst>(b.CreateSelect(in, l, Constant::getNullValue(l->getType())));
		l->replaceUsesWithIf(s, [&](Use &u) { return u.getUser() != s; });
		return true;
	}
	// Whether a call samples, reads, writes or asks something of the texture that is its first argument
	static bool ofTexture(const Instruction &i) {
		auto *c = dyn_cast<CallInst>(&i);
		if (!c || !c->getCalledFunction() || !c->arg_size() || !c->getArgOperand(0)->getType()->isPointerTy())
			return false;
		const StringRef name = c->getCalledFunction()->getName();
		return name.starts_with("air.") && (name.contains("_texture_") || name.contains("_depth_")) && !name.contains("_null_texture");
	}
	// c only where its texture is not null: neither a handle of 0 (an argument buffer's), whose T# must not be read, nor an unbound slot
	void guardTexture(CallInst *c) {
		const uint32_t place = site(*c, "texture", 1);
		IRBuilder<> b(c);
		Value *const t = c->getArgOperand(0), *const none = b.getInt64(0);
		onlyIf(c, b.CreateICmpNE(b.CreatePtrToInt(t, b.getInt64Ty()), none), place, none, none);
		b.SetInsertPoint(c);
		onlyIf(c, b.CreateNot(b.CreateCall(m.getOrInsertFunction("air.is_null_texture_2d", b.getInt1Ty(), t->getType()), {t})), place, none, none);
	}

public:
	AccessChecks(Module &m, Function *entry, uint32_t number) : m(m), dl(m.getDataLayout()), entry(entry), number(number) {}
	std::string run() {
		if (NamedMDNode *kernels = m.getNamedMetadata("air.kernel"))
			for (const MDNode *k : kernels->operands())
				if (k->getNumOperands() >= 3 && mdconst::dyn_extract<Function>(k->getOperand(0)) == entry)
					for (const MDOperand &one : cast<MDNode>(k->getOperand(2))->operands()) {
						const auto *a = cast<MDNode>(one);
						int64_t place = -1, space = 0;
						for (unsigned i = 1; i + 1 < a->getNumOperands(); i++)
							if (mdString(a, i) == "air.location_index")
								place = mdInt(a, i + 1);
							else if (mdString(a, i) == "air.address_space")
								space = mdInt(a, i + 1);
						if (space == 3 && place >= 0 && place < 16 && mdInt(a, 0) < entry->arg_size())
							groupBuffers[entry->getArg(mdInt(a, 0))] = place;
					}
		SetVector<Function *> reached;   // from the entry: a library has other functions
		reached.insert(entry);
		for (unsigned n = 0; n < reached.size(); n++)
			for (Instruction &i : instructions(*reached[n]))
				for (Value *o : i.operands())
					if (auto *f = dyn_cast<Function>(o->stripPointerCasts()); f && !f->isDeclaration())
						reached.insert(f);
		for (Function *const each : reached) {
			Function &f = *each;
			loadsThroughSelects(f);   // (a table chosen as it runs has no address to compare)
			// nothing here promises that a pointer is good
			for (Argument &a : f.args())
				for (Attribute::AttrKind kind : {Attribute::NonNull, Attribute::Dereferenceable, Attribute::DereferenceableOrNull})
					a.removeAttr(kind);
			SmallVector<Instruction *, 64> found;
			for (Instruction &i : instructions(f)) {
				if (auto *g = dyn_cast<GetElementPtrInst>(&i))
					g->setNoWrapFlags(GEPNoWrapFlags::none());
				if (i.mayReadOrWriteMemory() || ofTexture(i))
					found.push_back(&i);
			}
			for (Instruction *i : found) {
				Type *const i64 = Type::getInt64Ty(m.getContext());
				auto sized = [&](Type *t) -> Value * { return ConstantInt::get(i64, dl.getTypeStoreSize(t).getFixedValue()); };
				if (auto *l = dyn_cast<LoadInst>(i)) {
					l->setMetadata(LLVMContext::MD_nonnull, nullptr), l->setMetadata(LLVMContext::MD_dereferenceable, nullptr);
					if (!guardHandle(l))
						guard(l, {{l->getPointerOperand(), sized(l->getType()), "load"}});
				} else if (auto *s = dyn_cast<StoreInst>(i)) {
					guard(s, {{s->getPointerOperand(), sized(s->getValueOperand()->getType()), "store"}});
				} else if (auto *c = dyn_cast<MemTransferInst>(i)) {
					Value *n = IRBuilder<>(c).CreateZExtOrTrunc(c->getLength(), i64);
					guard(c, {{c->getRawDest(), n, "store"}, {c->getRawSource(), n, "load"}});
				} else if (auto *c = dyn_cast<MemSetInst>(i)) {
					guard(c, {{c->getRawDest(), IRBuilder<>(c).CreateZExtOrTrunc(c->getLength(), i64), "store"}});
				} else if (ofTexture(*i)) {
					guardTexture(cast<CallInst>(i));
				} else if (auto *c = dyn_cast<CallInst>(i); c && c->getCalledFunction()) {
					const StringRef name = c->getCalledFunction()->getName();
					if (!name.starts_with("air.atomic.global.") && !name.starts_with("air.atomic.local."))
						continue;
					const bool wide = name.ends_with("64"), load = name.contains(".load.");
					guard(c, {{c->getArgOperand(0), ConstantInt::get(i64, wide ? 8 : 4), load ? "load" : "store"}});
				}
			}
		}
		text.resize((text.size() + 4) & ~size_t(3), '\0');
		const uint32_t head[2] = {number, static_cast<uint32_t>(text.size())};
		static_assert(sizeof(RDNA4_MTLC_SITES) == 16);
		return std::string(RDNA4_MTLC_SITES, sizeof(RDNA4_MTLC_SITES)) + std::string(reinterpret_cast<const char *>(head), sizeof(head)) + text;
	}
};

static std::string translate(StringRef input, StringRef requested, Kernel &out) {
	const bool primitiveId = requested.consume_back(kPrimitiveId);
	const bool drawsMesh = requested.consume_back(kMeshVertex);   // the vertex function that draws what this mesh function makes
	std::vector<LinkEntry> linkedFns;
	std::vector<StringRef> libraries;
	if (input.starts_with("RDLK")) {
		linkedFns = linkEntries(input);
		if (linkedFns.empty())
			return "a malformed container of linked functions";
		input = linkedFns[0].data;
		for (size_t i = 1; i < linkedFns.size();)   // (the dynamic libraries' modules: no functions of the pipeline's)
			if (linkedFns[i].name.empty()) {
				libraries.push_back(linkedFns[i].data);
				linkedFns.erase(linkedFns.begin() + i);
			} else {
				i++;
			}
	}
	std::string found = requested.str();
	const StringRef bitcode = input.starts_with("MTLB") ? functionBitcode(input, requested, found) : input;
	const StringRef fname = found;
	if (bitcode.empty())
		return "no function " + requested.str() + " in the metallib";
	LLVMContext ctx;
	SMDiagnostic diag;
	std::unique_ptr<Module> m = parseIR(MemoryBufferRef(bitcode, "air"), diag, ctx);
	if (!m)
		return "cannot read the AIR: " + diag.getMessage().str();
	bool imports = dropImportTables(*m);
	if (const std::string why = linkFunctions(*m, linkedFns, fname, imports); !why.empty())
		return why;
	if (imports || !libraries.empty())
		if (const std::string why = linkLibraries(*m, libraries, fname); !why.empty())
			return why;
	keepInfinities(*m);
	const bool checked = getenv("RDNA4_AIR2AMDGPU_CHECK") && getenv("RDNA4_DRAW_SCRATCH") && m->getFunction(fname);
	std::string sites;
	if (checked)
		sites = AccessChecks(*m, m->getFunction(fname), static_cast<uint32_t>(xxh3_64bits(bitcode) ^ xxh3_64bits(fname))).run();
	if (const std::string why = lowerIndirectCommands(*m); !why.empty())
		return why;
	if (const std::string why = lowerLogs(*m); !why.empty())
		return why;
	Function *air = m->getFunction(fname);
	for (const char *list : {"air.vertex", "air.fragment"})
		for (unsigned i = 0; air && m->getNamedMetadata(list) && i < m->getNamedMetadata(list)->getNumOperands(); i++)
			if (const MDNode *md = m->getNamedMetadata(list)->getOperand(i); mdconst::dyn_extract<Function>(md->getOperand(0)) == air) {
				const std::string why = translateShader(*m, air, md, list[4] == 'v', out, primitiveId);
				out.hsaco += why.empty() ? sites : "";   // (after the records, whose readers stop at theirs)
				return why;
			}
	NamedMDNode *kernels = m->getNamedMetadata("air.kernel");
	const MDNode *args = nullptr;
	for (unsigned i = 0; kernels && i < kernels->getNumOperands(); i++) {
		const MDNode *k = kernels->getOperand(i);
		if (k->getNumOperands() >= 3 && mdconst::dyn_extract<Function>(k->getOperand(0)) == air)
			args = dyn_cast<MDNode>(k->getOperand(2));
	}
	uint32_t meshNote[RDNA4_MTLC_MESH_WORDS] = {};   // a mesh or object function's, a kernel from here on (mesh.hpp)
	SmallPtrSet<const Function *, 16> called;
	const bool anywhere = air && loadsPointers(air, called);   // (before the body is replaced or changed)
	for (const char *list : {"air.mesh", "air.object"})
		for (unsigned i = 0; air && !args && m->getNamedMetadata(list) && i < m->getNamedMetadata(list)->getNumOperands(); i++)
			if (const MDNode *md = m->getNamedMetadata(list)->getOperand(i); mdconst::dyn_extract<Function>(md->getOperand(0)) == air) {
				const bool mesh = list[4] == 'm';
				if (mesh && drawsMesh) {
					MeshLayout layout;
					if (const std::string why = meshLayout(cast<MDNode>(md->getOperand(2)), layout); !why.empty())
						return why;
					air = meshVertex(*m, (fname + kMeshVertex).str(), layout, md);
					return translateShader(*m, air, md, true, out);
				}
				if (const std::string why = meshKernel(*m, air, md, mesh, args, meshNote); !why.empty())
					return why;
			}
	if (!air || !args || drawsMesh)
		return "no AIR kernel named " + fname.str();

	// What each argument of the AIR function is.
	enum Role { Buffer, PosInGrid, PosInGroup, GroupInGrid, GroupSize, EnqueuedGroupSize, GridSize, IndexInGroup, Lane, SimdInGroup, SimdWidth,
	            SimdsInGroup, SimdsInFullGroup, QuadInGroup, QuadLane, QuadsInGroup, QuadsInFullGroup, Texture, Sampler, GroupsInGrid, GroupBuffer, StageAttribute, StageSize, StageOrigin, Unused };
	struct Arg { Role role; int location; };
	std::map<unsigned, Arg> roles;
	int maxLocation = -1;
	uint32_t written = 0, constOnly = 0, notConstOnly = 0, texturesWritten = 0, groupBuffers = 0;
	const int maxTextures = getenv("RDNA4_DRAW_SCRATCH") ? RDNA4_MTLC_MAX_TEXTURES : 16;   // (the native driver's tables, the paravirtual host's)
	int textures = 0;              // its highest texture index + 1
	bool textureHandles = false;   // it reads RDNA4_MTLC_KERNEL_TEXTURE_HANDLES
	bool stageIn = false;       // it takes the kernargs of a [[stage_in]]
	uint32_t attributes = 0;   // bit n: it reads attribute n
	for (const MDOperand &op : args->operands()) {
		const auto *a = cast<MDNode>(op);
		const unsigned index = static_cast<unsigned>(mdInt(a, 0));
		const std::string kind = mdString(a, 1);
		if (kind == "air.buffer" && index < air->arg_size() && air->getArg(index)->getType() == PointerType::get(ctx, 3)) {
			int location = -1;
			for (unsigned k = 2; k + 1 < a->getNumOperands(); k++) {
				if (mdString(a, k) == "air.location_index")
					location = static_cast<int>(mdInt(a, k + 1));
			}
			if (location < 0)
				location = static_cast<int>(groupBuffers);
			if (location < 0 || location > 15)
				return "argument " + std::to_string(index) + ": threadgroup buffer only at indices 0-15 so far";
			roles[index] = {GroupBuffer, location};
			groupBuffers++;
		} else if (kind == "air.buffer" || kind == "air.indirect_buffer" || kind == "air.primitive_acceleration_structure" ||
		           kind == "air.instance_acceleration_structure" ||
		           kind == "air.visible_function_table" || kind == "air.intersection_function_table") {   // the structures and tables: their address, as a buffer's
			int location = -1;
			bool writes = false;
			for (unsigned k = 2; k < a->getNumOperands(); k++) {
				if (mdString(a, k) == "air.location_index")
					location = static_cast<int>(mdInt(a, k + 1));
				writes |= mdString(a, k) == "air.read_write" || mdString(a, k) == "air.write";
			}
			if (location < 0 || location > 31 || index >= air->arg_size() ||
			    (air->getArg(index)->getType() != PointerType::get(ctx, 1) && air->getArg(index)->getType() != PointerType::get(ctx, 2)))
				return "argument " + std::to_string(index) + ": only device and constant buffers are supported so far";
			roles[index] = {Buffer, location};
			written |= writes ? 1u << location : 0;
			if (!writes && air->getArg(index)->getType() == PointerType::get(ctx, 2))
				constOnly |= 1u << location;
			else
				notConstOnly |= 1u << location;
			maxLocation = location > maxLocation ? location : maxLocation;
		} else if (kind == "air.texture" || kind == "air.sampler") {
			int location = -1;
			bool writes = false;
			for (unsigned k = 2; k < a->getNumOperands(); k++) {
				if (k + 1 < a->getNumOperands() && mdString(a, k) == "air.location_index")
					location = static_cast<int>(mdInt(a, k + 1));
				writes |= mdString(a, k) == "air.read_write" || mdString(a, k) == "air.write";
			}
			const int most = kind == "air.texture" ? maxTextures : 16;
			if (location < 0 || location >= most)
				return "argument " + std::to_string(index) + ": " + kind + " only at indices 0-" + std::to_string(most - 1) + " so far";
			roles[index] = {kind == "air.texture" ? Texture : Sampler, location};
			texturesWritten |= kind == "air.texture" && writes && location < 16 ? 1u << location : 0;
			textures = std::max(textures, kind == "air.texture" ? location + 1 : 0);
		} else if (kind == "air.thread_position_in_grid") {
			roles[index] = {PosInGrid, -1};
		} else if (kind == "air.thread_position_in_threadgroup") {
			roles[index] = {PosInGroup, -1};
		} else if (kind == "air.threadgroup_position_in_grid") {
			roles[index] = {GroupInGrid, -1};
		} else if (kind == "air.threads_per_threadgroup") {
			roles[index] = {GroupSize, -1};
		} else if (kind == "air.dispatch_threads_per_threadgroup") {
			roles[index] = {EnqueuedGroupSize, -1};
		} else if (kind == "air.threads_per_grid") {
			roles[index] = {GridSize, -1};
		} else if (kind == "air.threadgroups_per_grid") {
			roles[index] = {GroupsInGrid, -1};
		} else if (kind == "air.thread_index_in_threadgroup") {
			roles[index] = {IndexInGroup, -1};
		} else if (kind == "air.thread_index_in_simdgroup") {
			roles[index] = {Lane, -1};
		} else if (kind == "air.simdgroup_index_in_threadgroup") {
			roles[index] = {SimdInGroup, -1};
		} else if (kind == "air.quadgroup_index_in_threadgroup") {
			roles[index] = {QuadInGroup, -1};
		} else if (kind == "air.thread_index_in_quadgroup") {
			roles[index] = {QuadLane, -1};
		} else if (kind == "air.quadgroups_per_threadgroup") {
			roles[index] = {QuadsInGroup, -1};
		} else if (kind == "air.threads_per_simdgroup") {
			roles[index] = {SimdWidth, -1};
		} else if (kind == "air.simdgroups_per_threadgroup") {
			roles[index] = {SimdsInGroup, -1};
		} else if (kind == "air.dispatch_simdgroups_per_threadgroup") {
			roles[index] = {SimdsInFullGroup, -1};
		} else if (kind == "air.dispatch_quadgroups_per_threadgroup") {
			roles[index] = {QuadsInFullGroup, -1};
		} else if (kind == "air.stage_in") {   // one member of the [[stage_in]] struct
			int location = -1;
			bool unused = false;
			for (unsigned k = 2; k < a->getNumOperands(); k++) {
				if (k + 1 < a->getNumOperands() && mdString(a, k) == "air.location_index")
					location = static_cast<int>(mdInt(a, k + 1));
				unused |= mdString(a, k) == "air.arg_unused";
			}
			if (location < 0 || location > 30)
				return "argument " + std::to_string(index) + ": an attribute only at indices 0-30";
			roles[index] = {unused ? Unused : StageAttribute, location};
			if (!unused)
				stageIn = true, attributes |= 1u << location;
		} else if (kind == "air.stage_in_grid_size" || kind == "air.stage_in_grid_origin") {
			roles[index] = {kind.back() == 'e' ? StageSize : StageOrigin, -1};
			stageIn = true;
		} else {
			return "argument " + std::to_string(index) + ": " + kind + " is not supported yet";
		}
	}
	if (roles.size() != air->arg_size())
		return "not every argument of the AIR function is described";
	if (stageIn && !getenv("RDNA4_DRAW_SCRATCH"))   // the paravirtual host does not fill those kernargs
		return "[[stage_in]] of a kernel is only supported by the native driver";

	// The kernel: kernargs as documented above.
	const unsigned nBuffers = static_cast<unsigned>(maxLocation + 1);
	SmallVector<Type *, 40> params;
	params.reserve(nBuffers + 7);
	for (unsigned loc = 0; loc < nBuffers; loc++) {
		const bool isConst = (constOnly & (1u << loc)) && !(notConstOnly & (1u << loc));
		params.push_back(PointerType::get(ctx, isConst ? 4 : 1));
	}
	for (unsigned k = 0; k < 6; k++)
		params.push_back(Type::getInt32Ty(ctx));
	params.push_back(Type::getInt64Ty(ctx));   // the texture and sampler table
	const unsigned records = Log2_32(attributes) + 1;   // (0 for none)
	if (stageIn) {
		Type *i32 = Type::getInt32Ty(ctx), *i64 = Type::getInt64Ty(ctx);
		params.append({i32, i32, i32, i32, i32, i32, i64, i32, i32});
		for (unsigned k = 0; k < records; k++)
			params.append({i64, i32, i32, i32, i32});
	}
	const std::string name = air->getName().str();
	const bool known = !checked && knownGemm(*m, air, requested, args);
	// Whether the matrix units may do its products (matrixUnitsLoop): tried first, and its lane's and SIMD group's numbers made of what
	// says they are that.
	// (compiled twice when the units turn out not to fit, so only where there is half or bfloat to widen)
	const bool matrices = !known && any_of(*m, [](const Function &f) { return f.getName().starts_with("air.simdgroup_matrix_8x8_multiply_accumulate."); }) &&
	                      any_of(*m, [](const Function &f) {
		                      return any_of(instructions(f), [](const Instruction &i) { return isa<FPExtInst>(i) || i.getType()->getScalarType()->is16bitFPTy(); });
	                      });
	air->setName(name + ".air");
	air->setLinkage(GlobalValue::InternalLinkage);
	air->addFnAttr(Attribute::AlwaysInline);
	// The kernel's symbol: at most 63 bytes, what the runtime loads by (RDNA4_MAX_NAME, NUL included); the only one in its code object, so
	// a longer name is cut (Core Image's stitched kernels'; RDNA4MTLDevice.mm and the paravirtual host load by the same cut name)
	Function *kernel = Function::Create(FunctionType::get(Type::getVoidTy(ctx), params, false), GlobalValue::ExternalLinkage, name.substr(0, 63),
	                                    m.get());
	kernel->setCallingConv(CallingConv::AMDGPU_KERNEL);
	// The largest group: Metal's 1024, or what the kernel says of itself (max_total_threads_per_threadgroup), which gives each wave of a small
	// one all 256 registers (MLX's convolution spilled with 192). Only for a driver that keeps larger groups from it (RDNA4_AIR2AMDGPU_GROUPS)
	unsigned largest = 1024, said = 0;   // (said: for the pipeline's maxTotalThreadsPerThreadgroup, 0: nothing)
	air->getFnAttribute("max-work-group-size").getValueAsString().getAsInteger(10, said);
	said = said <= 1024 ? said : 0;
	if (said && getenv("RDNA4_AIR2AMDGPU_GROUPS"))
		largest = said;
	const bool rayStack = !known && !meshNote[0] && rayStackWanted(*air);
	if (rayStack)   // (its groups' size is the driver's to keep: said here it would mean twice the registers, and so fewer waves, slower)
		kernel->addFnAttr("rdna4-ray-stack");
	kernel->addFnAttr("amdgpu-flat-work-group-size", known ? "128,128" : (Twine("1,") + Twine(largest >= 1 && largest <= 1024 ? largest : 1024)).str());
	kernel->addFnAttr("rdna4-size-x-arg", std::to_string(nBuffers));   // threads_per_threadgroup.x (ldsRowShare)
	const char *wavesEnv = getenv("RDNA4_AIR2AMDGPU_WAVES");
	if (wavesEnv && wavesEnv[0] && strcmp(wavesEnv, "0"))
		kernel->addFnAttr("amdgpu-waves-per-eu", wavesEnv);
	for (const char *a : {"amdgpu-no-dispatch-ptr", "amdgpu-no-queue-ptr", "amdgpu-no-dispatch-id", "amdgpu-no-implicitarg-ptr",
	                      "amdgpu-no-heap-ptr", "amdgpu-no-hostcall-ptr", "amdgpu-no-multigrid-sync-arg", "amdgpu-no-completion-action",
	                      "amdgpu-no-default-queue", "amdgpu-no-lds-kernel-id"})
		kernel->addFnAttr(a);
	for (const auto &[idx, arg] : roles) {
		if (arg.role != Buffer)
			continue;
		const unsigned loc = static_cast<unsigned>(arg.location);
		Argument *srcArg = air->getArg(idx);
		if (srcArg->hasAttribute(Attribute::ReadOnly) || !(written & (1u << loc))) {
			if (!kernel->hasParamAttribute(loc, Attribute::WriteOnly))
				kernel->addParamAttr(loc, Attribute::ReadOnly);
		} else if (srcArg->hasAttribute(Attribute::WriteOnly)) {
			if (!kernel->hasParamAttribute(loc, Attribute::ReadOnly))
				kernel->addParamAttr(loc, Attribute::WriteOnly);
		}
		if (srcArg->hasAttribute("air-buffer-no-alias") || srcArg->getType() == PointerType::get(ctx, 2))
			kernel->addParamAttr(loc, Attribute::NoAlias);
	}
	IRBuilder<> b(BasicBlock::Create(ctx, "entry", kernel));
	Value *group[3], *item[3], *size[3], *actual[3], *grid[3], *pos[3], *groups[3];
	const Intrinsic::ID groupId[3] = {Intrinsic::amdgcn_workgroup_id_x, Intrinsic::amdgcn_workgroup_id_y, Intrinsic::amdgcn_workgroup_id_z};
	const Intrinsic::ID itemId[3] = {Intrinsic::amdgcn_workitem_id_x, Intrinsic::amdgcn_workitem_id_y, Intrinsic::amdgcn_workitem_id_z};
	Value *inside = b.getTrue();
	Value *rawGroup[3];
	for (unsigned d = 0; d < 3; d++) {
		rawGroup[d] = b.CreateIntrinsic(groupId[d], {});
		item[d] = b.CreateIntrinsic(itemId[d], {});
		size[d] = kernel->getArg(nBuffers + d);
		grid[d] = kernel->getArg(nBuffers + 3 + d);
		groups[d] = b.CreateUDiv(b.CreateAdd(grid[d], b.CreateSub(size[d], b.getInt32(1))), size[d]);   // whole and partial groups
		group[d] = rawGroup[d];
	}
	// The hardware's workgroup id is 16 bits in Y and Z (DISPATCH_DIRECT counts too, 65535 at most), Metal's threadgroup grids are not (ggml's
	// cpy: one group per row in Y, 524281 of them). The host folds the excess into X: it launches gx * ny * nz groups in X (ny, nz = the
	// 65535-chunks of Y and Z) and min(gy, 65535) x min(gz, 65535) in Y and Z (foldGroups in RDNA4MTLDevice.mm); here the id is unfolded.
	// Only for a grid of more than 65535 threads in Y or Z, the only ones that can have so many groups: the divisions, in every wave of every
	// kernel, were most of a small one's instructions (a one-line copy: 150 of 180, 2026-12-23).
	{
		BasicBlock *entry = b.GetInsertBlock(), *folded = BasicBlock::Create(ctx, "folded", kernel), *unfolded = BasicBlock::Create(ctx, "unfolded", kernel);
		b.CreateCondBr(b.CreateICmpUGT(b.CreateBinaryIntrinsic(Intrinsic::umax, grid[1], grid[2]), b.getInt32(65535)), folded, unfolded);
		b.SetInsertPoint(folded);
		Value *one = b.getInt32(1), *lim = b.getInt32(65535);
		auto chunks = [&](Value *g) { return b.CreateBinaryIntrinsic(Intrinsic::umax, b.CreateUDiv(b.CreateAdd(g, b.getInt32(65534)), lim), one); };
		auto whole = [&](unsigned d) { return b.CreateUDiv(b.CreateAdd(grid[d], b.CreateSub(size[d], one)), size[d]); };
		Value *gx = b.CreateBinaryIntrinsic(Intrinsic::umax, whole(0), one), *ny = chunks(whole(1));
		Value *t = b.CreateUDiv(rawGroup[0], gx);
		Value *id[3] = {b.CreateSub(rawGroup[0], b.CreateMul(t, gx)), b.CreateAdd(rawGroup[1], b.CreateMul(b.CreateURem(t, ny), lim)),
		                b.CreateAdd(rawGroup[2], b.CreateMul(b.CreateUDiv(t, ny), lim))};
		b.CreateBr(unfolded);
		b.SetInsertPoint(unfolded);
		for (unsigned d = 0; d < 3; d++) {
			PHINode *which = b.CreatePHI(b.getInt32Ty(), 2);
			which->addIncoming(rawGroup[d], entry), which->addIncoming(id[d], folded);
			group[d] = which;
		}
	}
	for (unsigned d = 0; d < 3; d++) {
		Value *first = b.CreateMul(group[d], size[d]);
		pos[d] = b.CreateAdd(first, item[d]);
		actual[d] = b.CreateBinaryIntrinsic(Intrinsic::umin, size[d], b.CreateSub(grid[d], first));   // Metal: a partial group's own size
		inside = b.CreateAnd(inside, b.CreateICmpULT(pos[d], grid[d]));
	}
	// The thread's index in its group, x fastest: the order the hardware packs a group into waves of 32, Metal's SIMD groups.
	Value *linear = b.CreateAdd(item[0], b.CreateMul(size[0], b.CreateAdd(item[1], b.CreateMul(size[1], item[2]))));
	Value *groupThreads = b.CreateMul(actual[0], b.CreateMul(actual[1], actual[2])), *fullGroup = b.CreateMul(size[0], b.CreateMul(size[1], size[2]));
	BasicBlock *run = BasicBlock::Create(ctx, "run", kernel), *done = BasicBlock::Create(ctx, "done", kernel);
	b.CreateCondBr(inside, run, done);
	b.SetInsertPoint(run);
	SmallVector<Value *, 16> callArgs;
	StageIn in = {};
	if (stageIn) {
		Argument *at = kernel->getArg(nBuffers + 7);
		for (Value **v : {in.origin, in.size})
			for (unsigned d = 0; d < 3; d++)
				v[d] = at++;
		in.indices = at++, in.wide = at++, in.indexCount = at++;
		for (unsigned k = 0; k < records; k++, at += 5)
			in.attributes.push_back({at, at + 1, at + 2, at + 3, at + 4});
	}
	const unsigned simd = wavesOf64(kernel->getName()) ? 64 : 32;
	auto sameSimd = [&] {   // the SIMD group's number as one value of the wave: below 32 (1024 threads a group at most, the driver's
		                    // maxTotalThreadsPerThreadgroup), which tells that offsets made of it in 16 bits do not wrap
		return b.CreateAnd(b.CreateIntrinsic(Intrinsic::amdgcn_readfirstlane, {b.getInt32Ty()}, {b.CreateLShr(linear, 5)}), 31);
	};
	// Threadgroup buffers (metal [[threadgroup(n)]] / OpenCL __local): each slot's 32-bit LDS byte offset is written into table[4 * slot]
	// by the host encoder (bytes 0..63 of the compute table are unused by textures/samplers).
	for (unsigned i = 0; i < air->arg_size(); i++) {
		const Arg &a = roles[i];
		Value *table = kernel->getArg(nBuffers + 6);
		if (a.role == GroupBuffer) {
			const unsigned slot = static_cast<unsigned>(a.location);
			Value *offPtr = b.CreateIntToPtr(b.CreateAdd(table, b.getInt64(4ull * slot)), PointerType::get(ctx, 4));
			Value *off = b.CreateLoad(b.getInt32Ty(), offPtr);
			if (matrices)   // (Metal's lengths are multiples of 16, and so are the encoder's offsets)
				off = b.CreateAnd(off, ~15u);
			callArgs.push_back(b.CreateIntToPtr(off, air->getArg(i)->getType()));
			continue;
		}
		if (a.role == StageAttribute || a.role == Unused) {
			Type *t = air->getArg(i)->getType();
			if (auto *v = dyn_cast<FixedVectorType>(t); (v && v->getNumElements() > 4) || !(t->isIntOrIntVectorTy() || t->getScalarType()->isHalfTy() || t->getScalarType()->isFloatTy()))
				return "argument " + std::to_string(i) + ": an unsupported type for an attribute";
			callArgs.push_back(a.role == Unused ? PoisonValue::get(t) : stageInAttribute(b, in, static_cast<unsigned>(a.location), pos, table, t));
			continue;
		}
		// A constant buffer (AIR's address space 2) becomes AMDGPU constant memory (address space 4) in legalize().
		const unsigned slot = static_cast<unsigned>(a.location);   // a texture's index, or a sampler's (0-15)
		// An array of textures or samplers (array<texture2d, n>: AIR passes a pointer to n handles, byval) as such an array, made here as
		// translateShader's resource() does: with the first T#'s address in its place, vkQuake's lightmap kernel (three textures) read the
		// T#'s bytes as handles and the compute queue hung on the garbage descriptors, the desktop flashing until a reboot (2026-11-18).
		auto *array = (a.role == Texture || a.role == Sampler) && air->getArg(i)->hasByValAttr() ? dyn_cast<ArrayType>(air->getParamByValType(i)) : nullptr;
		if (array) {
			const uint64_t stride = a.role == Texture ? 32 : 16;
			const uint64_t at = (a.role == Texture ? RDNA4_MTLC_TABLE_TEXTURES : RDNA4_MTLC_TABLE_SAMPLERS) + stride * slot;
			if (slot + array->getNumElements() > (a.role == Texture ? static_cast<unsigned>(maxTextures) : 16u))
				return "argument " + std::to_string(i) + ": an array of " + std::to_string(array->getNumElements()) + " past index " +
				       std::to_string(a.role == Texture ? maxTextures - 1 : 15);
			if (a.role == Texture && slot + array->getNumElements() > 16) {   // where its handles are, not a copy of up to 128 in scratch
				air->removeParamAttr(i, Attribute::ByVal);
				Value *first = b.CreateIntToPtr(b.CreateAdd(table, b.getInt64(RDNA4_MTLC_KERNEL_TEXTURE_HANDLES + 8 * slot)), PointerType::get(ctx, 4));
				callArgs.push_back(b.CreateAddrSpaceCast(first, air->getArg(i)->getType()));
				textures = std::max(textures, static_cast<int>(slot + array->getNumElements()));
				textureHandles = true;
				continue;
			}
			IRBuilder<> entry(&kernel->getEntryBlock(), kernel->getEntryBlock().getFirstInsertionPt());
			AllocaInst *handles = entry.CreateAlloca(array);
			for (unsigned e = 0; e < array->getNumElements(); e++)
				b.CreateStore(b.CreateIntToPtr(b.CreateAdd(table, b.getInt64(at + stride * e)), array->getElementType()),
				              b.CreateConstInBoundsGEP2_32(array, handles, 0, e));
			callArgs.push_back(handles);
			continue;
		}
		Value *v = a.role == Buffer      ? b.CreateAddrSpaceCast(kernel->getArg(static_cast<unsigned>(a.location)), air->getArg(i)->getType())
		         : a.role == Texture     ? b.CreateIntToPtr(b.CreateAdd(table, b.getInt64(RDNA4_MTLC_KERNEL_TEXTURE_AT(slot))), air->getArg(i)->getType())
		         : a.role == Sampler     ? b.CreateIntToPtr(b.CreateAdd(table, b.getInt64(RDNA4_MTLC_TABLE_SAMPLERS + 16 * slot)), air->getArg(i)->getType())
		         : a.role == PosInGrid   ? asType(b, air->getArg(i)->getType(), pos)
		         : a.role == PosInGroup  ? asType(b, air->getArg(i)->getType(), item)
		         : a.role == GroupInGrid ? asType(b, air->getArg(i)->getType(), group)
		         : a.role == GroupSize         ? asType(b, air->getArg(i)->getType(), actual)
		         : a.role == EnqueuedGroupSize ? asType(b, air->getArg(i)->getType(), size)
		         : a.role == GridSize    ? asType(b, air->getArg(i)->getType(), grid)
		         : a.role == GroupsInGrid ? asType(b, air->getArg(i)->getType(), groups)
		         : a.role == StageSize    ? asType(b, air->getArg(i)->getType(), in.size)
		         : a.role == StageOrigin  ? asType(b, air->getArg(i)->getType(), in.origin)
		         : a.role == IndexInGroup ? linear
		         : a.role == Lane         ? (matrices ? b.CreateIntrinsic(Intrinsic::amdgcn_mbcnt_lo, {}, {b.getInt32(-1), b.getInt32(0)}) : b.CreateAnd(linear, simd - 1))
		         : a.role == SimdInGroup  ? (matrices ? sameSimd() : b.CreateUDiv(linear, b.getInt32(simd)))
		         : a.role == SimdWidth    ? b.getInt32(simd)
		         : a.role == QuadInGroup  ? b.CreateLShr(linear, 2)
		         : a.role == QuadLane     ? b.CreateAnd(linear, 3)
		         : a.role == QuadsInGroup ? b.CreateLShr(b.CreateAdd(groupThreads, b.getInt32(3)), 2)
		         : a.role == QuadsInFullGroup ? b.CreateLShr(b.CreateAdd(fullGroup, b.getInt32(3)), 2)
		         : a.role == SimdsInFullGroup ? b.CreateUDiv(b.CreateAdd(fullGroup, b.getInt32(simd - 1)), b.getInt32(simd))
		                                  : b.CreateUDiv(b.CreateAdd(groupThreads, b.getInt32(simd - 1)), b.getInt32(simd));
		if (v && v->getType() != air->getArg(i)->getType() && v->getType()->isIntegerTy() && air->getArg(i)->getType()->isIntegerTy(16))
			v = b.CreateTrunc(v, air->getArg(i)->getType());   // a ushort index
		if (v && v->getType() != air->getArg(i)->getType())
			v = nullptr;   // the index arguments are uint or ushort
		if (!v)
			return "argument " + std::to_string(i) + ": an unsupported type for a position";
		callArgs.push_back(v);
	}
	b.CreateCall(air, callArgs);
	b.CreateBr(done);
	b.SetInsertPoint(done);
	b.CreateRetVoid();

	// A kernel whose arguments take its SIMD group's lane or index (or a width of 32) is written for waves of 32: see waveOf32().
	bool simdArgs = any_of(*m, [](const Function &f) {
		return (f.getName().starts_with("air.get_simdgroup_size.") || f.getName().starts_with("air.get_thread_index_in_simdgroup.")) && !f.use_empty();
	});
	for (const auto &[idx, arg] : roles)
		simdArgs |= arg.role == Lane || arg.role == SimdInGroup || arg.role == SimdWidth || arg.role == SimdsInGroup || arg.role == SimdsInFullGroup;
	SmallVector<char, 0> object;
	static const char *const unitsEnv = getenv("RDNA4_AIR2AMDGPU_WMMA");   // 0: never the matrix units
	std::string why = kNotForUnits;
	if (matrices && !(unitsEnv && !atoi(unitsEnv))) {
		std::unique_ptr<Module> copy = CloneModule(*m);
		gMatrixUnits = true;
		why = compile(*copy, copy->getFunction(kernel->getName()), copy->getFunction(air->getName()), false, object, nullptr, ~0u, ~0u, nullptr,
		              !simdArgs);
		gMatrixUnits = false;
	}
	if (!why.empty()) {
		object.clear();
		why = compile(*m, kernel, air, false, object, nullptr, ~0u, ~0u, nullptr, !simdArgs);
	}
	if (!why.empty())
		return why;
	// Link it into a code object (ld.lld -shared), through temporary files: lld's driver reads and writes files.
	SmallString<128> objPath, elfPath;
	int fd = -1;
	if (sys::fs::createTemporaryFile("air2amdgpu", "o", fd, objPath))
		return "no temporary file";
	{
		raw_fd_ostream o(fd, true);
		o << StringRef(object.data(), object.size());
	}
	if (sys::fs::createTemporaryFile("air2amdgpu", "hsaco", elfPath)) {
		sys::fs::remove(objPath);
		return "no temporary file";
	}
	std::string linkErrors;
	raw_string_ostream linkErr(linkErrors);
	const char *lldArgs[] = {"ld.lld", "-shared", objPath.c_str(), "-o", elfPath.c_str()};
	const lld::Result linked = lld::lldMain(lldArgs, outs(), linkErr, {{lld::Gnu, &lld::elf::link}});
	auto elf = MemoryBuffer::getFile(elfPath);
	sys::fs::remove(objPath);
	sys::fs::remove(elfPath);
	if (linked.retCode || !elf)
		return "ld.lld failed: " + linkErrors;
	gLldSpent |= !linked.canRunAgain;
	out.hsaco = (*elf)->getBuffer().str() + sites;
	if (textures > 16 || said || rayStack) {
		const uint32_t note[2] = {RDNA4_MTLC_KERNEL_TEXTURES, static_cast<uint32_t>(textures) | said << 16 | (textureHandles ? 1u << 31 : 0) | (rayStack ? RDNA4_MTLC_RAY_STACK_BIT : 0)};
		out.hsaco.append(reinterpret_cast<const char *>(note), sizeof(note));
	}
	if (stageIn) {
		const uint32_t reads[2] = {RDNA4_MTLC_STAGE_IN, attributes};
		out.hsaco.append(reinterpret_cast<const char *>(reads), sizeof(reads));
	}
	if (meshNote[0])
		out.hsaco.append(reinterpret_cast<const char *>(meshNote), sizeof(meshNote));
	const uint32_t trailer[2] = {RDNA4_MTLC_WRITTEN, anywhere ? ~0u : written};
	out.hsaco.append(reinterpret_cast<const char *>(trailer), sizeof(trailer));
	out.buffers = nBuffers;
	out.written = written;
	out.texturesWritten = texturesWritten;
	return "";
}

// A stream that could not be opened writes to fd -1 and aborts the helper in its destructor; nobody may not write a directory root made.
static void dumpFile(const std::string &path, StringRef bytes) {
	std::error_code ec;
	raw_fd_ostream out(path, ec, sys::fs::OF_None);

	if (ec)
		return;

	out << bytes;
	out.close();
	out.clear_error();
}

// With AIR2AMDGPU_DUMP set to a directory: each request's library and what became of it, <request>-<name>.metallib and .rgfx, for
// translating them again by hand (air2amdgpu <lib> <name> <out>) and disassembling them.
static void dump(uint64_t req, const char *name, StringRef lib, const std::string &out) {
	const char *dir = getenv("AIR2AMDGPU_DUMP");

	if (!dir)
		return;

	const std::string base = std::string(dir) + "/" + std::to_string(req) + "-" + name;

	dumpFile(base + ".metallib", lib);
	dumpFile(base + ".rgfx", out);
}

// A library a function of which could not be translated, kept beside the cache (failed/<hash>-<name>.metallib, at most 256 of them), to
// translate it again by hand (air2amdgpu <lib> <name> <out>) on another machine: an app's shaders cannot be made without the app.
static void keepFailed(StringRef lib, const char *name) {
	static unsigned kept;
	const std::string dir = "/var/db/rdna4-air2amdgpu/failed";

	if (kept >= 256)
		return;
	sys::fs::create_directories(dir);
	const std::string path = dir + "/" + Twine::utohexstr(xxh3_64bits(arrayRefFromStringRef(lib))).str() + "-" + name + ".metallib";
	if (!sys::fs::exists(path)) {
		dumpFile(path, lib);
		kept++;
	}
}

// The translations of earlier runs, by library, function and this build of the translator: WindowServer asks for its 70-odd shaders on every
// boot, and each held the desktop for up to seconds while it was translated again. A file is {u32 buffers, u32 written, u32 textures
// written, code object}.
static const char *const kCacheDir = "/var/db/rdna4-air2amdgpu";

static std::string cachePath(StringRef lib, const char *name) {
	static const char build[] = __DATE__ " " __TIME__;
	const uint64_t key = xxh3_64bits(arrayRefFromStringRef(lib)) ^ xxh3_64bits(arrayRefFromStringRef(StringRef(name))) * 31 ^
	                     xxh3_64bits(arrayRefFromStringRef(StringRef(build)));

	return std::string(kCacheDir) + "/" + Twine::utohexstr(key).str() + "-" + std::to_string(lib.size()) + (getenv("RDNA4_DRAW_SCRATCH") ? "-n" : "") + ".rgfx";
}

static bool cached(StringRef lib, const char *name, Kernel &out) {
	auto file = MemoryBuffer::getFile(cachePath(lib, name));
	uint32_t head[3];

	if (!file || (*file)->getBufferSize() <= sizeof(head))
		return false;

	memcpy(head, (*file)->getBufferStart(), sizeof(head));
	out.buffers = head[0];
	out.written = head[1];
	out.texturesWritten = head[2];
	out.hsaco = (*file)->getBuffer().drop_front(sizeof(head)).str();

	return true;
}

static void keep(StringRef lib, const char *name, const Kernel &k) {
	const std::string path = cachePath(lib, name), tmp = path + ".tmp";
	const uint32_t head[3] = {k.buffers, k.written, k.texturesWritten};
	std::error_code ec;

	sys::fs::create_directories(kCacheDir);
	{
		raw_fd_ostream out(tmp, ec, sys::fs::OF_None);

		if (ec)
			return;

		out.write(reinterpret_cast<const char *>(head), sizeof(head));
		out << k.hsaco;
		out.close();

		if (out.has_error()) {   // a full disk: no cache entry, and no abort in the stream's destructor
			out.clear_error();
			sys::fs::remove(tmp);

			return;
		}
	}

	sys::fs::rename(tmp, path);   // whole files only: a reader never sees half of one
}

// --serve: connect to the kext (retrying until the host is up), then translate each function it asks for. Ends when the kext's call fails
// (it went away, or this process was signalled); run it under launchd with KeepAlive.
static int serve() {
	io_connect_t conn = 0;
	for (bool said = false;; said = true) {
		const io_service_t svc = IOServiceGetMatchingService(MACH_PORT_NULL, IOServiceMatching("RDNA4ComputeService"));
		const kern_return_t kr = svc ? IOServiceOpen(svc, mach_task_self(), RDNA4_MTLC_TYPE, &conn) : KERN_FAILURE;
		// Kernels that need scratch are translated only for a kext that runs them (its "Scratch", RDNA4_FLAG_SCRATCH; translate()), as the
		// Metal driver tells the translator it starts. RDNA4_SCRATCH=0 in the daemon's environment: never.
		if (kr == KERN_SUCCESS) {
			const CFTypeRef scratch = IORegistryEntryCreateCFProperty(svc, CFSTR("Scratch"), kCFAllocatorDefault, 0);
			const char *off = getenv("RDNA4_SCRATCH");
			if (scratch == kCFBooleanTrue && !(off && !atoi(off)))
				setenv("RDNA4_ALLOW_SCRATCH", "1", 1);
			if (scratch)
				CFRelease(scratch);
		}
		if (svc)
			IOObjectRelease(svc);
		if (kr == KERN_SUCCESS)
			break;
		if (!said)
			errs() << "air2amdgpu: waiting for the kext's translator door (0x" << Twine::utohexstr(kr) << ")\n";
		sleep(1);   // the host holds WindowServer's first draws until the helper is there
	}
	errs() << "air2amdgpu: connected" << (getenv("RDNA4_ALLOW_SCRATCH") ? ", kernels with scratch allowed" : "") << "\n";

	// Root only opens the door (the kext lets no one else): the metallibs any app sends are parsed and compiled as nobody, who may write
	// the cache and nothing else of the system's.
	constexpr uid_t kNobody = static_cast<uid_t>(-2);
	sys::fs::create_directories(kCacheDir);
	if (chown(kCacheDir, kNobody, static_cast<gid_t>(-2)) || setgroups(0, nullptr) || setgid(static_cast<gid_t>(-2)) || setuid(kNobody) ||
	    !setuid(0))
		return fail("could not drop root after connecting");
	errs() << "air2amdgpu: running as nobody\n";

	std::vector<char> lib(RDNA4_MTLC_MAX_LIB);
	for (;;) {
		const uint64_t in[2] = {reinterpret_cast<uint64_t>(lib.data()), lib.size()};
		uint64_t req[2] = {};
		uint32_t nReq = 2;
		char name[RDNA4_MTLC_NAME] = {};
		size_t nameLen = sizeof(name);
		const kern_return_t kr = IOConnectCallMethod(conn, kMtlcNext, in, 2, nullptr, 0, req, &nReq, name, &nameLen);
		if (kr != KERN_SUCCESS)
			return fail("the kext ended the session (0x" + Twine::utohexstr(kr).str() + ")");
		name[sizeof(name) - 1] = 0;
		// Our own accelerator runs: the requests are the native driver's, from processes whose sandbox lets them start no translator (WebGL in
		// Safari and Chrome), which tells its own the same (translateFunctionNow). Without it they are the PV host's. (Looked for at a request:
		// the kext publishes it after the service this connected to.)
		if (const io_service_t native = getenv("RDNA4_DRAW_SCRATCH") ? 0 : IOServiceGetMatchingService(MACH_PORT_NULL, IOServiceMatching("RDNA4Accelerator"))) {
			setenv("RDNA4_DRAW_SCRATCH", "1", 1);
			IOObjectRelease(native);
		}
		Kernel k {};
		const StringRef library(lib.data(), req[1]);
		const bool hit = cached(library, name, k);
		const std::string why = hit ? "" : translate(library, name, k);

		if (!hit && why.empty())
			keep(library, name, k);

		const std::string what = (hit ? "cached, " : "translated, ") + std::to_string(k.hsaco.size()) + " bytes";

		errs() << "air2amdgpu: request " << req[0] << ": " << name << ": " << (why.empty() ? what : why) << "\n";
		dump(req[0], name, StringRef(lib.data(), req[1]), k.hsaco);
		if (!why.empty())
			keepFailed(library, name);
		const uint64_t reply[6] = {req[0], reinterpret_cast<uint64_t>(k.hsaco.data()), why.empty() ? k.hsaco.size() : 0, k.buffers, k.written,
		                           k.texturesWritten};
		IOConnectCallScalarMethod(conn, kMtlcDeliver, reply, 6, nullptr, nullptr);
		if (gLldSpent)
			return fail("lld cannot run again in this process; exiting");
	}
}

// One function of a file into another; what it is on stdout: "<name> <buffers> <written>"
static int translateFile(const char *from, const char *name, const char *to) {
	auto input = MemoryBuffer::getFile(from);
	if (!input)
		return fail("cannot read " + std::string(from));
	Kernel k {};
	const std::string why = translate((*input)->getBuffer(), name, k);
	if (!why.empty())
		return fail(why);
	std::error_code ec;
	raw_fd_ostream out(to, ec, sys::fs::OF_None);
	if (ec)
		return fail("cannot write " + std::string(to) + ": " + ec.message());
	out << k.hsaco;
	outs() << name << " " << k.buffers << " " << k.written << "\n";
	return 0;
}

// --pipe: the Metal driver's translator for one function after another, as starting this program takes as long as translating a small
// shader. A request on stdin: u32 bytes, then strings that each end in a 0: the input, the function, the output, and the settings that
// differ from function to function, all of them ("NAME=value", or "NAME" for one that is not set). The answer: what a run for that one
// function prints, then a 0. It exits when the app is gone, after kIdleMs without a request, or when it cannot translate another; a
// translation that crashes ends it, and the driver runs the function on its own.
static int servePipe() {
	constexpr int kIdleMs = 10000;
	constexpr uint32_t kMostBytes = 1 << 20;
	const auto readAll = [](void *to, size_t bytes) {
		for (char *at = static_cast<char *>(to); bytes;) {
			pollfd wait = {STDIN_FILENO, POLLIN, 0};
			const int ready = poll(&wait, 1, kIdleMs);
			const ssize_t got = ready > 0 ? read(STDIN_FILENO, at, bytes) : ready;
			if (got < 0 && errno == EINTR)
				continue;
			if (got <= 0)
				return false;
			at += got, bytes -= got;
		}
		return true;
	};
	while (!gLldSpent) {
		uint32_t bytes = 0;
		if (!readAll(&bytes, sizeof bytes) || !bytes || bytes > kMostBytes)
			break;
		std::string request(bytes, 0);
		if (!readAll(request.data(), bytes) || request.back())
			break;
		std::vector<char *> words;
		for (size_t at = 0; at < bytes; at += strlen(&request[at]) + 1)
			words.push_back(&request[at]);
		if (words.size() < 3)
			break;
		for (size_t i = 3; i < words.size(); i++) {
			char *const value = strchr(words[i], '=');
			if (value)
				*value = 0, setenv(words[i], value + 1, 1);
			else
				unsetenv(words[i]);
		}
		translateFile(words[0], words[1], words[2]);
		outs() << '\0';
		outs().flush();
	}
	return 0;
}

int main(int argc, char **argv) {
	const bool piped = argc == 2 && StringRef(argv[1]) == "--pipe";
	if (piped)   // not the app's child: an app that waits for all of its children would wait for this one
		if (const pid_t child = fork())
			_exit(child < 0);
	InitializeAllTargets();
	InitializeAllTargetMCs();
	InitializeAllAsmPrinters();
	InitializeAllAsmParsers();   // the inline asm of translateShader()
	// A local array is never moved into LDS: that slices it by the work-group size, read from the dispatch packet, which the kext's
	// dispatches do not give (kernelFits refuses a kernel asking for it). It goes into registers, or scratch, instead (Quake II's shadows).
	// As the option's own default, not from a command line: lld's driver puts every option back to its default after a link, and from its
	// second kernel on a translator that serves several moved the arrays (the kext refused those: "dispatch pointers", 2026-12-30).
	static_cast<cl::opt<bool> *>(cl::getRegisteredOptions().lookup("disable-promote-alloca-to-lds"))->setInitialValue(true);
	if (argc == 2 && StringRef(argv[1]) == "--serve")
		return serve();
	if (piped)
		return servePipe();
	gHighLevels = argc == 5 && StringRef(argv[4]) == "levels-high";
	if (argc != 4 && !gHighLevels)
		return fail("usage: air2amdgpu <kernel.air|.metallib> <kernel name> <out.hsaco>  |  air2amdgpu --serve  |  air2amdgpu --pipe");
	return translateFile(argv[1], argv[2], argv[3]);
}
