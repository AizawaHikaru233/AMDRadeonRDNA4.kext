// trap.s — the shader trap handler for gfx1201 (RDNA 4), entered by any wave of a client's address space.
//
// Without a handler (SQ_SHADER_TBA_HI.TRAP_EN 0) a wave that touches unmapped memory halts for good: the draw or dispatch never ends, and
// with it the gfx ring until a restart. With this one it goes on as on Apple's GPUs: what it read is 0, what it wrote is dropped.
//   ttmp0, ttmp1[15:0]  the program counter to return to; ttmp1[31:28] the trap number (s_trap n)
//   ttmp2, ttmp3, ttmp12  free (the others hold what SPI put there, a compute shader's work-group id in ttmp9 and ttmp7 too)
// A wave that reached an illegal instruction or s_trap (llvm.trap), or that the kext sends a trap (SQ_CMD, gfxTrapWaves), ends. Entry and exit as the first-level handler of Linux's amdkfd
// (cwsr_trap_handler_gfx12.asm). Assembled by tools/gen/build-shaders.sh (llvm-mc) into src/kext/shaders/trap_kernel.h.

	.amdgcn_target "amdgcn-amd-amdhsa--gfx1201"
	.text
	.globl	rdna4_trap
rdna4_trap:
	s_getreg_b32	ttmp12, hwreg(HW_REG_WAVE_STATE_PRIV)	// SCC, before anything changes it
	s_getreg_b32	ttmp3, hwreg(HW_REG_WAVE_EXCP_FLAG_PRIV)
	s_and_b32	ttmp2, ttmp3, 0xc0			// ILLEGAL_INST, HOST_TRAP
	s_cbranch_scc1	.Lend
	s_lshr_b32	ttmp2, ttmp1, 28			// SCC: a trap number
	s_cbranch_scc1	.Lend
	s_mov_b32	ttmp2, 0
	s_setreg_b32	hwreg(HW_REG_WAVE_EXCP_FLAG_PRIV, 4, 1), ttmp2	// MEM_VIOL: left set, the wave would come straight back
	s_and_b32	ttmp1, ttmp1, 0xffff
	s_and_b64	exec, exec, exec			// STATUS.EXECZ and VCCZ, which s_setreg cannot write
	s_and_b64	vcc, vcc, vcc
	s_lshr_b32	ttmp12, ttmp12, 9
	s_setreg_b32	hwreg(HW_REG_WAVE_STATE_PRIV, 9, 1), ttmp12	// SCC
	s_rfe_b64	[ttmp0, ttmp1]
.Lend:
	s_getreg_b32	ttmp2, hwreg(HW_REG_WAVE_STATUS)
	s_bitcmp0_b32	ttmp2, 27				// MUST_EXPORT: a fragment shader that has not, whose pixels would be waited for
	s_cbranch_scc1	.Lout
	exp	mrt0 off, off, off, off done
.Lout:
	s_endpgm
