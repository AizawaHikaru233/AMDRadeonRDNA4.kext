// bad-instruction-probe: vadd on a compute queue with its s_endpgm replaced by an illegal instruction, by s_trap 2 and by an endless loop, and
// reading where nothing is mapped. The kext's shader trap handler (src/kext/shaders/trap.s) has to end such waves or carry them on: the
// dispatch finishes, its sums right (the reads gave 0), the endless one times out, and a good one after each is right.
//   clang -arch x86_64 -Isrc/gpubundle/include -Isrc/kext/include -Isrc/kext/shaders test/bad-instruction-probe.c
//         src/gpubundle/lib/librdna4.c -framework IOKit -framework CoreFoundation -o bad-instruction-probe
#include "librdna4.h"
#include "vadd_codeobj.h"
#include <stdio.h>
#include <string.h>

enum { kItems = 4096 };

// word: what its s_endpgm is replaced by, 0: nothing; from: where it reads, 0: its buffers; ends: it has to finish by itself
static int run(rdna4_t *gpu, const char *name, uint32_t word, uint64_t from, int ends) {
	static uint8_t elf[sizeof(kVaddCodeObject)];
	memcpy(elf, kVaddCodeObject, sizeof(elf));
	int found = 0;
	for (size_t i = 0; word && i + 4 <= sizeof(elf); i += 4)
		if (!memcmp(elf + i, &(uint32_t) { 0xbfb00000u }, 4)) memcpy(elf + i, &word, 4), found++;   // s_endpgm
	if (word && found != 1) return printf("%s: %d s_endpgm\n", name, found), 1;
	rdna4_program_t prog;
	rdna4_buffer_t b[3];
	static uint32_t v[kItems];
	const uint32_t groups[3] = { kItems / 64, 1, 1 }, size[3] = { 64, 1, 1 };
	kern_return_t kr = rdna4_load(gpu, elf, sizeof(elf), "vadd", &prog);
	for (int k = 0; k < 3 && !kr; k++) {
		for (uint32_t i = 0; i < kItems; i++) v[i] = k == 2 ? 0 : i * (k + 1);
		if (!(kr = rdna4_alloc(gpu, sizeof(v), &b[k]))) kr = rdna4_write(gpu, &b[k], 0, v, sizeof(v));
	}
	const uint64_t args[3] = { from ? from : b[0].gpu, from ? from : b[1].gpu, b[2].gpu };
	if (!kr) kr = rdna4_dispatch(gpu, &prog, groups, size, args, sizeof(args), 2000, NULL);
	if (kr) printf("%s: %s\n", name, rdna4_error(kr));
	if (kr && ends) return 1;
	if (!kr && !ends) return printf("%s: it finished\n", name), 1;
	rdna4_read(gpu, &b[2], 0, v, sizeof(v));
	int bad = 0;
	for (uint32_t i = 0; i < kItems; i++) bad += v[i] != (from ? 0 : i + 3 * 2 * i);
	printf("%s: finished, %d wrong\n", name, bad);
	for (int k = 0; k < 3; k++) rdna4_free(gpu, &b[k]);
	rdna4_unload(gpu, &prog);
	return bad != 0;
}

int main(void) {
	rdna4_t gpu;
	kern_return_t kr = rdna4_open(&gpu);
	if (kr) return printf("no card: %s\n", rdna4_error(kr)), 2;
	const uint64_t nowhere = 0x700000000000;
	int wrong = run(&gpu, "good", 0, 0, 1);
	wrong += run(&gpu, "illegal instruction", 0xbfff0000u, 0, 1) + run(&gpu, "good", 0, 0, 1);
	wrong += run(&gpu, "s_trap 2", 0xbf900002u, 0, 1) + run(&gpu, "good", 0, 0, 1);
	wrong += run(&gpu, "reads nothing mapped", 0, nowhere, 1) + run(&gpu, "good", 0, 0, 1);
	wrong += run(&gpu, "never ends", 0xbfa0ffffu /* s_branch to itself */, 0, 0) + run(&gpu, "good", 0, 0, 1);
	rdna4_close(&gpu);
	return wrong != 0;
}
