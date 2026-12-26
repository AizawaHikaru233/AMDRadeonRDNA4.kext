#ifndef RDNA4GfxWait_hpp
#define RDNA4GfxWait_hpp

#include <stdint.h>

// What gfxClientWait (runtime.cpp) goes by once a client's graphics fence is late: whether its work hangs, or only waits behind another
// client's. All of them share one graphics pipe, and one long dispatch on it moves neither the CP nor anybody's fence until it ends.

// Whose shader waves the graphics pipe runs.
struct GfxWaves {
	uint32_t pasid, vmid;          // the waiting client's (pasid 0: it has none, its address space tells)
	bool mine { false };
	uint32_t otherVmid { 0 }, otherPasid { 0 };   // the first wave's that is another client's (otherVmid 0: there is none)

	// A valid wave: its HW_ID2 (gc_12_0_0: ME [9:8], VM_ID [27:24]) and the PASID its address space is bound to. A compute queue's (ME not 0)
	// keep nobody off the graphics pipe; address space 0 is the kernel's own.
	void note(uint32_t hw2, uint32_t wavePasid) {
		const uint32_t v = hw2 >> 24 & 0xf;
		if ((hw2 >> 8 & 3) || !v)
			return;
		if (pasid && wavePasid ? wavePasid == pasid : v == vmid)
			mine = true;
		else if (!otherVmid)
			otherVmid = v, otherPasid = wavePasid;
	}
	bool onlyOthers() const { return otherVmid && !mine; }
};

// One wait, in any unit of time: past `patience` it goes on while something moves, up to `most` in all.
struct GfxStall {
	uint64_t start, patience, most, still;
	uint64_t movedAt { 0 }, where { 0 };
	uint32_t seen { 0 };

	enum class Next {
		Wait,
		Look,   // nothing moved for `still`: hung, unless another client's waves run (then othersRun)
		End,    // `most` is over
	};
	// at: where the CP is; fence: the client's last one reached; busy: work is known that moves neither
	Next step(uint64_t now, uint64_t at, uint32_t fence, bool busy) {
		if (now - start > most)
			return Next::End;
		if (now - start <= patience)
			return Next::Wait;
		if (at != where || fence != seen || !movedAt || busy) {
			where = at;
			seen = fence;
			movedAt = now;
			return Next::Wait;
		}
		return now - movedAt > still ? Next::Look : Next::Wait;
	}
	void othersRun(uint64_t now) { movedAt = now; }
};

#endif
