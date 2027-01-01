// late-wait: a library that makes a program's waits for its draws start 4 s late, so that another program's wait (the desktop's) runs out first
// behind a draw that never ends, and the kext ends that draw for the other's sake. The program has to hear of it all the same.
//
//   clang -arch x86_64 -mmacosx-version-min=13.0 -dynamiclib -Isrc/kext/include -framework IOKit test/late-wait.c -o late-wait.dylib
//   DYLD_INSERT_LIBRARIES=$PWD/late-wait.dylib ./bad-shader-probe vspin    (and: spin)
//
// The endless draw has to end with status 5 and an error, as without the library; the draw and the kernel after it have to be right.
#include <IOKit/IOKitLib.h>
#include <unistd.h>
#include "rdna4compute.h"

static kern_return_t late(mach_port_t connection, uint32_t selector, const uint64_t *in, uint32_t count, uint64_t *out, uint32_t *outCount)
{
	if (selector == kRDNA4MethodWaitGfxFence)
		usleep(4000000);
	return IOConnectCallScalarMethod(connection, selector, in, count, out, outCount);
}

__attribute__((used, section("__DATA,__interpose"))) static const struct { const void *with, *what; } interpose = { late, IOConnectCallScalarMethod };
