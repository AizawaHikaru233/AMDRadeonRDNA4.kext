// surface-limits-probe: what macOS tells programs about the largest IOSurface and its rows (the accelerator's populateAccelConfig in the kext).
// With the family's defaults, 4096x4096 and rows aligned to 64 bytes, WebKit drew larger canvases on the CPU and the card needed a copy of
// every second surface. Exit code 0: 16384x16384 at least, rows that the card can walk, and rows that a program chose itself still allowed.
//
//   clang -arch x86_64 -fobjc-arc -framework Foundation -framework IOSurface test/surface-limits-probe.m -o surface-limits-probe
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>

static IOSurfaceRef make(int w, size_t rows)
{
	NSMutableDictionary *d = [@{ (id)kIOSurfaceWidth : @(w), (id)kIOSurfaceHeight : @64, (id)kIOSurfaceBytesPerElement : @4, (id)kIOSurfacePixelFormat : @((uint32_t)'BGRA') } mutableCopy];
	if (rows)
		d[(id)kIOSurfaceBytesPerRow] = @(rows);
	return IOSurfaceCreate((CFDictionaryRef)d);
}

int main(void)
{
	@autoreleasepool {
		const size_t w = IOSurfaceGetPropertyMaximum(kIOSurfaceWidth), h = IOSurfaceGetPropertyMaximum(kIOSurfaceHeight);
		const size_t align = IOSurfaceGetPropertyAlignment(kIOSurfaceBytesPerRow);
		IOSurfaceRef system = make(3600, 0), own = make(3600, 14400);   // (14400: a multiple of 64, not of 128)
		const size_t rows = system ? IOSurfaceGetBytesPerRow(system) : 0;
		const bool ok = w >= 16384 && h >= 16384 && align >= 128 && rows && !(rows % 128) && own;
		printf("surfaces up to %zux%zu, rows aligned to %zu (3600 pixels: %zu bytes), own rows %s: %s\n", w, h, align, rows, own ? "allowed" : "refused", ok ? "ok" : "WRONG");
		return !ok;
	}
}
