// protected-layer-probe: a window whose layer shows an IOSurface made with IOSurfaceProtectionOptions, as protected video is shown (no DRM
// involved: the surface is empty). The window server then draws the display into a protected surface too, which has no address for the
// CPU; a driver that makes no texture of it takes the whole login session down (issue 218). Exit code 0: the window server is the same
// process after it.
//
//   clang -arch x86_64 -fobjc-arc -framework Cocoa -framework QuartzCore -framework IOSurface test/protected-layer-probe.m -o protected-layer-probe
//   protected-layer-probe [options, 1 by default] [seconds, 5]      (in the login session: sudo launchctl asuser, or from Terminal)
#import <Cocoa/Cocoa.h>
#import <QuartzCore/QuartzCore.h>
#import <IOSurface/IOSurface.h>
#include <sys/sysctl.h>

static pid_t server(void)
{
	int mib[] = { CTL_KERN, KERN_PROC, KERN_PROC_ALL };   // (proc_name does not answer for another user's process)
	size_t size = 0;
	sysctl(mib, 3, NULL, &size, NULL, 0);
	struct kinfo_proc *p = malloc(size *= 2);
	pid_t found = 0;
	if (!sysctl(mib, 3, p, &size, NULL, 0))
		for (size_t i = 0; i < size / sizeof *p; i++)
			if (!strcmp(p[i].kp_proc.p_comm, "WindowServer"))
				found = p[i].kp_proc.p_pid;
	free(p);
	return found;
}

int main(int argc, char **argv)
{
	@autoreleasepool {
		const int options = argc > 1 ? atoi(argv[1]) : 1, seconds = argc > 2 ? atoi(argv[2]) : 5;
		const pid_t before = server();
		[NSApplication sharedApplication];
		[NSApp setActivationPolicy:NSApplicationActivationPolicyAccessory];
		NSWindow *w = [[NSWindow alloc] initWithContentRect:NSMakeRect(200, 200, 512, 384) styleMask:NSWindowStyleMaskTitled
		                                            backing:NSBackingStoreBuffered defer:NO];
		w.title = @"protected-layer-probe";
		IOSurfaceRef s = IOSurfaceCreate((CFDictionaryRef) @{ (id)kIOSurfaceWidth : @512, (id)kIOSurfaceHeight : @384, (id)kIOSurfaceBytesPerElement : @4,
			(id)kIOSurfacePixelFormat : @((uint32_t)'BGRA'), @"IOSurfaceProtectionOptions" : @(options) });
		if (!s)
			return printf("no surface with protection options %d\n", options), 2;
		w.contentView.wantsLayer = YES;
		CALayer *l = [CALayer layer];
		l.frame = CGRectMake(56, 42, 400, 300);
		l.contents = (__bridge id)s;
		[w.contentView.layer addSublayer:l];
		w.level = NSFloatingWindowLevel;
		[w orderFrontRegardless];
		__block int shows = 0;
		[NSTimer scheduledTimerWithTimeInterval:0.1 repeats:YES block:^(NSTimer *t) {   // something to draw, all the time
			w.contentView.layer.backgroundColor = [NSColor colorWithHue:shows++ % 20 / 20.0 saturation:1 brightness:1 alpha:1].CGColor;
		}];
		[NSTimer scheduledTimerWithTimeInterval:seconds repeats:NO block:^(NSTimer *t) { [NSApp stop:nil]; [NSApp postEvent:[NSEvent otherEventWithType:NSEventTypeApplicationDefined location:NSZeroPoint modifierFlags:0 timestamp:0 windowNumber:0 context:nil subtype:0 data1:0 data2:0] atStart:YES]; }];
		[NSApp run];
		const pid_t after = server();
		printf("protection options %d: window server %d before, %d after: %s\n", options, before, after, before && before == after ? "ok" : "GONE");
		return before && before == after ? 0 : 1;
	}
}
