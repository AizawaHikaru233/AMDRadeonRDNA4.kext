// HEIC pictures shown in a layer: ImageIO hands them to VideoToolbox's tile sessions, and every 512x512 tile is decoded into its place in
// one surface (issue 208: all landed at 0,0). Each file is shown in a window, the window read back and compared with the same file drawn
// by the CPU. Needs a logged-in desktop and the right to record the screen.
//   clang -arch x86_64 -mmacosx-version-min=14.0 -fobjc-arc -framework AppKit -framework CoreImage -framework ImageIO -framework QuartzCore test/video/heic-layer.m -o heic-layer
//   ./heic-layer            (makes its own pictures, 8 and 10 bits)      ./heic-layer a.heic b.heic ...
#import <AppKit/AppKit.h>
#import <CoreImage/CoreImage.h>
#import <ImageIO/ImageIO.h>
#import <QuartzCore/QuartzCore.h>
#import <dlfcn.h>

typedef CGImageRef (*WindowImage)(CGRect, uint32_t, uint32_t, uint32_t);   // CGWindowListCreateImage: gone from the headers, not from the system

static NSMutableData *pixels(CGImageRef image, size_t w, size_t h) {
	NSMutableData *d = [NSMutableData dataWithLength:w * h * 4];
	CGColorSpaceRef space = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
	CGContextRef c = CGBitmapContextCreate(d.mutableBytes, w, h, 8, w * 4, space, (CGBitmapInfo)kCGImageAlphaNoneSkipLast);
	CGColorSpaceRelease(space);
	CGContextDrawImage(c, CGRectMake(0, 0, w, h), image);
	CGContextRelease(c);
	return d;
}

// Smooth colours that tell the place, and squares of 32.
static NSString *make(size_t w, size_t h, BOOL deep) {
	NSMutableData *d = [NSMutableData dataWithLength:w * h * 4];
	uint8_t *p = d.mutableBytes;
	for (size_t y = 0; y < h; y++)
		for (size_t x = 0; x < w; x++, p += 4)
			p[0] = 40 + x * 200 / w, p[1] = 40 + y * 200 / h, p[2] = (x / 32 ^ y / 32) & 1 ? 200 : 60, p[3] = 255;
	CGColorSpaceRef space = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
	CIImage *image = [CIImage imageWithBitmapData:d bytesPerRow:w * 4 size:CGSizeMake(w, h) format:kCIFormatRGBA8 colorSpace:space];
	NSString *path = [NSTemporaryDirectory() stringByAppendingFormat:@"heic-layer-%zux%zu-%d.heic", w, h, deep ? 10 : 8];
	NSURL *url = [NSURL fileURLWithPath:path];
	CIContext *context = [CIContext contextWithOptions:@{ kCIContextUseSoftwareRenderer : @YES }];
	if (deep)
		[context writeHEIF10RepresentationOfImage:image toURL:url colorSpace:space options:@{} error:nil];
	else
		[context writeHEIFRepresentationOfImage:image toURL:url format:kCIFormatRGBA8 colorSpace:space options:@{} error:nil];
	CGColorSpaceRelease(space);
	return path;
}

int main(int argc, char **argv) {
	@autoreleasepool {
		[NSApplication sharedApplication];
		NSApp.activationPolicy = NSApplicationActivationPolicyAccessory;
		[NSApp finishLaunching];
		NSMutableArray<NSString *> *files = [NSMutableArray array];
		for (int i = 1; i < argc; i++)
			[files addObject:@(argv[i])];
		if (!files.count)
			for (int deep = 0; deep < 2; deep++)
				[files addObjectsFromArray:@[ make(500, 400, deep), make(1024, 512, deep), make(1200, 676, deep), make(1920, 1080, deep), make(3840, 2160, deep) ]];
		WindowImage windowImage = (WindowImage)dlsym(RTLD_DEFAULT, "CGWindowListCreateImage");
		int wrong = 0;
		for (NSString *file in files)
			@autoreleasepool {
				CGImageSourceRef source = CGImageSourceCreateWithURL((__bridge CFURLRef)[NSURL fileURLWithPath:file], NULL);
				CGImageRef image = source ? CGImageSourceCreateImageAtIndex(source, 0, (__bridge CFDictionaryRef)@{ (id)kCGImageSourceShouldCacheImmediately : @YES }) : NULL;
				const size_t w = CGImageGetWidth(image), h = CGImageGetHeight(image);
				const double scale = image ? MIN(1, MIN(900.0 / w, 600.0 / h)) : 1;
				NSWindow *window = [[NSWindow alloc] initWithContentRect:NSMakeRect(100, 100, MAX(1, round(w * scale)), MAX(1, round(h * scale)))
				                                               styleMask:NSWindowStyleMaskBorderless backing:NSBackingStoreBuffered defer:NO];
				window.releasedWhenClosed = NO;
				window.level = NSFloatingWindowLevel;
				window.contentView.wantsLayer = YES;
				CALayer *layer = [CALayer layer];
				layer.frame = window.contentView.bounds;
				layer.contents = (__bridge id)image;
				[window.contentView.layer addSublayer:layer];
				[window orderFrontRegardless];
				[CATransaction flush];
				[NSRunLoop.currentRunLoop runUntilDate:[NSDate dateWithTimeIntervalSinceNow:.8]];
				CGImageRef shown = image && windowImage ? windowImage(CGRectNull, 1 << 3, (uint32_t)window.windowNumber, 1) : NULL;
				size_t far = 0, count = 1;
				if (shown) {
					const size_t sw = CGImageGetWidth(shown), sh = CGImageGetHeight(shown);
					NSData *a = pixels(shown, sw, sh), *b = pixels(image, sw, sh);
					const uint8_t *p = a.bytes, *q = b.bytes;
					count = sw * sh;
					for (size_t i = 0; i < count; i++)
						far += abs(p[4 * i] - q[4 * i]) > 40 || abs(p[4 * i + 1] - q[4 * i + 1]) > 40;
				}
				const BOOL bad = !shown || far * 50 > count;
				wrong += bad;
				printf("%s %s: %zux%zu, %.1f%% of it far off\n", bad ? "WRONG" : "ok   ", file.lastPathComponent.UTF8String, w, h, shown ? 100.0 * far / count : 100);
				fflush(stdout);
				[window close];
				CGImageRelease(shown);
				CGImageRelease(image);
				if (source)
					CFRelease(source);
			}
		printf("heic-layer: %d of %lu wrong\n", wrong, (unsigned long)files.count);
		return wrong != 0;
	}
}
