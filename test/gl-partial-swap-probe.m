// gl-partial-swap-probe: how Chromium (and Steam's pages) present with OpenGL: three IOSurfaces in turn, each frame draws only what changed and
// copies the rest from the surface shown before, by sampling it. A copy that reads too early, or an old version of that surface, shows a page
// from seconds ago for a frame (issue 217). Tiles are drawn by a second context of the same share group, as Chromium's raster thread does.
// Exit code 0: every checked frame was the current page.
//
//   clang -arch x86_64 -fobjc-arc -framework Foundation -framework OpenGL -framework IOSurface test/gl-partial-swap-probe.m -o gl-partial-swap-probe
//   gl-partial-swap-probe [frames, 4000]
#define GL_SILENCE_DEPRECATION
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <OpenGL/OpenGL.h>
#import <OpenGL/gl.h>
#import <OpenGL/glext.h>
#import <OpenGL/CGLIOSurface.h>

enum { W = 2560, H = 1350, N = 3, T = 512 };
static IOSurfaceRef surf[N], tileSurf;
static GLuint tex[N], fbo[N], tileTex, tileFbo;
static CGLContextObj shown, raster;

static GLuint bind(CGLContextObj c, IOSurfaceRef s, int w, int h, GLuint *f)
{
	GLuint t;
	glGenTextures(1, &t);
	glBindTexture(GL_TEXTURE_RECTANGLE_ARB, t);
	CGLTexImageIOSurface2D(c, GL_TEXTURE_RECTANGLE_ARB, GL_RGBA8, w, h, GL_BGRA, GL_UNSIGNED_INT_8_8_8_8_REV, s, 0);
	glTexParameteri(GL_TEXTURE_RECTANGLE_ARB, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
	glTexParameteri(GL_TEXTURE_RECTANGLE_ARB, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
	glGenFramebuffers(1, f);
	glBindFramebuffer(GL_FRAMEBUFFER, *f);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_RECTANGLE_ARB, t, 0);
	return t;
}

static IOSurfaceRef make(int w, int h)
{
	return IOSurfaceCreate((CFDictionaryRef) @{ (id)kIOSurfaceWidth : @(w), (id)kIOSurfaceHeight : @(h), (id)kIOSurfaceBytesPerElement : @4,
		(id)kIOSurfacePixelFormat : @((uint32_t)'BGRA') });
}

static void copy(GLuint t, int x, int y, int w, int h, int sx, int sy)
{
	glBindTexture(GL_TEXTURE_RECTANGLE_ARB, t);
	glEnable(GL_TEXTURE_RECTANGLE_ARB);
	glBegin(GL_TRIANGLE_STRIP);
	for (int i = 0; i < 4; i++) {
		glTexCoord2f(sx + (i & 1) * w, sy + (i >> 1) * h);
		glVertex2f((x + (i & 1) * w) * 2.0f / W - 1, (y + (i >> 1) * h) * 2.0f / H - 1);
	}
	glEnd();
	glDisable(GL_TEXTURE_RECTANGLE_ARB);
}

static void fill(int x, int y, int w, int h, uint32_t c)
{
	glEnable(GL_SCISSOR_TEST);
	glScissor(x, y, w, h);
	glClearColor((c & 255) / 255.f, (c >> 8 & 255) / 255.f, (c >> 16 & 255) / 255.f, 1);
	glClear(GL_COLOR_BUFFER_BIT);
	glDisable(GL_SCISSOR_TEST);
}

int main(int argc, char **argv)
{
	@autoreleasepool {
		const int frames = argc > 1 ? atoi(argv[1]) : 4000;
		const CGLPixelFormatAttribute a[] = { kCGLPFAAccelerated, 0 };
		CGLPixelFormatObj pf; GLint n;
		if (CGLChoosePixelFormat(a, &pf, &n) || !pf || CGLCreateContext(pf, NULL, &shown) || CGLCreateContext(pf, shown, &raster))
			return puts("no OpenGL context"), 2;
		CGLSetCurrentContext(shown);
		for (int i = 0; i < N; i++)
			tex[i] = bind(shown, surf[i] = make(W, H), W, H, &fbo[i]);
		CGLSetCurrentContext(raster);
		tileTex = bind(raster, tileSurf = make(T, T), T, T, &tileFbo);
		glViewport(0, 0, T, T);
		CGLSetCurrentContext(shown);
		glViewport(0, 0, W, H);
		printf("%s\n", glGetString(GL_RENDERER));
		uint32_t page = 0, tile = 0, seed = 1;
		int checks = 0, wrong = 0, next = 5;
		for (int f = 0; f < frames; f++) {
			seed = seed * 1103515245 + 12345;
			const uint32_t r = seed >> 8;
			const int to = f % N, from = (f + N - 1) % N;
			if (r % 7 == 0) {   // a new tile from the other context
				CGLSetCurrentContext(raster);
				glBindFramebuffer(GL_FRAMEBUFFER, tileFbo);
				tile = r & 0xffffff;
				fill(0, 0, T, T, tile);
				glFlush();
				CGLSetCurrentContext(shown);
			}
			glBindFramebuffer(GL_FRAMEBUFFER, fbo[to]);
			if (f == 0 || r % 40 == 0)
				fill(0, 0, W, H, page = (r >> 3) & 0xffffff);   // another page: all of it
			else
				copy(tex[from], 0, 0, W, H, 0, 0);
			copy(tileTex, 1000, 400, T, T, 0, 0);
			fill(f * 13 % (W - 64), 20, 64, 64, 0xffffff);   // the pointer's hover
			glFlush();
			if (f < next)
				continue;
			next = f + 1 + r % 12;
			glFinish();
			IOSurfaceLock(surf[to], kIOSurfaceLockReadOnly, NULL);
			const uint8_t *p = IOSurfaceGetBaseAddress(surf[to]);
			const size_t bpr = IOSurfaceGetBytesPerRow(surf[to]);
			const int at[][2] = { { 5, 200 }, { 1280, 300 }, { 2550, 1340 }, { 700, 1000 }, { 1100, 500 }, { 1500, 900 } };
			BOOL bad = NO;
			for (int i = 0; i < 6; i++) {
				const uint8_t *q = p + at[i][1] * bpr + at[i][0] * 4;
				const uint32_t got = q[2] | q[1] << 8 | q[0] << 16, want = i < 4 ? page : tile;
				if (got != want && !bad && wrong < 8)
					printf("frame %d at %d,%d: %06x, not %06x (%s)\n", f, at[i][0], at[i][1], got, want, i < 4 ? "page" : "tile");
				bad |= got != want;
			}
			IOSurfaceUnlock(surf[to], kIOSurfaceLockReadOnly, NULL);
			checks++, wrong += bad;
		}
		printf("%d frames, %d checked, %d wrong\n", frames, checks, wrong);
		return wrong != 0;
	}
}
