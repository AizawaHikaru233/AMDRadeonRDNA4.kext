// gl-rules-probe.c: four things OpenGL promises that went wrong on our driver (found by random scenes against an M5, 2027-01-01):
//   a derivative beside a discarded pixel, primitive restart at the app's index (lists too), textureLod without a mipmap filter,
//   and textures of GL_BGRA with GL_UNSIGNED_INT_8_8_8_8 (linear and sRGB). Exit 1 if one is off.
//
//   clang -O1 -arch x86_64 -mmacosx-version-min=13.0 -framework OpenGL test/gl-rules-probe.c -o gl-rules-probe
#define GL_SILENCE_DEPRECATION
#include <OpenGL/OpenGL.h>
#include <OpenGL/gl3.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

enum { N = 64 };
static float px[N * N][4];
static int wrong;

static void check(int ok, const char *what) {
	printf("%s: %s\n", ok ? "ok" : "WRONG", what);
	wrong += !ok;
}

static GLuint shader(GLenum type, const char *source) {
	GLuint s = glCreateShader(type);
	glShaderSource(s, 1, &source, 0);
	glCompileShader(s);
	GLint ok;
	glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
	if (!ok) {
		char log[2000];
		glGetShaderInfoLog(s, sizeof log, 0, log);
		puts(log);
		exit(2);
	}
	return s;
}

static GLuint use(const char *fragment) {
	GLuint p = glCreateProgram();
	glAttachShader(p, shader(GL_VERTEX_SHADER, "#version 410 core\nlayout(location = 0) in vec2 p; out vec2 uv;\n"
	                                           "void main() { gl_Position = vec4(p, 0, 1); uv = p * 0.5 + 0.5; }"));
	glAttachShader(p, shader(GL_FRAGMENT_SHADER, fragment));
	glLinkProgram(p);
	glUseProgram(p);
	return p;
}

static void clear(void) {
	const float none[4] = {-1, -1, -1, -1};
	glClearBufferfv(GL_COLOR, 0, none);
}

static int drawn(void) {   // the pixels written
	int n = 0;
	glReadPixels(0, 0, N, N, GL_RGBA, GL_FLOAT, px);
	for (int i = 0; i < N * N; i++)
		n += px[i][0] >= 0;
	return n;
}

int main(void) {
	CGLPixelFormatAttribute want[] = {kCGLPFAOpenGLProfile, (CGLPixelFormatAttribute)kCGLOGLPVersion_GL4_Core, kCGLPFAAccelerated, 0};
	CGLPixelFormatObj format;
	CGLContextObj context;
	GLint n;
	if (CGLChoosePixelFormat(want, &format, &n) || !format || CGLCreateContext(format, 0, &context))
		return puts("no OpenGL context"), 2;
	CGLSetCurrentContext(context);
	printf("%s\n", glGetString(GL_RENDERER));
	GLuint frame, target, arrays, buffers[2], texture;
	glGenTextures(1, &target);
	glBindTexture(GL_TEXTURE_2D, target);
	glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA32F, N, N, 0, GL_RGBA, GL_FLOAT, 0);
	glGenFramebuffers(1, &frame);
	glBindFramebuffer(GL_FRAMEBUFFER, frame);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, target, 0);
	glViewport(0, 0, N, N);
	glGenVertexArrays(1, &arrays);
	glBindVertexArray(arrays);
	glGenBuffers(2, buffers);
	glBindBuffer(GL_ARRAY_BUFFER, buffers[0]);
	glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, buffers[1]);
	// a square's corners (0-3), then another's in the upper right quarter (4-7)
	const float corners[] = {-1, -1, 1, -1, -1, 1, 1, 1, 0, 0, 1, 0, 0, 1, 1, 1};
	glBufferData(GL_ARRAY_BUFFER, sizeof corners, corners, GL_STATIC_DRAW);
	glVertexAttribPointer(0, 2, GL_FLOAT, 0, 0, 0);
	glEnableVertexAttribArray(0);

	use("#version 410 core\nin vec2 uv; out vec4 c; void main() { if (fract(uv.y * 21.3) < 0.3) discard; c = vec4(dFdx(uv.x), dFdy(uv.y), 0, 1); }");
	clear();
	glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
	const int kept = drawn();
	int off = 0;
	for (int i = 0; i < N * N; i++)
		off += px[i][0] >= 0 && (fabsf(px[i][0] - 1.f / N) > 1e-4f || fabsf(px[i][1] - 1.f / N) > 1e-4f);
	check(kept > N * N / 2 && kept < N * N && !off, "derivatives beside discarded pixels");

	use("#version 410 core\nout vec4 c; void main() { c = vec4(1); }");
	glEnable(GL_PRIMITIVE_RESTART);
	glPrimitiveRestartIndex(9);
	const GLushort strip[] = {0, 1, 2, 9, 4, 5, 6, 7}, list[] = {0, 1, 9, 4, 5, 6, 9, 5};   // the half square and the quarter; the quarter's half
	glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof strip, strip, GL_STREAM_DRAW);
	clear();
	glDrawElements(GL_TRIANGLE_STRIP, 8, GL_UNSIGNED_SHORT, 0);
	const int strips = drawn();
	glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof list, list, GL_STREAM_DRAW);
	clear();
	glDrawElements(GL_TRIANGLES, 8, GL_UNSIGNED_SHORT, 0);
	const int lists = drawn();
	check(abs(strips - N * N * 3 / 4) <= N, "a strip begun anew at the app's index");
	check(abs(lists - N * N / 8) <= N, "a list begun anew at the app's index");
	glDisable(GL_PRIMITIVE_RESTART);

	const GLuint lodProgram = use("#version 410 core\nin vec2 uv; out vec4 c; uniform sampler2D t; uniform float lod; void main() { c = textureLod(t, uv, lod); }");
	glGenTextures(1, &texture);
	glBindTexture(GL_TEXTURE_2D, texture);
	for (int level = 0; level < 4; level++) {
		float texels[64];
		for (int i = 0; i < 64; i++)
			texels[i] = level + 1;
		glTexImage2D(GL_TEXTURE_2D, level, GL_R32F, 8 >> level, 8 >> level, 0, GL_RED, GL_FLOAT, texels);
	}
	glUniform1f(glGetUniformLocation(lodProgram, "lod"), 1.75f);
	const struct { GLenum filter; float value; const char *what; } filters[] = {{GL_NEAREST, 1, "textureLod, no mipmaps: the first level"},
	                                                                            {GL_LINEAR_MIPMAP_NEAREST, 3, "textureLod, the nearest level"},
	                                                                            {GL_LINEAR_MIPMAP_LINEAR, 2.75f, "textureLod, between two levels"}};
	for (int i = 0; i < 3; i++) {
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, filters[i].filter);
		glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
		check(drawn() == N * N && fabsf(px[N * 20 + 20][0] - filters[i].value) < 0.01f, filters[i].what);
	}

	use("#version 410 core\nin vec2 uv; out vec4 c; uniform sampler2D t; void main() { c = texture(t, uv); }");
	for (int srgb = 0; srgb < 2; srgb++) {
		GLuint words[16];
		for (int i = 0; i < 16; i++)
			words[i] = 0x336699ccu;   // blue 0.2, green 0.4, red 0.6, alpha 0.8
		glDeleteTextures(1, &texture);
		glGenTextures(1, &texture);
		glBindTexture(GL_TEXTURE_2D, texture);
		glTexImage2D(GL_TEXTURE_2D, 0, srgb ? GL_SRGB8_ALPHA8 : GL_RGBA8, 4, 4, 0, GL_BGRA, GL_UNSIGNED_INT_8_8_8_8, words);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
		glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
		drawn();
		const float texel[2][4] = {{0.6f, 0.4f, 0.2f, 0.8f}, {0.3185f, 0.1329f, 0.0331f, 0.8f}};
		float most = 0;
		for (int k = 0; k < 4; k++)
			most = fmaxf(most, fabsf(px[N * 20 + 20][k] - texel[srgb][k]));
		check(most < 0.003f, srgb ? "GL_BGRA, GL_UNSIGNED_INT_8_8_8_8, sRGB" : "GL_BGRA, GL_UNSIGNED_INT_8_8_8_8");
	}
	printf("gl-rules-probe: %d wrong\n", wrong);
	return wrong != 0;
}
