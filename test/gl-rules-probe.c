// gl-rules-probe.c: what OpenGL promises and went wrong on our driver (found by random scenes against an M5, 2027-01-01):
//   a derivative beside a discarded pixel, primitive restart at the app's index (lists too), textureLod without a mipmap filter,
//   textures of GL_BGRA with GL_UNSIGNED_INT_8_8_8_8 (linear and sRGB), conditional rendering (it hung), coloured borders and GL_CLAMP,
//   geometry shaders (gl_PrimitiveID too), textureQueryLod where nothing changes, wide lines and polygons as points. Exit 1 if one is off.
//
//   clang -O1 -arch x86_64 -mmacosx-version-min=13.0 -framework OpenGL test/gl-rules-probe.c -o gl-rules-probe
#define GL_SILENCE_DEPRECATION
#include <OpenGL/OpenGL.h>
#define GL_DO_NOT_WARN_IF_MULTI_GL_VERSION_HEADERS_INCLUDED
#include <OpenGL/gl.h>
#include <OpenGL/gl3.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

static GLuint useWith(const char *geometry, const char *fragment) {
	GLuint p = glCreateProgram();
	glAttachShader(p, shader(GL_VERTEX_SHADER, "#version 410 core\nlayout(location = 0) in vec2 p; out vec2 uv;\n"
	                                           "void main() { gl_Position = vec4(p, 0, 1); uv = p * 0.5 + 0.5; }"));
	if (geometry)
		glAttachShader(p, shader(GL_GEOMETRY_SHADER, geometry));
	glAttachShader(p, shader(GL_FRAGMENT_SHADER, fragment));
	glLinkProgram(p);
	glUseProgram(p);
	return p;
}
static GLuint use(const char *fragment) { return useWith(0, fragment); }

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

static int near(int i, float a, float b, float c, float d) {
	return fabsf(px[i][0] - a) < 0.01f && fabsf(px[i][1] - b) < 0.01f && fabsf(px[i][2] - c) < 0.01f && fabsf(px[i][3] - d) < 0.01f;
}

static void target(void) {   // a float texture to draw into, N x N
	GLuint frame, texture;
	glGenTextures(1, &texture);
	glBindTexture(GL_TEXTURE_2D, texture);
	glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA32F, N, N, 0, GL_RGBA, GL_FLOAT, 0);
	glGenFramebuffers(1, &frame);
	glBindFramebuffer(GL_FRAMEBUFFER, frame);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, texture, 0);
	glViewport(0, 0, N, N);
}

// What only the old profile has: glLineWidth above one, glPolygonMode's points, GL_CLAMP
static void legacy(void) {
	CGLPixelFormatAttribute want[] = {kCGLPFAAccelerated, 0};
	CGLPixelFormatObj format;
	CGLContextObj context;
	GLint n;
	if (CGLChoosePixelFormat(want, &format, &n) || !format || CGLCreateContext(format, 0, &context))
		return check(0, "an OpenGL 2.1 context");
	CGLSetCurrentContext(context);
	target();
	glClearColor(-1, -1, -1, -1);
	glClear(GL_COLOR_BUFFER_BIT);
	glLineWidth(5);
	glBegin(GL_LINES), glVertex2f(-1, 0), glVertex2f(1, 0), glEnd();
	check(drawn() == 5 * N, "a line five pixels wide");
	glClear(GL_COLOR_BUFFER_BIT);
	glPolygonMode(GL_FRONT_AND_BACK, GL_POINT);
	glPointSize(4);
	glBegin(GL_TRIANGLES), glVertex2f(-0.5f, -0.5f), glVertex2f(0.5f, -0.5f), glVertex2f(0, 0.5f), glEnd();
	check(drawn() == 3 * 16, "a triangle as three points of four pixels");
	glPolygonMode(GL_FRONT_AND_BACK, GL_FILL);
	GLuint texture;
	const float white[4][4] = {{1, 1, 1, 1}, {1, 1, 1, 1}, {1, 1, 1, 1}, {1, 1, 1, 1}}, border[4] = {0.5f, 0, 0.25f, 1};
	glGenTextures(1, &texture);
	glBindTexture(GL_TEXTURE_2D, texture);
	glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 2, 2, 0, GL_RGBA, GL_FLOAT, white);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
	glTexParameterfv(GL_TEXTURE_2D, GL_TEXTURE_BORDER_COLOR, border);
	glEnable(GL_TEXTURE_2D);
	glTexEnvi(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, GL_REPLACE);
	for (int half = 0; half < 2; half++) {   // (GL_CLAMP stops at the edge, where the texel and the border are mixed)
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, half ? GL_CLAMP : GL_CLAMP_TO_BORDER);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
		glTexCoord2f(3, 0.5f);
		glBegin(GL_QUADS), glVertex2f(-1, -1), glVertex2f(1, -1), glVertex2f(1, 1), glVertex2f(-1, 1), glEnd();
		drawn();
		check(half ? near(N * 20 + 20, 0.75f, 0.5f, 0.625f, 1) : near(N * 20 + 20, 0.5f, 0, 0.25f, 1), half ? "GL_CLAMP mixes in the border's colour" : "a coloured border");
	}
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
	GLuint arrays, buffers[2], texture, query;
	target();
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

	use("#version 410 core\nin vec2 uv; out vec4 c; uniform sampler2D t; void main() { c = vec4(textureQueryLod(t, vec2(0.3)).y < -100.0, textureQueryLod(t, uv).y < -100.0, 0, 1); }");
	glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
	drawn();
	check(near(N * 20 + 20, 1, 0, 0, 1), "textureQueryLod where nothing changes");

	use("#version 410 core\nout vec4 c; void main() { c = vec4(1); }");
	glGenQueries(1, &query);
	for (int seen = 0; seen < 2; seen++) {
		clear();
		glBeginQuery(GL_ANY_SAMPLES_PASSED, query);
		if (seen)
			glDrawArrays(GL_TRIANGLE_STRIP, 4, 4);
		glEndQuery(GL_ANY_SAMPLES_PASSED);
		glBeginConditionalRender(query, GL_QUERY_WAIT);
		glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
		glEndConditionalRender();
		check(drawn() == seen * N * N, seen ? "conditional rendering after something was seen" : "conditional rendering after nothing was seen");
	}

	// each triangle moved to the left half; its own number, its vertices' numbers and a value of the vertex shader's
	useWith("#version 410 core\nlayout(triangles) in; layout(triangle_strip, max_vertices = 3) out; in vec2 uv[]; out vec2 at; void main() { for (int i = 0; i < 3; i++) { "
	        "gl_Position = vec4(gl_in[i].gl_Position.x * 0.5 - 0.5, gl_in[i].gl_Position.y, 0, 1); at = uv[i]; EmitVertex(); } EndPrimitive(); }",
	        "#version 410 core\nin vec2 at; out vec4 c; void main() { c = vec4(at, 0, 1); }");
	clear();
	glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
	check(drawn() == N * N / 2 && near(N * 32 + 16, 0.5f + 1.f / N, 0.5f + 0.5f / N, 0, 1), "a geometry shader");
	// (Apple's GPUs count the primitives instead: OpenGL has the number that the geometry shader wrote)
	useWith("#version 410 core\nlayout(points) in; layout(triangle_strip, max_vertices = 4) out; void main() { for (int i = 0; i < 4; i++) { "
	        "gl_Position = vec4(i & 1, i >> 1, 0, 0.5) * 2 - vec4(1, 1, 0, 0); gl_PrimitiveID = 40 + gl_PrimitiveIDIn; EmitVertex(); } EndPrimitive(); }",
	        "#version 410 core\nout vec4 c; void main() { c = vec4(gl_PrimitiveID); }");
	clear();
	glDrawArrays(GL_POINTS, 0, 1);
	const int all = drawn() == N * N, own = near(N * 20 + 20, 40, 40, 40, 40);
	check(all && (own || strstr((const char *)glGetString(GL_RENDERER), "Apple")), "a geometry shader that writes gl_PrimitiveID");

	legacy();
	printf("gl-rules-probe: %d wrong\n", wrong);
	return wrong != 0;
}
