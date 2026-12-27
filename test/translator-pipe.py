#!/usr/bin/env python3
"""The translator's --pipe mode against a run for each function: the same bytes, the same words, and the time of each (medians).

    translator-pipe.py <air2amdgpu> <directory of AIR files, <anything>-<function>-<n>.bc[.<n>], as RDNA4_KEEP_AIR leaves them>
"""
import glob, os, re, struct, subprocess, sys, tempfile, time

tool, corpus = sys.argv[1:3]
SETTINGS = ["RDNA4_DRAW_SCRATCH=1", "RDNA4_ALLOW_SCRATCH=1", "RDNA4_AIR2AMDGPU_GROUPS=512", "RDNA4_AIR2AMDGPU_MRT", "RDNA4_AIR2AMDGPU_ALPHA"]
env = {**{k: v for k, v in os.environ.items() if not k.startswith("RDNA4_")}, **dict(s.split("=") for s in SETTINGS if "=" in s)}
out = tempfile.mkdtemp() + "/out"

def result():
    data = open(out, "rb").read() if os.path.exists(out) else None
    if data is not None:
        os.unlink(out)
    return data

def once(path, name):
    start = time.perf_counter()
    said = subprocess.run([tool, path, name, out], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env).stdout
    return said, result(), time.perf_counter() - start

class Pipe:
    def __init__(self):
        self.p = subprocess.Popen([tool, "--pipe"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        self.p.wait()   # (it leaves its child)
    def __call__(self, path, name):
        start = time.perf_counter()
        words = "".join(w + "\0" for w in [path, name, out] + SETTINGS).encode()
        self.p.stdin.write(struct.pack("I", len(words)) + words)
        self.p.stdin.flush()
        said = b""
        while not said.endswith(b"\0"):
            got = os.read(self.p.stdout.fileno(), 65536)
            if not got:   # crashed: the driver would run the function on its own
                self.__init__()
                return None, result(), 0
            said += got
        return said[:-1], result(), time.perf_counter() - start

files = [(f, m.group(1)) for f in sorted(glob.glob(corpus + "/*.bc*")) if (m := re.search(r"rdna4mtl-\d+-(.+)-\d+\.bc", f))]
assert files, "no AIR files"
pipe, wrong, times = Pipe(), 0, {"a run each": [], "pipe, first": [], "pipe, again": []}
for path, name in files:
    a, b = once(path, name), pipe(path, name)
    c = pipe(path, name) if b[0] is not None else b
    if b[0] is None:
        print("ended the pipe:", path, a[0][:200])
        wrong += a[1] is not None
        continue
    if a[:2] != b[:2] or a[:2] != c[:2]:
        wrong += 1
        print("DIFFERENT:", path, a[0][:200], b[0][:200])
    for k, v in zip(times, (a, b, c)):
        times[k].append(v[2] * 1e3)
for k, v in times.items():
    print("%-12s median %6.2f ms, in all %8.1f ms" % (k, sorted(v)[len(v) // 2], sum(v)))
print("%d functions, %d wrong" % (len(files), wrong))
sys.exit(wrong > 0)
