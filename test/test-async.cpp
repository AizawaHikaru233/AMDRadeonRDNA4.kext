// test-async: RDNA4Async.h without the card. The packets of a compute job walked and compared with what they are to set; overlaps against a look
// at every byte; and a model of the driver: threads for the command queues, one for the gfx ring and one for the compute queue, memory that
// the jobs read and write. Whatever ran beside what, the memory has to be as if the jobs had run one after another in the order of their turns.
#include "RDNA4Async.h"
#include <atomic>
#include <cstdio>
#include <deque>
#include <functional>
#include <random>
#include <thread>
#include <unistd.h>

using namespace async4;
static int gWrong, gCases;
#define CHECK(x) (gCases++, (x) ? (void)0 : (void)(gWrong++, printf("WRONG line %d: %s\n", __LINE__, #x)))

static void packets()
{
	Dispatch d = {};
	d.code = 0x123456789a00ull, d.kernarg = 0x3344556677c0ull, d.scratch = 0x8877665500ull;
	d.rsrc1 = 11, d.rsrc2 = 12, d.rsrc3 = 13, d.tmpring = 14, d.wave32 = d.userData = d.barrier = true;
	for (uint32_t i = 0; i < 3; i++)
		d.groups[i] = 20 + i, d.size[i] = 30 + i;
	uint32_t ib[256];
	uint32_t n = putStamp(ib, 0x1000000010ull);
	CHECK(n == kJobStartDwords);
	const uint32_t one = putDispatch(ib + n, d);
	CHECK(one <= kDispatchMost);
	n += one;
	const uint32_t end = putEnd(ib + n, 0x1000000018ull, 0x1000000000ull, 77);
	CHECK(end == kJobEndDwords);
	n += end;
	std::map<uint32_t, uint32_t> sh;
	std::vector<uint32_t> ops;
	uint32_t i = 0;
	while (i < n) {
		const uint32_t h = ib[i], count = (h >> 16 & 0x3fff) + 1, op = h >> 8 & 0xff;
		CHECK(h >> 30 == 3);
		if (h >> 30 != 3)
			return;
		if (op == 0x76)
			for (uint32_t k = 1; k < count; k++)
				sh[ib[i + 1] + k - 1] = ib[i + 1 + k];
		else
			ops.push_back(op);
		if (op == 0x15)
			CHECK(ib[i + 1] == 20 && ib[i + 2] == 21 && ib[i + 3] == 22 && ib[i + 4] == (1u | 4u | 1u << 15));
		i += 1 + count;
	}
	CHECK(i == n);
	// start stamp; dispatch, flush, caches; flush, end stamp, the word last
	CHECK((ops == std::vector<uint32_t> { 0x49, 0x15, 0x46, 0x58, 0x46, 0x49, 0x49 }));
	CHECK(ib[n - 5] == 0 && ib[n - 4] == 0x10 && ib[n - 3] == 77 && ib[n - 6] == 1u << 29);
	CHECK(sh[0x20c] == (uint32_t)(d.code >> 8) && sh[0x20d] == (uint32_t)(d.code >> 40));
	CHECK(sh[0x212] == 11 && sh[0x213] == 12 && sh[0x228] == 13 && sh[0x218] == 14 && sh[0x215] == 0);
	CHECK(sh[0x210] == (uint32_t)(d.scratch >> 8) && sh[0x240] == (uint32_t)d.kernarg && sh[0x241] == (uint32_t)(d.kernarg >> 32));
	CHECK(sh[0x207] == 30 && sh[0x208] == 31 && sh[0x209] == 32 && sh[0x216] == ~0u && sh[0x21a] == ~0u && sh[0x22e] == 0);
	// a share of the card: in the dispatch, and taken back at the job's end
	CHECK(shareOf(100, 100).none() && shareOf(50, 100).limits == 256 && shareOf(25, 100).limits == 128 && shareOf(1, 100).limits == 64 && shareOf(99, 100).limits < 512);
	CHECK(shareOf(50, 100).cus == ~0u && shareOf(100, 75).cus == 0x003f003fu && shareOf(100, 50).cus == 0x000f000fu && shareOf(100, 0).cus == 0x000f000fu);
	d.share = shareOf(50, 75);
	n = putDispatch(ib, d);
	const uint32_t last = n;
	n += putShareEnd(ib + n);
	CHECK(last == one && n == last + kShareEndDwords);
	for (const uint32_t stop : { last, n }) {
		sh.clear();
		for (i = 0; i < stop; i += 2 + (ib[i] >> 16 & 0x3fff))
			for (uint32_t k = 1; (ib[i] >> 8 & 0xff) == 0x76 && k <= (ib[i] >> 16 & 0x3fff); k++)
				sh[ib[i + 1] + k - 1] = ib[i + 1 + k];
		const uint32_t cus = stop == last ? 0x003f003fu : ~0u;
		CHECK(i == stop && sh[0x215] == (stop == last ? 256u : 0u) && sh[0x216] == cus && sh[0x217] == cus && sh[0x219] == cus && sh[0x21a] == cus && sh[0x218] == 14);
	}
	const auto same = [](Share a, Share b) { return a.limits == b.limits && a.cus == b.cus; };
	for (const bool large : { false, true }) {
		const Place none = placeOf(false, large, {}), draws = placeOf(true, large, {}), waves = placeOf(true, large, { 50, 100, false });
		CHECK(!none.ring && none.share.none() && !placeOf(false, large, { 100, 0, false }).ring);
		CHECK(draws.ring == large && (large || same(draws.share, shareOf(100, 75))));
		CHECK(waves.ring == large && (large || same(waves.share, shareOf(50, 100))));
		CHECK(placeOf(true, large, { 100, 0, false }).ring);
		CHECK(!placeOf(true, large, { 25, 50, true }).ring && same(placeOf(true, large, { 25, 50, true }).share, shareOf(25, 50)));
	}
	d.share = {};
	d.barrier = false;
	CHECK(putDispatch(ib, d) == one - 10);
}

static void overlaps()
{
	std::mt19937 r(1);
	int wrong = 0;
	for (int c = 0; c < 20000; c++) {
		Access a, b;
		uint8_t ua[64] = {}, ub[64] = {};
		for (int k = 0; k < 6; k++) {
			Access &to = k & 1 ? a : b;
			const uint32_t lo = 1 + r() % 60, hi = std::min(64u, lo + (uint32_t)(r() % 6));
			const bool w = r() % 3 == 0;
			to.add(lo, hi, w);
			for (uint32_t i = lo; i < hi; i++)
				(k & 1 ? ua : ub)[i] |= w ? 2 : 1;
		}
		bool want = false;
		for (int i = 0; i < 64; i++)
			want |= (ua[i] && ub[i] && ((ua[i] | ub[i]) & 2));
		a.close(), b.close();
		wrong += a.conflict(b) != want || b.conflict(a) != want;
	}
	CHECK(!wrong);
}

static Access touch(uint64_t lo, bool write)
{
	Access a;
	a.add(lo, lo + 16, write);
	return a;
}
static void rules()
{
	Timeline t;
	const int q[3] = {};
	std::vector<Wait> w;
	const uint64_t draw = t.reserve(&q[0], Lane::Gfx, touch(100, true), w);
	CHECK(w.empty());
	const uint64_t apart = t.reserve(&q[1], Lane::Compute, touch(200, true), w);
	CHECK(w.empty());                                                      // nothing shared: beside it
	const uint64_t reads = t.reserve(&q[1], Lane::Compute, touch(100, false), w);
	CHECK(w.size() == 1 && w[0].id == draw && w[0].done);                  // what the draws write: once they are done
	w.clear();
	const uint64_t next = t.reserve(&q[2], Lane::Gfx, touch(100, false), w);
	CHECK(w.size() == 1 && w[0].id == draw && !w[0].done);                 // on the ring behind it: once it is on it
	w.clear();
	t.submitted(draw);
	(void)t.reserve(&q[2], Lane::Gfx, touch(100, true), w);
	CHECK(w.size() == 2 && w[0].id == reads && w[0].done && w[1].id == next && !w[1].done);
	w.clear();
	(void)t.reserve(&q[1], Lane::Gfx, touch(900, true), w);                // a queue's own order, whatever it touches
	CHECK(w.size() == 2 && w[0].id == apart && w[1].id == reads && w[0].done && w[1].done);
	CHECK(t.open(&q[1], Lane::Compute) && t.open(&q[1], Lane::Gfx) && !t.open(&q[0], Lane::Compute));

	Wait e;
	const int event = 0;
	CHECK(!t.signaller(&event, 3, Lane::Gfx, &e));
	t.submitted(apart, { { &event, 3 } });
	CHECK(t.signaller(&event, 3, Lane::Gfx, &e) && e.id == apart && e.done);
	CHECK(t.signaller(&event, 2, Lane::Compute, &e) && e.id == apart && !e.done);
	CHECK(!t.signaller(&event, 4, Lane::Gfx, &e) && !t.signaller(&q, 3, Lane::Gfx, &e));
	t.done(apart);
	CHECK(!t.signaller(&event, 3, Lane::Gfx, &e));
	CHECK(!t.wait({ { apart, true }, { draw, false } }));                  // both are: it does not sleep
}

// ---- the model
struct Ring {   // what is put in runs in order on a thread
	std::mutex lock;
	std::condition_variable changed;
	std::deque<std::function<void()>> work;
	bool over = false;
	std::thread thread { [this] {
		for (;;) {
			std::function<void()> next;
			{
				std::unique_lock<std::mutex> hold(lock);
				changed.wait(hold, [this] { return over || !work.empty(); });
				if (work.empty())
					return;
				next = std::move(work.front());
				work.pop_front();
			}
			next();
		}
	} };
	void put(std::function<void()> f)
	{
		{
			std::lock_guard<std::mutex> hold(lock);
			work.push_back(std::move(f));
		}
		changed.notify_all();
	}
	~Ring()
	{
		{
			std::lock_guard<std::mutex> hold(lock);
			over = true;
		}
		changed.notify_all();
		thread.join();
	}
};
struct Work { uint64_t id = 0; uint32_t seed = 0; std::vector<int> reads, writes; };
enum { kCells = 24 };
static void step(uint64_t *cells, const Work &w, bool slowly)
{
	uint64_t h = w.seed;
	for (int c : w.reads)
		h = h * 1099511628211ull + __atomic_load_n(&cells[c], __ATOMIC_RELAXED);
	if (slowly)
		usleep(w.seed % 60);
	for (int c : w.writes)
		__atomic_store_n(&cells[c], h = h * 31 + (uint64_t)c, __ATOMIC_RELAXED);
}
static void model(uint32_t seed)
{
	enum { kQueues = 4, kEach = 60 };
	uint64_t cells[kCells] = {}, want[kCells] = {};
	std::atomic<uint32_t> ends {0}, beside {0}, running {0};
	std::vector<Work> all;
	std::mutex allLock;
	Timeline t;
	{
		Ring gfx, compute;
		std::vector<std::thread> queues;
		for (int q = 0; q < kQueues; q++)
			queues.emplace_back([&, q] {
				std::mt19937 r(seed * 100 + (uint32_t)q);
				for (int k = 0; k < kEach; k++) {
					Work w;
					w.seed = (uint32_t)r();
					Access a;
					for (int i = 0; i < 3; i++) {
						const int c = (int)(r() % kCells);
						(i ? w.reads : w.writes).push_back(c);
						a.add(64 + 8 * (uint64_t)c, 72 + 8 * (uint64_t)c, !i);
					}
					Lane lane = q == 0 ? Lane::Gfx : q == 1 ? Lane::Compute : r() % 2 ? Lane::Gfx : Lane::Compute;
					if (lane == Lane::Compute && t.open(&queues + q, Lane::Gfx))
						lane = Lane::Gfx;
					std::vector<Wait> waits;
					w.id = t.reserve(&queues + q, lane, a, waits);
					{
						std::lock_guard<std::mutex> hold(allLock);
						all.push_back(w);
					}
					t.wait(waits);
					const auto run = [&, w] {
						if (running++)
							beside++;
						step(cells, w, true);
						running--;
						ends++;
						t.done(w.id);
					};
					// (on its ring first: what waits for that alone goes in behind it)
					(lane == Lane::Gfx ? gfx : compute).put(run);
					t.submitted(w.id);
				}
			});
		for (std::thread &q : queues)
			q.join();
		t.idle(false);
	}
	std::sort(all.begin(), all.end(), [](const Work &a, const Work &b) { return a.id < b.id; });
	for (const Work &w : all)
		step(want, w, false);
	CHECK(ends == kQueues * kEach && !t.count() && !memcmp(cells, want, sizeof cells));
	CHECK(beside > 0);
}

int main()
{
	alarm(120);   // (a circle of waits)
	packets();
	overlaps();
	rules();
	for (uint32_t s = 0; s < 12; s++)
		model(s);
	printf("test-async: %d of %d wrong\n", gWrong, gCases);
	return gWrong != 0;
}
