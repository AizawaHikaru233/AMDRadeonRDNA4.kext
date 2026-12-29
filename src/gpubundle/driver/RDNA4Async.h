// The bookkeeping of RDNA4_ASYNC=1: command buffers of compute work alone on a compute queue of the card, beside the draws on the gfx ring.
// Plain C++ without the card or Metal (test/test-async.cpp): which command buffer waits for which, and the packets of a compute job.
#pragma once
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <map>
#include <mutex>
#include <utility>
#include <vector>

namespace async4 {

enum class Lane : uint8_t { Gfx, Compute };
enum class State : uint8_t { Reserved, Submitted };   // (one that is done is forgotten)

// The memory a command buffer reaches, by GPU address: what two of them may not touch at once
struct Access {
	using Span = std::pair<uint64_t, uint64_t>;   // [first, second)
	std::vector<Span> reads, writes;

	void add(uint64_t lo, uint64_t hi, bool write)
	{
		if (lo && lo < hi)
			(write ? writes : reads).push_back({ lo, hi });
	}
	static void merge(std::vector<Span> &v)
	{
		std::sort(v.begin(), v.end());
		size_t n = 0;
		for (const Span &s : v)
			if (n && s.first <= v[n - 1].second)
				v[n - 1].second = std::max(v[n - 1].second, s.second);
			else
				v[n++] = s;
		v.resize(n);
	}
	void close() { merge(reads), merge(writes); }   // before the first conflict()
	static bool meet(const std::vector<Span> &a, const std::vector<Span> &b)
	{
		for (size_t i = 0, j = 0; i < a.size() && j < b.size();) {
			if (a[i].first < b[j].second && b[j].first < a[i].second)
				return true;
			a[i].second <= b[j].second ? i++ : j++;
		}
		return false;
	}
	bool conflict(const Access &o) const { return meet(writes, o.writes) || meet(writes, o.reads) || meet(reads, o.writes); }
};

// What a command buffer waits for: another one on its lane (the card runs a lane in order) or, on the other lane, done
struct Wait {
	uint64_t id;
	bool done;
};

// Every command buffer from its turn in its queue (reserve) until it is done. It waits only for ones that had their turn before it, so
// there is no circle. Whoever waits must not be what an earlier one needs to get on: the device's work queue never waits here for one
// that is only reserved.
class Timeline {
	struct Job {
		const void *queue;
		Lane lane;
		State state = State::Reserved;
		Access access;
		std::vector<std::pair<const void *, uint64_t>> signals;
	};
	std::mutex _lock;
	std::condition_variable _changed;
	std::map<uint64_t, Job> _jobs;
	uint64_t _next = 1;

	static bool satisfied(const std::map<uint64_t, Job> &jobs, const Wait &w)
	{
		const auto at = jobs.find(w.id);
		return at == jobs.end() || (!w.done && at->second.state == State::Submitted);
	}

public:
	// Its turn: `waits` gets what it has to wait for, besides what is in it (an event's)
	uint64_t reserve(const void *queue, Lane lane, Access access, std::vector<Wait> &waits)
	{
		access.close();
		std::lock_guard<std::mutex> hold(_lock);
		for (const auto &it : _jobs) {
			const Job &j = it.second;
			const bool other = j.lane != lane;
			// a queue's own order holds whatever they touch
			if ((other && j.queue == queue) || ((other || j.state == State::Reserved) && j.access.conflict(access)))
				waits.push_back({ it.first, other });
		}
		Job &mine = _jobs[_next];
		mine.queue = queue, mine.lane = lane, mine.access = std::move(access);
		return _next++;
	}
	// Whether one of the queue's is not done on that lane
	bool open(const void *queue, Lane lane)
	{
		std::lock_guard<std::mutex> hold(_lock);
		return std::any_of(_jobs.begin(), _jobs.end(), [&](const auto &it) { return it.second.queue == queue && it.second.lane == lane; });
	}
	void submitted(uint64_t id, std::vector<std::pair<const void *, uint64_t>> signals = {})
	{
		{
			std::lock_guard<std::mutex> hold(_lock);
			const auto at = _jobs.find(id);
			if (at == _jobs.end())
				return;
			Job &j = at->second;
			j.state = State::Submitted, j.signals = std::move(signals);
		}
		_changed.notify_all();
	}
	void done(uint64_t id)
	{
		{
			std::lock_guard<std::mutex> hold(_lock);
			_jobs.erase(id);
		}
		_changed.notify_all();
	}
	bool wait(const std::vector<Wait> &waits)
	{
		std::unique_lock<std::mutex> hold(_lock);
		bool slept = false;
		for (const Wait &w : waits)
			while (!satisfied(_jobs, w))
				slept = true, _changed.wait(hold);
		return slept;
	}
	// A submitted one that will signal the event with at least `value`: a wait for it, for one on `lane`
	bool signaller(const void *event, uint64_t value, Lane lane, Wait *wait)
	{
		std::lock_guard<std::mutex> hold(_lock);
		for (const auto &it : _jobs)
			for (const auto &s : it.second.signals)
				if (it.second.state == State::Submitted && s.first == event && s.second >= value)
					return *wait = { it.first, it.second.lane != lane }, true;
		return false;
	}
	// Until something changes, `us` at most
	void doze(uint32_t us)
	{
		std::unique_lock<std::mutex> hold(_lock);
		_changed.wait_for(hold, std::chrono::microseconds(us));
	}
	// Until all that had their turn by now are done; `onCard`: only those the compute queue has (what the work queue may wait for)
	void idle(bool onCard)
	{
		std::vector<Wait> all;
		{
			std::lock_guard<std::mutex> hold(_lock);
			for (const auto &it : _jobs)
				if (!onCard || (it.second.lane == Lane::Compute && it.second.state == State::Submitted))
					all.push_back({ it.first, true });
		}
		wait(all);
	}
	size_t count()
	{
		std::lock_guard<std::mutex> hold(_lock);
		return _jobs.size();
	}
};

// ---- the packets. The registers are the gfx ring's dispatch's (dispatchOnRing:), all of them each time: nothing is known of the job before.

// What a compute job may take of the card while a frame is drawn. Without a limit its waves fill every slot, and those of the draws get in one
// by one as they end: a frame of 2 ms took 13 (RX 9070 XT, 2026-12-26).
struct Share {
	uint32_t limits = 0;     // COMPUTE_RESOURCE_LIMITS
	uint32_t cus = ~0u;      // COMPUTE_STATIC_THREAD_MGMT_SE0..3: SA0_CU_EN 15:0, SA1_CU_EN 31:16
	bool none() const { return !limits && cus == ~0u; }
};
// waves: percent of each engine's wave slots, WAVES_PER_SH 9:0, which counts a shader engine's on GFX12 (Mesa's
// ac_get_compute_resource_limits): 16 CUs of 2 SIMDs of 16 waves on Navi 48 and 44. Not below a threadgroup of 1024 threads, twice.
// cus: percent of the CUs, whole WGPs of the 4 in each array, two at least: one of them may be fused off.
inline Share shareOf(uint32_t waves, uint32_t cus)
{
	enum : uint32_t { kEngineWaves = 512, kWgps = 4 };
	Share s;
	if (waves < 100)
		s.limits = std::max(64u, kEngineWaves * waves / 100);
	if (cus < 100) {
		const uint32_t wgps = std::max(2u, (kWgps * cus + 50) / 100);
		if (wgps < kWgps)
			s.cus = ((1u << 2 * wgps) - 1) * 0x10001u;
	}
	return s;
}

// Where a command buffer of compute work goes while the process draws. From the card (RX 9070 XT, frames and kernels of 2 and 3 ms from two
// queues: a frame's median ms, the 1 % low in fps, dispatches a second; "ring": the way without RDNA4_ASYNC):
//                                ring            50 % of the waves    75 % of the CUs
//   depth only                   11.5  75 257    4.0  69 295          2.2 185 224
//   fragment shaders             11.8  77 253    14.2   - 270         9.5  89 238
//   depth only, large kernels     5.3 146 183    not measured         2.3 107 229
//   shaders, large kernels        5.4 141 181    14.2   - 270         not measured
// The waves' limit is an engine's total and keeps no CU free: one frame in twenty waited 11 to 14 ms, before its pass began. So whole CUs are
// kept free. Command buffers with a large kernel go the way without RDNA4_ASYNC, through the work queue, one a frame: that has the evener frames.
// Fewer CUs for them would be half, the next step of the mask, and those had 160 dispatches a second beside fragment shaders: fewer than that way.
struct Limits {
	uint32_t waves = 100, cus = 75;   // percent, beside any draw (cus 0: the ring)
	bool always = false;              // never the ring (measuring)
};
struct Place {
	bool ring = false;
	Share share;
};
inline Place placeOf(bool drawing, bool large, const Limits &l)
{
	if (!drawing)
		return {};
	if (!l.always && (large || !l.cus))
		return { true, {} };
	return { false, shareOf(l.waves, l.cus) };
}

struct Dispatch {
	uint64_t code, kernarg, scratch;
	uint32_t rsrc1, rsrc2, rsrc3, tmpring;
	uint32_t groups[3], size[3];
	bool wave32, userData;   // userData: USER_DATA_0, 1 hold the kernargs' address
	bool barrier;            // what follows waits for it
	Share share;
};
enum : uint32_t { kDispatchMost = 64, kJobEndDwords = 2 + 8 + 8, kShareEndDwords = 3 + 4 + 4, kJobStartDwords = 8 };

inline uint32_t putStamp(uint32_t *ib, uint64_t at)   // the card's clock once all before is done (releaseMemTimestamp)
{
	const uint32_t p[8] = { 0xc0064900u, 0x28u | 5u << 8, 3u << 29, (uint32_t)at, (uint32_t)(at >> 32), 0, 0, 0 };
	memcpy(ib, p, sizeof p);
	return 8;
}
inline uint32_t putFlush(uint32_t *ib)   // EVENT_WRITE CS_PARTIAL_FLUSH
{
	ib[0] = 0xc0004600u, ib[1] = 7u | 4u << 8;
	return 2;
}
inline uint32_t putBarrier(uint32_t *ib)   // the kernels before done, the shader caches invalidated (the L2 is one for all of them)
{
	const uint32_t acquire[8] = { 0xc0065800u, 0, 0xffffffffu, 0x00ffffffu, 0, 0, 0x0000000au, 0x00000381u };
	const uint32_t n = putFlush(ib);
	memcpy(ib + n, acquire, sizeof acquire);
	return n + 8;
}
inline uint32_t putDispatch(uint32_t *ib, const Dispatch &d)
{
	uint32_t n = 0;
	const auto sh = [&](uint32_t reg, std::initializer_list<uint32_t> v) {
		ib[n++] = 0xc0007600u | (uint32_t)v.size() << 16;
		ib[n++] = reg;
		for (uint32_t x : v)
			ib[n++] = x;
	};
	sh(0x20c, { (uint32_t)(d.code >> 8), (uint32_t)(d.code >> 40) });   // COMPUTE_PGM_LO, HI
	sh(0x212, { d.rsrc1, d.rsrc2 });
	sh(0x228, { d.rsrc3 });
	sh(0x215, { d.share.limits });   // COMPUTE_RESOURCE_LIMITS
	sh(0x218, { d.tmpring });   // COMPUTE_TMPRING_SIZE
	if (d.scratch)
		sh(0x210, { (uint32_t)(d.scratch >> 8), (uint32_t)(d.scratch >> 40) });   // COMPUTE_DISPATCH_SCRATCH_BASE
	sh(0x216, { d.share.cus, d.share.cus });   // STATIC_THREAD_MGMT_SE0, SE1
	sh(0x219, { d.share.cus, d.share.cus });   // SE2, SE3
	sh(0x22b, { 0, 0, 0, 0 });      // SE4..SE7: none on Navi 48
	sh(0x204, { 0, 0, 0 });         // COMPUTE_START_X, Y, Z
	sh(0x207, { d.size[0], d.size[1], d.size[2] });
	if (d.userData)
		sh(0x240, { (uint32_t)d.kernarg, (uint32_t)(d.kernarg >> 32) });
	const uint32_t go[5] = { 0xc0031502u, d.groups[0], d.groups[1], d.groups[2], 1u | 1u << 2 | (d.wave32 ? 1u << 15 : 0u) };
	memcpy(ib + n, go, sizeof go);
	n += 5;
	return n + (d.barrier ? putBarrier(ib + n) : 0);
}
// The limits taken back: the queue is other processes' too
inline uint32_t putShareEnd(uint32_t *ib)
{
	const uint32_t p[kShareEndDwords] = { 0xc0017600u, 0x215, 0, 0xc0027600u, 0x216, ~0u, ~0u, 0xc0027600u, 0x219, ~0u, ~0u };
	memcpy(ib, p, sizeof p);
	return kShareEndDwords;
}
// All of it done, its end on the card's clock, the L2 written back and `value` at `word`: last, whoever sees it may use the rest
inline uint32_t putEnd(uint32_t *ib, uint64_t stamp, uint64_t word, uint32_t value)
{
	uint32_t n = putFlush(ib);
	n += putStamp(ib + n, stamp);
	const uint32_t p[8] = { 0xc0064900u, 1u << 22 | 1u << 21 | 3u << 25 | 0x14u | 5u << 8, 1u << 29, (uint32_t)word, (uint32_t)(word >> 32), value, 0, 0 };
	memcpy(ib + n, p, sizeof p);
	return n + 8;
}
}   // namespace async4
