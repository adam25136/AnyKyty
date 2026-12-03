#version 460
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_ballot : require
#extension GL_KHR_shader_subgroup_quad : require
#extension GL_KHR_shader_subgroup_shuffle : require
#if MR
#extension GL_EXT_maximal_reconvergence : require
#endif
#if FQ
#extension GL_EXT_shader_quad_control : require
layout(full_quads) in;
#endif
#if EARLY
layout(early_fragment_tests) in;
#endif

layout(location = 0) out uint out_value;
layout(std430, set = 0, binding = 0) buffer Counters { uint c[]; };
layout(push_constant) uniform Push { uint limit; uint key_mod; uint seed; } pc;

const uint LIVE = 0u, SUBGROUPS = 1u, QUADS = 2u, ACT_HIST = 3u, QB_HIST = 8u, VIS_HIST = 13u,
           LIVE_HIST = 18u, ORPHAN_BALLOT = 23u, ORPHAN_QB = 24u, ORPHAN_VIS = 25u,
           LAYOUT_BAD = 26u, LIVE_NOT_ACTIVE = 27u, STUCK_SUBGROUPS = 28u, STUCK_LIVE = 29u,
           MISSED_LIVE = 30u, DOUBLE_LIVE = 31u, MAX_ITERS = 32u, SUM_ITERS = 33u,
           SUBGROUP_SIZE = 34u, HELPERS_BALLOT = 35u, HELPERS_VIS = 36u, STUCK_HELPER_BITS = 37u,
           STUCK_LIVE_BITS = 38u, FINISHED_SUBGROUPS = 39u, MIN_SUBGROUP_SIZE = 40u;

bool Helper() { return gl_HelperInvocation; }

uint Wqm(uint v) {
	uint merged = v | (v >> 1u);
	merged = merged | (merged >> 2u);
	return (merged & 0x11111111u) * 15u;
}

uvec4 Spread(uvec4 bits) {
	uvec4 any = bits;
	any = any | (bits >> 1u);
	any = any | (bits >> 2u);
	any = any | (bits >> 3u);
	return any & uvec4(0x11111111u);
}

uint QuadBallot(bool predicate) {
	uint word = (predicate && Helper()) ? 1u : 0u;
	uvec4 result = subgroupBallot(predicate);
	result |= Spread(subgroupBallot(subgroupQuadBroadcast(word, 0u) != 0u));
	result |= Spread(subgroupBallot(subgroupQuadBroadcast(word, 1u) != 0u)) << 1u;
	result |= Spread(subgroupBallot(subgroupQuadBroadcast(word, 2u) != 0u)) << 2u;
	result |= Spread(subgroupBallot(subgroupQuadBroadcast(word, 3u) != 0u)) << 3u;
	return result.x;
}

uint QuadLiveLanes(uint base) {
	uint live = subgroupBallot(!Helper()).x;
	return (live >> (base & 31u)) & 15u;
}

uint QuadPick(uint value, uint index) {
	uint picked = subgroupQuadBroadcast(value, 0u);
	uint m1 = subgroupQuadBroadcast(value, 1u);
	picked = index == 1u ? m1 : picked;
	uint m2 = subgroupQuadBroadcast(value, 2u);
	picked = index == 2u ? m2 : picked;
	uint m3 = subgroupQuadBroadcast(value, 3u);
	picked = index == 3u ? m3 : picked;
	return picked;
}

uint QuadShuffle(uint value, uint lane) {
	uint index = lane & 3u;
	uint base = lane & ~3u;
	uint quad_live = QuadLiveLanes(base);
	uint source = quad_live != 0u ? base + uint(findLSB(quad_live)) : lane;
	uint picked = QuadPick(value, index);
	return subgroupShuffle(picked, source);
}

uint FirstLane(uint ballot) {
	return uint(max(findLSB(ballot), 0));
}

uint ReadFirstLane(uint value, bool exec_lane) {
	uint lane = FirstLane(QuadBallot(exec_lane));
	return QuadShuffle(value, lane);
}

void probe_body()
{
	uint lane = gl_SubgroupInvocationID;
	uint base = lane & ~3u;
	ivec2 p = ivec2(gl_FragCoord.xy);

	uint live = subgroupBallot(!Helper()).x;
	uint active_lanes = subgroupBallot(true).x;
	uint qactive = QuadBallot(true);
	uint wqm = Wqm(live);

	uint token = 0xA5000000u | lane;
	uint vis = 0u;
	vis |= subgroupQuadBroadcast(token, 0u) == (0xA5000000u | (base + 0u)) ? 1u : 0u;
	vis |= subgroupQuadBroadcast(token, 1u) == (0xA5000000u | (base + 1u)) ? 2u : 0u;
	vis |= subgroupQuadBroadcast(token, 2u) == (0xA5000000u | (base + 2u)) ? 4u : 0u;
	vis |= subgroupQuadBroadcast(token, 3u) == (0xA5000000u | (base + 3u)) ? 8u : 0u;
	ivec2 p0 = subgroupQuadBroadcast(p, 0u);
	ivec2 p1 = subgroupQuadBroadcast(p, 1u);
	ivec2 p2 = subgroupQuadBroadcast(p, 2u);
	ivec2 p3 = subgroupQuadBroadcast(p, 3u);
	ivec2 corner = p & ivec2(~1);
	bool layout_bad = (lane & 3u) != uint((p.x & 1) + 2 * (p.y & 1));
	layout_bad = layout_bad || ((vis & 1u) != 0u && p0 != corner + ivec2(0, 0));
	layout_bad = layout_bad || ((vis & 2u) != 0u && p1 != corner + ivec2(1, 0));
	layout_bad = layout_bad || ((vis & 4u) != 0u && p2 != corner + ivec2(0, 1));
	layout_bad = layout_bad || ((vis & 8u) != 0u && p3 != corner + ivec2(1, 1));

#if EXEC == 0
	uint exec0 = wqm;
#elif EXEC == 1
	uint exec0 = wqm & active_lanes;
#else
	uint exec0 = wqm & qactive;
#endif

	uint key = (uint(p.x) * 73856093u ^ uint(p.y) * 19349663u ^ pc.seed) % pc.key_mod;
	uint e = exec0;
	uint iters = 0u;
	uint matched = 0u;
	uint work = key;
	for (;;) {
		bool more = subgroupBallot(e != 0u).x != 0u;
		if (!more || iters >= pc.limit) {
			break;
		}
		bool exec_lane = ((e >> lane) & 1u) != 0u;
		uint first = ReadFirstLane(key, exec_lane);
		bool hit = exec_lane && key == first;
#if DIV
		if (hit) {
			uint spin = (uint(p.x) * 2654435761u ^ uint(p.y) * 40503u ^ iters) % 97u;
			for (uint i = 0u; i < spin; i++) {
				work = work * 1664525u + 1013904223u + i;
			}
		}
#endif
		uint vcc = QuadBallot(hit);
		matched += hit ? 1u : 0u;
		e &= ~vcc;
		iters++;
	}
	bool stuck = e != 0u;

	if (!Helper()) {
		uint live_n = (live >> base) & 15u;
		uint act_n = (active_lanes >> base) & 15u;
		uint qa_n = (qactive >> base) & 15u;
		uint wqm_n = (wqm >> base) & 15u;
		atomicAdd(c[LIVE], 1u);
		if (((active_lanes >> lane) & 1u) == 0u) atomicAdd(c[LIVE_NOT_ACTIVE], 1u);
		if (stuck) atomicAdd(c[STUCK_LIVE], 1u);
		if (matched == 0u) atomicAdd(c[MISSED_LIVE], 1u);
		if (matched > 1u) atomicAdd(c[DOUBLE_LIVE], 1u);
		if (lane == base + uint(findLSB(live_n))) {
			atomicAdd(c[QUADS], 1u);
			atomicAdd(c[ACT_HIST + uint(bitCount(act_n))], 1u);
			atomicAdd(c[QB_HIST + uint(bitCount(qa_n))], 1u);
			atomicAdd(c[VIS_HIST + uint(bitCount(vis))], 1u);
			atomicAdd(c[LIVE_HIST + uint(bitCount(live_n))], 1u);
			if ((wqm_n & ~act_n) != 0u) atomicAdd(c[ORPHAN_BALLOT], 1u);
			if ((wqm_n & ~qa_n) != 0u) atomicAdd(c[ORPHAN_QB], 1u);
			if ((wqm_n & ~vis) != 0u) atomicAdd(c[ORPHAN_VIS], 1u);
			if (layout_bad) atomicAdd(c[LAYOUT_BAD], 1u);
			atomicAdd(c[HELPERS_BALLOT], uint(bitCount(act_n & ~live_n)));
			atomicAdd(c[HELPERS_VIS], uint(bitCount(vis & ~live_n)));
		}
		if (lane == uint(findLSB(live))) {
			atomicAdd(c[SUBGROUPS], 1u);
			atomicMax(c[SUBGROUP_SIZE], gl_SubgroupSize);
			atomicMin(c[MIN_SUBGROUP_SIZE], gl_SubgroupSize);
			if (stuck) {
				atomicAdd(c[STUCK_SUBGROUPS], 1u);
				atomicAdd(c[STUCK_HELPER_BITS], uint(bitCount(e & ~live)));
				atomicAdd(c[STUCK_LIVE_BITS], uint(bitCount(e & live)));
			} else {
				atomicAdd(c[FINISHED_SUBGROUPS], 1u);
				atomicMax(c[MAX_ITERS], iters);
				atomicAdd(c[SUM_ITERS], iters);
			}
		}
	}
	out_value = iters + (work & 0x80000000u);
#if KILL
	if (key == 0u) {
		discard;
	}
#endif
}

void main()
#if MR
[[maximally_reconverges]]
#endif
{
#if CTRL
	if (!(Helper() && (gl_SubgroupInvocationID & 3u) == 3u)) {
		probe_body();
	}
#else
	probe_body();
#endif
}
