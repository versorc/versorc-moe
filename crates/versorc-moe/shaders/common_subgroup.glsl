// Shared Vulkan 1.3 subgroup primitives enforcing Wave32/Wave64 semantics.
// Include with `#extension GL_GOOGLE_include_directive : require` and `#include "common_subgroup.glsl"`.
// Define `VERSORC_SUBGROUP_SUM` / `VERSORC_SUBGROUP_BALLOT` before including when needed.

float fwht32_warp(float v, uint lane) {
    float p;
    p = subgroupShuffleXor(v, 1u);  v = ((lane & 1u)  == 0u) ? (v + p) : (p - v);
    p = subgroupShuffleXor(v, 2u);  v = ((lane & 2u)  == 0u) ? (v + p) : (p - v);
    p = subgroupShuffleXor(v, 4u);  v = ((lane & 4u)  == 0u) ? (v + p) : (p - v);
    p = subgroupShuffleXor(v, 8u);  v = ((lane & 8u)  == 0u) ? (v + p) : (p - v);
    p = subgroupShuffleXor(v, 16u); v = ((lane & 16u) == 0u) ? (v + p) : (p - v);
    return v;
}

#ifdef VERSORC_SUBGROUP_SUM
float warp32_sum(float v) {
    if (gl_SubgroupSize == 64u) {
        float h0 = subgroupAdd((gl_SubgroupInvocationID < 32u) ? v : 0.0);
        float h1 = subgroupAdd((gl_SubgroupInvocationID >= 32u) ? v : 0.0);
        return (gl_SubgroupInvocationID < 32u) ? h0 : h1;
    }
    return subgroupAdd(v);
}
#endif

#ifdef VERSORC_SUBGROUP_BALLOT
uint warp32_ballot(bool cond) {
    uvec4 b = subgroupBallot(cond);
    if (gl_SubgroupSize == 64u) {
        return (gl_SubgroupInvocationID < 32u) ? b.x : b.y;
    }
    return b.x;
}
#endif
