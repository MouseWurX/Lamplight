// Lamplight 0139: shared push constants and index maps of the NariQ trellis side transforms (nariq/FORMAT.md).
// A side of n entries is cut in `shards` slices of `len`; a slice is `m` runs of `run`. The output side's slices may
// fuse up to 8 parts: slice r is shard r of every part, side by side (libtrellis's Parts).

layout(push_constant) uniform parameter {
    uint n;        // side length: the row stride of a token in the scratch
    uint len;      // slice length
    uint run;      // run length
    uint m;        // runs per slice (1, 12, 20 or 68)
    uint shards;
    uint nparts;   // 0: one part
    uint parts[8]; // part sizes
    uint mode;     // see each shader
    uint first;    // first token of this chunk (x and dst rows)
    uint x_offset; // x: floats, strides in floats, ne1 / ne2 for the row of token c
    uint x_nb1;
    uint x_nb2;
    uint x_nb3;
    uint x_ne1;
    uint x_ne2;
    uint v_offset; // pre or post
    uint g_offset; // pin or pout
    uint d_offset; // the op's dst
    float scale;
    uint res0;     // quadratic residues mod m - 1, bits 0..95 (cross)
    uint res1;
    uint res2;
    uint e_used;   // Lamplight 0139, coded experts (mode bit 3): slots per token; G holds the ids at g_offset,
    uint e_nb1;    // e_nb1 ints per token, and row c's pre / post is expert ids[c]'s, n floats each (no gathers)
} p;

// the first index of row c's expert's pre / post in V (mode bit 3), else v_offset
#define TRELLIS_V(c) (p.v_offset + ((p.mode & 8u) != 0u ? uint(data_g[p.g_offset + ((c) / p.e_used) * p.e_nb1 + (c) % p.e_used]) * p.n : 0u))
#define TRELLIS_G(c) ((p.mode & 8u) != 0u ? 0xFFFFFFFFu : p.g_offset)

// the stored index of slice r's local entry l
uint trellis_stored(uint l, uint r) {
    if (p.nparts == 0u) {
        return r * p.len + l;
    }
    uint start = 0u;
    for (uint i = 0u; i < p.nparts; ++i) {
        const uint shard = p.parts[i] / p.shards;
        if (l < shard || i + 1u == p.nparts) {
            return start + r * shard + l;
        }
        l -= shard;
        start += p.parts[i];
    }
    return start;
}

// the first index of token c's row of x
uint trellis_x_row(uint c) {
    return p.x_offset + (c % p.x_ne1) * p.x_nb1 + (c / p.x_ne1 % p.x_ne2) * p.x_nb2 + (c / (p.x_ne1 * p.x_ne2)) * p.x_nb3;
}
