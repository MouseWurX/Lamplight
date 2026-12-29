// Lamplight 0554, 0581: 32 weights of an IQ2 or IQ3 block as signed bytes. mul_mat_vec_moe.comp includes this once for each of
// its weight bindings, with data_a and load_group renamed.
#ifndef IQ23_GROUP_ONCE
#define IQ23_GROUP_ONCE
// IQ2_XS and IQ2_S have a scale for each 16 weights, the others one for all 32
#if defined(DATA_A_IQ2_XS) || defined(DATA_A_IQ2_S)
#define N_SCALES 2
#else
#define N_SCALES 1
#endif

// four grid bytes (each 1 to 127), negated where the low four bits of sign are set
int32_t with_signs(const uint grid, const uint sign) {
    const uint neg = ((sign & 0xFu) * 0x00204081u) & 0x01010101u;
    return int32_t((grid ^ (neg * 0xFFu)) + neg);
}
#endif

// the 32 weights of group g (of 8) in block ib, and the scale of each of their N_SCALES parts
void load_group(const uint ib, const uint g, out int32_t q[8], out float s[N_SCALES]) {
    const float d = float(data_a[ib].d);

#if defined(DATA_A_IQ3_XXS)
    const uint signscale = pack32(u16vec2(data_a_packed16[ib].qs[QUANT_K / 8 + 2 * g],
                                          data_a_packed16[ib].qs[QUANT_K / 8 + 2 * g + 1]));
    s[0] = d * 0.25 * float(2 * (signscale >> 28) + 1);
    [[unroll]] for (uint l = 0; l < 4; ++l) {
        const uint idx   = uint(data_a_packed16[ib].qs[4 * g + l]);
        const uint sign7 = bitfieldExtract(signscale, 7 * int(l), 7);
        const uint sign  = sign7 | (uint(bitCount(sign7) & 1) << 7);
        q[2 * l    ] = with_signs(iq3xxs_grid[idx & 0xFFu], sign);
        q[2 * l + 1] = with_signs(iq3xxs_grid[idx >> 8],    sign >> 4);
    }
#elif defined(DATA_A_IQ3_S)
    const uint scale = (uint(data_a[ib].scales[g / 2]) >> (4 * (g & 1))) & 0xFu;
    s[0] = d * float(2 * scale + 1);
    const uint qh = uint(data_a[ib].qh[g]);
    [[unroll]] for (uint l = 0; l < 4; ++l) {
        const uint idx  = uint(data_a_packed16[ib].qs[4 * g + l]);
        const uint sign = uint(data_a[ib].signs[4 * g + l]);
        q[2 * l    ] = with_signs(iq3s_grid[(idx & 0xFFu) | ((qh << (8 - 2 * l)) & 0x100u)], sign);
        q[2 * l + 1] = with_signs(iq3s_grid[(idx >> 8)    | ((qh << (7 - 2 * l)) & 0x100u)], sign >> 4);
    }
#elif defined(DATA_A_IQ2_XXS)
    const uint signscale = pack32(u16vec2(data_a_packed16[ib].qs[4 * g + 2], data_a_packed16[ib].qs[4 * g + 3]));
    const uint idx4      = pack32(u16vec2(data_a_packed16[ib].qs[4 * g    ], data_a_packed16[ib].qs[4 * g + 1]));
    s[0] = d * 0.125 * float(2 * (signscale >> 28) + 1);
    [[unroll]] for (uint l = 0; l < 4; ++l) {
        const uint sign7 = bitfieldExtract(signscale, 7 * int(l), 7);
        const uint sign  = sign7 | (uint(bitCount(sign7) & 1) << 7);
        const uvec2 grid = iq2xxs_grid[(idx4 >> (8 * l)) & 0xFFu];
        q[2 * l    ] = with_signs(grid.x, sign);
        q[2 * l + 1] = with_signs(grid.y, sign >> 4);
    }
#elif defined(DATA_A_IQ2_XS)
    const uint scales = uint(data_a[ib].scales[g]);
    s[0] = d * 0.125 * float(2 * (scales & 0xFu) + 1);
    s[1] = d * 0.125 * float(2 * (scales >> 4)   + 1);
    [[unroll]] for (uint l = 0; l < 4; ++l) {
        const uint qs    = uint(data_a[ib].qs[4 * g + l]);
        const uint sign7 = qs >> 9;
        const uint sign  = sign7 | (uint(bitCount(sign7) & 1) << 7);
        const uvec2 grid = iq2xs_grid[qs & 511u];
        q[2 * l    ] = with_signs(grid.x, sign);
        q[2 * l + 1] = with_signs(grid.y, sign >> 4);
    }
#elif defined(DATA_A_IQ2_S)
    const uint scales = uint(data_a[ib].scales[g]);
    s[0] = d * 0.125 * float(2 * (scales & 0xFu) + 1);
    s[1] = d * 0.125 * float(2 * (scales >> 4)   + 1);
    const uint qh = uint(data_a[ib].qh[g]);
    [[unroll]] for (uint l = 0; l < 4; ++l) {
        const uint sign  = uint(data_a[ib].qs[QUANT_K / 8 + 4 * g + l]);
        const uvec2 grid = iq2s_grid[uint(data_a[ib].qs[4 * g + l]) | ((qh << (8 - 2 * l)) & 0x300u)];
        q[2 * l    ] = with_signs(grid.x, sign);
        q[2 * l + 1] = with_signs(grid.y, sign >> 4);
    }
#else
#error unimplemented
#endif
}
