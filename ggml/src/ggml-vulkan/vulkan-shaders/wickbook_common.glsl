// Lamplight 0304: WickBook helpers shared by the wickbook_* shaders (meta table, index bits, entry bytes)

struct wb_tile { uint dim; uint bits; uint boff; uint ioff; float scale; };

wb_tile wb_read_tile(uint meta_off, uint tile) {
    const uint b = meta_off + 4u * tile;
    const int m0 = data_meta[b];
    wb_tile t;
    t.dim = uint(m0) & 0xffu;
    t.bits = (uint(m0) >> 8) & 0xffu;
    t.boff = uint(data_meta[b + 1u]);
    t.ioff = uint(data_meta[b + 2u]);
    t.scale = intBitsToFloat(data_meta[b + 3u]);
    return t;
}

uint wb_shr64(uint lo, uint hi, uint sh) {  // (hi:lo) >> sh, sh < 32
    return sh == 0u ? lo : (lo >> sh) | (hi << (32u - sh));
}

// up to 24 bits of a row's index stream from bit pos (word w0 = the row's first word); reads only the words the field
// touches, never past the last byte
uint wb_field(uint w0, uint pos, uint nb) {
    const uint w = w0 + (pos >> 5), sh = pos & 31u;
    const uint lo = data_idx[w];
    const uint hi = sh + nb > 32u ? data_idx[w + 1u] : 0u;
    return wb_shr64(lo, hi, sh) & ((1u << nb) - 1u);
}

// a group of 8 indices (`bits` bytes from byte a) as q0 | q1 << 32 | q2 << 64; reads only the words it touches
void wb_group(uint a, uint bits, out uint q0, out uint q1, out uint q2) {
    const uint w = a >> 2, s = (a & 3u) * 8u;
    const uint nw = ((a & 3u) + bits + 3u) >> 2;
    const uint w0 = data_idx[w];
    const uint w1 = nw > 1u ? data_idx[w + 1u] : 0u;
    const uint w2 = nw > 2u ? data_idx[w + 2u] : 0u;
    const uint w3 = nw > 3u ? data_idx[w + 3u] : 0u;
    q0 = wb_shr64(w0, w1, s);
    q1 = wb_shr64(w1, w2, s);
    q2 = wb_shr64(w2, w3, s);
}

uint wb_index(uint q0, uint q1, uint q2, uint i, uint bits) {
    const uint pos = i * bits, wi = pos >> 5, sh = pos & 31u;
    const uint lo = wi == 0u ? q0 : wi == 1u ? q1 : q2;
    const uint hi = wi == 0u ? q1 : q2;
    return wb_shr64(lo, hi, sh) & ((1u << bits) - 1u);
}

// byte k of a book word kept xor 0x80808080, as a float: into the low bits of 2^23, minus 2^23 + 128 (exact; as CUDA's wb_f)
float wb_f(uint ewx, uint k) {
    return uintBitsToFloat(0x4B000000u | ((ewx >> (8u * k)) & 0xffu)) - 8388736.0;
}
