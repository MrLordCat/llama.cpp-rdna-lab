#ifdef MUL_MAT_ID
shared u16vec2 row_ids[BN];
uint _ne1;

// D147 (upstream #26686 + #29998): count_experts.comp has already collected the token ids that
// route to this expert into a compact, tile-aligned run of data_row_map, so a workgroup only
// unpacks its own BN-wide slice. Ids that repeat within a token's row are expanded by the
// prepass into separate tiles, so no workgroup has to loop over the id tensor any more.
void load_row_ids(uint row_begin) {
    for (uint i = gl_LocalInvocationIndex; i < _ne1; i += BLOCK_SIZE) {
        const uint packed_row_id = data_row_map[p.row_ids_offset + row_begin + i];
        row_ids[i] = u16vec2(packed_row_id & 0xffffu, packed_row_id >> 16);
    }
    barrier();
}
#endif // MUL_MAT_ID
