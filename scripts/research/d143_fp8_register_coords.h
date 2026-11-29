// D143 register-v2: col-major gfx12 accumulator storage coordinates.
// CPU and HIP share this formula; the HIP probe also asserts the SDK layout.
#pragma once
#if defined(__HIPCC__)
#define D143_COORD_HD __host__ __device__
#else
#define D143_COORD_HD
#endif
namespace d143_register {
struct Coord { unsigned row, col; };
D143_COORD_HD constexpr Coord storage_coord(unsigned lane, unsigned element) {
    return {((lane / 16) % 2) * 8 + element, lane % 16};
}
}
#undef D143_COORD_HD
