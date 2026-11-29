// Pure C++ CPU oracle: no HIP headers, libraries, discovery or GPU calls.
#include "d143_fp8_register_coords.h"
#include <array>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

static void require(bool value, const char * message) {
    if (!value) throw std::runtime_error(message);
}
static float partial(int row, int col, int group) {
    return float((row * 7 + col * 3 + group * 5) % 29 - 14) / 8.0f;
}
static float scale_a(int row, int group) {
    return std::ldexp(1.0f, (row + group * 3) % 7 - 3);
}
static float scale_b(int col, int group) {
    return std::ldexp(1.0f, (col * 2 + group * 5) % 9 - 4);
}
static float oracle(int row, int col, int groups, int mutation = 0) {
    float result = 0;
    for (int g = 0; g < groups; ++g) {
        // Exact binary powers keep rounding from obscuring an index error.
        const int ar = mutation == 1 ? row + 1 : row;
        const int scale_group = mutation == 2 ? groups - 1 : g;
        const float scaled = partial(row, col, g) * scale_a(ar, scale_group);
        result += scaled * scale_b(col, scale_group);
    }
    return result;
}

int main() {
    try {
        std::array<int, 256> fragment_owners{};
        for (unsigned lane = 0; lane < 32; ++lane) {
            for (unsigned e = 0; e < 8; ++e) {
                const auto p = d143_register::storage_coord(lane, e);
                require(p.row < 16 && p.col < 16, "fragment coordinate out of bounds");
                ++fragment_owners[p.row * 16 + p.col];
            }
        }
        for (int count : fragment_owners) require(count == 1, "fragment ownership is not unique");

        constexpr int groups = 40;
        constexpr std::array<std::array<int, 2>, 5> shapes{{
            {{1, 1}}, {{17, 19}}, {{32, 64}}, {{33, 65}}, {{64, 128}}
        }};
        size_t outputs_checked = 0, wrong_row_errors = 0, wrong_group_errors = 0;
        for (auto shape : shapes) {
            const int M = shape[0], N = shape[1];
            std::vector<int> owners(size_t(M) * N);
            std::vector<float> actual(size_t(M) * N);
            // GPU traversal: CTA -> wave -> lane -> fragment -> element.
            for (int m0 = 0; m0 < M; m0 += 32) for (int n0 = 0; n0 < N; n0 += 64) {
                for (unsigned tid = 0; tid < 128; ++tid) {
                    const int wave = tid / 32, wm = (wave / 2) * 16, wn = (wave % 2) * 32;
                    for (int j = 0; j < 2; ++j) for (unsigned e = 0; e < 8; ++e) {
                        const auto p = d143_register::storage_coord(tid % 32, e);
                        const int row = m0 + wm + int(p.row), col = n0 + wn + j * 16 + int(p.col);
                        if (row >= M || col >= N) continue;
                        const size_t index = size_t(col) * M + row;
                        ++owners[index];
                        float value = 0;
                        for (int g = 0; g < groups; ++g) {
                            const float scaled = partial(row, col, g) * scale_a(row, g);
                            value += scaled * scale_b(col, g);
                        }
                        actual[index] = value;
                    }
                }
            }
            // Independent logical row/column traversal and negative controls.
            for (int row = 0; row < M; ++row) for (int col = 0; col < N; ++col) {
                const size_t index = size_t(col) * M + row;
                require(owners[index] == 1, "CTA tails overlap or leave holes");
                const float expected = oracle(row, col, groups);
                require(actual[index] == expected, "grouped scale accumulation mismatch");
                wrong_row_errors += oracle(row, col, groups, 1) != expected;
                wrong_group_errors += oracle(row, col, groups, 2) != expected;
                ++outputs_checked;
            }
        }
        require(wrong_row_errors > 0 && wrong_group_errors > 0, "negative controls failed to detect bad scales");
        std::printf("{\"fragment_coordinates\":256,\"shape_cases\":5,\"scaled_outputs\":%zu,"
                    "\"wrong_row_detected\":%zu,\"wrong_group_detected\":%zu,\"GPU_calls\":0}\n",
                    outputs_checked, wrong_row_errors, wrong_group_errors);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "D143 CPU ERROR: %s\n", e.what()); return 1;
    }
}