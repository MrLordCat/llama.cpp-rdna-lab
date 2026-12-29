#pragma once

#include <cstdint>

struct score_row {
    float max_logit;
    int32_t imax;       // First index of the maximum.
    double sum_exp;     // Sum of exp(logit - max_logit).
    double kld_a;       // Sum of p_base * (log(p_base) - logit), where log(p_base) > -16.
    double kld_b;       // Sum of those p_base values.
    int32_t imax_base;  // First index of the maximum base log-probability, or -1 without a base.
};

// For an empty row, both indices are -1 and the other fields are zero.
void score_row_nll(const float * logits, int n_vocab, score_row & out);

// q holds two float headers (scale and minimum log-probability), then n_vocab uint16_t values.
void score_row_quantize(const float * logits, int n_vocab, uint16_t * q, score_row & out);

// KLD = kld_a + kld_b * (max_logit + log(sum_exp)).
void score_row_kld(const float * logits, const uint16_t * base, int n_vocab, score_row & out);

// Returns "avx2" or "scalar" for the current machine.
const char * score_rows_isa();
