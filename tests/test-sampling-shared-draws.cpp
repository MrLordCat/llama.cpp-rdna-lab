// R225: llama_sampler_init_dist_pos draws from the same distribution as llama_sampler_init_dist, and two chains with the same seed and position
// pick the same token when their logits are about the same. Only functions of the public API, so that it builds with shared libraries on Windows.

#include "llama.h"

#ifdef NDEBUG
#undef NDEBUG
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

static std::vector<llama_token_data> candidates(const std::vector<float> & logits) {
    std::vector<llama_token_data> res;
    for (size_t i = 0; i < logits.size(); ++i) {
        res.push_back({ (llama_token) i, logits[i], 0.0f });
    }
    return res;
}

static llama_token pick(llama_sampler * smpl, std::vector<llama_token_data> cand) {
    llama_token_data_array cur_p = { cand.data(), cand.size(), -1, false };
    llama_sampler_apply(smpl, &cur_p);
    GGML_ASSERT(cur_p.selected >= 0 && cur_p.selected < (int64_t) cur_p.size);
    return cur_p.data[cur_p.selected].id;
}

// chi-square of n picks against softmax(logits), divided by the degrees of freedom: about 1 for a right sampler
static double chi2(llama_sampler * smpl, const std::vector<float> & logits, int n) {
    std::vector<double> p(logits.size());
    double sum = 0.0;
    for (size_t i = 0; i < p.size(); ++i) {
        sum += p[i] = std::exp((double) logits[i]);
    }
    std::vector<int> count(logits.size(), 0);
    const auto cand = candidates(logits);
    for (int i = 0; i < n; ++i) {
        const llama_token id = pick(smpl, cand);
        llama_sampler_accept(smpl, id);
        count[id]++;
    }
    double res = 0.0;
    for (size_t i = 0; i < p.size(); ++i) {
        const double want = n*p[i]/sum;
        res += (count[i] - want)*(count[i] - want)/want;
    }
    return res/(p.size() - 1);
}

int main() {
    const std::vector<std::vector<float>> rows = {
        { 0.0f, 0.0f },
        { 3.0f, 0.0f, -1.0f },
        { 1.0f, 2.0f, 0.5f, -1.0f, 1.7f, 0.0f, -2.0f, 1.9f },
        std::vector<float>(20, 0.7f),
    };

    // the distribution, along the positions of one text
    const int n = 200000;
    for (size_t r = 0; r < rows.size(); ++r) {
        for (uint32_t seed : { 1u, 42u, 12345u }) {
            llama_sampler * a = llama_sampler_init_dist(seed);
            llama_sampler * b = llama_sampler_init_dist_pos(seed);
            const double ca = chi2(a, rows[r], n);
            const double cb = chi2(b, rows[r], n);
            // 1 degree of freedom: 15 is about 1e-4. More degrees are narrower
            const double limit = 1.0 + 14.0/std::sqrt((double) (rows[r].size() - 1));
            printf("row %zu seed %5u: chi2/df dist %.2f, dist-pos %.2f, limit %.1f\n", r, seed, ca, cb, limit);
            GGML_ASSERT(cb < limit);
            llama_sampler_free(a);
            llama_sampler_free(b);
        }
    }

    // the distribution over seeds at one position, which is what the first token of many requests sees
    {
        const auto & logits = rows[2];
        const auto   cand   = candidates(logits);
        std::vector<int> count(logits.size(), 0);
        for (int seed = 0; seed < n; ++seed) {
            llama_sampler * s = llama_sampler_init_dist_pos((uint32_t) seed);
            count[pick(s, cand)]++;
            llama_sampler_free(s);
        }
        double sum = 0.0;
        for (float l : logits) {
            sum += std::exp((double) l);
        }
        double c = 0.0;
        for (size_t i = 0; i < logits.size(); ++i) {
            const double want = n*std::exp((double) logits[i])/sum;
            c += (count[i] - want)*(count[i] - want)/want;
        }
        c /= logits.size() - 1;
        printf("over seeds: chi2/df %.2f\n", c);
        GGML_ASSERT(c < 1.0 + 14.0/std::sqrt((double) (logits.size() - 1)));
    }

    // neighbouring positions are independent: pairs of picks follow the product of the probabilities
    {
        llama_sampler * s = llama_sampler_init_dist_pos(7);
        const auto cand = candidates({ 0.0f, 0.0f, 0.0f });
        std::vector<int> count(9, 0);
        llama_token last = 0;
        for (int i = 0; i < n; ++i) {
            const llama_token id = pick(s, cand);
            llama_sampler_accept(s, id);
            if (i > 0) {
                count[3*last + id]++;
            }
            last = id;
        }
        double c = 0.0;
        for (int v : count) {
            const double want = (n - 1)/9.0;
            c += (v - want)*(v - want)/want;
        }
        printf("pairs: chi2/df %.2f\n", c/8);
        GGML_ASSERT(c/8 < 5.0);
        llama_sampler_free(s);
    }

    // a copy with noisy logits, in another order, agrees nearly always; a clone repeats; reset starts again
    {
        std::mt19937 rng(3);
        std::normal_distribution<float> noise(0.0f, 0.01f);
        std::normal_distribution<float> row(0.0f, 2.0f);
        llama_sampler * check = llama_sampler_init_dist_pos(99);
        llama_sampler * draft = llama_sampler_clone(check);
        std::vector<llama_token> first;
        int same = 0;
        const int n_pos = 20000;
        std::vector<std::vector<llama_token_data>> texts;
        for (int i = 0; i < n_pos; ++i) {
            std::vector<float> logits(20);
            for (auto & l : logits) {
                l = row(rng);
            }
            auto a = candidates(logits);
            auto b = a;
            for (auto & t : b) {
                t.logit += noise(rng);
            }
            std::shuffle(b.begin(), b.end(), rng);
            const llama_token id = pick(check, a);
            GGML_ASSERT(id == pick(check, a)); // without accept the numbers stay
            same += id == pick(draft, b);
            llama_sampler_accept(check, id);
            llama_sampler_accept(draft, id);
            if (i < 100) {
                first.push_back(id);
                texts.push_back(a);
            }
        }
        printf("same token with noise of 0.01 in the logits: %.2f%%\n", 100.0*same/n_pos);
        GGML_ASSERT(same > 0.98*n_pos);
        llama_sampler_reset(check);
        for (size_t i = 0; i < first.size(); ++i) {
            GGML_ASSERT(pick(check, texts[i]) == first[i]);
            llama_sampler_accept(check, first[i]);
        }
        llama_sampler_free(check);
        llama_sampler_free(draft);
    }

    // a token that the filters ruled out is never taken
    {
        llama_sampler * s = llama_sampler_init_dist_pos(5);
        const auto cand = candidates({ -INFINITY, 0.0f, -INFINITY, 1.0f });
        for (int i = 0; i < 1000; ++i) {
            const llama_token id = pick(s, cand);
            GGML_ASSERT(id == 1 || id == 3);
            llama_sampler_accept(s, id);
        }
        llama_sampler_free(s);
    }

    printf("OK\n");
    return 0;
}
