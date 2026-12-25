#include "models.h"

#include "llama-impl.h"
#include "llama-memory-recurrent.h"

#include <cstdlib>
#include <cstring>

static bool llama_env_flag_enabled(const char * name) {
    const char * value = getenv(name);
    if (value == nullptr || value[0] == '\0') {
        return false;
    }

    return strcmp(value, "0") != 0;
}

static int llama_env_i32(const char * name, int fallback, int min_value, int max_value) {
    const char * value = getenv(name);
    if (value == nullptr || value[0] == '\0') {
        return fallback;
    }

    const int parsed = atoi(value);
    if (parsed <= 0) {
        return fallback;
    }

    if (parsed < min_value) {
        return min_value;
    }
    if (parsed > max_value) {
        return max_value;
    }

    return parsed;
}

struct llama_delta_chunk_choice {
    int      chunk_size;
    int      pad;
    int      tail;
    int      n_chunks;
    uint64_t score;
};

static llama_delta_chunk_choice llama_delta_net_pick_non_kda_chunk(int64_t n_tokens, int min_tail) {
    const int candidates[] = {64, 96, 128};

    llama_delta_chunk_choice best = {64, 0, 0, 1, (uint64_t) -1};
    for (int cs : candidates) {
        const int tail = (int) (n_tokens % cs);
        const int pad = (cs - tail) % cs;
        const int n_chunks = (int) ((n_tokens + pad) / cs);

        uint64_t score = 0;
        // Prefer low padding first, then fewer chunk transitions.
        score += (uint64_t) pad * 8192;
        score += (uint64_t) (n_chunks > 0 ? (n_chunks - 1) : 0) * 192;

        // Heavily penalize tiny tails that frequently correlate with slower prefill shapes.
        if (tail != 0 && tail < min_tail) {
            score += 1000000 + (uint64_t) (min_tail - tail) * 4096;
        }

        if (score < best.score) {
            best = {cs, pad, tail, n_chunks, score};
        }
    }

    return best;
}

// utility to get one slice from the third dimension
// input dim:  [x, y, c, b]
// output dim: [x, y, 1, b]
static ggml_tensor * get_slice_2d(ggml_context * ctx0, ggml_tensor * t, int64_t c) {
    return ggml_view_4d(ctx0, t, t->ne[0], t->ne[1], 1, t->ne[3],
        t->nb[1], t->nb[2], t->nb[3], t->nb[2] * c);
}

llm_build_delta_net_base::llm_build_delta_net_base(const llm_graph_params & params) : llm_graph_context(params) {}

std::pair<ggml_tensor *, ggml_tensor *> llm_build_delta_net_base::build_delta_net_chunking(
        ggml_tensor * q,
        ggml_tensor * k,
        ggml_tensor * v,
        ggml_tensor * g,
        ggml_tensor * b,
        ggml_tensor * s,
        int           il) {
    const int64_t S_k      = q->ne[0];
    const int64_t H_k      = q->ne[1];
    const int64_t n_tokens = q->ne[2];
    const int64_t n_seqs   = q->ne[3];

    const int64_t S_v = v->ne[0];
    const int64_t H_v = v->ne[1];
    const bool kda = (g->ne[0] == S_k && g->ne[1] == H_k);

    GGML_ASSERT(S_k == S_v);
    GGML_ASSERT(H_v % H_k == 0);

    GGML_ASSERT(q->ne[0] == S_k && q->ne[1] == H_k && q->ne[2] == n_tokens && q->ne[3] == n_seqs);
    GGML_ASSERT(k->ne[0] == S_k && k->ne[1] == H_k && k->ne[2] == n_tokens && k->ne[3] == n_seqs);
    GGML_ASSERT(v->ne[0] == S_v && v->ne[1] == H_v && v->ne[2] == n_tokens && v->ne[3] == n_seqs);

    GGML_ASSERT(g->ne[0] == 1   || g->ne[0] == S_v);
    GGML_ASSERT(                   g->ne[1] == H_v && g->ne[2] == n_tokens && g->ne[3] == n_seqs);
    GGML_ASSERT(b->ne[0] == 1   && b->ne[1] == H_v && b->ne[2] == n_tokens && b->ne[3] == n_seqs);
    GGML_ASSERT(s->ne[0] == S_v && s->ne[1] == S_v && s->ne[2] == H_v      && s->ne[3] == n_seqs);

    const float scale = 1.0f / sqrtf(S_k);

    q = ggml_scale(ctx0, q, scale);

    cb(q, "q_in", il);
    cb(k, "k_in", il);
    cb(v, "v_in", il);
    cb(b, "b_in", il);
    cb(g, "g_in", il);

    q = ggml_permute(ctx0, q, 0, 2, 1, 3); // [S_k, n_tokens, H_k, n_seqs]
    k = ggml_permute(ctx0, k, 0, 2, 1, 3); // [S_k, n_tokens, H_k, n_seqs]
    v = ggml_permute(ctx0, v, 0, 2, 1, 3); // [S_v, n_tokens, H_v, n_seqs]
    g = ggml_permute(ctx0, g, 0, 2, 1, 3); // [g_0, n_tokens, H_v, n_seqs]
    b = ggml_permute(ctx0, b, 0, 2, 1, 3); // [  1, n_tokens, H_v, n_seqs]

    int CS = kda ? 16 : 64; // chunk size
    const char * chunk_policy = getenv("LLAMA_DELTA_NET_CHUNK_POLICY");
    const bool use_adaptive_non_kda = !kda && chunk_policy != nullptr && strcmp(chunk_policy, "adaptive") == 0;

    int model_tail = (int) (n_tokens % CS);
    const int min_tail = llama_env_i32("LLAMA_DELTA_NET_CHUNK_MIN_TAIL", 32, 1, 127);
    uint64_t adaptive_score = 0;
    const char * chunk_source = kda ? "kda-default" : "default";

    // Explicit override has highest priority.
    if (!kda) {
        const char * chunk_override = getenv("LLAMA_DELTA_NET_CHUNK_SIZE");
        if (chunk_override != nullptr) {
            const int cs_override = atoi(chunk_override);
            if (cs_override > 0 && cs_override % 16 == 0) {
                CS = cs_override;
                chunk_source = "override";
            }
        }

        if (strcmp(chunk_source, "default") == 0 && use_adaptive_non_kda) {
            const llama_delta_chunk_choice choice = llama_delta_net_pick_non_kda_chunk(n_tokens, min_tail);
            CS = choice.chunk_size;
            model_tail = choice.tail;
            adaptive_score = choice.score;
            chunk_source = "adaptive";
        }
    }

    const int pad = (CS - (int) (n_tokens % CS)) % CS;
    const int n_chunks = (int) ((n_tokens + pad) / CS);
    model_tail = (int) (n_tokens % CS);

    if (llama_env_flag_enabled("LLAMA_TRACE_DELTA_NET_CONTRACT")) {
        LLAMA_LOG_INFO(
                "%s: contract kda=%d source=%s policy=%s cs=%d n_tokens=%lld pad=%d tail=%d n_chunks=%d min_tail=%d score=%llu\n",
                __func__,
                (int) kda,
                chunk_source,
                chunk_policy != nullptr ? chunk_policy : "default",
                CS,
                (long long) n_tokens,
                pad,
                model_tail,
                n_chunks,
                min_tail,
                (unsigned long long) adaptive_score);
    }

    q = ggml_pad(ctx0, q, 0, pad, 0, 0);
    k = ggml_pad(ctx0, k, 0, pad, 0, 0);
    v = ggml_pad(ctx0, v, 0, pad, 0, 0);
    g = ggml_pad(ctx0, g, 0, pad, 0, 0);
    b = ggml_pad(ctx0, b, 0, pad, 0, 0);

    ggml_tensor * v_b = ggml_mul(ctx0, v, b);
    ggml_tensor * k_b = ggml_mul(ctx0, k, b);

    cb(v_b, "v_b", il);
    cb(k_b, "k_b", il);

    q   = ggml_reshape_4d(ctx0, q,   S_k, CS, n_chunks, H_k * n_seqs);
    k   = ggml_reshape_4d(ctx0, k,   S_k, CS, n_chunks, H_k * n_seqs);
    k_b = ggml_reshape_4d(ctx0, k_b, S_k, CS, n_chunks, H_v * n_seqs);
    v   = ggml_reshape_4d(ctx0, v,   S_v, CS, n_chunks, H_v * n_seqs);
    v_b = ggml_reshape_4d(ctx0, v_b, S_v, CS, n_chunks, H_v * n_seqs);

    g = ggml_reshape_4d(ctx0, g, g->ne[0], CS, n_chunks, H_v * n_seqs);
    b = ggml_reshape_4d(ctx0, b, 1,        CS, n_chunks, H_v * n_seqs);

    // [CS, g_0, n_chunks, H_v * n_seqs]
    // TODO: extend ggml_cumsum with axis parameter to avoid transpose
    ggml_tensor * g_cs = ggml_cumsum(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, g)));
    cb(g_cs, "g_cs", il);

    ggml_tensor * kb = nullptr;
    ggml_tensor * kq = nullptr;
    if (kda) {
        const int64_t CHB = n_chunks * H_k * n_seqs;

        ggml_tensor * g_cs_i = ggml_reshape_4d(ctx0, g_cs, CS, 1, S_k, CHB);  // [chunk_size, 1, S_k, CHB]
        ggml_tensor * g_cs_j = ggml_reshape_4d(ctx0, g_cs, 1, CS, S_k, CHB);  // [1, chunk_size, S_k, CHB]

        g_cs_j = ggml_repeat_4d(ctx0, g_cs_j, CS, CS, S_k, CHB);  // [1, chunk_size, S_k, CHB] -> [chunk_size, chunk_size, S_k, CHB]

        // decay_mask [chunk_size,chunk_size,S_k,CHB]
        ggml_tensor * decay_mask;
        decay_mask = ggml_sub(ctx0, g_cs_j, g_cs_i);
        decay_mask = ggml_tri(ctx0, decay_mask, GGML_TRI_TYPE_LOWER_DIAG);
        decay_mask = ggml_exp(ctx0, decay_mask);
        cb(decay_mask, "decay_mask", il);

        // decay_mask [S_k,BT_j,BT_i,CHB] *Note* second and third chunk_sizes are switched
        decay_mask = ggml_cont_4d(ctx0, ggml_permute(ctx0, decay_mask, 2, 1, 0, 3), S_k, CS, CS, CHB);

        ggml_tensor * k_b_i = ggml_reshape_4d(ctx0, k_b, S_k, CS,  1, CHB);
        ggml_tensor * k_j   = ggml_reshape_4d(ctx0, k,   S_k,  1, CS, CHB);
        ggml_tensor * q_i   = ggml_reshape_4d(ctx0, q,   S_k, CS,  1, CHB);

        ggml_tensor * decay_k_b_i = ggml_mul(ctx0, decay_mask, k_b_i);
        ggml_tensor * decay_q_i   = ggml_mul(ctx0, decay_mask, q_i);

        // decay_k_b_i [S,BT,BT,CHB] @ k_j [S,1,BT,CHB] = Akk [BT,1,BT,CHB]
        kb = ggml_mul_mat(ctx0, decay_k_b_i, k_j);
        kq = ggml_mul_mat(ctx0, decay_q_i,   k_j);

        kb = ggml_cont(ctx0, ggml_transpose(ctx0, ggml_reshape_4d(ctx0, kb, CS, CS, n_chunks, H_v * n_seqs)));
        kq = ggml_cont(ctx0, ggml_transpose(ctx0, ggml_reshape_4d(ctx0, kq, CS, CS, n_chunks, H_v * n_seqs)));
    } else {
        ggml_tensor * g_cs_i = g_cs;
        ggml_tensor * g_cs_j = ggml_reshape_4d(ctx0, g_cs, 1, CS, n_chunks, H_v * n_seqs);

        g_cs_j = ggml_repeat_4d(ctx0, g_cs_j, CS, CS, n_chunks, H_v * n_seqs);

        // [CS, CS, n_chunks, H_v * n_seqs]
        ggml_tensor * decay_mask;
        decay_mask = ggml_sub(ctx0, g_cs_j, g_cs_i);
        decay_mask = ggml_tri(ctx0, decay_mask, GGML_TRI_TYPE_LOWER_DIAG);
        decay_mask = ggml_exp(ctx0, decay_mask);
        cb(decay_mask, "decay_mask", il);

        // [CS, CS, n_chunks, H_k * n_seqs]
        kb = ggml_mul_mat(ctx0, k,  k_b);
        kb = ggml_mul    (ctx0, kb, decay_mask);

        // [CS, CS, n_chunks, H_k * n_seqs]
        kq = ggml_mul_mat(ctx0, k, q);
        kq = ggml_mul(ctx0, kq, decay_mask);
    }

    kq = ggml_tri(ctx0, kq, GGML_TRI_TYPE_LOWER_DIAG);
    cb(kq, "kq", il);

    // [CS, CS, n_chunks, H_k * n_seqs]
    ggml_tensor * attn;
    attn = ggml_tri(ctx0, kb, GGML_TRI_TYPE_LOWER);
    cb(attn, "attn", il);

    ggml_tensor * identity;
    identity = ggml_view_1d(ctx0, attn, CS, 0);
    identity = ggml_fill   (ctx0, identity, 1.0f);
    identity = ggml_diag   (ctx0, identity);

    ggml_tensor * lhs = ggml_add(ctx0, attn, identity);
    cb(lhs, "dnet_add_ch_lhs", il);

    attn = ggml_neg(ctx0, attn);
    cb(attn, "attn_pre_solve", il);

    ggml_tensor * lin_solve = ggml_solve_tri(ctx0, lhs, attn, true, true, false);
    attn = ggml_add(ctx0, lin_solve, identity);
    cb(attn, "dnet_add_ch_attn_solved", il); // [CS, CS, n_chunks, H_k * n_seqs]

    // [S_v, CS, n_chunks, H_v * n_seqs]
    v = ggml_mul_mat(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, v_b)), attn);

    // [CS, 1, n_chunks, H_v * n_seqs] KDA: [CS, S_k, n_chunks, H_v * n_seqs]
    ggml_tensor * g_exp = ggml_exp(ctx0, g_cs);

    k_b = ggml_cont(ctx0, ggml_transpose(ctx0, k_b));

    // [CS, S_k, n_chunks, H_k * n_seqs]
    ggml_tensor * kbg = ggml_mul(ctx0, k_b, g_exp);
    cb(kbg, "k_beta_g_exp", il);

    // [S_k, CS, n_chunks, H_k * n_seqs]
    ggml_tensor * k_cd = ggml_mul_mat(ctx0, kbg, attn);
    cb(k_cd, "k_cumdecay", il);

    // [1, CS, n_chunks, H_k * n_seqs] KDA: [S_k, CS, n_chunks, H_k * n_seqs]
    ggml_tensor * g_exp_t = ggml_cont(ctx0, ggml_transpose(ctx0, g_exp));
    ggml_tensor * q_g_exp = ggml_mul(ctx0, q, g_exp_t);

    // vectorized calculation of key_gdiff
    // improved from the chunked version:
    //   g_last = torch.clamp(g_cum[:, :, -1], max=50.0).exp().unsqueeze(-1).unsqueeze(-1)
    //   g_diff = torch.clamp(g_cum[:, :, -1:] - g_cum, max=50.0).exp()
    //   key_gdiff = key * g_diff.unsqueeze(-1)
    //   kgdmulvnew = (key_gdiff).transpose(-1, -2) @ v_new
    //   last_recurrent_state = last_recurrent_state * g_last + kgdmulvnew

    // get last element in g_cumsum along CS dimension (ne0)
    // example: [[x, y, z, ..., last], ...] -> [[last], ...]
    // [1, 1, n_chunks, H_v * n_seqs] KDA: [1, S_k, n_chunks, H_v * n_seqs]
    ggml_tensor * g_last = ggml_view_4d(ctx0, g_cs, 1, g_cs->ne[1], g_cs->ne[2], g_cs->ne[3],
            g_cs->nb[1],
            g_cs->nb[2],
            g_cs->nb[3],
            ggml_row_size(g_cs->type, g_cs->ne[0] - 1));
    cb(g_last, "g_last", il);

    // TODO: remove this cont when every supported GPU backend handles non-contiguous unary ops
    g_last = ggml_cont(ctx0, g_last);

    // [1, 1, n_chunks, H_v * n_seqs] KDA: [S_k, 1, n_chunks, H_v * n_seqs]
    ggml_tensor * g_last_exp_t = ggml_transpose(ctx0, ggml_exp(ctx0, g_last));
    cb(g_last_exp_t, "g_last_exp_t", il);

    // [CS, 1, n_chunks, H_v * n_seqs] KDA: [CS, S_k, n_chunks, H_v * n_seqs]
    ggml_tensor * g_diff = ggml_neg(ctx0, ggml_sub(ctx0, g_cs, g_last));
    cb(g_diff, "g_diff", il);

    ggml_tensor * g_diff_exp_t = ggml_cont(ctx0, ggml_transpose(ctx0, ggml_exp(ctx0, g_diff)));

    // [S_k, CS, n_chunks, H_v * n_seqs]
    ggml_tensor * kg = ggml_mul(ctx0, k, g_diff_exp_t);
    cb(kg, "key_gdiff", il);

    // [CS, S_k, n_chunks, H_v * n_seqs]
    ggml_tensor * kg_t = ggml_cont(ctx0, ggml_transpose(ctx0, kg));
    cb(kg_t, "key_gdiff_t", il);

    s = ggml_reshape_4d(ctx0, s, S_v, S_v, 1, H_v * n_seqs);
    cb(s, "dnet_add_ch_state", il);

    // [CS, S_v, n_chunks, H_v * n_seqs]
    ggml_tensor * v_t = ggml_cont(ctx0, ggml_transpose(ctx0, v));

    for (int64_t chunk = 0; chunk < n_chunks; chunk++) {
        ggml_tensor * ch_k_cd    = get_slice_2d(ctx0, k_cd,    chunk); // [S_k,  CS, 1, H_k * n_seqs]
        ggml_tensor * ch_v_t     = get_slice_2d(ctx0, v_t,     chunk); // [ CS, S_v, 1, H_v * n_seqs]
        ggml_tensor * ch_kq      = get_slice_2d(ctx0, kq,      chunk); // [ CS,  CS, 1, H_k * n_seqs]
        ggml_tensor * ch_q_g_exp = get_slice_2d(ctx0, q_g_exp, chunk); // [S_k,  CS, 1, H_k * n_seqs]
        ggml_tensor * ch_kg_t    = get_slice_2d(ctx0, kg_t,    chunk); // [ CS, S_k, 1, H_v * n_seqs]

        // [CS, S_v, 1, H_v * n_seqs]
        ggml_tensor * v_t_p = ggml_mul_mat(ctx0, ch_k_cd, s);
        cb(v_t_p, "v_prime", il);

        // [CS, S_v, 1, H_v * n_seqs]
        ggml_tensor * v_t_new = ggml_sub(ctx0, ch_v_t, v_t_p);
        cb(v_t_new, "v_t_new", il);

        // [S_v, CS, 1, H_v * n_seqs]
        ggml_tensor * v_attn = ggml_mul_mat(ctx0, v_t_new, ch_kq);
        cb(v_attn, "v_attn", il);

        // [S_v, CS, 1, H_v * n_seqs]
        ggml_tensor * attn_inter = ggml_mul_mat(ctx0, s, ch_q_g_exp);
        cb(attn_inter, "attn_inter", il);

        // [S_v, CS, 1, H_v * n_seqs]
        ggml_tensor * o_ch = ggml_add(ctx0, attn_inter, v_attn);
        cb(o_ch, "dnet_add_ch_attn_out", il);

        v = ggml_set_inplace(ctx0, v, o_ch, v->nb[1], v->nb[2], v->nb[3], chunk * v->nb[2]);

        // kgdmulvnew = (key_gdiff).transpose(-1, -2) @ v_new
        // TODO: head broadcast might not work here - probably will need a transpose
        ggml_tensor * kgv = ggml_mul_mat(ctx0, ch_kg_t, v_t_new); // [S_k, S_v, 1, H_k * n_seqs]

        // last_recurrent_state = last_recurrent_state * g_last + kgdmulvnew
        ggml_tensor * ch_g_last_exp_t = get_slice_2d(ctx0, g_last_exp_t, chunk);

        s = ggml_mul(ctx0, s, ch_g_last_exp_t);
        s = ggml_add(ctx0, s, kgv);
        cb(s, "dnet_add_ch_state", il);
    }

    // truncate padded tokens
    ggml_tensor * o = ggml_view_4d(ctx0, v,
            S_v, n_tokens, H_v, n_seqs,
            ggml_row_size(v->type, S_v),
            ggml_row_size(v->type, S_v * CS * n_chunks),
            ggml_row_size(v->type, S_v * CS * n_chunks * H_v), 0);
    o = ggml_permute  (ctx0, o, 0, 2, 1, 3); // [S_v, H_v, n_tokens, n_seqs]
    s = ggml_reshape_4d(ctx0, s, S_v, S_v, H_v, n_seqs);
    cb(s, "output_state", il);

    return {o, s};
}

std::pair<ggml_tensor *, ggml_tensor *> llm_build_delta_net_base::build_delta_net_autoregressive(
        ggml_tensor * q,
        ggml_tensor * k,
        ggml_tensor * v,
        ggml_tensor * g,
        ggml_tensor * b, // beta
        ggml_tensor * s, // state
        int           il) {
    const int64_t S_k      = q->ne[0];
    const int64_t H_k      = q->ne[1];
    const int64_t n_tokens = q->ne[2];
    const int64_t n_seqs   = q->ne[3];

    const int64_t S_v = v->ne[0];
    const int64_t H_v = v->ne[1];

    GGML_ASSERT(n_tokens == 1);

    GGML_ASSERT(S_k == S_v);
    GGML_ASSERT(H_v % H_k == 0);

    GGML_ASSERT(q->ne[0] == S_k && q->ne[1] == H_k && q->ne[2] == n_tokens && q->ne[3] == n_seqs);
    GGML_ASSERT(k->ne[0] == S_k && k->ne[1] == H_k && k->ne[2] == n_tokens && k->ne[3] == n_seqs);
    GGML_ASSERT(v->ne[0] == S_v && v->ne[1] == H_v && v->ne[2] == n_tokens && v->ne[3] == n_seqs);

    GGML_ASSERT(g->ne[0] == 1   || g->ne[0] == S_v);
    GGML_ASSERT(                   g->ne[1] == H_v && g->ne[2] == n_tokens && g->ne[3] == n_seqs);
    GGML_ASSERT(b->ne[0] == 1   && b->ne[1] == H_v && b->ne[2] == n_tokens && b->ne[3] == n_seqs);
    GGML_ASSERT(s->ne[0] == S_v && s->ne[1] == S_v && s->ne[2] == H_v      && s->ne[3] == n_seqs);

    const float scale = 1.0f / sqrtf(S_k);

    q = ggml_scale(ctx0, q, scale);

    q = ggml_permute(ctx0, q, 0, 2, 1, 3); // [S_k, n_tokens, H_k, n_seqs]
    k = ggml_permute(ctx0, k, 0, 2, 1, 3); // [S_k, n_tokens, H_k, n_seqs]
    v = ggml_permute(ctx0, v, 0, 2, 1, 3); // [S_v, n_tokens, H_v, n_seqs]

    cb(q, "q_in", il);
    cb(k, "k_in", il);
    cb(v, "v_in", il);
    cb(b, "b_in", il);
    cb(g, "g_in", il);

    // GDA: [1,  1,  H_v, n_seqs]
    // KDA: [1, S_k, H_v, n_seqs]
    g = ggml_reshape_4d(ctx0, g, 1, g->ne[0], H_v, n_seqs);
    b = ggml_reshape_4d(ctx0, b, 1,        1, H_v, n_seqs);

    // [S_v, S_v, H_v, n_seqs]
    g = ggml_exp(ctx0, g);
    s = ggml_mul(ctx0, s, g);

    // [1, S_v, H_v, n_seqs]
    ggml_tensor * sk;
    sk = ggml_mul     (ctx0, s, k);
    sk = ggml_sum_rows(ctx0, sk);

    // [S_v, 1, H_v, n_seqs]
    ggml_tensor * d;
    d = ggml_sub(ctx0, v, ggml_transpose(ctx0, sk));
    d = ggml_mul(ctx0, d, b);

    // [1, S_v, H_v, n_seqs]
    ggml_tensor * d_t;
    d_t = ggml_transpose(ctx0, d);

    // [S_v, S_v, H_v, n_seqs]
    ggml_tensor * kd;
    k  = ggml_repeat(ctx0, k, s);
    kd = ggml_mul   (ctx0, k, d_t);

    s = ggml_add(ctx0, s, kd);

    cb(s, "dnet_add_ar_state", il);

    ggml_tensor * s_q = ggml_mul     (ctx0, s, q);
    ggml_tensor * o   = ggml_sum_rows(ctx0, s_q);

    o = ggml_permute  (ctx0, o, 2, 0, 1, 3); // [S_v, H_v, n_tokens, n_seqs]

    return {o, s};
}

std::pair<ggml_tensor *, ggml_tensor *> llm_build_delta_net_base::build_delta_net_fused(
        ggml_tensor * q,
        ggml_tensor * k,
        ggml_tensor * v,
        ggml_tensor * g,
        ggml_tensor * b,
        ggml_tensor * s,
        int           il) {
    const int64_t S_k      = q->ne[0];
    const int64_t H_k      = q->ne[1];
    const int64_t n_tokens = q->ne[2];
    const int64_t n_seqs   = q->ne[3];

    const int64_t S_v = v->ne[0];
    const int64_t H_v = v->ne[1];

    GGML_ASSERT(S_k == S_v);
    GGML_ASSERT(H_v % H_k == 0);

    GGML_ASSERT(q->ne[0] == S_k && q->ne[1] == H_k && q->ne[2] == n_tokens && q->ne[3] == n_seqs);
    GGML_ASSERT(k->ne[0] == S_k && k->ne[1] == H_k && k->ne[2] == n_tokens && k->ne[3] == n_seqs);
    GGML_ASSERT(v->ne[0] == S_v && v->ne[1] == H_v && v->ne[2] == n_tokens && v->ne[3] == n_seqs);

    GGML_ASSERT(g->ne[0] == 1   || g->ne[0] == S_v);
    GGML_ASSERT(                   g->ne[1] == H_v && g->ne[2] == n_tokens && g->ne[3] == n_seqs);
    GGML_ASSERT(b->ne[0] == 1   && b->ne[1] == H_v && b->ne[2] == n_tokens && b->ne[3] == n_seqs);
    GGML_ASSERT(s->ne[0] == S_v && s->ne[1] == S_v && s->ne[2] == H_v      && s->ne[3] == n_seqs);

    ggml_tensor * result = ggml_gated_delta_net(ctx0, q, k, v, g, b, s, /*keep_intermediates=*/false);
    // by ubatch tokens, not by steps: nemochonk runs several updates per token
    if (ubatch.n_seq_tokens == 1) {
        cb(result, LLAMA_TENSOR_NAME_FGDN_AR, il);
    } else {
        cb(result, LLAMA_TENSOR_NAME_FGDN_CH, il);
    }

    ggml_tensor * output = ggml_view_4d(ctx0, result,
            S_v, H_v, n_tokens, n_seqs,
            ggml_row_size(result->type, S_v),
            ggml_row_size(result->type, S_v * H_v),
            ggml_row_size(result->type, S_v * H_v * n_tokens), 0);

    ggml_tensor * new_state = ggml_view_4d(ctx0, result,
            S_v, S_v, H_v, n_seqs,
            ggml_row_size(result->type, S_v),
            ggml_row_size(result->type, S_v * S_v),
            ggml_row_size(result->type, S_v * S_v * H_v),
            ggml_row_size(result->type, S_v * H_v * n_tokens * n_seqs));

    return {output, new_state};
}

ggml_tensor * llm_build_delta_net_base::build_delta_net_fused_keep_intermediates(
        ggml_tensor * q,
        ggml_tensor * k,
        ggml_tensor * v,
        ggml_tensor * g,
        ggml_tensor * b,
        ggml_tensor * s,
        int           il) {
    const int64_t S_k      = q->ne[0];
    const int64_t H_k      = q->ne[1];
    const int64_t n_tokens = q->ne[2];
    const int64_t n_seqs   = q->ne[3];

    const int64_t S_v = v->ne[0];
    const int64_t H_v = v->ne[1];

    GGML_ASSERT(S_k == S_v);
    GGML_ASSERT(H_v % H_k == 0);

    GGML_ASSERT(q->ne[0] == S_k && q->ne[1] == H_k && q->ne[2] == n_tokens && q->ne[3] == n_seqs);
    GGML_ASSERT(k->ne[0] == S_k && k->ne[1] == H_k && k->ne[2] == n_tokens && k->ne[3] == n_seqs);
    GGML_ASSERT(v->ne[0] == S_v && v->ne[1] == H_v && v->ne[2] == n_tokens && v->ne[3] == n_seqs);

    GGML_ASSERT(g->ne[0] == 1   || g->ne[0] == S_v);
    GGML_ASSERT(                   g->ne[1] == H_v && g->ne[2] == n_tokens && g->ne[3] == n_seqs);
    GGML_ASSERT(b->ne[0] == 1   && b->ne[1] == H_v && b->ne[2] == n_tokens && b->ne[3] == n_seqs);
    GGML_ASSERT(s->ne[0] == S_v && s->ne[1] == S_v && s->ne[2] == H_v      && s->ne[3] == n_seqs);

    ggml_tensor * result = ggml_gated_delta_net(ctx0, q, k, v, g, b, s, /*keep_intermediates=*/true);
    // Always n_tokens > 1 here (gated by n_seq_tokens > 1 at the call site),
    // so this is the chunked variant by the same naming convention used in
    // build_delta_net_fused.
    cb(result, LLAMA_TENSOR_NAME_FGDN_CH, il);
    return result;
}

std::pair<ggml_tensor *, ggml_tensor *> llm_build_delta_net_base::build_delta_net(
        ggml_tensor * q,
        ggml_tensor * k,
        ggml_tensor * v,
        ggml_tensor * g,
        ggml_tensor * b,
        ggml_tensor * s,
        int           il) {
    const bool fused = ubatch.n_seq_tokens == 1 ? cparams.fused_gdn_ar : cparams.fused_gdn_ch;
    if (fused) {
        return build_delta_net_fused(q, k, v, g, b, s, il);
    }

    // q->ne[2] counts the updates: one per token, NEMOCHONK_GDP_STEPS per token for nemochonk
    if (q->ne[2] == 1) {
        return build_delta_net_autoregressive(q, k, v, g, b, s, il);
    }

    return build_delta_net_chunking(q, k, v, g, b, s, il);
}

// D148 (upstream #31669, build_conv_state_replay) [TAG_RECURRENT_REPLAY]: the history keeps the committed window
// followed by the pending columns of the last ubatch, channels first. The window after the kept pending tokens
// (columns rep_n .. rep_n + state_cols) feeds the conv; a short ubatch then stays pending behind that window,
// a longer one commits its last state_cols columns.
ggml_tensor * llm_build_delta_net_base::build_conv_state_replay_at(
        llm_graph_input_rs * inp,
        ggml_tensor *        conv_states_all,
        ggml_tensor *        x,
        int64_t              state_cols,
        int64_t              channels,
        int64_t              row_offset,
        ggml_tensor *        win_cols,
        int                  il) {
    const auto * mctx_cur = inp->mctx;

    const auto kv_head = mctx_cur->get_head();

    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t n_seq_tokens = x->ne[1]; // R192: of the part of the batch
    const int64_t n_hist       = state_cols + cparams.n_rs_seq + 1;
    const int64_t row_total    = conv_states_all->ne[0];

    GGML_ASSERT(win_cols != nullptr && win_cols->ne[0] == state_cols);
    GGML_ASSERT(x->ne[0] == channels && x->ne[2] == n_seqs);
    GGML_ASSERT(row_offset + channels*n_hist <= row_total);

    // one gather per layer, shared by both histories of the row
    auto it = rs_rows.find(il);
    if (it == rs_rows.end()) {
        it = rs_rows.emplace(il, build_rs(inp, conv_states_all, row_total, n_seqs)).first;
    }
    ggml_tensor * rows = it->second;

    const size_t esz = ggml_element_size(rows);

    // [channels, n_hist, n_seqs]
    ggml_tensor * hist = ggml_view_3d(ctx0, rows, channels, n_hist, n_seqs,
            channels*esz, rows->nb[1], row_offset*esz);
    cb(hist, "conv_hist", il);

    // [channels, state_cols, n_seqs]: the window after the kept pending tokens; without a replay in the
    // ubatch (an inactive prompt ubatch) it is the committed window, columns 0 .. state_cols
    ggml_tensor * win = inp->rep_active ? ggml_get_rows(ctx0, hist, win_cols) :
        ggml_view_3d(ctx0, hist, channels, state_cols, n_seqs, hist->nb[1], hist->nb[2], 0);

    // the small window made token-major first: a concat of two transposed inputs is ~6x slower on Vulkan
    // (+24 ms per 1024-token ubatch), the contiguous window + transposed x is the build_conv_state_at form
    // (a verify/decode ubatch keeps the transposed view: one launch less per history, the concat is tiny)
    win = n_seq_tokens > (int64_t) cparams.n_rs_seq + 1 ? ggml_cont(ctx0, ggml_transpose(ctx0, win)) : ggml_transpose(ctx0, win);

    // [state_cols + n_seq_tokens, channels, n_seqs], tokens on ne[0] as build_conv_state_at
    ggml_tensor * conv_input = ggml_concat(ctx0, win, ggml_transpose(ctx0, x), 0);
    cb(conv_input, "conv_input", il);

    // keep: the new tokens stay pending behind the window, else commit the last state_cols columns
    const int64_t n_dst = llama_rs_replay_keep(cparams.n_rs_seq, n_seq_tokens, n_seqs, n_outputs) ? state_cols + n_seq_tokens : state_cols;

    ggml_tensor * tail = ggml_view_3d(ctx0, conv_input, n_dst, channels, n_seqs,
            conv_input->nb[1], conv_input->nb[2],
            ggml_row_size(conv_input->type, state_cols + n_seq_tokens - n_dst));
    tail = ggml_transpose(ctx0, tail); // [channels, n_dst, n_seqs]

    const size_t  row_size = conv_states_all->nb[1];
    ggml_tensor * dst = ggml_view_3d(ctx0, conv_states_all, channels, n_dst, n_seqs,
            channels*ggml_element_size(conv_states_all), row_size,
            kv_head*row_size + row_offset*ggml_element_size(conv_states_all));
    ggml_build_forward_expand(gf, ggml_cpy(ctx0, tail, dst));

    return conv_input;
}

// D148 (upstream #31669, build_recurrent_attn_replay)
ggml_tensor * llm_build_delta_net_base::build_gdn_replay(
        llm_graph_input_rs * inp,
        ggml_tensor *        ssm_states_all,
        ggml_tensor *        q,
        ggml_tensor *        k,
        ggml_tensor *        v,
        ggml_tensor *        g,
        ggml_tensor *        b,
        ggml_tensor *        s,
        int                  il) {
    const auto * mctx_cur = inp->mctx;

    const auto kv_head = mctx_cur->get_head();

    const int64_t n_seqs       = ubatch.n_seqs;
    // the op counts updates: one per token, several for nemochonk
    const int64_t n_upd        = k->ne[2];
    const int64_t n_seq_tokens = n_upd/(int64_t) hparams.n_gdn_steps(); // R192: of the part of the batch
    const int64_t n_pend       = (cparams.n_rs_seq + 1)*(n_upd/n_seq_tokens);
    GGML_ASSERT(n_upd == n_seq_tokens*(int64_t) hparams.n_gdn_steps());

    const int64_t S_k = k->ne[0];
    const int64_t H_k = k->ne[1];
    const int64_t S_v = v->ne[0];
    const int64_t H_v = v->ne[1];
    const int64_t g0  = g->ne[0];

    // the pending inputs of the cells: k [S_k, H_k, n_pend], v [S_v, H_v, n_pend], gb [g0, H_v, 2*n_pend]
    // (the gates, then the betas)
    ggml_tensor * spk  = mctx_cur->get_spk_l(il);
    ggml_tensor * spv  = mctx_cur->get_spv_l(il);
    ggml_tensor * spgb = mctx_cur->get_spgb_l(il);
    GGML_ASSERT(spk->ne[0] == S_k*H_k*n_pend && spv->ne[0] == S_v*H_v*n_pend && spgb->ne[0] == g0*H_v*2*n_pend);

    const size_t row_size = ggml_row_size(ssm_states_all->type, hparams.n_embd_s());

    if (!inp->rep_active) {
        // D148: a prompt ubatch with nothing to replay: the plain gdn op (the replay variants are slower)
        GGML_ASSERT(!llama_rs_replay_keep(cparams.n_rs_seq, n_seq_tokens, n_seqs, n_outputs));
        // fused: the k heads are not repeated under rs_replay
        auto attn_out = build_delta_net_fused(q, k, v, g, b, s, il);
        cb(attn_out.first, "attn_output", il);
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, attn_out.second,
                ggml_view_2d(ctx0, ssm_states_all, hparams.n_embd_s(), n_seqs, ssm_states_all->nb[1], kv_head*row_size)));
        return attn_out.first;
    }

    ggml_tensor * ck  = ggml_reshape_4d(ctx0, spk,  S_k, H_k,   n_pend, spk->ne[1]);
    ggml_tensor * cv  = ggml_reshape_4d(ctx0, spv,  S_v, H_v,   n_pend, spv->ne[1]);
    ggml_tensor * cgb = ggml_reshape_4d(ctx0, spgb, g0,  H_v, 2*n_pend, spgb->ne[1]);

    const auto gather = [&](ggml_tensor * rows, ggml_tensor * c) {
        return ggml_reshape_4d(ctx0, build_rs(inp, rows, rows->ne[0], n_seqs), c->ne[0], c->ne[1], c->ne[2], n_seqs);
    };

    ggml_tensor * pk  = gather(spk,  ck);
    ggml_tensor * pv  = gather(spv,  cv);
    ggml_tensor * pgb = gather(spgb, cgb);

    const bool keep = llama_rs_replay_keep(cparams.n_rs_seq, n_seq_tokens, n_seqs, n_outputs);

    // the gdn op replays the kept pending tokens, then runs the new tokens
    ggml_tensor * result = ggml_gated_delta_net_ext(ctx0, q, k, v, g, b, s, pk, pv, pgb, inp->rep_n, keep);
    cb(result, n_seq_tokens == 1 ? LLAMA_TENSOR_NAME_FGDN_AR : LLAMA_TENSOR_NAME_FGDN_CH, il);

    ggml_tensor * output = ggml_view_4d(ctx0, result, S_v, H_v, n_upd, n_seqs,
            ggml_row_size(result->type, S_v),
            ggml_row_size(result->type, S_v*H_v),
            ggml_row_size(result->type, S_v*H_v*n_upd), 0);
    cb(output, "attn_output", il);

    // keep: the state after the replay, else the final state
    ggml_tensor * new_state = ggml_view_2d(ctx0, result, hparams.n_embd_s(), n_seqs,
            ggml_row_size(result->type, hparams.n_embd_s()),
            ggml_row_size(result->type, S_v*H_v*n_upd*n_seqs));
    ggml_build_forward_expand(gf, ggml_cpy(ctx0, new_state,
            ggml_view_2d(ctx0, ssm_states_all, hparams.n_embd_s(), n_seqs, ssm_states_all->nb[1], kv_head*row_size)));

    // keep: store the inputs of the new tokens as pending. The stores alias the rows the op reads (in place),
    // so they are expanded after it; the Vulkan reorder keeps aliased writes after their readers
    if (keep) {
        const auto store = [&](ggml_tensor * x, ggml_tensor * c, int64_t t0) {
            ggml_tensor * dst = ggml_view_4d(ctx0, c, x->ne[0], x->ne[1], n_upd, n_seqs, c->nb[1], c->nb[2], c->nb[3],
                    kv_head*c->nb[3] + t0*c->nb[2]);
            ggml_build_forward_expand(gf, ggml_cpy(ctx0, x, dst));
        };

        store(k, ck,  0);
        store(v, cv,  0);
        store(g, cgb, 0);
        store(b, cgb, n_pend);
    }

    return output;
}
