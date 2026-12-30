// R229: the common prefix of a cached prompt and a new one by text. A model writes "ab" as "a" + "b", the tokenizer cuts it into "ab":
// the cached tokens stay. The vocabulary is a small file that the test writes itself.

#include "server-common.h"

#include "gguf.h"
#include "llama.h"

#ifdef NDEBUG
#undef NDEBUG
#endif

#include <cassert>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

enum tok : llama_token { A, B, C, D, AB, BC, ABC, SP_A, E1, E2, E12, LT, IM_END_TEXT, GT, IM_END, THINK, EMPTY_UNUSED, N_TOK };

static llama_model * load_vocab(const std::string & path) {
    // "\u0120" is a space, "\u00c3" and "\u00a9" are the two bytes of an e with an accent in the byte alphabet of GPT-2
    const char * tokens[N_TOK] = { "a", "b", "c", "d", "ab", "bc", "abc", "\u0120a", "\u00c3", "\u00a9", "\u00c3\u00a9", "<|", "im_end", "|>",
                                   "<|im_end|>", "<think>", "[unused]" };
    int32_t types[N_TOK];
    for (int i = 0; i < N_TOK; ++i) {
        types[i] = 1; // normal
    }
    types[IM_END]       = 3; // control
    types[THINK]        = 4; // user defined
    types[EMPTY_UNUSED] = 5; // unused
    const char * merges[] = { "a b", "b c", "ab c" };

    gguf_context * gguf = gguf_init_empty();
    gguf_set_val_str(gguf, "general.architecture", "qwen2");
    gguf_set_val_str(gguf, "tokenizer.ggml.model", "gpt2");
    gguf_set_val_str(gguf, "tokenizer.ggml.pre", "qwen2");
    gguf_set_arr_str(gguf, "tokenizer.ggml.tokens", tokens, N_TOK);
    gguf_set_arr_data(gguf, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types, N_TOK);
    gguf_set_arr_str(gguf, "tokenizer.ggml.merges", merges, 3);
    gguf_set_val_u32(gguf, "tokenizer.ggml.eos_token_id", IM_END);
    const bool ok = gguf_write_to_file(gguf, path.c_str(), true);
    gguf_free(gguf);
    assert(ok);

    llama_model_params params = llama_model_default_params();
    params.vocab_only = true;
    return llama_model_load_from_file(path.c_str(), params);
}

static const llama_vocab * vocab = nullptr;

// n_old, n_new, n_diff: what is expected. The new prompt after taking the prefix has to hold the text it had before
static void check(const char * what, const llama_tokens & old, const llama_tokens & next, size_t n_old, size_t n_new, size_t n_diff, bool as_text = true) {
    server_tokens cached(old, false);
    server_tokens prompt(next, false);
    prompt.as_text = as_text;

    const auto p = cached.get_prefix(prompt, vocab);
    const auto q = server_tokens::get_prefix(old, prompt, vocab);
    printf("%-60s old %zu new %zu diff %zu\n", what, p.n_old, p.n_new, p.n_diff);
    assert(p.n_old == n_old && p.n_new == n_new && p.n_diff == n_diff);
    assert(q.n_old == n_old && q.n_new == n_new && q.n_diff == n_diff);

    const auto text = [](const server_tokens & t) {
        std::string res;
        for (size_t i = 0; i < t.size(); ++i) {
            res += common_token_to_piece(vocab, t[i], true);
        }
        return res;
    };
    const std::string before = text(prompt);

    prompt.take_prefix(cached, p);
    assert(text(prompt) == before);
    assert(prompt.size() == n_old + next.size() - n_new);
    // from now on the comparison by ids, which decides what is read again, finds the same prefix
    assert(cached.get_common_prefix(prompt) == n_old);
    assert(prompt.clone().as_text == as_text);
}

int main() {
    llama_backend_init();

    const std::string path = (std::filesystem::temp_directory_path() / "test-server-tokens.gguf").string();
    llama_model * model = load_vocab(path);
    assert(model);
    vocab = llama_model_get_vocab(model);
    assert(llama_vocab_n_tokens(vocab) == N_TOK);

    check("the same tokens",                             { A, B, IM_END },          { A, B, IM_END, C },    3, 3, 0);
    check("other tokens, the same text",                 { D, A, B, IM_END },       { D, AB, IM_END, C },   4, 3, 1);
    check("the cached one has the longer tokens",        { D, ABC, D },             { D, A, B, C, D, A },   3, 5, 1);
    check("tokens that overlap",                         { AB, C, D },              { A, BC, D, D },        3, 3, 1);
    check("two places",                                  { A, B, D, A, BC, IM_END },{ AB, D, ABC, IM_END }, 6, 4, 2);
    check("by ids only",                                 { D, A, B, IM_END },       { D, AB, IM_END, C },   1, 1, 0, false);
    check("other text",                                  { D, A, C },               { D, AB, C },           1, 1, 0);
    check("other text after a common start",             { D, A, B, D },            { D, ABC, D },          1, 1, 0);
    check("the cached one ends inside a token",          { D, A },                  { D, AB, C },           1, 1, 0);
    check("the cached one ends at the end of a token",   { D, A, B },               { D, AB, C },           3, 2, 1);
    check("the new one ends inside a token",             { D, AB, C },              { D, A },               1, 1, 0);
    check("a space is text",                             { D, SP_A },               { D, A },               1, 1, 0);
    check("halves of a character",                       { E1, E2, D },             { E12, D, D },          3, 2, 1);
    check("text that spells a control token",            { A, LT, IM_END_TEXT, GT },{ A, IM_END, D },       1, 1, 0);
    check("a control token against text that spells it", { A, IM_END, D },          { A, LT, IM_END_TEXT, GT, D }, 1, 1, 0);
    check("a control token inside",                      { A, THINK, B },           { AB, C },              0, 0, 0);
    check("an unused token",                             { EMPTY_UNUSED, A },       { A, A },               0, 0, 0);
    check("nothing cached",                              {},                        { A },                  0, 0, 0);

    llama_model_free(model);
    llama_backend_free();
    std::filesystem::remove(path);
    printf("OK\n");
    return 0;
}
