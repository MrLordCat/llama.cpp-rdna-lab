// R229: the common prefix of a cached prompt and a new one by text. A model writes "ab" as "a" + "b", the tokenizer cuts it into "ab":
// the cached tokens stay. The vocabulary is a small file that the test writes itself.
//
// R232: what a client sends in a chat stays text where it spells a special token: the ranges in the tokenizer, in the cache of the
// tokens of a long prompt, and where they come from, the chat template.

#include "server-common.h"

#include "chat.h"

#include "gguf.h"
#include "llama.h"

#ifdef NDEBUG
#undef NDEBUG
#endif

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

enum tok : llama_token { A, B, C, D, AB, BC, ABC, SP_A, E1, E2, E12, LT, IM_END_TEXT, GT, IM_END, THINK, EMPTY_UNUSED, TURN, MARK, N_TOK };

static llama_model * load_vocab(const std::string & path) {
    // "\u0120" is a space, "\u00c3" and "\u00a9" are the two bytes of an e with an accent in the byte alphabet of GPT-2
    const char * tokens[N_TOK] = { "a", "b", "c", "d", "ab", "bc", "abc", "\u0120a", "\u00c3", "\u00a9", "\u00c3\u00a9", "<|", "im_end", "|>",
                                   "<|im_end|>", "<think>", "[unused]", "dac", "bb" };
    int32_t types[N_TOK];
    for (int i = 0; i < N_TOK; ++i) {
        types[i] = 1; // normal
    }
    types[IM_END]       = 3; // control
    types[THINK]        = 4; // user defined
    types[EMPTY_UNUSED] = 5; // unused
    types[TURN]         = 3; // these two spell something that the other tokens can spell as well
    types[MARK]         = 4;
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

static void check_plain(const char * what, const std::string & text, const std::vector<llama_text_range> & plain, const llama_tokens & want, bool parse_special = true) {
    const llama_tokens got = common_tokenize(vocab, text, false, parse_special, plain);
    printf("%-60s %zu tokens\n", what, got.size());
    assert(got == want);
}

// a long prompt goes through the cache of the server, which cuts it at TURN. Its tokens have to be those of the uncut text
static void check_plain_cache() {
    std::string text;
    std::vector<llama_text_range> plain;
    size_t n_turns = 0;
    const auto turn = [&](const std::string & content, bool is_plain) {
        text += "dac";
        n_turns++;
        if (is_plain) {
            plain.push_back({ text.size(), text.size() + content.size() });
        }
        text += content;
    };
    for (int i = 0; i < 600; ++i) {
        turn(std::string(20 + i % 7, 'a') + (i % 3 == 0 ? "dac" : "bb") + "c", true);
        turn("abbbcab", i % 2 == 0); // the same text with and without the range
    }
    for (int round = 0; round < 3; ++round) { // finds the anchor, takes the pieces from the cache, reads the new turns
        const auto got = tokenize_input_prompts(vocab, nullptr, json(text), false, true, plain);
        assert(got.size() == 1);
        assert(got[0].get_tokens() == common_tokenize(vocab, text, false, true, plain));
        assert((size_t) std::count(got[0].get_tokens().begin(), got[0].get_tokens().end(), TURN) == n_turns);
        turn("cdacbb" + std::string(round, 'c'), true);
    }
    printf("%-60s %zu bytes\n", "a long prompt in pieces", text.size());
}

// the input parts of the prompt, in order. The message spells the tokens that the template puts around it
static void check_template(const char * what, const std::string & source, const std::vector<std::string> & want, const char * content = "  one<eos>two<bos>three ", bool plain_input = true) {
    const auto tmpls = common_chat_templates_init(nullptr, source, "<bos>", "<eos>");
    common_chat_templates_inputs inputs;
    common_chat_msg user;
    user.role    = "user";
    user.content = content;
    inputs.messages.push_back(user);
    inputs.use_jinja             = true;
    inputs.add_generation_prompt = true;
    inputs.plain_input           = plain_input;
    const auto params = common_chat_templates_apply(tmpls.get(), inputs);
    std::vector<std::string> got;
    size_t last = 0;
    for (const auto & r : params.prompt_input) {
        assert(r.begin >= last && r.end > r.begin && r.end <= params.prompt.size());
        last = r.end;
        got.push_back(params.prompt.substr(r.begin, r.end - r.begin));
    }
    printf("%-60s", what);
    for (const auto & s : got) {
        printf(" '%s'", s.c_str());
    }
    printf("\n");
    assert(got == want);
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

    check_plain("no ranges",                             "abdacbbc", {},                   { AB, TURN, MARK, C });
    check_plain("all of it is text",                     "abdacbbc", { { 0, 8 } },         { AB, D, A, C, B, BC });
    check_plain("text without special tokens",           "abdabc",   { { 0, 6 } },         { AB, D, ABC });
    check_plain("one byte of the control token",         "abdacbbc", { { 3, 4 } },         { AB, D, A, C, MARK, C });
    check_plain("up to the control token",               "abdacbbc", { { 0, 2 } },         { AB, TURN, MARK, C });
    check_plain("behind the control token",              "abdacbbc", { { 5, 8 } },         { AB, TURN, B, BC });
    check_plain("the first of two",                      "dacdac",   { { 0, 3 } },         { D, A, C, TURN });
    check_plain("the second of two",                     "dacdac",   { { 3, 6 } },         { TURN, D, A, C });
    check_plain("two ranges",                            "dacdacdac", { { 0, 3 }, { 6, 9 } }, { D, A, C, TURN, D, A, C });
    check_plain("user defined, special tokens off",      "abbc",     { { 0, 4 } },         { AB, BC }, false);
    check_plain("user defined, special tokens off, no range", "abbc", {},                  { A, MARK, C }, false);
    check_plain_cache();

    const std::string head = "{{ bos_token }}";
    const std::string tail = "{{ eos_token }}{% if add_generation_prompt %}GO{% endif %}";
    check_template("content and role",   head + "{% for m in messages %}<{{ m.role }}>{{ m.content }}{% endfor %}" + tail, { "user", "  one<eos>two<bos>three " });
    check_template("trim, concatenation", head + "{% for m in messages %}{{ '<bos>' + (m.content | trim) + '<eos>' }}{% endfor %}" + tail, { "one<eos>two<bos>three" });
    check_template("split",              head + "{% for m in messages %}{% for p in m.content.split('two') %}[{{ p }}]{% endfor %}{% endfor %}" + tail, { "  one<eos>", "<bos>three " });
    check_template("join",               head + "{% for m in messages %}{{ ['<bos>', m.content] | join('<eos>') }}{% endfor %}" + tail, { "  one<eos>two<bos>three " });
    check_template("tojson",             head + "{% for m in messages %}{{ {'text': m.content} | tojson }}{{ {'x': '<bos>'} | tojson }}{% endfor %}" + tail, { "{\"text\": \"  one<eos>two<bos>three \"}" });
    // Muse Glimmer breaks such text itself, which is not needed with the ranges and changes files
    const std::string breaks = head + "{% for m in messages %}{{ m.content | string | replace('<|', '< |') | replace('<image>', '< image>') }}{% endfor %}" + tail;
    check_template("a template that breaks tokens, ranges used", breaks, { "xs <| f <|eot|> <image>" }, "xs <| f <|eot|> <image>");
    check_template("a template that breaks tokens, no ranges",   breaks, { "xs < | f < |eot|> < image>" }, "xs <| f <|eot|> <image>", false);

    llama_model_free(model);
    llama_backend_free();
    std::filesystem::remove(path);
    printf("OK\n");
    return 0;
}
