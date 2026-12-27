// Lamplight 0558: a chat state saved with LLAMA_RS_REPLAY=1 carries only the pending rows in use, and goes on as the chat did.
//   built and run by lamplight/tests/rs-replay-state.py: rs-replay-state <tiny delta-net brain.gguf>
#include "llama.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static int fails = 0;
static void check(bool ok, const char * what, int a, int b) {
    if (!ok) printf("FAIL %s (%d, %d)\n", what, a, b);
    fails += !ok;
}

static llama_context * make(llama_model * model, int n_rs) {
    llama_context_params p = llama_context_default_params();
    p.n_ctx = 1024; p.n_batch = 256; p.n_ubatch = 256; p.n_seq_max = 3; p.n_rs_seq = n_rs; p.n_threads = p.n_threads_batch = 2;
    return llama_init_from_model(model, p);
}

static std::vector<float> step(llama_context * ctx, llama_seq_id seq, int pos, int n, int salt) {
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
    llama_batch b = llama_batch_init(n, 0, 1);
    b.n_tokens = n;
    for (int i = 0; i < n; ++i) {
        b.token[i] = (7*(pos + i) + 13*salt + (pos + i)*(pos + i) % 31) % (n_vocab - 8) + 4;
        b.pos[i] = pos + i; b.n_seq_id[i] = 1; b.seq_id[i][0] = seq; b.logits[i] = 1;
    }
    std::vector<float> out;
    if (llama_decode(ctx, b) == 0) {
        for (int i = 0; i < n; ++i) { const float * l = llama_get_logits_ith(ctx, i); out.insert(out.end(), l, l + n_vocab); }
    }
    llama_batch_free(b);
    return out;
}

static bool same(const std::vector<float> & a, const std::vector<float> & b) {
    return !a.empty() && a.size() == b.size() && memcmp(a.data(), b.data(), a.size()*sizeof(float)) == 0;
}

int main(int argc, char ** argv) {
    if (argc < 2) return 2;
    llama_log_set([](ggml_log_level l, const char * t, void *) { if (l >= GGML_LOG_LEVEL_ERROR) fputs(t, stderr); }, nullptr);
    llama_backend_init();
    llama_model * model = llama_model_load_from_file(argv[1], llama_model_default_params());
    llama_context * a = make(model, 15), * b = make(model, 15), * c = make(model, 3);
    if (!a || !b || !c) return 2;

    size_t least = 0, most = 0;
    // a prompt of n0 tokens, a round of n tokens of which `kept` stay
    for (int n0 : { 40, 9 }) for (int n : { 1, 2, 8, 16 }) for (int kept = 1; kept <= n; kept += n > 8 ? 5 : n > 2 ? 3 : 1) {
        llama_memory_clear(llama_get_memory(a), true);
        check(!step(a, 0, 0, n0, 1).empty() && !step(a, 0, n0, n, 2).empty(), "reads", n, kept);
        if (kept < n) check(llama_memory_seq_rm(llama_get_memory(a), 0, n0 + kept, -1), "goes back", n, kept);
        const llama_state_seq_flags part = LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;
        std::vector<uint8_t> st(llama_state_seq_get_size_ext(a, 0, 0)), ck(llama_state_seq_get_size_ext(a, 0, part));
        check(llama_state_seq_get_data_ext(a, st.data(), st.size(), 0, 0) == st.size(), "saves", n, kept);
        check(llama_state_seq_get_data_ext(a, ck.data(), ck.size(), 0, part) == ck.size(), "saves a checkpoint", n, kept);
        if (n == 1) least = ck.size();
        if (n == 16 && kept == n) most = ck.size();

        // other text leaves full pending rows in b, in every cell
        llama_memory_clear(llama_get_memory(b), true);
        for (int q = 0; q < 3; ++q) { step(b, q, 0, 20, 5 + q); step(b, q, 20, 16, 5 + q); }
        check(llama_state_seq_set_data_ext(b, st.data(), st.size(), 1, 0) == st.size(), "loads", n, kept);
        check(llama_state_seq_set_data_ext(a, ck.data(), ck.size(), 0, part) == ck.size(), "loads a checkpoint", n, kept); // in place: nothing may change

        const auto la = step(a, 0, n0 + kept, 5, 3), lb = step(b, 1, n0 + kept, 5, 3);
        check(same(la, lb), "a loaded chat goes on with the same numbers", n, kept);
        check(same(step(a, 0, n0 + kept + 5, 1, 4), step(b, 1, n0 + kept + 5, 1, 4)), "and so does the step after", n, kept);

        // the checkpoint again, after the chat went on
        llama_memory_seq_rm(llama_get_memory(b), 1, -1, -1);
        check(llama_state_seq_set_data_ext(b, st.data(), st.size(), 1, 0) == st.size(), "loads again", n, kept);
        check(same(la, step(b, 1, n0 + kept, 5, 3)), "and gives the same numbers again", n, kept);

        check(llama_state_seq_set_data_ext(c, st.data(), st.size(), 0, 0) == 0, "a context with other rows turns it down", n, kept);
    }

    // all chats at once
    llama_memory_clear(llama_get_memory(a), true);
    for (int q = 0; q < 3; ++q) { step(a, q, 0, 30 + q, q); step(a, q, 30 + q, 4 + 3*q, q); }
    std::vector<uint8_t> all(llama_state_get_size(a));
    check(llama_state_get_data(a, all.data(), all.size()) == all.size(), "saves all chats", 0, 0);
    check(llama_state_set_data(b, all.data(), all.size()) == all.size(), "loads all chats", 0, 0);
    for (int q = 0; q < 3; ++q) check(same(step(a, q, 34 + 4*q, 3, 9), step(b, q, 34 + 4*q, 3, 9)), "every chat goes on with the same numbers", q, 0);

    check(least < most, "a state without pending rows is smaller", (int) least, (int) most);
    printf("a checkpoint: %zu bytes with no pending rows, %zu with 16\n%s\n", least, most, fails ? "FAILED" : "ALL PASS");
    llama_free(a); llama_free(b); llama_free(c); llama_model_free(model);
    return fails ? 1 : 0;
}
