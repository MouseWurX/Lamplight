// Lamplight 0583 test, built and run by tokenize-threads.py: tokenizes a text file on one thread and on several.
//   tokenize-threads-step <vocab.gguf> <text file> <threads>
#include "llama.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

static std::vector<llama_token> tokenize(const llama_vocab * vocab, const std::string & text, const char * threads, double & ms) {
#ifdef _WIN32
    _putenv_s("LLAMA_TOKENIZE_THREADS", threads);
#else
    setenv("LLAMA_TOKENIZE_THREADS", threads, 1);
#endif
    std::vector<llama_token> tokens(text.size() + 8);
    ms = 1e9;
    for (int i = 0; i < 5; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        const int n = llama_tokenize(vocab, text.data(), text.size(), tokens.data(), tokens.size(), true, true);
        const double t = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (n < 0) {
            return {};
        }
        tokens.resize(n);
        ms = t < ms ? t : ms;
        if (i < 4) {
            tokens.resize(text.size() + 8);
        }
    }
    return tokens;
}

int main(int argc, char ** argv) {
    if (argc != 4) {
        return 2;
    }
    std::ifstream file(argv[2], std::ios::binary);
    const std::string text((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());

    llama_model_params mparams = llama_model_default_params();
    mparams.vocab_only = true;
    llama_model * model = llama_model_load_from_file(argv[1], mparams);
    if (!model) {
        return 2;
    }
    double ms_one, ms_many;
    const auto one  = tokenize(llama_model_get_vocab(model), text, "1", ms_one);
    const auto many = tokenize(llama_model_get_vocab(model), text, argv[3], ms_many);
    printf("%s tokens=%zu one=%.1f many=%.1f\n", !one.empty() && one == many ? "same" : "different", one.size(), ms_one, ms_many);
    llama_model_free(model);
    return 0;
}
