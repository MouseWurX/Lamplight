// Lamplight 0219 reasoning-none (upstream ggml-org/llama.cpp #32763): with LLAMA_REASONING_NONE=1 the template check
// also tries reasoning_effort = "none", so the server passes "none" to templates that list it (and still turns
// thinking off). Key off: the level lists are stock.

#include "chat.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>

static int n_fail = 0;
static int n_pass = 0;
#define CHECK(cond) do { if (cond) { n_pass++; } else { n_fail++; fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #cond); } } while (0)

static void set_key(const char * v) {
#ifdef _WIN32
    _putenv_s("LLAMA_REASONING_NONE", v ? v : "");
#else
    if (v) { setenv("LLAMA_REASONING_NONE", v, 1); } else { unsetenv("LLAMA_REASONING_NONE"); }
#endif
}

static std::string read_file(const std::string & path) {
    std::ifstream f(path);
    std::stringstream ss;
    ss << f.rdbuf();
    std::string s = ss.str();
    s.erase(std::remove(s.begin(), s.end(), '\r'), s.end());
    return s;
}

static std::string levels(const char * path) {
    auto tmpls = common_chat_templates_init(nullptr, read_file(path));
    return common_chat_templates_get_caps(tmpls.get()).at("reasoning_effort_levels").dump();
}

int main() {
    const char * oss    = "models/templates/openai-gpt-oss-120b.jinja";
    const char * cohere = "models/templates/Cohere2MoE.jinja";
    const char * qwen   = "models/templates/Qwen-Qwen3-0.6B.jinja";

    set_key(nullptr);
    CHECK(levels(oss)    == R"(["minimal","low","medium","high","xhigh","max"])");
    CHECK(levels(cohere) == R"([])");
    CHECK(levels(qwen)   == R"([])");

    set_key("1");
    CHECK(levels(oss)    == R"(["none","minimal","low","medium","high","xhigh","max"])");
    CHECK(levels(cohere) == R"(["none"])");
    CHECK(levels(qwen)   == R"([])");

    set_key("0");
    CHECK(levels(cohere) == R"([])");

    printf("reasoning-none: %d of %d pass\n", n_pass, n_pass + n_fail);
    return n_fail == 0 ? 0 : 1;
}
