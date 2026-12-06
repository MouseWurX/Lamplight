// Lamplight 0173 fold-system: a system or developer message after the first, which Qwen's template refuses
// ("System message must be at the beginning"). Codex starts every /v1/responses request with two developer
// messages. LLAMA_FOLD_SYSTEM off (stock), 1 (always fold) and auto (fold only when the template refuses).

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
    _putenv_s("LLAMA_FOLD_SYSTEM", v ? v : "");
#else
    if (v) { setenv("LLAMA_FOLD_SYSTEM", v, 1); } else { unsetenv("LLAMA_FOLD_SYSTEM"); }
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

static common_chat_msg msg(const char * role, const char * content) {
    common_chat_msg m;
    m.role = role;
    m.content = content;
    return m;
}

// returns the prompt, or "THROWS" when the template refuses
static std::string render(const common_chat_templates * tmpls, bool late_system) {
    common_chat_templates_inputs in;
    in.messages = { msg("developer", "Rule A."), msg("developer", "Rule B."), msg("user", "hi"), msg("assistant", "hello") };
    if (late_system) {
        in.messages.push_back(msg("system", "Late rule."));
    }
    in.messages.push_back(msg("user", "go"));
    in.enable_thinking = false;
    try {
        return common_chat_templates_apply(tmpls, in).prompt.str();
    } catch (const std::exception &) {
        return "THROWS";
    }
}

static bool has(const std::string & s, const std::string & part) { return s.find(part) != std::string::npos; }

int main() {
    auto qwen35 = common_chat_templates_init(nullptr, read_file("models/templates/Qwen3.5-4B.jinja"));
    auto qwen25 = common_chat_templates_init(nullptr, read_file("models/templates/Qwen-Qwen2.5-7B-Instruct.jinja"));

    set_key(nullptr);
    CHECK(render(qwen35.get(), false) == "THROWS"); // Codex's two developer messages: stock refuses
    const std::string q25_stock = render(qwen25.get(), true);
    CHECK(q25_stock != "THROWS");

    for (const char * mode : { "1", "auto" }) {
        set_key(mode);
        const std::string a = render(qwen35.get(), false);
        CHECK(a != "THROWS");
        CHECK(has(a, "<|im_start|>system\nRule A.\n\nRule B.<|im_end|>"));
        const std::string b = render(qwen35.get(), true);
        CHECK(b != "THROWS");
        CHECK(has(b, "go") && has(b, "[System note] Late rule."));
        CHECK(!has(b, "<|im_start|>system\nLate rule."));
    }

    // auto leaves a template that takes later system messages alone; 1 folds it anyway
    set_key("auto");
    CHECK(render(qwen25.get(), true) == q25_stock);
    set_key("1");
    CHECK(has(render(qwen25.get(), true), "[System note] Late rule."));
    set_key("0");
    CHECK(render(qwen35.get(), false) == "THROWS");

    printf("fold-system: %d of %d pass\n", n_pass, n_pass + n_fail);
    return n_fail == 0 ? 0 : 1;
}
