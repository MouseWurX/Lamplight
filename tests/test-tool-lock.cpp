// Lamplight tool-lock (LLAMA_TOOL_LOCK=1): checks on the engine's own code.
// 1. With the switch on, a Qwen XML tool call may only write one of an enum's strings for a raw-string input
//    ("documents" for a group the tool doesn't list is refused). With it off, any text goes through, as before.
// 2. On a step with no tools, the server bans the brain's tool-call opener token (one added token in Qwen's vocab),
//    keeps the request's own logit_bias, and leaves steps with tools alone.
// Run twice: once with LLAMA_TOOL_LOCK unset, once with LLAMA_TOOL_LOCK=1 (the switch is read once per process).
// Usage: test-tool-lock <Qwen3.5 template .jinja> [<a Qwen vocab .gguf with <tool_call> as an added token>]
#include "chat.h"
#include "common.h"
#include "llama.h"
#include "../src/llama-grammar.h"
#include "../src/unicode.h"
#include "server-common.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>

static int fails = 0;
static void check(const char * what, bool ok) {
    printf("%s %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) fails++;
}

static bool lets_through(const std::string & gbnf, const std::string & text) {
    std::unique_ptr<llama_grammar> g(llama_grammar_init_impl(nullptr, gbnf.c_str(), "root", false, nullptr, 0, nullptr, 0));
    if (!g) return false;
    auto & stacks = llama_grammar_get_stacks(g.get());
    for (auto c : unicode_cpts_from_utf8("<|im_start|>assistant\n" + text)) {  // a required call: the grammar starts at the reply
        llama_grammar_accept(g.get(), c);
        if (stacks.empty()) return false;
    }
    for (auto & s : stacks) if (s.empty()) return true;
    return false;
}

static std::string call(const std::string & group, const std::string & why = "") {
    std::string s = "<tool_call>\n<function=use_tools>\n<parameter=group>\n" + group + "\n</parameter>\n";
    if (!why.empty()) s += "<parameter=why>\n" + why + "\n</parameter>\n";
    return s + "</function>\n</tool_call>";
}

int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s <template.jinja> [<vocab.gguf>]\n", argv[0]); return 2; }
    const char * env = getenv("LLAMA_TOOL_LOCK");
    const bool on = env && env[0] == '1';
    printf("LLAMA_TOOL_LOCK %s\n", on ? "on" : "off");

    std::ifstream f(argv[1]); std::stringstream ss; ss << f.rdbuf();
    auto tmpls = common_chat_templates_init(nullptr, ss.str());

    common_chat_templates_inputs in;
    common_chat_msg user; user.role = "user"; user.content = "Load the files tools";
    in.messages = { user };
    in.tools = { { "use_tools", "Load a tool group",
        R"({"type":"object","properties":{"group":{"type":"string","enum":["doc","documents2","files","pictures"]},"why":{"type":"string"},"mode":{"type":"string","const":"now"}},"required":["group"]})" } };
    in.tool_choice = COMMON_CHAT_TOOL_CHOICE_REQUIRED;  // not lazy, so the whole reply must match
    in.enable_thinking = false;
    auto params = common_chat_templates_apply(tmpls.get(), in);
    check("the template gives a tool grammar", !params.grammar.empty());

    const auto & g = params.grammar;
    check("a listed group goes through", lets_through(g, call("files")));
    check("a listed group that starts another one goes through (doc vs documents2)", lets_through(g, call("doc")) && lets_through(g, call("documents2")));
    check("free text in another input still goes through", lets_through(g, call("pictures", "the user asked for <b>pictures</b>\nand more")));
    if (on) {
        check("ON: a group the tool doesn't list is refused", !lets_through(g, call("documents")));
        check("ON: a listed group with extra words is refused", !lets_through(g, call("files please")));
        const std::string with_mode = "<tool_call>\n<function=use_tools>\n<parameter=group>\nfiles\n</parameter>\n<parameter=mode>\n";
        check("ON: a const input takes only its value", lets_through(g, with_mode + "now\n</parameter>\n</function>\n</tool_call>") &&
                                                        !lets_through(g, with_mode + "later\n</parameter>\n</function>\n</tool_call>"));
    } else {
        check("OFF: any group text goes through, as before", lets_through(g, call("documents")));
    }

    if (argc > 2) {
        llama_backend_init();
        auto mp = llama_model_default_params(); mp.vocab_only = true;
        llama_model * model = llama_model_load_from_file(argv[2], mp);
        check("the vocab loads", model != nullptr);
        if (model) {
            const llama_vocab * vocab = llama_model_get_vocab(model);
            auto special = common_tokenize(vocab, "<tool_call>", false, true);
            auto plain   = common_tokenize(vocab, "<tool_call>", false, false);
            check("<tool_call> is one added token (the one the no-tools ban takes away)", special.size() == 1 && (llama_vocab_get_attr(vocab, special[0]) & (LLAMA_TOKEN_ATTR_CONTROL | LLAMA_TOKEN_ATTR_USER_DEFINED)));
            (void) plain;
            auto other = common_tokenize(vocab, "<|tool_calls_section_begin|>", false, true);
            check("an opener this vocab lacks isn't one token, so nothing else is banned", other.size() != 1);

            // the server's own request reader: the ban is added only on a step with no tools (or tool_choice none)
            server_chat_params opt{};
            opt.use_jinja = true; opt.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;
            opt.tmpls = common_chat_templates_init(nullptr, ss.str());
            auto banned = [&](json body) {
                std::vector<raw_buffer> files; common_chat_session session;
                json out = oaicompat_chat_params_parse(vocab, body, opt, files, session);
                if (!out.contains("logit_bias")) return std::string("none");
                return out.at("logit_bias").dump();
            };
            const json msgs = json::array({ { { "role", "user" }, { "content", "hi" } } });
            const json tools = json::array({ { { "type", "function" }, { "function", { { "name", "use_tools" }, { "parameters", { { "type", "object" }, { "properties", { { "group", { { "type", "string" } } } } } } } } } } });
            const std::string tok = std::to_string(special[0]);
            const auto no_tools = banned({ { "messages", msgs } });
            const auto with_tools = banned({ { "messages", msgs }, { "tools", tools } });
            const auto choice_none = banned({ { "messages", msgs }, { "tools", tools }, { "tool_choice", "none" } });
            const auto kept = banned({ { "messages", msgs }, { "logit_bias", { { "42", -5 } } } });
            printf("  no tools: %s | tools: %s | tool_choice none: %s | own bias kept: %s\n", no_tools.c_str(), with_tools.c_str(), choice_none.c_str(), kept.c_str());
            if (on) {
                check("ON: no tools this step: <tool_call> is banned", no_tools == "[[" + tok + ",false]]");
                check("ON: tool_choice none: <tool_call> is banned", choice_none == "[[" + tok + ",false]]");
                check("ON: a step with tools is left alone", with_tools == "none");
                check("ON: the request's own logit_bias is kept beside the ban", kept == "[[42,-5],[" + tok + ",false]]");
            } else {
                check("OFF: nothing is banned", no_tools == "none" && choice_none == "none");
            }
            llama_model_free(model);
        }
        llama_backend_free();
    }
    printf("%d failed\n", fails);
    return fails ? 1 : 0;
}
