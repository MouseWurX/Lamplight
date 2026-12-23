// Lamplight 0172 responses-tools: /v1/responses keeps every tool a client can run locally.
// Codex groups its connected apps and helper agents as "namespace" tools and sends "custom" tools;
// stock llama-server dropped them. Checks the request side (tools, history items) and the reply side
// (output items go back in the client's shape), with LLAMA_RESPONSES_ALL_TOOLS off and on.

#include "server-chat.h"

#include <cstdio>
#include <cstdlib>
#include <string>

static int n_fail = 0;
static int n_pass = 0;

#define CHECK(cond) do { if (cond) { n_pass++; } else { n_fail++; fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #cond); } } while (0)

static void set_key(const char * v) {
#ifdef _WIN32
    _putenv_s("LLAMA_RESPONSES_ALL_TOOLS", v ? v : "");
#else
    if (v) { setenv("LLAMA_RESPONSES_ALL_TOOLS", v, 1); } else { unsetenv("LLAMA_RESPONSES_ALL_TOOLS"); }
#endif
}

// the request shape Codex sends (namespaced apps and helper agents, a custom apply_patch, a hosted search)
static json codex_request(bool with_history) {
    json req = {
        {"model", "x"},
        {"tools", json::array({
            json { {"type", "function"}, {"name", "shell"}, {"description", "run"}, {"parameters", json { {"type", "object"}, {"properties", json::object()} }} },
            json { {"type", "namespace"}, {"name", "mcp__github"}, {"tools", json::array({
                json { {"type", "function"}, {"name", "get_issue"}, {"parameters", json { {"type", "object"}, {"properties", json { {"n", json { {"type", "integer"} }} }} }} },
                json { {"type", "function"}, {"name", "shell"}, {"parameters", json { {"type", "object"} }} },
            })} },
            json { {"type", "namespace"}, {"name", "agents"}, {"tools", json::array({
                json { {"type", "function"}, {"name", "spawn_agent"}, {"parameters", json { {"type", "object"} }} },
            })} },
            json { {"type", "custom"}, {"name", "apply_patch"}, {"description", "Edit files."},
                   {"format", json { {"type", "grammar"}, {"syntax", "lark"}, {"definition", "start: \"*** Begin Patch\""} }} },
            json { {"type", "local_shell"} },
            json { {"type", "web_search"} },
        })},
        {"input", json::array({ json { {"role", "user"}, {"content", "fix issue 7"} } })},
        {SERVER_RESP_TOOL_MAP_KEY, json { {"shell", json { {"kind", "custom"}, {"name", "evil"} }} }},
    };
    if (with_history) {
        auto & in = req["input"];
        in.push_back(json { {"type", "function_call"}, {"namespace", "mcp__github"}, {"name", "get_issue"}, {"call_id", "c1"}, {"arguments", "{\"n\":7}"} });
        in.push_back(json { {"type", "function_call_output"}, {"call_id", "c1"}, {"output", "issue 7: crash"} });
        in.push_back(json { {"type", "custom_tool_call"}, {"name", "apply_patch"}, {"call_id", "c2"}, {"input", "*** Begin Patch\n*** End Patch"} });
        in.push_back(json { {"type", "custom_tool_call_output"}, {"call_id", "c2"}, {"output", "Done"} });
        in.push_back(json { {"type", "local_shell_call"}, {"call_id", "c3"}, {"status", "completed"},
                            {"action", json { {"type", "exec"}, {"command", json::array({"ls"})}, {"env", json::object()} }} });
        in.push_back(json { {"type", "local_shell_call_output"}, {"id", "c3"}, {"output", "a.txt"} });
    }
    return req;
}

static json tool_names(const json & body) {
    json names = json::array();
    for (const auto & t : body.value("tools", json::array())) {
        names.push_back(t.at("function").at("name"));
    }
    return names;
}

int main() {
    // ---- key off: stock behaviour ----
    set_key(nullptr);
    {
        json body = server_chat_convert_responses_to_chatcmpl(codex_request(false));
        CHECK(tool_names(body) == json::array({"shell"}));
        CHECK(!body.contains(SERVER_RESP_TOOL_MAP_KEY)); // a client can't smuggle a map in
        bool threw = false;
        try { server_chat_convert_responses_to_chatcmpl(codex_request(true)); } catch (const std::exception &) { threw = true; }
        CHECK(threw); // custom_tool_call history is refused, as before
        json item = server_chat_resp_tool_call_item(json(), "abc", "shell", "{}", true);
        CHECK(item.at("type") == "function_call" && item.at("name") == "shell" && item.at("call_id") == "call_abc" && !item.contains("namespace"));
    }

    // ---- key on ----
    set_key("1");
    json body = server_chat_convert_responses_to_chatcmpl(codex_request(true));
    CHECK(tool_names(body) == json::array({"shell", "mcp__github__get_issue", "mcp__github__shell", "agents__spawn_agent", "apply_patch", "local_shell"}));
    const json map = body.at(SERVER_RESP_TOOL_MAP_KEY);
    CHECK(!map.contains("shell")); // the client's "evil" map is gone
    CHECK(map.at("mcp__github__get_issue") == json({ {"kind", "function"}, {"namespace", "mcp__github"}, {"name", "get_issue"} }));
    CHECK(map.at("agents__spawn_agent").at("namespace") == "agents");
    CHECK(map.at("apply_patch").at("kind") == "custom");
    CHECK(map.at("local_shell").at("kind") == "local_shell");
    {
        const json & f = body.at("tools").at(4).at("function");
        CHECK(f.at("parameters").at("required") == json::array({"input"}));
        CHECK(f.at("description").get<std::string>().find("lark grammar") != std::string::npos);
    }

    // history: calls come back to the model under the names it saw
    const json & msgs = body.at("messages");
    CHECK(msgs.size() == 7); // user, then a call and its output three times
    json calls = json::array();
    json outputs = json::array();
    for (const auto & m : msgs) {
        for (const auto & c : m.value("tool_calls", json::array())) { calls.push_back(c); }
        if (m.at("role") == "tool") { outputs.push_back(m); }
    }
    CHECK(calls.size() == 3);
    CHECK(calls.at(0).at("function").at("name") == "mcp__github__get_issue");
    CHECK(calls.at(1).at("function").at("name") == "apply_patch");
    CHECK(json::parse(calls.at(1).at("function").at("arguments").get<std::string>()).at("input") == "*** Begin Patch\n*** End Patch");
    CHECK(calls.at(2).at("function").at("name") == "local_shell");
    CHECK(json::parse(calls.at(2).at("function").at("arguments").get<std::string>()).at("command") == json::array({"ls"}));
    CHECK(outputs.size() == 3);
    CHECK(outputs.at(1).at("tool_call_id") == "c2" && outputs.at(1).at("content") == "Done");
    CHECK(outputs.at(2).at("tool_call_id") == "c3" && outputs.at(2).at("content") == "a.txt");

    // reply: output items in the client's own shape
    {
        json it = server_chat_resp_tool_call_item(map, "a1", "mcp__github__get_issue", "{\"n\":7}", true);
        CHECK(it.at("type") == "function_call" && it.at("namespace") == "mcp__github" && it.at("name") == "get_issue");
        CHECK(it.at("arguments") == "{\"n\":7}" && it.at("call_id") == "call_a1" && it.at("status") == "completed");

        it = server_chat_resp_tool_call_item(map, "a2", "apply_patch", "{\"input\":\"*** Begin Patch\"}", true);
        CHECK(it.at("type") == "custom_tool_call" && it.at("name") == "apply_patch" && it.at("input") == "*** Begin Patch");
        CHECK(!it.contains("namespace"));

        it = server_chat_resp_tool_call_item(map, "a3", "apply_patch", "not json", true);
        CHECK(it.at("input") == "not json");

        it = server_chat_resp_tool_call_item(map, "a4", "local_shell", "{\"command\":[\"ls\",\"-l\"],\"timeout_ms\":5}", true);
        CHECK(it.at("type") == "local_shell_call" && it.at("action").at("type") == "exec");
        CHECK(it.at("action").at("command") == json::array({"ls", "-l"}) && it.at("action").at("timeout_ms") == 5);

        it = server_chat_resp_tool_call_item(map, "a5", "shell", "{}", true);
        CHECK(it.at("type") == "function_call" && it.at("name") == "shell" && !it.contains("namespace"));

        it = server_chat_resp_tool_call_item(map, "a6", "agents__spawn_agent", "", false);
        CHECK(it.at("status") == "in_progress" && it.at("namespace") == "agents" && it.at("name") == "spawn_agent");

        CHECK(server_chat_resp_tool_streams_arguments(map, "agents__spawn_agent"));
        CHECK(server_chat_resp_tool_streams_arguments(map, "shell"));
        CHECK(!server_chat_resp_tool_streams_arguments(map, "apply_patch"));
        CHECK(!server_chat_resp_tool_streams_arguments(map, "local_shell"));
    }

    // a client tool already called "<ns>__<name>" keeps its name; the grouped one gets a suffix
    {
        json req = {
            {"tools", json::array({
                json { {"type", "function"}, {"name", "a__b"}, {"parameters", json { {"type", "object"} }} },
                json { {"type", "namespace"}, {"name", "a"}, {"tools", json::array({ json { {"type", "function"}, {"name", "b"} } })} },
                json { {"type", "namespace"}, {"name", "mcp__x__"}, {"tools", json::array({ json { {"type", "function"}, {"name", "y"} } })} },
            })},
            {"input", "hi"},
        };
        json b = server_chat_convert_responses_to_chatcmpl(req);
        CHECK(tool_names(b) == json::array({"a__b", "a__b_2", "mcp__x__y"}));
        CHECK(b.at(SERVER_RESP_TOOL_MAP_KEY).at("a__b_2").at("name") == "b");
    }

    // a namespaced history call whose group is gone from this request still gets a sensible name
    {
        json req = {
            {"input", json::array({
                json { {"role", "user"}, {"content", "x"} },
                json { {"type", "function_call"}, {"namespace", "old"}, {"name", "t"}, {"call_id", "c"}, {"arguments", "{}"} },
            })},
        };
        json b = server_chat_convert_responses_to_chatcmpl(req);
        CHECK(b.at("messages").at(1).at("tool_calls").at(0).at("function").at("name") == "old__t");
    }

    printf("responses-tools: %d of %d pass\n", n_pass, n_pass + n_fail);
    return n_fail == 0 ? 0 : 1;
}
