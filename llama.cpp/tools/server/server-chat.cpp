#include "server-chat.h"
#include "server-documents.h" // Lamplight 0272
#include "server-common.h"

#include <cstdlib>
#include <cstring>
#include <set>
#include <sstream>

// Lamplight 0172 responses-tools (LLAMA_RESPONSES_ALL_TOOLS=1, off by default):
// stock /v1/responses keeps only "function" tools and drops the rest with a log line, so a client
// that groups tools ("namespace", as Codex does for its connected apps and helper agents) or sends
// "custom" / "local_shell" tools silently loses them, and its history items for them are refused.
// With the key on, those tools become plain functions for the model, a name map rides along with
// the request, and calls go back out in the client's own shape.
bool server_chat_responses_all_tools() {
    const char * e = std::getenv("LLAMA_RESPONSES_ALL_TOOLS");
    return e != nullptr && *e != '\0' && std::strcmp(e, "0") != 0;
}

static json responses_function_tool(json resp_tool) {
    resp_tool.erase("type");
    if (!resp_tool.contains("strict")) {
        resp_tool["strict"] = true;
    }
    return json {
        {"type",     "function"},
        {"function", resp_tool},
    };
}

static std::string responses_flat_name(const std::string & ns, const std::string & name) {
    const bool has_sep = ns.size() >= 2 && ns.compare(ns.size() - 2, 2, "__") == 0;
    return ns + (has_sep ? "" : "__") + name;
}

static std::string responses_unique_name(std::set<std::string> & used, const std::string & want) {
    std::string name = want;
    for (int i = 2; used.count(name); i++) {
        name = want + "_" + std::to_string(i);
    }
    used.insert(name);
    return name;
}

// a "custom" tool takes free text; the model sees a function with one string field, "input"
static json responses_custom_as_function(const json & resp_tool, const std::string & name) {
    std::string desc = json_value(resp_tool, "description", std::string());
    if (resp_tool.contains("format") && resp_tool.at("format").is_object()) {
        const json & fmt = resp_tool.at("format");
        if (json_value(fmt, "type", std::string()) == "grammar" && fmt.contains("definition")) {
            if (!desc.empty()) {
                desc += "\n\n";
            }
            desc += "The input must follow this " + json_value(fmt, "syntax", std::string("grammar")) +
                    " grammar:\n" + json_value(fmt, "definition", std::string());
        }
    }
    return json {
        {"type", "function"},
        {"function", json {
            {"name",        name},
            {"description", desc},
            {"parameters",  json {
                {"type",       "object"},
                {"properties", json { {"input", json { {"type", "string"}, {"description", "The raw input for the tool."} }} }},
                {"required",   json::array({"input"})},
            }},
        }},
    };
}

static json responses_local_shell_as_function(const std::string & name) {
    return json {
        {"type", "function"},
        {"function", json {
            {"name",        name},
            {"description", "Run a command on the user's computer. 'command' is the program and its arguments, one per item."},
            {"parameters",  json {
                {"type",       "object"},
                {"properties", json {
                    {"command",           json { {"type", "array"}, {"items", json { {"type", "string"} }} }},
                    {"working_directory", json { {"type", "string"} }},
                    {"timeout_ms",        json { {"type", "integer"} }},
                }},
                {"required",   json::array({"command"})},
            }},
        }},
    };
}

json server_chat_convert_responses_tools(const json & tools, json * tool_map) {
    if (!tools.is_array()) {
        throw std::invalid_argument("'tools' must be an array of objects");
    }
    const bool all_tools = tool_map != nullptr && server_chat_responses_all_tools();
    if (tool_map != nullptr && !tool_map->is_object()) {
        *tool_map = json::object();
    }

    std::set<std::string> used;
    for (const json & t : tools) {
        if (json_value(t, "type", std::string()) == "function") {
            used.insert(json_value(t, "name", std::string()));
        }
    }

    json chatcmpl_tools = json::array();
    for (const json & resp_tool : tools) {
        const std::string type = json_value(resp_tool, "type", std::string());
        if (type == "function") {
            chatcmpl_tools.push_back(responses_function_tool(resp_tool));
            continue;
        }
        if (!all_tools) {
            // Non-function Responses tools have no Chat Completions equivalent.
            SRV_WRN("unsupported Responses tool type '%s' skipped (LLAMA_RESPONSES_ALL_TOOLS=1 passes namespace, custom and local_shell tools)\n", type.c_str());
            continue;
        }
        if (type == "namespace") {
            const std::string ns = json_value(resp_tool, "name", std::string());
            if (!resp_tool.contains("tools") || !resp_tool.at("tools").is_array()) {
                throw std::invalid_argument("'namespace' tool requires a 'tools' array");
            }
            for (const json & sub : resp_tool.at("tools")) {
                const std::string sub_type = json_value(sub, "type", std::string("function"));
                const std::string sub_name = json_value(sub, "name", std::string());
                if (sub_type != "function" && sub_type != "custom") {
                    SRV_WRN("Responses tool type '%s' in namespace '%s' skipped, it only runs on the provider's servers\n", sub_type.c_str(), ns.c_str());
                    continue;
                }
                const std::string flat = responses_unique_name(used, responses_flat_name(ns, sub_name));
                (*tool_map)[flat] = json {
                    {"kind",      sub_type == "custom" ? "custom" : "function"},
                    {"namespace", ns},
                    {"name",      sub_name},
                };
                if (sub_type == "custom") {
                    chatcmpl_tools.push_back(responses_custom_as_function(sub, flat));
                } else {
                    json f = sub;
                    f["name"] = flat;
                    chatcmpl_tools.push_back(responses_function_tool(f));
                }
            }
        } else if (type == "custom") {
            const std::string name = json_value(resp_tool, "name", std::string());
            const std::string flat = responses_unique_name(used, name);
            (*tool_map)[flat] = json { {"kind", "custom"}, {"name", name} };
            chatcmpl_tools.push_back(responses_custom_as_function(resp_tool, flat));
        } else if (type == "local_shell") {
            const std::string flat = responses_unique_name(used, "local_shell");
            (*tool_map)[flat] = json { {"kind", "local_shell"}, {"name", "local_shell"} };
            chatcmpl_tools.push_back(responses_local_shell_as_function(flat));
        } else {
            // web_search, file_search, code_interpreter, image_generation, computer_use_preview, remote "mcp", ...
            // run on the provider's servers; nothing local can answer them.
            SRV_WRN("Responses tool type '%s' skipped, it only runs on the provider's servers\n", type.c_str());
        }
    }
    return chatcmpl_tools;
}

json server_chat_convert_responses_tools(const json & tools) {
    return server_chat_convert_responses_tools(tools, nullptr);
}

// flat name the model saw for a call the client names by (namespace, name)
static std::string responses_flat_for(const json & tool_map, const std::string & ns, const std::string & name, const std::string & kind) {
    for (const auto & [flat, entry] : tool_map.items()) {
        if (json_value(entry, "namespace", std::string()) == ns &&
            json_value(entry, "name", std::string()) == name &&
            (kind.empty() || json_value(entry, "kind", std::string()) == kind)) {
            return flat;
        }
    }
    return ns.empty() ? name : responses_flat_name(ns, name);
}

json server_chat_resp_tool_call_item(
        const json        & tool_map,
        const std::string & id,
        const std::string & name,
        const std::string & arguments,
        bool                done) {
    const std::string status = done ? "completed" : "in_progress";
    const json * entry = nullptr;
    if (tool_map.is_object() && tool_map.contains(name)) {
        entry = &tool_map.at(name);
    }
    const std::string kind = entry ? json_value(*entry, "kind", std::string("function")) : "function";

    if (kind == "custom" || kind == "local_shell") {
        json args = json::object();
        if (done && !arguments.empty()) {
            try {
                args = json::parse(arguments);
            } catch (const std::exception &) {
                args = json::object();
                if (kind == "custom") {
                    args["input"] = arguments; // not JSON: hand the text over as it is
                }
            }
        }
        if (kind == "custom") {
            json item = {
                {"id",      "ctc_" + id},
                {"type",    "custom_tool_call"},
                {"status",  status},
                {"call_id", "call_" + id},
                {"name",    json_value(*entry, "name", name)},
                {"input",   args.is_object() && args.contains("input") && args.at("input").is_string()
                                ? args.at("input").get<std::string>()
                                : (args.is_object() && args.contains("input") ? args.at("input").dump() : std::string())},
            };
            if (entry->contains("namespace")) {
                item["namespace"] = entry->at("namespace");
            }
            return item;
        }
        json action = {
            {"type",    "exec"},
            {"command", json::array()},
            {"env",     json::object()},
        };
        if (args.is_object()) {
            for (const char * k : { "command", "working_directory", "timeout_ms", "env", "user" }) {
                if (args.contains(k)) {
                    action[k] = args.at(k);
                }
            }
            if (action.at("command").is_string()) {
                action["command"] = json::array({ action.at("command") });
            }
        }
        return json {
            {"id",      "lsh_" + id},
            {"type",    "local_shell_call"},
            {"status",  status},
            {"call_id", "call_" + id},
            {"action",  action},
        };
    }

    json item = {
        {"id",        "fc_" + id},
        {"type",      "function_call"},
        {"status",    status},
        {"arguments", arguments},
        {"call_id",   "call_" + id},
        {"name",      name},
    };
    if (entry && entry->contains("namespace")) {
        item["namespace"] = entry->at("namespace");
        item["name"]      = entry->at("name");
    }
    return item;
}

bool server_chat_resp_tool_streams_arguments(const json & tool_map, const std::string & name) {
    if (!tool_map.is_object() || !tool_map.contains(name)) {
        return true;
    }
    return json_value(tool_map.at(name), "kind", std::string("function")) == "function";
}

json server_chat_convert_responses_to_chatcmpl(const json & response_body) {
    if (!response_body.contains("input")) {
        throw std::invalid_argument("'input' is required");
    }
    if (!json_value(response_body, "previous_response_id", std::string{}).empty()) {
        throw std::invalid_argument("llama.cpp does not support 'previous_response_id'.");
    }

    const json input_value = response_body.at("input");
    json chatcmpl_body = response_body;
    chatcmpl_body.erase("input");
    chatcmpl_body.erase(SERVER_RESP_TOOL_MAP_KEY); // only the server sets it
    std::vector<json> chatcmpl_messages;

    // Lamplight 0172: tools first, so history calls can be matched to the names the model sees
    const bool all_tools = server_chat_responses_all_tools();
    json tool_map = json::object();
    json chatcmpl_tools = json::array();
    if (response_body.contains("tools")) {
        chatcmpl_tools = server_chat_convert_responses_tools(response_body.at("tools"), &tool_map);
    }

    if (response_body.contains("instructions")) {
        chatcmpl_messages.push_back({
            {"role",    "system"},
            {"content", json_value(response_body, "instructions", std::string())},
        });
        chatcmpl_body.erase("instructions");
    }

    if (input_value.is_string()) {
        // #responses_create-input-text_input
        chatcmpl_messages.push_back({
            {"role",    "user"},
            {"content", input_value},
        });
    } else if (input_value.is_array()) {
        // #responses_create-input-input_item_list

        static auto exists_and_is_array = [](const json & j, const char * key) -> bool {
            return j.contains(key) && j.at(key).is_array();
        };
        static auto exists_and_is_string = [](const json & j, const char * key) -> bool {
            return j.contains(key) && j.at(key).is_string();
        };

        for (json item : input_value) {
            bool merge_prev = !chatcmpl_messages.empty() && chatcmpl_messages.back().value("role", "") == "assistant";

            if (exists_and_is_string(item, "content")) {
                // #responses_create-input-input_item_list-input_message-content-text_input
                // Only "Input message" contains item["content"]::string
                // After converting item["content"]::string to item["content"]::array,
                // we can treat "Input message" as sum of "Item-Input message" and "Item-Output message"
                item["content"] = json::array({
                    json {
                        {"text", item.at("content")},
                        {"type", "input_text"}
                    }
                });
            }

            if (exists_and_is_array(item, "content") &&
                exists_and_is_string(item, "role") &&
                (item.at("role") == "user" ||
                    item.at("role") == "system" ||
                    item.at("role") == "developer")
            ) {
                // #responses_create-input-input_item_list-item-input_message
                std::vector<json> chatcmpl_content;

                for (const json & input_item : item.at("content")) {
                    const std::string type = json_value(input_item, "type", std::string());

                    if (type == "input_text") {
                        if (!input_item.contains("text")) {
                            throw std::invalid_argument("'Input text' requires 'text'");
                        }
                        chatcmpl_content.push_back({
                            {"text", input_item.at("text")},
                            {"type", "text"},
                        });
                    } else if (type == "input_image") {
                        // While `detail` is marked as required,
                        // it has default value("auto") and can be omitted.

                        if (!input_item.contains("image_url")) {
                            throw std::invalid_argument("'image_url' is required");
                        }
                        chatcmpl_content.push_back({
                            {"image_url", json {
                                {"url", input_item.at("image_url")}
                            }},
                            {"type", "image_url"},
                        });
                    } else if (type == "input_file" && server_documents_enabled()) {
                        // Lamplight 0272: read as a document (OpenAI chat's file part)
                        json f = json::object();
                        if (input_item.contains("file_data")) { f["file_data"] = input_item.at("file_data"); }
                        if (input_item.contains("filename"))  { f["filename"]  = input_item.at("filename");  }
                        if (input_item.contains("file_id"))   { f["file_id"]   = input_item.at("file_id");   }
                        if (input_item.contains("file_url"))  { f["file_data"] = input_item.at("file_url");  }
                        chatcmpl_content.push_back({{"type", "file"}, {"file", f}});
                    } else if (type == "input_file") {
                        throw std::invalid_argument("'input_file' is not supported by llamacpp at this moment");
                    } else {
                        throw std::invalid_argument("'type' must be one of 'input_text', 'input_image', or 'input_file'");
                    }
                }

                if (item.contains("type")) {
                    item.erase("type");
                }
                if (item.contains("status")) {
                    item.erase("status");
                }
                item["content"] = chatcmpl_content;

                chatcmpl_messages.push_back(item);
            } else if (exists_and_is_string(item, "role") &&
                item.at("role") == "assistant" &&
                exists_and_is_string(item, "type") &&
                item.at("type") == "message"
            ) {
                // #responses_create-input-input_item_list-item-output_message
                auto chatcmpl_content = json::array();

                // Handle both string content and array content
                if (item.contains("content") && item.at("content").is_string()) {
                    // String content - convert to text content part
                    chatcmpl_content.push_back({
                        {"text", item.at("content")},
                        {"type", "text"},
                    });
                } else if (exists_and_is_array(item, "content")) {
                    // Array content - process each item
                    for (const auto & output_text : item.at("content")) {
                        const std::string type = json_value(output_text, "type", std::string());
                        if (type == "output_text" || type == "input_text") {
                            // Accept both output_text and input_text (string content gets converted to input_text)
                            if (!exists_and_is_string(output_text, "text")) {
                                throw std::invalid_argument("'Output text' requires 'text'");
                            }
                            chatcmpl_content.push_back({
                                {"text", output_text.at("text")},
                                {"type", "text"},
                            });
                        } else if (type == "refusal") {
                            if (!exists_and_is_string(output_text, "refusal")) {
                                throw std::invalid_argument("'Refusal' requires 'refusal'");
                            }
                            chatcmpl_content.push_back({
                                {"refusal", output_text.at("refusal")},
                                {"type", "refusal"},
                            });
                        } else {
                            throw std::invalid_argument("'type' must be one of 'output_text' or 'refusal'");
                        }
                    }
                }

                if (merge_prev) {
                    auto & prev_msg = chatcmpl_messages.back();
                    if (!exists_and_is_array(prev_msg, "content")) {
                        prev_msg["content"] = json::array();
                    }
                    auto & prev_content = prev_msg["content"];
                    prev_content.insert(chatcmpl_content);
                } else {
                    item.erase("status");
                    item.erase("type");
                    item["content"] = chatcmpl_content;
                    chatcmpl_messages.push_back(item);
                }
            } else if (exists_and_is_string(item, "arguments") &&
                exists_and_is_string(item, "call_id") &&
                exists_and_is_string(item, "name") &&
                exists_and_is_string(item, "type") &&
                item.at("type") == "function_call"
            ) {
                // #responses_create-input-input_item_list-item-function_tool_call
                std::string fc_name = item.at("name");
                if (all_tools && exists_and_is_string(item, "namespace")) {
                    fc_name = responses_flat_for(tool_map, item.at("namespace"), fc_name, "");
                }
                json tool_call = {
                    {"function", json {
                        {"arguments", item.at("arguments")},
                        {"name",      fc_name},
                    }},
                    {"id",   item.at("call_id")},
                    {"type", "function"},
                };

                if (merge_prev) {
                    auto & prev_msg = chatcmpl_messages.back();
                    if (!exists_and_is_array(prev_msg, "tool_calls")) {
                        prev_msg["tool_calls"] = json::array();
                    }
                    prev_msg["tool_calls"].push_back(tool_call);
                } else {
                    chatcmpl_messages.push_back(json {
                        {"role",       "assistant"},
                        {"tool_calls", json::array({tool_call})}
                    });
                }
            } else if (all_tools &&
                exists_and_is_string(item, "type") &&
                ((item.at("type") == "custom_tool_call" && exists_and_is_string(item, "name") && exists_and_is_string(item, "input")) ||
                 (item.at("type") == "local_shell_call" && item.contains("action") && item.at("action").is_object())) &&
                (exists_and_is_string(item, "call_id") || exists_and_is_string(item, "id"))
            ) {
                // Lamplight 0172: custom and local_shell calls go back to the model as the function it saw
                const bool is_custom = item.at("type") == "custom_tool_call";
                std::string fc_name;
                json args;
                if (is_custom) {
                    fc_name = responses_flat_for(tool_map, json_value(item, "namespace", std::string()), item.at("name"), "custom");
                    args = json { {"input", item.at("input")} };
                } else {
                    fc_name = "local_shell";
                    for (const auto & [flat, entry] : tool_map.items()) {
                        if (json_value(entry, "kind", std::string()) == "local_shell") {
                            fc_name = flat;
                        }
                    }
                    args = item.at("action");
                    args.erase("type");
                }
                json tool_call = {
                    {"function", json {
                        {"arguments", args.dump()},
                        {"name",      fc_name},
                    }},
                    {"id",   exists_and_is_string(item, "call_id") ? item.at("call_id") : item.at("id")},
                    {"type", "function"},
                };
                if (merge_prev) {
                    auto & prev_msg = chatcmpl_messages.back();
                    if (!exists_and_is_array(prev_msg, "tool_calls")) {
                        prev_msg["tool_calls"] = json::array();
                    }
                    prev_msg["tool_calls"].push_back(tool_call);
                } else {
                    chatcmpl_messages.push_back(json {
                        {"role",       "assistant"},
                        {"tool_calls", json::array({tool_call})}
                    });
                }
            } else if (all_tools &&
                exists_and_is_string(item, "type") &&
                (item.at("type") == "custom_tool_call_output" || item.at("type") == "local_shell_call_output") &&
                !exists_and_is_string(item, "call_id") && exists_and_is_string(item, "id") &&
                (exists_and_is_string(item, "output") || exists_and_is_array(item, "output"))
            ) {
                // local_shell_call_output names its call by "id"
                item["call_id"] = item.at("id");
                item["type"] = "function_call_output";
                chatcmpl_messages.push_back(json {
                    {"content",      item.at("output")},
                    {"role",         "tool"},
                    {"tool_call_id", item.at("call_id")},
                });
            } else if (exists_and_is_string(item, "call_id") &&
                (exists_and_is_string(item, "output") || exists_and_is_array(item, "output")) &&
                exists_and_is_string(item, "type") &&
                (item.at("type") == "function_call_output" ||
                 (all_tools && (item.at("type") == "custom_tool_call_output" || item.at("type") == "local_shell_call_output")))
            ) {
                // #responses_create-input-input_item_list-item-function_tool_call_output
                if (item.at("output").is_string()) {
                    chatcmpl_messages.push_back(json {
                        {"content",      item.at("output")},
                        {"role",         "tool"},
                        {"tool_call_id", item.at("call_id")},
                    });
                } else {
                    json chatcmpl_outputs = item.at("output");
                    for (json & chatcmpl_output : chatcmpl_outputs) {
                        if (!chatcmpl_output.contains("type")) {
                            throw std::invalid_argument("Output of tool call missing 'type' field");
                        }
                        const auto type = chatcmpl_output.at("type");
                        if (type != "input_text" && type != "input_image") {
                            throw std::invalid_argument("Output of tool call should be 'Input text' or 'Input image'");
                        }
                        if (type == "input_text") {
                            chatcmpl_output["type"] = "text";
                        } else if (type == "input_image") {
                            if (!chatcmpl_output.contains("image_url")) {
                                throw std::invalid_argument("'image_url' is required");
                            }
                            chatcmpl_output["type"] = "image_url";
                            chatcmpl_output["image_url"] = json {
                                {"url", chatcmpl_output.at("image_url")}
                            };
                        }
                    }
                    chatcmpl_messages.push_back(json {
                        {"content",      chatcmpl_outputs},
                        {"role",         "tool"},
                        {"tool_call_id", item.at("call_id")},
                    });
                }
            } else if (exists_and_is_array(item, "summary") &&
                exists_and_is_string(item, "type") &&
                item.at("type") == "reasoning") {
                // #responses_create-input-input_item_list-item-reasoning

                if (!exists_and_is_array(item, "content")) {
                    throw std::invalid_argument("item['content'] is not an array");
                }
                if (item.at("content").empty()) {
                    throw std::invalid_argument("item['content'] is empty");
                }
                if (!exists_and_is_string(item.at("content")[0], "text")) {
                    throw std::invalid_argument("item['content']['text'] is not a string");
                }

                if (merge_prev) {
                    auto & prev_msg = chatcmpl_messages.back();
                    prev_msg["reasoning_content"] = item.at("content")[0].at("text");
                } else {
                    chatcmpl_messages.push_back(json {
                        {"role", "assistant"},
                        {"content", json::array()},
                        {"reasoning_content", item.at("content")[0].at("text")},
                    });
                }
            } else {
                throw std::invalid_argument("Cannot determine type of 'item'");
            }
        }
    } else {
        throw std::invalid_argument("'input' must be a string or array of objects");
    }

    chatcmpl_body["messages"] = chatcmpl_messages;

    if (response_body.contains("tools")) {
        chatcmpl_body.erase("tools");
        if (!chatcmpl_tools.empty()) {
            chatcmpl_body["tools"] = chatcmpl_tools;
        }
        if (!tool_map.empty()) {
            chatcmpl_body[SERVER_RESP_TOOL_MAP_KEY] = tool_map;
        }
    }

    if (response_body.contains("max_output_tokens")) {
        chatcmpl_body.erase("max_output_tokens");
        chatcmpl_body["max_tokens"] = response_body["max_output_tokens"];
    }

    if (response_body.contains("reasoning")) {
        // Only "effort" is handled so far
        const json & reasoning = response_body.at("reasoning");
        if (reasoning.contains("effort")) {
            chatcmpl_body["reasoning_effort"] = reasoning.at("effort");
        }
        chatcmpl_body.erase("reasoning");
    }

    if (response_body.contains("text")) {
        const json & text = response_body.at("text");
        if (!text.is_object()) {
            throw std::invalid_argument("'text' must be an object");
        }

        chatcmpl_body.erase("text");
        if (text.contains("format")) {
            const json & format = text.at("format");
            if (!format.is_object()) {
                throw std::invalid_argument("'text.format' must be an object");
            }

            const std::string type = json_value(format, "type", std::string());
            if (type == "json_schema") {
                chatcmpl_body["response_format"] = {
                    {"type", "json_schema"},
                    {"json_schema", format},
                };
                chatcmpl_body["response_format"]["json_schema"].erase("type");
            } else if (type == "json_object" || type == "text") {
                chatcmpl_body["response_format"] = format;
            } else if (!type.empty()) {
                throw std::invalid_argument("'text.format.type' must be one of 'text', 'json_object', or 'json_schema'");
            }
        }
    }

    // llama.cpp params (e.g. seed, min_p) go under extra_params and are merged into the converted body
    if (response_body.contains("extra_params")) {
        chatcmpl_body.erase("extra_params");
        if (response_body.at("extra_params").is_object()) {
            for (const auto & [key, value] : response_body.at("extra_params").items()) {
                chatcmpl_body[key] = value;
            }
        }
    }

    return chatcmpl_body;
}

// Lamplight 0272: an Anthropic document block as an OpenAI chat file part's "file" object
static json anthropic_document_file(const json & block) {
    json source = json_value(block, "source", json::object());
    std::string source_type = json_value(source, "type", std::string());
    json f = {
        {"filename", json_value(block, "title", std::string())},
        {"context",  json_value(block, "context", std::string())},
    };
    if (source_type == "base64") {
        f["file_data"]  = json_value(source, "data", std::string());
        f["media_type"] = json_value(source, "media_type", std::string());
    } else if (source_type == "text") {
        f["text"]       = json_value(source, "data", std::string());
        f["media_type"] = json_value(source, "media_type", std::string("text/plain"));
    } else if (source_type == "content") {
        // the client's own blocks: their text, as the document
        std::string text;
        for (const auto & b : json_value(source, "content", json::array())) {
            if (json_value(b, "type", std::string()) == "text") {
                text += json_value(b, "text", std::string());
                text += "\n";
            }
        }
        f["text"] = text;
    } else {
        throw std::invalid_argument("document source type '" + source_type + "': only base64, text and content are read here");
    }
    if (block.contains("pages") && block.at("pages").is_string()) {
        f["pages"] = block.at("pages");
    }
    return f;
}

// Edits the cch section of an "x-anthropic-billing-header" system prompt.
// Does nothing to any other prompt.
//
// This is a claude message with a "cch=ef01a" attribute that breaks prefix caching.
// The cch stamp is a whitebox end-to-end integrity hint. It's not meaningful as a
// system prompt data, particularly to llama.cpp, but its presence means the prefix
// cache will not get past it: It changes on each request.
//
// Reference: https://github.com/ggml-org/llama.cpp/pull/21793
// Example header:
// ```
// x-anthropic-billing-header: cc_version=2.1.101.e51; cc_entrypoint=cli; cch=a5145;You are Claude Code, Anthropic's official CLI for Claude.
//                                                                            ^^^^^
// ```
static void normalize_anthropic_billing_header(std::string & system_text) {
    if (system_text.rfind("x-anthropic-billing-header:", 0) != 0) {
        return;
    }

    const size_t header_prefix_length = strlen("x-anthropic-billing-header:");
    const size_t cch_length = 5;
    const size_t index_cch = system_text.find("cch=", header_prefix_length);
    if (index_cch == std::string::npos) {
        return;
    }

    const size_t index_replace = index_cch + 4;
    if (index_replace + cch_length < system_text.length() && system_text[index_replace + cch_length] == ';') {
        for (size_t i = 0; i < cch_length; ++i) {
            system_text[index_replace + i] = 'f';
        }
    } else {
        LOG_ERR("anthropic string not as expected: %s", system_text.c_str());
    }
}

json server_chat_convert_anthropic_to_oai(const json & body) {
    json oai_body;

    // Convert system prompt
    json oai_messages = json::array();
    auto system_param = json_value(body, "system", json());
    if (!system_param.is_null()) {
        std::string system_content;

        if (system_param.is_string()) {
            system_content = system_param.get<std::string>();
            normalize_anthropic_billing_header(system_content);
        } else if (system_param.is_array()) {
            for (const auto & block : system_param) {
                if (json_value(block, "type", std::string()) == "text") {
                    auto system_text = json_value(block, "text", std::string());
                    normalize_anthropic_billing_header(system_text);
                    system_content += system_text;
                }
            }
        }

        oai_messages.push_back({
            {"role", "system"},
            {"content", system_content}
        });
    }

    // Convert messages
    if (!body.contains("messages")) {
        throw std::runtime_error("'messages' is required");
    }
    const json & messages = body.at("messages");
    if (messages.is_array()) {
        for (const auto & msg : messages) {
            std::string role = json_value(msg, "role", std::string());

            if (!msg.contains("content")) {
                if (role == "assistant") {
                    continue;
                }
                oai_messages.push_back(msg);
                continue;
            }

            const json & content = msg.at("content");

            if (content.is_string()) {
                oai_messages.push_back(msg);
                continue;
            }

            if (!content.is_array()) {
                oai_messages.push_back(msg);
                continue;
            }

            json tool_calls = json::array();
            json converted_content = json::array();
            json tool_results = json::array();
            std::string reasoning_content;
            bool has_tool_calls = false;

            for (const auto & block : content) {
                std::string type = json_value(block, "type", std::string());

                if (type == "text") {
                    converted_content.push_back({{"type", "text"}, {"text", json_value(block, "text", std::string())}});
                } else if (type == "thinking") {
                    reasoning_content += json_value(block, "thinking", std::string());
                } else if (type == "image") {
                    json source = json_value(block, "source", json::object());
                    std::string source_type = json_value(source, "type", std::string());

                    if (source_type == "base64") {
                        std::string media_type = json_value(source, "media_type", std::string("image/jpeg"));
                        std::string data = json_value(source, "data", std::string());
                        std::ostringstream ss;
                        ss << "data:" << media_type << ";base64," << data;

                        converted_content.push_back({
                            {"type", "image_url"},
                            {"image_url", {
                                {"url", ss.str()}
                            }}
                        });
                    } else if (source_type == "url") {
                        std::string url = json_value(source, "url", std::string());
                        converted_content.push_back({
                            {"type", "image_url"},
                            {"image_url", {
                                {"url", url}
                            }}
                        });
                    }
                } else if (type == "document" && server_documents_enabled()) {
                    // Lamplight 0272: Anthropic's document block, read as a document (OpenAI chat's file part)
                    converted_content.push_back({{"type", "file"}, {"file", anthropic_document_file(block)}});
                } else if (type == "tool_use") {
                    tool_calls.push_back({
                        {"id", json_value(block, "id", std::string())},
                        {"type", "function"},
                        {"function", {
                            {"name", json_value(block, "name", std::string())},
                            {"arguments", json_value(block, "input", json::object()).dump()}
                        }}
                    });
                    has_tool_calls = true;
                } else if (type == "tool_result") {
                    std::string tool_use_id = json_value(block, "tool_use_id", std::string());

                    auto result_content = json_value(block, "content", json());
                    if (result_content.is_string()) {
                        tool_results.push_back({
                            {"role", "tool"},
                            {"tool_call_id", tool_use_id},
                            {"content", result_content.get<std::string>()}
                        });
                    } else if (result_content.is_array()) {
                        // Single-pass: build both text and content_parts, decide format at the end
                        std::string result_text;
                        json content_parts = json::array();
                        bool keep_parts = false; // images or tool references

                        for (const auto & c : result_content) {
                            std::string c_type = json_value(c, "type", std::string());
                            if (c_type == "text") {
                                std::string text = json_value(c, "text", std::string());
                                result_text += text;
                                content_parts.push_back({
                                    {"type", "text"},
                                    {"text", text}
                                });
                            } else if (c_type == "image") {
                                keep_parts = true;
                                json source = json_value(c, "source", json::object());
                                std::string source_type = json_value(source, "type", std::string());
                                if (source_type == "base64") {
                                    std::string media_type = json_value(source, "media_type", std::string("image/jpeg"));
                                    std::string data = json_value(source, "data", std::string());
                                    std::string url = "data:" + media_type + ";base64," + data;
                                    content_parts.push_back({
                                        {"type", "image_url"},
                                        {"image_url", {{"url", url}}}
                                    });
                                } else if (source_type == "url") {
                                    content_parts.push_back({
                                        {"type", "image_url"},
                                        {"image_url", {{"url", json_value(source, "url", std::string())}}}
                                    });
                                }
                            } else if (c_type == "document" && server_documents_enabled()) {
                                // Lamplight 0272: a tool's document (Claude Code reading a PDF), as its text
                                const std::string text = server_file_part_text(anthropic_document_file(c));
                                result_text += text;
                                content_parts.push_back({
                                    {"type", "text"},
                                    {"text", text}
                                });
                            } else if (c_type == "tool_reference") {
                                // tool search result naming a deferred tool
                                keep_parts = true;
                                content_parts.push_back({
                                    {"type", "tool_reference"},
                                    {"name", json_value(c, "tool_name", std::string())}
                                });
                            }
                        }

                        if (!keep_parts) {
                            // Text-only: collapse to a plain string for maximum compatibility
                            tool_results.push_back({
                                {"role", "tool"},
                                {"tool_call_id", tool_use_id},
                                {"content", result_text}
                            });
                        } else {
                            // images or tool references: keep array content parts
                            tool_results.push_back({
                                {"role", "tool"},
                                {"tool_call_id", tool_use_id},
                                {"content", content_parts}
                            });
                        }
                    } else {
                        tool_results.push_back({
                            {"role", "tool"},
                            {"tool_call_id", tool_use_id},
                            {"content", ""}
                        });
                    }
                }
            }

            if (!converted_content.empty() || has_tool_calls || !reasoning_content.empty()) {
                json new_msg = {{"role", role}};
                if (converted_content.size() == 1 && json_value(converted_content[0], "type", std::string()) == "text") {
                    new_msg["content"] = converted_content[0].at("text");
                } else if (!converted_content.empty()) {
                    new_msg["content"] = converted_content;
                } else if (has_tool_calls || !reasoning_content.empty()) {
                    new_msg["content"] = "";
                }
                if (!tool_calls.empty()) {
                    new_msg["tool_calls"] = tool_calls;
                }
                if (!reasoning_content.empty()) {
                    new_msg["reasoning_content"] = reasoning_content;
                }
                oai_messages.push_back(new_msg);
            }

            for (const auto & tool_msg : tool_results) {
                oai_messages.push_back(tool_msg);
            }
        }
    }

    oai_body["messages"] = oai_messages;

    // Convert tools
    if (body.contains("tools")) {
        const json & tools = body.at("tools");
        if (tools.is_array()) {
            json oai_tools = json::array();
            for (const auto & tool : tools) {
                oai_tools.push_back({
                    {"type", "function"},
                    {"function", {
                        {"name", json_value(tool, "name", std::string())},
                        {"description", json_value(tool, "description", std::string())},
                        {"parameters", tool.contains("input_schema") ? tool.at("input_schema") : json::object()}
                    }}
                });
                if (tool.contains("defer_loading")) {
                    oai_tools.back()["defer_loading"] = tool.at("defer_loading");
                }
            }
            oai_body["tools"] = oai_tools;
        }
    }

    // Convert tool_choice
    if (body.contains("tool_choice")) {
        const json & tc = body.at("tool_choice");
        if (tc.is_object()) {
            std::string type = json_value(tc, "type", std::string());
            if (type == "auto") {
                oai_body["tool_choice"] = "auto";
            } else if (type == "any" || type == "tool") {
                oai_body["tool_choice"] = "required";
            }
        }
    }

    // Convert stop_sequences to stop
    if (body.contains("stop_sequences")) {
        oai_body["stop"] = body.at("stop_sequences");
    }

    // Handle max_tokens (required in Anthropic, but we're permissive)
    if (body.contains("max_tokens")) {
        oai_body["max_tokens"] = body.at("max_tokens");
    } else {
        oai_body["max_tokens"] = 4096;
    }

    // Pass through common params
    for (const auto & key : {"temperature", "top_p", "top_k", "stream", "chat_template_kwargs", "id_slot"}) {
        if (body.contains(key)) {
            oai_body[key] = body.at(key);
        }
    }

    // Handle Anthropic-specific thinking param
    if (body.contains("thinking")) {
        json thinking = json_value(body, "thinking", json::object());
        std::string thinking_type = json_value(thinking, "type", std::string());
        if (thinking_type == "enabled") {
            int budget_tokens = json_value(thinking, "budget_tokens", 10000);
            oai_body["thinking_budget_tokens"] = budget_tokens;
        }
    }

    // Handle Anthropic-specific output_config param
    if (body.contains("output_config")) {
        json output_config = json_value(body, "output_config", json::object());
        std::string effort = json_value(output_config, "effort", std::string());
        if (!effort.empty()) {
            oai_body["reasoning_effort"] = effort;
        }
    }

    // Handle Anthropic-specific metadata param
    if (body.contains("metadata")) {
        json metadata = json_value(body, "metadata", json::object());
        std::string user_id = json_value(metadata, "user_id", std::string());
        if (!user_id.empty()) {
            oai_body["__metadata_user_id"] = user_id;
        }
    }

    // llama.cpp params (e.g. seed, min_p) go under extra_params and are merged into the converted body
    if (body.contains("extra_params") && body.at("extra_params").is_object()) {
        for (const auto & [key, value] : body.at("extra_params").items()) {
            oai_body[key] = value;
        }
    }

    return oai_body;
}

json server_chat_msg_diff_to_json_oaicompat(const common_chat_msg_diff & diff) {
    json delta = json::object();
    if (!diff.reasoning_content_delta.empty()) {
        delta["reasoning_content"] = diff.reasoning_content_delta;
    }
    if (!diff.content_delta.empty()) {
        delta["content"] = diff.content_delta;
    }
    if (diff.tool_call_index != std::string::npos) {
        json tool_call;
        tool_call["index"] = diff.tool_call_index;
        if (!diff.tool_call_delta.id.empty()) {
            tool_call["id"]   = diff.tool_call_delta.id;
            tool_call["type"] = "function";
        }
        if (!diff.tool_call_delta.name.empty() || !diff.tool_call_delta.arguments.empty()) {
            json function = json::object();
            if (!diff.tool_call_delta.name.empty()) {
                function["name"] = diff.tool_call_delta.name;
            }
            if (!diff.tool_call_delta.arguments.empty()) {
                function["arguments"] = diff.tool_call_delta.arguments;
            }
            tool_call["function"] = function;
        }
        delta["tool_calls"] = json::array({ tool_call });
    }
    return delta;
}

json convert_transcriptions_to_chatcmpl(
        const json & inp_body,
        const common_chat_templates * tmpls,
        const std::map<std::string, uploaded_file> & in_files,
        std::vector<raw_buffer> & out_files) {
    // TODO @ngxson : this function may need to be improved in the future
    // handle input files
    out_files.clear();
    auto it = in_files.find("file");
    if (it != in_files.end()) {
        out_files.push_back(it->second.data);
    } else {
        throw std::invalid_argument("No input file found for transcription");
    }

    // handle input data
    std::string prompt          = json_value(inp_body, "prompt", std::string());
    std::string language        = json_value(inp_body, "language", std::string());
    std::string response_format = json_value(inp_body, "response_format", std::string("json"));
    if (response_format != "json") {
        throw std::invalid_argument("Only 'json' response_format is supported for transcription");
    }
    const common_chat_prompt_preset preset = common_chat_get_asr_prompt(tmpls, language);
    if (prompt.empty()) {
        prompt = preset.user;
    }
    if (!language.empty() && !preset.has_language) {
        prompt += string_format(" (language: %s)", language.c_str());
    }
    prompt += get_media_marker();

    json messages = json::array();
    if (!preset.system.empty()) {
        messages.push_back({{"role", "system"}, {"content", preset.system}});
    }
    messages.push_back({{"role", "user"}, {"content", prompt}});

    json chatcmpl_body = inp_body; // copy all fields
    chatcmpl_body["messages"] = messages;

    // because input from form-data, everything is string, we need to correct the types here
    std::string stream = json_value(inp_body, "stream", std::string("false"));
    chatcmpl_body["stream"] = stream == "true";

    if (inp_body.contains("max_tokens")) {
        std::string inp = inp_body["max_tokens"].get<std::string>();
        chatcmpl_body["max_tokens"] = std::stoul(inp);
    }

    if (inp_body.contains("temperature")) {
        std::string inp = inp_body["temperature"].get<std::string>();
        chatcmpl_body["temperature"] = std::stof(inp);
    }

    return chatcmpl_body;
}

json convert_speech_to_tts(const json & inp_body) {
    json tts_body = inp_body; // copy all fields

    // a custom voice is given as {"id": "..."}
    if (inp_body.contains("voice") && inp_body.at("voice").is_object()) {
        tts_body["voice"] = json_value(inp_body.at("voice"), "id", std::string());
    }

    // the default of the OpenAI API is mp3, we have no encoder for it
    const std::string response_format = json_value(inp_body, "response_format", std::string("wav"));
    if (response_format == "pcm") {
        tts_body["response_format"] = "pcm16"; // "pcm" is float32 in /tts
    } else if (response_format == "wav") {
        tts_body["response_format"] = "wav";
    } else {
        throw std::invalid_argument("Only 'wav' and 'pcm' response_format are supported for speech");
    }

    const std::string stream_format = json_value(inp_body, "stream_format", std::string());
    if (stream_format == "audio") {
        tts_body["stream"] = true;
    } else if (!stream_format.empty()) {
        throw std::invalid_argument("Only 'audio' stream_format is supported for speech");
    }

    if (json_value(inp_body, "speed", 1.0) != 1.0) {
        throw std::invalid_argument("'speed' is not supported for speech");
    }

    if (!json_value(inp_body, "instructions", std::string()).empty()) {
        SRV_WRN("%s", "'instructions' is not supported for speech and is ignored\n");
    }

    return tts_body;
}

llama_tokens server_chat_get_asr_prompt(const llama_model * model) {
    const char * src = llama_model_chat_template(model, "asr");
    if (src == nullptr) {
        return {};
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const llama_token bos = llama_vocab_bos(vocab);
    const common_chat_template tmpl(src, bos == LLAMA_TOKEN_NULL ? "" : common_token_to_piece(vocab, bos, true), "");
    jinja::context ctx(tmpl.source());
    jinja::global_from_json(ctx, json {
        {"bos_token",             tmpl.bos_token()},
        {"messages",              json::array()},
        {"add_generation_prompt", true},
    }, false);
    jinja::runtime runtime(ctx);
    const std::string prompt = jinja::runtime::gather_string_parts(runtime.execute(tmpl.prog))->as_string().str();
    return common_tokenize(vocab, prompt, false, true);
}
