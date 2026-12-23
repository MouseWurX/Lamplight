// Chat conversion functions for server (Responses API, Anthropic API, OAI streaming diffs)

#pragma once

#include "chat.h"
#include "server-common.h"
#include "server-http.h"

#include "json.h"

// Convert OpenAI Responses API format to OpenAI Chat Completions API format
json server_chat_convert_responses_to_chatcmpl(const json & body);

// Convert OpenAI Responses API tools to OpenAI Chat Completions API tools, non-function tools are skipped
json server_chat_convert_responses_tools(const json & tools);

// Lamplight 0172 responses-tools: with LLAMA_RESPONSES_ALL_TOOLS=1, "namespace", "custom" and "local_shell"
// tools become functions too; tool_map gets one entry per renamed tool (name the model sees -> client's shape).
// Hosted-only tools (web_search, file_search, ...) are still skipped with a log line.
#define SERVER_RESP_TOOL_MAP_KEY "__lamplight_resp_tools"
bool server_chat_responses_all_tools();
json server_chat_convert_responses_tools(const json & tools, json * tool_map);

// One Responses output item for a tool call, in the client's own shape when tool_map knows the name
// (function_call with "namespace", custom_tool_call or local_shell_call); a plain function_call otherwise.
json server_chat_resp_tool_call_item(
        const json        & tool_map,
        const std::string & id,
        const std::string & name,
        const std::string & arguments,
        bool                done);

// false for custom and local_shell calls, whose JSON argument pieces mean nothing to the client
bool server_chat_resp_tool_streams_arguments(const json & tool_map, const std::string & name);

// Convert Anthropic Messages API format to OpenAI Chat Completions API format
json server_chat_convert_anthropic_to_oai(const json & body);

// convert OpenAI transcriptions API format to OpenAI Chat Completions API format
json convert_transcriptions_to_chatcmpl(
    const json & body,
    const common_chat_templates * tmpls,
    const std::map<std::string, uploaded_file> & in_files,
    std::vector<raw_buffer> & out_files);

// convert OpenAI speech API format to the /tts format
json convert_speech_to_tts(const json & body);

// prompt of the "asr" chat template, live ASR models (e.g. LFM3-Audio live ASR) transcribe with it
// empty if the model has no such template, throws on a template error
llama_tokens server_chat_get_asr_prompt(const llama_model * model);

json server_chat_msg_diff_to_json_oaicompat(const common_chat_msg_diff & diff);
