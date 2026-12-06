#include "parsers.h"

#include "log.h"
#include <algorithm>
#include <cstdlib>

void foreach_function(const json & tools, const std::function<void(size_t, const json &)> & fn) {
    for (size_t i = 0; i < tools.size(); i++) {
        const auto & tool = tools[i];
        if (!tool.contains("type") || tool.at("type") != "function" || !tool.contains("function")) {
            LOG_INF("Skipping tool without function: %s", tool.dump(2).c_str());
            continue;
        }
        fn(i, tool);
    }
}

bool common_chat_tool_lock_on() {
    static const bool on = [] { const char * e = getenv("LLAMA_TOOL_LOCK"); return e && e[0] == '1'; }();
    return on;
}

std::vector<std::string> common_chat_string_choices(const common_chat_schema & schema) {
    std::vector<std::string> out;
    if (!common_chat_tool_lock_on()) {
        return out;
    }
    const common_chat_schema * s = &schema;
    for (int hops = 0; s && s->kind() == common_chat_schema::KIND_REF && hops < 8; hops++) {
        s = s->as<common_chat_schema_ref>().target;
    }
    if (!s) {
        return out;
    }
    if (s->kind() == common_chat_schema::KIND_ALL_OF) {
        // {"allOf": [{"type": "string"}, {"enum": [...]}]}: the enum child decides
        for (const auto & child : s->as<common_chat_schema_all_of>().children) {
            auto sub = common_chat_string_choices(*child);
            if (!sub.empty()) {
                return sub;
            }
        }
        return out;
    }
    if (s->kind() == common_chat_schema::KIND_CONST) {
        const auto & v = s->as<common_chat_schema_const>().value;
        if (v.is_string()) {
            out.push_back(v.get<std::string>());
        }
        return out;
    }
    if (s->kind() == common_chat_schema::KIND_ENUM) {
        for (const auto & v : s->as<common_chat_schema_enum>().values) {
            if (!v.is_string()) {
                return {};  // a mixed enum stays free text: the JSON alternatives type it
            }
            const auto str = v.get<std::string>();
            if (str.empty() || str.find('\n') != std::string::npos) {
                return {};  // the raw value ends at a newline, so such a value can't be written raw
            }
            out.push_back(str);
        }
        std::stable_sort(out.begin(), out.end(), [](const std::string & a, const std::string & b) { return a.size() > b.size(); });
    }
    return out;
}

void foreach_parameter(const json & function, const std::function<void(size_t, const common_chat_schema_property &, const common_chat_schema_document_ptr &)> & fn) {
    auto         params = common_chat_tool_parameters(function);
    auto         doc    = std::make_shared<const common_chat_schema_document>(common_chat_schema_from_json(params));
    const auto * object = dynamic_cast<const common_chat_schema_object *>(doc->root.get());
    if (!object) {
        return;
    }
    for (size_t i = 0; i < object->properties.size(); i++) {
        fn(i, object->properties[i], doc);
    }
}
