// Lamplight 0272: see server-documents.h.
#include "server-documents.h"

#include "core/document/document.h"

#include <cstdlib>
#include <vector>

bool server_documents_enabled() {
    static const bool on = [] { const char * v = getenv("LLAMA_DOCUMENTS"); return v && atoi(v) > 0; }();
    return on;
}

bool server_document_text(const server_document_in & in, std::string * out, std::string * err) {
    namespace doc = flyx::document;
    doc::Input din;
    din.name       = in.name;
    din.context    = in.context;
    din.pages      = in.pages;
    din.media_type = in.media_type;
    if (!in.data.empty()) {
        if (in.data.rfind("data:", 0) == 0) {
            std::string mt;
            if (!doc::parse_data_uri(in.data, &din.bytes, &mt, err)) {
                return false;
            }
            if (din.media_type.empty()) {
                din.media_type = mt;
            }
        } else if (in.data.rfind("http://", 0) == 0 || in.data.rfind("https://", 0) == 0) {
            *err = "a document must be sent as data (a data: URI or base64), not fetched from a URL";
            return false;
        } else if (!doc::decode_base64(in.data, &din.bytes, err)) {
            return false;
        }
    } else {
        din.bytes.assign(in.text.begin(), in.text.end());
        din.text = true;
        if (din.media_type.empty()) {
            din.media_type = "text/plain";
        }
    }
    doc::Options opt; // text only: a scanned page is named, not shown
    std::vector<flyx::interfaces::ContentPart> parts;
    if (!doc::to_parts(din, opt, &parts, err)) {
        return false;
    }
    out->clear();
    for (const auto & p : parts) {
        out->append(p.text);
    }
    return true;
}
