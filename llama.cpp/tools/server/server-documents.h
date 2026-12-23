#pragma once
// Lamplight 0272 (LLAMA_DOCUMENTS=1): documents in chat requests (PDF, Word, PowerPoint, Excel, plain and structured
// text) read into the user's text, with FLYX's readers (flyx/core/document, Apache-2.0, Copyright 2026 The flyx
// Authors; see flyx/README.lamplight.md).
#include <string>

struct server_document_in {
    std::string data;        // a data: URI, or bare base64
    std::string text;        // or the document as text (Anthropic's text source); used when data is empty
    std::string media_type;  // "" = by its name and bytes
    std::string name;        // a filename or title
    std::string context;     // Anthropic's context
    std::string pages;       // "1-5,8": a PDF's pages or a presentation's slides ("" = all)
};

// Whether LLAMA_DOCUMENTS=1 is set.
bool server_documents_enabled();

// The document as the text the brain reads: <document name="..." pages="N">[page 1] ...</document>. False (and *err,
// the document named in it) where it cannot be read; every limit is the request's error.
bool server_document_text(const server_document_in & in, std::string * out, std::string * err);
