// Lamplight 0298 (no data out): llama-server's media loader fetches nothing from a web address unless
// LAMPLIGHT_REMOTE_MEDIA=1. Built and run by lamplight/tests/no-data-out.py (needs a build with the server).
//   no-data-out-media <url>   prints "refused: <why>" or "fetched: <bytes>" or "failed: <why>"
#include "server-common.h"

#include <cstdio>
#include <exception>

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <url>\n", argv[0]);
        return 2;
    }
    std::vector<raw_buffer> files;
    try {
        handle_media(files, argv[1], "", /*allow_private_urls=*/ true);
        printf("fetched: %zu\n", files.empty() ? (size_t) 0 : files[0].size());
    } catch (const std::invalid_argument & e) {
        printf("refused: %s\n", e.what());
    } catch (const std::exception & e) {
        printf("failed: %s\n", e.what());
    }
    return 0;
}
