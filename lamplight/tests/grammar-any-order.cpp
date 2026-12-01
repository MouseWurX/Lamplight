// Lamplight 0167 test (lamplight/tests/grammar-any-order.sh builds and runs it).
// Does the engine's tool grammar let a call through? Builds the grammar from a JSON schema the way the server does
// for a tool's JSON value, then feeds it each test string.
#include "json-schema-to-grammar.h"
#include "../../src/unicode.h"
#include "../../src/llama-grammar.h"
#include "json.h"
#include <sstream>
#include <fstream>
#include <iostream>
static bool ok(llama_grammar * g, const std::string & s, size_t & at) {
  auto & st = llama_grammar_get_stacks(g); at = 0;
  for (auto c : unicode_cpts_from_utf8(s)) { llama_grammar_accept(g, c); if (st.empty()) return false; ++at; }
  for (auto & x : st) if (x.empty()) return true; return false;
}
int main(int argc, char ** argv) {
  std::ifstream f(argv[1]); std::stringstream ss; ss << f.rdbuf(); auto schema = common_json::parse(ss.str());
  std::string gbnf = json_schema_to_grammar(schema, true);
  for (int i = 2; i < argc; i++) {
    auto * g = llama_grammar_init_impl(nullptr, gbnf.c_str(), "root", false, nullptr, 0, nullptr, 0);
    if (!g) { std::cout << "grammar failed\n" << gbnf; return 1; }
    size_t at; bool good = ok(g, argv[i], at);
    std::cout << (good ? "LETS THROUGH  " : "BLOCKED       ") << argv[i];
    if (!good) std::cout << "   (stops at char " << at << ": '" << std::string(argv[i]).substr(0, at) << "')";
    std::cout << "\n"; llama_grammar_free_impl(g);
  }
}
