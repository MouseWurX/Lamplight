#pragma once

#include "llama.h"

#include <map>
#include <string>
#include <vector>

// Lamplight 0669 one-copy (LLAMA_ONE_COPY=1, off unless set): a brain whose file holds the same layer several times
// (Agnes 3.1 Flash: layers 16-19, 20-23 and 24-27) is loaded with one copy of it. Every pass keeps its own chat memory
// and its own place in the graph; only the weights are shared, and only where the file's bytes are the same, so the
// words and odds are those of the separate copies.
bool llama_one_copy_on();

// which tensor is which earlier tensor again, byte for byte: repeated name -> first name. Empty when the key is off, the
// brain is of a kind this isn't checked for, or nothing repeats. The files are compared once for each program.
// The experts of a layer (ffn_*_exps) are shared together or not at all: the MoE cache knows a layer by its experts.
std::map<std::string, std::string> llama_one_copy_find(const std::vector<std::string> & paths);
