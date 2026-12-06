#pragma once

// Lamplight 0287 (LLAMA_GUPPI=1, off unless set): GUPPI, the engine's own fitter. Before the brain loads it measures
// this machine and this brain and sets every dial: the chat size (the brain's native size, YaRN past it only with
// LLAMA_GUPPI_YARN=1), the chat memory's types and Progressive Memory steps (0039), the expert cache (filled to the card
// and shrunk by what the chat and the working memory need, 0061/0072), the reading step, and the live guard (0175).
// Then, while the engine runs, it keeps RAM free (LLAMA_GUPPI_RAM=1, 0286) and gives the card back to a game
// (LLAMA_GUPPI_GAME=1, 0287). See server-guppi.cpp.

#include "common.h"

#include "json.h"

#include <cstdint>
#include <string>
#include <vector>

bool guppi_enabled();

// sets params for the first load; logs what it chose and why
void guppi_plan_load(common_params & params);

// what GUPPI chose at load (null when off)
common_json guppi_plan_json();

// after the brain and its guesser are made: what they hold on each card against the card's size. Over it, the card
// would spill into shared RAM (Windows) or fail later: always a loud warning; with LLAMA_GUPPI=1 or
// LLAMA_CARD_OVER=refuse the load is refused (returns false) when it is over by more than LLAMA_GUPPI_SPILL_MIB
// (256; less is the spill watch's to fix live). guesser_shares_model: an MTP context (its weights are
// the main brain's, counted once).
bool guppi_card_check(const llama_context * ctx_tgt, const llama_context * ctx_dft, bool guesser_shares_model);

// ---- the live part: pure decisions, so the test can drive them (the server feeds the readings) ----

struct guppi_live_in {
    int64_t now_ms        = 0;
    double  ram_avail_mib = -1;   // the system's free RAM, -1 unknown
    int64_t card_free_mib = -1;   // the lowest free memory over our cards, -1 unknown or no card
    int64_t warm_pinned_mib = 0;  // pinned by the warm tier now
    bool    warm_more     = false; // the ranking has experts not pinned yet
    bool    busy          = false; // a slot is working
    bool    on_card       = true;  // the brain runs on the card now (false: game mode moved it off)
    int     manual_game   = -1;    // POST /context {"guppi_game": true|false}: 1 or 0 until changed, -1 = decide alone
};

struct guppi_live_out {
    int64_t unpin_mib  = 0;     // give back this much of the warm tier
    int64_t pin_mib    = 0;     // pin this much more
    bool    trim       = false; // drop the brain's mapped pages from RAM (they come back from the file)
    bool    game_start = false; // move off the card now (even mid-job)
    bool    game_end   = false; // come back onto the card
    std::string why;
};

struct guppi_live {
    // settings, from the environment at load
    bool    ram         = false; // LLAMA_GUPPI_RAM=1
    bool    game        = false; // LLAMA_GUPPI_GAME=1
    double  ram_free_mib = 3072; // LLAMA_GUPPI_RAM_FREE_MIB: RAM kept free
    int64_t game_mib    = 1024;  // LLAMA_GUPPI_GAME_MIB: card memory someone else took before it counts as a game
    int64_t game_clear_ms = 30000; // LLAMA_GUPPI_GAME_CLEAR_MS: the card has room again for this long before coming back
    int64_t trim_every_ms = 60000;

    // state
    int64_t base_free   = -1;    // card free memory once our own memory was in place
    int64_t released_mib = 0;    // what moving off the card gave back
    int64_t room_since  = -1;
    int64_t trim_at     = -1;
    int     n_low       = 0;     // ticks in a row under the game line
    bool    in_game     = false;
    bool    trimmed     = false; // trimmed since the last job

    void init_from_env();
    // after our own memory changes (a load, a context change): read the card again before judging
    void rebase() { base_free = -1; n_low = 0; }
    guppi_live_out tick(const guppi_live_in & in);
    common_json to_json() const;
};
