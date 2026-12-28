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
#include <map>
#include <string>
#include <vector>

bool guppi_enabled();

// sets params for the first load; logs what it chose and why
void guppi_plan_load(common_params & params);

// Lamplight 0629: MTP asked for (by hand or by an app) for a brain whose file holds no MTP weights, whatever its header says: a
// head in a file beside it is used (with GUPPI on), else MTP is left out with a warning, so the brain loads. Before the plan
void guppi_mtp_check(common_params & params);

// what GUPPI chose at load (null when off)
common_json guppi_plan_json();

// after the brain and its guesser are made: what they hold on each card against the card's size. Over it, the card
// would spill into shared RAM (Windows) or fail later: always a loud warning; with LLAMA_GUPPI=1 or
// LLAMA_CARD_OVER=refuse the load is refused (returns false) when it is over by more than LLAMA_GUPPI_SPILL_MIB
// (256; less is the spill watch's to fix live). guesser_shares_model: an MTP context (its weights are
// the main brain's, counted once).
bool guppi_card_check(const llama_context * ctx_tgt, const llama_context * ctx_dft, bool guesser_shares_model);

// Lamplight 0328: how many MiB the last guppi_card_check found over the card (0 if it fit), and the keys GUPPI set put
// back as they were, so the load can be planned again with a bigger margin instead of refused
int64_t guppi_card_over_mib();
void guppi_env_restore();

// Lamplight 0630: one card seen by two backends (CUDA and Vulkan in one folder)
bool guppi_same_card(ggml_backend_dev_t a, ggml_backend_dev_t b);

// the hottest temperature this machine lets us read (NVIDIA cards, Linux sensors, LLAMA_GUPPI_HEAT_FILE), -1 if none
double guppi_heat_c();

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
    double  heat_c        = -1;    // the hottest reading (card or processor), -1 unknown
    int64_t rc_now_mib    = -1;    // Lamplight 0386: the drive tier's RAM cache now, -1 none
    int64_t rc_max_mib    = -1;    // and the size it was made with
    int64_t pin_home_mib  = -1;    // Lamplight 0423: expert tables in their own RAM now, -1 not loaded in pieces
    int64_t pin_mapped_mib = 0;    // and on the file's map
    bool    pin_ready     = false; // Lamplight 0501: tables read back, waiting to be put in place
    int64_t write_steps   = 0;     // writing steps (small batches) since the last tick
    double  write_ms      = 0;     // their compute time, ms (the heat guard's own waits not counted)
};

struct guppi_live_out {
    int64_t unpin_mib  = 0;     // give back this much of the warm tier
    int64_t pin_mib    = 0;     // pin this much more
    bool    trim       = false; // drop the brain's mapped pages from RAM (they come back from the file)
    int64_t rc_mib     = 0;     // Lamplight 0386: give back (-) or take again (+) this much of the RAM cache
    int64_t pin_live_mib = 0;   // Lamplight 0423: move this much of the expert tables onto the map (-) or take back (+)
    bool    game_start = false; // move off the card now (even mid-job)
    bool    game_end   = false; // come back onto the card
    int     heat_level = 0;     // 0 full speed; 1 rest as long as each step works (half speed); 2 rest 4x (a fifth)
    std::string why;
};

// the step tuner: prompts are read from a tiny step (LLAMA_GUPPI_STEP_MIN, 256) up, doubling while reading gets at least
// 3% faster (two reads at each step), then it settles on the fastest. Strain (heat, the card's edge, a spill) drops it to
// the tiny step for a while and the ramp starts again. Only the reading step changes; like any step change it can move
// the summing order, so a settled step is kept (the same words from then on). On with GUPPI (the owner chose it, Dec 7); LLAMA_GUPPI_STEP_TUNE=0 turns it off.
struct guppi_steps {
    bool     on = false;
    uint32_t lo = 256, max = 0, cur = 256, start = 256;
    double   prev = -1;
    bool     settled = false;
    int64_t  strain_until = -1;
    std::map<uint32_t, double> rate; // tokens per ms
    std::map<uint32_t, int>    seen;

    void     init(uint32_t max_step, uint32_t start_step); // start at the plan's step, climb from there
    uint32_t step(int64_t now_ms) const;              // 0 = leave the context's own step
    bool     feed(uint32_t s, int32_t n_tokens, double ms); // a read at step s; true when the step changed
    void     strain(int64_t now_ms, int64_t hold_ms);
    common_json to_json(int64_t now_ms) const;
};

// Lamplight 0632: how many words MTP guesses a round (LLAMA_SPEC_TUNE=1, set by GUPPI). A round costs more with each guess and
// brings the guesses that are kept, so the best length depends on the brain, the computer and the text. The first rounds of a
// chat writing alone take turns at the most guesses, a few and none, and are timed; the costs are then fixed until the brain
// is loaded again. From there each round's length follows from those costs and the reply's own guesses kept, counted anew for
// every reply, so the same question gets the same rounds. No length pays: no guesses for 16 to 256 words, then a new try.
struct guppi_guess {
    static constexpr int MOST   = 7;
    static constexpr int WARM   = 2;  // turns not timed (the graphs of each size are made)
    static constexpr int ROUNDS = 8;  // timed rounds of each size; the middle one counts

    struct seat { // one reply
        float q[MOST] = { 0.75f, 0.75f, 0.75f, 0.75f, 0.75f, 0.75f, 0.75f }; // how often guess i is kept when those before it were
        int now = -1, skip = 0, back = 16, probe = 0, good = 0;
    };

    bool   on = false, settled = false, timed = false;
    int    top = 0;
    int    size[3] = { 0, 0, 0 };
    double cost[MOST + 1] = { 1 }; // of a round with n guesses, in rounds of one word
    double plain_ms = 0;

    void init(int n_top);
    void round_start(int64_t now_us, bool alone); // a round begins: the one before it took this long
    void drafted(int n) { n_prev = n; }           // what the round just begun guesses
    bool in_charge() const { return on && (settled || alone_prev); } // 0034's pause stands aside
    int  limit(seat & s, int chats);              // the most guesses this chat takes this round
    void kept(seat & s, int n_drafted, int n_kept);
    common_json to_json() const;

private:
    int     turn = 0, tried = 0, n_prev = -1;
    int64_t t_prev = 0;
    bool    alone_prev = false;
    std::vector<double> took[3];
    void settle();
};

struct guppi_live {
    // settings, from the environment at load
    bool    ram         = false; // LLAMA_GUPPI_RAM=1
    bool    game        = false; // LLAMA_GUPPI_GAME=1
    // Lamplight 0386: the drive tier's RAM cache follows free RAM: under the free line it gives pieces back, and with
    // rc_grow_gap_mib more than the line free for rc_hold_ms it takes them again (LLAMA_GUPPI_RAM_CACHE_LIVE=0 off)
    bool    rc_live     = false;
    // Lamplight 0387: any brain whose weights are read through the memory map: under the free line its mapped expert
    // pages are dropped from RAM (they come back from the file as they are used), even mid-reply, at most every
    // trim_live_ms (LLAMA_GUPPI_RAM_TRIM=0 off; LLAMA_GUPPI_RAM=1's own trim waits for an idle moment)
    bool    trim_live   = false;
    int64_t trim_live_ms = 10000;    // LLAMA_GUPPI_RAM_TRIM_EVERY_MS
    // Lamplight 0423: pinned expert tables (--load-mode none, loaded in pieces) follow free RAM: under the free line
    // they move onto the brain's file map and their RAM goes back; with rc_grow_gap_mib more than the line free for
    // rc_hold_ms they come home one table a tick (LLAMA_GUPPI_PIN_LIVE=1 turns it on; off until a card run)
    bool    pin_live    = false;
    double  rc_grow_gap_mib = 4096;  // LLAMA_GUPPI_RAM_CACHE_GROW_GAP_MIB
    int64_t rc_hold_ms  = 60000;     // LLAMA_GUPPI_RAM_CACHE_HOLD_MS
    int64_t rc_step_mib = 1024;      // LLAMA_GUPPI_RAM_CACHE_STEP_MIB: the most taken again a tick
    double  ram_free_mib = 3072; // LLAMA_GUPPI_RAM_FREE_MIB: RAM kept free
    int64_t game_mib    = 1024;  // LLAMA_GUPPI_GAME_MIB: card memory someone else took before it counts as a game
    int64_t game_clear_ms = 30000; // LLAMA_GUPPI_GAME_CLEAR_MS: the card has room again for this long before coming back
    int64_t trim_every_ms = 60000;
    // heat (LLAMA_GUPPI_HEAT, on with GUPPI; =0 off): rest between steps before the device overheats or throttles.
    // Only waits are added, so the words never change.
    bool    heat        = true;
    double  heat_hot_c  = 88;    // LLAMA_GUPPI_HEAT_C: rest at half speed from here
    double  heat_stop_c = 94;    // LLAMA_GUPPI_HEAT_STOP_C: rest at a fifth from here
    double  heat_slow   = 0.6;   // LLAMA_GUPPI_HEAT_SLOW: writing below this share of its best speed = throttling
    double  heat_slow_c = 73;    // LLAMA_GUPPI_HEAT_SLOW_C: slow writing counts as heat only from here (or with no sensor)
    int64_t heat_cool_ms = 60000; // LLAMA_GUPPI_HEAT_COOL_MS: rest at least this long before trying a level lower

    // state
    int64_t base_free   = -1;    // card free memory once our own memory was in place
    int64_t released_mib = 0;    // what moving off the card gave back
    int64_t room_since  = -1;
    int64_t trim_at     = -1;
    int64_t rc_cut_at   = -1;    // 0386: when the RAM cache last gave RAM back
    int64_t rc_room_since = -1;  // 0386: since when there has been room to take it again
    int64_t rc_seen_mib = -1;    // 0393: the RAM cache's size at the last tick (the engine gives back mid-step too)
    int64_t pin_cut_at  = -1;    // 0423: when tables last moved onto the map
    int64_t pin_room_since = -1; // 0423: since when there has been room to take them back
    int     n_low       = 0;     // ticks in a row under the game line
    bool    in_game     = false;
    bool    trimmed     = false; // trimmed since the last job
    int     heat_level  = 0;
    int64_t heat_since  = -1;    // when the level last went up
    int     n_slow      = 0;     // writing ticks in a row below heat_slow of the best
    double  best_step_ms = -1;   // the fastest writing tick (ms per step), aged slowly
    double  last_step_ms = -1;
    std::string heat_why;

    void init_from_env();
    // after our own memory changes (a load, a context change): read the card again before judging
    void rebase() { base_free = -1; n_low = 0; }
    guppi_live_out tick(const guppi_live_in & in);
    common_json to_json() const;
};
