// Lamplight 0572 test: GGML_ALLOC_KEEP_CHUNKS=1 on random graphs whose sizes move a little from one to the next, in
// buffers of a limited size. For every graph: no two tensors alive at once share a byte, every tensor lies inside its
// buffer, and the memory in all never passes the most any graph needed by itself by more than 1/16. It prints how often
// memory was made again with and without the key; with it, it must be less.
//   g++ -O1 -std=c++17 -I llama.cpp/ggml/include -I llama.cpp/ggml/src -I llama.cpp/tests lamplight/tests/alloc-keep-chunks.cpp \
//       -L <build>/bin -lggml-base -Wl,-rpath,<build>/bin -o alloc-keep-chunks
//   ./alloc-keep-chunks; GGML_ALLOC_KEEP_CHUNKS=1 ./alloc-keep-chunks <what the first run printed last>
#define main test_alloc_main // its helpers: the made-up back end and the overlap check
#include "test-alloc.cpp"
#undef main

#include <cstdlib>
#include <random>

// the same ops for the same seed; the sizes grow with the step, as when a long prompt is read
static void build(ggml_context * ctx, ggml_cgraph * gf, unsigned shape, unsigned step) {
    std::mt19937 ops(shape);
    std::mt19937 var(shape*1000 + step);
    std::vector<ggml_tensor *> live;
    for (int i = 0; i < 4; i++) {
        live.push_back(make_input_1d(ctx, 8*(1 + ops() % 32) + 8*(var() % 3)));
    }
    for (int i = 0; i < 60; i++) {
        ggml_tensor * a = live[live.size() - 1 - ops() % std::min<size_t>(live.size(), 8)];
        ggml_tensor * b = live[live.size() - 1 - ops() % std::min<size_t>(live.size(), 20)];
        ggml_tensor * t = nullptr;
        switch (ops() % 4) {
            case 0:  t = ggml_scale(ctx, a, 2.0f); break;
            case 1:  t = a->ne[0] + b->ne[0] < 600 ? ggml_concat(ctx, a, b, 0) : ggml_sqr(ctx, a); break;
            case 2:  t = ggml_cont(ctx, ggml_view_1d(ctx, a, std::max<int64_t>(8, a->ne[0]/2/8*8), 0)); break;
            default: t = ggml_add(ctx, a, ggml_scale(ctx, a, 0.5f)); break;
        }
        live.push_back(t);
    }
    for (size_t i = live.size() - 3; i < live.size(); i++) {
        ggml_set_output(live[i]);
        ggml_build_forward_expand(gf, live[i]);
    }
    for (size_t i = 4; i < live.size(); i++) { // an input no op reads stays out: the allocator never checks its size
        ggml_build_forward_expand(gf, live[i]);
    }
}

int main(int argc, char ** argv) {
    uint64_t made = 0;
    int graphs = 0;
    int big = 0;
    for (unsigned shape = 1; shape <= 150; shape++) {
        for (size_t cap : { 1024, 3000, 8192 }) {
            dummy_backend backend = dummy_backend_init(cap, 32);
            ggml_gallocr_ptr galloc(ggml_gallocr_new(&backend.buffer_type));
            size_t most = 0;
            for (unsigned step = 0; step < 12; step++) {
                ggml_context_ptr ctx(ggml_init({ 400*ggml_tensor_overhead() + 2*ggml_graph_overhead(), nullptr, true }));
                ggml_cgraph * gf = ggml_new_graph(ctx.get());
                build(ctx.get(), gf, shape, step);
                {
                    size_t own = 0;
                    ggml_gallocr_ptr alone(ggml_gallocr_new(&backend.buffer_type));
                    ggml_gallocr_reserve_n_size(alone.get(), gf, nullptr, nullptr, &own);
                    most = std::max(most, own);
                }
                GGML_ASSERT(ggml_gallocr_alloc_graph(galloc.get(), gf));
                check_all_allocated(gf);
                check_no_overlap(gf);
                for (int i = 0; i < ggml_graph_n_nodes(gf); i++) {
                    ggml_tensor * t = ggml_graph_node(gf, i);
                    const size_t off = (char *) t->data - (char *) ggml_backend_buffer_get_base(t->buffer);
                    GGML_ASSERT(off + ggml_nbytes(t) <= ggml_backend_buffer_get_size(t->buffer));
                }
                const size_t have = ggml_gallocr_get_buffer_size(galloc.get(), 0);
                GGML_ASSERT(have == backend.context->allocated_total());
                GGML_ASSERT(have <= most + most/16 + 32);
                big += have > most;
                graphs++;
            }
            made += ggml_gallocr_get_buffers_gen(galloc.get());
        }
    }
    printf("PASS %d graphs, none overlaps; above the most a graph needs by itself: %d\n", graphs, big);
    printf("%llu\n", (unsigned long long) made);
    if (argc > 1) {
        const bool less = made < strtoull(argv[1], nullptr, 10);
        printf("%s memory made (again) %llu times, %s without the key\n", less ? "PASS" : "FAIL", (unsigned long long) made, argv[1]);
        return less ? 0 : 1;
    }
    return 0;
}
