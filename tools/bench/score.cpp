// llama.cpp b13701. Mirror the chunk boundaries and document resets of
// phase9_runtime_quality. Each input line is one document of numeric token IDs.
#include "llama.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <vector>

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    ggml_backend_load_all();
    llama_backend_init();
    auto params = llama_model_default_params();
    params.n_gpu_layers = 999;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(argv[1], params), llama_model_free);
    if (!model) return 3;
    auto options = llama_context_default_params();
    options.n_ctx = 4096;
    options.n_batch = options.n_ubatch = 128;
    options.n_threads = options.n_threads_batch = 4;
    options.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
        llama_init_from_model(model.get(), options), llama_free);
    if (!ctx) return 4;
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(
        llama_batch_ext_init(ctx.get()), llama_batch_ext_free);
    if (!batch) return 5;
    const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    std::string line;
    while (std::getline(std::cin, line)) {
        std::istringstream in(line);
        std::vector<llama_token> ids;
        while (in >> std::ws && !in.eof()) {
            llama_token id;
            if (!(in >> id) || id < 0 || id >= vocab || ids.size() == 4096) return 6;
            ids.push_back(id);
        }
        if (ids.size() < 2) return 7;
        llama_memory_clear(llama_get_memory(ctx.get()), false);
        const int labels = static_cast<int>(ids.size()) - 1;
        double loss = 0;
        for (int start = 0; start < labels; start += 128) {
            llama_batch_ext_clear(batch.get());
            const int n = std::min(128, labels - start);
            for (int i = 0; i < n; ++i) {
                const llama_pos pos = start + i;
                if (llama_batch_ext_add_token(batch.get(), 0, ids[pos]) != i ||
                    !llama_batch_ext_set_pos(batch.get(), i, &pos) ||
                    !llama_batch_ext_set_output_logits(batch.get(), i, true)) return 8;
            }
            if (llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get())) return 9;
            const float *rows = llama_get_logits(ctx.get());
            if (!rows) return 10;
            #pragma omp parallel for reduction(+:loss)
            for (int i = 0; i < n; ++i) {
                const float *row = rows + i * vocab;
                const double peak = *std::max_element(row, row + vocab);
                double sum = 0;
                for (int j = 0; j < vocab; ++j) sum += std::exp(row[j] - peak);
                loss += std::log(sum) + peak - row[ids[start + i + 1]];
            }
        }
        if (!std::isfinite(loss) || loss < 0) return 11;
        std::cout << labels << " " << std::setprecision(17) << loss << std::endl;
    }
    return std::cin.bad() ? 12 : 0;
}
