#include "nnue.hpp"
#include <chrono>
#include <iostream>

// Read the same full FENs for both networks. Each model needs its own
// accumulators. Keep setup, allocation and validation outside the timed loop.
int main(int argc, char** argv){
    if(argc != 3) return 2;
    std::vector<Board> boards;
    std::string line;
    while(std::getline(std::cin, line)){
        if(!boards.emplace_back().loadFEN(line) || boards.size() > 1024) return 3;
    }
    if(boards.empty()) return 4;
    NnueNetwork nets[2];
    std::vector<NnueAccumulator> acc[2];
    std::int64_t sums[2]{};
    for(int m=0; m<2; ++m){
        if(!nets[m].load(argv[m+1])) return 5;
        std::cout << nets[m].outputKernelName();
        for(const auto& b : boards){
            nets[m].refresh(b, acc[m].emplace_back());
            if(!acc[m].back().valid) return 6;
            const int score = nets[m].evaluate(b, acc[m].back());
            if(score != nets[m].evaluate(b)) return 7;
            std::cout << " " << score;
            sums[m] += score;
        }
        std::cout << "\n";
    }
#if !defined(FORKLIFT_NNUE_FORCE_REFERENCE)
    using Clock = std::chrono::steady_clock;
    for(int trial=-1; trial<9; ++trial){
        const int repeats = trial < 0 ? 128 : 4096;
        for(int order=0; order<2; ++order){
            const int m = (order + trial + 2) % 2;
            std::int64_t sum = 0;
            const auto start = Clock::now();
            for(int r=0; r<repeats; ++r){
                for(size_t i=0; i<boards.size(); ++i)
                    sum += nets[m].evaluate(boards[i], acc[m][i]);
            }
            const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                Clock::now() - start).count();
            if(sum != sums[m] * repeats) return 8;
            std::cout << trial << " " << m << " " << repeats << " " << ns << " " << sum << "\n";
        }
    }
#endif
}
