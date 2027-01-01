// Read one FEN per line. Measure the first root search separately from the
// work distributed across the pool. This executable has no UCI or GUI hooks.
#include "chess_core.hpp"
#include <iostream>

int main(int argc, char** argv){
    if(argc != 2){
        std::cerr << "usage: root-timing <network.nnue> < positions.txt\n";
        return 2;
    }
    Zobrist zobrist;
    PositionEvaluator evaluator;
    std::string error;
    if(!evaluator.loadNnue(argv[1], &error) || !evaluator.setUseNnue(true)){
        std::cerr << "NNUE load failed " << error << '\n';
        return 2;
    }
    evaluator.setNnueWeight(100);
    std::string fen;
    int count = 0;
    while(std::getline(std::cin, fen)){
        Board board;
        board.setZobrist(&zobrist);
        if(!board.loadFEN(fen)) return 3;
        std::vector<Move> legal;
        board.genLegalMoves(legal);
        if(legal.size() < 6) return 3;
        auto ctx = std::make_unique<SearchContext>();
        ctx->tt.resizeMB(256);
        ctx->evaluator = &evaluator;
        const auto start = std::chrono::steady_clock::now();
        const Move best = searchBestMove(board, *ctx, 80, 2000, 2000, 6, nullptr, start);
        const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - start);
        const auto& s = ctx->stats;
        if(s.workersUsed != 6 || s.depthReached == 0 || s.firstMoveTime.count() <= 0 ||
           s.remainingMovesTime.count() <= 0 || s.firstMoveTime + s.remainingMovesTime > elapsed ||
           s.firstMoveNodes > s.nodes + s.qnodes ||
           std::none_of(legal.begin(), legal.end(), [&](const Move& m){return sameMove(m, best);}))
            return 4;
        std::cout << "{\"index\":" << count++ << ",\"wallNs\":" << elapsed.count()
                  << ",\"firstNs\":" << s.firstMoveTime.count()
                  << ",\"poolNs\":" << s.remainingMovesTime.count()
                  << ",\"firstNodes\":" << s.firstMoveNodes
                  << ",\"nodes\":" << s.nodes + s.qnodes
                  << ",\"depth\":" << s.depthReached << "}\n";
    }
    return count ? 0 : 3;
}
