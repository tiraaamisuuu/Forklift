#include "board.hpp"

#include <iterator>
#include <random>

namespace {

int failures = 0;
u64 comparedPositions = 0;
u64 comparedFullMoves = 0;
u64 comparedTacticalMoves = 0;

void expect(bool condition, const std::string& message){
    if(condition) return;
    if(failures < 30) std::cerr << "[FAIL] " << message << '\n';
    failures++;
}

bool sameState(const Board& left, const Board& right){
    if(left.stm != right.stm || left.epSquare != right.epSquare || left.castling != right.castling ||
       left.halfmoveClock != right.halfmoveClock || left.fullmoveNumber != right.fullmoveNumber ||
       left.kingSquare != right.kingSquare || left.hash != right.hash || left.z != right.z) return false;
    for(size_t square = 0; square < left.b.size(); square++){
        if(left.b[square].t != right.b[square].t || left.b[square].c != right.b[square].c) return false;
    }
    return true;
}

bool sameMetadata(const Move& left, const Move& right){
    return left.from == right.from && left.to == right.to && left.promo == right.promo &&
           left.isCapture == right.isCapture && left.isEnPassant == right.isEnPassant &&
           left.isCastle == right.isCastle;
}

bool tactical(const Move& move){
    return move.isCapture || move.isEnPassant || move.promo != PieceType::None;
}

// Frozen pre-specialisation pseudo generator. Do not express this oracle in
// terms of the shared full/tactical implementation under test: it also checks
// that moving the public full generator behind a template changes no moves.
struct LegacyPseudoOracle : Board {
    explicit LegacyPseudoOracle(const Board& source) : Board(source) {}

    void generate(std::vector<Move>& out) const {
        out.clear();
        Color us = stm;
        auto push = [&](int from, int to, bool cap=false, bool ep=false, bool castle=false,
                        PieceType promo=PieceType::None){
            Move move;
            move.from = static_cast<u8>(from);
            move.to = static_cast<u8>(to);
            move.isCapture = cap;
            move.isEnPassant = ep;
            move.isCastle = castle;
            move.promo = promo;
            out.push_back(move);
        };
        for(int i = 0; i < 64; i++){
            Piece p = b[i];
            if(isNone(p) || p.c != us) continue;
            int r = i / 8, f = i % 8;
            if(p.t == PieceType::Pawn){
                int dir = us == Color::White ? 1 : -1;
                int startRank = us == Color::White ? 1 : 6;
                int promoRank = us == Color::White ? 7 : 0;
                int nr = r + dir;
                if(nr >= 0 && nr < 8){
                    int one = nr * 8 + f;
                    if(isNone(b[one])){
                        if(nr == promoRank){
                            push(i, one, false, false, false, PieceType::Queen);
                            push(i, one, false, false, false, PieceType::Rook);
                            push(i, one, false, false, false, PieceType::Bishop);
                            push(i, one, false, false, false, PieceType::Knight);
                        } else {
                            push(i, one);
                            if(r == startRank){
                                int twoR = r + 2 * dir;
                                int two = twoR * 8 + f;
                                if(twoR >= 0 && twoR < 8 && isNone(b[two])) push(i, two);
                            }
                        }
                    }
                }
                for(int df : {-1, 1}){
                    int nf = f + df, tr = r + dir;
                    if(nf < 0 || nf >= 8 || tr < 0 || tr >= 8) continue;
                    int to = tr * 8 + nf;
                    if(!isNone(b[to]) && b[to].c != us){
                        if(tr == promoRank){
                            push(i, to, true, false, false, PieceType::Queen);
                            push(i, to, true, false, false, PieceType::Rook);
                            push(i, to, true, false, false, PieceType::Bishop);
                            push(i, to, true, false, false, PieceType::Knight);
                        } else push(i, to, true);
                    }
                    if(epSquare == to){
                        int adj = r * 8 + nf;
                        if(!isNone(b[adj]) && b[adj].t == PieceType::Pawn && b[adj].c != us){
                            push(i, to, true, true, false);
                        }
                    }
                }
            } else if(p.t == PieceType::Knight){
                static const int directions[8][2] = {
                    {1,2},{2,1},{-1,2},{-2,1},{1,-2},{2,-1},{-1,-2},{-2,-1}
                };
                for(const auto& direction : directions){
                    int nf = f + direction[0], nr = r + direction[1];
                    if(nf < 0 || nf >= 8 || nr < 0 || nr >= 8) continue;
                    int to = nr * 8 + nf;
                    if(isNone(b[to])) push(i, to);
                    else if(b[to].c != us) push(i, to, true);
                }
            } else if(p.t == PieceType::Bishop || p.t == PieceType::Rook || p.t == PieceType::Queen){
                auto slide = [&](int df, int dr){
                    int nf = f + df, nr = r + dr;
                    while(nf >= 0 && nf < 8 && nr >= 0 && nr < 8){
                        int to = nr * 8 + nf;
                        if(isNone(b[to])) push(i, to);
                        else {
                            if(b[to].c != us) push(i, to, true);
                            break;
                        }
                        nf += df;
                        nr += dr;
                    }
                };
                if(p.t == PieceType::Bishop || p.t == PieceType::Queen){
                    slide(1,1); slide(1,-1); slide(-1,1); slide(-1,-1);
                }
                if(p.t == PieceType::Rook || p.t == PieceType::Queen){
                    slide(1,0); slide(-1,0); slide(0,1); slide(0,-1);
                }
            } else if(p.t == PieceType::King){
                for(int df = -1; df <= 1; df++){
                    for(int dr = -1; dr <= 1; dr++){
                        if(df == 0 && dr == 0) continue;
                        int nf = f + df, nr = r + dr;
                        if(nf < 0 || nf >= 8 || nr < 0 || nr >= 8) continue;
                        int to = nr * 8 + nf;
                        if(isNone(b[to])) push(i, to);
                        else if(b[to].c != us) push(i, to, true);
                    }
                }
                if(us == Color::White && i == 4){
                    if((castling & 0b0001) && isNone(b[5]) && isNone(b[6]) &&
                       b[7].t == PieceType::Rook && b[7].c == Color::White){
                        if(!inCheck(Color::White) && !isSquareAttacked(5, Color::Black) &&
                           !isSquareAttacked(6, Color::Black)) push(4,6,false,false,true);
                    }
                    if((castling & 0b0010) && isNone(b[3]) && isNone(b[2]) && isNone(b[1]) &&
                       b[0].t == PieceType::Rook && b[0].c == Color::White){
                        if(!inCheck(Color::White) && !isSquareAttacked(3, Color::Black) &&
                           !isSquareAttacked(2, Color::Black)) push(4,2,false,false,true);
                    }
                }
                if(us == Color::Black && i == 60){
                    if((castling & 0b0100) && isNone(b[61]) && isNone(b[62]) &&
                       b[63].t == PieceType::Rook && b[63].c == Color::Black){
                        if(!inCheck(Color::Black) && !isSquareAttacked(61, Color::White) &&
                           !isSquareAttacked(62, Color::White)) push(60,62,false,false,true);
                    }
                    if((castling & 0b1000) && isNone(b[59]) && isNone(b[58]) && isNone(b[57]) &&
                       b[56].t == PieceType::Rook && b[56].c == Color::Black){
                        if(!inCheck(Color::Black) && !isSquareAttacked(59, Color::White) &&
                           !isSquareAttacked(58, Color::White)) push(60,58,false,false,true);
                    }
                }
            }
        }
    }
};

template<typename Container>
void compareOrdered(const Container& actual, const std::vector<Move>& expected, const std::string& label){
    expect(actual.size() == expected.size(), label + " count");
    for(size_t index = 0; index < std::min(actual.size(), expected.size()); index++){
        expect(sameMetadata(actual[index], expected[index]), label + " metadata index " + std::to_string(index));
    }
}

std::vector<Move> compareGenerators(const Board& board, const std::string& label){
    const Board original = board;
    const LegacyPseudoOracle legacy(board);
    std::vector<Move> fullOracle;
    legacy.generate(fullOracle);
    expect(sameState(legacy, original), label + " independent full oracle preserves state");
    std::vector<Move> tacticalOracle;
    std::copy_if(fullOracle.begin(), fullOracle.end(), std::back_inserter(tacticalOracle), tactical);
    std::vector<Move> full;
    board.genPseudoMoves(full);
    compareOrdered(full, fullOracle, label + " full vector");
    MoveList fixedFull;
    board.genPseudoMoves(fixedFull);
    compareOrdered(fixedFull, fullOracle, label + " full fixed");
    std::vector<Move> actual;
    board.genPseudoTacticalMoves(actual);
    compareOrdered(actual, tacticalOracle, label + " tactical vector");
    MoveList fixed;
    board.genPseudoTacticalMoves(fixed);
    compareOrdered(fixed, tacticalOracle, label + " tactical fixed");
    expect(sameState(board, original), label + " all generators preserve exact board state");
    for(const Move& move : actual) expect(tactical(move) && !move.isCastle, label + " only tactical moves");
    comparedPositions++;
    comparedFullMoves += fullOracle.size();
    comparedTacticalMoves += tacticalOracle.size();
    return fullOracle;
}

void testFixtures(const Zobrist& zobrist){
    const char* fixtures[] = {
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
        "r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1",
        "r3k2r/8/8/8/8/5r2/8/R3K2R w KQkq - 0 1",
        "4k3/8/8/8/8/8/8/4K3 w KQkq - 0 1",
        "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1",
        "4k3/8/8/8/3Pp3/8/8/4K3 b - d3 0 1",
        "7k/8/8/r4pPK/8/8/8/8 w - f6 0 1",
        "8/8/8/8/R4Ppk/8/8/7K b - f3 0 1",
        "4r2k/8/8/3pP3/8/8/8/4K3 w - d6 0 1",
        "4k3/8/8/8/3Pp3/8/8/4R2K b - d3 0 1",
        "7k/8/5b2/3Pp3/8/2K5/8/8 w - e6 0 1",
        "7k/8/8/3pP3/4K3/8/8/8 w - d6 0 1",
        "7K/8/8/4k3/3Pp3/8/8/8 b - d3 0 1",
        "1r5k/P7/8/8/8/8/8/4K3 w - - 0 1",
        "4k3/8/8/8/8/8/p7/1R2K3 b - - 0 1",
        "4r2k/8/8/8/1b6/8/8/4K3 w - - 0 1",
        "4k3/4R3/8/8/8/8/8/4K3 w - - 0 1",
        "7k/5Q2/r2N3K/3pP3/8/8/8/8 w - d6 0 1",
        "8/8/8/8/3Pp3/R2n3k/5q2/7K b - d3 0 1",
        "8/8/8/5q2/3Pp3/R2n3k/8/7K b - d3 0 1",
        "7k/8/3K4/3pP3/8/8/8/8 w - d6 0 1",
    };
    for(size_t index = 0; index < std::size(fixtures); index++){
        Board board;
        board.setZobrist(&zobrist);
        expect(board.loadFEN(fixtures[index]), "fixture loads");
        const auto full = compareGenerators(board, "fixture " + std::to_string(index));
        if(index == 1 || index == 2){
            expect(std::count_if(full.begin(), full.end(), [](const Move& move){ return move.isCastle; }) == 2,
                   "full oracle actually exercises both castles");
        }
        if(index == 14 || index == 15){
            expect(std::count_if(full.begin(), full.end(), [](const Move& move){
                return move.promo != PieceType::None;
            }) == 8, "all quiet and capture underpromotions exercised");
        }
    }
    Board board;
    board.clear();
    compareGenerators(board, "empty board without Zobrist");
    board.setZobrist(&zobrist);
    board.reset();
    board.kingSquare[0] = -1;
    compareGenerators(board, "missing cached king");
    board.stm = static_cast<Color>(3);
    compareGenerators(board, "invalid side enumeration");
}

void testSeededPlayouts(const Zobrist& zobrist){
    std::mt19937 random(0x54414354U);
    const u64 before = comparedPositions;
    for(int game = 0; game < 32; game++){
        Board board;
        board.setZobrist(&zobrist);
        board.reset();
        const Board initial = board;
        std::vector<Undo> history;
        for(int ply = 0; ply < 128; ply++){
            const auto pseudo = compareGenerators(board, "playout " + std::to_string(game) +
                                                          " ply " + std::to_string(ply));
            std::vector<Move> legal;
            for(const Move& move : pseudo){
                Undo undo{};
                if(!board.makeMove(move, undo)) continue;
                board.undoMove(undo);
                legal.push_back(move);
            }
            if(legal.empty()) break;
            Undo undo{};
            expect(board.makeMove(legal[static_cast<size_t>(random() % legal.size())], undo),
                   "oracle legal move makes");
            history.push_back(undo);
        }
        while(!history.empty()){
            board.undoMove(history.back());
            history.pop_back();
        }
        expect(sameState(board, initial), "complete playout unwinds exactly");
    }
    expect(comparedPositions - before >= 3000, "at least three thousand legal playout positions compared");
}

void testSeededArtificialBoards(const Zobrist& zobrist){
    std::mt19937 random(0x50534555U);
    for(int sample = 0; sample < 2048; sample++){
        Board board;
        board.clear();
        board.setZobrist(&zobrist);
        board.castling = 0;
        board.stm = sample % 2 == 0 ? Color::White : Color::Black;
        const int whiteKing = static_cast<int>(random() % 64);
        int blackKing = static_cast<int>(random() % 63);
        if(blackKing >= whiteKing) blackKing++;
        board.b[static_cast<size_t>(whiteKing)] = Piece{PieceType::King, Color::White};
        board.b[static_cast<size_t>(blackKing)] = Piece{PieceType::King, Color::Black};
        board.kingSquare = {{whiteKing, blackKing}};
        const int pieces = static_cast<int>(random() % 15);
        for(int piece = 0; piece < pieces; piece++){
            int square = static_cast<int>(random() % 64);
            while(!isNone(board.b[static_cast<size_t>(square)])) square = (square + 1) % 64;
            board.b[static_cast<size_t>(square)] = Piece{
                static_cast<PieceType>(1 + random() % 5), random() % 2 == 0 ? Color::White : Color::Black};
        }
        // Include arbitrary EP locations, including occupied targets and
        // non-standard ranks; this generator is pseudo-legal, not a rules fix.
        board.epSquare = sample % 4 == 0 ? static_cast<int>(random() % 64) : -1;
        board.recomputeHash();
        compareGenerators(board, "artificial " + std::to_string(sample));
    }
}

} // namespace

int main(){
    const Zobrist zobrist;
    testFixtures(zobrist);
    testSeededPlayouts(zobrist);
    testSeededArtificialBoards(zobrist);
    std::cout << "tacticalgen positions=" << comparedPositions << " fullMoves=" << comparedFullMoves
              << " tacticalMoves=" << comparedTacticalMoves << " failures=" << failures << '\n';
    return failures == 0 ? 0 : 1;
}
