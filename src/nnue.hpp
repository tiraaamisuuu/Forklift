#pragma once

#include "board.hpp"

#include <limits>

// SSE2 is part of the x64 baseline, not an AVX/native-architecture requirement.
// Other targets retain the portable kernels. The override allows the scalar
// implementation to be checked by the same tests in a separate build.
#if !defined(FORKLIFT_NNUE_FORCE_SCALAR) && !defined(_M_ARM64EC) && !defined(__arm64ec__) && \
    (defined(__SSE2__) || defined(_M_X64) || \
    (defined(_M_IX86_FP) && _M_IX86_FP >= 2))
#include <emmintrin.h>
#define FORKLIFT_NNUE_HAS_SSE2 1
#if defined(__AVX2__) && !defined(FORKLIFT_NNUE_FORCE_REFERENCE)
#include <immintrin.h>
#define FORKLIFT_NNUE_HAS_AVX2 1
#endif
#endif

struct NnueAccumulator {
    std::array<std::vector<int32_t>, 2> values;
    bool valid = false;
};

class NnueNetwork {
public:
    static constexpr u32 FormatVersion = 1;
    static constexpr u32 ResidualFormatVersion = 2;
    static constexpr u32 MaxResidualHidden = 32;
    static constexpr u32 FeatureCount = 64U * 10U * 64U; // HalfKP: king, relative piece, square.

    bool load(const std::filesystem::path& path, std::string* error = nullptr){
        auto fail = [&](const std::string& message){
            clear();
            if(error) *error = message;
            return false;
        };

        std::ifstream input(path, std::ios::binary);
        if(!input) return fail("could not open network file");

        std::array<char, 8> magic{};
        input.read(magic.data(), static_cast<std::streamsize>(magic.size()));
        const std::array<char, 8> expected{{'T','N','N','U','E','1','\0','\0'}};
        const std::array<char, 8> residualExpected{{'T','N','N','U','E','2','\0','\0'}};
        if(magic != expected && magic != residualExpected) return fail("invalid NNUE magic");

        u32 version = 0;
        u32 features = 0;
        u32 hidden = 0;
        int32_t hiddenScale = 0;
        int32_t outputScale = 0;
        int32_t outputBias = 0;
        if(!readValue(input, version) || !readValue(input, features) || !readValue(input, hidden) ||
           !readValue(input, hiddenScale) || !readValue(input, outputScale) || !readValue(input, outputBias)){
            return fail("truncated NNUE header");
        }
        if(version != FormatVersion && version != ResidualFormatVersion){
            return fail("unsupported NNUE version");
        }
        const bool residual = version == ResidualFormatVersion;
        if((residual && magic != residualExpected) || (!residual && magic != expected)){
            return fail("NNUE magic/version mismatch");
        }
        if(features != FeatureCount) return fail("network feature layout does not match HalfKP v1");
        if(hidden == 0 || hidden > 1024) return fail("invalid NNUE hidden size");
        if(hiddenScale <= 0 || outputScale <= 0) return fail("invalid NNUE quantization scale");

        u32 residualHidden = 0;
        int32_t residualWeightScale = 0;
        if(residual){
            if(!readValue(input, residualHidden) || !readValue(input, residualWeightScale)){
                return fail("truncated NNUE residual header");
            }
            if(residualHidden == 0 || residualHidden > MaxResidualHidden){
                return fail("invalid NNUE residual hidden size");
            }
            if(residualWeightScale <= 0) return fail("invalid NNUE residual quantization scale");
        }

        const size_t inputWeightCount = static_cast<size_t>(features) * hidden;
        const size_t outputWeightCount = static_cast<size_t>(hidden) * 2;
        std::vector<int32_t> newHiddenBias(hidden);
        std::vector<int16_t> newInputWeights(inputWeightCount);
        std::vector<int16_t> newOutputWeights(outputWeightCount);
        std::vector<int32_t> newResidualBias(residualHidden);
        std::vector<int16_t> newResidualWeights(static_cast<size_t>(residualHidden) * outputWeightCount);
        std::vector<int16_t> newResidualOutputWeights(residualHidden);
        if(!readArray(input, newHiddenBias) || !readArray(input, newInputWeights) ||
           !readArray(input, newOutputWeights)){
            return fail("truncated NNUE weights");
        }
        if(residual){
            if(!readArray(input, newResidualBias) || !readArray(input, newResidualWeights) ||
               !readArray(input, newResidualOutputWeights)){
                return fail("truncated NNUE residual weights");
            }
            if(input.peek() != std::ifstream::traits_type::eof()){
                return fail("unexpected trailing NNUE residual data");
            }
            if(input.bad()) return fail("could not read NNUE residual payload");

            // V2 guarantees int32 transformer arithmetic even for broad board
            // inputs. At most 64 square features can be active; abs(bias) plus
            // 64 times the largest column weight bounds every partial sum.
            // This also leaves room for normal remove/remove/add move deltas.
            std::array<int32_t, 1024> maxInputMagnitude{};
            for(size_t feature = 0; feature < features; feature++){
                const size_t offset = feature * hidden;
                for(size_t lane = 0; lane < hidden; lane++){
                    maxInputMagnitude[lane] = std::max(maxInputMagnitude[lane],
                        std::abs(static_cast<int32_t>(newInputWeights[offset + lane])));
                }
            }
            for(size_t lane = 0; lane < hidden; lane++){
                const int64_t bound = std::abs(static_cast<int64_t>(newHiddenBias[lane])) +
                    64LL * maxInputMagnitude[lane];
                if(bound > std::numeric_limits<int32_t>::max()){
                    return fail("unsafe NNUE residual transformer range");
                }
            }
        }

        formatVersion_ = version;
        hiddenSize_ = hidden;
        hiddenScale_ = hiddenScale;
        outputScale_ = outputScale;
        outputBias_ = outputBias;
        residualHiddenSize_ = residualHidden;
        residualWeightScale_ = residualWeightScale;
        hiddenBias_ = std::move(newHiddenBias);
        inputWeights_ = std::move(newInputWeights);
        outputWeights_ = std::move(newOutputWeights);
        residualBias_ = std::move(newResidualBias);
        residualWeights_ = std::move(newResidualWeights);
        residualOutputWeights_ = std::move(newResidualOutputWeights);
        // Every clipped activation lies in [0, hiddenScale]. Certify a bound
        // for every product and every partial reduction, not just the final
        // score. The certificate is independent of the board/accumulator.
        int64_t absoluteBound = std::abs(static_cast<int64_t>(outputBias_));
        for(const int16_t weight : outputWeights_){
            absoluteBound += static_cast<int64_t>(hiddenScale_) *
                std::abs(static_cast<int32_t>(weight));
        }
        boundedOutput32_ = absoluteBound <= std::numeric_limits<int32_t>::max();
#if defined(FORKLIFT_NNUE_HAS_AVX2)
        packedOutput_.clear();
        if(boundedOutput32_ && hiddenScale_ <= INT16_MAX && hiddenSize_ % 16 == 0){
            // packs_epi32 works independently in the two 128-bit halves.
            // Match its 0,2,1,3 order of four-word groups once at load time.
            packedOutput_.resize(outputWeightCount);
            for(size_t i = 0; i < outputWeightCount; i += 16){
                const auto w = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(outputWeights_.data() + i));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(packedOutput_.data() + i),
                                    _mm256_permute4x64_epi64(w, 0xd8));
            }
        }
#endif
        boundedResidual32_.fill(false);
        boundedResidual32Count_ = 0;
        for(size_t neuron = 0; neuron < residualHiddenSize_; neuron++){
            int64_t residualBound = std::abs(static_cast<int64_t>(residualBias_[neuron]));
            const int16_t* weights = residualWeights_.data() + neuron * outputWeightCount;
            for(size_t inputIndex = 0; inputIndex < outputWeightCount; inputIndex++){
                residualBound += static_cast<int64_t>(hiddenScale_) *
                    std::abs(static_cast<int32_t>(weights[inputIndex]));
            }
            // This bounds every product, SIMD lane and horizontal partial sum,
            // including the bias. Unsafe rows retain signed int64 arithmetic.
            boundedResidual32_[neuron] = residualBound <= std::numeric_limits<int32_t>::max();
            boundedResidual32Count_ += boundedResidual32_[neuron] ? 1U : 0U;
        }
#if defined(FORKLIFT_NNUE_HAS_AVX2)
        packedR8_.clear();
        if(!packedOutput_.empty() && residualHiddenSize_ == 8 && boundedResidual32Count_ == 8){
            // Tile by input block, then neuron. Each block shares its clipped
            // activations across all nine outputs without a scratch buffer.
            packedR8_.resize(residualWeights_.size());
            for(size_t i = 0; i < outputWeightCount; i += 16){
                for(size_t n = 0; n < 8; ++n){
                    const auto* w = residualWeights_.data() + n * outputWeightCount + i;
                    auto* dest = packedR8_.data() + 8 * i + 16 * n;
                    const auto v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w));
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dest), _mm256_permute4x64_epi64(v, 0xd8));
                }
            }
        }
#endif
        updateOutputKernelName();
        source_ = path.string();
        return true;
    }

    void clear(){
        formatVersion_ = 0;
        hiddenSize_ = 0;
        hiddenScale_ = 0;
        outputScale_ = 0;
        outputBias_ = 0;
        residualHiddenSize_ = 0;
        residualWeightScale_ = 0;
        boundedOutput32_ = false;
        boundedResidual32_.fill(false);
        boundedResidual32Count_ = 0;
        hiddenBias_.clear();
        inputWeights_.clear();
        outputWeights_.clear();
#if defined(FORKLIFT_NNUE_HAS_AVX2)
        packedOutput_.clear();
        packedR8_.clear();
#endif
        residualBias_.clear();
        residualWeights_.clear();
        residualOutputWeights_.clear();
        outputKernelName_ = "none";
        source_.clear();
    }

    bool loaded() const { return hiddenSize_ != 0; }
    u32 formatVersion() const { return formatVersion_; }
    u32 hiddenSize() const { return hiddenSize_; }
    u32 residualHiddenSize() const { return residualHiddenSize_; }
    const std::string& source() const { return source_; }
    const char* outputKernelName() const {
        return outputKernelName_.c_str();
    }

    int evaluate(const Board& board) const {
        if(!loaded()) return 0;
        thread_local NnueAccumulator accumulator;
        refresh(board, accumulator);
        if(!accumulator.valid) return 0;
        return evaluate(board, accumulator);
    }

    int evaluate(const Board& board, const NnueAccumulator& accumulator) const {
        if(!loaded() || !accumulator.valid) return evaluate(board);
        const auto& firstAccumulator = accumulator.values[colorIndex(board.stm)];
        const auto& secondAccumulator = accumulator.values[colorIndex(other(board.stm))];
        if(firstAccumulator.size() != hiddenSize_ || secondAccumulator.size() != hiddenSize_){
            return evaluate(board);
        }

        const int64_t divisor = static_cast<int64_t>(hiddenScale_) * outputScale_;
        int64_t output;
#if defined(FORKLIFT_NNUE_FORCE_REFERENCE)
        output = outputScalar<int64_t>(firstAccumulator.data(), secondAccumulator.data());
#else
#if defined(FORKLIFT_NNUE_HAS_AVX2)
        if(!packedR8_.empty()){
            output = outputFusedR8(firstAccumulator.data(), secondAccumulator.data());
            return static_cast<int>(std::clamp<int64_t>(output / divisor, -32000, 32000));
        }
        if(!packedOutput_.empty()){
            output = outputAvx2(firstAccumulator.data(), secondAccumulator.data());
        } else
#endif
        if(boundedOutput32_){
#if defined(FORKLIFT_NNUE_HAS_SSE2)
            if(hiddenScale_ <= std::numeric_limits<int16_t>::max() && hiddenSize_ >= 8){
                output = outputSse2(firstAccumulator.data(), secondAccumulator.data());
            } else
#endif
            {
                output = outputScalar<int32_t>(firstAccumulator.data(), secondAccumulator.data());
            }
        } else {
            output = outputScalar<int64_t>(firstAccumulator.data(), secondAccumulator.data());
        }
#endif
        if(residualHiddenSize_){
#if defined(FORKLIFT_NNUE_FORCE_REFERENCE)
            output += outputResidualReference(firstAccumulator.data(), secondAccumulator.data());
#else
            output += outputResidual(firstAccumulator.data(), secondAccumulator.data());
#endif
        }
        return static_cast<int>(std::clamp<int64_t>(output / divisor, -32000, 32000));
    }

    void refresh(const Board& board, NnueAccumulator& accumulator) const {
        if(!loaded() || board.findKing(Color::White) < 0 || board.findKing(Color::Black) < 0){
            accumulator.valid = false;
            return;
        }
        refreshPerspective(board, Color::White, accumulator.values[0]);
        refreshPerspective(board, Color::Black, accumulator.values[1]);
        accumulator.valid = true;
    }

    void updateAfterMove(const Board& board, const Undo& undo,
                         const NnueAccumulator& parent, NnueAccumulator& child) const {
        if(!loaded() || !parent.valid || parent.values[0].size() != hiddenSize_ ||
           parent.values[1].size() != hiddenSize_){
            refresh(board, child);
            return;
        }
        child.valid = true;

        const Move& move = undo.m;
        const Piece resultingPiece = board.b[move.to];
        Piece movingPiece = resultingPiece;
        if(move.promo != PieceType::None) movingPiece.t = PieceType::Pawn;
        const bool kingMoved = movingPiece.t == PieceType::King;
        const int captureSquare = move.isEnPassant
            ? int(move.to) + (movingPiece.c == Color::White ? -8 : 8)
            : int(move.to);

        for(const Color perspective : {Color::White, Color::Black}){
            const size_t index = colorIndex(perspective);
            auto& values = child.values[index];
            if(kingMoved && movingPiece.c == perspective){
                refreshPerspective(board, perspective, values);
                continue;
            }

            if(!kingMoved){
                // Write each lane once: copy the parent and apply all feature deltas
                // together. Promotions and en passant use the same kernels, with
                // the pre-move pawn and the actual captured square respectively.
                const auto& source = parent.values[index];
                const int16_t* removed = featureWeights(board, perspective, move.from, movingPiece);
                const int16_t* added = featureWeights(board, perspective, move.to, resultingPiece);
                values.resize(hiddenSize_);
                if(!isNone(undo.captured) && undo.captured.t != PieceType::King){
                    const int16_t* captured = featureWeights(board, perspective, captureSquare, undo.captured);
                    applyDelta<true>(values.data(), source.data(), removed, added, captured);
                } else {
                    applyDelta<false>(values.data(), source.data(), removed, added, nullptr);
                }
                continue;
            }

            // A king move changes its own HalfKP bucket (refreshed above). For
            // the opposite perspective, retain the capture/castling delta path.
            values = parent.values[index];
            if(!isNone(undo.captured) && undo.captured.t != PieceType::King){
                addFeature(board, perspective, captureSquare, undo.captured, -1, values);
            }
            if(move.isCastle){
                const int rookFrom = move.to > move.from
                    ? (movingPiece.c == Color::White ? 7 : 63)
                    : (movingPiece.c == Color::White ? 0 : 56);
                const int rookTo = move.to > move.from ? int(move.to) - 1 : int(move.to) + 1;
                const Piece rook{PieceType::Rook, movingPiece.c};
                addFeature(board, perspective, rookFrom, rook, -1, values);
                addFeature(board, perspective, rookTo, rook, 1, values);
            }
        }
    }

    void copyAccumulator(const NnueAccumulator& source, NnueAccumulator& destination) const {
        destination = source;
    }

private:
    template<bool Capture>
    void applyDelta(int32_t* dest, const int32_t* src, const int16_t* removed,
                    const int16_t* added, const int16_t* captured) const {
        size_t i = 0;
#if defined(FORKLIFT_NNUE_HAS_AVX2)
        for(; i + 8 <= hiddenSize_; i += 8){
            const auto widen = [i](const int16_t* row){
                return _mm256_cvtepi16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(row + i)));
            };
            const auto base = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
            auto delta = _mm256_sub_epi32(widen(added), widen(removed));
            if constexpr(Capture) delta = _mm256_sub_epi32(delta, widen(captured));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dest + i), _mm256_add_epi32(base, delta));
        }
#endif
        for(; i < hiddenSize_; ++i){
            int32_t delta = int32_t(added[i]) - removed[i];
            if constexpr(Capture) delta -= captured[i];
            dest[i] = src[i] + delta;
        }
    }

#if defined(FORKLIFT_NNUE_HAS_AVX2)
    static int32_t horizontalSum(__m256i total){
        auto sum = _mm_add_epi32(_mm256_castsi256_si128(total), _mm256_extracti128_si256(total, 1));
        sum = _mm_add_epi32(sum, _mm_srli_si128(sum, 8));
        sum = _mm_add_epi32(sum, _mm_srli_si128(sum, 4));
        return _mm_cvtsi128_si32(sum);
    }

    int64_t outputFusedR8(const int32_t* first, const int32_t* second) const {
        const auto zero = _mm256_setzero_si256();
        const auto ceiling = _mm256_set1_epi16(static_cast<int16_t>(hiddenScale_));
        __m256i sums[8]{};
        auto direct = zero;
        for(size_t side = 0; side < 2; ++side){
            const int32_t* input = side == 0 ? first : second;
            for(size_t i = 0; i < hiddenSize_; i += 16){
                const size_t offset = side * hiddenSize_ + i;
                const auto lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(input + i));
                const auto hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(input + i + 8));
                const auto positive = _mm256_max_epi16(_mm256_packs_epi32(lo, hi), zero);
                const auto values = _mm256_min_epi16(positive, ceiling);
                const auto dot = [&](const int16_t* weights){
                    return _mm256_madd_epi16(values, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(weights)));
                };
                direct = _mm256_add_epi32(direct, dot(packedOutput_.data() + offset));
                const int16_t* block = packedR8_.data() + 8 * offset;
                for(size_t n = 0; n < 8; ++n){
                    sums[n] = _mm256_add_epi32(sums[n], dot(block + 16 * n));
                }
            }
        }
        int64_t result = horizontalSum(direct) + outputBias_;
        for(size_t n = 0; n < 8; ++n){
            const int32_t sum = horizontalSum(sums[n]) + residualBias_[n];
            const auto act = std::clamp(sum / residualWeightScale_, 0, hiddenScale_);
            result += static_cast<int64_t>(act) * residualOutputWeights_[n];
        }
        return result;
    }

    int32_t outputAvx2(const int32_t* first, const int32_t* second) const {
        const auto zero = _mm256_setzero_si256();
        const auto ceiling = _mm256_set1_epi16(static_cast<int16_t>(hiddenScale_));
        auto a = zero, b = zero;
        const auto dot = [&](const int32_t* lanes, const int16_t* weights){
            const auto lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lanes));
            const auto hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lanes + 8));
            const auto positive = _mm256_max_epi16(_mm256_packs_epi32(lo, hi), zero);
            const auto w = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(weights));
            return _mm256_madd_epi16(_mm256_min_epi16(positive, ceiling), w);
        };
        for(size_t i = 0; i < hiddenSize_; i += 16){
            a = _mm256_add_epi32(a, dot(first + i, packedOutput_.data() + i));
            b = _mm256_add_epi32(b, dot(second + i, packedOutput_.data() + hiddenSize_ + i));
        }
        // The absolute-bound certificate covers all lanes and partial sums.
        return horizontalSum(_mm256_add_epi32(a, b)) + outputBias_;
    }
#endif

    void updateOutputKernelName(){
#if defined(FORKLIFT_NNUE_FORCE_REFERENCE)
        outputKernelName_ = "scalar64-reference";
        if(residualHiddenSize_) outputKernelName_ += "+residual64-reference";
#else
        outputKernelName_ = boundedOutput32_ ? "scalar32" : "scalar64";
#if defined(FORKLIFT_NNUE_HAS_SSE2)
        if(boundedOutput32_ && hiddenScale_ <= std::numeric_limits<int16_t>::max() && hiddenSize_ >= 8){
            outputKernelName_ = "sse2";
#if defined(FORKLIFT_NNUE_HAS_AVX2)
            if(!packedOutput_.empty()) outputKernelName_ = "avx2";
            if(!packedR8_.empty()){
                outputKernelName_ += "+residual-fused-avx2";
                return;
            }
#endif
        }
#endif
        if(!residualHiddenSize_) return;
        if(!boundedResidual32Count_){
            outputKernelName_ += "+residual64";
            return;
        }
        const bool mixed = boundedResidual32Count_ != residualHiddenSize_;
#if defined(FORKLIFT_NNUE_HAS_SSE2)
        if(hiddenScale_ <= std::numeric_limits<int16_t>::max() && hiddenSize_ * 2 >= 8){
            outputKernelName_ += mixed ? "+residual-mixed-sse2-64" : "+residual-sse2";
            return;
        }
#endif
        outputKernelName_ += mixed ? "+residual-mixed32-64" : "+residual32";
#endif
    }

    // Keep the original loop independent of the packed/certified kernels so
    // reference builds check clipping, lane order and mixed-width dispatch too.
    int64_t outputResidualReference(const int32_t* firstAccumulator, const int32_t* secondAccumulator) const {
        int64_t output = 0;
        for(size_t neuron = 0; neuron < residualHiddenSize_; neuron++){
            const int16_t* weights = residualWeights_.data() + neuron * hiddenSize_ * 2;
            int64_t sum = residualBias_[neuron];
            for(size_t hidden = 0; hidden < hiddenSize_; hidden++){
                const int32_t first = std::clamp(firstAccumulator[hidden], 0, hiddenScale_);
                const int32_t second = std::clamp(secondAccumulator[hidden], 0, hiddenScale_);
                sum += static_cast<int64_t>(first) * weights[hidden];
                sum += static_cast<int64_t>(second) * weights[hiddenSize_ + hidden];
            }
            // Signed division deliberately truncates toward zero. The direct
            // and residual branches share ONE final A*O division in evaluate.
            const int64_t activation = std::clamp<int64_t>(sum / residualWeightScale_, 0, hiddenScale_);
            output += activation * residualOutputWeights_[neuron];
        }
        // With H<=1024, R<=32, positive int32 scales and int16 weights,
        // both each neuron sum and the combined output fit signed int64.
        return output;
    }

    template<typename Sum, typename Activation>
    Sum residualDotScalar(const Activation* activations, const int16_t* weights, int32_t bias) const {
        Sum sum = bias;
        for(size_t inputIndex = 0; inputIndex < hiddenSize_ * 2; inputIndex++){
            sum += static_cast<Sum>(activations[inputIndex]) * weights[inputIndex];
        }
        return sum;
    }

#if defined(FORKLIFT_NNUE_HAS_SSE2)
    int32_t residualDotSse2(const int16_t* activations, const int16_t* weights, int32_t bias) const {
        __m128i sum = _mm_setzero_si128();
        size_t inputIndex = 0;
        for(; inputIndex + 8 <= hiddenSize_ * 2; inputIndex += 8){
            const __m128i values = _mm_loadu_si128(reinterpret_cast<const __m128i*>(activations + inputIndex));
            const __m128i row = _mm_loadu_si128(reinterpret_cast<const __m128i*>(weights + inputIndex));
            sum = _mm_add_epi32(sum, _mm_madd_epi16(values, row));
        }
        sum = _mm_add_epi32(sum, _mm_srli_si128(sum, 8));
        sum = _mm_add_epi32(sum, _mm_srli_si128(sum, 4));
        int32_t result = _mm_cvtsi128_si32(sum) + bias;
        for(; inputIndex < hiddenSize_ * 2; inputIndex++){
            result += static_cast<int32_t>(activations[inputIndex]) * weights[inputIndex];
        }
        return result;
    }
#endif

    template<typename Activation>
    int64_t outputResidualClipped(const Activation* activations) const {
        int64_t output = 0;
        for(size_t neuron = 0; neuron < residualHiddenSize_; neuron++){
            const int16_t* weights = residualWeights_.data() + neuron * hiddenSize_ * 2;
            int64_t sum;
            if(boundedResidual32_[neuron]){
#if defined(FORKLIFT_NNUE_HAS_SSE2)
                if constexpr(sizeof(Activation) == sizeof(int16_t)){
                    if(hiddenSize_ * 2 >= 8){
                        sum = residualDotSse2(activations, weights, residualBias_[neuron]);
                    } else {
                        sum = residualDotScalar<int32_t>(activations, weights, residualBias_[neuron]);
                    }
                } else
#endif
                {
                    sum = residualDotScalar<int32_t>(activations, weights, residualBias_[neuron]);
                }
            } else {
                sum = residualDotScalar<int64_t>(activations, weights, residualBias_[neuron]);
            }
            const int64_t activation = std::clamp<int64_t>(sum / residualWeightScale_, 0, hiddenScale_);
            output += activation * residualOutputWeights_[neuron];
        }
        return output;
    }

    int64_t outputResidual(const int32_t* firstAccumulator, const int32_t* secondAccumulator) const {
        if(hiddenScale_ <= std::numeric_limits<int16_t>::max()){
            // Fixed scratch has no heap allocation or zero-fill. Only the 2H
            // populated entries are read. Pack once, then reuse for every row.
            int16_t activations[2048];
            size_t hidden = 0;
#if defined(FORKLIFT_NNUE_HAS_SSE2)
            const __m128i zero = _mm_setzero_si128();
            const __m128i ceiling = _mm_set1_epi16(static_cast<int16_t>(hiddenScale_));
            for(; hidden + 8 <= hiddenSize_; hidden += 8){
                const auto clipped = [&](const int32_t* values){
                    const __m128i low = _mm_loadu_si128(reinterpret_cast<const __m128i*>(values));
                    const __m128i high = _mm_loadu_si128(reinterpret_cast<const __m128i*>(values + 4));
                    return _mm_min_epi16(_mm_max_epi16(_mm_packs_epi32(low, high), zero), ceiling);
                };
                _mm_storeu_si128(reinterpret_cast<__m128i*>(activations + hidden), clipped(firstAccumulator + hidden));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(activations + hiddenSize_ + hidden), clipped(secondAccumulator + hidden));
            }
#endif
            for(; hidden < hiddenSize_; hidden++){
                activations[hidden] = static_cast<int16_t>(std::clamp(firstAccumulator[hidden], 0, hiddenScale_));
                activations[hiddenSize_ + hidden] = static_cast<int16_t>(std::clamp(secondAccumulator[hidden], 0, hiddenScale_));
            }
            return outputResidualClipped(activations);
        }
        // Format-valid scales wider than int16 use the same once-clipped
        // layout, with independently certified int32 or fallback int64 dots.
        int32_t activations[2048];
        for(size_t hidden = 0; hidden < hiddenSize_; hidden++){
            activations[hidden] = std::clamp(firstAccumulator[hidden], 0, hiddenScale_);
            activations[hiddenSize_ + hidden] = std::clamp(secondAccumulator[hidden], 0, hiddenScale_);
        }
        return outputResidualClipped(activations);
    }

    template<typename Sum>
    int64_t outputScalar(const int32_t* firstAccumulator, const int32_t* secondAccumulator) const {
        Sum output = outputBias_;
        for(size_t hidden = 0; hidden < hiddenSize_; hidden++){
            const int32_t first = std::clamp(firstAccumulator[hidden], 0, hiddenScale_);
            const int32_t second = std::clamp(secondAccumulator[hidden], 0, hiddenScale_);
            output += static_cast<Sum>(first) * outputWeights_[hidden];
            output += static_cast<Sum>(second) * outputWeights_[hiddenSize_ + hidden];
        }
        return output;
    }

#if defined(FORKLIFT_NNUE_HAS_SSE2)
    int64_t outputSse2(const int32_t* firstAccumulator, const int32_t* secondAccumulator) const {
        const __m128i zero = _mm_setzero_si128();
        const __m128i ceiling = _mm_set1_epi16(static_cast<int16_t>(hiddenScale_));
        __m128i sum = zero;
        size_t hidden = 0;
        for(; hidden + 8 <= hiddenSize_; hidden += 8){
            const auto clipped = [&](const int32_t* values){
                const __m128i low = _mm_loadu_si128(reinterpret_cast<const __m128i*>(values));
                const __m128i high = _mm_loadu_si128(reinterpret_cast<const __m128i*>(values + 4));
                // Saturating to signed int16 before clipping is exact because
                // 0 <= hiddenScale <= INT16_MAX. Even INT32_MIN/MAX inputs
                // therefore produce the same activation as the scalar path.
                return _mm_min_epi16(_mm_max_epi16(_mm_packs_epi32(low, high), zero), ceiling);
            };
            const __m128i first = clipped(firstAccumulator + hidden);
            const __m128i second = clipped(secondAccumulator + hidden);
            const __m128i firstWeights = _mm_loadu_si128(
                reinterpret_cast<const __m128i*>(outputWeights_.data() + hidden));
            const __m128i secondWeights = _mm_loadu_si128(
                reinterpret_cast<const __m128i*>(outputWeights_.data() + hiddenSize_ + hidden));
            sum = _mm_add_epi32(sum, _mm_madd_epi16(first, firstWeights));
            sum = _mm_add_epi32(sum, _mm_madd_epi16(second, secondWeights));
        }
        // Each lane and each horizontal partial sum is covered by the same
        // absolute-bound certificate. Unaligned loads and the scalar tail
        // support arbitrary format-valid hidden sizes without padding.
        sum = _mm_add_epi32(sum, _mm_srli_si128(sum, 8));
        sum = _mm_add_epi32(sum, _mm_srli_si128(sum, 4));
        int32_t output = _mm_cvtsi128_si32(sum) + outputBias_;
        for(; hidden < hiddenSize_; hidden++){
            const int32_t first = std::clamp(firstAccumulator[hidden], 0, hiddenScale_);
            const int32_t second = std::clamp(secondAccumulator[hidden], 0, hiddenScale_);
            output += first * outputWeights_[hidden];
            output += second * outputWeights_[hiddenSize_ + hidden];
        }
        return output;
    }
#endif

    template<typename T>
    static bool readValue(std::ifstream& input, T& value){
        input.read(reinterpret_cast<char*>(&value), static_cast<std::streamsize>(sizeof(T)));
        return static_cast<bool>(input);
    }

    template<typename T>
    static bool readArray(std::ifstream& input, std::vector<T>& values){
        if(values.empty()) return true;
        input.read(reinterpret_cast<char*>(values.data()),
                   static_cast<std::streamsize>(values.size() * sizeof(T)));
        return static_cast<bool>(input);
    }

    static int pieceBucket(PieceType type){
        switch(type){
            case PieceType::Pawn: return 0;
            case PieceType::Knight: return 1;
            case PieceType::Bishop: return 2;
            case PieceType::Rook: return 3;
            case PieceType::Queen: return 4;
            default: return -1;
        }
    }

    static int orientSquare(int square, Color perspective){
        if(perspective == Color::White) return square;
        const int file = square % 8;
        const int rank = 7 - square / 8;
        return rank * 8 + file;
    }

    static size_t featureIndex(const Board& board, Color perspective, int pieceSquare, const Piece& piece){
        const int king = orientSquare(board.findKing(perspective), perspective);
        const int relativeColor = piece.c == perspective ? 0 : 1;
        const int bucket = relativeColor * 5 + pieceBucket(piece.t);
        const int square = orientSquare(pieceSquare, perspective);
        return static_cast<size_t>(king * 640 + bucket * 64 + square);
    }

    static size_t colorIndex(Color color){
        return color == Color::White ? 0U : 1U;
    }

    const int16_t* featureWeights(const Board& board, Color perspective, int square,
                                  const Piece& piece) const {
        return inputWeights_.data() + featureIndex(board, perspective, square, piece) * hiddenSize_;
    }

    void addFeature(const Board& board, Color perspective, int square, const Piece& piece,
                    int sign, std::vector<int32_t>& accumulator) const {
        const int16_t* weights = featureWeights(board, perspective, square, piece);
        for(size_t hidden = 0; hidden < hiddenSize_; hidden++){
            accumulator[hidden] += sign * weights[hidden];
        }
    }

    void refreshPerspective(const Board& board, Color perspective,
                            std::vector<int32_t>& accumulator) const {
        accumulator = hiddenBias_;
        addActiveFeatures(board, perspective, accumulator);
    }

    void addActiveFeatures(const Board& board, Color perspective, std::vector<int32_t>& accumulator) const {
        for(int square = 0; square < 64; square++){
            const Piece piece = board.b[static_cast<size_t>(square)];
            if(isNone(piece) || piece.t == PieceType::King) continue;
            const int bucket = pieceBucket(piece.t);
            if(bucket < 0) continue;
            addFeature(board, perspective, square, piece, 1, accumulator);
        }
    }

    u32 formatVersion_ = 0;
    u32 hiddenSize_ = 0;
    int32_t hiddenScale_ = 0;
    int32_t outputScale_ = 0;
    int32_t outputBias_ = 0;
    u32 residualHiddenSize_ = 0;
    int32_t residualWeightScale_ = 0;
    bool boundedOutput32_ = false;
    std::array<bool, MaxResidualHidden> boundedResidual32_{};
    u32 boundedResidual32Count_ = 0;
    std::vector<int32_t> hiddenBias_;
    std::vector<int16_t> inputWeights_;
    std::vector<int16_t> outputWeights_;
#if defined(FORKLIFT_NNUE_HAS_AVX2)
    std::vector<int16_t> packedOutput_;
    std::vector<int16_t> packedR8_;
#endif
    std::vector<int32_t> residualBias_;
    std::vector<int16_t> residualWeights_;
    std::vector<int16_t> residualOutputWeights_;
    std::string outputKernelName_ = "none";
    std::string source_;
};

#if defined(FORKLIFT_NNUE_HAS_SSE2)
#undef FORKLIFT_NNUE_HAS_SSE2
#endif
#if defined(FORKLIFT_NNUE_HAS_AVX2)
#undef FORKLIFT_NNUE_HAS_AVX2
#endif
