// This translation unit intentionally includes only the documented public umbrella header.
// It catches missing direct includes and include-order dependencies in the user-facing entry point.
#include "fisk/fisk.hpp"

#include <cstddef>
#include <string>

#include "testing.hpp"

TEST(PublicHeaders, UmbrellaHeaderCompiles)
{
    // Compilation is the contract under test; no runtime behavior is needed here.
}

// Each family of the functions of both strands and of the canonical k-mers, called once through
// the umbrella header alone, with a ComplementScratch where they take one, and the SIMD ones with
// SimdScalar, which every build has. Each call has to hand out one k-mer, or one pair, per window
// of a sequence of valid nucleotides; their values are checked in the tests of each family.
TEST(PublicHeaders, BothStrandsFunctions)
{
    using namespace fisk;
    constexpr Encoding E = Encoding::kACGT;
    constexpr Layout L = Layout::kMSB;
    using Simd = SimdScalar;
    std::string const seq = "ACGTTGCAAGCTTCGATCGGATCCATGCAGTACGTAGCTA";
    std::size_t const k = 5;
    std::size_t const windows = seq.size() - k + 1;
    WordEncoderButterfly<E, L> const encoder;
    auto const packed = pack_sequence_unchecked(seq, encoder);
    ComplementScratch<E, L> complement_scratch;
    auto const mask = make_spaced_kmer_mask<L>("11011");
    auto const kernel = make_spaced_kmer_kernel<BitExtractKernelButterfly<Simd>, L>("11011");
    SpacedKmerMaskForms<L, 1> const mask_forms({"11011"});

    std::size_t count = 0;
    auto const pair = [&](std::size_t, auto const&, auto const&) { ++count; };
    auto const single = [&](std::size_t, auto const&) { ++count; };
    auto const pair_vectors = [&](std::size_t, auto const&, auto const&, std::size_t valid_count) {
        count += valid_count;
    };
    auto const vectors = [&](std::size_t, auto const&, std::size_t valid_count) {
        count += valid_count;
    };
    auto const check = [&](auto&& call) {
        count = 0;
        call();
        EXPECT_EQ(count, windows);
    };

    // K-mers of both strands, and canonical k-mers.
    check([&] { for_each_kmer_fw_rc<InputCheck::kUnchecked, E, L>(seq, k, pair); });
    check([&] { for_each_kmer_canonical<InputCheck::kUnchecked, E, L>(seq, k, single); });
    check([&] { for_each_kmer_fw_rc_ascii_unchecked_chunked_scalar(seq, k, encoder, pair); });
    check([&] {
        for_each_kmer_fw_rc_ascii_unchecked_chunked_simd<Simd>(seq, k, encoder, pair_vectors);
    });
    check([&] {
        for_each_kmer_fw_rc_packed_unchecked_bytewise_scalar(packed, k, complement_scratch, pair);
    });
    check([&] { for_each_kmer_fw_rc_packed_unchecked_bytewise_simd<Simd>(packed, k, pair_vectors); });
    check([&] { for_each_kmer_canonical_ascii_unchecked_chunked_scalar(seq, k, encoder, single); });
    check([&] {
        for_each_kmer_canonical_ascii_unchecked_chunked_simd<Simd>(seq, k, encoder, vectors);
    });
    check([&] { for_each_kmer_canonical_packed_unchecked_bytewise_scalar(packed, k, single); });
    check([&] { for_each_kmer_canonical_packed_unchecked_bytewise_simd<Simd>(packed, k, vectors); });

    // Spaced k-mers of both strands, and canonical spaced k-mers.
    auto const spaced_pair = [&](std::size_t, std::size_t, auto const&, auto const&) { ++count; };
    auto const spaced_single = [&](std::size_t, std::size_t, auto const&) { ++count; };
    BitExtractBitLoop const bit_extract;
    check([&] {
        for_each_spaced_kmer_fw_rc<InputCheck::kUnchecked, E, L>(seq, mask_forms, spaced_pair);
    });
    check([&] {
        for_each_spaced_kmer_canonical<InputCheck::kUnchecked, E, L>(
            seq, mask_forms, spaced_single
        );
    });
    check([&] {
        for_each_spaced_kmer_fw_rc_ascii_unchecked_chunked_scalar(
            seq, mask, encoder, bit_extract, pair
        );
    });
    check([&] {
        for_each_spaced_kmer_fw_rc_ascii_unchecked_chunked_simd(
            seq, kernel, encoder, pair_vectors
        );
    });
    check([&] {
        for_each_spaced_kmer_fw_rc_packed_unchecked_bytewise_scalar(
            packed, mask, bit_extract, complement_scratch, pair
        );
    });
    check([&] {
        for_each_spaced_kmer_fw_rc_packed_unchecked_bytewise_simd(packed, kernel, pair_vectors);
    });
    check([&] {
        for_each_spaced_kmer_canonical_ascii_unchecked_chunked_scalar(
            seq, mask, encoder, bit_extract, single
        );
    });
    check([&] {
        for_each_spaced_kmer_canonical_ascii_unchecked_chunked_simd(seq, kernel, encoder, vectors);
    });
    check([&] {
        for_each_spaced_kmer_canonical_packed_unchecked_bytewise_scalar(
            packed, mask, bit_extract, single
        );
    });
    check([&] {
        for_each_spaced_kmer_canonical_packed_unchecked_bytewise_simd(packed, kernel, vectors);
    });
}
