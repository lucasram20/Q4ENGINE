#include "test_framework.h"
#include "core/status.h"
#include "core/types.h"
#include "core/iq_tables.h"

#include <bit>
#include <cmath>
#include <cstdint>
#include <unordered_set>

Q4_TEST(status_ok_and_error) {
    auto ok = q4::Status::ok();
    Q4_EXPECT_TRUE(ok.is_ok());
    Q4_EXPECT_TRUE(static_cast<bool>(ok));
    Q4_EXPECT_TRUE(ok.message().empty());

    auto err = q4::Status::error("bad header");
    Q4_EXPECT_TRUE(!err.is_ok());
    Q4_EXPECT_TRUE(!static_cast<bool>(err));
    Q4_EXPECT_EQ(err.message(), std::string("bad header"));
}

Q4_TEST(block_sizes_match_ad_iq3_s_and_iq2_xs_gguf) {
    Q4_EXPECT_EQ(static_cast<uint32_t>(q4::GGMLType::F32), 0u);
    Q4_EXPECT_EQ(static_cast<uint32_t>(q4::GGMLType::F16), 1u);
    Q4_EXPECT_EQ(static_cast<uint32_t>(q4::GGMLType::Q4_0), 2u);
    Q4_EXPECT_EQ(static_cast<uint32_t>(q4::GGMLType::Q8_0), 8u);
    Q4_EXPECT_EQ(static_cast<uint32_t>(q4::GGMLType::Q4_K), 12u);
    Q4_EXPECT_EQ(static_cast<uint32_t>(q4::GGMLType::Q5_K), 13u);
    Q4_EXPECT_EQ(static_cast<uint32_t>(q4::GGMLType::Q6_K), 14u);
    Q4_EXPECT_EQ(static_cast<uint32_t>(q4::GGMLType::IQ2_XS), 17u);
    Q4_EXPECT_EQ(static_cast<uint32_t>(q4::GGMLType::IQ3_XXS), 18u);
    Q4_EXPECT_EQ(static_cast<uint32_t>(q4::GGMLType::IQ3_S), 21u);
    Q4_EXPECT_EQ(static_cast<uint32_t>(q4::GGMLType::IQ2_S), 22u);
    Q4_EXPECT_EQ(static_cast<uint32_t>(q4::GGMLType::IQ4_XS), 23u);
    Q4_EXPECT_EQ(static_cast<uint32_t>(q4::GGMLType::BF16), 30u);

    Q4_EXPECT_EQ(sizeof(q4::BlockQ4_0), 18u);
    Q4_EXPECT_EQ(sizeof(q4::BlockQ8_0), 34u);
    Q4_EXPECT_EQ(sizeof(q4::BlockQ4_K), 144u);
    Q4_EXPECT_EQ(sizeof(q4::BlockQ5_K), 176u);
    Q4_EXPECT_EQ(sizeof(q4::BlockQ6_K), 210u);
    Q4_EXPECT_EQ(sizeof(q4::BlockIQ2_XS), 74u);
    Q4_EXPECT_EQ(sizeof(q4::BlockIQ3_XXS), 98u);
    Q4_EXPECT_EQ(sizeof(q4::BlockIQ3_S), 110u);
    Q4_EXPECT_EQ(sizeof(q4::BlockIQ2_S), 82u);
    Q4_EXPECT_EQ(sizeof(q4::BlockIQ4_XS), 136u);

    Q4_EXPECT_EQ(q4::block_size(q4::GGMLType::F32), 1u);
    Q4_EXPECT_EQ(q4::block_size(q4::GGMLType::F16), 1u);
    Q4_EXPECT_EQ(q4::block_size(q4::GGMLType::BF16), 1u);
    Q4_EXPECT_EQ(q4::block_size(q4::GGMLType::Q4_0), 32u);
    Q4_EXPECT_EQ(q4::block_size(q4::GGMLType::Q8_0), 32u);
    Q4_EXPECT_EQ(q4::block_size(q4::GGMLType::Q4_K), 256u);
    Q4_EXPECT_EQ(q4::block_size(q4::GGMLType::Q5_K), 256u);
    Q4_EXPECT_EQ(q4::block_size(q4::GGMLType::Q6_K), 256u);
    Q4_EXPECT_EQ(q4::block_size(q4::GGMLType::IQ2_XS), 256u);
    Q4_EXPECT_EQ(q4::block_size(q4::GGMLType::IQ3_XXS), 256u);
    Q4_EXPECT_EQ(q4::block_size(q4::GGMLType::IQ3_S), 256u);
    Q4_EXPECT_EQ(q4::block_size(q4::GGMLType::IQ2_S), 256u);
    Q4_EXPECT_EQ(q4::block_size(q4::GGMLType::IQ4_XS), 256u);

    Q4_EXPECT_EQ(q4::type_size(q4::GGMLType::F32), 4u);
    Q4_EXPECT_EQ(q4::type_size(q4::GGMLType::F16), 2u);
    Q4_EXPECT_EQ(q4::type_size(q4::GGMLType::BF16), 2u);
    Q4_EXPECT_EQ(q4::type_size(q4::GGMLType::Q4_0), 18u);
    Q4_EXPECT_EQ(q4::type_size(q4::GGMLType::Q8_0), 34u);
    Q4_EXPECT_EQ(q4::type_size(q4::GGMLType::Q4_K), 144u);
    Q4_EXPECT_EQ(q4::type_size(q4::GGMLType::Q5_K), 176u);
    Q4_EXPECT_EQ(q4::type_size(q4::GGMLType::Q6_K), 210u);
    Q4_EXPECT_EQ(q4::type_size(q4::GGMLType::IQ2_XS), 74u);
    Q4_EXPECT_EQ(q4::type_size(q4::GGMLType::IQ3_XXS), 98u);
    Q4_EXPECT_EQ(q4::type_size(q4::GGMLType::IQ3_S), 110u);
    Q4_EXPECT_EQ(q4::type_size(q4::GGMLType::IQ2_S), 82u);
    Q4_EXPECT_EQ(q4::type_size(q4::GGMLType::IQ4_XS), 136u);

    // Verified against live AtomicChat AD-IQ3_S.gguf & AD-IQ2_XS.gguf tensor strides:
    Q4_EXPECT_EQ(q4::row_bytes(q4::GGMLType::F32, 2048), 8192u);
    Q4_EXPECT_EQ(q4::row_bytes(q4::GGMLType::BF16, 2048), 4096u);
    Q4_EXPECT_EQ(q4::row_bytes(q4::GGMLType::Q4_0, 128), 72u);
    Q4_EXPECT_EQ(q4::row_bytes(q4::GGMLType::Q8_0, 2048), 2176u);
    Q4_EXPECT_EQ(q4::row_bytes(q4::GGMLType::Q4_K, 512), 288u);
    Q4_EXPECT_EQ(q4::row_bytes(q4::GGMLType::Q5_K, 256), 176u);
    Q4_EXPECT_EQ(q4::row_bytes(q4::GGMLType::Q5_K, 8192), 5632u);
    Q4_EXPECT_EQ(q4::row_bytes(q4::GGMLType::Q6_K, 512), 420u);
    Q4_EXPECT_EQ(q4::row_bytes(q4::GGMLType::Q6_K, 2048), 1680u);
    Q4_EXPECT_EQ(q4::row_bytes(q4::GGMLType::IQ2_XS, 2048), 592u);
    Q4_EXPECT_EQ(q4::row_bytes(q4::GGMLType::IQ3_XXS, 512), 196u);
    Q4_EXPECT_EQ(q4::row_bytes(q4::GGMLType::IQ3_S, 2048), 880u);
    Q4_EXPECT_EQ(q4::row_bytes(q4::GGMLType::IQ2_S, 2048), 656u);
    Q4_EXPECT_EQ(q4::row_bytes(q4::GGMLType::IQ4_XS, 2048), 1088u);

    // Unknown and invalid inputs return 0
    const auto invalid_type = static_cast<q4::GGMLType>(999);
    Q4_EXPECT_EQ(q4::block_size(invalid_type), 0u);
    Q4_EXPECT_EQ(q4::type_size(invalid_type), 0u);
    Q4_EXPECT_EQ(q4::row_bytes(invalid_type, 256), 0u);
    Q4_EXPECT_EQ(q4::row_bytes(q4::GGMLType::Q4_0, 16), 0u);
    Q4_EXPECT_EQ(q4::row_bytes(q4::GGMLType::Q4_0, -32), 0u);
    Q4_EXPECT_EQ(q4::row_bytes(q4::GGMLType::Q5_K, 128), 0u);
    Q4_EXPECT_EQ(q4::row_bytes(q4::GGMLType::Q6_K, 128), 0u);
    Q4_EXPECT_EQ(q4::row_bytes(q4::GGMLType::IQ2_XS, 128), 0u);
    Q4_EXPECT_EQ(q4::row_bytes(q4::GGMLType::IQ3_XXS, 128), 0u);
    Q4_EXPECT_EQ(q4::row_bytes(q4::GGMLType::IQ2_S, 128), 0u);

    q4::TensorDesc td;
    td.name = "token_embd.weight";
    td.type = q4::GGMLType::Q8_0;
    td.n_dims = 2;
    td.dims[0] = 2048;
    td.dims[1] = 248320;
    td.file_offset = 4096;
    td.n_bytes = q4::row_bytes(td.type, static_cast<int64_t>(td.dims[0])) * td.dims[1];
    Q4_EXPECT_EQ(td.n_bytes, 2176ULL * 248320ULL);
}

Q4_TEST(fp16_bf16_conversion) {
    Q4_EXPECT_NEAR(q4::fp16_to_fp32(0x3C00), 1.0f, 1e-6f);
    Q4_EXPECT_NEAR(q4::fp16_to_fp32(0xBC00), -1.0f, 1e-6f);
    Q4_EXPECT_NEAR(q4::fp16_to_fp32(0x0000), 0.0f, 1e-9f);
    Q4_EXPECT_NEAR(q4::fp16_to_fp32(0x0001), 5.960464477539063e-8f, 1e-12f);
    Q4_EXPECT_NEAR(q4::fp16_to_fp32(0x8001), -5.960464477539063e-8f, 1e-12f);
    Q4_EXPECT_TRUE(std::signbit(q4::fp16_to_fp32(0x8000)));
    Q4_EXPECT_TRUE(std::isinf(q4::fp16_to_fp32(0x7C00)));
    Q4_EXPECT_TRUE(std::isinf(q4::fp16_to_fp32(0xFC00)) && std::signbit(q4::fp16_to_fp32(0xFC00)));
    Q4_EXPECT_TRUE(std::isnan(q4::fp16_to_fp32(0x7E00)));

    Q4_EXPECT_NEAR(q4::bf16_to_fp32(0x3F80), 1.0f, 1e-6f);
    Q4_EXPECT_NEAR(q4::bf16_to_fp32(0xC000), -2.0f, 1e-6f);
    Q4_EXPECT_NEAR(q4::bf16_to_fp32(0x0000), 0.0f, 1e-9f);
}

Q4_TEST(iq_tables_sanity) {
    constexpr int8_t expected_iq4nl[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10,
           1,   13,  25,  38,  53,  69,  89, 113
    };
    Q4_EXPECT_EQ(sizeof(q4::kIQ4NLValues) / sizeof(q4::kIQ4NLValues[0]), 16u);
    for (int i = 0; i < 16; ++i) {
        Q4_EXPECT_EQ(q4::kIQ4NLValues[i], expected_iq4nl[i]);
    }

    Q4_EXPECT_EQ(sizeof(q4::kIQ3SGrid) / sizeof(q4::kIQ3SGrid[0]), 512u);
    Q4_EXPECT_EQ(q4::kIQ3SGrid[0], 0x01010101u);
    Q4_EXPECT_EQ(q4::kIQ3SGrid[511], 0x0f0f0101u);

    std::unordered_set<uint32_t> unique_entries;
    unique_entries.reserve(512);
    uint64_t fnv = 14695981039346656037ULL;
    // Every IQ3_S grid byte is odd in {1, 3, 5, 7, 9, 11, 13, 15}
    for (int i = 0; i < 512; ++i) {
        uint32_t g = q4::kIQ3SGrid[i];
        unique_entries.insert(g);
        fnv = (fnv ^ static_cast<uint64_t>(g)) * 1099511628211ULL;
        for (int b = 0; b < 4; ++b) {
            uint8_t v = static_cast<uint8_t>((g >> (8 * b)) & 0xFF);
            Q4_EXPECT_TRUE((v & 1) == 1 && v <= 15);
        }
    }
    Q4_EXPECT_EQ(unique_entries.size(), 512u);
    Q4_EXPECT_EQ(fnv, 0x046782a8383af15bULL);
}

Q4_TEST(iq2_and_iq3xxs_tables_sanity) {
    // kSignsIQ2XS[128]: low 7 bits equal index, even popcount parity
    Q4_EXPECT_EQ(sizeof(q4::kSignsIQ2XS) / sizeof(q4::kSignsIQ2XS[0]), 128u);
    Q4_EXPECT_EQ(q4::kSignsIQ2XS[0], 0u);
    Q4_EXPECT_EQ(q4::kSignsIQ2XS[127], 255u);
    std::unordered_set<uint8_t> unique_signs;
    unique_signs.reserve(128);
    uint64_t fnv_signs = 14695981039346656037ULL;
    for (uint32_t i = 0; i < 128; ++i) {
        const uint8_t s = q4::kSignsIQ2XS[i];
        Q4_EXPECT_EQ(static_cast<uint32_t>(s & 0x7Fu), i);
        Q4_EXPECT_EQ(std::popcount(s) & 1, 0);
        unique_signs.insert(s);
        fnv_signs = (fnv_signs ^ static_cast<uint64_t>(s)) * 1099511628211ULL;
    }
    Q4_EXPECT_EQ(unique_signs.size(), 128u);
    Q4_EXPECT_EQ(fnv_signs, 0xf19ba8f8c3292ba5ULL);

    // kIQ2XSGrid[512]: 8 bytes per entry in {0x08, 0x19, 0x2b}
    Q4_EXPECT_EQ(sizeof(q4::kIQ2XSGrid) / sizeof(q4::kIQ2XSGrid[0]), 512u);
    Q4_EXPECT_EQ(q4::kIQ2XSGrid[0], 0x0808080808080808ULL);
    Q4_EXPECT_EQ(q4::kIQ2XSGrid[511], 0x2b2b2b2b2b2b2b2bULL);
    std::unordered_set<uint64_t> unique_iq2xs;
    unique_iq2xs.reserve(512);
    uint64_t fnv_iq2xs = 14695981039346656037ULL;
    for (int i = 0; i < 512; ++i) {
        const uint64_t g = q4::kIQ2XSGrid[i];
        unique_iq2xs.insert(g);
        fnv_iq2xs = (fnv_iq2xs ^ g) * 1099511628211ULL;
        for (int b = 0; b < 8; ++b) {
            const uint8_t v = static_cast<uint8_t>((g >> (8 * b)) & 0xFFu);
            Q4_EXPECT_TRUE(v == 0x08u || v == 0x19u || v == 0x2bu);
        }
    }
    Q4_EXPECT_EQ(unique_iq2xs.size(), 512u);
    Q4_EXPECT_EQ(fnv_iq2xs, 0x7328de7db0e6bc0aULL);

    // kIQ2SGrid[1024]: 8 bytes per entry in {0x08, 0x19, 0x2b}
    Q4_EXPECT_EQ(sizeof(q4::kIQ2SGrid) / sizeof(q4::kIQ2SGrid[0]), 1024u);
    Q4_EXPECT_EQ(q4::kIQ2SGrid[0], 0x0808080808080808ULL);
    Q4_EXPECT_EQ(q4::kIQ2SGrid[1023], 0x2b2b2b2b2b2b2b2bULL);
    std::unordered_set<uint64_t> unique_iq2s;
    unique_iq2s.reserve(1024);
    uint64_t fnv_iq2s = 14695981039346656037ULL;
    for (int i = 0; i < 1024; ++i) {
        const uint64_t g = q4::kIQ2SGrid[i];
        unique_iq2s.insert(g);
        fnv_iq2s = (fnv_iq2s ^ g) * 1099511628211ULL;
        for (int b = 0; b < 8; ++b) {
            const uint8_t v = static_cast<uint8_t>((g >> (8 * b)) & 0xFFu);
            Q4_EXPECT_TRUE(v == 0x08u || v == 0x19u || v == 0x2bu);
        }
    }
    Q4_EXPECT_EQ(unique_iq2s.size(), 1024u);
    Q4_EXPECT_EQ(fnv_iq2s, 0x46217f96b769fad5ULL);

    // kIQ3XXSGrid[256]: 4 even bytes per entry in {4, 12, 20, 28, 36, 44, 52, 62}
    Q4_EXPECT_EQ(sizeof(q4::kIQ3XXSGrid) / sizeof(q4::kIQ3XXSGrid[0]), 256u);
    Q4_EXPECT_EQ(q4::kIQ3XXSGrid[0], 0x04040404u);
    Q4_EXPECT_EQ(q4::kIQ3XXSGrid[255], 0x3e341c04u);
    std::unordered_set<uint32_t> unique_iq3xxs;
    unique_iq3xxs.reserve(256);
    uint64_t fnv_iq3xxs = 14695981039346656037ULL;
    for (int i = 0; i < 256; ++i) {
        const uint32_t g = q4::kIQ3XXSGrid[i];
        unique_iq3xxs.insert(g);
        fnv_iq3xxs = (fnv_iq3xxs ^ static_cast<uint64_t>(g)) * 1099511628211ULL;
        for (int b = 0; b < 4; ++b) {
            const uint8_t v = static_cast<uint8_t>((g >> (8 * b)) & 0xFFu);
            Q4_EXPECT_TRUE((v & 1u) == 0u && v >= 4u && v <= 62u && (v == 62u || (v % 8u) == 4u));
        }
    }
    Q4_EXPECT_EQ(unique_iq3xxs.size(), 256u);
    Q4_EXPECT_EQ(fnv_iq3xxs, 0xad67a04de7629a07ULL);
}

int main() {
    return q4test::run_all();
}
