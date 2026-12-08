#include "test_framework.h"
#include "core/status.h"
#include "core/types.h"
#include "core/iq_tables.h"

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

Q4_TEST(block_sizes_match_ad_iq3_s_gguf) {
    Q4_EXPECT_EQ(sizeof(q4::BlockQ4_0), 18u);
    Q4_EXPECT_EQ(sizeof(q4::BlockQ8_0), 34u);
    Q4_EXPECT_EQ(sizeof(q4::BlockQ4_K), 144u);
    Q4_EXPECT_EQ(sizeof(q4::BlockIQ3_S), 110u);
    Q4_EXPECT_EQ(sizeof(q4::BlockIQ4_XS), 136u);

    Q4_EXPECT_EQ(q4::block_size(q4::GGMLType::F32), 1u);
    Q4_EXPECT_EQ(q4::block_size(q4::GGMLType::F16), 1u);
    Q4_EXPECT_EQ(q4::block_size(q4::GGMLType::BF16), 1u);
    Q4_EXPECT_EQ(q4::block_size(q4::GGMLType::Q4_0), 32u);
    Q4_EXPECT_EQ(q4::block_size(q4::GGMLType::Q8_0), 32u);
    Q4_EXPECT_EQ(q4::block_size(q4::GGMLType::Q4_K), 256u);
    Q4_EXPECT_EQ(q4::block_size(q4::GGMLType::IQ3_S), 256u);
    Q4_EXPECT_EQ(q4::block_size(q4::GGMLType::IQ4_XS), 256u);

    Q4_EXPECT_EQ(q4::type_size(q4::GGMLType::F32), 4u);
    Q4_EXPECT_EQ(q4::type_size(q4::GGMLType::F16), 2u);
    Q4_EXPECT_EQ(q4::type_size(q4::GGMLType::BF16), 2u);
    Q4_EXPECT_EQ(q4::type_size(q4::GGMLType::Q4_0), 18u);
    Q4_EXPECT_EQ(q4::type_size(q4::GGMLType::Q8_0), 34u);
    Q4_EXPECT_EQ(q4::type_size(q4::GGMLType::Q4_K), 144u);
    Q4_EXPECT_EQ(q4::type_size(q4::GGMLType::IQ3_S), 110u);
    Q4_EXPECT_EQ(q4::type_size(q4::GGMLType::IQ4_XS), 136u);

    // Verified against live AtomicChat AD-IQ3_S.gguf tensor offsets:
    Q4_EXPECT_EQ(q4::row_bytes(q4::GGMLType::F32, 2048), 8192u);
    Q4_EXPECT_EQ(q4::row_bytes(q4::GGMLType::BF16, 2048), 4096u);
    Q4_EXPECT_EQ(q4::row_bytes(q4::GGMLType::Q4_0, 128), 72u);
    Q4_EXPECT_EQ(q4::row_bytes(q4::GGMLType::Q8_0, 2048), 2176u);
    Q4_EXPECT_EQ(q4::row_bytes(q4::GGMLType::Q4_K, 512), 288u);
    Q4_EXPECT_EQ(q4::row_bytes(q4::GGMLType::IQ4_XS, 2048), 1088u);
    Q4_EXPECT_EQ(q4::row_bytes(q4::GGMLType::IQ3_S, 2048), 880u);

    // Unknown and invalid inputs return 0
    const auto invalid_type = static_cast<q4::GGMLType>(999);
    Q4_EXPECT_EQ(q4::block_size(invalid_type), 0u);
    Q4_EXPECT_EQ(q4::type_size(invalid_type), 0u);
    Q4_EXPECT_EQ(q4::row_bytes(invalid_type, 256), 0u);
    Q4_EXPECT_EQ(q4::row_bytes(q4::GGMLType::Q4_0, 16), 0u);
    Q4_EXPECT_EQ(q4::row_bytes(q4::GGMLType::Q4_0, -32), 0u);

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

int main() {
    return q4test::run_all();
}
