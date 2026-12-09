#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>

namespace q4 {

enum class GGMLType : uint32_t {
    F32     = 0,
    F16     = 1,
    Q4_0    = 2,
    Q8_0    = 8,
    Q4_K    = 12,
    Q5_K    = 13,
    Q6_K    = 14,
    IQ2_XS  = 17,
    IQ3_XXS = 18,
    IQ3_S   = 21,
    IQ2_S   = 22,
    IQ4_XS  = 23,
    BF16    = 30,
};

#pragma pack(push, 1)
struct BlockQ4_0 {
    uint16_t d;
    uint8_t qs[16];
};

struct BlockQ8_0 {
    uint16_t d;
    int8_t qs[32];
};

struct BlockQ4_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qs[128];
};

struct BlockQ5_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qh[32];
    uint8_t qs[128];
};

struct BlockQ6_K {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    uint16_t d;
};

struct BlockIQ2_XS {
    uint16_t d;
    uint16_t qs[32];
    uint8_t scales[8];
};

struct BlockIQ3_XXS {
    uint16_t d;
    uint8_t qs[96];
};

struct BlockIQ3_S {
    uint16_t d;
    uint8_t qs[64];
    uint8_t qh[8];
    uint8_t signs[32];
    uint8_t scales[4];
};

struct BlockIQ2_S {
    uint16_t d;
    uint8_t qs[64];
    uint8_t qh[8];
    uint8_t scales[8];
};

struct BlockIQ4_XS {
    uint16_t d;
    uint16_t scales_h;
    uint8_t scales_l[4];
    uint8_t qs[128];
};
#pragma pack(pop)

static_assert(sizeof(BlockQ4_0) == 18, "BlockQ4_0 must be 18 bytes");
static_assert(sizeof(BlockQ8_0) == 34, "BlockQ8_0 must be 34 bytes");
static_assert(sizeof(BlockQ4_K) == 144, "BlockQ4_K must be 144 bytes");
static_assert(sizeof(BlockQ5_K) == 176, "BlockQ5_K must be 176 bytes");
static_assert(sizeof(BlockQ6_K) == 210, "BlockQ6_K must be 210 bytes");
static_assert(sizeof(BlockIQ2_XS) == 74, "BlockIQ2_XS must be 74 bytes");
static_assert(sizeof(BlockIQ3_XXS) == 98, "BlockIQ3_XXS must be 98 bytes");
static_assert(sizeof(BlockIQ3_S) == 110, "BlockIQ3_S must be 110 bytes");
static_assert(sizeof(BlockIQ2_S) == 82, "BlockIQ2_S must be 82 bytes");
static_assert(sizeof(BlockIQ4_XS) == 136, "BlockIQ4_XS must be 136 bytes");

constexpr uint32_t block_size(GGMLType t) {
    switch (t) {
        case GGMLType::F32:
        case GGMLType::F16:
        case GGMLType::BF16:    return 1;
        case GGMLType::Q4_0:
        case GGMLType::Q8_0:    return 32;
        case GGMLType::Q4_K:
        case GGMLType::Q5_K:
        case GGMLType::Q6_K:
        case GGMLType::IQ2_XS:
        case GGMLType::IQ3_XXS:
        case GGMLType::IQ3_S:
        case GGMLType::IQ2_S:
        case GGMLType::IQ4_XS:  return 256;
        default:                return 0;
    }
}

constexpr size_t type_size(GGMLType t) {
    switch (t) {
        case GGMLType::F32:     return 4;
        case GGMLType::F16:
        case GGMLType::BF16:    return 2;
        case GGMLType::Q4_0:    return sizeof(BlockQ4_0);
        case GGMLType::Q8_0:    return sizeof(BlockQ8_0);
        case GGMLType::Q4_K:    return sizeof(BlockQ4_K);
        case GGMLType::Q5_K:    return sizeof(BlockQ5_K);
        case GGMLType::Q6_K:    return sizeof(BlockQ6_K);
        case GGMLType::IQ2_XS:  return sizeof(BlockIQ2_XS);
        case GGMLType::IQ3_XXS: return sizeof(BlockIQ3_XXS);
        case GGMLType::IQ3_S:   return sizeof(BlockIQ3_S);
        case GGMLType::IQ2_S:   return sizeof(BlockIQ2_S);
        case GGMLType::IQ4_XS:  return sizeof(BlockIQ4_XS);
        default:                return 0;
    }
}

constexpr size_t row_bytes(GGMLType t, int64_t cols) {
    const uint32_t bs = block_size(t);
    if (bs == 0 || cols < 0 || (cols % static_cast<int64_t>(bs)) != 0) {
        return 0;
    }
    return static_cast<size_t>(cols / static_cast<int64_t>(bs)) * type_size(t);
}

inline float bf16_to_fp32(uint16_t h) {
    const uint32_t u = static_cast<uint32_t>(h) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline float fp16_to_fp32(uint16_t h) {
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

struct TensorDesc {
    std::string name;
    GGMLType type = GGMLType::F32;
    uint32_t n_dims = 0;
    uint64_t dims[4] = {1, 1, 1, 1};
    uint64_t file_offset = 0;
    uint64_t n_bytes = 0;
};

} // namespace q4
