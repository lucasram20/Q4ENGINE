#include "test_framework.h"
#include "gguf/gguf_reader.h"
#include "gguf/tokenizer.h"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

struct TempFileGuard {
    std::wstring path;
    explicit TempFileGuard(std::wstring p) : path(std::move(p)) {}
    ~TempFileGuard() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
};

void write_u8(std::ofstream& f, uint8_t v) {
    f.write(reinterpret_cast<const char*>(&v), sizeof(v));
}
void write_u32(std::ofstream& f, uint32_t v) {
    f.write(reinterpret_cast<const char*>(&v), sizeof(v));
}
void write_i32(std::ofstream& f, int32_t v) {
    f.write(reinterpret_cast<const char*>(&v), sizeof(v));
}
void write_u64(std::ofstream& f, uint64_t v) {
    f.write(reinterpret_cast<const char*>(&v), sizeof(v));
}
void write_gguf_str(std::ofstream& f, const std::string& s) {
    write_u64(f, static_cast<uint64_t>(s.size()));
    if (!s.empty()) {
        f.write(s.data(), static_cast<std::streamsize>(s.size()));
    }
}

void write_kv_str(std::ofstream& f, const std::string& key, const std::string& val) {
    write_gguf_str(f, key);
    write_u32(f, 8u); // GGUF_TYPE_STRING
    write_gguf_str(f, val);
}

void write_kv_u32(std::ofstream& f, const std::string& key, uint32_t val) {
    write_gguf_str(f, key);
    write_u32(f, 4u); // GGUF_TYPE_UINT32
    write_u32(f, val);
}

void write_kv_bool(std::ofstream& f, const std::string& key, bool val) {
    write_gguf_str(f, key);
    write_u32(f, 7u); // GGUF_TYPE_BOOL
    write_u8(f, val ? 1u : 0u);
}

void write_kv_str_array(std::ofstream& f, const std::string& key, const std::vector<std::string>& vals) {
    write_gguf_str(f, key);
    write_u32(f, 9u); // GGUF_TYPE_ARRAY
    write_u32(f, 8u); // elem STRING
    write_u64(f, static_cast<uint64_t>(vals.size()));
    for (const auto& v : vals) {
        write_gguf_str(f, v);
    }
}

void write_kv_i32_array(std::ofstream& f, const std::string& key, const std::vector<int32_t>& vals) {
    write_gguf_str(f, key);
    write_u32(f, 9u); // GGUF_TYPE_ARRAY
    write_u32(f, 5u); // elem INT32
    write_u64(f, static_cast<uint64_t>(vals.size()));
    for (int32_t v : vals) {
        write_i32(f, v);
    }
}

std::string cp_to_utf8(uint32_t cp) {
    std::string out;
    if (cp <= 0x7Fu) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
    return out;
}

std::vector<std::string> make_gpt2_base_256() {
    std::vector<std::string> res(256);
    std::vector<bool> direct(256, false);
    for (int b = '!'; b <= '~'; ++b) direct[static_cast<size_t>(b)] = true;
    for (int b = 0xA1; b <= 0xAC; ++b) direct[static_cast<size_t>(b)] = true;
    for (int b = 0xAE; b <= 0xFF; ++b) direct[static_cast<size_t>(b)] = true;
    uint32_t extra = 256;
    for (int b = 0; b < 256; ++b) {
        if (direct[static_cast<size_t>(b)]) {
            res[static_cast<size_t>(b)] = cp_to_utf8(static_cast<uint32_t>(b));
        } else {
            res[static_cast<size_t>(b)] = cp_to_utf8(extra++);
        }
    }
    return res;
}

std::string gpt2_encode_bytes(const std::vector<std::string>& base256, const std::string& raw) {
    std::string out;
    for (unsigned char c : raw) {
        out += base256[c];
    }
    return out;
}

struct SynthSpec {
    std::string pre = "qwen4";
    bool include_ignore_merges_kv = false;
    bool ignore_merges_val = false;
    std::vector<std::string> extra_normal_tokens;
    std::vector<std::string> merges;
};

void write_synthetic_tokenizer_gguf(const std::wstring& path, const SynthSpec& spec) {
    auto base256 = make_gpt2_base_256();
    std::vector<std::string> tokens = base256;
    std::vector<int32_t> types(256, 1);

    for (const auto& t : spec.extra_normal_tokens) {
        tokens.push_back(t);
        types.push_back(1);
    }

    const uint32_t bos_id = static_cast<uint32_t>(tokens.size());
    tokens.push_back("<|endoftext|>");
    types.push_back(3);

    const uint32_t im_start_id = static_cast<uint32_t>(tokens.size());
    (void)im_start_id;
    tokens.push_back("<|im_start|>");
    types.push_back(3);

    const uint32_t eos_id = static_cast<uint32_t>(tokens.size());
    tokens.push_back("<|im_end|>");
    types.push_back(3);

    tokens.push_back("<think>");
    types.push_back(3);

    tokens.push_back("</think>");
    types.push_back(3);

    tokens.push_back("[PAD_TEST]");
    types.push_back(5);

    std::ofstream f(path, std::ios::binary);
    f.write("GGUF", 4);
    write_u32(f, 3u); // version 3
    write_u64(f, 0u); // n_tensors = 0

    uint64_t n_kv = 7u + (spec.include_ignore_merges_kv ? 1u : 0u);
    write_u64(f, n_kv);

    write_kv_str(f, "tokenizer.ggml.model", "gpt2");
    write_kv_str(f, "tokenizer.ggml.pre", spec.pre);
    if (spec.include_ignore_merges_kv) {
        write_kv_bool(f, "tokenizer.ggml.ignore_merges", spec.ignore_merges_val);
    }
    write_kv_str_array(f, "tokenizer.ggml.tokens", tokens);
    write_kv_i32_array(f, "tokenizer.ggml.token_type", types);
    write_kv_str_array(f, "tokenizer.ggml.merges", spec.merges);
    write_kv_u32(f, "tokenizer.ggml.bos_token_id", bos_id);
    write_kv_u32(f, "tokenizer.ggml.eos_token_id", eos_id);

    // Pad to 32-byte alignment
    const auto pos = static_cast<uint64_t>(f.tellp());
    const uint64_t rem = pos % 32u;
    if (rem != 0u) {
        for (uint64_t i = 0; i < 32u - rem; ++i) write_u8(f, 0u);
    }
}

} // namespace

Q4_TEST(synthetic_bpe_priority_and_roundtrip) {
    const std::wstring path = L"test_tok_synth_bpe.gguf";
    TempFileGuard guard(path);
    auto b256 = make_gpt2_base_256();

    SynthSpec spec;
    spec.pre = "gpt2";
    spec.include_ignore_merges_kv = true;
    spec.ignore_merges_val = false;
    spec.extra_normal_tokens = {
        "bc",                                   // 256
        "ab",                                   // 257
        "abc",                                  // 258
        "he",                                   // 259
        "hel",                                  // 260
        "lo",                                   // 261
        "hello",                                // 262
        gpt2_encode_bytes(b256, " w"),          // 263
        gpt2_encode_bytes(b256, " wo"),         // 264
        gpt2_encode_bytes(b256, " wor"),        // 265
        gpt2_encode_bytes(b256, " worl"),       // 266
        gpt2_encode_bytes(b256, " world"),      // 267
        gpt2_encode_bytes(b256, "  "),          // 268
        gpt2_encode_bytes(b256, "    "),        // 269
        gpt2_encode_bytes(b256, "\n\n"),        // 270
        "'s",                                   // 271
    };
    const std::string sp = b256[static_cast<size_t>(' ')];
    const std::string nl = b256[static_cast<size_t>('\n')];
    spec.merges = {
        "b c",                                  // rank 0 (higher priority than "a b")
        "a b",                                  // rank 1
        "a bc",                                 // rank 2
        "h e",                                  // rank 3
        "he l",                                 // rank 4
        "l o",                                  // rank 5
        "hel lo",                               // rank 6
        sp + " w",                              // rank 7
        gpt2_encode_bytes(b256, " w") + " o",   // rank 8
        gpt2_encode_bytes(b256, " wo") + " r",  // rank 9
        gpt2_encode_bytes(b256, " wor") + " l", // rank 10
        gpt2_encode_bytes(b256, " worl") + " d",// rank 11
        sp + " " + sp,                          // rank 12
        sp + sp + " " + sp + sp,                // rank 13
        nl + " " + nl,                          // rank 14
        "' s",                                  // rank 15
    };

    write_synthetic_tokenizer_gguf(path, spec);

    q4::GGUFReader reader;
    Q4_EXPECT_TRUE(reader.open(path).is_ok());

    q4::Tokenizer tok;
    Q4_EXPECT_TRUE(tok.load(reader).is_ok());
    Q4_EXPECT_EQ(tok.vocab_size(), static_cast<size_t>(256 + 16 + 6));

    // Check merge order: "abc" -> rank 0 ("b c") then rank 2 ("a bc") => [258]
    auto abc_ids = tok.encode("abc", true);
    Q4_EXPECT_EQ(abc_ids.size(), static_cast<size_t>(1));
    Q4_EXPECT_EQ(abc_ids[0], 258);

    // "abd" -> no "b d" merge, so "a b" (rank 1) => [257 ("ab"), 'd']
    auto abd_ids = tok.encode("abd", true);
    Q4_EXPECT_EQ(abd_ids.size(), static_cast<size_t>(2));
    Q4_EXPECT_EQ(abd_ids[0], 257);
    Q4_EXPECT_EQ(abd_ids[1], static_cast<int32_t>('d'));

    // "hello world" -> [262 ("hello"), 267 (" world")]
    auto hw_ids = tok.encode("hello world", true);
    Q4_EXPECT_EQ(hw_ids.size(), static_cast<size_t>(2));
    Q4_EXPECT_EQ(hw_ids[0], 262);
    Q4_EXPECT_EQ(hw_ids[1], 267);
    Q4_EXPECT_EQ(tok.decode(hw_ids), std::string("hello world"));

    // Arbitrary bytes 0..255 + UTF-8 emojis & CJK round-trip
    std::string raw_all_bytes;
    for (int b = 0; b < 256; ++b) raw_all_bytes.push_back(static_cast<char>(b));
    auto raw_ids = tok.encode(raw_all_bytes, false);
    Q4_EXPECT_EQ(tok.decode(raw_ids), raw_all_bytes);

    std::string utf8_text = "hello world! 's \n\n    🎉🚀你好";
    Q4_EXPECT_EQ(tok.decode(tok.encode(utf8_text, false)), utf8_text);

    // Out-of-range decode_token safety
    Q4_EXPECT_EQ(tok.decode_token(-1), std::string(""));
    Q4_EXPECT_EQ(tok.decode_token(999999), std::string(""));
}

Q4_TEST(synthetic_special_tokens_and_chat_template) {
    const std::wstring path = L"test_tok_synth_chat.gguf";
    TempFileGuard guard(path);

    SynthSpec spec;
    spec.pre = "qwen4";
    spec.extra_normal_tokens = {"user", "assistant", "system"};
    write_synthetic_tokenizer_gguf(path, spec);

    q4::GGUFReader reader;
    Q4_EXPECT_TRUE(reader.open(path).is_ok());

    q4::Tokenizer tok;
    Q4_EXPECT_TRUE(tok.load(reader).is_ok());
    Q4_EXPECT_EQ(tok.bos_id(), 259);
    Q4_EXPECT_EQ(tok.im_start_id(), 260);
    Q4_EXPECT_EQ(tok.eos_id(), 261);
    Q4_EXPECT_EQ(tok.im_end_id(), 261);
    Q4_EXPECT_EQ(tok.think_start_id(), 262);
    Q4_EXPECT_EQ(tok.think_end_id(), 263);

    const std::string msg = "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>ok</think>yes";
    auto ids_special = tok.encode(msg, true);
    Q4_EXPECT_TRUE(std::find(ids_special.begin(), ids_special.end(), tok.im_start_id()) != ids_special.end());
    Q4_EXPECT_TRUE(std::find(ids_special.begin(), ids_special.end(), tok.im_end_id()) != ids_special.end());
    Q4_EXPECT_TRUE(std::find(ids_special.begin(), ids_special.end(), tok.think_start_id()) != ids_special.end());
    Q4_EXPECT_TRUE(std::find(ids_special.begin(), ids_special.end(), tok.think_end_id()) != ids_special.end());
    Q4_EXPECT_EQ(tok.decode(ids_special), msg);

    auto ids_plain = tok.encode(msg, false);
    Q4_EXPECT_TRUE(std::find(ids_plain.begin(), ids_plain.end(), tok.im_start_id()) == ids_plain.end());
    Q4_EXPECT_TRUE(std::find(ids_plain.begin(), ids_plain.end(), tok.im_end_id()) == ids_plain.end());
    Q4_EXPECT_TRUE(std::find(ids_plain.begin(), ids_plain.end(), tok.think_start_id()) == ids_plain.end());
    Q4_EXPECT_EQ(tok.decode(ids_plain), msg);

    std::vector<q4::ChatMessage> conv = {{"user", "What is 2+2?"}};
    std::string p_think = tok.format_chat(conv, true);
    Q4_EXPECT_EQ(p_think,
        std::string("<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"
                    "<|im_start|>user\nWhat is 2+2?<|im_end|>\n"
                    "<|im_start|>assistant\n<think>"));

    std::string p_nothink = tok.format_chat(conv, false);
    Q4_EXPECT_EQ(p_nothink,
        std::string("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
                    "<|im_start|>user\nWhat is 2+2?<|im_end|>\n"
                    "<|im_start|>assistant\n<think></think>"));

    std::vector<q4::ChatMessage> multi = {
        {"system", "Be concise."},
        {"user", "Hi"},
        {"assistant", "Hello!"},
        {"user", "Bye"},
    };
    std::string p_multi = tok.format_chat(multi, true);
    Q4_EXPECT_EQ(p_multi,
        std::string("<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"
                    "<|im_start|>system\nBe concise.<|im_end|>\n"
                    "<|im_start|>user\nHi<|im_end|>\n"
                    "<|im_start|>assistant\n<think></think>Hello!<|im_end|>\n"
                    "<|im_start|>user\nBye<|im_end|>\n"
                    "<|im_start|>assistant\n<think>"));
}

Q4_TEST(reject_invalid_tokenizer_metadata) {
    const std::wstring path = L"test_tok_bad.gguf";
    TempFileGuard guard(path);
    {
        std::ofstream f(path, std::ios::binary);
        f.write("GGUF", 4);
        write_u32(f, 3u);
        write_u64(f, 0u);
        write_u64(f, 1u);
        write_kv_str(f, "tokenizer.ggml.model", "llama");
    }
    q4::GGUFReader reader;
    Q4_EXPECT_TRUE(reader.open(path).is_ok());
    q4::Tokenizer tok;
    Q4_EXPECT_TRUE(!tok.load(reader).is_ok());
}

Q4_TEST(live_ad_iq3_s_248320_vocab_roundtrip) {
    const std::wstring path = q4test::find_model_file(L"Qwen4-35B-A3B-Uncensored-AD-IQ3_S.gguf");
    if (path.empty() || !std::filesystem::exists(path)) {
        std::printf("  [SKIP] live model not found\n");
        return;
    }

    q4::GGUFReader reader;
    Q4_EXPECT_TRUE(reader.open(path).is_ok());

    q4::Tokenizer tok;
    auto st = tok.load(reader);
    Q4_EXPECT_TRUE(st.is_ok());
    Q4_EXPECT_EQ(tok.vocab_size(), static_cast<size_t>(248320));
    Q4_EXPECT_EQ(tok.bos_id(), 248044);
    Q4_EXPECT_EQ(tok.im_start_id(), 248045);
    Q4_EXPECT_EQ(tok.eos_id(), 248046);
    Q4_EXPECT_EQ(tok.im_end_id(), 248046);
    Q4_EXPECT_EQ(tok.think_start_id(), 248068);
    Q4_EXPECT_EQ(tok.think_end_id(), 248069);

    Q4_EXPECT_EQ(tok.decode_token(248044), std::string("<|endoftext|>"));
    Q4_EXPECT_EQ(tok.decode_token(248045), std::string("<|im_start|>"));
    Q4_EXPECT_EQ(tok.decode_token(248046), std::string("<|im_end|>"));
    Q4_EXPECT_EQ(tok.decode_token(248068), std::string("<think>"));
    Q4_EXPECT_EQ(tok.decode_token(248069), std::string("</think>"));

    // Empty string
    Q4_EXPECT_TRUE(tok.encode("").empty());
    Q4_EXPECT_EQ(tok.decode({}), std::string(""));

    // Qwen4 single-digit rule: "12345" -> 5 distinct digit tokens
    auto digits = tok.encode("12345", true);
    Q4_EXPECT_EQ(digits.size(), static_cast<size_t>(5));
    Q4_EXPECT_EQ(tok.decode(digits), std::string("12345"));

    // Whole-vocab ignore_merges CJK tokens verified from AD-IQ3_S.gguf
    auto club_ids = tok.encode("俱乐部", true);
    Q4_EXPECT_EQ(club_ids.size(), static_cast<size_t>(1));
    Q4_EXPECT_EQ(club_ids[0], 104328);
    Q4_EXPECT_EQ(tok.decode(club_ids), std::string("俱乐部"));

    // Exact token ID sequence parity against Qwen4 pre-tokenizer + BPE merges
    Q4_EXPECT_TRUE(tok.encode("The capital of France is", true) ==
                   std::vector<int32_t>({760, 6511, 314, 9338, 369}));
    Q4_EXPECT_TRUE(tok.encode("I'm sure you'll agree it's great!", true) ==
                   std::vector<int32_t>({40, 2688, 2617, 488, 3172, 7268, 424, 579, 2172, 0}));
    Q4_EXPECT_TRUE(tok.encode("你好世界！🚀", true) ==
                   std::vector<int32_t>({109266, 96748, 6115, 9008, 248, 222}));
    Q4_EXPECT_TRUE(tok.encode("    return 0;\n", true) ==
                   std::vector<int32_t>({262, 460, 220, 15, 26, 198}));
    Q4_EXPECT_TRUE(tok.encode("   leading   \n\n\t\r\n...hello .world 's 'RE", true) ==
                   std::vector<int32_t>({256, 6187, 32811, 4326, 1076, 14556, 641, 14194, 359, 82, 359, 762}));

    // Round-trips across ASCII, contractions, CJK, emojis, accented UTF-8, and C++ code
    const std::vector<std::string> samples = {
        "The capital of France is Paris. I'm sure you'll agree it's great — isn't it?",
        "你好世界！这是一个测试。🚀🎉🔥 مرحبا بالعالم café naïve München 日本語テスト",
        "#include <vector>\nint main() {\n    // 4-space indent + tabs\n    std::vector<int> v = {1, 23, 456};\r\n\tif (v[0] == 1) {\n\t\treturn 0;\n\t}\n}\n",
        "   leading spaces   and   trailing   \n\n\t\r\n...hello .world 's 'RE",
        "<|im_start|>user\nExplain BPE<|im_end|>\n<|im_start|>assistant\n<think>step 1</think>Byte Pair Encoding!",
    };

    for (const auto& s : samples) {
        auto ids = tok.encode(s, true);
        Q4_EXPECT_TRUE(!ids.empty());
        Q4_EXPECT_EQ(tok.decode(ids), s);

        auto ids_no_sp = tok.encode(s, false);
        Q4_EXPECT_EQ(tok.decode(ids_no_sp), s);
    }

    // Verify special tokens encoded atomically with parse_special=true and NOT atomically with false
    const std::string sp_sample = "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>x</think>y";
    auto sp_ids = tok.encode(sp_sample, true);
    Q4_EXPECT_EQ(sp_ids[0], 248045);
    Q4_EXPECT_TRUE(std::find(sp_ids.begin(), sp_ids.end(), 248046) != sp_ids.end());
    Q4_EXPECT_TRUE(std::find(sp_ids.begin(), sp_ids.end(), 248068) != sp_ids.end());
    Q4_EXPECT_TRUE(std::find(sp_ids.begin(), sp_ids.end(), 248069) != sp_ids.end());

    auto non_sp_ids = tok.encode(sp_sample, false);
    Q4_EXPECT_TRUE(std::find(non_sp_ids.begin(), non_sp_ids.end(), 248045) == non_sp_ids.end());
    Q4_EXPECT_TRUE(std::find(non_sp_ids.begin(), non_sp_ids.end(), 248046) == non_sp_ids.end());
    Q4_EXPECT_TRUE(std::find(non_sp_ids.begin(), non_sp_ids.end(), 248068) == non_sp_ids.end());
    Q4_EXPECT_TRUE(std::find(non_sp_ids.begin(), non_sp_ids.end(), 248069) == non_sp_ids.end());
    Q4_EXPECT_EQ(tok.decode(non_sp_ids), sp_sample);

    // Chat formatting + live encoding with thinking enabled & disabled
    std::vector<q4::ChatMessage> chat = {
        {"system", "You are helpful."},
        {"user", "Write hello world in C++."},
    };
    const std::string prompt_think = tok.format_chat(chat, true);
    auto pt_ids = tok.encode(prompt_think, true);
    Q4_EXPECT_TRUE(!pt_ids.empty());
    Q4_EXPECT_EQ(pt_ids.front(), 248045); // <|im_start|>
    Q4_EXPECT_EQ(pt_ids.back(), 248068);  // <think>
    Q4_EXPECT_EQ(tok.decode(pt_ids), prompt_think);

    const std::string prompt_nothink = tok.format_chat(chat, false);
    auto pnt_ids = tok.encode(prompt_nothink, true);
    Q4_EXPECT_TRUE(pnt_ids.size() >= 2);
    Q4_EXPECT_EQ(pnt_ids.front(), 248045);                  // <|im_start|>
    Q4_EXPECT_EQ(pnt_ids[pnt_ids.size() - 2], 248068);      // <think>
    Q4_EXPECT_EQ(pnt_ids.back(), 248069);                   // </think>
    Q4_EXPECT_EQ(tok.decode(pnt_ids), prompt_nothink);
}

int main() {
    return q4test::run_all();
}
