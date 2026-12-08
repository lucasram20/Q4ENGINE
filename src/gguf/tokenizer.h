#pragma once
#include "core/status.h"
#include "gguf/gguf_reader.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace q4 {

struct ChatMessage {
    std::string role;
    std::string content;
};

class Tokenizer {
public:
    /// Loads GPT-2 BPE vocabulary, merges, token types, and special IDs from a parsed GGUF header.
    Status load(const GGUFReader& reader);

    /// Encodes UTF-8 text into token IDs (matching special tokens atomically when parse_special=true).
    std::vector<int32_t> encode(const std::string& text, bool parse_special = true) const;

    /// Decodes a sequence of token IDs back into raw UTF-8/byte text.
    std::string decode(const std::vector<int32_t>& ids) const;

    /// Decodes a single token ID into its raw text representation (empty if out of range).
    std::string decode_token(int32_t id) const;

    /// Formats messages using the Qwen4 ChatML and thinking prompt template.
    std::string format_chat(const std::vector<ChatMessage>& msgs, bool enable_thinking = true) const;

    int32_t eos_id() const { return eos_id_; }
    int32_t bos_id() const { return bos_id_; }
    int32_t im_start_id() const { return im_start_id_; }
    int32_t im_end_id() const { return im_end_id_; }
    int32_t think_start_id() const { return think_start_id_; }
    int32_t think_end_id() const { return think_end_id_; }
    size_t vocab_size() const { return decode_pieces_.size(); }

private:
    struct MergeEntry {
        uint32_t rank = 0;
        int32_t merged_id = -1;
    };

    struct SpecialToken {
        std::string text;
        int32_t id = -1;
    };

    void encode_span(const char* data, size_t len, std::vector<int32_t>& out) const;
    void bpe_encode_piece(const char* data, size_t len, std::vector<int32_t>& out) const;

    int32_t eos_id_ = -1;
    int32_t bos_id_ = -1;
    int32_t im_start_id_ = -1;
    int32_t im_end_id_ = -1;
    int32_t think_start_id_ = -1;
    int32_t think_end_id_ = -1;
    bool ignore_merges_ = false;

    std::vector<std::string> decode_pieces_;
    std::vector<int32_t> token_types_;
    std::unordered_map<std::string, int32_t> token_to_id_;
    std::unordered_map<uint64_t, MergeEntry> merge_ranks_;
    std::array<int32_t, 256> byte_to_token_{};
    std::array<std::string, 256> byte_to_gpt2_{};
    std::array<std::vector<SpecialToken>, 256> special_by_first_byte_{};
};

} // namespace q4
