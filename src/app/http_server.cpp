#include "app/http_server.h"

#include <winsock2.h>
#include <ws2tcpip.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <limits>
#include <string_view>

namespace q4 {
namespace json {

const Value* Value::find(const std::string& key) const {
    if (type != Type::Object) {
        return nullptr;
    }
    for (const auto& kv : obj_val) {
        if (kv.first == key) {
            return &kv.second;
        }
    }
    return nullptr;
}

namespace {

constexpr int kMaxJsonDepth = 64;

void append_utf8(uint32_t cp, std::string& out) {
    if (cp <= 0x7Fu) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

class Parser {
public:
    explicit Parser(std::string_view src) : src_(src) {}

    Status parse_root(Value& out) {
        skip_ws();
        Status st = parse_value(out, 0);
        if (!st.is_ok()) {
            return st;
        }
        skip_ws();
        if (pos_ != src_.size()) {
            return Status::error("Trailing characters after JSON value at byte " +
                                 std::to_string(pos_));
        }
        return Status::ok();
    }

private:
    void skip_ws() {
        while (pos_ < src_.size()) {
            const char c = src_[pos_];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
                ++pos_;
            } else {
                break;
            }
        }
    }

    Status parse_value(Value& out, int depth) {
        if (depth > kMaxJsonDepth) {
            return Status::error("JSON exceeds maximum nesting depth");
        }
        skip_ws();
        if (pos_ >= src_.size()) {
            return Status::error("Unexpected end of JSON input");
        }
        const char c = src_[pos_];
        if (c == '{') {
            return parse_object(out, depth + 1);
        }
        if (c == '[') {
            return parse_array(out, depth + 1);
        }
        if (c == '"') {
            out = Value{};
            out.type = Type::String;
            return parse_string(out.str_val);
        }
        if (c == 't') {
            return parse_literal("true", true, out);
        }
        if (c == 'f') {
            return parse_literal("false", false, out);
        }
        if (c == 'n') {
            if (src_.substr(pos_, 4) == "null") {
                pos_ += 4;
                out = Value{};
                out.type = Type::Null;
                return Status::ok();
            }
            return Status::error("Invalid token at byte " + std::to_string(pos_));
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            return parse_number(out);
        }
        return Status::error("Unexpected character at byte " + std::to_string(pos_));
    }

    Status parse_literal(std::string_view lit, bool bval, Value& out) {
        if (src_.substr(pos_, lit.size()) != lit) {
            return Status::error("Invalid boolean literal at byte " + std::to_string(pos_));
        }
        pos_ += lit.size();
        out = Value{};
        out.type = Type::Bool;
        out.bool_val = bval;
        return Status::ok();
    }

    Status parse_hex4(uint32_t& out) {
        if (pos_ + 4 > src_.size()) {
            return Status::error("Truncated \\uXXXX escape at byte " + std::to_string(pos_));
        }
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = src_[pos_ + static_cast<size_t>(i)];
            v <<= 4;
            if (c >= '0' && c <= '9') {
                v |= static_cast<uint32_t>(c - '0');
            } else if (c >= 'a' && c <= 'f') {
                v |= static_cast<uint32_t>(c - 'a' + 10);
            } else if (c >= 'A' && c <= 'F') {
                v |= static_cast<uint32_t>(c - 'A' + 10);
            } else {
                return Status::error("Invalid hex digit in \\uXXXX escape");
            }
        }
        pos_ += 4;
        out = v;
        return Status::ok();
    }

    Status parse_string(std::string& out) {
        if (pos_ >= src_.size() || src_[pos_] != '"') {
            return Status::error("Expected '\"'");
        }
        ++pos_;
        out.clear();
        while (pos_ < src_.size()) {
            const unsigned char uc = static_cast<unsigned char>(src_[pos_]);
            if (uc == '"') {
                ++pos_;
                return Status::ok();
            }
            if (uc < 0x20u) {
                return Status::error("Unescaped control character in JSON string");
            }
            if (uc != '\\') {
                out.push_back(static_cast<char>(uc));
                ++pos_;
                continue;
            }
            ++pos_;
            if (pos_ >= src_.size()) {
                return Status::error("Unterminated escape sequence in JSON string");
            }
            const char esc = src_[pos_++];
            switch (esc) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    uint32_t cp = 0;
                    Status st = parse_hex4(cp);
                    if (!st.is_ok()) {
                        return st;
                    }
                    if (cp >= 0xD800u && cp <= 0xDBFFu) {
                        if (pos_ + 2 > src_.size() || src_[pos_] != '\\' || src_[pos_ + 1] != 'u') {
                            return Status::error("Unpaired UTF-16 high surrogate in JSON string");
                        }
                        pos_ += 2;
                        uint32_t low = 0;
                        st = parse_hex4(low);
                        if (!st.is_ok()) {
                            return st;
                        }
                        if (low < 0xDC00u || low > 0xDFFFu) {
                            return Status::error("Invalid UTF-16 low surrogate in JSON string");
                        }
                        cp = 0x10000u + (((cp - 0xD800u) << 10) | (low - 0xDC00u));
                    } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                        return Status::error("Unexpected UTF-16 low surrogate in JSON string");
                    }
                    append_utf8(cp, out);
                    break;
                }
                default:
                    return Status::error("Invalid JSON escape sequence");
            }
        }
        return Status::error("Unterminated JSON string");
    }

    Status parse_number(Value& out) {
        const size_t start = pos_;
        if (src_[pos_] == '-') {
            ++pos_;
        }
        if (pos_ >= src_.size()) {
            return Status::error("Invalid JSON number");
        }
        if (src_[pos_] == '0') {
            ++pos_;
            if (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') {
                return Status::error("Leading zeros are not allowed in JSON numbers");
            }
        } else if (src_[pos_] >= '1' && src_[pos_] <= '9') {
            while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') {
                ++pos_;
            }
        } else {
            return Status::error("Invalid JSON number");
        }

        bool is_float = false;
        if (pos_ < src_.size() && src_[pos_] == '.') {
            is_float = true;
            ++pos_;
            if (pos_ >= src_.size() || src_[pos_] < '0' || src_[pos_] > '9') {
                return Status::error("Invalid fractional JSON number");
            }
            while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') {
                ++pos_;
            }
        }

        if (pos_ < src_.size() && (src_[pos_] == 'e' || src_[pos_] == 'E')) {
            is_float = true;
            ++pos_;
            if (pos_ < src_.size() && (src_[pos_] == '+' || src_[pos_] == '-')) {
                ++pos_;
            }
            if (pos_ >= src_.size() || src_[pos_] < '0' || src_[pos_] > '9') {
                return Status::error("Invalid exponent in JSON number");
            }
            while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') {
                ++pos_;
            }
        }

        const std::string token(src_.substr(start, pos_ - start));
        out = Value{};
        out.type = Type::Number;

        char* end_d = nullptr;
        const double d = std::strtod(token.c_str(), &end_d);
        if (end_d != token.c_str() + token.size() || !std::isfinite(d)) {
            return Status::error("JSON number out of range");
        }
        out.num_val = d;

        if (!is_float) {
            char* end_i = nullptr;
            errno = 0;
            const long long iv = std::strtoll(token.c_str(), &end_i, 10);
            if (errno == 0 && end_i == token.c_str() + token.size()) {
                out.is_int = true;
                out.int_val = static_cast<int64_t>(iv);
            }
        }
        return Status::ok();
    }

    Status parse_array(Value& out, int depth) {
        ++pos_; // '['
        out = Value{};
        out.type = Type::Array;
        skip_ws();
        if (pos_ < src_.size() && src_[pos_] == ']') {
            ++pos_;
            return Status::ok();
        }
        while (true) {
            Value elem;
            Status st = parse_value(elem, depth);
            if (!st.is_ok()) {
                return st;
            }
            out.arr_val.push_back(std::move(elem));
            skip_ws();
            if (pos_ >= src_.size()) {
                return Status::error("Unterminated JSON array");
            }
            if (src_[pos_] == ']') {
                ++pos_;
                return Status::ok();
            }
            if (src_[pos_] != ',') {
                return Status::error("Expected ',' or ']' in JSON array");
            }
            ++pos_;
        }
    }

    Status parse_object(Value& out, int depth) {
        ++pos_; // '{'
        out = Value{};
        out.type = Type::Object;
        skip_ws();
        if (pos_ < src_.size() && src_[pos_] == '}') {
            ++pos_;
            return Status::ok();
        }
        while (true) {
            skip_ws();
            if (pos_ >= src_.size() || src_[pos_] != '"') {
                return Status::error("Expected string key in JSON object");
            }
            std::string key;
            Status st = parse_string(key);
            if (!st.is_ok()) {
                return st;
            }
            skip_ws();
            if (pos_ >= src_.size() || src_[pos_] != ':') {
                return Status::error("Expected ':' after JSON object key");
            }
            ++pos_;
            Value val;
            st = parse_value(val, depth);
            if (!st.is_ok()) {
                return st;
            }
            out.obj_val.emplace_back(std::move(key), std::move(val));
            skip_ws();
            if (pos_ >= src_.size()) {
                return Status::error("Unterminated JSON object");
            }
            if (src_[pos_] == '}') {
                ++pos_;
                return Status::ok();
            }
            if (src_[pos_] != ',') {
                return Status::error("Expected ',' or '}' in JSON object");
            }
            ++pos_;
        }
    }

    std::string_view src_;
    size_t pos_ = 0;
};

} // namespace

Status parse(const std::string& input, Value& out) {
    Parser p(input);
    return p.parse_root(out);
}

std::string quote_string(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    out.push_back('"');
    for (const unsigned char uc : s) {
        switch (uc) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (uc < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned int>(uc));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(uc));
                }
                break;
        }
    }
    out.push_back('"');
    return out;
}

} // namespace json

namespace {

constexpr std::string_view kOpenThinkTag = "<think>";
constexpr std::string_view kCloseThinkTag = "</think>";

size_t utf8_safe_emit_len(const std::string& s) {
    if (s.empty()) {
        return 0;
    }
    const size_t n = s.size();
    const size_t check = std::min<size_t>(n, 3);
    for (size_t back = 1; back <= check; ++back) {
        const unsigned char c = static_cast<unsigned char>(s[n - back]);
        if ((c & 0x80u) == 0u) {
            // Trailing byte is pure ASCII.
            return n;
        }
        if ((c & 0xC0u) == 0xC0u) {
            // Found UTF-8 leading byte at (n - back). Determine expected byte length.
            size_t expected = 0;
            if ((c & 0xE0u) == 0xC0u) {
                expected = 2;
            } else if ((c & 0xF0u) == 0xE0u) {
                expected = 3;
            } else if ((c & 0xF8u) == 0xF0u) {
                expected = 4;
            } else {
                // Invalid lead byte, do not stall.
                return n;
            }
            if (back < expected) {
                return n - back;
            }
            return n;
        }
    }
    return n;
}

std::string ascii_lower(std::string_view sv) {
    std::string out(sv);
    for (char& c : out) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return out;
}

std::string trim_ws(std::string_view sv) {
    size_t b = 0;
    while (b < sv.size() && (sv[b] == ' ' || sv[b] == '\t' || sv[b] == '\r' || sv[b] == '\n')) {
        ++b;
    }
    size_t e = sv.size();
    while (e > b && (sv[e - 1] == ' ' || sv[e - 1] == '\t' || sv[e - 1] == '\r' || sv[e - 1] == '\n')) {
        --e;
    }
    return std::string(sv.substr(b, e - b));
}

bool send_all(SOCKET sock, const char* data, size_t len) {
    size_t sent_total = 0;
    while (sent_total < len) {
        const int chunk = static_cast<int>(
            std::min<size_t>(len - sent_total, static_cast<size_t>(std::numeric_limits<int>::max())));
        const int n = ::send(sock, data + sent_total, chunk, 0);
        if (n <= 0) {
            return false;
        }
        sent_total += static_cast<size_t>(n);
    }
    return true;
}

bool send_all_str(SOCKET sock, const std::string& s) {
    return send_all(sock, s.data(), s.size());
}

void send_http_response(SOCKET sock,
                        int status_code,
                        const char* status_text,
                        const char* content_type,
                        const std::string& body) {
    char hdr[512];
    const int n = std::snprintf(
        hdr, sizeof(hdr),
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: %s\r\n"
        "Content-Length: %zu\r\n"
        "Connection: close\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        "\r\n",
        status_code, status_text, content_type, body.size());
    if (n > 0) {
        if (send_all(sock, hdr, static_cast<size_t>(n)) && !body.empty()) {
            (void)send_all_str(sock, body);
        }
    }
}

void send_json_error(SOCKET sock,
                     int status_code,
                     const char* status_text,
                     const std::string& message,
                     const char* err_type,
                     const char* err_code) {
    const std::string body =
        std::string("{\"error\":{\"message\":") + json::quote_string(message) +
        ",\"type\":" + json::quote_string(err_type) +
        ",\"code\":" + json::quote_string(err_code) + "}}";
    send_http_response(sock, status_code, status_text, "application/json", body);
}

std::string build_sse_chunk(const std::string& id,
                            int64_t created,
                            const std::string& model,
                            const std::string& delta_json,
                            const char* finish_reason) {
    std::string out;
    out.reserve(256 + delta_json.size());
    out += "data: {\"id\":";
    out += json::quote_string(id);
    out += ",\"object\":\"chat.completion.chunk\",\"created\":";
    out += std::to_string(created);
    out += ",\"model\":";
    out += json::quote_string(model);
    out += ",\"choices\":[{\"index\":0,\"delta\":";
    out += delta_json;
    out += ",\"finish_reason\":";
    out += (finish_reason != nullptr ? json::quote_string(finish_reason) : std::string("null"));
    out += "}]}\n\n";
    return out;
}

bool decode_chunked_body(SOCKET sock,
                         std::string& buffer,
                         size_t body_start,
                         size_t max_body_bytes,
                         std::string& out_body) {
    std::string data = buffer.substr(body_start);
    out_body.clear();
    size_t cursor = 0;

    auto ensure_bytes = [&](size_t need) -> bool {
        char tmp[4096];
        while (data.size() - cursor < need) {
            const int r = ::recv(sock, tmp, sizeof(tmp), 0);
            if (r <= 0) {
                return false;
            }
            data.append(tmp, static_cast<size_t>(r));
            if (data.size() > max_body_bytes + 65536ULL) {
                return false;
            }
        }
        return true;
    };

    while (true) {
        size_t line_end = std::string::npos;
        while (true) {
            line_end = data.find("\r\n", cursor);
            if (line_end != std::string::npos) {
                break;
            }
            if (!ensure_bytes(data.size() - cursor + 1)) {
                return false;
            }
        }
        std::string size_line = data.substr(cursor, line_end - cursor);
        const size_t semi = size_line.find(';');
        if (semi != std::string::npos) {
            size_line.resize(semi);
        }
        size_line = trim_ws(size_line);
        if (size_line.empty()) {
            return false;
        }
        char* end_p = nullptr;
        const unsigned long long chunk_len = std::strtoull(size_line.c_str(), &end_p, 16);
        if (end_p != size_line.c_str() + size_line.size()) {
            return false;
        }
        cursor = line_end + 2;
        if (chunk_len == 0) {
            return true;
        }
        if (out_body.size() + static_cast<size_t>(chunk_len) > max_body_bytes) {
            return false;
        }
        if (!ensure_bytes(static_cast<size_t>(chunk_len) + 2)) {
            return false;
        }
        out_body.append(data, cursor, static_cast<size_t>(chunk_len));
        cursor += static_cast<size_t>(chunk_len);
        if (data.compare(cursor, 2, "\r\n") != 0) {
            return false;
        }
        cursor += 2;
    }
}

Status parse_chat_request(const json::Value& root,
                          const HttpServer::Config& cfg,
                          ChatCompletionRequest& out) {
    if (!root.is_object()) {
        return Status::error("Request body must be a JSON object");
    }

    out = ChatCompletionRequest{};
    out.model = cfg.model_id;
    out.temperature = cfg.default_temp;
    out.top_p = cfg.default_top_p;
    out.top_k = cfg.default_top_k;
    out.min_p = cfg.default_min_p;
    out.repeat_penalty = cfg.default_repeat_penalty;
    out.presence_penalty = cfg.default_presence_penalty;
    out.seed = cfg.default_seed;
    out.max_tokens = cfg.default_max_tokens;
    out.enable_thinking = cfg.default_enable_thinking;

    if (const auto* v = root.find("model")) {
        if (!v->is_string() || v->str_val.empty()) {
            return Status::error("'model' must be a non-empty string");
        }
        out.model = v->str_val;
    }

    const auto* msgs = root.find("messages");
    if (msgs == nullptr || !msgs->is_array() || msgs->arr_val.empty()) {
        return Status::error("'messages' is required and must be a non-empty array");
    }

    out.messages.reserve(msgs->arr_val.size());
    for (size_t i = 0; i < msgs->arr_val.size(); ++i) {
        const auto& item = msgs->arr_val[i];
        if (!item.is_object()) {
            return Status::error("Each entry in 'messages' must be an object");
        }
        const auto* role_v = item.find("role");
        const auto* content_v = item.find("content");
        if (role_v == nullptr || !role_v->is_string() || role_v->str_val.empty()) {
            return Status::error("Each message must contain a non-empty string 'role'");
        }
        if (content_v == nullptr) {
            return Status::error("Each message must contain 'content'");
        }

        std::string text;
        if (content_v->is_string()) {
            text = content_v->str_val;
        } else if (content_v->is_array()) {
            for (const auto& part : content_v->arr_val) {
                if (!part.is_object()) {
                    return Status::error("Message content array items must be objects");
                }
                const auto* type_v = part.find("type");
                const auto* text_v = part.find("text");
                if (type_v != nullptr && type_v->is_string() && type_v->str_val == "text" &&
                    text_v != nullptr && text_v->is_string()) {
                    text += text_v->str_val;
                } else {
                    return Status::error("Only text parts are supported in message 'content'");
                }
            }
        } else {
            return Status::error("Message 'content' must be a string or text-part array");
        }
        out.messages.push_back(ChatMessage{role_v->str_val, std::move(text)});
    }

    if (const auto* v = root.find("temperature")) {
        if (!v->is_number() || v->num_val < 0.0) {
            return Status::error("'temperature' must be a non-negative number");
        }
        out.temperature = static_cast<float>(v->num_val);
    }
    if (const auto* v = root.find("top_p")) {
        if (!v->is_number() || v->num_val <= 0.0 || v->num_val > 1.0) {
            return Status::error("'top_p' must be in (0, 1]");
        }
        out.top_p = static_cast<float>(v->num_val);
    }
    if (const auto* v = root.find("top_k")) {
        if (!v->is_number() || !v->is_int || v->int_val < 0) {
            return Status::error("'top_k' must be a non-negative integer");
        }
        out.top_k = static_cast<int>(v->int_val);
    }
    if (const auto* v = root.find("min_p")) {
        if (!v->is_number() || v->num_val < 0.0 || v->num_val > 1.0) {
            return Status::error("'min_p' must be in [0, 1]");
        }
        out.min_p = static_cast<float>(v->num_val);
    }
    if (const auto* v = root.find("repeat_penalty")) {
        if (!v->is_number() || v->num_val <= 0.0) {
            return Status::error("'repeat_penalty' must be positive");
        }
        out.repeat_penalty = static_cast<float>(v->num_val);
    }
    if (const auto* v = root.find("presence_penalty")) {
        if (!v->is_number()) {
            return Status::error("'presence_penalty' must be a number");
        }
        out.presence_penalty = static_cast<float>(v->num_val);
    }
    if (const auto* v = root.find("seed")) {
        if (!v->is_number() || !v->is_int || v->int_val < 0) {
            return Status::error("'seed' must be a non-negative integer");
        }
        out.seed = static_cast<uint64_t>(v->int_val);
    }

    const auto* max_tok_v = root.find("max_tokens");
    if (max_tok_v == nullptr) {
        max_tok_v = root.find("max_completion_tokens");
    }
    if (max_tok_v != nullptr) {
        if (!max_tok_v->is_number() || !max_tok_v->is_int || max_tok_v->int_val <= 0) {
            return Status::error("'max_tokens' must be a positive integer");
        }
        out.max_tokens = static_cast<int>(
            std::min<int64_t>(max_tok_v->int_val, static_cast<int64_t>(std::numeric_limits<int>::max())));
    }

    if (const auto* v = root.find("stream")) {
        if (!v->is_bool()) {
            return Status::error("'stream' must be a boolean");
        }
        out.stream = v->bool_val;
    }

    if (const auto* v = root.find("enable_thinking")) {
        if (!v->is_bool()) {
            return Status::error("'enable_thinking' must be a boolean");
        }
        out.enable_thinking = v->bool_val;
    } else if (const auto* tv = root.find("thinking")) {
        if (!tv->is_bool()) {
            return Status::error("'thinking' must be a boolean");
        }
        out.enable_thinking = tv->bool_val;
    }

    return Status::ok();
}

} // namespace

ThinkStreamSplitter::ThinkStreamSplitter(bool start_in_thinking)
    : mode_(start_in_thinking ? Mode::Thinking : Mode::Content) {}

void ThinkStreamSplitter::emit_text(const std::string& text,
                                    bool to_reasoning,
                                    const EmitFn& on_reasoning,
                                    const EmitFn& on_content) {
    if (text.empty()) {
        return;
    }
    if (to_reasoning) {
        if (on_reasoning) {
            on_reasoning(text);
        }
    } else {
        if (on_content) {
            on_content(text);
        }
    }
}

void ThinkStreamSplitter::flush_safe_utf8(bool to_reasoning,
                                          const EmitFn& on_reasoning,
                                          const EmitFn& on_content) {
    const size_t safe_len = utf8_safe_emit_len(pending_);
    if (safe_len == 0) {
        return;
    }
    std::string chunk = pending_.substr(0, safe_len);
    pending_.erase(0, safe_len);
    emit_text(chunk, to_reasoning, on_reasoning, on_content);
}

void ThinkStreamSplitter::feed(const std::string& chunk,
                               const EmitFn& on_reasoning,
                               const EmitFn& on_content) {
    if (chunk.empty()) {
        return;
    }
    pending_ += chunk;
    while (!pending_.empty()) {
        const std::string_view target =
            (mode_ == Mode::Thinking) ? kCloseThinkTag : kOpenThinkTag;
        const size_t lt = pending_.find('<');
        if (lt == std::string::npos) {
            flush_safe_utf8(mode_ == Mode::Thinking, on_reasoning, on_content);
            break;
        }
        if (lt > 0) {
            std::string head = pending_.substr(0, lt);
            pending_.erase(0, lt);
            emit_text(head, mode_ == Mode::Thinking, on_reasoning, on_content);
        }
        if (pending_.size() >= target.size()) {
            if (pending_.compare(0, target.size(), target) == 0) {
                pending_.erase(0, target.size());
                mode_ = (mode_ == Mode::Thinking) ? Mode::Content : Mode::Thinking;
                continue;
            }
            emit_text(pending_.substr(0, 1), mode_ == Mode::Thinking, on_reasoning, on_content);
            pending_.erase(0, 1);
        } else {
            if (target.compare(0, pending_.size(), pending_) == 0) {
                break;
            }
            emit_text(pending_.substr(0, 1), mode_ == Mode::Thinking, on_reasoning, on_content);
            pending_.erase(0, 1);
        }
    }
}

void ThinkStreamSplitter::finish(const EmitFn& on_reasoning, const EmitFn& on_content) {
    if (!pending_.empty()) {
        std::string tail;
        tail.swap(pending_);
        emit_text(tail, mode_ == Mode::Thinking, on_reasoning, on_content);
    }
}

struct HttpServer::ConnectionSlot {
    std::atomic<uintptr_t> sock{static_cast<uintptr_t>(INVALID_SOCKET)};
    std::atomic<bool> done{false};
    std::thread thr;
};

static_assert(sizeof(SOCKET) == sizeof(uintptr_t), "SOCKET must fit in uintptr_t");

HttpServer::HttpServer(Config cfg, GenerateFn gen_fn, StatsFn stats_fn)
    : cfg_(std::move(cfg)), gen_fn_(std::move(gen_fn)), stats_fn_(std::move(stats_fn)) {}

void HttpServer::set_stats_fn(StatsFn fn) {
    std::lock_guard<std::mutex> lock(stats_mu_);
    stats_fn_ = std::move(fn);
}

HttpServer::~HttpServer() {
    stop();
}

Status HttpServer::start() {
    if (running_.load(std::memory_order_acquire)) {
        return Status::error("HttpServer is already running");
    }
    if (!gen_fn_) {
        return Status::error("HttpServer requires a valid GenerateFn");
    }

    WSADATA wsa{};
    const int wsa_rc = ::WSAStartup(MAKEWORD(2, 2), &wsa);
    if (wsa_rc != 0) {
        return Status::error("WSAStartup failed with code " + std::to_string(wsa_rc));
    }
    wsa_initialized_ = true;

    SOCKET sock = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (sock == INVALID_SOCKET) {
        const int err = ::WSAGetLastError();
        ::WSACleanup();
        wsa_initialized_ = false;
        return Status::error("socket() failed with WSA error " + std::to_string(err));
    }

    const int reuse = 1;
    (void)::setsockopt(sock, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&reuse), sizeof(reuse));

    const std::string bind_ip = (cfg_.host == "localhost") ? std::string("127.0.0.1") : cfg_.host;
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(cfg_.port);
    if (::inet_pton(AF_INET, bind_ip.c_str(), &addr.sin_addr) != 1) {
        ::closesocket(sock);
        ::WSACleanup();
        wsa_initialized_ = false;
        return Status::error("Invalid IPv4 bind address: " + cfg_.host);
    }

    if (::bind(sock, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) == SOCKET_ERROR) {
        const int err = ::WSAGetLastError();
        ::closesocket(sock);
        ::WSACleanup();
        wsa_initialized_ = false;
        return Status::error("bind() failed on " + cfg_.host + ":" + std::to_string(cfg_.port) +
                             " (WSA error " + std::to_string(err) + ")");
    }

    sockaddr_in bound{};
    int bound_len = sizeof(bound);
    if (::getsockname(sock, reinterpret_cast<sockaddr*>(&bound), &bound_len) == SOCKET_ERROR) {
        const int err = ::WSAGetLastError();
        ::closesocket(sock);
        ::WSACleanup();
        wsa_initialized_ = false;
        return Status::error("getsockname() failed (WSA error " + std::to_string(err) + ")");
    }
    bound_port_.store(ntohs(bound.sin_port), std::memory_order_release);

    if (::listen(sock, SOMAXCONN) == SOCKET_ERROR) {
        const int err = ::WSAGetLastError();
        ::closesocket(sock);
        ::WSACleanup();
        wsa_initialized_ = false;
        bound_port_.store(0, std::memory_order_release);
        return Status::error("listen() failed (WSA error " + std::to_string(err) + ")");
    }

    listen_sock_ = static_cast<uintptr_t>(sock);
    running_.store(true, std::memory_order_release);
    accept_thread_ = std::thread(&HttpServer::accept_loop, this);
    return Status::ok();
}

void HttpServer::stop() {
    running_.store(false, std::memory_order_release);
    const SOCKET ls = static_cast<SOCKET>(listen_sock_);
    if (ls != INVALID_SOCKET) {
        listen_sock_ = static_cast<uintptr_t>(INVALID_SOCKET);
        ::shutdown(ls, SD_BOTH);
        ::closesocket(ls);
    }

    if (accept_thread_.joinable()) {
        accept_thread_.join();
    }

    std::list<std::unique_ptr<ConnectionSlot>> to_join;
    {
        std::lock_guard<std::mutex> lock(conn_mu_);
        for (auto& slot : connections_) {
            const SOCKET s = static_cast<SOCKET>(slot->sock.load(std::memory_order_acquire));
            if (s != INVALID_SOCKET) {
                ::shutdown(s, SD_BOTH);
            }
        }
        to_join.swap(connections_);
    }

    for (auto& slot : to_join) {
        if (slot->thr.joinable()) {
            slot->thr.join();
        }
    }

    bound_port_.store(0, std::memory_order_release);
    if (wsa_initialized_) {
        ::WSACleanup();
        wsa_initialized_ = false;
    }
}

void HttpServer::reap_finished_connections() {
    std::lock_guard<std::mutex> lock(conn_mu_);
    for (auto it = connections_.begin(); it != connections_.end();) {
        if ((*it)->done.load(std::memory_order_acquire)) {
            if ((*it)->thr.joinable()) {
                (*it)->thr.join();
            }
            it = connections_.erase(it);
        } else {
            ++it;
        }
    }
}

void HttpServer::accept_loop() {
    while (running_.load(std::memory_order_acquire)) {
        const SOCKET ls = static_cast<SOCKET>(listen_sock_);
        if (ls == INVALID_SOCKET) {
            break;
        }
        sockaddr_in peer{};
        int peer_len = sizeof(peer);
        SOCKET client = ::accept(ls, reinterpret_cast<sockaddr*>(&peer), &peer_len);
        if (client == INVALID_SOCKET) {
            if (!running_.load(std::memory_order_acquire)) {
                break;
            }
            continue;
        }

        reap_finished_connections();

        size_t active_count = 0;
        {
            std::lock_guard<std::mutex> lock(conn_mu_);
            active_count = connections_.size();
        }
        if (cfg_.max_concurrent_connections > 0 &&
            active_count >= static_cast<size_t>(cfg_.max_concurrent_connections)) {
            send_json_error(client, 503, "Service Unavailable",
                            "Too many concurrent connections", "server_error", "overloaded");
            ::shutdown(client, SD_BOTH);
            ::closesocket(client);
            continue;
        }

        auto slot = std::make_unique<ConnectionSlot>();
        slot->sock.store(static_cast<uintptr_t>(client), std::memory_order_release);
        ConnectionSlot* raw_slot = slot.get();
        {
            std::lock_guard<std::mutex> lock(conn_mu_);
            connections_.push_back(std::move(slot));
            raw_slot->thr = std::thread([this, raw_slot, client]() {
                handle_client(static_cast<uintptr_t>(client));
                raw_slot->sock.store(static_cast<uintptr_t>(INVALID_SOCKET), std::memory_order_release);
                raw_slot->done.store(true, std::memory_order_release);
            });
        }
    }
}

void HttpServer::handle_client(uintptr_t sock_handle) {
    SOCKET sock = static_cast<SOCKET>(sock_handle);

    const DWORD timeout_ms = 30000;
    (void)::setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO,
                       reinterpret_cast<const char*>(&timeout_ms), sizeof(timeout_ms));
    const int nodelay = 1;
    (void)::setsockopt(sock, IPPROTO_TCP, TCP_NODELAY,
                       reinterpret_cast<const char*>(&nodelay), sizeof(nodelay));

    std::string buf;
    buf.reserve(4096);
    size_t hdr_end = std::string::npos;
    constexpr size_t kMaxHeaderBytes = 64ULL * 1024ULL;
    char tmp[4096];

    while (hdr_end == std::string::npos) {
        const int r = ::recv(sock, tmp, sizeof(tmp), 0);
        if (r <= 0) {
            ::closesocket(sock);
            return;
        }
        buf.append(tmp, static_cast<size_t>(r));
        hdr_end = buf.find("\r\n\r\n");
        if (hdr_end == std::string::npos && buf.size() > kMaxHeaderBytes) {
            send_json_error(sock, 431, "Request Header Fields Too Large",
                            "HTTP headers exceed 64 KiB", "invalid_request_error", "headers_too_large");
            ::shutdown(sock, SD_BOTH);
            ::closesocket(sock);
            return;
        }
    }

    const size_t body_start = hdr_end + 4;
    const std::string_view hdr_view(buf.data(), hdr_end);
    const size_t first_crlf = hdr_view.find("\r\n");
    const std::string_view req_line =
        (first_crlf == std::string_view::npos) ? hdr_view : hdr_view.substr(0, first_crlf);

    const size_t sp1 = req_line.find(' ');
    const size_t sp2 = (sp1 == std::string_view::npos) ? std::string_view::npos : req_line.find(' ', sp1 + 1);
    if (sp1 == std::string_view::npos || sp2 == std::string_view::npos) {
        send_json_error(sock, 400, "Bad Request", "Malformed HTTP request line",
                        "invalid_request_error", "bad_request");
        ::shutdown(sock, SD_BOTH);
        ::closesocket(sock);
        return;
    }

    const std::string method(req_line.substr(0, sp1));
    std::string target(req_line.substr(sp1 + 1, sp2 - sp1 - 1));
    const size_t qmark = target.find('?');
    if (qmark != std::string::npos) {
        target.resize(qmark);
    }

    bool has_content_length = false;
    size_t content_length = 0;
    bool is_chunked = false;
    bool expect_100 = false;

    size_t line_pos = (first_crlf == std::string_view::npos) ? hdr_view.size() : first_crlf + 2;
    while (line_pos < hdr_view.size()) {
        size_t next_crlf = hdr_view.find("\r\n", line_pos);
        if (next_crlf == std::string_view::npos) {
            next_crlf = hdr_view.size();
        }
        const std::string_view hline = hdr_view.substr(line_pos, next_crlf - line_pos);
        const size_t colon = hline.find(':');
        if (colon != std::string_view::npos) {
            const std::string name = ascii_lower(trim_ws(hline.substr(0, colon)));
            const std::string val = trim_ws(hline.substr(colon + 1));
            if (name == "content-length") {
                if (val.empty()) {
                    send_json_error(sock, 400, "Bad Request", "Empty Content-Length header",
                                    "invalid_request_error", "bad_content_length");
                    ::shutdown(sock, SD_BOTH);
                    ::closesocket(sock);
                    return;
                }
                char* end_p = nullptr;
                const unsigned long long cl = std::strtoull(val.c_str(), &end_p, 10);
                if (end_p != val.c_str() + val.size()) {
                    send_json_error(sock, 400, "Bad Request", "Invalid Content-Length header",
                                    "invalid_request_error", "bad_content_length");
                    ::shutdown(sock, SD_BOTH);
                    ::closesocket(sock);
                    return;
                }
                if (cl > cfg_.max_body_bytes) {
                    send_json_error(sock, 413, "Payload Too Large", "Request body exceeds limit",
                                    "invalid_request_error", "payload_too_large");
                    ::shutdown(sock, SD_BOTH);
                    ::closesocket(sock);
                    return;
                }
                has_content_length = true;
                content_length = static_cast<size_t>(cl);
            } else if (name == "transfer-encoding") {
                if (ascii_lower(val).find("chunked") != std::string::npos) {
                    is_chunked = true;
                }
            } else if (name == "expect") {
                if (ascii_lower(val) == "100-continue") {
                    expect_100 = true;
                }
            }
        }
        line_pos = next_crlf + 2;
    }

    if (expect_100) {
        (void)send_all_str(sock, "HTTP/1.1 100 Continue\r\n\r\n");
    }

    std::string body;
    if (is_chunked) {
        if (!decode_chunked_body(sock, buf, body_start, cfg_.max_body_bytes, body)) {
            send_json_error(sock, 400, "Bad Request", "Malformed chunked request body",
                            "invalid_request_error", "bad_chunked_body");
            ::shutdown(sock, SD_BOTH);
            ::closesocket(sock);
            return;
        }
    } else if (has_content_length) {
        body = buf.substr(body_start);
        while (body.size() < content_length) {
            const size_t rem = content_length - body.size();
            const int to_read = static_cast<int>(std::min<size_t>(rem, sizeof(tmp)));
            const int r = ::recv(sock, tmp, to_read, 0);
            if (r <= 0) {
                ::closesocket(sock);
                return;
            }
            body.append(tmp, static_cast<size_t>(r));
        }
        if (body.size() > content_length) {
            body.resize(content_length);
        }
    }

    if (method == "OPTIONS") {
        send_http_response(sock, 204, "No Content", "text/plain", "");
        ::shutdown(sock, SD_BOTH);
        ::closesocket(sock);
        return;
    }

    if (target == "/health") {
        if (method != "GET") {
            send_json_error(sock, 405, "Method Not Allowed", "Expected GET /health",
                            "invalid_request_error", "method_not_allowed");
        } else {
            const std::string health_json =
                std::string("{\"status\":\"ok\",\"model\":") + json::quote_string(cfg_.model_id) + "}";
            send_http_response(sock, 200, "OK", "application/json", health_json);
        }
        ::shutdown(sock, SD_BOTH);
        ::closesocket(sock);
        return;
    }

    if (target == "/v1/models") {
        if (method != "GET") {
            send_json_error(sock, 405, "Method Not Allowed", "Expected GET /v1/models",
                            "invalid_request_error", "method_not_allowed");
        } else {
            const std::string models_json =
                std::string("{\"object\":\"list\",\"data\":[{\"id\":") +
                json::quote_string(cfg_.model_id) +
                ",\"object\":\"model\",\"created\":1700000000,\"owned_by\":\"q4engine\"}]}";
            send_http_response(sock, 200, "OK", "application/json", models_json);
        }
        ::shutdown(sock, SD_BOTH);
        ::closesocket(sock);
        return;
    }

    if (target == "/v1/stats") {
        if (method != "GET") {
            send_json_error(sock, 405, "Method Not Allowed", "Expected GET /v1/stats",
                            "invalid_request_error", "method_not_allowed");
        } else {
            StatsFn fn;
            {
                std::lock_guard<std::mutex> lock(stats_mu_);
                fn = stats_fn_;
            }
            std::string stats_json = fn ? fn() : std::string("{\"status\":\"ok\"}");
            if (stats_json.empty()) {
                stats_json = "{\"status\":\"ok\"}";
            }
            send_http_response(sock, 200, "OK", "application/json", stats_json);
        }
        ::shutdown(sock, SD_BOTH);
        ::closesocket(sock);
        return;
    }

    if (target != "/v1/chat/completions") {
        send_json_error(sock, 404, "Not Found", "Unknown endpoint: " + target,
                        "invalid_request_error", "not_found");
        ::shutdown(sock, SD_BOTH);
        ::closesocket(sock);
        return;
    }

    if (method != "POST") {
        send_json_error(sock, 405, "Method Not Allowed", "Expected POST /v1/chat/completions",
                        "invalid_request_error", "method_not_allowed");
        ::shutdown(sock, SD_BOTH);
        ::closesocket(sock);
        return;
    }

    json::Value req_json;
    Status parse_st = json::parse(body, req_json);
    if (!parse_st.is_ok()) {
        send_json_error(sock, 400, "Bad Request",
                        "Malformed JSON: " + parse_st.message(),
                        "invalid_request_error", "invalid_json");
        ::shutdown(sock, SD_BOTH);
        ::closesocket(sock);
        return;
    }

    ChatCompletionRequest req;
    Status val_st = parse_chat_request(req_json, cfg_, req);
    if (!val_st.is_ok()) {
        send_json_error(sock, 400, "Bad Request", val_st.message(),
                        "invalid_request_error", "invalid_request");
        ::shutdown(sock, SD_BOTH);
        ::closesocket(sock);
        return;
    }

    const uint64_t seq_id = req_counter_.fetch_add(1, std::memory_order_relaxed) + 1;
    const int64_t created_ts = static_cast<int64_t>(std::time(nullptr));
    const std::string cmpl_id = "chatcmpl-" + std::to_string(created_ts) + "-" + std::to_string(seq_id);

    std::lock_guard<std::mutex> gen_lock(gen_mutex_);

    if (req.stream) {
        const std::string sse_hdr =
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream\r\n"
            "Cache-Control: no-cache\r\n"
            "Connection: close\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
            "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
            "\r\n";
        if (!send_all_str(sock, sse_hdr)) {
            ::shutdown(sock, SD_BOTH);
            ::closesocket(sock);
            return;
        }

        bool client_alive = send_all_str(
            sock, build_sse_chunk(cmpl_id, created_ts, req.model, "{\"role\":\"assistant\"}", nullptr));

        ThinkStreamSplitter splitter(false);
        auto emit_reasoning = [&](const std::string& r) {
            if (!client_alive || r.empty()) {
                return;
            }
            const std::string delta = std::string("{\"reasoning_content\":") + json::quote_string(r) + "}";
            client_alive = send_all_str(sock, build_sse_chunk(cmpl_id, created_ts, req.model, delta, nullptr));
        };
        auto emit_content = [&](const std::string& c) {
            if (!client_alive || c.empty()) {
                return;
            }
            const std::string delta = std::string("{\"content\":") + json::quote_string(c) + "}";
            client_alive = send_all_str(sock, build_sse_chunk(cmpl_id, created_ts, req.model, delta, nullptr));
        };

        GenerateStats stats;
        Status gen_st = gen_fn_(
            req,
            [&](const std::string& piece) -> bool {
                splitter.feed(piece, emit_reasoning, emit_content);
                return client_alive && running_.load(std::memory_order_acquire);
            },
            stats);
        splitter.finish(emit_reasoning, emit_content);

        if (client_alive) {
            if (gen_st.is_ok()) {
                const char* fr = stats.finish_reason.empty() ? "stop" : stats.finish_reason.c_str();
                (void)send_all_str(sock, build_sse_chunk(cmpl_id, created_ts, req.model, "{}", fr));
            } else {
                const std::string err_ev =
                    std::string("data: {\"error\":{\"message\":") +
                    json::quote_string(gen_st.message()) +
                    ",\"type\":\"server_error\"}}\n\n";
                (void)send_all_str(sock, err_ev);
            }
            (void)send_all_str(sock, "data: [DONE]\n\n");
        }
    } else {
        ThinkStreamSplitter splitter(false);
        std::string reasoning_acc;
        std::string content_acc;

        GenerateStats stats;
        Status gen_st = gen_fn_(
            req,
            [&](const std::string& piece) -> bool {
                splitter.feed(
                    piece,
                    [&](const std::string& r) { reasoning_acc += r; },
                    [&](const std::string& c) { content_acc += c; });
                return running_.load(std::memory_order_acquire);
            },
            stats);
        splitter.finish(
            [&](const std::string& r) { reasoning_acc += r; },
            [&](const std::string& c) { content_acc += c; });

        if (!gen_st.is_ok()) {
            send_json_error(sock, 500, "Internal Server Error", gen_st.message(),
                            "server_error", "generation_failed");
        } else {
            const int total_toks = stats.prompt_tokens + stats.completion_tokens;
            const std::string fr = stats.finish_reason.empty() ? "stop" : stats.finish_reason;
            std::string resp;
            resp.reserve(256 + reasoning_acc.size() + content_acc.size());
            resp += "{\"id\":";
            resp += json::quote_string(cmpl_id);
            resp += ",\"object\":\"chat.completion\",\"created\":";
            resp += std::to_string(created_ts);
            resp += ",\"model\":";
            resp += json::quote_string(req.model);
            resp += ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"reasoning_content\":";
            resp += json::quote_string(reasoning_acc);
            resp += ",\"content\":";
            resp += json::quote_string(content_acc);
            resp += "},\"finish_reason\":";
            resp += json::quote_string(fr);
            resp += "}],\"usage\":{\"prompt_tokens\":";
            resp += std::to_string(stats.prompt_tokens);
            resp += ",\"completion_tokens\":";
            resp += std::to_string(stats.completion_tokens);
            resp += ",\"total_tokens\":";
            resp += std::to_string(total_toks);
            resp += "}}";
            send_http_response(sock, 200, "OK", "application/json", resp);
        }
    }

    ::shutdown(sock, SD_BOTH);
    ::closesocket(sock);
}

} // namespace q4
