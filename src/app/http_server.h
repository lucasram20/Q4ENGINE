#pragma once

#include "core/status.h"
#include "gguf/tokenizer.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace q4 {
namespace json {

enum class Type {
    Null,
    Bool,
    Number,
    String,
    Array,
    Object
};

struct Value {
    Type type = Type::Null;
    bool bool_val = false;
    double num_val = 0.0;
    int64_t int_val = 0;
    bool is_int = false;
    std::string str_val;
    std::vector<Value> arr_val;
    std::vector<std::pair<std::string, Value>> obj_val;

    bool is_null() const { return type == Type::Null; }
    bool is_bool() const { return type == Type::Bool; }
    bool is_number() const { return type == Type::Number; }
    bool is_string() const { return type == Type::String; }
    bool is_array() const { return type == Type::Array; }
    bool is_object() const { return type == Type::Object; }

    const Value* find(const std::string& key) const;
};

/// Parses a UTF-8 JSON document strictly (supports escapes, surrogate pairs, depth limit).
Status parse(const std::string& input, Value& out);

/// Escapes and quotes a UTF-8 string as a valid JSON string literal.
std::string quote_string(const std::string& s);

} // namespace json

/// Incremental state machine separating <think>...</think> spans across arbitrary
/// chunk/token boundaries while preserving valid multi-byte UTF-8 boundaries.
class ThinkStreamSplitter {
public:
    using EmitFn = std::function<void(const std::string&)>;

    explicit ThinkStreamSplitter(bool start_in_thinking = false);

    void feed(const std::string& chunk, const EmitFn& on_reasoning, const EmitFn& on_content);
    void finish(const EmitFn& on_reasoning, const EmitFn& on_content);

private:
    enum class Mode {
        Content,
        Thinking
    };

    void emit_text(const std::string& text,
                   bool to_reasoning,
                   const EmitFn& on_reasoning,
                   const EmitFn& on_content);
    void flush_safe_utf8(bool to_reasoning,
                         const EmitFn& on_reasoning,
                         const EmitFn& on_content);

    Mode mode_ = Mode::Content;
    std::string pending_;
};

struct ChatCompletionRequest {
    std::string model;
    std::vector<ChatMessage> messages;
    float temperature = 0.6f;
    float top_p = 0.95f;
    int top_k = 20;
    float min_p = 0.0f;
    float repeat_penalty = 1.0f;
    float presence_penalty = 0.0f;
    uint64_t seed = 42;
    int max_tokens = 1024;
    bool stream = false;
    bool enable_thinking = true;
};

struct GenerateStats {
    int prompt_tokens = 0;
    int completion_tokens = 0;
    std::string finish_reason = "stop";
};

/// Callback invoked per generated text piece; returns false if the client disconnected.
using TokenSink = std::function<bool(const std::string& piece)>;
using GenerateFn = std::function<Status(const ChatCompletionRequest& req,
                                        const TokenSink& on_piece,
                                        GenerateStats& out_stats)>;
using StatsFn = std::function<std::string()>;

/// Native Winsock2 HTTP/1.1 server exposing OpenAI-compatible endpoints and SSE streaming.
class HttpServer {
public:
    struct Config {
        std::string host = "127.0.0.1";
        uint16_t port = 8080;
        std::string model_id = "qwen4-35b-a3b";
        int max_concurrent_connections = 32;
        size_t max_body_bytes = 4ULL * 1024ULL * 1024ULL;
        float default_temp = 0.6f;
        float default_top_p = 0.95f;
        int default_top_k = 20;
        float default_min_p = 0.0f;
        float default_repeat_penalty = 1.0f;
        float default_presence_penalty = 0.0f;
        uint64_t default_seed = 42;
        int default_max_tokens = 1024;
        bool default_enable_thinking = true;
    };

    HttpServer(Config cfg, GenerateFn gen_fn, StatsFn stats_fn = {});
    ~HttpServer();

    void set_stats_fn(StatsFn fn);

    HttpServer(const HttpServer&) = delete;
    HttpServer& operator=(const HttpServer&) = delete;
    HttpServer(HttpServer&&) = delete;
    HttpServer& operator=(HttpServer&&) = delete;

    Status start();
    void stop();

    bool is_running() const { return running_.load(std::memory_order_acquire); }
    uint16_t bound_port() const { return bound_port_.load(std::memory_order_acquire); }
    const Config& config() const { return cfg_; }

private:
    struct ConnectionSlot;

    void accept_loop();
    void reap_finished_connections();
    void handle_client(uintptr_t sock_handle);

    Config cfg_;
    GenerateFn gen_fn_;
    std::mutex stats_mu_;
    StatsFn stats_fn_;

    std::atomic<bool> running_{false};
    std::atomic<uint16_t> bound_port_{0};
    std::atomic<uint64_t> req_counter_{0};
    bool wsa_initialized_ = false;
    uintptr_t listen_sock_ = static_cast<uintptr_t>(~0ULL);

    std::thread accept_thread_;
    std::mutex conn_mu_;
    std::list<std::unique_ptr<ConnectionSlot>> connections_;
    std::mutex gen_mutex_;
};

} // namespace q4
