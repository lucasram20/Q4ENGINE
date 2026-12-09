#include "test_framework.h"
#include "app/http_server.h"

#include <winsock2.h>
#include <ws2tcpip.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <string>
#include <thread>
#include <vector>

namespace {

struct RawHttpResponse {
    int status_code = 0;
    std::string headers;
    std::string body;
};

struct WsaScope {
    WsaScope() {
        WSADATA wsa{};
        ok = (::WSAStartup(MAKEWORD(2, 2), &wsa) == 0);
    }
    ~WsaScope() {
        if (ok) {
            ::WSACleanup();
        }
    }
    bool ok = false;
};

RawHttpResponse send_raw_http(uint16_t port, const std::string& raw_request) {
    RawHttpResponse res;
    SOCKET s = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (s == INVALID_SOCKET) {
        return res;
    }

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);

    if (::connect(s, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) == SOCKET_ERROR) {
        ::closesocket(s);
        return res;
    }

    size_t sent = 0;
    while (sent < raw_request.size()) {
        const int n = ::send(s, raw_request.data() + sent,
                             static_cast<int>(raw_request.size() - sent), 0);
        if (n <= 0) {
            ::closesocket(s);
            return res;
        }
        sent += static_cast<size_t>(n);
    }

    std::string raw;
    char buf[4096];
    while (true) {
        const int r = ::recv(s, buf, sizeof(buf), 0);
        if (r <= 0) {
            break;
        }
        raw.append(buf, static_cast<size_t>(r));
    }
    ::closesocket(s);

    const size_t sep = raw.find("\r\n\r\n");
    if (sep == std::string::npos) {
        return res;
    }
    res.headers = raw.substr(0, sep);
    res.body = raw.substr(sep + 4);

    const size_t sp1 = res.headers.find(' ');
    if (sp1 != std::string::npos) {
        res.status_code = std::atoi(res.headers.c_str() + sp1 + 1);
    }
    return res;
}

RawHttpResponse http_get(uint16_t port, const std::string& path) {
    const std::string req =
        "GET " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";
    return send_raw_http(port, req);
}

RawHttpResponse http_post_json(uint16_t port, const std::string& path, const std::string& body) {
    const std::string req =
        "POST " + path + " HTTP/1.1\r\n"
        "Host: 127.0.0.1\r\n"
        "Content-Type: application/json\r\n"
        "Content-Length: " + std::to_string(body.size()) + "\r\n"
        "Connection: close\r\n\r\n" + body;
    return send_raw_http(port, req);
}

} // namespace

Q4_TEST(json_roundtrip_and_utf8_surrogates) {
    q4::json::Value v;
    const std::string input =
        "{\"msg\":\"Hello \\\"world\\\"\\n\\t\\u0041\\uD83D\\uDE80\",\"n\":42,\"f\":0.5,\"ok\":true}";
    Q4_EXPECT_TRUE(q4::json::parse(input, v).is_ok());
    Q4_EXPECT_TRUE(v.is_object());
    const auto* msg = v.find("msg");
    Q4_EXPECT_TRUE(msg != nullptr && msg->is_string());
    Q4_EXPECT_EQ(msg->str_val, std::string("Hello \"world\"\n\tA\xF0\x9F\x9A\x80"));

    const auto* n = v.find("n");
    Q4_EXPECT_TRUE(n != nullptr && n->is_number() && n->is_int && n->int_val == 42);
    const auto* f = v.find("f");
    Q4_EXPECT_TRUE(f != nullptr && f->is_number() && !f->is_int);
    Q4_EXPECT_NEAR(f->num_val, 0.5, 1e-9);
    const auto* ok = v.find("ok");
    Q4_EXPECT_TRUE(ok != nullptr && ok->is_bool() && ok->bool_val);

    q4::json::Value bad;
    Q4_EXPECT_TRUE(!q4::json::parse("{\"a\":", bad).is_ok());
    Q4_EXPECT_TRUE(!q4::json::parse("{\"a\":\"\\uD800\"}", bad).is_ok());
    Q4_EXPECT_TRUE(!q4::json::parse("{\"a\":01}", bad).is_ok());
}

Q4_TEST(http_health_and_models_endpoints) {
    WsaScope wsa;
    Q4_EXPECT_TRUE(wsa.ok);

    q4::HttpServer::Config cfg;
    cfg.port = 0;
    cfg.model_id = "qwen4-35b-a3b";

    q4::HttpServer server(cfg, [](const q4::ChatCompletionRequest&,
                                  const q4::TokenSink&,
                                  q4::GenerateStats&) {
        return q4::Status::ok();
    });
    Q4_EXPECT_TRUE(server.start().is_ok());
    const uint16_t port = server.bound_port();
    Q4_EXPECT_TRUE(port != 0);

    const RawHttpResponse h = http_get(port, "/health");
    Q4_EXPECT_EQ(h.status_code, 200);
    q4::json::Value hj;
    Q4_EXPECT_TRUE(q4::json::parse(h.body, hj).is_ok());
    Q4_EXPECT_TRUE(hj.find("status") != nullptr && hj.find("status")->str_val == "ok");
    Q4_EXPECT_TRUE(hj.find("model") != nullptr && hj.find("model")->str_val == "qwen4-35b-a3b");

    const RawHttpResponse m = http_get(port, "/v1/models");
    Q4_EXPECT_EQ(m.status_code, 200);
    q4::json::Value mj;
    Q4_EXPECT_TRUE(q4::json::parse(m.body, mj).is_ok());
    Q4_EXPECT_TRUE(mj.find("object") != nullptr && mj.find("object")->str_val == "list");
    const auto* data = mj.find("data");
    Q4_EXPECT_TRUE(data != nullptr && data->is_array() && data->arr_val.size() == 1);
    Q4_EXPECT_TRUE(data->arr_val[0].find("id") != nullptr &&
                   data->arr_val[0].find("id")->str_val == "qwen4-35b-a3b");

    server.stop();
}

Q4_TEST(http_chat_completions_non_streaming_think_split) {
    WsaScope wsa;
    Q4_EXPECT_TRUE(wsa.ok);

    q4::HttpServer::Config cfg;
    cfg.port = 0;

    q4::ChatCompletionRequest captured;
    q4::HttpServer server(cfg, [&](const q4::ChatCompletionRequest& req,
                                   const q4::TokenSink& on_piece,
                                   q4::GenerateStats& stats) {
        captured = req;
        on_piece("<think>reasoning step 1\nstep 2</think>");
        on_piece("Final answer \xF0\x9F\x9A\x80");
        stats.prompt_tokens = 15;
        stats.completion_tokens = 9;
        stats.finish_reason = "stop";
        return q4::Status::ok();
    });
    Q4_EXPECT_TRUE(server.start().is_ok());

    const std::string body =
        "{\"model\":\"qwen4-35b-a3b\","
        "\"messages\":[{\"role\":\"user\",\"content\":\"Hello\"}],"
        "\"temperature\":0.25,\"top_p\":0.85,\"max_tokens\":128,\"stream\":false}";
    const RawHttpResponse res = http_post_json(server.bound_port(), "/v1/chat/completions", body);
    Q4_EXPECT_EQ(res.status_code, 200);

    Q4_EXPECT_EQ(captured.messages.size(), 1u);
    Q4_EXPECT_EQ(captured.messages[0].role, std::string("user"));
    Q4_EXPECT_EQ(captured.messages[0].content, std::string("Hello"));
    Q4_EXPECT_NEAR(captured.temperature, 0.25f, 1e-5f);
    Q4_EXPECT_NEAR(captured.top_p, 0.85f, 1e-5f);
    Q4_EXPECT_EQ(captured.max_tokens, 128);
    Q4_EXPECT_TRUE(!captured.stream);

    q4::json::Value j;
    Q4_EXPECT_TRUE(q4::json::parse(res.body, j).is_ok());
    const auto* choices = j.find("choices");
    Q4_EXPECT_TRUE(choices != nullptr && choices->is_array() && choices->arr_val.size() == 1);
    const auto* msg = choices->arr_val[0].find("message");
    Q4_EXPECT_TRUE(msg != nullptr && msg->is_object());
    Q4_EXPECT_TRUE(msg->find("reasoning_content") != nullptr &&
                   msg->find("reasoning_content")->str_val == "reasoning step 1\nstep 2");
    Q4_EXPECT_TRUE(msg->find("content") != nullptr &&
                   msg->find("content")->str_val == "Final answer \xF0\x9F\x9A\x80");

    const auto* usage = j.find("usage");
    Q4_EXPECT_TRUE(usage != nullptr && usage->is_object());
    Q4_EXPECT_EQ(usage->find("prompt_tokens")->int_val, 15LL);
    Q4_EXPECT_EQ(usage->find("completion_tokens")->int_val, 9LL);
    Q4_EXPECT_EQ(usage->find("total_tokens")->int_val, 24LL);

    server.stop();
}

Q4_TEST(http_chat_completions_streaming_sse_split_tags) {
    WsaScope wsa;
    Q4_EXPECT_TRUE(wsa.ok);

    q4::HttpServer::Config cfg;
    cfg.port = 0;

    q4::HttpServer server(cfg, [](const q4::ChatCompletionRequest&,
                                  const q4::TokenSink& on_piece,
                                  q4::GenerateStats& stats) {
        const std::vector<std::string> pieces = {
            "<th",
            "ink>rea",
            "soning</th",
            "ink>ans",
            "wer \xF0\x9F",
            "\x9A\x80",
        };
        for (const auto& p : pieces) {
            if (!on_piece(p)) {
                break;
            }
        }
        stats.prompt_tokens = 10;
        stats.completion_tokens = 6;
        stats.finish_reason = "stop";
        return q4::Status::ok();
    });
    Q4_EXPECT_TRUE(server.start().is_ok());

    const std::string body =
        "{\"messages\":[{\"role\":\"user\",\"content\":\"Stream test\"}],\"stream\":true}";
    const RawHttpResponse res = http_post_json(server.bound_port(), "/v1/chat/completions", body);
    Q4_EXPECT_EQ(res.status_code, 200);
    Q4_EXPECT_TRUE(res.headers.find("text/event-stream") != std::string::npos);

    std::string reasoning_acc;
    std::string content_acc;
    bool saw_done = false;
    bool saw_finish = false;

    size_t pos = 0;
    while (pos < res.body.size()) {
        size_t next = res.body.find("\n\n", pos);
        if (next == std::string::npos) {
            next = res.body.size();
        }
        const std::string event = res.body.substr(pos, next - pos);
        pos = (next < res.body.size()) ? next + 2 : res.body.size();
        if (event.rfind("data: ", 0) != 0) {
            continue;
        }
        const std::string payload = event.substr(6);
        if (payload == "[DONE]") {
            saw_done = true;
            break;
        }
        q4::json::Value chunk;
        Q4_EXPECT_TRUE(q4::json::parse(payload, chunk).is_ok());
        const auto* choices = chunk.find("choices");
        Q4_EXPECT_TRUE(choices != nullptr && choices->is_array() && !choices->arr_val.empty());
        const auto* delta = choices->arr_val[0].find("delta");
        Q4_EXPECT_TRUE(delta != nullptr && delta->is_object());
        if (const auto* r = delta->find("reasoning_content")) {
            reasoning_acc += r->str_val;
        }
        if (const auto* c = delta->find("content")) {
            content_acc += c->str_val;
        }
        if (const auto* fr = choices->arr_val[0].find("finish_reason")) {
            if (fr->is_string() && fr->str_val == "stop") {
                saw_finish = true;
            }
        }
    }

    Q4_EXPECT_TRUE(saw_finish);
    Q4_EXPECT_TRUE(saw_done);
    Q4_EXPECT_EQ(reasoning_acc, std::string("reasoning"));
    Q4_EXPECT_EQ(content_acc, std::string("answer \xF0\x9F\x9A\x80"));

    server.stop();
}

Q4_TEST(http_malformed_json_and_mutex_serialization) {
    WsaScope wsa;
    Q4_EXPECT_TRUE(wsa.ok);

    q4::HttpServer::Config cfg;
    cfg.port = 0;

    std::atomic<int> in_flight{0};
    std::atomic<int> max_in_flight{0};

    q4::HttpServer server(cfg, [&](const q4::ChatCompletionRequest&,
                                   const q4::TokenSink& on_piece,
                                   q4::GenerateStats& stats) {
        const int cur = in_flight.fetch_add(1) + 1;
        int prev_max = max_in_flight.load();
        while (cur > prev_max && !max_in_flight.compare_exchange_weak(prev_max, cur)) {
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        on_piece("ok");
        in_flight.fetch_sub(1);
        stats.prompt_tokens = 2;
        stats.completion_tokens = 1;
        return q4::Status::ok();
    });
    Q4_EXPECT_TRUE(server.start().is_ok());
    const uint16_t port = server.bound_port();

    const RawHttpResponse bad1 = http_post_json(port, "/v1/chat/completions", "{bad json");
    Q4_EXPECT_EQ(bad1.status_code, 400);
    q4::json::Value ej1;
    Q4_EXPECT_TRUE(q4::json::parse(bad1.body, ej1).is_ok());
    Q4_EXPECT_TRUE(ej1.find("error") != nullptr);

    const RawHttpResponse bad2 = http_post_json(port, "/v1/chat/completions", "{\"messages\":[]}");
    Q4_EXPECT_EQ(bad2.status_code, 400);

    const RawHttpResponse bad3 = http_post_json(port, "/v1/chat/completions", "{\"stream\":false}");
    Q4_EXPECT_EQ(bad3.status_code, 400);

    // Concurrent valid requests must be strictly serialized by gen_mutex_.
    std::vector<RawHttpResponse> results(3);
    std::vector<std::thread> threads;
    for (int i = 0; i < 3; ++i) {
        threads.emplace_back([&, i]() {
            results[static_cast<size_t>(i)] = http_post_json(
                port, "/v1/chat/completions",
                "{\"messages\":[{\"role\":\"user\",\"content\":\"ping\"}],\"stream\":false}");
        });
    }
    for (auto& t : threads) {
        t.join();
    }
    for (int i = 0; i < 3; ++i) {
        Q4_EXPECT_EQ(results[static_cast<size_t>(i)].status_code, 200);
    }
    Q4_EXPECT_EQ(max_in_flight.load(), 1);

    // Server remains healthy after error & concurrent load.
    const RawHttpResponse health = http_get(port, "/health");
    Q4_EXPECT_EQ(health.status_code, 200);

    server.stop();
}

Q4_TEST(http_routes_chunked_and_think_angle_brackets) {
    WsaScope wsa;
    Q4_EXPECT_TRUE(wsa.ok);

    q4::HttpServer::Config cfg;
    cfg.port = 0;

    q4::HttpServer server(cfg, [](const q4::ChatCompletionRequest& req,
                                  const q4::TokenSink& on_piece,
                                  q4::GenerateStats& stats) {
        Q4_EXPECT_TRUE(!req.enable_thinking);
        on_piece("<think>if x < y then 1</think>2 < 3");
        stats.prompt_tokens = 4;
        stats.completion_tokens = 5;
        return q4::Status::ok();
    });
    Q4_EXPECT_TRUE(server.start().is_ok());
    const uint16_t port = server.bound_port();

    const RawHttpResponse r404 = http_get(port, "/unknown");
    Q4_EXPECT_EQ(r404.status_code, 404);

    const RawHttpResponse r405 = http_get(port, "/v1/chat/completions");
    Q4_EXPECT_EQ(r405.status_code, 405);

    const std::string body =
        "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"hi\"}]}],"
        "\"enable_thinking\":false,\"stream\":false}";
    char hex_len[32];
    std::snprintf(hex_len, sizeof(hex_len), "%zx", body.size());
    const std::string chunked_req =
        "POST /v1/chat/completions HTTP/1.1\r\n"
        "Host: 127.0.0.1\r\n"
        "Content-Type: application/json\r\n"
        "Transfer-Encoding: chunked\r\n"
        "Connection: close\r\n\r\n" +
        std::string(hex_len) + "\r\n" + body + "\r\n0\r\n\r\n";
    const RawHttpResponse rc = send_raw_http(port, chunked_req);
    Q4_EXPECT_EQ(rc.status_code, 200);
    q4::json::Value cj;
    Q4_EXPECT_TRUE(q4::json::parse(rc.body, cj).is_ok());
    const auto* msg = cj.find("choices")->arr_val[0].find("message");
    Q4_EXPECT_EQ(msg->find("reasoning_content")->str_val, std::string("if x < y then 1"));
    Q4_EXPECT_EQ(msg->find("content")->str_val, std::string("2 < 3"));

    server.stop();
}

Q4_TEST(http_stats_endpoint_default_and_custom) {
    WsaScope wsa;
    Q4_EXPECT_TRUE(wsa.ok);

    q4::HttpServer::Config cfg;
    cfg.port = 0;
    cfg.model_id = "qwen4-35b-a3b";

    // 1. Default server without stats_fn returns 200 {"status":"ok"}.
    {
        q4::HttpServer server(cfg, [](const q4::ChatCompletionRequest&,
                                      const q4::TokenSink&,
                                      q4::GenerateStats&) {
            return q4::Status::ok();
        });
        Q4_EXPECT_TRUE(server.start().is_ok());
        const uint16_t port = server.bound_port();

        const RawHttpResponse def_res = http_get(port, "/v1/stats");
        Q4_EXPECT_EQ(def_res.status_code, 200);
        Q4_EXPECT_TRUE(def_res.headers.find("application/json") != std::string::npos);
        q4::json::Value dj;
        Q4_EXPECT_TRUE(q4::json::parse(def_res.body, dj).is_ok());
        Q4_EXPECT_TRUE(dj.find("status") != nullptr && dj.find("status")->str_val == "ok");

        const RawHttpResponse bad_method = http_post_json(port, "/v1/stats", "{}");
        Q4_EXPECT_EQ(bad_method.status_code, 405);

        // 2. set_stats_fn dynamically serves live telemetry JSON.
        std::atomic<int> calls{0};
        server.set_stats_fn([&]() -> std::string {
            const int c = calls.fetch_add(1) + 1;
            return std::string(
                "{\"model\":\"Qwen4-35B-A3B-Uncensored-AD-IQ2_XS.gguf\","
                "\"profile\":\"fast-2bit\","
                "\"expert_io\":\"mmap\","
                "\"ctx\":8192,"
                "\"threads\":6,"
                "\"gpu_temp_c\":") + std::to_string(60 + c) +
                ",\"gpu_peak_temp_c\":68,"
                "\"gpu_power_w\":28.5,"
                "\"max_gpu_temp_c\":78,"
                "\"vram_used_mib\":3950.2,"
                "\"vram_total_mib\":4095.5,"
                "\"ram_ws_mib\":6800.0,"
                "\"last_decode_tok_s\":8.42,"
                "\"last_prefill_tok_s\":21.1,"
                "\"mtp_enabled\":true,"
                "\"mtp_acceptance_pct\":85.5,"
                "\"tier_vram_pct\":28.1,"
                "\"tier_ram_pct\":71.9,"
                "\"tier_nvme_pct\":0.0}";
        });

        const RawHttpResponse s1 = http_get(port, "/v1/stats");
        Q4_EXPECT_EQ(s1.status_code, 200);
        q4::json::Value sj1;
        Q4_EXPECT_TRUE(q4::json::parse(s1.body, sj1).is_ok());
        Q4_EXPECT_EQ(sj1.find("model")->str_val, std::string("Qwen4-35B-A3B-Uncensored-AD-IQ2_XS.gguf"));
        Q4_EXPECT_EQ(sj1.find("profile")->str_val, std::string("fast-2bit"));
        Q4_EXPECT_EQ(sj1.find("gpu_temp_c")->int_val, 61LL);
        Q4_EXPECT_NEAR(sj1.find("last_decode_tok_s")->num_val, 8.42, 1e-6);
        Q4_EXPECT_TRUE(sj1.find("mtp_enabled")->bool_val);

        const RawHttpResponse s2 = http_get(port, "/v1/stats");
        Q4_EXPECT_EQ(s2.status_code, 200);
        q4::json::Value sj2;
        Q4_EXPECT_TRUE(q4::json::parse(s2.body, sj2).is_ok());
        Q4_EXPECT_EQ(sj2.find("gpu_temp_c")->int_val, 62LL);

        // /health remains unchanged.
        const RawHttpResponse h = http_get(port, "/health");
        Q4_EXPECT_EQ(h.status_code, 200);
        q4::json::Value hj;
        Q4_EXPECT_TRUE(q4::json::parse(h.body, hj).is_ok());
        Q4_EXPECT_EQ(hj.find("status")->str_val, std::string("ok"));
        Q4_EXPECT_EQ(hj.find("model")->str_val, std::string("qwen4-35b-a3b"));

        server.stop();
    }

    // 3. 3-argument constructor overload also works.
    {
        q4::HttpServer server(
            cfg,
            [](const q4::ChatCompletionRequest&, const q4::TokenSink&, q4::GenerateStats&) {
                return q4::Status::ok();
            },
            []() -> std::string { return "{\"profile\":\"quality-3bit\"}"; });
        Q4_EXPECT_TRUE(server.start().is_ok());
        const RawHttpResponse r = http_get(server.bound_port(), "/v1/stats");
        Q4_EXPECT_EQ(r.status_code, 200);
        q4::json::Value j;
        Q4_EXPECT_TRUE(q4::json::parse(r.body, j).is_ok());
        Q4_EXPECT_EQ(j.find("profile")->str_val, std::string("quality-3bit"));
        server.stop();
    }
}

int main() {
    return q4test::run_all();
}
