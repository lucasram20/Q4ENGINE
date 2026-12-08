#pragma once
#include <string>
#include <utility>

namespace q4 {

class Status {
public:
    static Status ok() { return Status(); }
    static Status error(std::string msg) { return Status(std::move(msg)); }

    bool is_ok() const { return ok_; }
    explicit operator bool() const { return ok_; }
    const std::string& message() const { return msg_; }

private:
    Status() : ok_(true) {}
    explicit Status(std::string msg) : ok_(false), msg_(std::move(msg)) {}

    bool ok_;
    std::string msg_;
};

} // namespace q4
