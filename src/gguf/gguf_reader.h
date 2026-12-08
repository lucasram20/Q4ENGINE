#pragma once
#include "core/status.h"
#include "core/types.h"

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

namespace q4 {

enum class GGUFType : uint32_t {
    UINT8   = 0,
    INT8    = 1,
    UINT16  = 2,
    INT16   = 3,
    UINT32  = 4,
    INT32   = 5,
    FLOAT32 = 6,
    BOOL    = 7,
    STRING  = 8,
    ARRAY   = 9,
    UINT64  = 10,
    INT64   = 11,
    FLOAT64 = 12,
};

struct GGUFValue {
    using NestedArrayPtr = std::shared_ptr<std::vector<GGUFValue>>;
    using Payload = std::variant<
        std::monostate,
        uint64_t,
        int64_t,
        double,
        std::string,
        std::vector<uint64_t>,
        std::vector<int64_t>,
        std::vector<double>,
        std::vector<std::string>,
        NestedArrayPtr>;

    GGUFType type = GGUFType::UINT32;
    GGUFType elem_type = GGUFType::UINT32;
    Payload data;
};

class GGUFReader {
public:
    /// Parses only the GGUF v3 header (KV metadata and tensor directory) via buffered I/O.
    Status open(const std::wstring& path);

    uint64_t data_offset() const { return data_offset_; }
    uint64_t file_size() const { return file_size_; }

    bool has_kv(const std::string& key) const;
    int64_t get_i64(const std::string& key, int64_t def = 0) const;
    double get_f64(const std::string& key, double def = 0.0) const;
    std::string get_str(const std::string& key, const std::string& def = "") const;
    std::vector<int64_t> get_i64_array(const std::string& key) const;
    std::vector<uint64_t> get_u64_array(const std::string& key) const;
    std::vector<std::string> get_str_array(const std::string& key) const;

    const TensorDesc* find_tensor(const std::string& name) const;
    const std::vector<TensorDesc>& tensors() const { return tensors_; }

private:
    const GGUFValue* find_kv(const std::string& key) const;

    uint64_t file_size_ = 0;
    uint64_t data_offset_ = 0;
    std::unordered_map<std::string, GGUFValue> kvs_;
    std::vector<TensorDesc> tensors_;
    std::unordered_map<std::string, size_t> tensor_index_;
};

} // namespace q4
