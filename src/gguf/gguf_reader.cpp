#include "gguf/gguf_reader.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <limits>
#include <utility>

namespace q4 {
namespace {

constexpr uint32_t kGgufMagic = 0x46554747u; // "GGUF" little-endian
constexpr uint32_t kGgufVersion3 = 3u;
constexpr uint64_t kMaxStringBytes = 1ULL << 30; // 1 GiB upper sanity bound
constexpr int kMaxArrayDepth = 16;
constexpr size_t kIoBufferBytes = 256u * 1024u;

class BufferedFileReader {
public:
    explicit BufferedFileReader(const std::wstring& path) : buf_(kIoBufferBytes) {
        if (_wfopen_s(&fp_, path.c_str(), L"rb") != 0 || fp_ == nullptr) {
            fp_ = nullptr;
            return;
        }
        if (_fseeki64(fp_, 0, SEEK_END) != 0) {
            close();
            return;
        }
        const int64_t sz = _ftelli64(fp_);
        if (sz < 0 || _fseeki64(fp_, 0, SEEK_SET) != 0) {
            close();
            return;
        }
        file_size_ = static_cast<uint64_t>(sz);
    }

    ~BufferedFileReader() { close(); }

    BufferedFileReader(const BufferedFileReader&) = delete;
    BufferedFileReader& operator=(const BufferedFileReader&) = delete;

    bool is_open() const { return fp_ != nullptr; }
    uint64_t file_size() const { return file_size_; }
    uint64_t bytes_read() const { return logical_pos_; }
    uint64_t remaining() const { return file_size_ - logical_pos_; }

    bool read_bytes(void* dst, size_t n) {
        if (n > remaining()) {
            return false;
        }
        auto* out = static_cast<uint8_t*>(dst);
        while (n > 0) {
            const size_t avail = buf_end_ - buf_pos_;
            if (avail > 0) {
                const size_t take = std::min(avail, n);
                std::memcpy(out, buf_.data() + buf_pos_, take);
                buf_pos_ += take;
                logical_pos_ += take;
                out += take;
                n -= take;
                continue;
            }
            if (n >= buf_.size()) {
                const size_t got = std::fread(out, 1, n, fp_);
                if (got != n) {
                    return false;
                }
                disk_pos_ += got;
                logical_pos_ += got;
                return true;
            }
            const uint64_t disk_rem = file_size_ - disk_pos_;
            const size_t to_read = static_cast<size_t>(std::min<uint64_t>(buf_.size(), disk_rem));
            if (to_read == 0) {
                return false;
            }
            const size_t got = std::fread(buf_.data(), 1, to_read, fp_);
            if (got == 0) {
                return false;
            }
            disk_pos_ += got;
            buf_pos_ = 0;
            buf_end_ = got;
        }
        return true;
    }

    template <typename T>
    bool read_pod(T& out) {
        return read_bytes(&out, sizeof(T));
    }

    bool read_string(std::string& out, const char* context) {
        uint64_t len = 0;
        if (!read_pod(len)) {
            err_ = std::string("Unexpected EOF reading string length (") + context + ")";
            return false;
        }
        if (len > remaining() || len > kMaxStringBytes) {
            err_ = std::string("Invalid GGUF string length (") + context + ")";
            return false;
        }
        out.resize(static_cast<size_t>(len));
        if (len > 0 && !read_bytes(out.data(), static_cast<size_t>(len))) {
            err_ = std::string("Unexpected EOF reading string payload (") + context + ")";
            return false;
        }
        return true;
    }

    const std::string& last_error() const { return err_; }

private:
    void close() {
        if (fp_ != nullptr) {
            std::fclose(fp_);
            fp_ = nullptr;
        }
    }

    std::FILE* fp_ = nullptr;
    std::vector<uint8_t> buf_;
    size_t buf_pos_ = 0;
    size_t buf_end_ = 0;
    uint64_t disk_pos_ = 0;
    uint64_t logical_pos_ = 0;
    uint64_t file_size_ = 0;
    std::string err_;
};

bool is_valid_gguf_type(uint32_t raw) {
    return raw <= static_cast<uint32_t>(GGUFType::FLOAT64);
}

uint64_t min_elem_bytes(GGUFType t) {
    switch (t) {
        case GGUFType::UINT8:
        case GGUFType::INT8:
        case GGUFType::BOOL:    return 1;
        case GGUFType::UINT16:
        case GGUFType::INT16:   return 2;
        case GGUFType::UINT32:
        case GGUFType::INT32:
        case GGUFType::FLOAT32: return 4;
        case GGUFType::UINT64:
        case GGUFType::INT64:
        case GGUFType::FLOAT64:
        case GGUFType::STRING:  return 8;
        case GGUFType::ARRAY:   return 12;
        default:                return 1;
    }
}

bool is_unsigned_or_bool(GGUFType t) {
    return t == GGUFType::UINT8 || t == GGUFType::UINT16 ||
           t == GGUFType::UINT32 || t == GGUFType::UINT64 ||
           t == GGUFType::BOOL;
}

bool is_signed_int(GGUFType t) {
    return t == GGUFType::INT8 || t == GGUFType::INT16 ||
           t == GGUFType::INT32 || t == GGUFType::INT64;
}

bool is_float_type(GGUFType t) {
    return t == GGUFType::FLOAT32 || t == GGUFType::FLOAT64;
}

Status read_scalar_u64(BufferedFileReader& r, GGUFType t, uint64_t& out) {
    switch (t) {
        case GGUFType::UINT8: {
            uint8_t v = 0;
            if (!r.read_pod(v)) return Status::error("Unexpected EOF reading UINT8");
            out = v;
            return Status::ok();
        }
        case GGUFType::BOOL: {
            uint8_t v = 0;
            if (!r.read_pod(v)) return Status::error("Unexpected EOF reading BOOL");
            out = (v != 0) ? 1ULL : 0ULL;
            return Status::ok();
        }
        case GGUFType::UINT16: {
            uint16_t v = 0;
            if (!r.read_pod(v)) return Status::error("Unexpected EOF reading UINT16");
            out = v;
            return Status::ok();
        }
        case GGUFType::UINT32: {
            uint32_t v = 0;
            if (!r.read_pod(v)) return Status::error("Unexpected EOF reading UINT32");
            out = v;
            return Status::ok();
        }
        case GGUFType::UINT64: {
            uint64_t v = 0;
            if (!r.read_pod(v)) return Status::error("Unexpected EOF reading UINT64");
            out = v;
            return Status::ok();
        }
        default:
            return Status::error("Internal error: non-unsigned type in read_scalar_u64");
    }
}

Status read_scalar_i64(BufferedFileReader& r, GGUFType t, int64_t& out) {
    switch (t) {
        case GGUFType::INT8: {
            int8_t v = 0;
            if (!r.read_pod(v)) return Status::error("Unexpected EOF reading INT8");
            out = v;
            return Status::ok();
        }
        case GGUFType::INT16: {
            int16_t v = 0;
            if (!r.read_pod(v)) return Status::error("Unexpected EOF reading INT16");
            out = v;
            return Status::ok();
        }
        case GGUFType::INT32: {
            int32_t v = 0;
            if (!r.read_pod(v)) return Status::error("Unexpected EOF reading INT32");
            out = v;
            return Status::ok();
        }
        case GGUFType::INT64: {
            int64_t v = 0;
            if (!r.read_pod(v)) return Status::error("Unexpected EOF reading INT64");
            out = v;
            return Status::ok();
        }
        default:
            return Status::error("Internal error: non-signed type in read_scalar_i64");
    }
}

Status read_scalar_f64(BufferedFileReader& r, GGUFType t, double& out) {
    if (t == GGUFType::FLOAT32) {
        float v = 0.0f;
        if (!r.read_pod(v)) return Status::error("Unexpected EOF reading FLOAT32");
        out = static_cast<double>(v);
        return Status::ok();
    }
    if (t == GGUFType::FLOAT64) {
        double v = 0.0;
        if (!r.read_pod(v)) return Status::error("Unexpected EOF reading FLOAT64");
        out = v;
        return Status::ok();
    }
    return Status::error("Internal error: non-float type in read_scalar_f64");
}

Status read_kv_value(BufferedFileReader& r, GGUFType type, GGUFValue& out, int depth) {
    if (depth > kMaxArrayDepth) {
        return Status::error("GGUF nested array depth exceeds limit");
    }
    out.type = type;

    if (is_unsigned_or_bool(type)) {
        uint64_t v = 0;
        Status st = read_scalar_u64(r, type, v);
        if (!st) return st;
        out.data = v;
        return Status::ok();
    }
    if (is_signed_int(type)) {
        int64_t v = 0;
        Status st = read_scalar_i64(r, type, v);
        if (!st) return st;
        out.data = v;
        return Status::ok();
    }
    if (is_float_type(type)) {
        double v = 0.0;
        Status st = read_scalar_f64(r, type, v);
        if (!st) return st;
        out.data = v;
        return Status::ok();
    }
    if (type == GGUFType::STRING) {
        std::string s;
        if (!r.read_string(s, "kv string")) {
            return Status::error(r.last_error());
        }
        out.data = std::move(s);
        return Status::ok();
    }
    if (type == GGUFType::ARRAY) {
        uint32_t raw_elem = 0;
        uint64_t count = 0;
        if (!r.read_pod(raw_elem) || !r.read_pod(count)) {
            return Status::error("Unexpected EOF reading GGUF array header");
        }
        if (!is_valid_gguf_type(raw_elem)) {
            return Status::error("Invalid GGUF array element type");
        }
        const auto elem_type = static_cast<GGUFType>(raw_elem);
        out.elem_type = elem_type;

        const uint64_t min_bytes = min_elem_bytes(elem_type);
        if (count > r.remaining() / min_bytes) {
            return Status::error("GGUF array element count exceeds remaining file bytes");
        }

        const size_t n = static_cast<size_t>(count);
        if (is_unsigned_or_bool(elem_type)) {
            std::vector<uint64_t> arr(n);
            for (size_t i = 0; i < n; ++i) {
                Status st = read_scalar_u64(r, elem_type, arr[i]);
                if (!st) return st;
            }
            out.data = std::move(arr);
            return Status::ok();
        }
        if (is_signed_int(elem_type)) {
            std::vector<int64_t> arr(n);
            for (size_t i = 0; i < n; ++i) {
                Status st = read_scalar_i64(r, elem_type, arr[i]);
                if (!st) return st;
            }
            out.data = std::move(arr);
            return Status::ok();
        }
        if (is_float_type(elem_type)) {
            std::vector<double> arr(n);
            for (size_t i = 0; i < n; ++i) {
                Status st = read_scalar_f64(r, elem_type, arr[i]);
                if (!st) return st;
            }
            out.data = std::move(arr);
            return Status::ok();
        }
        if (elem_type == GGUFType::STRING) {
            std::vector<std::string> arr(n);
            for (size_t i = 0; i < n; ++i) {
                if (!r.read_string(arr[i], "kv array string")) {
                    return Status::error(r.last_error());
                }
            }
            out.data = std::move(arr);
            return Status::ok();
        }
        if (elem_type == GGUFType::ARRAY) {
            auto arr = std::make_shared<std::vector<GGUFValue>>(n);
            for (size_t i = 0; i < n; ++i) {
                Status st = read_kv_value(r, GGUFType::ARRAY, (*arr)[i], depth + 1);
                if (!st) return st;
            }
            out.data = std::move(arr);
            return Status::ok();
        }
    }

    return Status::error("Unsupported GGUF KV value type");
}

} // namespace

Status GGUFReader::open(const std::wstring& path) {
    file_size_ = 0;
    data_offset_ = 0;
    kvs_.clear();
    tensors_.clear();
    tensor_index_.clear();

    BufferedFileReader reader(path);
    if (!reader.is_open()) {
        return Status::error("Failed to open GGUF file");
    }
    file_size_ = reader.file_size();

    uint32_t magic = 0;
    uint32_t version = 0;
    uint64_t tensor_count = 0;
    uint64_t kv_count = 0;
    if (!reader.read_pod(magic) || !reader.read_pod(version) ||
        !reader.read_pod(tensor_count) || !reader.read_pod(kv_count)) {
        return Status::error("Truncated GGUF file header");
    }
    if (magic != kGgufMagic) {
        return Status::error("Invalid GGUF magic bytes");
    }
    if (version != kGgufVersion3) {
        return Status::error("Unsupported GGUF version (expected v3)");
    }

    // Minimal entry bounds prevent bogus multi-GB reservations on corrupt headers.
    if (kv_count > reader.remaining() / 12ULL) {
        return Status::error("GGUF KV count exceeds remaining header bytes");
    }
    if (tensor_count > reader.remaining() / 24ULL) {
        return Status::error("GGUF tensor count exceeds remaining header bytes");
    }

    kvs_.reserve(static_cast<size_t>(std::min<uint64_t>(kv_count, 65536ULL)));
    for (uint64_t i = 0; i < kv_count; ++i) {
        std::string key;
        if (!reader.read_string(key, "kv key")) {
            return Status::error(reader.last_error());
        }
        uint32_t raw_type = 0;
        if (!reader.read_pod(raw_type)) {
            return Status::error("Unexpected EOF reading GGUF KV type for key: " + key);
        }
        if (!is_valid_gguf_type(raw_type)) {
            return Status::error("Unknown GGUF KV type for key: " + key);
        }
        GGUFValue val;
        Status st = read_kv_value(reader, static_cast<GGUFType>(raw_type), val, 0);
        if (!st) {
            return Status::error(st.message() + " (key: " + key + ")");
        }
        if (!kvs_.emplace(std::move(key), std::move(val)).second) {
            return Status::error("Duplicate GGUF KV key");
        }
    }

    tensors_.reserve(static_cast<size_t>(std::min<uint64_t>(tensor_count, 65536ULL)));
    tensor_index_.reserve(static_cast<size_t>(std::min<uint64_t>(tensor_count, 65536ULL)));

    struct RawTensorMeta {
        TensorDesc desc;
        uint64_t rel_offset = 0;
    };
    std::vector<RawTensorMeta> raw_tensors;
    raw_tensors.reserve(static_cast<size_t>(tensor_count));

    for (uint64_t i = 0; i < tensor_count; ++i) {
        RawTensorMeta meta;
        if (!reader.read_string(meta.desc.name, "tensor name")) {
            return Status::error(reader.last_error());
        }
        if (meta.desc.name.empty()) {
            return Status::error("Empty GGUF tensor name");
        }
        if (!reader.read_pod(meta.desc.n_dims)) {
            return Status::error("Unexpected EOF reading tensor n_dims: " + meta.desc.name);
        }
        if (meta.desc.n_dims == 0 || meta.desc.n_dims > 4) {
            return Status::error("Invalid tensor n_dims for: " + meta.desc.name);
        }
        for (uint32_t d = 0; d < meta.desc.n_dims; ++d) {
            if (!reader.read_pod(meta.desc.dims[d])) {
                return Status::error("Unexpected EOF reading tensor dims: " + meta.desc.name);
            }
            if (meta.desc.dims[d] == 0) {
                return Status::error("Zero tensor dimension for: " + meta.desc.name);
            }
        }
        for (uint32_t d = meta.desc.n_dims; d < 4; ++d) {
            meta.desc.dims[d] = 1;
        }

        uint32_t raw_type = 0;
        if (!reader.read_pod(raw_type) || !reader.read_pod(meta.rel_offset)) {
            return Status::error("Unexpected EOF reading tensor type/offset: " + meta.desc.name);
        }
        meta.desc.type = static_cast<GGMLType>(raw_type);
        const uint32_t bs = block_size(meta.desc.type);
        const size_t ts = type_size(meta.desc.type);
        if (bs == 0 || ts == 0) {
            return Status::error("Unsupported GGMLType " + std::to_string(raw_type) +
                                 " on tensor: " + meta.desc.name);
        }
        if (meta.desc.dims[0] > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) ||
            (meta.desc.dims[0] % static_cast<uint64_t>(bs)) != 0) {
            return Status::error("Tensor cols not divisible by quant block_size: " + meta.desc.name);
        }
        const size_t rb = row_bytes(meta.desc.type, static_cast<int64_t>(meta.desc.dims[0]));
        if (rb == 0) {
            return Status::error("Invalid row_bytes for tensor: " + meta.desc.name);
        }

        uint64_t n_bytes = static_cast<uint64_t>(rb);
        for (uint32_t d = 1; d < 4; ++d) {
            if (meta.desc.dims[d] > 0 && n_bytes > (std::numeric_limits<uint64_t>::max)() / meta.desc.dims[d]) {
                return Status::error("Tensor byte size overflow: " + meta.desc.name);
            }
            n_bytes *= meta.desc.dims[d];
        }
        meta.desc.n_bytes = n_bytes;
        raw_tensors.push_back(std::move(meta));
    }

    uint64_t alignment = 32ULL;
    if (has_kv("general.alignment")) {
        const int64_t a = get_i64("general.alignment", -1);
        if (a <= 0 || (static_cast<uint64_t>(a) & (static_cast<uint64_t>(a) - 1ULL)) != 0ULL) {
            return Status::error("Invalid general.alignment (must be positive power of 2)");
        }
        alignment = static_cast<uint64_t>(a);
    }

    const uint64_t header_end = reader.bytes_read();
    const uint64_t rem = header_end % alignment;
    const uint64_t pad = (rem == 0) ? 0 : (alignment - rem);
    if (header_end > (std::numeric_limits<uint64_t>::max)() - pad) {
        return Status::error("GGUF data_offset overflow");
    }
    data_offset_ = header_end + pad;

    if (tensor_count > 0 && data_offset_ > file_size_) {
        return Status::error("GGUF file truncated before tensor data section");
    }

    for (size_t i = 0; i < raw_tensors.size(); ++i) {
        auto& meta = raw_tensors[i];
        if (meta.rel_offset > (std::numeric_limits<uint64_t>::max)() - data_offset_) {
            return Status::error("Tensor file_offset overflow: " + meta.desc.name);
        }
        meta.desc.file_offset = data_offset_ + meta.rel_offset;
        if (meta.desc.n_bytes > file_size_ || meta.desc.file_offset > file_size_ - meta.desc.n_bytes) {
            return Status::error("Tensor payload exceeds file size: " + meta.desc.name);
        }
        if (!tensor_index_.emplace(meta.desc.name, tensors_.size()).second) {
            return Status::error("Duplicate GGUF tensor name: " + meta.desc.name);
        }
        tensors_.push_back(std::move(meta.desc));
    }

    return Status::ok();
}

const GGUFValue* GGUFReader::find_kv(const std::string& key) const {
    const auto it = kvs_.find(key);
    return (it == kvs_.end()) ? nullptr : &it->second;
}

bool GGUFReader::has_kv(const std::string& key) const {
    return find_kv(key) != nullptr;
}

int64_t GGUFReader::get_i64(const std::string& key, int64_t def) const {
    const GGUFValue* v = find_kv(key);
    if (v == nullptr) {
        return def;
    }
    if (const auto* p = std::get_if<int64_t>(&v->data)) {
        return *p;
    }
    if (const auto* p = std::get_if<uint64_t>(&v->data)) {
        return static_cast<int64_t>(*p);
    }
    return def;
}

double GGUFReader::get_f64(const std::string& key, double def) const {
    const GGUFValue* v = find_kv(key);
    if (v == nullptr) {
        return def;
    }
    if (const auto* p = std::get_if<double>(&v->data)) {
        return *p;
    }
    if (const auto* p = std::get_if<int64_t>(&v->data)) {
        return static_cast<double>(*p);
    }
    if (const auto* p = std::get_if<uint64_t>(&v->data)) {
        return static_cast<double>(*p);
    }
    return def;
}

std::string GGUFReader::get_str(const std::string& key, const std::string& def) const {
    const GGUFValue* v = find_kv(key);
    if (v == nullptr) {
        return def;
    }
    if (const auto* p = std::get_if<std::string>(&v->data)) {
        return *p;
    }
    return def;
}

std::vector<int64_t> GGUFReader::get_i64_array(const std::string& key) const {
    const GGUFValue* v = find_kv(key);
    if (v == nullptr || v->type != GGUFType::ARRAY) {
        return {};
    }
    if (const auto* p = std::get_if<std::vector<int64_t>>(&v->data)) {
        return *p;
    }
    if (const auto* p = std::get_if<std::vector<uint64_t>>(&v->data)) {
        std::vector<int64_t> res(p->size());
        for (size_t i = 0; i < p->size(); ++i) {
            res[i] = static_cast<int64_t>((*p)[i]);
        }
        return res;
    }
    return {};
}

std::vector<uint64_t> GGUFReader::get_u64_array(const std::string& key) const {
    const GGUFValue* v = find_kv(key);
    if (v == nullptr || v->type != GGUFType::ARRAY) {
        return {};
    }
    if (const auto* p = std::get_if<std::vector<uint64_t>>(&v->data)) {
        return *p;
    }
    if (const auto* p = std::get_if<std::vector<int64_t>>(&v->data)) {
        std::vector<uint64_t> res(p->size());
        for (size_t i = 0; i < p->size(); ++i) {
            res[i] = static_cast<uint64_t>((*p)[i]);
        }
        return res;
    }
    return {};
}

std::vector<std::string> GGUFReader::get_str_array(const std::string& key) const {
    const GGUFValue* v = find_kv(key);
    if (v == nullptr || v->type != GGUFType::ARRAY) {
        return {};
    }
    if (const auto* p = std::get_if<std::vector<std::string>>(&v->data)) {
        return *p;
    }
    return {};
}

const TensorDesc* GGUFReader::find_tensor(const std::string& name) const {
    const auto it = tensor_index_.find(name);
    if (it == tensor_index_.end()) {
        return nullptr;
    }
    return &tensors_[it->second];
}

} // namespace q4
