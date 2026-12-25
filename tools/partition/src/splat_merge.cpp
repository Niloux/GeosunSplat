#include "splat_merge.h"

#include <cstdio>
#include <cstring>
#include <sstream>

namespace part {

namespace {

const char* kTypeNames[] = {"char", "uchar", "short", "ushort", "int", "uint", "float", "double"};
const size_t kTypeSizes[] = {1, 1, 2, 2, 4, 4, 4, 8};

int type_of(const std::string& name) {
    for (int i = 0; i < 8; i++)
        if (name == kTypeNames[i]) return i;
    return -1;
}

float as_float(const uint8_t* p, int type) {
    switch (type) {
        case 0: { int8_t v; std::memcpy(&v, p, 1); return (float)v; }
        case 1: return (float)*p;
        case 2: { int16_t v; std::memcpy(&v, p, 2); return (float)v; }
        case 3: { uint16_t v; std::memcpy(&v, p, 2); return (float)v; }
        case 4: { int32_t v; std::memcpy(&v, p, 4); return (float)v; }
        case 5: { uint32_t v; std::memcpy(&v, p, 4); return (float)v; }
        case 6: { float v; std::memcpy(&v, p, 4); return v; }
        case 7: { double v; std::memcpy(&v, p, 8); return (float)v; }
        default: return 0.f;
    }
}

std::string trim(const std::string& s) {
    const size_t lo = s.find_first_not_of(" \t\r\n");
    if (lo == std::string::npos) return {};
    const size_t hi = s.find_last_not_of(" \t\r\n");
    return s.substr(lo, hi - lo + 1);
}

const PlyLayout::Property* find_prop(const PlyLayout& l, const std::string& name) {
    for (const auto& p : l.properties)
        if (p.name == name) return &p;
    return nullptr;
}

float read_prop(const uint8_t* row, const PlyLayout::Property& p) {
    return as_float(row + p.offset, p.type);
}

}  // namespace

size_t PlyLayout::offset_of(const std::string& name) const {
    for (const auto& p : properties)
        if (p.name == name) return p.offset;
    return SIZE_MAX;
}

PlyLayout read_ply_header(const std::string& path) {
    std::ifstream f(u8p(path), std::ios::binary);
    if (!f) throw std::runtime_error("cannot read " + path);
    PlyLayout out;
    std::string line;
    bool header_done = false;
    bool binary = false;
    int64_t vertex_count = -1;
    bool in_vertex = false;
    size_t offset = 0;
    size_t header_bytes = 0;
    int current_element = -1;   // 0 vertex, 1 something else
    while (std::getline(f, line)) {
        header_bytes += line.size() + 1;
        const std::string t = trim(line);
        if (t == "end_header") { header_done = true; break; }
        if (t.empty() || t.rfind("comment", 0) == 0 || t.rfind("obj_info", 0) == 0) continue;
        if (t == "format binary_little_endian 1.0") { binary = true; continue; }
        if (t.rfind("format ", 0) == 0)
            throw std::runtime_error(path + ": only binary_little_endian PLY is supported");
        if (t.rfind("element ", 0) == 0) {
            std::istringstream ss(t);
            std::string word, name;
            long long count = 0;
            ss >> word >> name >> count;
            if (name == "vertex") {
                vertex_count = count;
                current_element = 0;
                in_vertex = true;
            } else {
                if (count > 0)
                    throw std::runtime_error(path + ": element '" + name + "' is not supported");
                current_element = 1;
                in_vertex = false;
            }
            continue;
        }
        if (t.rfind("property ", 0) == 0) {
            std::istringstream ss(t);
            std::string word, type, name;
            ss >> word >> type >> name;
            if (!in_vertex) continue;
            const int ty = type_of(type);
            if (ty < 0) throw std::runtime_error(path + ": unsupported property type " + type);
            PlyLayout::Property p;
            p.name = name;
            p.type = ty;
            p.offset = offset;
            p.size = kTypeSizes[ty];
            offset += p.size;
            out.properties.push_back(p);
            continue;
        }
        if (t.rfind("property list", 0) == 0)
            throw std::runtime_error(path + ": list properties are not supported");
    }
    if (!header_done || !binary || vertex_count < 0 || current_element != 0)
        throw std::runtime_error(path + ": not a binary vertex PLY");
    out.stride = offset;
    out.count = vertex_count;
    out.header_bytes = header_bytes;
    return out;
}

void splat_normal(const float quat[4], const float log_scale[3], const double toward[3],
                  double out[3]) {
    double w = quat[0], x = quat[1], y = quat[2], z = quat[3];
    const double len = std::sqrt(w * w + x * x + y * y + z * z);
    if (len > 1e-20) { w /= len; x /= len; y /= len; z /= len; }
    const double cols[3][3] = {
        {1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w)},
        {2 * (x * y - z * w), 1 - 2 * (x * x + z * z), 2 * (y * z + x * w)},
        {2 * (x * z + y * w), 2 * (y * z - x * w), 1 - 2 * (x * x + y * y)}};
    int a = 0;
    if (log_scale[1] < log_scale[0] && log_scale[1] <= log_scale[2]) a = 1;
    else if (log_scale[2] < log_scale[0] && log_scale[2] < log_scale[1]) a = 2;
    for (int k = 0; k < 3; k++) out[k] = cols[a][k];
    if (out[0] * toward[0] + out[1] * toward[1] + out[2] * toward[2] < 0)
        for (int k = 0; k < 3; k++) out[k] = -out[k];
}

MergeStats merge_partition_splats(const ScenePartition& p, const std::vector<std::string>& paths,
                                  const std::string& out_path,
                                  const std::function<void(const std::string&)>& log,
                                  const std::vector<std::string>& part_out_paths,
                                  const std::string& scratch_body) {
    MergeStats stats;
    stats.parts.resize((size_t)p.num_parts);
    if (!p.field) throw std::runtime_error("merge: the partition has no label field");
    {
        std::error_code ec;
        if (!u8p(out_path).parent_path().empty())
            fs::create_directories(u8p(out_path).parent_path(), ec);
    }
    const std::string body_path = scratch_body.empty() ? out_path + ".body" : scratch_body;
    std::string schema;
    size_t row_bytes = 0;
    size_t header_bytes = 0;
    int64_t kept_total = 0;
    std::vector<int64_t> part_kept(part_out_paths.size(), 0);

    {
        std::ofstream body(u8p(body_path), std::ios::binary | std::ios::trunc);
        if (!body) throw std::runtime_error("cannot write " + body_path);

        for (int k = 0; k < p.num_parts; k++) {
            if (k >= (int)paths.size() || paths[(size_t)k].empty()) continue;
            const std::string& ply = paths[(size_t)k];
            const PlyLayout layout = read_ply_header(ply);
            const PlyLayout::Property* px = find_prop(layout, "x");
            const PlyLayout::Property* py = find_prop(layout, "y");
            const PlyLayout::Property* pz = find_prop(layout, "z");
            const PlyLayout::Property* rot[4] = {find_prop(layout, "rot_0"), find_prop(layout, "rot_1"),
                                                 find_prop(layout, "rot_2"), find_prop(layout, "rot_3")};
            const PlyLayout::Property* scl[3] = {find_prop(layout, "scale_0"), find_prop(layout, "scale_1"),
                                                 find_prop(layout, "scale_2")};
            if (!px || !py || !pz)
                throw std::runtime_error(ply + ": missing x/y/z");
            for (int r = 0; r < 4; r++)
                if (!rot[r]) throw std::runtime_error(ply + ": missing rot_" + std::to_string(r));
            for (int r = 0; r < 3; r++)
                if (!scl[r]) throw std::runtime_error(ply + ": missing scale_" + std::to_string(r));

            // One shared schema: same property names, types and order.
            std::string this_schema;
            for (const auto& prop : layout.properties)
                this_schema += std::string("property ") + kTypeNames[prop.type] + " " + prop.name + "\n";
            if (schema.empty()) {
                schema = this_schema;
                row_bytes = layout.stride;
                header_bytes = layout.header_bytes;
            } else if (this_schema != schema) {
                throw std::runtime_error("merge: parts have different PLY schemas (" + ply + ")");
            }

            LabelField camera_field;
            if (!p.field->euclidean) {
                std::vector<float> centers;
                for (int32_t f : p.frames_of(k))
                    centers.insert(centers.end(), p.frame_centers.begin() + (size_t)f * 3,
                                   p.frame_centers.begin() + (size_t)f * 3 + 3);
                const std::vector<int32_t> labels(centers.size() / 3, 0);
                camera_field = LabelField::build(centers.data(), labels.data(), nullptr,
                                                 (int64_t)labels.size(), 4);
            }

            // 只有调用方明确要保留每块独立 PLY 时才写；未打开时不能碰 part_kept。
            const bool write_part =
                (size_t)k < part_out_paths.size() && !part_out_paths[(size_t)k].empty();
            std::ofstream part_body;
            if (write_part) {
                std::error_code ec;
                const auto parent = u8p(part_out_paths[(size_t)k]).parent_path();
                if (!parent.empty())
                    fs::create_directories(parent, ec);
                part_body.open(u8p(part_out_paths[(size_t)k] + ".body"),
                               std::ios::binary | std::ios::trunc);
                if (!part_body)
                    throw std::runtime_error("cannot write " + part_out_paths[(size_t)k] + ".body");
            }

            std::ifstream in(u8p(ply), std::ios::binary);
            if (!in) throw std::runtime_error("cannot read " + ply);
            in.seekg((std::streamoff)layout.header_bytes);
            std::vector<uint8_t> rows((size_t)layout.stride * 65536);
            std::vector<uint8_t> kept;
            int64_t read = 0, kept_here = 0;
            while (read < layout.count) {
                const int64_t n = std::min<int64_t>(65536, layout.count - read);
                in.read(reinterpret_cast<char*>(rows.data()), (std::streamsize)(n * layout.stride));
                if (in.gcount() != (std::streamsize)(n * layout.stride))
                    throw std::runtime_error(ply + ": truncated vertex data");
                kept.clear();
                for (int64_t i = 0; i < n; i++) {
                    const uint8_t* row = rows.data() + (size_t)i * layout.stride;
                    const double q[3] = {read_prop(row, *px), read_prop(row, *py), read_prop(row, *pz)};
                    double normal[3];
                    const double* np = nullptr;
                    if (!p.field->euclidean) {
                        const int64_t camera = camera_field.nearest_seed(q);
                        if (camera >= 0) {
                            const float* seed = camera_field.seeds.data() + (size_t)camera * 4;
                            const double to[3] = {seed[0] - q[0], seed[1] - q[1], seed[2] - q[2]};
                            float quat[4], scale[3];
                            for (int r = 0; r < 4; r++) quat[r] = read_prop(row, *rot[r]);
                            for (int r = 0; r < 3; r++) scale[r] = read_prop(row, *scl[r]);
                            splat_normal(quat, scale, to, normal);
                            np = normal;
                        }
                    }
                    if (p.field->label(q, np) == k) {
                        kept.insert(kept.end(), row, row + layout.stride);
                        kept_here++;
                    }
                }
                if (!kept.empty()) {
                    body.write(reinterpret_cast<const char*>(kept.data()),
                               (std::streamsize)kept.size());
                    if (write_part)
                        part_body.write(reinterpret_cast<const char*>(kept.data()),
                                        (std::streamsize)kept.size());
                }
                read += n;
            }
            if (write_part) {
                part_body.flush();
                if (!part_body)
                    throw std::runtime_error("cannot write " + part_out_paths[(size_t)k]);
                part_kept[(size_t)k] = kept_here;
            }
            stats.parts[(size_t)k].read = layout.count;
            stats.parts[(size_t)k].kept = kept_here;
            kept_total += kept_here;
            if (log) {
                char buf[256];
                std::snprintf(buf, sizeof buf, "part %d: %lld splats read, %lld inside its region (%s)",
                              k, (long long)layout.count, (long long)kept_here, ply.c_str());
                log(buf);
            }
        }
        body.flush();
        if (!body) throw std::runtime_error("cannot write " + body_path);
    }
    stats.total = kept_total;

    // Assemble: header with the kept count, then the body rows.
    const auto assemble = [&](const std::string& target, int64_t count, const std::string& source_body) {
        std::string head = "ply\nformat binary_little_endian 1.0\n";
        head += "element vertex " + std::to_string(count) + "\n";
        head += schema;
        head += "end_header\n";

        std::ofstream out(u8p(target), std::ios::binary | std::ios::trunc);
        if (!out) throw std::runtime_error("cannot write " + target);
        out.write(head.data(), (std::streamsize)head.size());
        std::ifstream body(u8p(source_body), std::ios::binary);
        if (!body) throw std::runtime_error("cannot read " + source_body);
        std::vector<char> buffer(1 << 20);
        while (body) {
            body.read(buffer.data(), (std::streamsize)buffer.size());
            out.write(buffer.data(), body.gcount());
        }
        out.flush();
        if (!out) throw std::runtime_error("cannot write " + target);
    };

    assemble(out_path, kept_total, body_path);
    std::error_code ec;
    fs::remove(u8p(body_path), ec);

    for (size_t k = 0; k < part_out_paths.size(); ++k) {
        if (part_out_paths[k].empty())
            continue;
        const std::string source_body = part_out_paths[k] + ".body";
        assemble(part_out_paths[k], part_kept[k], source_body);
        fs::remove(u8p(source_body), ec);
    }
    (void)header_bytes;
    (void)row_bytes;
    return stats;
}

}  // namespace part
