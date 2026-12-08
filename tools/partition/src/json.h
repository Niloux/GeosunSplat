#pragma once

// Minimal JSON value with a parser and a pretty writer. Only what
// partition.json needs: objects, arrays, strings, numbers, bools, null.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace part {

struct Json {
    enum class Type { Null, Bool, Number, String, Array, Object };
    Type type = Type::Null;
    bool boolean = false;
    double number = 0;
    std::string str;
    std::vector<Json> arr;
    std::vector<std::pair<std::string, Json>> obj;

    bool is_null() const { return type == Type::Null; }
    bool is_object() const { return type == Type::Object; }
    bool is_array() const { return type == Type::Array; }

    const Json* find(const std::string& key) const {
        if (type != Type::Object) return nullptr;
        for (const auto& kv : obj)
            if (kv.first == key) return &kv.second;
        return nullptr;
    }
    double as_number(double fallback = 0) const {
        if (type == Type::Number) return number;
        if (type == Type::Bool) return boolean ? 1 : 0;
        return fallback;
    }
    int as_int(int fallback = 0) const { return (int)std::lround(as_number((double)fallback)); }
    long long as_ll(long long fallback = 0) const { return (long long)std::llround(as_number((double)fallback)); }
    bool as_bool(bool fallback = false) const {
        if (type == Type::Bool) return boolean;
        if (type == Type::Number) return number != 0;
        return fallback;
    }
    std::string as_string(const std::string& fallback = {}) const {
        return type == Type::String ? str : fallback;
    }
    double get_double(const std::string& key, double fallback) const {
        const Json* v = find(key);
        return v ? v->as_number(fallback) : fallback;
    }
    int get_int(const std::string& key, int fallback) const {
        const Json* v = find(key);
        return v ? v->as_int(fallback) : fallback;
    }
    std::string get_string(const std::string& key, const std::string& fallback) const {
        const Json* v = find(key);
        return v ? v->as_string(fallback) : fallback;
    }
};

namespace json_detail {

struct Parser {
    const char* p;
    const char* end;
    explicit Parser(const std::string& s) : p(s.data()), end(s.data() + s.size()) {}

    void ws() {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) p++;
    }
    bool eat(char c) {
        ws();
        if (p < end && *p == c) { p++; return true; }
        return false;
    }
    [[noreturn]] void fail(const char* why) const {
        throw std::runtime_error(std::string("JSON: ") + why);
    }
    std::string string() {
        if (!eat('"')) fail("expected string");
        std::string out;
        while (p < end && *p != '"') {
            char c = *p++;
            if (c != '\\') { out += c; continue; }
            if (p >= end) fail("truncated escape");
            switch (*p++) {
                case '"': out += '"'; break;
                case '\\': out += '\\'; break;
                case '/': out += '/'; break;
                case 'b': out += '\b'; break;
                case 'f': out += '\f'; break;
                case 'n': out += '\n'; break;
                case 'r': out += '\r'; break;
                case 't': out += '\t'; break;
                case 'u': {
                    if (end - p < 4) fail("bad \\u");
                    unsigned v = 0;
                    for (int i = 0; i < 4; i++) {
                        const char h = *p++;
                        v <<= 4;
                        if (h >= '0' && h <= '9') v |= (unsigned)(h - '0');
                        else if (h >= 'a' && h <= 'f') v |= (unsigned)(h - 'a' + 10);
                        else if (h >= 'A' && h <= 'F') v |= (unsigned)(h - 'A' + 10);
                        else fail("bad hex");
                    }
                    if (v < 0x80) out += (char)v;
                    else if (v < 0x800) {
                        out += (char)(0xC0 | (v >> 6));
                        out += (char)(0x80 | (v & 0x3F));
                    } else {
                        out += (char)(0xE0 | (v >> 12));
                        out += (char)(0x80 | ((v >> 6) & 0x3F));
                        out += (char)(0x80 | (v & 0x3F));
                    }
                    break;
                }
                default: fail("bad escape");
            }
        }
        if (p >= end) fail("unterminated string");
        p++;
        return out;
    }
    Json value() {
        ws();
        if (p >= end) fail("unexpected end");
        Json v;
        if (*p == '{') {
            p++;
            v.type = Json::Type::Object;
            ws();
            if (eat('}')) return v;
            for (;;) {
                ws();
                std::string key = string();
                if (!eat(':')) fail("expected ':'");
                v.obj.emplace_back(std::move(key), value());
                if (eat(',')) continue;
                if (eat('}')) break;
                fail("expected ',' or '}'");
            }
        } else if (*p == '[') {
            p++;
            v.type = Json::Type::Array;
            ws();
            if (eat(']')) return v;
            for (;;) {
                v.arr.push_back(value());
                if (eat(',')) continue;
                if (eat(']')) break;
                fail("expected ',' or ']'");
            }
        } else if (*p == '"') {
            v.type = Json::Type::String;
            v.str = string();
        } else if (*p == 't' && end - p >= 4 && std::string(p, p + 4) == "true") {
            p += 4;
            v.type = Json::Type::Bool;
            v.boolean = true;
        } else if (*p == 'f' && end - p >= 5 && std::string(p, p + 5) == "false") {
            p += 5;
            v.type = Json::Type::Bool;
            v.boolean = false;
        } else if (*p == 'n' && end - p >= 4 && std::string(p, p + 4) == "null") {
            p += 4;
            v.type = Json::Type::Null;
        } else {
            char* q = nullptr;
            const std::string token(p, std::min<size_t>((size_t)(end - p), 63));
            v.number = std::strtod(token.c_str(), &q);
            if (!q || q == token.c_str()) fail("bad number");
            p += (q - token.c_str());
            v.type = Json::Type::Number;
        }
        return v;
    }
};

inline void escape(std::string& out, const std::string& s) {
    out += '"';
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof buf, "\\u%04x", c);
                    out += buf;
                } else {
                    out += (char)c;
                }
        }
    }
    out += '"';
}

inline void write_value(std::string& out, const Json& v, int indent, int level) {
    const std::string pad((size_t)(indent * level), ' ');
    const std::string pad_in((size_t)(indent * (level + 1)), ' ');
    switch (v.type) {
        case Json::Type::Null: out += "null"; break;
        case Json::Type::Bool: out += v.boolean ? "true" : "false"; break;
        case Json::Type::Number: {
            char buf[64];
            if (v.number == std::floor(v.number) && std::fabs(v.number) < 9e15)
                std::snprintf(buf, sizeof buf, "%lld", (long long)v.number);
            else
                std::snprintf(buf, sizeof buf, "%.10g", v.number);
            out += buf;
            break;
        }
        case Json::Type::String: escape(out, v.str); break;
        case Json::Type::Array:
            if (v.arr.empty()) { out += "[]"; break; }
            out += "[\n";
            for (size_t i = 0; i < v.arr.size(); i++) {
                out += pad_in;
                write_value(out, v.arr[i], indent, level + 1);
                out += i + 1 < v.arr.size() ? ",\n" : "\n";
            }
            out += pad + "]";
            break;
        case Json::Type::Object:
            if (v.obj.empty()) { out += "{}"; break; }
            out += "{\n";
            for (size_t i = 0; i < v.obj.size(); i++) {
                out += pad_in;
                escape(out, v.obj[i].first);
                out += ": ";
                write_value(out, v.obj[i].second, indent, level + 1);
                out += i + 1 < v.obj.size() ? ",\n" : "\n";
            }
            out += pad + "}";
            break;
    }
}

}  // namespace json_detail

inline Json json_parse(const std::string& text) {
    json_detail::Parser p(text);
    Json v = p.value();
    return v;
}

inline std::string json_write(const Json& v, int indent = 2) {
    std::string out;
    json_detail::write_value(out, v, indent, 0);
    out += '\n';
    return out;
}

}  // namespace part
