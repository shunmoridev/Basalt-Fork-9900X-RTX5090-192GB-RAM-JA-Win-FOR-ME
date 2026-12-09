#pragma once

#include <array>
#include <charconv>
#include <cstdint>
#include <string_view>

namespace basalt::program {

// Tracks byte boundaries in a single tool call. Unrecognized or incomplete framing never opens a code span.
class ToolCodeScope {
public:
    bool in_code() const {
        const bool value = state_ == State::XmlValue || (state_ == State::Json && string_ && !key_);
        return value && !escape_ && !unicode_ && !xml_tag_size_ && code_value();
    }

    bool text_controls() const { return state_ != State::Json || !string_; }

    bool consume(char c) {
        const bool was_code = in_code();
        switch (state_) {
        case State::Start:
            if (space(c)) break;
            if (c == '{') {
                state_ = State::Json;
                json_push(JsonKind::Root);
            } else {
                state_ = State::XmlHead;
                xml_head(c);
            }
            break;
        case State::XmlHead: xml_head(c); break;
        case State::XmlValue: {
            const bool code = code_value();
            return xml_value(c) && code;
        }
        case State::Json: return json_byte(c) && was_code;
        case State::Opaque: break;
        }
        return false;
    }

private:
    enum class State : uint8_t { Start, XmlHead, XmlValue, Json, Opaque };
    enum class Field : uint8_t { Other, Path, Body, Patch };
    enum class PatchLine : uint8_t { Start, Header, Plus, Code, Strict };
    enum class PatchFormat : uint8_t { Unknown, Apply, Unified };
    enum class JsonKind : uint8_t { Root, Arguments, Object, Array };
    enum class JsonNext : uint8_t { First, Key, Colon, Value, After };
    struct JsonFrame { JsonKind kind; JsonNext next; };

    bool code_value() const {
        return field_ == Field::Body ? code_path_ : field_ == Field::Patch && patch_line_ == PatchLine::Code;
    }

    static bool space(char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; }
    static char lower(char c) { return c >= 'A' && c <= 'Z' ? (char) (c + 'a' - 'A') : c; }
    static bool iequal(std::string_view value, std::string_view key) {
        if (value.size() != key.size()) return false;
        for (size_t i = 0; i < key.size(); ++i)
            if (lower(value[i]) != lower(key[i])) return false;
        return true;
    }
    static bool code_path(std::string_view path) {
        if (path.empty() || path.find_first_of("\r\n\t") != path.npos || path.find('\0') != path.npos) return false;
        const auto name = path.substr(path.find_last_of("/\\") + 1);
        if (iequal(name, "makefile") || iequal(name, "cmakelists.txt") || iequal(name, "dockerfile")) return true;
        const auto dot = name.find_last_of('.');
        if (dot == name.npos) return false;
        constexpr std::string_view extensions[] = {
            ".py", ".pyi", ".js", ".mjs", ".cjs", ".jsx", ".ts", ".tsx", ".c", ".cc", ".cpp", ".cxx", ".h", ".hh",
            ".hpp", ".cu", ".cuh", ".rs", ".go", ".java", ".kt", ".kts", ".cs", ".rb", ".php", ".swift", ".scala",
            ".sql", ".sh", ".bash", ".zsh", ".ps1", ".bat", ".cmd", ".json", ".jsonc", ".yaml", ".yml", ".toml",
            ".cmake", ".css", ".scss", ".html", ".xml", ".vue", ".svelte", ".lua", ".zig", ".nim", ".r", ".jl", ".dockerfile",
        };
        for (const auto ext : extensions)
            if (iequal(name.substr(dot), ext)) return true;
        return false;
    }
    Field field(std::string_view name) const {
        for (const auto key : {"path", "file_path", "filepath", "filename", "target_file", "file"})
            if (iequal(name, key)) return Field::Path;
        if (iequal(name, "patch") || iequal(name, "diff")) return Field::Patch;
        for (const auto key : {"content", "file_text", "new_string", "new_str", "new_text", "replacement", "replace", "code", "body"})
            if (iequal(name, key)) return patch_tool_ ? Field::Patch : Field::Body;
        return Field::Other;
    }
    void set_name(std::string_view name) { patch_tool_ = iequal(name, "apply_patch") || iequal(name, "patch") || iequal(name, "diff"); }

    std::string_view buffered() const { return {buffer_.data(), size_}; }
    void clear_buffer() { size_ = 0; overflow_ = false; }
    void buffer(char c) {
        if (size_ == buffer_.size()) overflow_ = true;
        else buffer_[size_++] = c;
    }
    void start_value(Field f) {
        field_ = f;
        clear_buffer();
        patch_line_ = PatchLine::Start;
        patch_format_ = PatchFormat::Unknown;
        patch_path_ = false;
        old_lines_ = new_lines_ = 0;
        if (f == Field::Path) code_path_ = false;
    }
    void finish_value(bool xml) {
        if (field_ == Field::Path) {
            auto path = buffered();
            if (xml && path.starts_with('\n')) path.remove_prefix(1);
            if (xml && path.ends_with('\n')) path.remove_suffix(1);
            code_path_ = !overflow_ && code_path(path);
        }
        field_ = Field::Other;
        clear_buffer();
    }
    bool value_byte(char c) {
        if (field_ == Field::Path) buffer(c);
        if (field_ == Field::Patch) return patch_byte(c);
        return field_ == Field::Body && (unsigned char) c < 0x80;
    }

    bool patch_byte(char c) {
        if (c == '\n' || c == '\r') {
            if (patch_line_ != PatchLine::Start) finish_patch_line();
            clear_buffer();
            patch_line_ = PatchLine::Start;
            return false;
        }
        switch (patch_line_) {
        case PatchLine::Start:
            if (c == '+') patch_line_ = PatchLine::Plus;
            else if (c == '*' || c == '@' || c == '-' || c == 'd') patch_line_ = PatchLine::Header;
            else patch_line_ = PatchLine::Strict;
            buffer(c);
            return false;
        case PatchLine::Plus:
            buffer(c);
            if (c != '+')
                patch_line_ = patch_path_ && (patch_format_ == PatchFormat::Apply || new_lines_ > 0)
                              ? PatchLine::Code : PatchLine::Strict;
            else if (size_ == 3) patch_line_ = PatchLine::Header;
            return false;
        case PatchLine::Header: buffer(c); return false;
        case PatchLine::Code: return (unsigned char) c < 0x80;
        case PatchLine::Strict: return false;
        }
        return false;
    }

    static bool read_range(std::string_view& range, char sign, uint32_t& count) {
        if (!range.starts_with(sign)) return false;
        range.remove_prefix(1);
        uint32_t start;
        const auto parse = [&](uint32_t& n) {
            const auto result = std::from_chars(range.data(), range.data() + range.size(), n);
            if (result.ec != std::errc{}) return false;
            range.remove_prefix((size_t) (result.ptr - range.data()));
            return true;
        };
        if (!parse(start)) return false;
        count = 1;
        if (!range.starts_with(',')) return true;
        range.remove_prefix(1);
        return parse(count);
    }
    void finish_patch_line() {
        const auto line = buffered();
        if (old_lines_ || new_lines_) {
            // A hunk line can itself look like a file header. Consume its declared rows before looking for headers.
            const char prefix = line.front();
            if (prefix == '\\') return;
            const bool old_row = prefix == ' ' || prefix == '-', new_row = prefix == ' ' || prefix == '+';
            if ((!old_row && !new_row) || (old_row && !old_lines_) || (new_row && !new_lines_)) {
                patch_path_ = false;
                old_lines_ = new_lines_ = 0;
            } else {
                old_lines_ -= old_row;
                new_lines_ -= new_row;
            }
            return;
        }
        if (patch_line_ != PatchLine::Header) return;
        constexpr std::string_view update = "*** Update File: ", unified = "+++ b/";
        if (line.starts_with(update)) {
            patch_format_ = PatchFormat::Apply;
            patch_path_ = !overflow_ && code_path(line.substr(update.size()));
        } else if (line.starts_with(unified) && patch_format_ != PatchFormat::Apply) {
            const auto path = line.substr(unified.size());
            patch_format_ = PatchFormat::Unified;
            patch_path_ = !overflow_ && code_path(path.substr(0, path.find('\t')));
        } else if (line.starts_with("@@ ") && patch_format_ == PatchFormat::Unified) {
            auto range = line.substr(3);
            uint32_t old_count, new_count;
            if (read_range(range, '-', old_count) && range.starts_with(' ')) {
                range.remove_prefix(1);
                if (read_range(range, '+', new_count) && range.starts_with(" @@")) {
                    old_lines_ = old_count;
                    new_lines_ = new_count;
                    return;
                }
            }
            patch_path_ = false;
        } else if (line.starts_with("***") || line.starts_with("diff ") || line.starts_with("--- ") ||
                   line.starts_with("+++")) {
            patch_format_ = PatchFormat::Unknown;
            patch_path_ = false;
        }
    }

    void xml_head(char c) {
        if (!size_ && space(c)) return;
        buffer(c);
        constexpr std::string_view func = "<function=", param = "<parameter=", end = "</function>";
        const auto head = buffered();
        if (overflow_) { state_ = State::Opaque; return; }
        if (xml_function_ && head == end) { state_ = State::Opaque; return; }
        const auto prefix = xml_function_ ? param : func;
        if (prefix.starts_with(head) || (xml_function_ && end.starts_with(head))) return;
        if (!head.starts_with(prefix)) { state_ = State::Opaque; return; }
        if (c != '>') return;
        const auto name = head.substr(prefix.size(), head.size() - prefix.size() - 1);
        if (name.empty() || name.find_first_of(" \t\r\n<>") != name.npos) { state_ = State::Opaque; return; }
        if (xml_function_) {
            const auto f = field(name);
            start_value(f);
            state_ = State::XmlValue;
        } else {
            xml_function_ = true;
            set_name(name);
            clear_buffer();
        }
    }
    bool xml_value(char c) {
        constexpr std::string_view close = "</parameter>";
        constexpr std::string_view tags[] = {
            close, "</function>", "</tool_call>", "<parameter=", "<function=", "<tool_call>", "<think>", "</think>",
        };
        if (xml_tag_size_ || c == '<') {
            const auto prior = xml_tag_size_;
            xml_tag_[xml_tag_size_++] = c;
            const std::string_view scanned(xml_tag_.data(), xml_tag_size_);
            for (const auto tag : tags) {
                if (tag == scanned) {
                    xml_tag_size_ = 0;
                    if (tag == close) { finish_value(true); state_ = State::XmlHead; }
                    else state_ = State::Opaque;
                    return false;
                }
                if (tag.starts_with(scanned)) return true;  // token is eligible only if the prefix resolves inside it
            }
            for (size_t i = 0; i < prior; ++i) value_byte(xml_tag_[i]);
            xml_tag_size_ = c == '<' ? 1 : 0;
            if (xml_tag_size_) { xml_tag_[0] = c; return true; }
        }
        return value_byte(c);
    }

    void json_push(JsonKind kind) {
        if (depth_ == json_.size()) state_ = State::Opaque;
        else json_[depth_++] = {kind, JsonNext::First};
    }
    bool json_byte(char c) {
        if (string_) return json_string(c);
        if (!depth_) return false;
        auto& frame = json_[depth_ - 1];
        if (scalar_) {
            if (!space(c) && c != ',' && c != '}' && c != ']') return false;
            scalar_ = false;
        }
        if (space(c)) return false;
        const bool array = frame.kind == JsonKind::Array;
        if ((frame.next == JsonNext::First || frame.next == JsonNext::After) && c == (array ? ']' : '}')) {
            --depth_;
            return false;
        }
        if (!array && (frame.next == JsonNext::First || frame.next == JsonNext::Key) && c == '"') {
            clear_buffer();
            key_ = string_ = true;
            return false;
        }
        if (frame.next == JsonNext::Colon && c == ':') { frame.next = JsonNext::Value; return false; }
        if (frame.next == JsonNext::After && c == ',') { frame.next = array ? JsonNext::Value : JsonNext::Key; return false; }
        if (frame.next != JsonNext::Value && !(array && frame.next == JsonNext::First)) {
            state_ = State::Opaque;
            return false;
        }
        frame.next = JsonNext::After;
        const bool args = frame.kind == JsonKind::Root && !overflow_ && buffered() == "arguments";
        json_name_ = frame.kind == JsonKind::Root && !overflow_ && buffered() == "name";
        const auto f = frame.kind == JsonKind::Arguments && json_named_ && !overflow_ ? field(buffered()) : Field::Other;
        start_value(f);
        if (args) code_path_ = false;
        if (c == '"') string_ = true;
        else if (c == '{') json_push(args ? JsonKind::Arguments : JsonKind::Object);
        else if (c == '[') json_push(JsonKind::Array);
        else if (std::string_view("-0123456789tfn").find(c) != std::string_view::npos) scalar_ = true;
        else state_ = State::Opaque;
        return false;
    }
    void json_data(char c) {
        if (key_ || json_name_) buffer(c);
        else value_byte(c);
    }
    bool json_string(char c) {
        if (unicode_) {
            const auto digit = std::string_view("0123456789abcdef").find(lower(c));
            if (digit == std::string_view::npos) { state_ = State::Opaque; return false; }
            unicode_value_ = (uint16_t) (unicode_value_ * 16 + digit);
            if (--unicode_ == 0) json_data(unicode_value_ < 0x80 ? (char) unicode_value_ : '\xFF');
            return false;
        }
        if (escape_) {
            escape_ = false;
            constexpr std::string_view escapes = "\"\\/bfnrt", decoded = "\"\\/\b\f\n\r\t";
            const auto i = escapes.find(c);
            if (i != escapes.npos) json_data(decoded[i]);
            else if (c == 'u') { unicode_ = 4; unicode_value_ = 0; }
            else state_ = State::Opaque;
            return false;
        }
        if (c == '\\') { escape_ = true; return false; }
        if (c == '"') {
            string_ = false;
            if (key_) json_[depth_ - 1].next = JsonNext::Colon;
            else {
                if (json_name_) {
                    json_named_ = !overflow_ && size_ > 0;
                    set_name(buffered());
                }
                finish_value(false);
            }
            key_ = false;
            return false;
        }
        if ((unsigned char) c < 0x20) { state_ = State::Opaque; return false; }
        if (key_ || json_name_) { buffer(c); return false; }
        return value_byte(c);
    }

    std::array<char, 256> buffer_{};
    std::array<char, 13> xml_tag_{};
    std::array<JsonFrame, 16> json_{};
    size_t size_ = 0;
    uint8_t xml_tag_size_ = 0, depth_ = 0, unicode_ = 0;
    uint16_t unicode_value_ = 0;
    State state_ = State::Start;
    Field field_ = Field::Other;
    PatchLine patch_line_ = PatchLine::Start;
    PatchFormat patch_format_ = PatchFormat::Unknown;
    uint32_t old_lines_ = 0, new_lines_ = 0;
    bool xml_function_ = false, patch_tool_ = false, code_path_ = false, overflow_ = false;
    bool patch_path_ = false;
    bool string_ = false, key_ = false, json_name_ = false, json_named_ = false, escape_ = false, scalar_ = false;
};

}  // namespace basalt::program
