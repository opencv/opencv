// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "unicode.hpp"
#include "unicode-data.hpp"

#include <opencv2/core.hpp>

#include <algorithm>
#include <cassert>
#include <codecvt>
#include <cstddef>
#include <cstdint>
#include <locale>
#include <iterator>
#include <map>
#include <regex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace cv { namespace dnn {

// Non-throwing decode shared by the strict and lenient entry points.
static bool unicode_cpt_from_utf8_try(const std::string & utf8, size_t & offset, uint32_t & cpt) {
    if (offset >= utf8.size()) {
        return false;
    }
    if (!(utf8[offset + 0] & 0x80)) {
        cpt = (uint32_t) (uint8_t) utf8[offset + 0];
        offset += 1;
        return true;
    }
    if (!(utf8[offset + 0] & 0x40)) {           // stray continuation byte
        return false;
    }
    if (!(utf8[offset + 0] & 0x20)) {
        if (offset + 1 >= utf8.size() || ! ((utf8[offset + 1] & 0xc0) == 0x80)) {
            return false;
        }
        uint32_t result = ((utf8[offset + 0] & 0x1f) << 6) | (utf8[offset + 1] & 0x3f);
        if (result < 0x80) {                    // overlong
            return false;
        }
        offset += 2;
        cpt = result;
        return true;
    }
    if (!(utf8[offset + 0] & 0x10)) {
        if (offset + 2 >= utf8.size() || ! ((utf8[offset + 1] & 0xc0) == 0x80) ||
            ! ((utf8[offset + 2] & 0xc0) == 0x80)) {
            return false;
        }
        uint32_t result = ((utf8[offset + 0] & 0x0f) << 12) |
                          ((utf8[offset + 1] & 0x3f) << 6) | (utf8[offset + 2] & 0x3f);
        if (result < 0x800) {                   // overlong
            return false;
        }
        if (result >= 0xd800 && result <= 0xdfff) {  // utf8-encoded surrogate half
            return false;
        }
        offset += 3;
        cpt = result;
        return true;
    }
    if (!(utf8[offset + 0] & 0x08)) {
        if (offset + 3 >= utf8.size() || ! ((utf8[offset + 1] & 0xc0) == 0x80) ||
            ! ((utf8[offset + 2] & 0xc0) == 0x80) || !((utf8[offset + 3] & 0xc0) == 0x80)) {
            return false;
        }
        uint32_t result = ((utf8[offset + 0] & 0x07) << 18) | ((utf8[offset + 1] & 0x3f) << 12) |
                          ((utf8[offset + 2] & 0x3f) << 6) | (utf8[offset + 3] & 0x3f);
        if (result < 0x10000) {                 // overlong
            return false;
        }
        if (result > 0x10ffff) {                // past the last valid codepoint
            return false;
        }
        offset += 4;
        cpt = result;
        return true;
    }
    return false;
}

uint32_t unicode_cpt_from_utf8(const std::string & utf8, size_t & offset) {
    CV_CheckLT(offset, utf8.size(), "unicode_cpt_from_utf8: offset out of range");
    uint32_t cpt = 0;
    if (!unicode_cpt_from_utf8_try(utf8, offset, cpt))
        CV_Error(cv::Error::StsBadArg, "invalid utf8 sequence");
    return cpt;
}

static std::vector<unicode_cpt_flags> unicode_cpt_flags_array() {
    std::vector<unicode_cpt_flags> cpt_flags(MAX_CODEPOINTS, unicode_cpt_flags::UNDEFINED);

    CV_Assert(unicode_ranges_flags.begin()[0].first == 0);
    CV_Assert(unicode_ranges_flags.begin()[unicode_ranges_flags.size()-1].first == MAX_CODEPOINTS);
    for (size_t i = 1; i < unicode_ranges_flags.size(); ++i) {
        const auto range_ini = unicode_ranges_flags.begin()[i-1];  // codepoint_ini, flags
        const auto range_end = unicode_ranges_flags.begin()[i];    // codepoint_end, flags
        for (uint32_t cpt = range_ini.first; cpt < range_end.first; ++cpt) {
            cpt_flags[cpt] = range_ini.second;
        }
    }

    for (auto cpt : unicode_set_whitespace) {
        cpt_flags[cpt].is_whitespace = true;
    }

    for (auto p : unicode_map_lowercase) {
        cpt_flags[p.second].is_lowercase = true;
    }

    for (auto p : unicode_map_uppercase) {
        cpt_flags[p.second].is_uppercase = true;
    }

    for (auto &range : unicode_ranges_nfd) {  // start, last, nfd
        cpt_flags[range.nfd].is_nfd = true;
    }

    return cpt_flags;
}

static std::unordered_map<uint8_t, std::string> unicode_byte_to_utf8_map() {
    std::unordered_map<uint8_t, std::string> map;
    for (int ch = 0x21; ch <= 0x7E; ++ch) {  // u'!' to u'~'
        assert(0 <= ch && ch < 256);
        map[ch] = unicode_cpt_to_utf8(ch);
    }
    for (int ch = 0xA1; ch <= 0xAC; ++ch) {  // u'¡' to u'¬'
        assert(0 <= ch && ch < 256);
        map[ch] = unicode_cpt_to_utf8(ch);
    }
    for (int ch = 0xAE; ch <= 0xFF; ++ch) {  // u'®' to u'ÿ'
        assert(0 <= ch && ch < 256);
        map[ch] = unicode_cpt_to_utf8(ch);
    }
    auto n = 0;
    for (int ch = 0; ch < 256; ++ch) {
        if (map.find(ch) == map.end()) {
            map[ch] = unicode_cpt_to_utf8(256 + n);
            ++n;
        }
    }
    return map;
}

static std::unordered_map<std::string, uint8_t> unicode_utf8_to_byte_map() {
    std::unordered_map<std::string, uint8_t> map;
    for (int ch = 0x21; ch <= 0x7E; ++ch) {  // u'!' to u'~'
        assert(0 <= ch && ch < 256);
        map[unicode_cpt_to_utf8(ch)] = ch;
    }
    for (int ch = 0xA1; ch <= 0xAC; ++ch) {  // u'¡' to u'¬'
        assert(0 <= ch && ch < 256);
        map[unicode_cpt_to_utf8(ch)] = ch;
    }
    for (int ch = 0xAE; ch <= 0xFF; ++ch) {  // u'®' to u'ÿ'
        assert(0 <= ch && ch < 256);
        map[unicode_cpt_to_utf8(ch)] = ch;
    }
    auto n = 0;
    for (int ch = 0; ch < 256; ++ch) {
        if (map.find(unicode_cpt_to_utf8(ch)) == map.end()) {
            map[unicode_cpt_to_utf8(256 + n)] = ch;
            ++n;
        }
    }
    return map;
}

static inline std::wstring unicode_wstring_from_utf8(const std::string & s) {
#if defined(__clang__)
    // disable C++17 deprecation warning for std::codecvt_utf8
#    pragma clang diagnostic push
#    pragma clang diagnostic ignored "-Wdeprecated-declarations"
#elif defined(__GNUC__)
#    pragma GCC diagnostic push
#    pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif

    std::wstring_convert<std::codecvt_utf8<wchar_t>> conv;

#if defined(__clang__)
#    pragma clang diagnostic pop
#elif defined(__GNUC__)
#    pragma GCC diagnostic pop
#endif

    return conv.from_bytes(s);
}

static std::vector<std::string> unicode_byte_encoding_process(const std::vector<std::string> & bpe_words) {
    std::vector<std::string> bpe_encoded_words;
    for (const auto & word : bpe_words) {
        std::string text_utf;
        auto utf_word =  unicode_cpts_from_utf8(word);
        for (size_t i = 0; i < utf_word.size(); ++i) {
            text_utf += unicode_cpt_to_utf8(utf_word[i]);
        }

        std::string encoded_token;
        for (char & c : text_utf) {
            encoded_token += unicode_byte_to_utf8(c);
        }
        bpe_encoded_words.emplace_back(encoded_token);
    }
    return bpe_encoded_words;
}

// GPT2 system regex:  's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
static std::vector<size_t> unicode_regex_split_custom_gpt2(const std::string & text, const std::vector<size_t> & offsets) {
    std::vector<size_t> bpe_offsets; // store the offset of each word
    bpe_offsets.reserve(offsets.size()); // Reserve memory for the approximate size

    const auto cpts = unicode_cpts_from_utf8(text);

    size_t start = 0;
    for (auto offset : offsets) {
        const size_t offset_ini = start;
        const size_t offset_end = start + offset;
        assert(offset_end <= cpts.size());
        start = offset_end;

        static const uint32_t OUT_OF_RANGE = 0xFFFFFFFF;
        auto _get_cpt = [&] (const size_t pos) -> uint32_t {
            return (offset_ini <= pos && pos < offset_end) ? cpts[pos] : OUT_OF_RANGE;
        };

        auto _get_flags = [&] (const size_t pos) -> unicode_cpt_flags {
            return (offset_ini <= pos && pos < offset_end) ? unicode_cpt_flags_from_cpt(cpts[pos]) : unicode_cpt_flags{};
        };

        size_t _prev_end = offset_ini;
        auto _add_token = [&] (const size_t end) -> size_t {
            assert(_prev_end <= end && end <= offset_end);
            size_t len = end - _prev_end;
            if (len > 0) {
                bpe_offsets.push_back(len);
            }
            _prev_end = end;
            //if (len > 0) {
            //    std::string s = "";
            //    for(size_t p = end-len; p < end; p++)
            //        s += unicode_cpt_to_utf8(cpts[p]);
            //    printf(">>> '%s'\n", s.c_str());
            //}
            return len;
        };

        for (size_t pos = offset_ini; pos < offset_end; /*pos++*/ ) {
            const uint32_t cpt = _get_cpt(pos);
            const auto flags = _get_flags(pos);

            // regex: 's|'t|'re|'ve|'m|'ll|'d
            if (cpt == '\'' && pos+1 < offset_end) {
                uint32_t cpt_next = _get_cpt(pos+1);
                if (cpt_next == 's' || cpt_next == 't' || cpt_next == 'm' || cpt_next == 'd') {
                    pos += _add_token(pos+2);
                    continue;
                }
                if (pos+2 < offset_end) {
                    uint32_t cpt_next_next = _get_cpt(pos+2);
                    if ((cpt_next == 'r' && cpt_next_next == 'e') ||
                        (cpt_next == 'v' && cpt_next_next == 'e') ||
                        (cpt_next == 'l' && cpt_next_next == 'l')) {
                        pos += _add_token(pos+3);
                        continue;
                    }
                }
            }

            auto flags2 = (cpt == ' ' ? _get_flags(pos+1) : flags);
            // regex: <space>?\p{L}+
            if (flags2.is_letter) {
                pos += (cpt == ' ');
                while (flags2.is_letter) {
                    flags2 = _get_flags(++pos);
                }
                _add_token(pos);
                continue;
            }
            // regex: <space>?\p{N}+
            if (flags2.is_number) {
                pos += (cpt == ' ');
                while (flags2.is_number) {
                    flags2 = _get_flags(++pos);
                }
                _add_token(pos);
                continue;
            }
            // regex: <space>?[^\s\p{L}\p{N}]+
            if (!(flags2.is_whitespace | flags2.is_letter | flags2.is_number) && flags2.as_uint()) {
                pos += (cpt == ' ');
                while (!(flags2.is_whitespace | flags2.is_letter | flags2.is_number) && flags2.as_uint()) {
                    flags2 = _get_flags(++pos);
                }
                _add_token(pos);
                continue;
            }

            size_t num_whitespaces = 0;
            while (_get_flags(pos+num_whitespaces).is_whitespace) {
                num_whitespaces++;
            }

            // regex: \s+(?!\S)
            if (num_whitespaces > 1 && _get_cpt(pos+num_whitespaces) != OUT_OF_RANGE) {
                pos += num_whitespaces - 1;
                _add_token(pos);
                continue;
            }

            // regex: \s+
            if (num_whitespaces > 0) {
                pos += num_whitespaces;
                _add_token(pos);
                continue;
            }

            // no matches
            _add_token(++pos);
        }
    }

    return bpe_offsets;
}

// LLAMA3 system regex: "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
static std::vector<size_t> unicode_regex_split_custom_llama3(const std::string & text, const std::vector<size_t> & offsets) {
    std::vector<size_t> bpe_offsets; // store the offset of each word
    bpe_offsets.reserve(offsets.size()); // Reserve memory for the approximate size

    const auto cpts = unicode_cpts_from_utf8(text);

    size_t start = 0;
    for (auto offset : offsets) {
        const size_t offset_ini = start;
        const size_t offset_end = start + offset;
        assert(offset_end <= cpts.size());
        start = offset_end;

        static const uint32_t OUT_OF_RANGE = 0xFFFFFFFF;
        auto _get_cpt = [&] (const size_t pos) -> uint32_t {
            return (offset_ini <= pos && pos < offset_end) ? cpts[pos] : OUT_OF_RANGE;
        };

        auto _get_flags = [&] (const size_t pos) -> unicode_cpt_flags {
            return (offset_ini <= pos && pos < offset_end) ? unicode_cpt_flags_from_cpt(cpts[pos]) : unicode_cpt_flags{};
        };

        size_t _prev_end = offset_ini;
        auto _add_token = [&] (const size_t end) -> size_t {
            assert(_prev_end <= end && end <= offset_end);
            size_t len = end - _prev_end;
            if (len > 0) {
                bpe_offsets.push_back(len);
            }
            _prev_end = end;
            //if (len > 0) {
            //    std::string s = "";
            //    for(size_t p = end-len; p < end; p++)
            //        s += unicode_cpt_to_utf8(cpts[p]);
            //    printf(">>> '%s'\n", s.c_str());
            //}
            return len;
        };

        for (size_t pos = offset_ini; pos < offset_end; /*pos++*/ ) {
            const uint32_t cpt = _get_cpt(pos);
            const auto flags = _get_flags(pos);

            // regex: (?i:'s|'t|'re|'ve|'m|'ll|'d) // case insensitive
            if (cpt == '\'' && pos+1 < offset_end) {
                uint32_t cpt_next = unicode_tolower(_get_cpt(pos+1));
                if (cpt_next == 's' || cpt_next == 't' || cpt_next == 'm' || cpt_next == 'd') {
                    pos += _add_token(pos+2);
                    continue;
                }
                if (pos+2 < offset_end) {
                    uint32_t cpt_next_next = unicode_tolower(_get_cpt(pos+2));
                    if ((cpt_next == 'r' && cpt_next_next == 'e') ||
                        (cpt_next == 'v' && cpt_next_next == 'e') ||
                        (cpt_next == 'l' && cpt_next_next == 'l')) {
                        pos += _add_token(pos+3);
                        continue;
                    }
                }
            }

            // regex: [^\r\n\p{L}\p{N}]?\p{L}+
            if (!(cpt == '\r' || cpt == '\n' || flags.is_number)) {
                if (flags.is_letter || _get_flags(pos+1).is_letter) {  // one or more letters
                    pos++;
                    while (_get_flags(pos).is_letter) {
                        pos++;
                    }
                    _add_token(pos);
                    continue;
                }
            }

            // regex: \p{N}{1,3}
            if (flags.is_number) {
                size_t ini = pos;
                while (_get_flags(pos).is_number) {
                    if (++pos - ini >= 3 ) {
                        _add_token(pos);
                        ini = pos;
                    }
                }
                _add_token(pos);
                continue;
            }

            // regex: <space>?[^\s\p{L}\p{N}]+[\r\n]*
            auto flags2 = (cpt == ' ' ? _get_flags(pos+1) : flags);
            if (!(flags2.is_whitespace | flags2.is_letter | flags2.is_number) && flags.as_uint()) {
                pos += (cpt == ' ');
                while (!(flags2.is_whitespace | flags2.is_letter | flags2.is_number) && flags2.as_uint()) {
                    flags2 = _get_flags(++pos);
                }
                uint32_t cpt2 = _get_cpt(pos);
                while (cpt2 == '\r' || cpt2 == '\n') {
                    cpt2 = _get_cpt(++pos);
                }
                _add_token(pos);
                continue;
            }

            size_t num_whitespaces = 0;
            size_t last_end_r_or_n = 0;
            while (_get_flags(pos+num_whitespaces).is_whitespace) {
                uint32_t cpt2 = _get_cpt(pos+num_whitespaces);
                if (cpt2 == '\r' || cpt2 == '\n') {
                    last_end_r_or_n = pos + num_whitespaces + 1;
                }
                num_whitespaces++;
            }

            // regex: \s*[\r\n]+
            if (last_end_r_or_n > 0) {
                pos = last_end_r_or_n;
                _add_token(pos);
                continue;
            }

            // regex: \s+(?!\S)
            if (num_whitespaces > 1 && _get_cpt(pos+num_whitespaces) != OUT_OF_RANGE) {
                pos += num_whitespaces - 1;
                _add_token(pos);
                continue;
            }

            // regex: \s+
            if (num_whitespaces > 0) {
                pos += num_whitespaces;
                _add_token(pos);
                continue;
            }

            // no matches
            _add_token(++pos);
        }
    }

    return bpe_offsets;
}

// use std::wregex to split the text
static std::vector<size_t> unicode_regex_split_stl(const std::wstring & wtext, const std::wstring & regex_expr, const std::vector<size_t> & offsets) {
    std::wregex expr(regex_expr);
    std::vector<size_t> bpe_offsets; // store the offset of each word
    bpe_offsets.reserve(offsets.size()); // Reserve memory for the approximate size
    size_t start = 0;
    for (auto offset : offsets) {
        std::wcregex_iterator it(wtext.data() + start, wtext.data() + start + offset, expr);
        std::wcregex_iterator end;

        int64_t start_idx = 0;
        while (it != end) {
            std::wcmatch& match = const_cast<std::wcmatch&>(*it);
            if (match.position() > start_idx) {
                bpe_offsets.emplace_back(match.position() - start_idx);
            }
            bpe_offsets.emplace_back(match.length());
            start_idx = match.position() + match.length();
            ++it;
        }

        if (start_idx < (int64_t) offset) {
            bpe_offsets.emplace_back(offset - start_idx);
        }
        start += offset;
    }

    return bpe_offsets;
}

// use std::regex to split the text
static std::vector<size_t> unicode_regex_split_stl(const std::string & text, const std::string & regex_expr, const std::vector<size_t> & offsets) {
    std::regex expr(regex_expr);
    std::vector<size_t> bpe_offsets; // store the offset of each word
    bpe_offsets.reserve(offsets.size()); // Reserve memory for the approximate size
    size_t start = 0;
    for (auto offset : offsets) {
        std::cregex_iterator it(text.data() + start, text.data() + start + offset, expr);
        std::cregex_iterator end;

        int64_t start_idx = 0;
        while (it != end) {
            std::cmatch& match = const_cast<std::cmatch&>(*it);
            if (match.position() > start_idx) {
                bpe_offsets.emplace_back(match.position() - start_idx);
            }
            bpe_offsets.emplace_back(match.length());
            start_idx = match.position() + match.length();
            ++it;
        }

        if (start_idx < (int64_t) offset) {
            bpe_offsets.emplace_back(offset - start_idx);
        }
        start += offset;
    }

    return bpe_offsets;
}

static std::vector<size_t> unicode_regex_split_custom(const std::string & text, const std::string & regex_expr, const std::vector<size_t> & offsets) {
    std::vector<size_t> bpe_offsets;

    if (regex_expr == "'s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)") {
        bpe_offsets = unicode_regex_split_custom_gpt2(text, offsets);
    } else if (
            regex_expr == "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+" ||
            regex_expr == "(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+") {

        bpe_offsets = unicode_regex_split_custom_llama3(text, offsets);
    }

    return bpe_offsets;
}

//
// interface
//

std::string unicode_cpt_to_utf8(uint32_t cpt) {
    std::string result;

    if (/* 0x00 <= cpt && */ cpt <= 0x7f) {
        result.push_back(cpt);
        return result;
    }
    if (0x80 <= cpt && cpt <= 0x7ff) {
        result.push_back(0xc0 | ((cpt >> 6) & 0x1f));
        result.push_back(0x80 | (cpt & 0x3f));
        return result;
    }
    if (0x800 <= cpt && cpt <= 0xffff) {
        result.push_back(0xe0 | ((cpt >> 12) & 0x0f));
        result.push_back(0x80 | ((cpt >> 6) & 0x3f));
        result.push_back(0x80 | (cpt & 0x3f));
        return result;
    }
    if (0x10000 <= cpt && cpt <= 0x10ffff) {
        result.push_back(0xf0 | ((cpt >> 18) & 0x07));
        result.push_back(0x80 | ((cpt >> 12) & 0x3f));
        result.push_back(0x80 | ((cpt >> 6) & 0x3f));
        result.push_back(0x80 | (cpt & 0x3f));
        return result;
    }

    CV_Error(cv::Error::StsBadArg, "invalid codepoint");
}

// Recovers with U+FFFD instead of throwing: cv::error() dumps and can terminate.
uint32_t unicode_cpt_from_utf8_lenient(const std::string & utf8, size_t & offset) {
    const size_t start = offset;
    uint32_t cpt = 0;
    if (unicode_cpt_from_utf8_try(utf8, offset, cpt))
        return cpt;
    offset = start + 1;
    return 0xFFFD; // replacement character
}

std::vector<uint32_t> unicode_cpts_from_utf8(const std::string & utf8) {
    std::vector<uint32_t> result;
    result.reserve(utf8.size());
    size_t offset = 0;
    while (offset < utf8.size())
        result.push_back(unicode_cpt_from_utf8_lenient(utf8, offset));
    return result;
}

unicode_cpt_flags unicode_cpt_flags_from_cpt(const uint32_t cpt) {
    static const unicode_cpt_flags undef(unicode_cpt_flags::UNDEFINED);
    static const auto cpt_flags = unicode_cpt_flags_array();
    return cpt < cpt_flags.size() ? cpt_flags[cpt] : undef;
}

std::string unicode_byte_to_utf8(uint8_t byte) {
    static std::unordered_map<uint8_t, std::string> map = unicode_byte_to_utf8_map();
    return map.at(byte);
}

uint8_t unicode_utf8_to_byte(const std::string & utf8) {
    static std::unordered_map<std::string, uint8_t> map = unicode_utf8_to_byte_map();
    return map.at(utf8);
}

static bool nfd_range_first_greater(uint32_t value, const range_nfd & range) {
    return value < range.first;
}

uint32_t unicode_tolower(uint32_t cpt) {
    // binary search
    auto it = std::lower_bound(unicode_map_lowercase.begin(), unicode_map_lowercase.end(), cpt,
        [](const std::pair<uint32_t, uint32_t> & pair, uint32_t value) {
            return pair.first < value;
        });
    if (it != unicode_map_lowercase.end() && it->first == cpt) {
        return it->second;
    }
    return cpt;  // Return the original code point if no lowercase mapping is found
}

struct stripped_decomposition {
    uint32_t cpt;
    uint32_t parts[3];  // zero-padded
};

// unicode_ranges_nfd holds only the first decomposition codepoint. These are the canonical
// decompositions that keep another codepoint after their nonspacing marks (Mn) are dropped.
static const stripped_decomposition * find_stripped_decomposition(uint32_t cpt) {
    static const stripped_decomposition table[] = {  // sorted by cpt
        // Bengali
        {0x0009CB, {0x0009C7, 0x0009BE, 0x000000}}, {0x0009CC, {0x0009C7, 0x0009D7, 0x000000}},
        // Oriya
        {0x000B4B, {0x000B47, 0x000B3E, 0x000000}}, {0x000B4C, {0x000B47, 0x000B57, 0x000000}},
        // Tamil
        {0x000B94, {0x000B92, 0x000BD7, 0x000000}}, {0x000BCA, {0x000BC6, 0x000BBE, 0x000000}},
        {0x000BCB, {0x000BC7, 0x000BBE, 0x000000}}, {0x000BCC, {0x000BC6, 0x000BD7, 0x000000}},
        // Kannada
        {0x000CC0, {0x000CD5, 0x000000, 0x000000}}, {0x000CC7, {0x000CD5, 0x000000, 0x000000}},
        {0x000CC8, {0x000CD6, 0x000000, 0x000000}}, {0x000CCA, {0x000CC2, 0x000000, 0x000000}},
        {0x000CCB, {0x000CC2, 0x000CD5, 0x000000}},
        // Malayalam
        {0x000D4A, {0x000D46, 0x000D3E, 0x000000}}, {0x000D4B, {0x000D47, 0x000D3E, 0x000000}},
        {0x000D4C, {0x000D46, 0x000D57, 0x000000}},
        // Sinhala
        {0x000DDC, {0x000DD9, 0x000DCF, 0x000000}}, {0x000DDD, {0x000DD9, 0x000DCF, 0x000000}},
        {0x000DDE, {0x000DD9, 0x000DDF, 0x000000}},
        // Balinese
        {0x001B06, {0x001B05, 0x001B35, 0x000000}}, {0x001B08, {0x001B07, 0x001B35, 0x000000}},
        {0x001B0A, {0x001B09, 0x001B35, 0x000000}}, {0x001B0C, {0x001B0B, 0x001B35, 0x000000}},
        {0x001B0E, {0x001B0D, 0x001B35, 0x000000}}, {0x001B12, {0x001B11, 0x001B35, 0x000000}},
        {0x001B3B, {0x001B35, 0x000000, 0x000000}}, {0x001B3D, {0x001B35, 0x000000, 0x000000}},
        {0x001B40, {0x001B3E, 0x001B35, 0x000000}}, {0x001B41, {0x001B3F, 0x001B35, 0x000000}},
        {0x001B43, {0x001B35, 0x000000, 0x000000}},
        // Grantha
        {0x01134B, {0x011347, 0x01133E, 0x000000}}, {0x01134C, {0x011347, 0x011357, 0x000000}},
        // Tirhuta
        {0x0114BC, {0x0114B9, 0x0114B0, 0x000000}}, {0x0114BE, {0x0114B9, 0x0114BD, 0x000000}},
        // Siddham
        {0x0115BA, {0x0115B8, 0x0115AF, 0x000000}}, {0x0115BB, {0x0115B9, 0x0115AF, 0x000000}},
        // Dives Akuru
        {0x011938, {0x011935, 0x011930, 0x000000}},
        // Musical symbols
        {0x01D15E, {0x01D157, 0x01D165, 0x000000}}, {0x01D15F, {0x01D158, 0x01D165, 0x000000}},
        {0x01D160, {0x01D158, 0x01D165, 0x01D16E}}, {0x01D161, {0x01D158, 0x01D165, 0x01D16F}},
        {0x01D162, {0x01D158, 0x01D165, 0x01D170}}, {0x01D163, {0x01D158, 0x01D165, 0x01D171}},
        {0x01D164, {0x01D158, 0x01D165, 0x01D172}}, {0x01D1BB, {0x01D1B9, 0x01D165, 0x000000}},
        {0x01D1BC, {0x01D1BA, 0x01D165, 0x000000}}, {0x01D1BD, {0x01D1B9, 0x01D165, 0x01D16E}},
        {0x01D1BE, {0x01D1BA, 0x01D165, 0x01D16E}}, {0x01D1BF, {0x01D1B9, 0x01D165, 0x01D16F}},
        {0x01D1C0, {0x01D1BA, 0x01D165, 0x01D16F}},
    };
    auto it = std::lower_bound(std::begin(table), std::end(table), cpt,
        [](const stripped_decomposition & entry, uint32_t value) { return entry.cpt < value; });
    return it != std::end(table) && it->cpt == cpt ? it : nullptr;
}

bool unicode_cpt_is_spacing_mark(uint32_t cpt) {
    auto it = std::upper_bound(unicode_ranges_spacing_mark.begin(),
        unicode_ranges_spacing_mark.end(), cpt,
        [](uint32_t value, const std::pair<uint32_t, uint32_t> & range) {
            return value < range.first;
        });
    if (it == unicode_ranges_spacing_mark.begin()) {
        return false;
    }
    --it;
    return cpt >= it->first && cpt <= it->second;
}

size_t unicode_strip_accents(uint32_t cpt, uint32_t out[3]) {
    if (unicode_cpt_flags_from_cpt(cpt).is_accent_mark && !unicode_cpt_is_spacing_mark(cpt)) {
        return 0;
    }
    if (cpt >= 0xAC00 && cpt <= 0xD7A3) {  // Hangul syllables decompose arithmetically
        const uint32_t index = cpt - 0xAC00;
        const uint32_t tail = index % 28;
        out[0] = 0x1100 + index / (21 * 28);
        out[1] = 0x1161 + index / 28 % 21;
        out[2] = 0x11A7 + tail;
        return tail ? 3 : 2;
    }
    if (const stripped_decomposition * entry = find_stripped_decomposition(cpt)) {
        size_t count = 0;
        while (count < 3 && entry->parts[count]) {
            out[count] = entry->parts[count];
            ++count;
        }
        return count;
    }
    out[0] = cpt;
    // unicode_ranges_nfd is sorted and non-overlapping by 'first'; binary search
    // for the range whose [first, last] interval contains cpt.
    auto it = std::upper_bound(unicode_ranges_nfd.begin(), unicode_ranges_nfd.end(), cpt,
        nfd_range_first_greater);
    if (it != unicode_ranges_nfd.begin()) {
        --it;
        if (cpt >= it->first && cpt <= it->last) {
            out[0] = it->nfd;
        }
    }
    return 1;
}

// unicode categories used by unicode_regex_split() to build a "collapsed" single-byte
// representation of the text (see collapse_codepoint() below) and of the regex patterns.
static const std::map<std::string, int> & k_ucat_enum() {
    static const std::map<std::string, int> m = {
    { "\\p{N}", unicode_cpt_flags::NUMBER },
    { "\\p{L}", unicode_cpt_flags::LETTER },
    { "\\p{P}", unicode_cpt_flags::PUNCTUATION },
    { "\\p{M}", unicode_cpt_flags::ACCENT_MARK },
    { "\\p{S}", unicode_cpt_flags::SYMBOL },
};
    return m;
}

static const std::map<int, int> & k_ucat_cpt() {
    static const std::map<int, int> m = {
    { unicode_cpt_flags::NUMBER,      0xD1 },
    { unicode_cpt_flags::LETTER,      0xD2 },
    { unicode_cpt_flags::PUNCTUATION, 0xD3 },
    { unicode_cpt_flags::ACCENT_MARK, 0xD4 },
    { unicode_cpt_flags::SYMBOL,      0xD5 },
};
    return m;
}

static const std::map<int, std::string> & k_ucat_map() {
    static const std::map<int, std::string> m = {
    { unicode_cpt_flags::NUMBER,      "\x30-\x39" }, // 0-9
    { unicode_cpt_flags::LETTER,      "\x41-\x5A\x61-\x7A" }, // A-Za-z
    { unicode_cpt_flags::PUNCTUATION, "\x21-\x23\x25-\x2A\x2C-\x2F\x3A-\x3B\x3F-\x40\\\x5B-\\\x5D\x5F\\\x7B\\\x7D" }, // !-#%-*,-/:-;?-@\[-\]_\{\}
    { unicode_cpt_flags::ACCENT_MARK, "" }, // no sub-128 codepoints
    { unicode_cpt_flags::SYMBOL,      "\\\x24\\\x2B\x3C-\x3E\x5E\x60\\\x7C" }, // $+<=>^`|
};
    return m;
}

// Collapse a single codepoint into the one-byte representation used by the "collapsed" text.
static char collapse_codepoint(uint32_t cpt) {
    // keep single-byte codepoints as is
    if (cpt < 128) {
        return (char) cpt;
    }

    const auto flags = unicode_cpt_flags_from_cpt(cpt);

    if (flags.is_whitespace) {
        // std::regex \s doesn't match 0x85; use vertical tab instead.
        return (char) 0x0B;
    } else if (k_ucat_cpt().find(flags.category_flag()) != k_ucat_cpt().end()) {
        return (char) k_ucat_cpt().at(flags.category_flag());
    } else {
        return (char) 0xD0; // fallback
    }
}

// True if any of the known unicode-category placeholders (e.g. "\p{N}") appears in regex_expr.
static bool regex_uses_unicode_category(const std::string & regex_expr) {
    for (const auto & ucat : k_ucat_enum()) {
        if (std::string::npos != regex_expr.find(ucat.first)) {
            return true;
        }
    }
    return false;
}

std::vector<std::string> unicode_regex_split(const std::string & text, const std::vector<std::string> & regex_exprs) {
    // compute collapsed codepoints only if needed by at least one regex
    bool need_collapse = false;
    for (const auto & regex_expr : regex_exprs) {
        if (regex_uses_unicode_category(regex_expr)) {
            need_collapse = true;
            break;
        }
    }

    const auto cpts = unicode_cpts_from_utf8(text);

    // generate a "collapsed" representation of the text, where all codepoints are replaced by a single byte
    // ref: https://github.com/ggml-org/llama.cpp/pull/6920#issuecomment-2081479935
    std::string text_collapsed;
    if (need_collapse) {
        // collapse all unicode categories
        text_collapsed.resize(cpts.size());

        std::transform(cpts.begin(), cpts.end(), text_collapsed.begin(), collapse_codepoint);
    }

    std::vector<size_t> bpe_offsets = { cpts.size() };

    for (const auto & regex_expr : regex_exprs) {
        // first, see if we have an efficient custom regex implementation
        auto tmp = unicode_regex_split_custom(text, regex_expr, bpe_offsets);

        if (!tmp.empty()) {
            bpe_offsets = std::move(tmp);
            continue;
        }

        // fallback to general-purpose std::regex / std::wregex
        try {
            // if a unicode category is used in the regex, we use the collapsed text and replace the unicode category
            // with the corresponding collapsed representation
            bool use_collapsed = regex_uses_unicode_category(regex_expr);

            if (use_collapsed) {
                // sanity-check that the original regex does not contain any non-ASCII characters
                const auto cpts_regex = unicode_cpts_from_utf8(regex_expr);
                for (uint32_t cpt : cpts_regex) {
                    if (cpt >= 128) {
                        CV_Error(cv::Error::StsNotImplemented, "Regex includes both unicode "
                            "categories and non-ASCII characters - not supported");
                    }
                }

                // generate a collapsed representation of the regex
                std::string regex_expr_collapsed;

                // track if we are inside [], because nested [] are not allowed
                bool inside = false;
                for (size_t i = 0; i < regex_expr.size(); ++i) {
                    if (regex_expr[i] == '[' && (i == 0 || regex_expr[i - 1] != '\\')) {
                        regex_expr_collapsed += '[';
                        inside = true;
                        continue;
                    }

                    if (inside && regex_expr[i] == ']' && regex_expr[i - 1] != '\\') {
                        regex_expr_collapsed += ']';
                        inside = false;
                        continue;
                    }

                    if (regex_expr[i + 0] == '\\' && i + 4 < regex_expr.size() &&
                        regex_expr[i + 1] == 'p' &&
                        regex_expr[i + 2] == '{' &&
                        regex_expr[i + 4] == '}') {
                        const std::string pat = regex_expr.substr(i, 5);
                        if (k_ucat_enum().find(pat) != k_ucat_enum().end()) {
                            if (!inside) {
                                regex_expr_collapsed += '[';
                            }
                            regex_expr_collapsed += k_ucat_cpt().at(k_ucat_enum().at(pat));
                            regex_expr_collapsed += k_ucat_map().at(k_ucat_enum().at(pat));
                            if (!inside) {
                                regex_expr_collapsed += ']';
                            }
                            i += 4;
                            continue;
                        }
                    }

                    regex_expr_collapsed += regex_expr[i];
                }

                //printf("text_collapsed: %s\n", text_collapsed.c_str());
                //printf("regex_expr_collapsed: %s\n", regex_expr_collapsed.c_str());
                bpe_offsets = unicode_regex_split_stl(text_collapsed, regex_expr_collapsed, bpe_offsets);
            } else {
                // no unicode category used, we can use std::wregex directly
                const std::wstring wregex_expr = unicode_wstring_from_utf8(regex_expr);

                // std::wregex \s does not mach non-ASCII whitespaces, using 0x0B as fallback
                std::wstring wtext(cpts.begin(), cpts.end());
                for (wchar_t & c : wtext) {
                    if (c > 0x7F && unicode_cpt_flags_from_cpt(c).is_whitespace) {
                        c = (wchar_t) 0x0B;
                    }
                }

                //printf("text: %s\n", text.c_str());
                //printf("regex_expr: %s\n", regex_expr.c_str());
                bpe_offsets = unicode_regex_split_stl(wtext, wregex_expr, bpe_offsets);
            }
        } catch (const std::regex_error & e) {
            CV_Error(cv::Error::StsParseError,
                "Failed to process regex '" + regex_expr + "': " + e.what());
        }
    }

    std::vector<std::string> bpe_words;
    bpe_words.reserve(bpe_offsets.size()); // reserve memory for the approximate size

    size_t start = 0;
    for (size_t & offset : bpe_offsets) {
        bpe_words.emplace_back();
        for (size_t i = start; i < start + offset; ++i) {
            bpe_words.back() += unicode_cpt_to_utf8(cpts[i]);
        }
        start += offset;
    }

    return bpe_words;

    return unicode_byte_encoding_process(bpe_words);
}
}}
