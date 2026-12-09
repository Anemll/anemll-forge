#pragma once

#import <Foundation/Foundation.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <queue>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

// Standalone Qwen4 GPT-2 BPE Tokenizer (100% bit-exact with llama.cpp qwen4/qwen35 pre-tokenizer, ZERO llama.cpp!)
struct q4_bpe_tokenizer {
    std::vector<std::string> id_to_token;
    std::vector<std::string> id_to_bytes;
    std::vector<int32_t>     token_type;
    std::unordered_map<std::string, int32_t> tok_to_id;
    std::unordered_map<std::string, int32_t> merge_rank;
    std::vector<std::pair<std::string, int32_t>> special_tokens; // sorted longest-first

    std::string byte_to_u8[256];
    std::unordered_map<std::string, uint8_t> u8_to_byte;

    int32_t eos_id = 248046;
    int32_t pad_id = 248044;
    NSRegularExpression *pre_regex = nil;

    static std::string cp_to_utf8(uint32_t cp) {
        std::string s;
        if (cp < 0x80) {
            s.push_back((char)cp);
        } else if (cp < 0x800) {
            s.push_back((char)(0xC0 | (cp >> 6)));
            s.push_back((char)(0x80 | (cp & 0x3F)));
        } else {
            s.push_back((char)(0xE0 | (cp >> 12)));
            s.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            s.push_back((char)(0x80 | (cp & 0x3F)));
        }
        return s;
    }

    void init_tables() {
        bool direct[256] = {};
        for (int b = 33;  b <= 126; b++) direct[b] = true;
        for (int b = 161; b <= 172; b++) direct[b] = true;
        for (int b = 174; b <= 255; b++) direct[b] = true;
        uint32_t extra = 256;
        for (int b = 0; b < 256; b++) {
            uint32_t cp = direct[b] ? (uint32_t)b : extra++;
            byte_to_u8[b] = cp_to_utf8(cp);
            u8_to_byte[byte_to_u8[b]] = (uint8_t)b;
        }
        // Exact Qwen4 / Qwen3.5 pre-tokenizer regex (llama-vocab.cpp LLAMA_VOCAB_PRE_TYPE_QWEN35)
        NSString *pat = @"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])"
                        @"|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+"
                        @"|\\p{N}"
                        @"| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*"
                        @"|\\s*[\\r\\n]+"
                        @"|\\s+(?!\\S)"
                        @"|\\s+";
        NSError *err = nil;
        pre_regex = [NSRegularExpression regularExpressionWithPattern:pat options:0 error:&err];
    }

    std::string decode_gpt2_bytes(const std::string &tok) const {
        std::string out;
        out.reserve(tok.size());
        size_t i = 0;
        while (i < tok.size()) {
            uint8_t c = (uint8_t)tok[i];
            size_t len = 1;
            if ((c & 0xE0) == 0xC0) len = 2;
            else if ((c & 0xF0) == 0xE0) len = 3;
            else if ((c & 0xF8) == 0xF0) len = 4;
            if (i + len > tok.size()) len = tok.size() - i;
            std::string ch = tok.substr(i, len);
            auto it = u8_to_byte.find(ch);
            if (it != u8_to_byte.end()) out.push_back((char)it->second);
            else out.append(ch);
            i += len;
        }
        return out;
    }

    void finalize() {
        init_tables();
        const size_t n = id_to_token.size();
        tok_to_id.reserve(n * 2);
        id_to_bytes.resize(n);
        special_tokens.clear();
        for (size_t i = 0; i < n; i++) {
            tok_to_id[id_to_token[i]] = (int32_t)i;
            int32_t tt = (i < token_type.size()) ? token_type[i] : 1;
            if (tt == 3) {
                id_to_bytes[i] = id_to_token[i];
                if (!id_to_token[i].empty()) {
                    special_tokens.emplace_back(id_to_token[i], (int32_t)i);
                }
            } else if (tt == 5) {
                id_to_bytes[i].clear(); // unused pad tokens emit empty piece
            } else {
                id_to_bytes[i] = decode_gpt2_bytes(id_to_token[i]);
            }
        }
        std::sort(special_tokens.begin(), special_tokens.end(),
                  [](const auto &a, const auto &b) { return a.first.size() > b.first.size(); });
    }

    bool is_eog(int32_t tok) const {
        if (tok == eos_id || tok == pad_id) return true;
        if (tok >= 0 && (size_t)tok < id_to_token.size()) {
            const std::string &s = id_to_token[(size_t)tok];
            return s == "<|fim_pad|>" || s == "<|repo_name|>" || s == "<|file_sep|>";
        }
        return false;
    }

    int vocab_size() const {
        return (int)id_to_token.size();
    }

    int detokenize_token(int32_t tok, char *buf, int buf_cap) const {
        if (tok < 0 || (size_t)tok >= id_to_bytes.size() || buf_cap <= 0) return 0;
        const std::string &s = id_to_bytes[(size_t)tok];
        int n = (int)std::min<size_t>(s.size(), (size_t)(buf_cap - 1));
        memcpy(buf, s.data(), (size_t)n);
        buf[n] = '\0';
        return n;
    }

    void bpe_encode_piece(const char *raw, size_t raw_len, std::vector<int32_t> &out) const {
        if (raw_len == 0) return;
        std::string word;
        word.reserve(raw_len * 2);
        for (size_t i = 0; i < raw_len; i++) {
            word.append(byte_to_u8[(uint8_t)raw[i]]);
        }
        // qwen4 sets ignore_merges = true: emit exact match verbatim without running merges!
        auto exact = tok_to_id.find(word);
        if (exact != tok_to_id.end()) {
            out.push_back(exact->second);
            return;
        }

        // Split into per-byte GPT-2 unicode symbols and run O(L log L) min-rank BPE merges
        struct sym_node {
            std::string text;
            int prev = -1;
            int next = -1;
            bool alive = true;
        };
        std::vector<sym_node> syms(raw_len);
        for (size_t i = 0; i < raw_len; i++) {
            syms[i].text = byte_to_u8[(uint8_t)raw[i]];
            syms[i].prev = (int)i - 1;
            syms[i].next = (i + 1 < raw_len) ? (int)i + 1 : -1;
        }

        struct cand {
            int32_t rank;
            int     left;
            int     right;
            size_t  len_sum;
            bool operator>(const cand &o) const {
                if (rank != o.rank) return rank > o.rank;
                return left > o.left;
            }
        };
        std::priority_queue<cand, std::vector<cand>, std::greater<cand>> pq;

        auto push_pair = [&](int l, int r) {
            if (l < 0 || r < 0) return;
            std::string key;
            key.reserve(syms[l].text.size() + 1 + syms[r].text.size());
            key.append(syms[l].text);
            key.push_back(' ');
            key.append(syms[r].text);
            auto it = merge_rank.find(key);
            if (it != merge_rank.end()) {
                pq.push(cand{it->second, l, r, syms[l].text.size() + syms[r].text.size()});
            }
        };

        for (size_t i = 0; i + 1 < raw_len; i++) push_pair((int)i, (int)i + 1);

        while (!pq.empty()) {
            cand c = pq.top();
            pq.pop();
            if (!syms[c.left].alive || !syms[c.right].alive) continue;
            if (syms[c.left].next != c.right) continue;
            if (syms[c.left].text.size() + syms[c.right].text.size() != c.len_sum) continue;

            syms[c.left].text.append(syms[c.right].text);
            syms[c.right].alive = false;
            int rn = syms[c.right].next;
            syms[c.left].next = rn;
            if (rn >= 0) syms[rn].prev = c.left;

            push_pair(syms[c.left].prev, c.left);
            push_pair(c.left, rn);
        }

        for (int cur = 0; cur >= 0; cur = syms[cur].next) {
            if (!syms[cur].alive) continue;
            auto it = tok_to_id.find(syms[cur].text);
            if (it != tok_to_id.end()) out.push_back(it->second);
        }
    }

    void encode_normal_span(const char *data, size_t len, std::vector<int32_t> &out) const {
        if (len == 0) return;
        @autoreleasepool {
            NSString *ns = [[NSString alloc] initWithBytes:data length:len encoding:NSUTF8StringEncoding];
            if (!ns) {
                bpe_encode_piece(data, len, out);
                return;
            }
            NSArray<NSTextCheckingResult *> *matches =
                [pre_regex matchesInString:ns options:0 range:NSMakeRange(0, ns.length)];
            for (NSTextCheckingResult *m in matches) {
                NSString *sub = [ns substringWithRange:m.range];
                NSData *u8 = [sub dataUsingEncoding:NSUTF8StringEncoding];
                bpe_encode_piece((const char *)u8.bytes, u8.length, out);
            }
        }
    }

    int tokenize(const char *text, int32_t *out_toks, int max_toks) const {
        const size_t len = strlen(text);
        std::vector<int32_t> res;
        res.reserve(len / 3 + 16);

        size_t span_start = 0;
        size_t pos = 0;
        while (pos < len) {
            int32_t matched_id = -1;
            size_t  matched_len = 0;
            if (text[pos] == '<') {
                for (const auto &sp : special_tokens) {
                    const size_t sl = sp.first.size();
                    if (pos + sl <= len && memcmp(text + pos, sp.first.data(), sl) == 0) {
                        matched_id = sp.second;
                        matched_len = sl;
                        break;
                    }
                }
            }
            if (matched_id >= 0) {
                if (pos > span_start) encode_normal_span(text + span_start, pos - span_start, res);
                res.push_back(matched_id);
                pos += matched_len;
                span_start = pos;
            } else {
                pos++;
            }
        }
        if (len > span_start) encode_normal_span(text + span_start, len - span_start, res);

        if ((int)res.size() > max_toks) return -(int)res.size();
        memcpy(out_toks, res.data(), res.size() * sizeof(int32_t));
        return (int)res.size();
    }
};
