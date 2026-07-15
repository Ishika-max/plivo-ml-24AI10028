"""Character-level tokenizer with guaranteed byte-level fallback.
Every distinct character seen in the training corpus gets its own token id
(256 + i). Any character NOT in that vocab (including at eval time on
unseen text) falls back to raw UTF-8 bytes (ids 0-255), so encoding never
fails and decode(encode(text)) == text always holds exactly.
"""
import json, os, collections

VOCAB_PATH = os.path.join(os.path.dirname(__file__), "char_vocab.json")

class CharTokenizer:
    def __init__(self, char_to_id):
        self.char_to_id = char_to_id
        self.id_to_char = {v: k for k, v in char_to_id.items()}
        self.vocab_size = 256 + len(char_to_id)

    def encode(self, text):
        ids = []
        for ch in text:
            if ch in self.char_to_id:
                ids.append(self.char_to_id[ch])
            else:
                ids.extend(ch.encode("utf-8"))
        return ids

    def decode(self, ids):
        out_bytes = bytearray()
        for i in ids:
            if i < 256:
                out_bytes.append(i)
            else:
                ch = self.id_to_char.get(i)
                if ch is None:
                    continue
                out_bytes.extend(ch.encode("utf-8"))
        return out_bytes.decode("utf-8", errors="replace")

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.char_to_id, f, ensure_ascii=False)

def _build_vocab_from_corpus(corpus_path):
    text = open(corpus_path, encoding="utf-8").read()
    chars = collections.Counter(text)
    vocab_chars = sorted(chars.keys(), key=lambda c: -chars[c])
    char_to_id = {}
    next_id = 256
    for ch in vocab_chars:
        if len(ch.encode("utf-8")) == 1:
            continue
        char_to_id[ch] = next_id
        next_id += 1
    return char_to_id

def load(path=None):
    if path is None:
        path = VOCAB_PATH
    if not os.path.exists(path):
        corpus_path = os.path.join(os.path.dirname(__file__), "..", "data", "train_corpus.txt")
        char_to_id = _build_vocab_from_corpus(corpus_path)
        json.dump(char_to_id, open(path, "w", encoding="utf-8"), ensure_ascii=False)
    else:
        char_to_id = json.load(open(path, encoding="utf-8"))
    return CharTokenizer(char_to_id)
