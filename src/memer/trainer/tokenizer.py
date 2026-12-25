"""Deterministic byte-pair encoding, with lossless UTF-8 fallback."""
from collections import Counter
import re

BOS, EOS, PAD = 256, 257, 258
PIECES = re.compile(r'\s+|\w+|[^\w\s]+', re.UNICODE)


def merge(tokens, pair, replacement):
    result = []
    i = 0
    while i < len(tokens):
        if i + 1 < len(tokens) and (tokens[i], tokens[i + 1]) == pair:
            result.append(replacement)
            i += 2
        else:
            result.append(tokens[i])
            i += 1
    return result


class BPETokenizer:
    def __init__(self, merges=()):
        self.merges = []
        self.values = [bytes([i]) for i in range(256)] + [b'', b'', b'']
        self.ranks = {}
        for raw in merges:
            if len(raw) != 2 or any(type(i) is not int or not 0 <= i < len(self.values)
                                    or i in (BOS, EOS, PAD) for i in raw):
                raise ValueError('invalid BPE merge')
            pair = tuple(raw)
            if pair in self.ranks:
                raise ValueError('duplicate BPE merge')
            self.ranks[pair] = len(self.values)
            self.merges.append(pair)
            value = self.values[pair[0]] + self.values[pair[1]]
            if len(value) > 65536:
                raise ValueError('BPE token exceeds supported byte length')
            self.values.append(value)

    @property
    def vocab_size(self):
        return len(self.values)

    @classmethod
    def train(cls, documents, vocab_size=1024, max_chars=1_000_000):
        if not 259 <= vocab_size <= 32768 or max_chars < 1:
            raise ValueError('vocabulary must be 259–32768; max_chars must be positive')
        words = Counter()
        remaining = max_chars
        for document in documents:
            text = document[:remaining]
            words.update(tuple(part.encode('utf-8')) for part in PIECES.findall(text))
            remaining -= len(text)
            if not remaining:
                break
        merges = []
        while len(merges) + 259 < vocab_size:
            pairs = Counter()
            for word, frequency in words.items():
                for pair in zip(word, word[1:]):
                    pairs[pair] += frequency
            if not pairs:
                break
            pair = min(pairs, key=lambda p: (-pairs[p], p))
            if pairs[pair] < 2:
                break
            updated = Counter()
            for word, frequency in words.items():
                updated[tuple(merge(word, pair, 259 + len(merges)))] += frequency
            words = updated
            merges.append(pair)
        return cls(merges)

    def encode(self, text, boundaries=False):
        output = [BOS] if boundaries else []
        for piece in PIECES.findall(text):
            ids = list(piece.encode('utf-8'))
            while len(ids) > 1:
                pairs = [p for p in zip(ids, ids[1:]) if p in self.ranks]
                if not pairs:
                    break
                p = min(pairs, key=self.ranks.__getitem__)
                ids = merge(ids, p, self.ranks[p])
            output.extend(ids)
        if boundaries:
            output.append(EOS)
        return output

    def decode(self, ids):
        return b''.join(self.values[int(i)] for i in ids).decode('utf-8', errors='replace')

    def to_dict(self):
        return {'type': 'memer-byte-bpe', 'version': 1, 'merges': self.merges}

    @classmethod
    def from_dict(cls, data):
        if data.get('type') != 'memer-byte-bpe' or data.get('version') != 1:
            raise ValueError('unknown tokenizer format')
        if not isinstance(data.get('merges'), list) or len(data['merges']) > 32768 - 259:
            raise ValueError('invalid BPE vocabulary')
        return cls(data['merges'])
