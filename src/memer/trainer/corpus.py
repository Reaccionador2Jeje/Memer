"""Local corpus ingestion, deterministic holdout and provenance."""
import hashlib
import json
from pathlib import Path
import numpy as np


def read_documents(paths):
    docs = []
    for path in map(Path, paths):
        if path.suffix.lower() == '.jsonl':
            for i, line in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
                if not line.strip():
                    continue
                record = json.loads(line)
                if isinstance(record.get('text'), str):
                    docs.append(record['text'])
                elif isinstance(record.get('messages'), list):
                    roles = {'user': 'Usuario', 'assistant': 'Memer', 'system': 'Sistema'}
                    messages = record['messages']
                    if not messages or any(m.get('role') not in roles or not isinstance(m.get('content'), str)
                                           for m in messages):
                        raise ValueError(f'{path}:{i}: invalid messages')
                    docs.append('\n'.join(f"{roles[m['role']]}: {m['content']}" for m in messages))
                else:
                    raise ValueError(f'{path}:{i}: expected text or messages')
        else:
            # Existing A2 uses alternating role lines. Keep entire turns together.
            pending = []
            for line in path.read_text(encoding='utf-8').splitlines():
                line = line.strip()
                if line.startswith(('Usuario:', 'User:')):
                    if pending:
                        docs.append('\n'.join(pending))
                    pending = [line]
                elif pending and line:
                    pending.append(line)
                elif line:
                    docs.append(line)
                elif pending:
                    docs.append('\n'.join(pending))
                    pending = []
            if pending:
                docs.append('\n'.join(pending))
    return list(dict.fromkeys(doc.strip() for doc in docs if doc.strip()))


def fingerprint(documents):
    h = hashlib.sha256()
    for doc in documents:
        h.update(json.dumps(doc, ensure_ascii=False).encode('utf-8') + b'\n')
    return h.hexdigest()


def split_corpus(train_paths, validation_paths, seed):
    train = read_documents(train_paths)
    if validation_paths:
        val = read_documents(validation_paths)
        overlap = set(train) & set(val)
        if overlap:
            raise ValueError(f'{len(overlap)} duplicate documents across train/validation')
    else:
        if len(train) < 4:
            raise ValueError('need 4+ documents or an explicit validation corpus')
        order = np.random.default_rng(seed).permutation(len(train))
        count = max(1, len(train) // 10)
        val = [train[i] for i in order[:count]]
        train = [train[i] for i in order[count:]]
    if not train or not val:
        raise ValueError('training and validation must both be nonempty')
    return train, val


def pack(docs, tokenizer):
    return np.fromiter((token for doc in docs for token in tokenizer.encode(doc, boundaries=True)),
                       dtype=np.int32)


def batch(tokens, batch_size, context, rng):
    if len(tokens) <= context:
        raise ValueError(f'corpus must contain more than {context} tokens')
    starts = rng.integers(0, len(tokens) - context, size=batch_size)
    indices = starts[:, None] + np.arange(context)[None, :]
    return tokens[indices], tokens[indices + 1]
