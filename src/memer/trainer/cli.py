"""Corpus preparation, training, evaluation and generation CLI."""
import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import time
import numpy as np
from .checkpoint import AdamW, load, save
from .corpus import batch, fingerprint, pack, split_corpus
from .model import Config, Transformer
from .tokenizer import BPETokenizer

PRESETS = {
    'tiny': dict(dim=64, heads=4, layers=2, context=64, ff_dim=256),
    'laptop': dict(dim=128, heads=4, layers=4, context=128, ff_dim=512),
    'base': dict(dim=384, heads=6, layers=6, context=1024, ff_dim=1536),
    'large': dict(dim=640, heads=10, layers=8, context=1024, ff_dim=2560),
}


def evaluate(model, tokens, batch_size, count, seed):
    rng = np.random.default_rng(seed)
    return float(np.mean([model.loss(*batch(tokens, batch_size, model.cfg.context, rng))
                          for _ in range(count)]))


def train(args):
    for key in ('steps', 'batch_size', 'accumulate', 'eval_every', 'eval_batches', 'save_every'):
        if getattr(args, key) < 1:
            raise ValueError(f'{key} must be positive')
    if not math.isfinite(args.lr) or not math.isfinite(args.decay) or args.lr <= 0 or args.decay < 0:
        raise ValueError('invalid learning rate or weight decay')
    train_docs, val_docs = split_corpus(args.dataset, args.validation, args.seed)
    provenance = {'train_sha256': fingerprint(train_docs), 'validation_sha256': fingerprint(val_docs),
                  'train_documents': len(train_docs), 'validation_documents': len(val_docs)}
    rng = np.random.default_rng(args.seed)
    settings = dict(batch_size=args.batch_size, accumulate=args.accumulate, seed=args.seed,
                    lr=args.lr, decay=args.decay)
    if args.resume:
        model, tokenizer, opt, meta = load(args.resume, args.device, resume=True)
        previous = meta['run']
        if previous.get('corpus') != provenance:
            raise ValueError('corpus fingerprint changed; start a new run')
        if previous.get('settings') != settings:
            raise ValueError('resume requires the same batch, accumulation, seed, LR and decay')
        rng.bit_generator.state = previous['rng']
        history = previous['history']
    else:
        tokenizer = BPETokenizer.train(train_docs, args.vocab_size)
        config = PRESETS[args.preset].copy()
        for field in ('dim', 'heads', 'layers', 'context', 'ff_dim'):
            if getattr(args, field) is not None:
                config[field] = getattr(args, field)
        model = Transformer(Config(tokenizer.vocab_size, **config), args.seed, args.device)
        opt = AdamW(model, lr=args.lr, decay=args.decay)
        history = []
    if args.steps <= opt.step:
        raise ValueError('--steps is a total step target and must exceed checkpoint step')
    train_tokens, val_tokens = pack(train_docs, tokenizer), pack(val_docs, tokenizer)
    context = model.cfg.context
    if min(len(train_tokens), len(val_tokens)) <= context:
        raise ValueError('both corpora must contain more tokens than context; use a smaller context or add data')
    print(json.dumps({'parameters': model.cfg.parameter_count, 'config': asdict(model.cfg),
                      'train_tokens': len(train_tokens), 'validation_tokens': len(val_tokens),
                      'start_step': opt.step, 'device': args.device}), flush=True)
    started = time.monotonic()

    def checkpoint():
        run = {'corpus': provenance, 'settings': settings, 'rng': rng.bit_generator.state,
               'history': history}
        save(args.output, model, tokenizer, optimizer=opt, run=run)

    if not history:
        val = evaluate(model, val_tokens, args.batch_size, args.eval_batches, args.seed+1)
        history.append({'step': 0, 'val_loss': val, 'perplexity': math.exp(min(val, 50))})
        print(json.dumps(history[-1]), flush=True)
    start_step = opt.step
    try:
        for step in range(start_step+1, args.steps+1):
            loss = 0
            averaged = {k: model.xp.zeros_like(v) for k, v in model.p.items()}
            for _ in range(args.accumulate):
                part, grads = model.loss(*batch(train_tokens, args.batch_size, context, rng), backward=True)
                if not math.isfinite(part):
                    raise FloatingPointError('nonfinite training loss')
                loss += part / args.accumulate
                for k in averaged:
                    averaged[k] += grads[k] / args.accumulate
            norm = opt.update(model, averaged)
            if step % args.eval_every == 0 or step == args.steps:
                val = evaluate(model, val_tokens, args.batch_size, args.eval_batches, args.seed+1)
                row = {'step': step, 'train_loss': loss, 'val_loss': val,
                       'perplexity': math.exp(min(val, 50)), 'grad_norm': norm,
                       'tokens_seen': step*args.batch_size*args.accumulate*context,
                       'tokens_per_second': (step-start_step)*args.batch_size*args.accumulate*context /
                                            max(time.monotonic()-started, .001)}
                history.append(row)
                print(json.dumps(row), flush=True)
            if step % args.save_every == 0 or step == args.steps:
                checkpoint()
    except KeyboardInterrupt:
        # Only previously completed atomic checkpoints are guaranteed consistent.
        print('Interrupted. Resume from the last completed checkpoint.')
        return 130
    if args.export:
        save(args.export, model, tokenizer, run={'corpus': provenance, 'history': history})
    print(f'Checkpoint: {args.output}', flush=True)
    return 0


def build_parser():
    parser = argparse.ArgumentParser(prog='memer trainer', description='Vectorized Memer language model')
    sub = parser.add_subparsers(dest='action', required=True)
    tr = sub.add_parser('train')
    tr.add_argument('dataset', nargs='+', type=Path)
    tr.add_argument('--validation', nargs='+', type=Path)
    tr.add_argument('--preset', choices=PRESETS, default='tiny')
    tr.add_argument('--output', type=Path, default=Path('checkpoints/a3-train.npz'))
    tr.add_argument('--export', type=Path)
    tr.add_argument('--resume', type=Path)
    tr.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    for name in ('dim', 'heads', 'layers', 'context', 'ff-dim'):
        tr.add_argument('--'+name, type=int)
    tr.add_argument('--vocab-size', type=int, default=1024)
    tr.add_argument('--steps', type=int, default=300)
    tr.add_argument('--batch-size', type=int, default=4)
    tr.add_argument('--accumulate', type=int, default=1)
    tr.add_argument('--eval-every', type=int, default=50)
    tr.add_argument('--eval-batches', type=int, default=8)
    tr.add_argument('--save-every', type=int, default=100)
    tr.add_argument('--seed', type=int, default=17)
    tr.add_argument('--lr', type=float, default=.001)
    tr.add_argument('--decay', type=float, default=.01)
    ins = sub.add_parser('inspect')
    ins.add_argument('checkpoint', type=Path)
    gen = sub.add_parser('generate')
    gen.add_argument('checkpoint', type=Path)
    gen.add_argument('--prompt', required=True)
    gen.add_argument('--max-new-tokens', type=int, default=80)
    gen.add_argument('--temperature', type=float, default=.8)
    gen.add_argument('--top-k', type=int, default=32)
    gen.add_argument('--seed', type=int, default=17)
    gen.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    ev = sub.add_parser('evaluate')
    ev.add_argument('checkpoint', type=Path)
    ev.add_argument('dataset', nargs='+', type=Path)
    ev.add_argument('--batch-size', type=int, default=4)
    ev.add_argument('--batches', type=int, default=16)
    ev.add_argument('--seed', type=int, default=18)
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.action == 'train':
            if args.export and args.export.resolve() == args.output.resolve():
                raise ValueError('--export must differ from --output')
            return train(args)
        model, tokenizer, _, meta = load(args.checkpoint, getattr(args, 'device', 'cpu'))
        if args.action == 'inspect':
            print(json.dumps({**meta, 'parameters': model.cfg.parameter_count}, indent=2))
        elif args.action == 'generate':
            print(model.generate(args.prompt, tokenizer, args.max_new_tokens,
                                 args.temperature, args.top_k, args.seed))
        elif args.action == 'evaluate':
            from .corpus import read_documents
            if min(args.batch_size, args.batches) < 1:
                raise ValueError('batch-size and batches must be positive')
            docs = read_documents(args.dataset)
            loss = evaluate(model, pack(docs, tokenizer), args.batch_size, args.batches, args.seed)
            print(json.dumps({'loss': loss, 'perplexity': math.exp(min(loss, 50)),
                              'corpus_sha256': fingerprint(docs)}))
        return 0
    except (ValueError, OSError, KeyError, FloatingPointError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    raise SystemExit(main())
