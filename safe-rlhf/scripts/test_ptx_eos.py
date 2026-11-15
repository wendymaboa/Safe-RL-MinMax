"""PTX labels must end in the real EOS id, not the literal characters '</', 's', '>'."""

from __future__ import annotations

from transformers import AutoTokenizer

from safe_rlhf.configs import IGNORE_INDEX
from safe_rlhf.datasets.supervised import SupervisedDataset


def main() -> None:
    tok = AutoTokenizer.from_pretrained('PKU-Alignment/alpaca-7b-reproduced', model_max_length=256)
    ds = SupervisedDataset.__new__(SupervisedDataset)
    ds.tokenizer = tok

    legacy = tok('Hello there.' + tok.eos_token)['input_ids']
    assert legacy[-1] != tok.eos_token_id, 'the tokenizer no longer splits the EOS string; recheck the premise'
    print('old behaviour reproduced:', tok.convert_ids_to_tokens(legacy[-3:]))

    out = ds.preprocess({'input': 'Give three tips for staying healthy.', 'answer': 'Eat well and sleep.'})
    ids, labels = out['input_ids'], out['labels']
    assert ids[-1].item() == tok.eos_token_id, 'input_ids must end in the EOS id'
    assert labels[-1].item() == tok.eos_token_id, 'labels must include the EOS id'
    assert not any(t in ('</', '.</') for t in tok.convert_ids_to_tokens(ids.tolist())), 'literal EOS pieces remain'
    assert labels[0].item() == IGNORE_INDEX, 'the prompt must stay masked'
    n = (labels != IGNORE_INDEX).sum().item()
    print('short answer OK: last tokens', tok.convert_ids_to_tokens(ids[-4:].tolist()), 'labelled', n)

    long = ds.preprocess({'input': 'Say this.', 'answer': 'word ' * 400})
    assert len(long['input_ids']) <= 256, 'must not exceed model_max_length'
    print('long answer OK: length', len(long['input_ids']), 'no EOS added at the cap')
    print('PASS')


if __name__ == '__main__':
    main()
