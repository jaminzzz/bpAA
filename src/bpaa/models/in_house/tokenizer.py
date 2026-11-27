"""in_house inference components."""
from collections.abc import Sequence
import torch
TOKENS = ('<bos>', '<pad>', '<eos>', '<unk>', '<mask>', 'A', 'C', 'G', 'U', 'N', 'S', 'H', 'B', 'I', 'M', 'E', 'X', 'K')

class RNASequenceTokenizer:
    """Encode raw RNA, with T→U and all other ambiguity characters→N."""
    bos_token_id = 0
    pad_token_id = 1
    eos_token_id = 2
    unk_token_id = 3
    mask_token_id = 4
    base_token_ids = (5, 6, 7, 8)
    special_token_ids = frozenset(range(5))
    _token_to_id = {token: index for index, token in enumerate(TOKENS)}

    def __len__(self):
        return len(TOKENS)

    def token_to_id(self, token: str) -> int:
        return self._token_to_id.get(token, self.unk_token_id)

    def id_to_token(self, index: int) -> str:
        return TOKENS[index] if 0 <= index < len(TOKENS) else '<unk>'

    def encode_bases(self, sequence: str | Sequence[str], max_length: int | None=None, add_special_tokens: bool=True, random_truncate: bool=False) -> torch.Tensor:
        """Return a one-dimensional long tensor; reject silent truncation."""
        if random_truncate:
            raise ValueError('Random truncation is not supported by the inference tokenizer.')
        if not isinstance(sequence, str):
            sequence = ''.join(sequence)
        sequence = sequence.upper().replace('T', 'U')
        ids = [self._token_to_id[base] if base in 'ACGU' else 9 for base in sequence]
        if add_special_tokens:
            ids = [self.bos_token_id, *ids, self.eos_token_id]
        if max_length is not None and len(ids) > max_length:
            raise ValueError(f'Encoded length {len(ids)} exceeds max_length={max_length}; choose an explicit RNA window before tokenization.')
        return torch.tensor(ids, dtype=torch.long)
