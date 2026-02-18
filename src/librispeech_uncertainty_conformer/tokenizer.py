from __future__ import annotations

from pathlib import Path
from typing import Iterable, List

import sentencepiece as spm


class CTCTokenizer:
    def __init__(self, model_path: str | Path) -> None:
        self.model_path = str(model_path)
        self.processor = spm.SentencePieceProcessor(model_file=self.model_path)

    @property
    def blank_id(self) -> int:
        return 0

    @property
    def vocab_size(self) -> int:
        # Reserve 0 for CTC blank. SentencePiece ids are shifted by +1.
        return self.processor.get_piece_size() + 1

    def encode(self, text: str) -> List[int]:
        ids = self.processor.encode(text, out_type=int)
        return [token_id + 1 for token_id in ids]

    def decode(self, ids: Iterable[int]) -> str:
        pieces = [token_id - 1 for token_id in ids if token_id > 0]
        if not pieces:
            return ""
        return self.processor.decode(pieces)


def train_sentencepiece(
    texts: list[str],
    model_prefix: str | Path,
    vocab_size: int,
    model_type: str = "bpe",
) -> str:
    if not texts:
        raise ValueError("Tokenizer training requires at least one training transcript.")

    model_prefix = str(model_prefix)
    model_path = f"{model_prefix}.model"
    if Path(model_path).exists():
        return model_path

    text_path = f"{model_prefix}.training.txt"
    Path(text_path).parent.mkdir(parents=True, exist_ok=True)

    with Path(text_path).open("w", encoding="utf-8") as handle:
        for line in texts:
            handle.write(line + "\n")

    spm.SentencePieceTrainer.train(
        input=text_path,
        model_prefix=model_prefix,
        vocab_size=vocab_size,
        model_type=model_type,
        bos_id=-1,
        eos_id=-1,
        unk_id=0,
        character_coverage=1.0,
        train_extremely_large_corpus=False,
        hard_vocab_limit=False,
    )

    Path(text_path).unlink(missing_ok=True)
    return model_path
