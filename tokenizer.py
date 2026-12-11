from tokenizers import Tokenizer as HFTokenizer
from tokenizers import decoders, models, pre_tokenizers, trainers


class BPETokenizer:
    """Byte pair encoding: starts from single bytes and keeps merging
    the most frequent pair of neighbouring tokens into a new token,
    until the vocabulary has vocab_size tokens."""

    def __init__(self, tokenizer: HFTokenizer):
        self.tokenizer = tokenizer
        self.vocab_size = tokenizer.get_vocab_size()

    @classmethod
    def train(cls, text: str, vocab_size: int) -> "BPETokenizer":
        tokenizer = HFTokenizer(models.BPE())
        # byte level: a space stays attached to the start of the next word,
        # and decode gives back the exact text
        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tokenizer.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(vocab_size=vocab_size, show_progress=False)
        tokenizer.train_from_iterator(text.splitlines(keepends=True), trainer=trainer)
        return cls(tokenizer)

    @classmethod
    def from_json(cls, json_text: str) -> "BPETokenizer":
        return cls(HFTokenizer.from_str(json_text))

    def to_json(self) -> str:
        return self.tokenizer.to_str()

    def encode(self, s: str) -> list[int]:
        return self.tokenizer.encode(s).ids

    def decode(self, l: list[int]) -> str:
        return self.tokenizer.decode(l)


class Tokenizer:
    def __init__(self, text: str):
        self.vocab = self.extract_vocab(text)
        self.stoi_map = {ch: i for i, ch in enumerate(self.vocab)}
        self.itos_map = {i: ch for i, ch in enumerate(self.vocab)}

        print("Tokenizer:")
        print(f"  Input has this many characters: {len(text):_}")
        print(f"  Vocab: {''.join(self.vocab)!r}")
        print(f"  Vocab Size: {len(self.vocab)}")
        # [print(repr(i), repr(ch)) for i, ch in enumerate(self.vocab)]

    def encode(self, s: str) -> list[int]:
        return [self.stoi_map[c] for c in s]

    def decode(self, l: list[int]) -> str:
        return "".join([self.itos_map[i] for i in l])

    def extract_vocab(self, text: str) -> list[str]:
        return sorted(set(text), reverse=True)


def main():
    with open("input.txt", "r", encoding="utf-8") as f:
        text = f.read()
    tokenizer = Tokenizer(text)
    print(f"Decoded sample: {text[:82]!r}")
    # print(f"Encoded sample: {str(tokenizer.encode(text[:82])).replace(' ', '')}")
    encoded = tokenizer.encode(text[:82])
    print(f"Encoded sample: [{','.join(f'{i:02d}' for i in encoded)}]")


if __name__ == "__main__":
    main()
