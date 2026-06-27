import re
from collections import Counter
from typing import Iterable, List, Dict


def tokenize(text: str) -> List[str]:
    """Simple English tokenizer for Flickr30k captions."""
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9']+", " ", text)
    tokens = text.split()
    return [t for t in tokens if t]


class Vocabulary:
    def __init__(self, min_freq: int = 3):
        self.min_freq = min_freq
        self.specials = ["<pad>", "<bos>", "<eos>", "<unk>"]
        self.stoi: Dict[str, int] = {tok: idx for idx, tok in enumerate(self.specials)}
        self.itos: Dict[int, str] = {idx: tok for idx, tok in enumerate(self.specials)}

    @property
    def pad_idx(self) -> int:
        return self.stoi["<pad>"]

    @property
    def bos_idx(self) -> int:
        return self.stoi["<bos>"]

    @property
    def eos_idx(self) -> int:
        return self.stoi["<eos>"]

    @property
    def unk_idx(self) -> int:
        return self.stoi["<unk>"]

    def __len__(self) -> int:
        return len(self.stoi)

    def build(self, captions: Iterable[str]):
        counter = Counter()
        for caption in captions:
            counter.update(tokenize(caption))

        for token, freq in sorted(counter.items(), key=lambda x: (-x[1], x[0])):
            if freq >= self.min_freq and token not in self.stoi:
                idx = len(self.stoi)
                self.stoi[token] = idx
                self.itos[idx] = token

    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        ids = [self.stoi.get(tok, self.unk_idx) for tok in tokenize(text)]
        if add_special_tokens:
            ids = [self.bos_idx] + ids + [self.eos_idx]
        return ids

    def decode(self, ids: Iterable[int], remove_special_tokens: bool = True) -> str:
        tokens = []
        for idx in ids:
            idx = int(idx)
            token = self.itos.get(idx, "<unk>")
            if remove_special_tokens and token in self.specials:
                if token == "<eos>":
                    break
                continue
            tokens.append(token)
        return " ".join(tokens)

    def to_dict(self) -> Dict:
        return {
            "min_freq": self.min_freq,
            "stoi": self.stoi,
            "itos": {str(k): v for k, v in self.itos.items()},
            "specials": self.specials,
        }

    @classmethod
    def from_dict(cls, data: Dict):
        vocab = cls(min_freq=int(data.get("min_freq", 3)))
        vocab.stoi = {str(k): int(v) for k, v in data["stoi"].items()}
        vocab.itos = {int(k): str(v) for k, v in data["itos"].items()}
        vocab.specials = list(data.get("specials", ["<pad>", "<bos>", "<eos>", "<unk>"]))
        return vocab
