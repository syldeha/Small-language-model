import re

#SIMPLE TOKENIZER

class SimpleTokenizer() : 
    def __init__(self, vocab, special_words) :
        
        self.str_to_int=vocab
        self.vocab_size=len(vocab)
        for word in special_words : 
            vocab[word]=self.vocab_size
            self.vocab_size+=1
        self.int_to_str= {i:s for s,i in vocab.items()}


    def encode(self, text) : 
        preprocessed= re.split(r'([,;:!?./§^\(\)\[\]"`]|--|\s)' , text)
        preprocessed=[x for x in preprocessed if x.strip()]
        preprocessed=[item if item in self.str_to_int else "<|unk|>" for item in preprocessed]
        ids=[self.str_to_int[item] for item in preprocessed]

        return ids
    
    def decode(self, ids) : 
        text_list=[self.int_to_str[id] for id in ids]
        raw_text=" ".join(text_list)
        text=re.sub(r'(\s+(,;:!?./§^\(\)\[\]"`))' , r'\1' , raw_text)
        return text 




# import download_file, from sebastien raschka
from pathlib import Path

class Qwen3Tokenizer:
    _SPECIALS = [
        "<|endoftext|>",
        "<|im_start|>", "<|im_end|>",
        "<|object_ref_start|>", "<|object_ref_end|>",
        "<|box_start|>", "<|box_end|>",
        "<|quad_start|>", "<|quad_end|>",
        "<|vision_start|>", "<|vision_end|>",
        "<|vision_pad|>", "<|image_pad|>", "<|video_pad|>",
    ]
    _SPLIT_RE = re.compile(r"(<\|[^>]+?\|>)")

    def __init__(self, tokenizer_file_path="tokenizer-base.json",
                 apply_chat_template=False,
                 add_generation_prompt=False,
                 add_thinking=False):
        from tokenizers import Tokenizer

        self.apply_chat_template = apply_chat_template
        self.add_generation_prompt = add_generation_prompt
        self.add_thinking = add_thinking

        tok_path = Path(tokenizer_file_path)
        if not tok_path.is_file():
            raise FileNotFoundError(
                f"Tokenizer file '{tok_path}' not found. Please ensure it's available."
            )

        self._tok = Tokenizer.from_file(str(tok_path))
        self._special_to_id = {t: self._tok.token_to_id(t) for t in self._SPECIALS}

        self.pad_token = "<|endoftext|>"
        self.pad_token_id = self._special_to_id.get(self.pad_token)

        # Match HF behavior: chat model → <|im_end|>, base model → <|endoftext|>
        fname = tok_path.name.lower()
        if "base" in fname and "reasoning" not in fname:
            self.eos_token = "<|endoftext|>"
        else:
            self.eos_token = "<|im_end|>"
        self.eos_token_id = self._special_to_id.get(self.eos_token)

    def encode(self, prompt, chat_wrapped=None):
        if chat_wrapped is None:
            chat_wrapped = self.apply_chat_template

        stripped = prompt.strip()
        if stripped in self._special_to_id and "\n" not in stripped:
            return [self._special_to_id[stripped]]

        if chat_wrapped:
            prompt = self._wrap_chat(prompt)

        ids = []
        for part in filter(None, self._SPLIT_RE.split(prompt)):
            if part in self._special_to_id:
                ids.append(self._special_to_id[part])
            else:
                ids.extend(self._tok.encode(part).ids)
        return ids

    def decode(self, token_ids):
        return self._tok.decode(token_ids, skip_special_tokens=False)

    def _wrap_chat(self, user_msg):
        s = f"<|im_start|>user\n{user_msg}<|im_end|>\n"
        if self.add_generation_prompt:
            s += "<|im_start|>assistant"
            if self.add_thinking:
                s += "\n"  # insert no <think> tag, just a new line
            else:
                s += "\n<think>\n\n</think>\n\n"
        return s


import json
from pathlib import Path

from tokenizers import Tokenizer


class LFMTokenizer:
    def __init__(self, tokenizer_dir: str | Path):
        tokenizer_dir = Path(tokenizer_dir)
        self._tokenizer = Tokenizer.from_file(
            str(tokenizer_dir / "tokenizer.json")
        )
        metadata = json.loads(
            (tokenizer_dir / "tokenizer_config.json").read_text(encoding="utf-8")
        )

        self.vocab_size = self._tokenizer.get_vocab_size(with_added_tokens=True)
        self.pad_token_id = self._id(metadata["pad_token"])
        self.bos_token_id = self._id(metadata["bos_token"])
        self.eos_token_id = self._id(metadata["eos_token"])
        self.document_end_id = self._id("<|endoftext|>")

    def _id(self, token: str) -> int:
        token_id = self._tokenizer.token_to_id(token)
        if token_id is None:
            raise ValueError(f"Unknown special token {token!r}")
        return token_id

    def encode(self, text: str, *, add_bos: bool = False) -> list[int]:
        return self._tokenizer.encode(text, add_special_tokens=add_bos).ids

    def encode_document(self, text: str) -> list[int]:
        return [*self.encode(text), self.document_end_id]

    def decode(self, ids: list[int], *, skip_special_tokens: bool = False) -> str:
        return self._tokenizer.decode(ids, skip_special_tokens=skip_special_tokens)


def load_tokenizer(config) -> LFMTokenizer:
    project_root = Path(__file__).resolve().parents[1]
    tokenizer = LFMTokenizer(project_root / config.tokenizer.directory)

    if tokenizer.vocab_size != config.model.vocab_size:
        raise ValueError(
            f"Tokenizer vocabulary has {tokenizer.vocab_size} entries, "
            f"but model.vocab_size is {config.model.vocab_size}."
        )

    return tokenizer