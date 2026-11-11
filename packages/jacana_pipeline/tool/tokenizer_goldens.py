"""
Regenerates the tokenizer conformance fixtures.

Downloads each reference tokenizer.json into test/.fixtures/tokenizers/ (not
committed — the files are several MB each) and writes what the Hugging Face
`tokenizers` library produces for a set of texts to
test/goldens/tokenizers.json (committed). The Dart tokenizer must reproduce
those IDs exactly; test/tokenizer_test.dart checks it for every fixture that
is present.

    pip install tokenizers huggingface_hub
    python tool/tokenizer_goldens.py
"""
import json
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "test" / ".fixtures" / "tokenizers"
GOLDENS = ROOT / "test" / "goldens" / "tokenizers.json"

# name -> repo. One per tokenizer family the engine supports.
REPOS = {
    "gpt2": "openai-community/gpt2",                      # byte-level BPE
    "distilroberta": "distilbert/distilroberta-base",     # byte-level BPE + <s> </s>
    "bert-uncased": "google-bert/bert-base-uncased",      # WordPiece, lowercasing
    "bert-cased": "google-bert/bert-base-cased",          # WordPiece, cased
    "t5-small": "google-t5/t5-small",                     # Unigram (SentencePiece)
    "albert": "albert/albert-base-v2",                    # Unigram + lowercasing
    "tinyllama": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",    # Llama BPE with byte fallback
    "smollm2": "HuggingFaceTB/SmolLM2-135M-Instruct",     # byte-level BPE + chat tokens
    "qwen2.5": "Qwen/Qwen2.5-0.5B-Instruct",              # byte-level BPE + many added tokens
    "clip": "openai/clip-vit-base-patch32",               # BPE with end-of-word suffix
}

TEXTS = [
    "Hello world!",
    "The quick brown fox jumps over the lazy dog.",
    "  leading and  double  spaces ",
    "It's a test - don't panic: I'll say we've done it.",
    "café naïve façade Ångström",
    "UPPER lower MiXeD CamelCase snake_case",
    "Numbers 12345 and 3.14159, prices $9.99 (50% off)!",
    "line one\nline two\ttabbed",
    "日本語のテキスト and 中文",
    "emoji 🙂 and symbols ©®™",
    "supercalifragilisticexpialidocious antidisestablishmentarianism",
    "What is the capital of France?",
]


def main():
    goldens = {}
    for name, repo in REPOS.items():
        target = FIXTURES / name / "tokenizer.json"
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(hf_hub_download(repo, "tokenizer.json"), target)
        tokenizer = Tokenizer.from_file(str(target))
        tokenizer.no_padding()
        tokenizer.no_truncation()
        special = [t for t in ("<|endoftext|>", "</s>", "[SEP]", "<|im_end|>") if tokenizer.token_to_id(t) is not None]
        texts = TEXTS + [f"before {special[0]} after"] if special else TEXTS
        cases = []
        for text in texts:
            plain = tokenizer.encode(text, add_special_tokens=False).ids
            with_special = tokenizer.encode(text, add_special_tokens=True).ids
            cases.append({
                "text": text,
                "ids": plain,
                "ids_with_special": with_special,
                "decoded": tokenizer.decode(with_special, skip_special_tokens=True),
                "decoded_raw": tokenizer.decode(plain, skip_special_tokens=False),
            })
        goldens[name] = {"repo": repo, "cases": cases}
        print(f"{name:14} {repo:42} {len(cases)} cases")
    GOLDENS.write_text(json.dumps(goldens, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {GOLDENS}")


if __name__ == "__main__":
    main()
