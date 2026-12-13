"""Stage π₀.₅ weights and processors with Google's published PaliGemma tokenizer."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from huggingface_hub import snapshot_download
from sentencepiece import SentencePieceProcessor
from transformers import AutoTokenizer, GemmaTokenizer
from transformers.tokenization_utils_base import generate_merges


BASE_REPO = "lerobot/pi05_base"
TOKENIZER_URL = "https://storage.googleapis.com/big_vision/paligemma_tokenizer.model"
TOKENIZER_SHA256 = "8986bb4f423f07f8c7f70d0dbe3526fb2316056c17bae71b1ea975e77a168fc6"


def prepare_tokenizer(path: Path) -> None:
    if path.is_dir():
        AutoTokenizer.from_pretrained(path)
        return

    with urlopen(TOKENIZER_URL, timeout=60) as response:
        model = response.read()
    if hashlib.sha256(model).hexdigest() != TOKENIZER_SHA256:
        raise ValueError("PaliGemma tokenizer download failed the SHA-256 check")

    sentencepiece = SentencePieceProcessor(model_proto=model)
    vocab = {sentencepiece.id_to_piece(index): index for index in range(sentencepiece.get_piece_size())}
    tokenizer = GemmaTokenizer(vocab=vocab, merges=generate_merges(vocab), add_bos_token=True)
    prompt = "Task: sim leader teleop demonstration, State: 0 12 123 255 0 61 37;\nAction: "
    if tokenizer(prompt).input_ids != sentencepiece.encode(prompt, add_bos=True):
        raise ValueError("Converted tokenizer disagrees with SentencePiece on the cube task prompt")

    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temporary:
        staged = Path(temporary) / "tokenizer"
        tokenizer.save_pretrained(staged)
        try:
            staged.rename(path)
        except OSError:
            # Another job may have prepared the shared tokenizer during this download.
            if not path.is_dir():
                raise
    AutoTokenizer.from_pretrained(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--tokenizer", required=True, type=Path)
    args = parser.parse_args()

    tokenizer = args.tokenizer.resolve()
    prepare_tokenizer(tokenizer)
    preprocessor_name = "policy_preprocessor.json"
    files = ["model.safetensors", "config.json", preprocessor_name, "policy_postprocessor.json"]
    snapshot = Path(snapshot_download(BASE_REPO, allow_patterns=files))
    args.output.mkdir()
    for name in files:
        if name != preprocessor_name:
            (args.output / name).symlink_to((snapshot / name).resolve(strict=True))

    preprocessor = json.loads((snapshot / preprocessor_name).read_text())
    tokenizer_step, = (step for step in preprocessor["steps"] if step["registry_name"] == "tokenizer_processor")
    tokenizer_step["config"]["tokenizer_name"] = str(tokenizer)
    (args.output / preprocessor_name).write_text(json.dumps(preprocessor, indent=2) + "\n")
    print(f"Prepared {BASE_REPO} revision {snapshot.name} in {args.output}", flush=True)


if __name__ == "__main__":
    main()
