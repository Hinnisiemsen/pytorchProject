"""Title generation inference."""

from __future__ import annotations

import json
import re
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from ml.common.prompt import DEFAULT_TITLES

DEFAULT_MODEL_PATH = "models/malte-title-v1"
DEFAULT_BASE_MODEL = "dbmdz/german-gpt2"
MAX_TITLE_LENGTH = 80


class TitleGenerator:
    def __init__(self, model_path: str = DEFAULT_MODEL_PATH, base_model: str = DEFAULT_BASE_MODEL):
        self.model_path = model_path
        self.base_model = base_model
        self._model = None
        self._tokenizer = None
        self._loaded = False

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def load(self) -> None:
        if self._loaded:
            return

        model_dir = Path(self.model_path)
        adapter_dir = model_dir / "adapter"
        tokenizer_dir = model_dir / "tokenizer"
        config_path = model_dir / "config.json"

        if config_path.exists():
            config = json.loads(config_path.read_text(encoding="utf-8"))
            self.base_model = config.get("base_model", self.base_model)

        if not adapter_dir.exists():
            self._loaded = False
            return

        self._tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_dir if tokenizer_dir.exists() else self.base_model
        )
        if self._tokenizer.pad_token is None:
            self._tokenizer.add_special_tokens({"pad_token": "<|pad|>"})

        base = AutoModelForCausalLM.from_pretrained(self.base_model)
        if base.get_input_embeddings().weight.shape[0] < len(self._tokenizer):
            base.resize_token_embeddings(len(self._tokenizer))
        self._model = PeftModel.from_pretrained(base, adapter_dir)
        self._model.eval()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._model.to(device)
        self._device = device
        eos_id = self._tokenizer.eos_token_id
        if eos_id is None or eos_id >= len(self._tokenizer):
            eos_id = len(self._tokenizer) - 1
        self._eos_token_id = eos_id
        self._loaded = True

    def _fallback_generate(self, prompt: str, num_suggestions: int) -> list[str]:
        """Rule-based fallback when model is not trained yet."""
        templates = [
            "Feierabendrunde mit Tailwind",
            "Sonntagsgravel mit Sidequest Kaffee",
            "Kurze Runde, lange Freude",
            "Gravel und Kaffee, perfekte Kombi",
            "Samstagsrunde durchs Emsland",
            "Montagsreset auf dem Rad",
            "Donnerstagsrunde gegen den Wind",
        ]
        suggestions = []
        for i in range(num_suggestions):
            suggestions.append(templates[i % len(templates)])
        return suggestions

    def _clean_title(self, text: str) -> str:
        text = text.strip().split("\n")[0]
        text = re.sub(r"\s+", " ", text)
        if text.lower().startswith("titel:"):
            text = text[6:].strip()
        if len(text) > MAX_TITLE_LENGTH:
            text = text[: MAX_TITLE_LENGTH - 1].rstrip() + "…"
        return text

    def _is_bad_title(self, title: str) -> bool:
        normalized = title.strip().lower()
        if not normalized or normalized in DEFAULT_TITLES:
            return True
        if len(normalized) < 3:
            return True
        return False

    def generate(
        self,
        prompt: str,
        *,
        num_suggestions: int = 3,
        temperature: float = 0.8,
        top_p: float = 0.9,
        max_new_tokens: int = 32,
    ) -> list[str]:
        if not self._loaded:
            return self._fallback_generate(prompt, num_suggestions)

        suggestions: list[str] = []
        attempts = 0
        max_attempts = num_suggestions * 4

        while len(suggestions) < num_suggestions and attempts < max_attempts:
            attempts += 1
            inputs = self._tokenizer(prompt, return_tensors="pt").to(self._device)
            with torch.no_grad():
                outputs = self._model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=temperature,
                    top_p=top_p,
                    num_return_sequences=1,
                    pad_token_id=self._tokenizer.pad_token_id,
                    eos_token_id=self._eos_token_id,
                )
            generated = self._tokenizer.decode(outputs[0], skip_special_tokens=True)
            if generated.startswith(prompt):
                title = generated[len(prompt) :]
            else:
                title = generated
            cleaned = self._clean_title(title)
            if not self._is_bad_title(cleaned) and cleaned not in suggestions:
                suggestions.append(cleaned)

        if not suggestions:
            return self._fallback_generate(prompt, num_suggestions)
        return suggestions


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL_PATH)
    args = parser.parse_args()

    generator = TitleGenerator(model_path=args.model)
    generator.load()
    for title in generator.generate(args.prompt):
        print(title)


if __name__ == "__main__":
    main()
