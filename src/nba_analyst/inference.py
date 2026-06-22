"""Model client used by serving, eval, and the compare tool.

Three backends:
  - "hf"     : local transformers + optional PEFT LoRA adapter (production/training).
  - "openai" : any OpenAI-compatible endpoint (e.g. a vLLM server hosting the model).
  - "stub"   : no model required. A deterministic, stat-sheet-grounded generator
               so the API/demo/eval pipeline are fully runnable offline. The stub
               has a `style` ("base"|"tuned") so the eval suite can demonstrate a
               believable before/after without a GPU. Real numbers come from "hf".
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

from .config import settings
from .training.prompts import render_prompt


@dataclass
class GenResult:
    text: str
    backend: str
    model: str


class ModelClient:
    def __init__(
        self,
        backend: str | None = None,
        base_model: str | None = None,
        adapter_path: str | None = None,
        style: str = "tuned",
    ):
        self.backend = backend or settings.backend
        self.base_model = base_model or settings.base_model
        self.adapter_path = adapter_path if adapter_path is not None else settings.adapter_path
        self.style = style
        self._hf = None

    # -- public API -------------------------------------------------------
    def generate(self, messages: list[dict], max_new_tokens: int | None = None) -> GenResult:
        mnt = max_new_tokens or settings.max_new_tokens
        if self.backend == "hf":
            return self._generate_hf(messages, mnt)
        if self.backend == "openai":
            return self._generate_openai(messages, mnt)
        return self._generate_stub(messages)

    # -- HF transformers --------------------------------------------------
    def _load_hf(self):
        if self._hf is not None:
            return self._hf
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(self.base_model)
        model = AutoModelForCausalLM.from_pretrained(
            self.base_model, torch_dtype="auto", device_map="auto"
        )
        if self.adapter_path:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, self.adapter_path)
            model = model.merge_and_unload()
        model.eval()
        self._hf = (model, tok, torch)
        return self._hf

    def _generate_hf(self, messages, max_new_tokens) -> GenResult:
        model, tok, torch = self._load_hf()
        prompt = render_prompt(messages, tokenizer=tok, add_generation_prompt=True)
        inputs = tok(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=settings.temperature > 0,
                temperature=max(settings.temperature, 1e-5),
                top_p=0.9,
                pad_token_id=tok.eos_token_id,
            )
        text = tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        model_name = f"{self.base_model}+{self.adapter_path}" if self.adapter_path else self.base_model
        return GenResult(text.strip(), "hf", model_name)

    # -- OpenAI-compatible ------------------------------------------------
    def _generate_openai(self, messages, max_new_tokens) -> GenResult:
        from . import clients

        text = clients.chat(
            messages, model=self.base_model, temperature=settings.temperature,
            max_tokens=max_new_tokens,
        )
        return GenResult(text.strip(), "openai", self.base_model)

    # -- Stub (offline, grounded) ----------------------------------------
    def _generate_stub(self, messages) -> GenResult:
        user = next((m["content"] for m in messages if m["role"] == "user"), "")
        text = _stub_analysis(user, style=self.style)
        return GenResult(text, "stub", f"stub:{self.style}")


@lru_cache
def get_default_client() -> ModelClient:
    return ModelClient()


# ---------------------------------------------------------------------------
# Stub generator: parses the stat sheet and writes grounded analysis.
# ---------------------------------------------------------------------------

def _parse_sheet(text: str) -> dict:
    info: dict = {"players": []}
    m = re.search(r"Final:\s*([A-Z]{2,3})\s+(\d+)\s*-\s*(\d+)\s*([A-Z]{2,3})", text)
    if m:
        a, ap, bp, b = m.group(1), int(m.group(2)), int(m.group(3)), m.group(4)
        info["home"], info["home_pts"] = a, ap
        info["away"], info["away_pts"] = b, bp
        info["winner"] = a if ap > bp else b
        info["loser"] = b if ap > bp else a
        info["margin"] = abs(ap - bp)
    for pm in re.finditer(r"-\s*([A-Za-z .'-]+?)\s*\(([A-Z]{2,3})\):\s*(\d+)\s*pts,\s*(\d+)\s*reb,\s*(\d+)\s*ast", text):
        info["players"].append(
            {"name": pm.group(1).strip(), "team": pm.group(2), "pts": int(pm.group(3)),
             "reb": int(pm.group(4)), "ast": int(pm.group(5))}
        )
    return info


def _stub_analysis(user_prompt: str, style: str = "tuned") -> str:
    info = _parse_sheet(user_prompt)
    players = info.get("players", [])

    if "winner" not in info:
        # Player comparison or unparseable: respond generically but safely.
        return (
            "Both players have been productive. Based on the per-game averages provided, "
            "the more efficient, higher-volume scorer holds a slight edge, though both "
            "contribute meaningfully across the box score."
        )

    top = max(players, key=lambda p: p["pts"]) if players else None

    if style == "base":
        # Simulates an UN-tuned model: vaguer, less grounded, occasionally drifts
        # from the exact numbers (useful to show the eval suite catching it).
        approx = (top["pts"] + 3) if top else 0  # intentionally imprecise
        lead = (
            f"It was a competitive NBA matchup. {info['winner']} came out on top in a hard-fought game. "
        )
        star = f"Their star had a big night with around {approx} points. " if top else ""
        return (
            lead + star +
            "Both teams competed hard and it was an entertaining contest that came down to execution "
            "in the closing minutes."
        )

    # style == "tuned": tightly grounded in the sheet.
    parts = [
        f"{info['winner']} defeated {info['loser']} {max(info['home_pts'], info['away_pts'])}-"
        f"{min(info['home_pts'], info['away_pts'])}"
        + (f", a {info['margin']}-point result." if info["margin"] else ".")
    ]
    if top:
        parts.append(
            f" {top['name']} led the way with {top['pts']} points, {top['reb']} rebounds, "
            f"and {top['ast']} assists."
        )
    if len(players) > 1:
        second = sorted(players, key=lambda p: p["pts"], reverse=True)[1]
        parts.append(
            f" {second['name']} chipped in {second['pts']} points to support the effort."
        )
    parts.append(
        f" The margin reflects {info['winner']}'s control of the game, and they carry momentum forward."
    )
    return "".join(parts)
