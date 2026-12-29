"""Is LatentMAS with 0 latent steps the same as one long concatenated prompt?

Three ways to give the last agent (judger) its input, using LatentMAS's own sequential prompts:
  chain   planner -> critic -> refiner each prefill on top of the previous cache, judger continues on it (m = 0, cache kept)
  concat  the same token ids in one prompt, one prefill, no cache passed between agents
  alone   judger prompt only: what the released code does at --latent_steps 0, because it then drops the cache
Compares the judger's next-token distribution at every judger prompt position.
"""
import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party/LatentMAS"))
from prompts import build_agent_message_sequential_latent_mas as build  # noqa: E402

QUESTIONS = [
    "A shop sells pens at 3 dollars each and notebooks at 5 dollars each. Tom buys 4 pens and 6 notebooks. How much does he pay?",
    "A train travels 180 km in 2.5 hours. How far does it travel in 4 hours at the same speed?",
    "Find the remainder when 7^100 is divided by 13.",
    "How many positive divisors does 360 have?",
    "Anna is twice as old as Ben. In 6 years the sum of their ages will be 48. How old is Anna now?",
]
ROLES = ["planner", "critic", "refiner", "judger"]


def compare(p, q):
    lp, lq = p.double().log_softmax(-1), q.double().log_softmax(-1)
    return {
        "max_abs_logit_diff": (p - q).abs().max().item(),
        "mean_kl": (lp.exp() * (lp - lq)).sum(-1).mean().item(),
        "top1_agree": (p.argmax(-1) == q.argmax(-1)).float().mean().item(),
        "last_position_top1_agree": bool(p[-1].argmax() == q[-1].argmax()),
    }


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--loops", type=int, default=4)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=getattr(torch, a.dtype), trust_remote_code=True)
    model = model.cuda().eval()
    model.config.total_ut_steps = model.model.total_ut_steps = a.loops
    # transformers 4.54 made key_cache / value_cache read-only properties of Cache; Ouro's cache assigns them.
    ouro_cache = sys.modules[type(model).__module__].UniversalTransformerCache
    ouro_cache.key_cache = ouro_cache.value_cache = None
    # The prompts assert a Qwen name; the wording itself does not depend on the model.
    margs = SimpleNamespace(model_name="qwen", task="gsm8k")
    rows = []
    for q in QUESTIONS:
        ids = [
            tok(tok.apply_chat_template(build(r, q, method="latent_mas", args=margs), tokenize=False,
                                        add_generation_prompt=True),
                add_special_tokens=False, return_tensors="pt").input_ids.cuda()
            for r in ROLES
        ]
        n = ids[-1].shape[1]
        cache = None
        for x in ids:
            out = model(input_ids=x, past_key_values=cache, use_cache=True)
            cache = out.past_key_values
        chain = out.logits[0].float()
        concat = model(input_ids=torch.cat(ids, 1), use_cache=False).logits[0, -n:].float()
        alone = model(input_ids=ids[-1], use_cache=False).logits[0].float()
        rows.append({
            "tokens": [x.shape[1] for x in ids], "cached": cache.get_seq_length(), "cache_slots": len(cache.key_cache),
            "chain_vs_concat": compare(chain, concat), "chain_vs_alone": compare(chain, alone),
        })
        print(json.dumps(rows[-1]), flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"model": a.model, "dtype": a.dtype, "loops": a.loops, "rows": rows}, indent=1) + "\n")


if __name__ == "__main__":
    main()
