#!/usr/bin/env python3
"""Run the determinism experiment.

One row per model call is appended to results/raw/<run>.jsonl and nothing is ever
overwritten, so a run can be stopped and resumed and the log doubles as the
execution record for the qualification protocol.

  python3 src/harness.py --arm local-bs1 --tasks A_seriousness --repeats 20 \
      --cases 25 --minutes 8

Arms are declared in arms.json. Commercial arms read their key from the
environment; no key is ever written to disk or to the log.
"""
import argparse, hashlib, json, os, platform, random, socket, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import tasks as T

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "results" / "raw"
RAW.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------- providers
class Local:
    """Open-weights model served in-process. Batch size, thread count and dtype
    are part of the configuration record because all three can change output."""

    def __init__(self, cfg):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        self.torch = torch
        torch.set_num_threads(cfg.get("threads", 4))
        torch.use_deterministic_algorithms(True, warn_only=True)
        self.batch = cfg.get("batch_size", 1)
        self.model_id = cfg["model"]
        dtype = getattr(torch, cfg.get("dtype", "float32"))
        self.tok = AutoTokenizer.from_pretrained(self.model_id, padding_side="left")
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.mod = AutoModelForCausalLM.from_pretrained(self.model_id, dtype=dtype)
        self.mod.eval()
        self.max_new = cfg.get("max_new_tokens", 6)

    def config(self):
        return {"model": self.model_id, "batch_size": self.batch,
                "threads": self.torch.get_num_threads(),
                "dtype": str(self.mod.dtype), "torch": self.torch.__version__,
                "cpu": platform.processor() or platform.machine(),
                "host": socket.gethostname()}

    def complete(self, prompts):
        """Greedy decoding. Prompts are padded together, so the batch a prompt
        lands in is itself an experimental condition."""
        outs = []
        for i in range(0, len(prompts), self.batch):
            chunk = prompts[i:i + self.batch]
            msgs = [[{"role": "system", "content": T.SYSTEM},
                     {"role": "user", "content": p}] for p in chunk]
            texts = [self.tok.apply_chat_template(m, add_generation_prompt=True,
                                                  tokenize=False) for m in msgs]
            enc = self.tok(texts, return_tensors="pt", padding=True,
                           truncation=True, max_length=4096)
            with self.torch.no_grad():
                gen = self.mod.generate(**enc, max_new_tokens=self.max_new,
                                        do_sample=False,
                                        pad_token_id=self.tok.pad_token_id)
            for j in range(len(chunk)):
                new = gen[j][enc["input_ids"].shape[-1]:]
                outs.append(self.tok.decode(new, skip_special_tokens=True))
        self.metas = [{} for _ in prompts]
        return outs


class HTTPProvider:
    """Anthropic / OpenAI / Google chat completions over HTTPS."""

    def __init__(self, cfg):
        import requests
        self.requests = requests
        self.cfg = cfg
        self.key = os.environ.get(cfg["key_env"], "")
        if not self.key:
            raise SystemExit(f"{cfg['key_env']} is not set; export it and retry")
        self.vendor = cfg["vendor"]
        self.model = cfg["model"]
        self.temperature = cfg.get("temperature", 0.0)
        self.seed = cfg.get("seed")
        self.base = cfg.get("base_url")
        self.reasoning_effort = cfg.get("reasoning_effort")
        self.max_tokens = cfg.get("max_tokens", 16)
        # Parameters the endpoint rejects are dropped once and recorded, so a
        # run never silently proceeds on settings the provider ignored.
        self.dropped = []

    def config(self):
        c = {"vendor": self.vendor, "model": self.model,
             "temperature": self.temperature, "seed": self.seed,
             "max_tokens": self.max_tokens}
        if self.reasoning_effort is not None:
            c["reasoning_effort"] = self.reasoning_effort
        if self.base:
            c["base_url"] = self.base
        if self.dropped:
            c["dropped_parameters"] = sorted(set(self.dropped))
        return c

    def _build(self, prompt):
        """Rebuilt for every attempt, so a parameter dropped after a refusal is
        actually absent from the retry."""
        v, m = self.vendor, self.model
        if v == "anthropic":
            url = (self.base or "https://api.anthropic.com") + "/v1/messages"
            h = {"x-api-key": self.key, "anthropic-version": "2023-06-01",
                 "content-type": "application/json"}
            b = {"model": m, "max_tokens": 16, "temperature": self.temperature,
                 "system": T.SYSTEM,
                 "messages": [{"role": "user", "content": prompt}]}
            pick = lambda j: "".join(p.get("text", "") for p in j["content"])
        elif v == "openai":
            url = (self.base or "https://api.openai.com") + "/v1/chat/completions"
            h = {"Authorization": f"Bearer {self.key}",
                 "content-type": "application/json"}
            b = {"model": m, "max_completion_tokens": self.max_tokens,
                 "messages": [{"role": "system", "content": T.SYSTEM},
                              {"role": "user", "content": prompt}]}
            # Newer OpenAI models accept temperature only with reasoning off, so
            # reasoning_effort is sent first and sampling parameters are dropped
            # if the endpoint refuses them.
            if self.reasoning_effort is not None:
                b["reasoning_effort"] = self.reasoning_effort
            if self.temperature is not None and "temperature" not in self.dropped:
                b["temperature"] = self.temperature
            if self.seed is not None and "seed" not in self.dropped:
                b["seed"] = self.seed
            pick = lambda j: j["choices"][0]["message"]["content"]
        elif v == "google":
            base = self.base or "https://generativelanguage.googleapis.com"
            url = f"{base}/v1beta/models/{m}:generateContent"
            h = {"x-goog-api-key": self.key, "content-type": "application/json"}
            b = {"systemInstruction": {"parts": [{"text": T.SYSTEM}]},
                 "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                 "generationConfig": {"temperature": self.temperature,
                                      "maxOutputTokens": 16}}
            pick = lambda j: "".join(
                p.get("text", "")
                for p in j["candidates"][0]["content"].get("parts", []))
        else:
            raise ValueError(v)
        return url, h, b, pick

    def _one(self, prompt):
        last = None
        for i in range(6):
            url, h, b, pick = self._build(prompt)
            r = self.requests.post(url, headers=h, json=b, timeout=120)
            if r.status_code == 200:
                try:
                    j = r.json()
                except Exception as e:
                    return "", f"unparsed:{e}", {}
                # The version actually served, as the provider reports it. For a
                # model published without a dated snapshot this is the only
                # version evidence there is, so it belongs in the record.
                meta = {"response_model": j.get("model"),
                        "system_fingerprint": j.get("system_fingerprint"),
                        "response_id": j.get("id"),
                        "usage": j.get("usage") or j.get("usageMetadata")}
                try:
                    return pick(j), None, meta
                except Exception as e:                       # refusal, empty parts
                    return "", f"unparsed:{e}", meta
            last = f"{r.status_code}:{r.text[:200]}"
            if r.status_code == 400:
                # "Unsupported parameter: 'temperature' ..." and friends: drop
                # the named parameter, record it, and retry once per parameter.
                low = r.text.lower()
                hit = [p for p in ("temperature", "seed", "top_p")
                       if f"'{p}'" in low and p not in self.dropped
                       and ("unsupported" in low or "not supported" in low)]
                if hit:
                    self.dropped += hit
                    print(f"  endpoint refused {hit}; dropped and retrying",
                          flush=True)
                    continue
            if r.status_code in (408, 429, 500, 502, 503, 529):
                time.sleep(min(2 ** i, 30))
                continue
            break
        return None, last, {}

    def complete(self, prompts):
        out, self.metas = [], []
        for p in prompts:
            txt, err, meta = self._one(p)
            out.append(txt if txt is not None else f"__ERROR__ {err}")
            self.metas.append(meta)
        return out


def make_provider(arm):
    return Local(arm) if arm["type"] == "local" else HTTPProvider(arm)


# ------------------------------------------------------------------ runner
def load_rows(task, n):
    path = ROOT / "data" / "tasks" / f"{task}.jsonl"
    rows = [json.loads(l) for l in open(path)]
    rows.sort(key=lambda r: r["id"])            # deterministic case order
    return rows[:n] if n else rows


def done_keys(path):
    seen = set()
    if path.exists():
        for line in open(path):
            try:
                r = json.loads(line)
            except Exception:
                continue
            # A failed call is not finished work. Leaving it in the done set
            # would make a rerun skip it and let analyze.py score the error as
            # an invalid output, which is an acceptance criterion in its own
            # right. Error rows are therefore retried and overwritten by key.
            if str(r.get("raw", "")).startswith("__ERROR__"):
                continue
            seen.add((r["task"], r["case_id"], r["arm"], r["repeat"]))
    return seen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--arms", default=str(ROOT / "arms.json"))
    ap.add_argument("--tasks", nargs="*", default=list(T.TASKS))
    ap.add_argument("--cases", type=int, default=25)
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--minutes", type=float, default=0, help="stop after N minutes")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    arms = json.load(open(a.arms))
    if a.arm not in arms:
        raise SystemExit(f"unknown arm {a.arm}; have {list(arms)}")
    arm = arms[a.arm]
    out = Path(a.out or (RAW / f"{a.arm}.jsonl"))
    out.parent.mkdir(parents=True, exist_ok=True)

    work = []
    for task in a.tasks:
        for row in load_rows(task, a.cases):
            for rep in range(a.repeats):
                work.append((task, row, rep))
    seen = done_keys(out)
    work = [w for w in work if (w[0], w[1]["id"], a.arm, w[2]) not in seen]
    print(f"arm={a.arm} pending={len(work)} (already logged {len(seen)})", flush=True)
    if not work:
        return

    prov = make_provider(arm)
    cfg = prov.config()
    print("config:", json.dumps(cfg), flush=True)

    # Interleave repeats so a stop mid-run leaves every case with a similar
    # number of observations rather than finishing case 1 and never reaching 25.
    work.sort(key=lambda w: (w[2], w[0], w[1]["id"]))

    t0 = time.time()
    batch = arm.get("batch_size", 1) if arm["type"] == "local" else 1
    f = open(out, "a")
    n = 0
    for i in range(0, len(work), batch):
        if a.minutes and (time.time() - t0) / 60 > a.minutes:
            print(f"time limit reached after {n} calls", flush=True)
            break
        chunk = work[i:i + batch]
        prompts = [T.render(t, r) for t, r, _ in chunk]
        c0 = time.time()
        outs = prov.complete(prompts)
        metas = getattr(prov, "metas", None) or [{}] * len(chunk)
        dt = (time.time() - c0) / len(chunk)
        for (task, row, rep), raw, meta in zip(chunk, outs, metas):
            f.write(json.dumps({
                "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "arm": a.arm, "task": task, "case_id": row["id"],
                "source_id": row["source_id"], "repeat": rep,
                "batch_size": batch,
                "prompt_sha256": hashlib.sha256(
                    T.render(task, row).encode()).hexdigest()[:16],
                "raw": raw,
                "decision": T.parse(task, raw),
                "reference": row["reference"],
                "latency_s": round(dt, 3),
                "config": cfg,
                "response": {k: v for k, v in (meta or {}).items() if v is not None},
            }, sort_keys=True) + "\n")
            n += 1
        f.flush()
        if n % 100 < batch:
            el = time.time() - t0
            print(f"  {n}/{len(work)} calls, {el:.0f}s, {el/max(n,1):.2f}s/call",
                  flush=True)
    f.close()
    print(f"wrote {n} calls to {out}", flush=True)


if __name__ == "__main__":
    main()
