# Copyright 2026 Galya Harutyunyan
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Prompt set, model backends and benchmark results.

A benchmark run sends every prompt to every backend (a local model served by
Ollama, a cloud model served by the Anthropic Messages API) and records one
row per call: time to first token, total time, token counts and the output.
"""
import json
import os
import time

import numpy as np
import requests

# Each prompt is a "unit" of the benchmark. `expected` holds the keywords a
# correct answer must contain (case-insensitive); see scores.quality_score.
PROMPTS = [
    # Short commands: the classic on-device case (phone, car, wearable).
    {"task_id": "cmd_timer", "task_type": "command",
     "prompt": "Convert to JSON with keys action and minutes: "
               "'set a timer for 12 minutes'. Reply with JSON only.",
     "expected": ["timer", "12"]},
    {"task_id": "cmd_nav", "task_type": "command",
     "prompt": "Convert to JSON with keys action and destination: "
               "'navigate to the nearest charging station'. JSON only.",
     "expected": ["navigat", "charging"]},
    {"task_id": "cmd_climate", "task_type": "command",
     "prompt": "Convert to JSON with keys action, zone and temperature_c: "
               "'make the driver side 21 degrees'. JSON only.",
     "expected": ["driver", "21"]},
    # Classification.
    {"task_id": "cls_review", "task_type": "classification",
     "prompt": "Classify the sentiment of this app review as positive, "
               "negative or neutral. One word. Review: 'Battery drains twice "
               "as fast since the update, uninstalling.'",
     "expected": ["negative"]},
    {"task_id": "cls_intent", "task_type": "classification",
     "prompt": "Which intent is this: play_music, call_contact or "
               "send_message? One label. 'text Diana that I am running late'",
     "expected": ["send_message"]},
    # Extraction.
    {"task_id": "ext_booking", "task_type": "extraction",
     "prompt": "Extract the check-in date and number of guests as JSON from: "
               "'Hi, booking for 3 adults arriving March 14, leaving the 17th.'",
     "expected": ["march 14", "3"]},
    {"task_id": "ext_signal", "task_type": "extraction",
     "prompt": "From this vehicle log line, return only the battery state of "
               "charge as a number: 'ts=1712 speed=64kph soc=0.37 temp=31C'",
     "expected": ["0.37"]},
    # Summarization.
    {"task_id": "sum_notif", "task_type": "summarization",
     "prompt": "Summarize these notifications in one sentence: 'Flight UA 845 "
               "delayed 40 min. Gate changed to B12. Boarding now 18:25.'",
     "expected": ["delay", "b12"]},
    {"task_id": "sum_email", "task_type": "summarization",
     "prompt": "Summarize in one sentence: 'Team, the Q3 launch moves from "
               "Sept 9 to Sept 23 because certification needs two more weeks. "
               "Marketing assets stay on schedule.'",
     "expected": ["sept 23", "certification"]},
    # Multi-step reasoning: where small local models usually fall behind.
    {"task_id": "rsn_range", "task_type": "reasoning",
     "prompt": "An EV has 62% battery, uses 18% per 100 km, and must arrive "
               "with at least 10%. How many km can it drive? Round down to a "
               "whole km and give the number.",
     "expected": ["288"]},
    {"task_id": "rsn_schedule", "task_type": "reasoning",
     "prompt": "Meetings at 9:00 (60 min), 10:30 (30 min), 11:15 (45 min). "
               "What is the longest free gap between 9:00 and 12:00, in "
               "minutes? Answer with the number.",
     "expected": ["30"]},
    {"task_id": "rsn_currency", "task_type": "reasoning",
     "prompt": "A hotel costs 4,200 THB per night for 3 nights plus a 7% tax. "
               "What is the total in THB? Give the number.",
     "expected": ["13482"]},
]

TASK_TYPES = ["command", "classification", "extraction", "summarization",
              "reasoning"]


def load_prompts(path=None):
  """Returns the default prompt set, or prompts from a JSONL file."""
  if path is None:
    return list(PROMPTS)
  with open(path) as f:
    return [json.loads(line) for line in f if line.strip()]


def run_ollama(prompt, model="llama3.2:3b", host="http://localhost:11434",
               max_tokens=256, timeout=300):
  """Calls a local model through Ollama's streaming /api/generate endpoint."""
  start = time.perf_counter()
  ttft = None
  chunks = []
  final = {}
  body = {"model": model, "prompt": prompt, "stream": True,
          "options": {"num_predict": max_tokens, "temperature": 0}}
  with requests.post(f"{host}/api/generate", json=body, stream=True,
                     timeout=timeout) as r:
    r.raise_for_status()
    for line in r.iter_lines():
      if not line:
        continue
      event = json.loads(line)
      if event.get("response"):
        if ttft is None:
          ttft = time.perf_counter() - start
        chunks.append(event["response"])
      if event.get("done"):
        final = event
  total = time.perf_counter() - start
  return {"text": "".join(chunks), "ttft_s": ttft, "total_s": total,
          "input_tokens": final.get("prompt_eval_count"),
          "output_tokens": final.get("eval_count")}


def run_anthropic(prompt, model="claude-haiku-5-5", api_key=None,
                  max_tokens=256, timeout=300):
  """Calls a cloud model through the Anthropic Messages API (streaming)."""
  api_key = api_key or os.environ["ANTHROPIC_API_KEY"]
  headers = {"x-api-key": api_key, "anthropic-version": "2023-06-01",
             "content-type": "application/json"}
  body = {"model": model, "max_tokens": max_tokens, "temperature": 0,
          "stream": True,
          "messages": [{"role": "user", "content": prompt}]}
  start = time.perf_counter()
  ttft = None
  chunks = []
  input_tokens = output_tokens = None
  with requests.post("https://api.anthropic.com/v1/messages", json=body,
                     headers=headers, stream=True, timeout=timeout) as r:
    r.raise_for_status()
    for line in r.iter_lines(decode_unicode=True):
      if not line or not line.startswith("data:"):
        continue
      event = json.loads(line[len("data:"):].strip())
      kind = event.get("type")
      if kind == "message_start":
        input_tokens = event["message"]["usage"].get("input_tokens")
      elif kind == "content_block_delta":
        text = event["delta"].get("text", "")
        if text and ttft is None:
          ttft = time.perf_counter() - start
        chunks.append(text)
      elif kind == "message_delta":
        output_tokens = event.get("usage", {}).get("output_tokens")
  total = time.perf_counter() - start
  return {"text": "".join(chunks), "ttft_s": ttft, "total_s": total,
          "input_tokens": input_tokens, "output_tokens": output_tokens}


def default_backends(local_model="llama3.2:3b", cloud_model="claude-haiku-5-5"):
  """Returns the two backends compared by default: one local, one cloud."""
  return {
      "local": {"model": local_model,
                "call": lambda p: run_ollama(p, model=local_model)},
      "cloud": {"model": cloud_model,
                "call": lambda p: run_anthropic(p, model=cloud_model)},
  }


def run_benchmark(prompts, backends, repeats=3, warmup=True, verbose=True):
  """Runs every prompt on every backend `repeats` times.

  Args:
    prompts: list of prompt dicts (see PROMPTS).
    backends: dict name -> {"model": str, "call": fn(prompt) -> dict}.
    repeats: calls per prompt per backend, used for latency percentiles.
    warmup: send one untimed call per backend first, so model loading time
      is not counted as latency.
    verbose: print progress.

  Returns:
    List of result rows (dicts), one per call.
  """
  rows = []
  for name, backend in backends.items():
    if warmup:
      try:
        backend["call"]("Say OK.")
      except Exception as e:  # pylint: disable=broad-except
        print(f"[{name}] warmup failed: {e}")
    for p in prompts:
      for rep in range(repeats):
        row = {"backend": name, "model": backend["model"],
               "task_id": p["task_id"], "task_type": p["task_type"],
               "expected": p["expected"], "repeat": rep, "synthetic": False}
        try:
          row.update(backend["call"](p["prompt"]))
          row["error"] = None
        except Exception as e:  # pylint: disable=broad-except
          row.update({"text": "", "ttft_s": None, "total_s": None,
                      "input_tokens": None, "output_tokens": None,
                      "error": str(e)})
        rows.append(row)
        if verbose:
          status = row["error"] or f"{row['total_s']:.2f}s"
          print(f"[{name}] {p['task_id']} #{rep}: {status}")
  return rows


def save_results(rows, path):
  with open(path, "w") as f:
    for row in rows:
      f.write(json.dumps(row) + "\n")


def load_results(path):
  with open(path) as f:
    return [json.loads(line) for line in f if line.strip()]


def load_example_results(repeats=5, seed=0):
  """Returns SYNTHETIC results so the notebooks run with no model or API key.

  The numbers are simulated, not measured. Every row is marked
  synthetic=True and the plots say so. Run the benchmark on your own
  hardware to get real numbers.
  """
  rng = np.random.default_rng(seed)
  # (time to first token s, tokens per second) per backend.
  speed = {"local": (0.12, 28.0), "cloud": (0.55, 85.0)}
  # Probability of a correct answer per task type and backend.
  accuracy = {
      "command": {"local": 0.95, "cloud": 0.99},
      "classification": {"local": 0.93, "cloud": 0.98},
      "extraction": {"local": 0.88, "cloud": 0.97},
      "summarization": {"local": 0.80, "cloud": 0.95},
      "reasoning": {"local": 0.45, "cloud": 0.90},
  }
  out_len = {"command": 20, "classification": 3, "extraction": 25,
             "summarization": 35, "reasoning": 90}
  models = {"local": "llama3.2:3b (simulated)",
            "cloud": "claude-haiku-5-5 (simulated)"}
  rows = []
  for name in ["local", "cloud"]:
    ttft_mean, tps = speed[name]
    for p in PROMPTS:
      for rep in range(repeats):
        ttft = float(rng.lognormal(np.log(ttft_mean), 0.35))
        n_out = int(max(1, rng.normal(out_len[p["task_type"]], 4)))
        total = ttft + n_out / float(rng.normal(tps, tps * 0.1))
        correct = rng.random() < accuracy[p["task_type"]][name]
        text = " ".join(p["expected"]) if correct else "unsure"
        rows.append({
            "backend": name, "model": models[name],
            "task_id": p["task_id"], "task_type": p["task_type"],
            "expected": p["expected"], "repeat": rep, "synthetic": True,
            "text": text, "ttft_s": ttft, "total_s": total,
            "input_tokens": len(p["prompt"]) // 4, "output_tokens": n_out,
            "error": None})
  return rows


def description(rows):
  """One-paragraph description of a results set."""
  backends = sorted({(r["backend"], r["model"]) for r in rows})
  tasks = sorted({r["task_id"] for r in rows})
  errors = sum(1 for r in rows if r.get("error"))
  synthetic = any(r.get("synthetic") for r in rows)
  lines = [f"{len(rows)} calls, {len(tasks)} prompts, {errors} errors."]
  lines += [f"  {b}: {m}" for b, m in backends]
  if synthetic:
    lines.append("  NOTE: synthetic demo data, not measured.")
  return "\n".join(lines)
