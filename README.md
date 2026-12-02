# The On-Device LLM Benchmark

The On-Device LLM Benchmark measures when a small language model running on
local hardware is good enough to replace a cloud model. It sends the same
prompts to a local model (served by Ollama) and a cloud model (served by the
Anthropic Messages API), then compares time to first token, end-to-end
latency, generation speed, answer quality and cost per 1,000 calls.

The prompts reflect on-device product surfaces: voice commands for a phone or
car, intent and sentiment classification, extraction from booking messages
and vehicle logs, notification summaries, and multi-step reasoning. Each
prompt is a unit of the benchmark, and each unit is classified as
**on-device**, **hybrid** (local first, cloud fallback) or **cloud**, which is
the routing decision an on-device AI team makes for every feature.

```
 prompts (dataset.py)
        |
        +--> local model  (Ollama /api/generate, streaming) --+
        |                                                     |--> results.jsonl
        +--> cloud model  (Anthropic /v1/messages, streaming) -+
                                                              |
              scores.py: TTFT, p50/p95 latency, tokens/s, quality, cost
                                                              |
          classify_units.py: on-device | hybrid | cloud per task + savings
                                                              |
                        plot_utils.py --> figure_1, figure_2
```

The notebooks run out of the box on synthetic demo data (clearly labelled on
every plot). Set `USE_DEMO_DATA = False` to measure your own hardware.

## Usage

We provide one Colab notebook to reproduce each figure:

* [Figure 1](https://colab.research.google.com/github/galyaarami11/on_device_llm_benchmark/blob/main/figure_1.ipynb): latency, throughput, quality and cost of the local model against the cloud model. [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/galyaarami11/on_device_llm_benchmark/blob/main/figure_1.ipynb)

* [Figure 2](https://colab.research.google.com/github/galyaarami11/on_device_llm_benchmark/blob/main/figure_2.ipynb): classifying each task as on-device, hybrid or cloud, and the cloud spend that routing saves. [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/galyaarami11/on_device_llm_benchmark/blob/main/figure_2.ipynb)

To measure real numbers on your own machine:

```bash
pip install -r requirements.txt
ollama pull llama3.2:3b
export ANTHROPIC_API_KEY=...
jupyter notebook figure_1.ipynb   # then set USE_DEMO_DATA = False
```

Add your own prompts by passing a JSONL file to `dataset.load_prompts(path)`,
one object per line with `task_id`, `task_type`, `prompt` and `expected`.

## References

[1] Ollama API: generate a completion. https://github.com/ollama/ollama/blob/main/docs/api.md

[2] Anthropic Messages API, streaming. https://docs.claude.com/en/api/messages-streaming

## Disclaimer

Copyright 2026 Galya Harutyunyan

All software is licensed under the Apache License, Version 2.0 (Apache 2.0); you may not use this file except in compliance with the License. You may obtain a copy of the Apache 2.0 license at: https://www.apache.org/licenses/LICENSE-2.0

All other materials are licensed under the Creative Commons Attribution 4.0 International License (CC-BY).  You may obtain a copy of the CC-BY license at: https://creativecommons.org/licenses/by/4.0/legalcode

Unless required by applicable law or agreed to in writing, all software and materials distributed here under the Apache 2.0 or CC-BY licenses are distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the licenses for the specific language governing permissions and limitations under the licenses.

Synthetic demo results are simulated and are not measurements of any model.
