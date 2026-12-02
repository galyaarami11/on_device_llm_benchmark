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

"""Plotting helpers for the benchmark figures."""
import matplotlib.pyplot as plt
import numpy as np

COLORS = {"local": "#2a78b5", "cloud": "#d9822b"}
ROUTE_COLORS = {"on-device": "#2e9e5b", "hybrid": "#d9b52b",
                "cloud": "#c4473a"}


def _suffix(synthetic):
  return " (synthetic demo data)" if synthetic else ""


def plot_latency_by_task_type(summary_df, synthetic=False, ax=None):
  """Grouped bars: p50 end-to-end latency per task type and backend."""
  ax = ax or plt.gca()
  types = list(dict.fromkeys(summary_df["task_type"]))
  backends = list(dict.fromkeys(summary_df["backend"]))
  width = 0.8 / len(backends)
  x = np.arange(len(types))
  for i, b in enumerate(backends):
    sub = summary_df[summary_df["backend"] == b].set_index("task_type")
    p50 = sub.reindex(types)["total_p50_s"].to_numpy()
    p95 = sub.reindex(types)["total_p95_s"].to_numpy()
    ax.bar(x + i * width, p50, width, label=f"{b} p50",
           color=COLORS.get(b))
    ax.errorbar(x + i * width, p50, yerr=[np.zeros_like(p50), p95 - p50],
                fmt="none", ecolor="#444", capsize=3)
  ax.set_xticks(x + width * (len(backends) - 1) / 2)
  ax.set_xticklabels(types, rotation=20)
  ax.set_ylabel("End-to-end latency (s), whisker = p95")
  ax.set_title("Latency by task type" + _suffix(synthetic))
  ax.legend(frameon=False)
  return ax


def plot_ttft(summary_df, synthetic=False, ax=None):
  """Bars: median time to first token per backend."""
  ax = ax or plt.gca()
  ax.bar(summary_df["backend"], summary_df["ttft_p50_s"],
         color=[COLORS.get(b) for b in summary_df["backend"]])
  ax.set_ylabel("Time to first token, p50 (s)")
  ax.set_title("Responsiveness" + _suffix(synthetic))
  return ax


def plot_quality_vs_cost(summary_df, synthetic=False, ax=None):
  """Scatter: quality against cost per 1k calls, one point per backend."""
  ax = ax or plt.gca()
  for _, row in summary_df.iterrows():
    ax.scatter(row["cost_per_1k_calls_usd"], row["quality"], s=120,
               color=COLORS.get(row["backend"]))
    ax.annotate(row["backend"], (row["cost_per_1k_calls_usd"],
                                 row["quality"]),
                textcoords="offset points", xytext=(8, 4))
  ax.set_xlabel("Cost per 1,000 calls (USD)")
  ax.set_ylabel("Quality (keyword match)")
  ax.set_ylim(0, 1.05)
  ax.set_title("Quality vs cost" + _suffix(synthetic))
  return ax


def plot_routing(classified, synthetic=False, local="local", cloud="cloud",
                 ax=None):
  """Scatter: each task by quality gap and local latency, colored by route."""
  ax = ax or plt.gca()
  for route, color in ROUTE_COLORS.items():
    sub = classified[classified["route"] == route]
    ax.scatter(sub["quality_gap"], sub[f"total_p95_s_{local}"], s=90,
               color=color, label=route)
    for _, row in sub.iterrows():
      ax.annotate(row["task_id"], (row["quality_gap"],
                                   row[f"total_p95_s_{local}"]),
                  textcoords="offset points", xytext=(6, 3), fontsize=8)
  ax.axvline(0, color="#999", lw=0.8)
  ax.set_xlabel(f"Quality gap ({cloud} minus {local})")
  ax.set_ylabel(f"{local} p95 latency (s)")
  ax.set_title("Where each task should run" + _suffix(synthetic))
  ax.legend(frameon=False)
  return ax
