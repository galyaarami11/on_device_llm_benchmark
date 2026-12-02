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

"""Latency, throughput, quality and cost scores."""
import numpy as np
import pandas as pd


def quality_score(text, expected):
  """Fraction of expected keywords found in the output (0.0 to 1.0).

  A deliberately simple, transparent check. Numbers are compared with
  thousands separators removed, so "13,482" matches "13482".
  """
  if not expected:
    return np.nan
  norm = (text or "").lower().replace(",", "")
  hits = sum(1 for k in expected if k.lower().replace(",", "") in norm)
  return hits / len(expected)


def to_frame(rows):
  """Results rows -> DataFrame with per-call quality and throughput."""
  df = pd.DataFrame(rows)
  df["quality"] = [quality_score(t, e) for t, e in zip(df["text"],
                                                       df["expected"])]
  gen_time = df["total_s"] - df["ttft_s"]
  df["tokens_per_s"] = np.where(gen_time > 0,
                                df["output_tokens"] / gen_time, np.nan)
  return df


def call_cost(df, prices):
  """USD cost per call.

  Args:
    df: frame from to_frame.
    prices: dict backend -> {"input": usd_per_mtok, "output": usd_per_mtok}.
      Backends missing from the dict (for example the local model) cost 0.
  """
  cost = np.zeros(len(df))
  for backend, p in prices.items():
    mask = (df["backend"] == backend).to_numpy()
    cost[mask] = (df.loc[mask, "input_tokens"].fillna(0) * p["input"] +
                  df.loc[mask, "output_tokens"].fillna(0) * p["output"]) / 1e6
  return cost


def summary(df, by=("backend",), prices=None):
  """Latency percentiles, throughput, quality and cost per group."""
  df = df[df["error"].isna()].copy()
  if prices is not None:
    df["cost_usd"] = call_cost(df, prices)
  agg = {
      "calls": ("task_id", "size"),
      "ttft_p50_s": ("ttft_s", "median"),
      "ttft_p95_s": ("ttft_s", lambda x: np.nanpercentile(x, 95)),
      "total_p50_s": ("total_s", "median"),
      "total_p95_s": ("total_s", lambda x: np.nanpercentile(x, 95)),
      "tokens_per_s": ("tokens_per_s", "median"),
      "quality": ("quality", "mean"),
  }
  if prices is not None:
    agg["cost_per_1k_calls_usd"] = ("cost_usd", lambda x: 1000 * x.mean())
  return df.groupby(list(by)).agg(**agg).reset_index()


def task_table(df, local="local", cloud="cloud"):
  """One row per task with local vs cloud quality and latency side by side."""
  df = df[df["error"].isna()]
  per = df.groupby(["task_id", "task_type", "backend"]).agg(
      quality=("quality", "mean"),
      total_p95_s=("total_s", lambda x: np.nanpercentile(x, 95)),
  ).reset_index()
  wide = per.pivot_table(index=["task_id", "task_type"], columns="backend",
                         values=["quality", "total_p95_s"])
  wide.columns = [f"{metric}_{backend}" for metric, backend in wide.columns]
  wide = wide.reset_index()
  wide["quality_gap"] = wide[f"quality_{cloud}"] - wide[f"quality_{local}"]
  return wide
