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

"""Classifies each benchmark unit (task) as on-device, hybrid or cloud.

The rule is the product decision an on-device AI team makes for every
feature: run it locally when the local model is close enough in quality and
fast enough for the experience; otherwise escalate to the cloud.
"""
import numpy as np

ON_DEVICE = "on-device"
HYBRID = "hybrid"
CLOUD = "cloud"


def classify(task_table, max_quality_gap=0.10, hybrid_quality_gap=0.25,
             latency_budget_s=1.5, local="local"):
  """Adds a `route` and a `reason` column to scores.task_table output.

  Args:
    task_table: frame from scores.task_table.
    max_quality_gap: largest cloud-minus-local quality gap that still runs
      fully on-device.
    hybrid_quality_gap: largest gap where local-first with cloud fallback
      makes sense.
    latency_budget_s: p95 end-to-end latency the experience can tolerate.
    local: name of the local backend.

  Returns:
    Copy of task_table with route and reason columns.
  """
  out = task_table.copy()
  routes, reasons = [], []
  for _, row in out.iterrows():
    gap = row["quality_gap"]
    p95 = row[f"total_p95_s_{local}"]
    fast = p95 <= latency_budget_s
    if gap <= max_quality_gap and fast:
      routes.append(ON_DEVICE)
      reasons.append(f"gap {gap:+.2f}, local p95 {p95:.2f}s within budget")
    elif gap <= hybrid_quality_gap:
      routes.append(HYBRID)
      reasons.append(f"gap {gap:+.2f}: local first, cloud fallback")
    else:
      routes.append(CLOUD)
      reasons.append(f"gap {gap:+.2f} too large for local")
    if not fast and gap <= max_quality_gap:
      reasons[-1] = f"quality ok but local p95 {p95:.2f}s over budget"
  out["route"] = routes
  out["reason"] = reasons
  return out


def routing_savings(df, classified, prices, cloud="cloud",
                    hybrid_fallback_rate=0.3):
  """Estimated share of cloud spend saved by routing tasks per `classified`.

  Args:
    df: per-call frame from scores.to_frame.
    classified: frame from classify.
    prices: same dict as scores.call_cost.
    cloud: name of the cloud backend.
    hybrid_fallback_rate: assumed share of hybrid calls that still escalate.

  Returns:
    dict with all-cloud cost, routed cost and the saved fraction (per 1k
    calls of the task mix).
  """
  from . import scores  # pylint: disable=g-import-not-at-top
  cloud_df = df[(df["backend"] == cloud) & df["error"].isna()].copy()
  cloud_df["cost_usd"] = scores.call_cost(cloud_df, prices)
  per_task = cloud_df.groupby("task_id")["cost_usd"].mean()
  share = {ON_DEVICE: 0.0, HYBRID: hybrid_fallback_rate, CLOUD: 1.0}
  routed = classified.set_index("task_id")["route"].map(share)
  all_cloud = 1000 * per_task.mean()
  with_routing = 1000 * float(np.mean(per_task * routed.reindex(
      per_task.index)))
  return {"all_cloud_per_1k_usd": all_cloud,
          "routed_per_1k_usd": with_routing,
          "saved_fraction": 1 - with_routing / all_cloud if all_cloud else 0}
