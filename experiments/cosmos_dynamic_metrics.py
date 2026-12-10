"""Independent, standard-library action error and paired trajectory statistics.

Rows retain all sixteen seven-dimensional policy predictions. The full policy
is a same-observation teacher, not ground truth. Bootstrap resampling uses
whole tasks so correlated frames and repeated policies do not become fake
independent samples.
"""
from __future__ import annotations

import math
import random
import statistics


def _actions(value):
    if not isinstance(value, list) or len(value) != 16:
        raise ValueError("require all 16 predicted actions")
    result = []
    for row in value:
        if not isinstance(row, list) or len(row) != 7:
            raise ValueError("require seven action dimensions")
        if any(type(x) not in (int, float) or not math.isfinite(x) for x in row):
            raise ValueError("nonfinite or nonnumeric action")
        result.append(tuple(float(x) for x in row))
    return tuple(result)


def _per_observation(row):
    """Input: observation_id, task_id, actions, baseline_actions, observation_sha256."""
    if not isinstance(row.get("observation_id"), str) or not row["observation_id"]:
        raise ValueError("missing actual observation identity")
    if type(row.get("task_id")) is not int or row["task_id"] not in range(10):
        raise ValueError("require actual LIBERO spatial task")
    sha = row.get("observation_sha256")
    if not isinstance(sha, str) or len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
        raise ValueError("missing observation byte fingerprint")
    candidate, teacher = _actions(row["actions"]), _actions(row["baseline_actions"])
    delta = [[a-b for a,b in zip(x,y)] for x,y in zip(candidate,teacher)]
    squares = [v*v for action in delta for v in action]
    gripper = [abs(action[6]) for action in delta]
    return dict(observation_id=row["observation_id"], task_id=row["task_id"],
        observation_sha256=sha, baseline_actions=teacher,
        squared_error_sum=math.fsum(squares), elements=112,
        rmse=math.sqrt(math.fsum(squares)/112),
        arm_6d_rmse=math.sqrt(math.fsum(v*v for action in delta for v in action[:6])/96),
        gripper_mae=statistics.mean(gripper), maximum_absolute_error=max(map(abs,(v for action in delta for v in action))))


def observation_metrics(rows):
    if not rows:
        raise ValueError("cannot summarize an empty actual corpus")
    result = [_per_observation(row) for row in rows]
    names = [row["observation_id"] for row in result]
    if len(names) != len(set(names)):
        raise ValueError("duplicate observation must not change weighting")
    return result


def action_metrics(rows):
    measured = observation_metrics(rows)
    return dict(observations=len(measured), predicted_actions=16*len(measured),
        pooled_action_rmse=math.sqrt(math.fsum(r["squared_error_sum"] for r in measured)/(112*len(measured))),
        mean_observation_action_rmse=statistics.mean(r["rmse"] for r in measured),
        maximum_observation_action_rmse=max(r["rmse"] for r in measured),
        mean_arm_6d_rmse=statistics.mean(r["arm_6d_rmse"] for r in measured),
        gripper_mae=statistics.mean(r["gripper_mae"] for r in measured),
        maximum_observation_gripper_mae=max(r["gripper_mae"] for r in measured),
        maximum_absolute_action_error=max(r["maximum_absolute_error"] for r in measured),
        reference_is_ground_truth=False, weighting="all sixteen predicted actions of every retained observation, equal observation weight")


def _percentile(ordered, fraction):
    position = (len(ordered)-1)*fraction
    lower, upper = math.floor(position), math.ceil(position)
    return ordered[lower] + (ordered[upper]-ordered[lower])*(position-lower)


def compare_errors(fixed_rows, candidate_rows, *, bootstrap_samples=10000, seed=195):
    """Paired, task-clustered descriptive CI, with no frame/sample filtering."""
    if type(bootstrap_samples) is not int or bootstrap_samples < 1000:
        raise ValueError("at least 1000 deterministic bootstrap replicates")
    fixed, candidate = observation_metrics(fixed_rows), observation_metrics(candidate_rows)
    fixed_by_id = {r["observation_id"]:r for r in fixed}
    candidate_by_id = {r["observation_id"]:r for r in candidate}
    if fixed_by_id.keys() != candidate_by_id.keys():
        raise ValueError("comparison requires the exact same retained corpus")
    clusters = {}
    for name, left in fixed_by_id.items():
        right = candidate_by_id[name]
        if any(left[k] != right[k] for k in ("task_id","observation_sha256","baseline_actions")):
            raise ValueError("same-observation / same-teacher pair differs")
        clusters.setdefault(left["task_id"],[]).append(left["rmse"]-right["rmse"])
    if len(clusters) < 2:
        raise ValueError("task-cluster interval needs multiple independent task clusters")
    task_ids = sorted(clusters)
    rng = random.Random(seed)
    draws = []
    for _ in range(bootstrap_samples):
        sampled = [clusters[rng.choice(task_ids)] for _ in task_ids]
        draws.append(math.fsum(v for cluster in sampled for v in cluster)/sum(map(len,sampled)))
    draws.sort()
    low, high = _percentile(draws,.025), _percentile(draws,.975)
    fixed_summary, candidate_summary = action_metrics(fixed_rows), action_metrics(candidate_rows)
    return dict(fixed=fixed_summary, candidate=candidate_summary,
        mean_observation_rmse_difference=statistics.mean(r["rmse"] for r in fixed)-statistics.mean(r["rmse"] for r in candidate),
        pooled_rmse_relative_reduction=1-candidate_summary["pooled_action_rmse"]/fixed_summary["pooled_action_rmse"] if fixed_summary["pooled_action_rmse"] else None,
        paired_task_cluster_bootstrap=dict(replicates=bootstrap_samples,seed=seed,clusters=len(clusters),
            cluster_ids=task_ids,ci95_lower=low,ci95_upper=high,
            unit="fixed minus candidate mean observation action RMSE",sampling_unit="whole task; all source-arm frames retained together"),
        significant_rmse_reduction=low>0,
        target_pooled_rmse_below_0_10=candidate_summary["pooled_action_rmse"]<.10,
        filtered_observations=0,
        interpretation="conditional on this finite replay corpus; positive CI does not establish population quality or task success")
