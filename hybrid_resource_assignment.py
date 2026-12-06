"""
Hybrid Resource Assignment for InSpiD Tech - Component 3

Combines ML suitability predictions with rule-based eligibility checks.
Run from the Requirements-To-Task-ML project root:
    python hybrid_resource_assignment.py

Input:
    data/resource_candidates_to_rank.csv
    output/resource_assignment_model.pkl

Outputs:
    output/hybrid_resource_assignment_results.csv
    output/hybrid_resource_assignment_summary.csv
"""

import os
import sys
import joblib
import pandas as pd

MODEL_PATH = os.path.join("output", "resource_assignment_model.pkl")
INPUT_PATH = os.path.join("data", "resource_candidates_to_rank.csv")
RESULT_PATH = os.path.join("output", "hybrid_resource_assignment_results.csv")
SUMMARY_PATH = os.path.join("output", "hybrid_resource_assignment_summary.csv")

MODEL_FEATURES = [
    "task_type", "task_complexity", "task_effort_hours", "story_points",
    "dependency_count", "required_role", "member_role", "skill_match_score",
    "experience_level", "similar_tasks_completed", "historical_completion_rate",
    "current_workload_hours", "daily_capacity_hours",
    "available_hours_next_sprint", "leave_hours_next_sprint",
    "current_team_assignment_count", "utilization_rate",
]

ROLE_COMPATIBILITY = {
    "Backend Developer": {"Backend Developer", "Full Stack Developer"},
    "Frontend Developer": {"Frontend Developer", "Full Stack Developer"},
    "Full Stack Developer": {"Full Stack Developer"},
    "Database Developer": {"Database Developer", "Backend Developer", "Full Stack Developer"},
    "QA Engineer": {"QA Engineer"},
    "UI/UX Designer": {"UI/UX Designer"},
    "DevOps Engineer": {"DevOps Engineer"},
    "Business Analyst": {"Business Analyst"},
    "Mobile Developer": {"Mobile Developer", "Full Stack Developer"},
}

MIN_SKILL_MATCH = 0.60
ML_RECOMMEND_THRESHOLD = 0.50
MAX_UTILIZATION = 1.00


def evaluate_rules(row):
    failures, warnings = [], []
    required_role = str(row["required_role"]).strip()
    member_role = str(row["member_role"]).strip()
    allowed_roles = ROLE_COMPATIBILITY.get(required_role, {required_role})

    skill = float(row["skill_match_score"])
    effort = float(row["task_effort_hours"])
    available = float(row["available_hours_next_sprint"])
    leave = float(row["leave_hours_next_sprint"])
    workload = float(row["current_workload_hours"])
    utilization = float(row["utilization_rate"])
    complexity = str(row["task_complexity"]).lower()
    experience = str(row["experience_level"]).lower()

    if member_role not in allowed_roles:
        failures.append("Role is not compatible with required role")
    if skill < MIN_SKILL_MATCH:
        failures.append(f"Skill match is below {MIN_SKILL_MATCH:.0%}")

    # Remaining sprint capacity after leave and existing workload.
    remaining_capacity = max(0.0, available - leave - workload)
    if remaining_capacity < effort:
        failures.append(
            f"Insufficient capacity: {remaining_capacity:.2f}h available, "
            f"{effort:.2f}h required"
        )
    if utilization > MAX_UTILIZATION:
        failures.append("Current utilization exceeds 100%")
    if complexity == "high" and experience == "junior":
        failures.append("High-complexity task requires mid-level or senior experience")

    if int(row["current_team_assignment_count"]) >= 4:
        warnings.append("Candidate already has 4 or more assignments")
    if effort <= remaining_capacity < effort * 1.25:
        warnings.append("Capacity is sufficient but has limited spare buffer")

    return pd.Series({
        "resource_eligible": len(failures) == 0,
        "remaining_capacity_hours": round(remaining_capacity, 2),
        "rule_failure_reasons": "; ".join(failures),
        "rule_warnings": "; ".join(warnings),
    })


def main():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Trained model not found: {MODEL_PATH}")
    if not os.path.exists(INPUT_PATH):
        raise FileNotFoundError(f"Candidate CSV not found: {INPUT_PATH}")

    candidates = pd.read_csv(INPUT_PATH)
    required_columns = ["task_id", "member_id"] + MODEL_FEATURES
    missing = [c for c in required_columns if c not in candidates.columns]
    if missing:
        raise ValueError(f"Missing candidate columns: {missing}")
    if candidates.empty:
        raise ValueError("Candidate CSV is empty.")

    numeric_columns = [
        "task_effort_hours", "story_points", "dependency_count",
        "skill_match_score", "similar_tasks_completed",
        "historical_completion_rate", "current_workload_hours",
        "daily_capacity_hours", "available_hours_next_sprint",
        "leave_hours_next_sprint", "current_team_assignment_count",
        "utilization_rate",
    ]
    for col in numeric_columns:
        candidates[col] = pd.to_numeric(candidates[col], errors="coerce")
        if candidates[col].isna().any():
            raise ValueError(f"Column '{col}' contains blank or non-numeric values.")

    model = joblib.load(MODEL_PATH)
    probabilities = model.predict_proba(candidates[MODEL_FEATURES])[:, 1]

    rule_results = candidates.apply(evaluate_rules, axis=1)
    results = pd.concat(
        [candidates[["task_id", "member_id"]].reset_index(drop=True),
         rule_results.reset_index(drop=True)], axis=1
    )
    results["ml_suitability_probability"] = probabilities

    def hybrid_decision(row):
        if not row["resource_eligible"]:
            return "NOT_ELIGIBLE"
        if row["ml_suitability_probability"] >= ML_RECOMMEND_THRESHOLD:
            return "RECOMMENDED"
        return "REVIEW"

    results["recommendation"] = results.apply(hybrid_decision, axis=1)
    results["_eligible"] = results["resource_eligible"].astype(int)
    results = results.sort_values(
        ["task_id", "_eligible", "ml_suitability_probability"],
        ascending=[True, False, False]
    )
    results["recommendation_rank"] = results.groupby("task_id").cumcount() + 1
    results.drop(columns=["_eligible"], inplace=True)

    os.makedirs("output", exist_ok=True)
    results.to_csv(RESULT_PATH, index=False)

    summary = results.groupby("task_id").agg(
        total_candidates=("member_id", "count"),
        eligible_candidates=("resource_eligible", "sum"),
        recommended_candidates=("recommendation",
                                lambda s: int((s == "RECOMMENDED").sum())),
        review_candidates=("recommendation",
                           lambda s: int((s == "REVIEW").sum())),
        rejected_candidates=("recommendation",
                             lambda s: int((s == "NOT_ELIGIBLE").sum())),
    ).reset_index()
    summary.to_csv(SUMMARY_PATH, index=False)

    print("=" * 65)
    print("HYBRID RESOURCE ASSIGNMENT RESULTS")
    print("=" * 65)
    print(results.to_string(index=False))
    print("\nSUMMARY")
    print(summary.to_string(index=False))
    print("\nSaved results:", RESULT_PATH)
    print("Saved summary:", SUMMARY_PATH)
    print("\nNote: This ranks eligible candidates. The scheduling algorithm must "
          "still enforce calendar dates, dependencies, daily capacity and sprint limits.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        raise
