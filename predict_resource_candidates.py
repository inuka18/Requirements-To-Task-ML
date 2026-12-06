import os
import joblib
import pandas as pd

MODEL_PATH = "output/resource_assignment_model.pkl"
INPUT_PATH = "data/resource_candidates_to_rank.csv"
OUTPUT_PATH = "output/resource_assignment_recommendations.csv"

THRESHOLD = 0.60

CATEGORICAL_FEATURES = [
    "task_type",
    "task_complexity",
    "required_role",
    "member_role",
    "experience_level",
]

NUMERIC_FEATURES = [
    "task_effort_hours",
    "story_points",
    "dependency_count",
    "skill_match_score",
    "similar_tasks_completed",
    "historical_completion_rate",
    "current_workload_hours",
    "daily_capacity_hours",
    "available_hours_next_sprint",
    "leave_hours_next_sprint",
    "current_team_assignment_count",
    "utilization_rate",
]

FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES


def main():

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    if not os.path.exists(INPUT_PATH):
        raise FileNotFoundError(f"Input dataset not found: {INPUT_PATH}")

    model = joblib.load(MODEL_PATH)
    candidates = pd.read_csv(INPUT_PATH)

    required_columns = [
        "task_id",
        "member_id"
    ] + FEATURES

    missing = [
        col for col in required_columns
        if col not in candidates.columns
    ]

    if missing:
        raise ValueError(f"Missing candidate columns: {missing}")

    if candidates.empty:
        raise ValueError("Candidate dataset is empty.")

    # Convert numeric features
    for col in NUMERIC_FEATURES:
        candidates[col] = pd.to_numeric(
            candidates[col], errors="coerce"
        )

    # Validate essential resource information
    if candidates[["task_id", "member_id"]].isnull().any().any():
        raise ValueError("Task IDs and member IDs cannot be empty.")

    # Identify candidates who have available sprint capacity.
    candidates["resource_eligible"] = (
        candidates["available_hours_next_sprint"].notna()
        & candidates["leave_hours_next_sprint"].notna()
        & (candidates["available_hours_next_sprint"] > 0)
        & (candidates["leave_hours_next_sprint"] >= 0)
        & (
            candidates["leave_hours_next_sprint"]
            < candidates["available_hours_next_sprint"]
        )
        & candidates["daily_capacity_hours"].notna()
        & (candidates["daily_capacity_hours"] > 0)
    )

    # Predict suitability using the same features as training.
    probabilities = model.predict_proba(
        candidates[FEATURES]
    )[:, 1]

    candidates["suitability_probability"] = probabilities

    # Rank candidates for each task.
    candidates["recommendation_rank"] = (
        candidates.groupby("task_id")["suitability_probability"]
        .rank(method="first", ascending=False)
        .astype(int)
    )

    # Generate recommendations.
    def classify(row):

        if not row["resource_eligible"]:
            return "NOT_ELIGIBLE"

        if row["suitability_probability"] >= THRESHOLD:
            return "RECOMMENDED"

        return "REVIEW"

    candidates["recommendation"] = candidates.apply(
        classify, axis=1
    )

    candidates = candidates.sort_values(
        ["task_id", "resource_eligible",
         "suitability_probability"],
        ascending=[True, False, False]
    )

    os.makedirs("output", exist_ok=True)

    candidates.to_csv(OUTPUT_PATH, index=False)

    print("=" * 65)
    print("RESOURCE ASSIGNMENT PREDICTION RESULTS")
    print("=" * 65)

    print(
        candidates[
            [
                "task_id",
                "member_id",
                "suitability_probability",
                "resource_eligible",
                "recommendation_rank",
                "recommendation"
            ]
        ].to_string(index=False)
    )

    print("\nSUMMARY")

    print("Total candidates:", len(candidates))
    print(
        "Eligible candidates:",
        int(candidates["resource_eligible"].sum())
    )
    print(
        "Recommended:",
        int((candidates["recommendation"] == "RECOMMENDED").sum())
    )
    print(
        "Needs review:",
        int((candidates["recommendation"] == "REVIEW").sum())
    )
    print(
        "Not eligible:",
        int((candidates["recommendation"] == "NOT_ELIGIBLE").sum())
    )

    print("\nSaved recommendations:", OUTPUT_PATH)

    print(
        "\nNOTE: These are ranked recommendations, "
        "not final resource allocations."
    )


if __name__ == "__main__":
    main()
