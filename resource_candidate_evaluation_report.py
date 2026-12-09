
import json
from pathlib import Path

import pandas as pd

from rule_based_resource_assignment import (
    normalize,
    parse_skills,
    skill_matches,
    check_role,
    calculate_skill_match,
    check_experience,
    get_available_hours,
    MIN_SKILL_MATCH,
    ROLE_WEIGHT,
    SKILL_WEIGHT,
    EXPERIENCE_WEIGHT,
    AVAILABILITY_WEIGHT,
    EXPERIENCE_SCORE,
)

BASE_DIR = Path(__file__).resolve().parent

TASK_FILE = BASE_DIR / "output" / "REQ-101_duration_estimates.json"
TEAM_FILE = BASE_DIR / "data" / "sample_team_members.csv"

OUTPUT_DIR = BASE_DIR / "output"

CSV_OUTPUT = OUTPUT_DIR / "resource_candidate_evaluation_report.csv"
JSON_OUTPUT = OUTPUT_DIR / "resource_candidate_evaluation_report.json"


def evaluate_candidate(task, member):

    features = task.get("features", {})

    required_roles = task.get("required_roles", [])
    required_skills = task.get("required_skills", [])
    role_skills = task.get("role_skills", [])

    effort = float(task.get("estimated_effort_hours", 0))
    complexity = features.get("complexity", "medium")

    member_role = member["member_role"]
    member_skills = parse_skills(member["skills"])

    # 1. Role score
    role_ok = check_role(required_roles, member_role)

    role_score = ROLE_WEIGHT if role_ok else 0

    # 2. Skill score
    skill_match, matched_skills = calculate_skill_match(
        required_skills,
        role_skills,
        member_skills
    )

    skill_score = skill_match * SKILL_WEIGHT

    # 3. Experience score
    experience = normalize(member["experience_level"])

    experience_value = EXPERIENCE_SCORE.get(experience, 0)

    experience_score = (
        experience_value / max(EXPERIENCE_SCORE.values())
    ) * EXPERIENCE_WEIGHT

    experience_ok = check_experience(
        complexity,
        member["experience_level"]
    )

    # 4. Availability score
    available_hours = get_available_hours(member)

    if effort <= 0:
        availability_score = 0
    else:
        availability_score = min(
            available_hours / effort,
            1.0
        ) * AVAILABILITY_WEIGHT

    # Total transparent score
    total_score = round(
        role_score
        + skill_score
        + experience_score
        + availability_score,
        2
    )

    # Hard eligibility checks
    rejection_reasons = []

    if not role_ok:
        rejection_reasons.append("Incompatible role")

    if skill_match < MIN_SKILL_MATCH:
        rejection_reasons.append("Insufficient skill match")

    if not experience_ok:
        rejection_reasons.append("Experience below required level")

    if available_hours <= 0:
        rejection_reasons.append("No available capacity")

    eligible = len(rejection_reasons) == 0

    return {
        "task_id": task["task_id"],
        "task_name": task.get("task_name", ""),
        "required_roles": "; ".join(required_roles),
        "required_skills": "; ".join(required_skills),
        "estimated_effort_hours": effort,

        "member_id": member["member_id"],
        "member_name": member["member_name"],
        "member_role": member_role,
        "experience_level": member["experience_level"],

        "role_score": round(role_score, 2),
        "skill_score": round(skill_score, 2),
        "experience_score": round(experience_score, 2),
        "availability_score": round(availability_score, 2),
        "total_score": total_score,

        "skill_match_percentage": round(skill_match * 100, 2),
        "matched_skills": "; ".join(matched_skills),

        "available_hours": round(available_hours, 2),
        "current_workload_hours": float(
            member["current_workload_hours"]
        ),

        "eligible": eligible,
        "status": "ELIGIBLE" if eligible else "REJECTED",
        "rejection_reason": (
            "; ".join(rejection_reasons)
            if rejection_reasons
            else "Meets all eligibility rules"
        )
    }


def main():

    with open(TASK_FILE, "r", encoding="utf-8") as file:
        task_data = json.load(file)

    team_df = pd.read_csv(TEAM_FILE)

    tasks = task_data.get("subtask_estimates", [])

    if not tasks:
        raise ValueError("No subtasks found.")

    report = []

    # Evaluate every team member against every task.
    for task in tasks:

        for _, member in team_df.iterrows():

            result = evaluate_candidate(task, member)
            report.append(result)

    report_df = pd.DataFrame(report)

    # Rank eligible candidates within each task.
    report_df["candidate_rank"] = None

    for task_id in report_df["task_id"].unique():

        task_mask = (
            (report_df["task_id"] == task_id)
            & (report_df["eligible"])
        )

        ranked_indices = report_df.loc[
            task_mask
        ].sort_values(
            by=["total_score", "available_hours"],
            ascending=[False, False]
        ).index

        for rank, index in enumerate(ranked_indices, start=1):
            report_df.loc[index, "candidate_rank"] = rank

    report_df["candidate_rank"] = (
        report_df["candidate_rank"].astype("Int64")
    )

    OUTPUT_DIR.mkdir(exist_ok=True)

    report_df.to_csv(CSV_OUTPUT, index=False)

    report_json = {
        "requirement_id": task_data.get("requirement_id"),
        "evaluation_method": "RULE_BASED",
        "total_tasks": len(tasks),
        "total_team_members": len(team_df),
        "total_candidate_combinations": len(report_df),
        "eligible_candidates": int(report_df["eligible"].sum()),
        "rejected_candidates": int((~report_df["eligible"]).sum()),
        "candidates": report_df.where(
            pd.notna(report_df), None
        ).to_dict(orient="records")
    }

    with open(JSON_OUTPUT, "w", encoding="utf-8") as file:
        json.dump(report_json, file, indent=4)

    print("\n" + "=" * 70)
    print("RESOURCE CANDIDATE EVALUATION REPORT")
    print("=" * 70)

    print("Tasks:", len(tasks))
    print("Team members:", len(team_df))
    print("Total candidate combinations:", len(report_df))
    print("Eligible candidates:", int(report_df["eligible"].sum()))
    print("Rejected candidates:", int((~report_df["eligible"]).sum()))

    for task_id in report_df["task_id"].unique():

        task_rows = report_df[
            report_df["task_id"] == task_id
        ].sort_values(
            by=["eligible", "total_score"],
            ascending=[False, False]
        )

        print("\nTASK:", task_id)

        print(
            task_rows[
                [
                    "member_id",
                    "member_role",
                    "role_score",
                    "skill_score",
                    "experience_score",
                    "availability_score",
                    "total_score",
                    "status",
                    "rejection_reason"
                ]
            ].to_string(index=False)
        )

    print("\nCSV saved:", CSV_OUTPUT)
    print("JSON saved:", JSON_OUTPUT)


if __name__ == "__main__":
    main()
