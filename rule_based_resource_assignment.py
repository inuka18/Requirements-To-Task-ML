
import json
import re
from pathlib import Path

import pandas as pd
from pm_approval_workflow import get_approved_data


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

TEAM_FILE = BASE_DIR / "data" / "sample_team_members.csv"

OUTPUT_DIR = BASE_DIR / "output"

RESULT_JSON = OUTPUT_DIR / "rule_based_resource_assignments.json"
RESULT_CSV = OUTPUT_DIR / "rule_based_resource_assignments.csv"

# Roles that can perform related work.
# These mappings can be changed for each project/domain.
ROLE_COMPATIBILITY = {
    "backend developer": [
        "backend developer",
        "full stack developer"
    ],
    "database developer": [
        "database developer",
        "backend developer",
        "full stack developer"
    ],
    "frontend developer": [
        "frontend developer",
        "full stack developer"
    ],
    "qa engineer": [
        "qa engineer"
    ],
    "ui/ux designer": [
        "ui/ux designer"
    ]
}

# Minimum experience rule for task complexity.
MIN_EXPERIENCE = {
    "low": ["intern", "junior", "mid", "senior"],
    "medium": ["junior", "mid", "senior"],
    "high": ["mid", "senior"]
}

EXPERIENCE_SCORE = {
    "intern": 1,
    "junior": 2,
    "mid": 3,
    "senior": 4
}

# Transparent rule-based score weights.
ROLE_WEIGHT = 40
SKILL_WEIGHT = 30
EXPERIENCE_WEIGHT = 10
AVAILABILITY_WEIGHT = 20

# A candidate must match at least this proportion
# of the task's required skills.
MIN_SKILL_MATCH = 0.50


# ---------------------------------------------------------
# NORMALIZATION
# ---------------------------------------------------------

def normalize(value):
    value = str(value or "").strip().lower()
    value = re.sub(r"[^a-z0-9]+", " ", value)
    return " ".join(value.split())


def parse_skills(value):
    if pd.isna(value):
        return []

    return [
        normalize(skill)
        for skill in str(value).split(";")
        if normalize(skill)
    ]


def skill_matches(required_skill, member_skills):
    required = normalize(required_skill)

    if not required:
        return False

    # Direct or phrase matching.
    for member_skill in member_skills:
        if required == member_skill:
            return True

        if required in member_skill or member_skill in required:
            return True

    # Common technical skill equivalents.
    aliases = {
        "api": ["rest api", "fastapi", "api integration"],
        "business logic": ["backend development", "server"],
        "database": ["mongodb", "sql", "database management"],
        "testing": ["manual testing", "api testing", "pytest"],
        "test case": ["test cases"],
        "frontend": ["react", "javascript", "html", "css"]
    }

    for alias in aliases.get(required, []):
        if alias in member_skills:
            return True

    return False


# ---------------------------------------------------------
# ROLE AND SKILL CHECKS
# ---------------------------------------------------------

def check_role(required_roles, member_role):
    member_role = normalize(member_role)

    if not required_roles:
        return False

    for required_role in required_roles:
        required = normalize(required_role)

        compatible_roles = ROLE_COMPATIBILITY.get(
            required,
            [required]
        )

        if member_role in compatible_roles:
            return True

    return False


def calculate_skill_match(required_skills, role_skills, member_skills):
    # Use required skills first.
    # If none were generated, use role skills as supporting criteria.
    skills_to_check = required_skills or role_skills

    if not skills_to_check:
        return 1.0, []

    matched = []

    for skill in skills_to_check:
        if skill_matches(skill, member_skills):
            matched.append(skill)

    score = len(matched) / len(skills_to_check)

    return score, matched


# ---------------------------------------------------------
# EXPERIENCE CHECK
# ---------------------------------------------------------

def check_experience(complexity, experience_level):
    complexity = normalize(complexity)
    experience = normalize(experience_level)

    allowed = MIN_EXPERIENCE.get(
        complexity,
        ["junior", "mid", "senior"]
    )

    return experience in allowed


# ---------------------------------------------------------
# AVAILABLE CAPACITY
# ---------------------------------------------------------

def get_available_hours(member):
    declared_available = max(
        0,
        float(member["available_hours_next_sprint"])
    )

    leave_hours = max(
        0,
        float(member["leave_hours_next_sprint"])
    )

    # Treat available_hours_next_sprint as the declared
    # availability before the separately recorded leave.
    return max(0, declared_available - leave_hours)


# ---------------------------------------------------------
# CANDIDATE SCORING
# ---------------------------------------------------------

def calculate_score(
    skill_match,
    available_hours,
    required_effort,
    member
):
    role_score = ROLE_WEIGHT

    skill_score = skill_match * SKILL_WEIGHT

    experience = normalize(member["experience_level"])
    experience_value = EXPERIENCE_SCORE.get(experience, 0)

    experience_score = (
        experience_value / max(EXPERIENCE_SCORE.values())
    ) * EXPERIENCE_WEIGHT

    if required_effort <= 0:
        availability_score = AVAILABILITY_WEIGHT
    else:
        availability_score = min(
            available_hours / required_effort,
            1.0
        ) * AVAILABILITY_WEIGHT

    total = (
        role_score
        + skill_score
        + experience_score
        + availability_score
    )

    return round(total, 2)


# ---------------------------------------------------------
# MAIN ASSIGNMENT PROCESS
# ---------------------------------------------------------

def run_resource_assignment():

    OUTPUT_DIR.mkdir(exist_ok=True)

    if not TEAM_FILE.exists():
        raise FileNotFoundError(f"Team file not found: {TEAM_FILE}")

    # Load only PM-approved duration estimates.
    # This also checks whether the duration phase is APPROVED.
    task_data = get_approved_data("REQ-101", "duration")
    if not task_data:
        raise ValueError(
            "No approved duration data available."
        )

    team_df = pd.read_csv(TEAM_FILE)

    required_columns = {
        "member_id",
        "member_name",
        "member_role",
        "skills",
        "experience_level",
        "current_workload_hours",
        "available_hours_next_sprint",
        "leave_hours_next_sprint"
    }

    missing = required_columns - set(team_df.columns)

    if missing:
        raise ValueError(
            f"Team CSV is missing columns: {sorted(missing)}"
        )

    tasks = task_data.get("subtask_estimates", [])

    if not tasks:
        raise ValueError("No executable subtasks found in task JSON.")

    # Track remaining capacity across all task assignments.
    remaining_capacity = {}

    for _, member in team_df.iterrows():
        remaining_capacity[member["member_id"]] = (
            get_available_hours(member)
        )

    assignments = []
    unassigned_tasks = []

    # Process tasks in dependency-aware order.
    # The scheduler will later handle actual calendar placement.
    tasks = sorted(
        tasks,
        key=lambda task: (
            -int(task.get("features", {}).get("dependency_count", 0)),
            task.get("task_id", "")
        )
    )

    for task in tasks:

        task_id = task["task_id"]
        task_name = task.get("task_name", "")

        required_roles = task.get("required_roles", [])
        required_skills = task.get("required_skills", [])
        role_skills = task.get("role_skills", [])

        features = task.get("features", {})

        complexity = features.get("complexity", "medium")
        effort = float(task["approved_estimate_hours"])

        candidates = []

        for _, member in team_df.iterrows():

            member_id = member["member_id"]
            member_role = member["member_role"]
            member_skills = parse_skills(member["skills"])

            available = remaining_capacity.get(member_id, 0)

            role_ok = check_role(
                required_roles,
                member_role
            )

            skill_match, matched_skills = calculate_skill_match(
                required_skills,
                role_skills,
                member_skills
            )

            experience_ok = check_experience(
                complexity,
                member["experience_level"]
            )

            # Hard eligibility checks.
            if not role_ok:
                continue

            if skill_match < MIN_SKILL_MATCH:
                continue

            if not experience_ok:
                continue

            if available <= 0:
                continue

            score = calculate_score(
                skill_match,
                available,
                effort,
                member
            )

            candidates.append({
                "member_id": member_id,
                "member_name": member["member_name"],
                "member_role": member_role,
                "experience_level": member["experience_level"],
                "matched_skills": matched_skills,
                "skill_match_score": round(skill_match, 3),
                "available_hours_before_assignment": round(
                    available, 2
                ),
                "current_workload_hours": float(
                    member["current_workload_hours"]
                ),
                "utilization_rate": float(
                    member["utilization_rate"]
                ),
                "assignment_score": score
            })

        candidates.sort(
            key=lambda candidate: (
                -candidate["assignment_score"],
                candidate["current_workload_hours"],
                candidate["member_id"]
            )
        )

        remaining_effort = effort
        selected_members = []

        # Allocate effort to ranked candidates.
        # A task may have multiple members if necessary.
        for candidate in candidates:

            if remaining_effort <= 0:
                break

            member_id = candidate["member_id"]
            available = remaining_capacity[member_id]

            allocated = min(remaining_effort, available)

            if allocated <= 0:
                continue

            remaining_capacity[member_id] -= allocated
            remaining_effort -= allocated

            selected_members.append({
                **candidate,
                "allocated_effort_hours": round(allocated, 2),
                "remaining_capacity_hours": round(
                    remaining_capacity[member_id], 2
                )
            })

        if remaining_effort > 0:
            status = (
                "PARTIALLY_ASSIGNED"
                if selected_members
                else "UNASSIGNED"
            )

            unassigned_tasks.append({
                "task_id": task_id,
                "task_name": task_name,
                "unallocated_effort_hours": round(
                    remaining_effort, 2
                ),
                "reason": (
                    "Insufficient eligible team capacity."
                    if selected_members
                    else "No eligible team member found."
                )
            })
        else:
            status = "ASSIGNED"

        assignments.append({
            "task_id": task_id,
            "parent_task_id": task.get("parent_task_id"),
            "task_name": task_name,
            "required_roles": required_roles,
            "required_skills": required_skills,
            "estimated_effort_hours": effort,
            "assignments": selected_members,
            "assignment_status": status
        })

    result = {
        "project_id": task_data.get("requirement_id"),
        "assignment_method": "RULE_BASED",
        "task_count": len(tasks),
        "assigned_task_count": sum(
            item["assignment_status"] == "ASSIGNED"
            for item in assignments
        ),
        "partially_assigned_task_count": sum(
            item["assignment_status"] == "PARTIALLY_ASSIGNED"
            for item in assignments
        ),
        "unassigned_task_count": sum(
            item["assignment_status"] == "UNASSIGNED"
            for item in assignments
        ),
        "assignments": assignments,
        "unassigned_effort": unassigned_tasks,
        "remaining_member_capacity": {
            str(member_id): round(hours, 2)
            for member_id, hours in remaining_capacity.items()
        }
    }

    with open(RESULT_JSON, "w", encoding="utf-8") as file:
        json.dump(result, file, indent=4)

    csv_rows = []

    for task_result in assignments:
        for member_assignment in task_result["assignments"]:
            csv_rows.append({
                "task_id": task_result["task_id"],
                "task_name": task_result["task_name"],
                "member_id": member_assignment["member_id"],
                "member_name": member_assignment["member_name"],
                "member_role": member_assignment["member_role"],
                "matched_skills": "; ".join(
                    member_assignment["matched_skills"]
                ),
                "skill_match_score": member_assignment[
                    "skill_match_score"
                ],
                "assignment_score": member_assignment[
                    "assignment_score"
                ],
                "allocated_effort_hours": member_assignment[
                    "allocated_effort_hours"
                ],
                "assignment_status": task_result[
                    "assignment_status"
                ]
            })

    pd.DataFrame(csv_rows).to_csv(
        RESULT_CSV,
        index=False
    )

    print("\n" + "=" * 65)
    print("RULE-BASED RESOURCE ASSIGNMENT RESULTS")
    print("=" * 65)

    print("Tasks:", result["task_count"])
    print("Fully assigned:", result["assigned_task_count"])
    print("Partially assigned:", result["partially_assigned_task_count"])
    print("Unassigned:", result["unassigned_task_count"])

    for task_result in assignments:
        print("\n", task_result["task_id"], "|", task_result["task_name"])
        print("Status:", task_result["assignment_status"])

        for selected in task_result["assignments"]:
            print(
                "  ->",
                selected["member_name"],
                "| Allocated:",
                selected["allocated_effort_hours"],
                "hours",
                "| Score:",
                selected["assignment_score"]
            )

    print("\nJSON saved:", RESULT_JSON)
    print("CSV saved:", RESULT_CSV)


if __name__ == "__main__":
    run_resource_assignment()


