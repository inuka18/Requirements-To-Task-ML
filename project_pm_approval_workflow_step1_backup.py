
import json
from pathlib import Path
from datetime import datetime, timezone

BASE_DIR = Path(__file__).resolve().parent

PROJECT_DIR = (
    BASE_DIR / "output" / "projects" / "PROJECT-001"
)

ESTIMATES_FILE = (
    PROJECT_DIR / "project_duration_estimates.json"
)

REVIEW_FILE = (
    PROJECT_DIR / "project_pm_review_duration.json"
)


def read_json(path):
    with open(path, "r", encoding="utf-8-sig") as file:
        return json.load(file)


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False
        )


def prepare_project_duration_review():

    if not ESTIMATES_FILE.exists():
        raise FileNotFoundError(
            f"Project estimates not found: {ESTIMATES_FILE}"
        )

    # Never overwrite an existing PM review.
    if REVIEW_FILE.exists():
        print("Existing project PM review preserved:")
        print(REVIEW_FILE)
        return

    data = read_json(ESTIMATES_FILE)

    if data.get("success") is not True:
        raise ValueError("Project duration estimation was not successful.")

    if data.get("project_id") != "PROJECT-001":
        raise ValueError("Incorrect project ID.")

    review = json.loads(json.dumps(data))

    # Prepare subtask estimates.
    for item in review.get("subtask_estimates", []):

        current_estimate = item.get("estimated_effort_hours")

        if current_estimate is None or current_estimate <= 0:
            raise ValueError(
                f"Invalid estimate: "
                f"{item.get('requirement_id')}:{item.get('task_id')}"
            )

        previous_approval = item.get("approved_estimate_hours")

        item["source_approved_estimate_hours"] = (
            previous_approval
            if previous_approval is not None
            else None
        )

        item["original_ml_estimate_hours"] = (
            item.get("original_ml_estimate_hours")
            if item.get("original_ml_estimate_hours") is not None
            else current_estimate
        )

        item["pm_adjusted_estimate_hours"] = current_estimate

        # Project-level approval is still pending.
        item["approved_estimate_hours"] = None

    # Prepare parent task estimates.
    for item in review.get("parent_task_estimates", []):

        current_estimate = item.get("estimated_effort_hours")

        if current_estimate is None or current_estimate <= 0:
            raise ValueError(
                f"Invalid parent estimate: "
                f"{item.get('requirement_id')}:{item.get('task_id')}"
            )

        previous_approval = item.get("approved_estimate_hours")

        item["source_approved_estimate_hours"] = (
            previous_approval
            if previous_approval is not None
            else None
        )

        item["original_ml_estimate_hours"] = (
            item.get("original_ml_estimate_hours")
            if item.get("original_ml_estimate_hours") is not None
            else current_estimate
        )

        item["pm_adjusted_estimate_hours"] = current_estimate

        item["approved_estimate_hours"] = None

    # Calculate starting project-level PM review total.
    subtask_total = round(
        sum(
            item["pm_adjusted_estimate_hours"]
            for item in review["subtask_estimates"]
        ),
        2
    )

    parent_total = round(
        sum(
            item["pm_adjusted_estimate_hours"]
            for item in review["parent_task_estimates"]
        ),
        2
    )

    if abs(subtask_total - parent_total) > 0.01:
        raise ValueError(
            f"Parent/subtask total mismatch: "
            f"{parent_total} != {subtask_total}"
        )

    review["summary"]["total_original_ml_effort_hours"] = round(
        sum(
            item["original_ml_estimate_hours"]
            for item in review["subtask_estimates"]
        ),
        2
    )

    review["summary"]["total_pm_adjusted_effort_hours"] = subtask_total

    review["summary"]["total_estimated_effort_hours"] = subtask_total

    review["approval_details"] = {
        "status": "PENDING_PM_REVIEW",
        "approved_by": None,
        "approved_at": None,
        "review_created_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "approval_level": "PROJECT"
    }

    review["review_instructions"] = {
        "editable_field": "pm_adjusted_estimate_hours",
        "approval_field": "approved_estimate_hours",
        "rule": (
            "The Project Manager may edit PM-adjusted estimates. "
            "Approved estimates will be populated only after "
            "project-level approval."
        )
    }

    write_json(REVIEW_FILE, review)

    print("\nPROJECT-LEVEL PM REVIEW CREATED")
    print("=" * 55)
    print("Project:", review["project_id"])
    print("Requirements:", review["summary"]["requirement_count"])
    print("Parent tasks:", review["summary"]["parent_task_count"])
    print("Subtasks:", review["summary"]["subtask_count"])
    print("Dependencies:", review["summary"]["dependency_count"])
    print("Starting PM-adjusted total:", subtask_total)
    print("Approval status: PENDING_PM_REVIEW")
    print("\nSaved:", REVIEW_FILE)


if __name__ == "__main__":
    prepare_project_duration_review()
