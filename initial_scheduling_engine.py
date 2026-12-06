"""
Component 3 - Initial Scheduling Engine
--------------------------------------
Reads:
  output/REQ-101_duration_estimates.json
  output/hybrid_resource_assignment_results.csv

Creates:
  output/initial_baseline_schedule.csv
  output/initial_baseline_schedule.json

This is a first-pass, deterministic resource-constrained scheduler:
- Monday-Friday working calendar
- Configurable hours per day and sprint length
- Task dependencies are respected
- Completed tasks are not relevant to the initial baseline
- Only HYBRID-eligible candidates are considered
- One primary resource is assigned to each task in this version

IMPORTANT:
This script expects task-level effort estimates (person-hours) in the
duration JSON. If your JSON uses a different field name/structure, the
script reports what it could not identify rather than silently inventing
an estimate.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

import pandas as pd


ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "output"

DURATION_JSON = OUTPUT_DIR / "REQ-101_duration_estimates.json"
HYBRID_CSV = OUTPUT_DIR / "hybrid_resource_assignment_results.csv"

SCHEDULE_CSV = OUTPUT_DIR / "initial_baseline_schedule.csv"
SCHEDULE_JSON = OUTPUT_DIR / "initial_baseline_schedule.json"

PROJECT_CONFIG = ROOT / "data" / "project_config.json"

# These values are loaded from project_config.json at runtime.
PROJECT_START_DATE = date.today()
HOURS_PER_WORKDAY = 8.0
SPRINT_WORKING_DAYS = 10
WORKING_WEEKDAYS = {0, 1, 2, 3, 4}
HOLIDAYS: Set[date] = set()
DAILY_WORK_START_TIME = "09:00"
MIN_ML_SUITABILITY = 0.0

WEEKDAY_NAMES = {
    "monday": 0, "tuesday": 1, "wednesday": 2,
    "thursday": 3, "friday": 4, "saturday": 5, "sunday": 6
}


def load_project_config(path: Path) -> Dict[str, Any]:
    global PROJECT_START_DATE, HOURS_PER_WORKDAY
    global SPRINT_WORKING_DAYS, WORKING_WEEKDAYS
    global HOLIDAYS, DAILY_WORK_START_TIME

    if not path.exists():
        raise FileNotFoundError(
            f"Project configuration not found: {path}. "
            "Create data/project_config.json first."
        )

    with path.open("r", encoding="utf-8-sig") as file:
        config = json.load(file)

    try:
        PROJECT_START_DATE = date.fromisoformat(config["project_start_date"])
        HOURS_PER_WORKDAY = float(config["working_hours_per_day"])
        SPRINT_WORKING_DAYS = int(config["sprint_duration_working_days"])
        configured_days = config["working_days"]
        WORKING_WEEKDAYS = {
            WEEKDAY_NAMES[str(day).strip().lower()] for day in configured_days
        }
        HOLIDAYS = {
            date.fromisoformat(value) for value in config.get("holidays", [])
        }
        DAILY_WORK_START_TIME = str(config.get("daily_work_start_time", "09:00"))
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            "Invalid project_config.json. Check project_start_date, "
            "working_hours_per_day, working_days and "
            "sprint_duration_working_days."
        ) from exc

    if not 0 < HOURS_PER_WORKDAY <= 24:
        raise ValueError("working_hours_per_day must be greater than 0 and at most 24.")
    if SPRINT_WORKING_DAYS < 1:
        raise ValueError("sprint_duration_working_days must be at least 1.")
    if not WORKING_WEEKDAYS:
        raise ValueError("At least one working day must be selected.")

    return config


def is_working_day(day: date) -> bool:
    return day.weekday() in WORKING_WEEKDAYS and day not in HOLIDAYS


TASK_ID_KEYS = ("task_id", "id", "subtask_id")
TASK_NAME_KEYS = ("task_name", "name", "title", "description")
EFFORT_KEYS = (
    "predicted_effort_hours",
    "estimated_effort_hours",
    "task_effort_hours",
    "effort_hours",
    "estimated_hours",
    "predicted_hours",
    "duration_hours",
)
DEPENDENCY_KEYS = ("depends_on", "dependencies", "predecessors")


def first_value(data: Dict[str, Any], keys: Iterable[str], default=None):
    for key in keys:
        if key in data and data[key] is not None:
            return data[key]
    return default


def to_float(value: Any) -> Optional[float]:
    try:
        number = float(value)
        if math.isfinite(number) and number > 0:
            return number
    except (TypeError, ValueError):
        pass
    return None


def normalize_dependencies(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        dep_id = first_value(value, ("task_id", "id", "predecessor_id"))
        return [str(dep_id)] if dep_id else []
    if isinstance(value, list):
        result = []
        for item in value:
            if isinstance(item, str):
                result.append(item)
            elif isinstance(item, dict):
                dep_id = first_value(item, ("task_id", "id", "predecessor_id"))
                if dep_id:
                    result.append(str(dep_id))
        return result
    return []


def extract_tasks(node: Any, found: Dict[str, Dict[str, Any]]) -> None:
    """Recursively locate task-like dictionaries in varied pipeline JSON shapes."""
    if isinstance(node, dict):
        task_id = first_value(node, TASK_ID_KEYS)
        effort = first_value(node, EFFORT_KEYS)

        if task_id is not None and effort is not None:
            effort_value = to_float(effort)
            if effort_value is not None:
                task_id = str(task_id)
                # Prefer the record with a usable effort and preserve the first
                # meaningful task record encountered for each ID.
                record = {
                    "task_id": task_id,
                    "task_name": str(first_value(node, TASK_NAME_KEYS, task_id)),
                    "estimated_effort_hours": effort_value,
                    "depends_on": normalize_dependencies(
                        first_value(node, DEPENDENCY_KEYS, [])
                    ),
                    "parent_task_id": node.get("parent_task_id"),
                    "item_type": node.get("item_type", ""),
                }
                if task_id not in found:
                    found[task_id] = record

        for value in node.values():
            extract_tasks(value, found)

    elif isinstance(node, list):
        for item in node:
            extract_tasks(item, found)


def load_duration_tasks(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(
            f"Duration output not found: {path}\n"
            "Run integrated_requirement_duration_pipeline.py first."
        )

    with path.open("r", encoding="utf-8-sig") as file:
        data = json.load(file)

    found: Dict[str, Dict[str, Any]] = {}
    extract_tasks(data, found)

    tasks = list(found.values())
    if not tasks:
        raise ValueError(
            "No task records with IDs and effort-hour estimates were found in "
            f"{path}.\nPlease share this JSON's structure so we can map its fields."
        )

    # Avoid scheduling parent summary tasks when executable subtasks exist.
    executable = [
        task for task in tasks
        if task.get("item_type") == "subtask"
        or task.get("parent_task_id") is not None
    ]
    if executable:
        tasks = executable

    return tasks


def next_workday(day: date) -> date:
    while not is_working_day(day):
        day += timedelta(days=1)
    return day


def add_working_days(start: date, count: int) -> date:
    """Return the date after count working days; count=1 means next workday."""
    current = start
    remaining = count
    while remaining > 0:
        current += timedelta(days=1)
        if is_working_day(current):
            remaining -= 1
    return current


def build_candidate_map(hybrid_path: Path) -> Dict[str, List[Dict[str, Any]]]:
    if not hybrid_path.exists():
        raise FileNotFoundError(
            f"Hybrid assignment output not found: {hybrid_path}\n"
            "Run hybrid_resource_assignment.py first."
        )

    candidates = pd.read_csv(hybrid_path)
    required = {
        "task_id", "member_id", "resource_eligible",
        "ml_suitability_probability", "recommendation"
    }
    missing = required - set(candidates.columns)
    if missing:
        raise ValueError(f"Hybrid CSV is missing columns: {sorted(missing)}")

    candidates["resource_eligible"] = (
        candidates["resource_eligible"].astype(str).str.lower().isin(["true", "1", "yes"])
    )
    candidates["ml_suitability_probability"] = pd.to_numeric(
        candidates["ml_suitability_probability"], errors="coerce"
    ).fillna(0.0)

    if "remaining_capacity_hours" in candidates.columns:
        candidates["remaining_capacity_hours"] = pd.to_numeric(
            candidates["remaining_capacity_hours"], errors="coerce"
        ).fillna(0.0)
    else:
        candidates["remaining_capacity_hours"] = float("inf")

    if "daily_capacity_hours" in candidates.columns:
        candidates["daily_capacity_hours"] = pd.to_numeric(
            candidates["daily_capacity_hours"], errors="coerce"
        ).fillna(HOURS_PER_WORKDAY)
    else:
        candidates["daily_capacity_hours"] = HOURS_PER_WORKDAY

    candidates = candidates[
        candidates["resource_eligible"]
        & (candidates["ml_suitability_probability"] >= MIN_ML_SUITABILITY)
        & (candidates["recommendation"].astype(str).str.upper() != "NOT_ELIGIBLE")
    ].copy()

    result: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for _, row in candidates.iterrows():
        result[str(row["task_id"])].append(row.to_dict())

    for task_id in result:
        result[task_id].sort(
            key=lambda row: row["ml_suitability_probability"], reverse=True
        )
    return result


def allocate_task(
    task: Dict[str, Any],
    candidates: List[Dict[str, Any]],
    earliest_start: date,
    member_load: Dict[str, Dict[date, float]],
    member_total_allocated: Dict[str, float],
) -> Optional[Dict[str, Any]]:
    """Allocate a task to the highest-ranked candidate with enough total capacity."""
    effort = task["estimated_effort_hours"]

    for candidate in candidates:
        member_id = str(candidate["member_id"])
        total_capacity = float(candidate.get("remaining_capacity_hours", float("inf")))
        already_allocated = member_total_allocated[member_id]

        if already_allocated + effort > total_capacity:
            continue

        daily_capacity = min(
            float(candidate.get("daily_capacity_hours", HOURS_PER_WORKDAY)),
            HOURS_PER_WORKDAY,
        )
        daily_capacity = min(daily_capacity, HOURS_PER_WORKDAY)
        if daily_capacity <= 0:
            continue

        remaining = effort
        current_day = next_workday(earliest_start)
        segments: List[Tuple[date, float]] = []

        # Work forward through the calendar, using available daily capacity.
        # A member is not double-booked beyond their daily capacity.
        while remaining > 1e-9:
            if is_working_day(current_day):
                used_today = member_load[member_id][current_day]
                available_today = max(0.0, daily_capacity - used_today)
                if available_today > 1e-9:
                    chunk = min(remaining, available_today)
                    segments.append((current_day, chunk))
                    member_load[member_id][current_day] += chunk
                    remaining -= chunk
            if remaining > 1e-9:
                current_day += timedelta(days=1)

            # Prevent an endless attempt if capacity data is inconsistent.
            if (current_day - earliest_start).days > 365:
                break

        if remaining <= 1e-9:
            member_total_allocated[member_id] += effort
            start_day = segments[0][0]
            end_day = segments[-1][0]
            return {
                "task_id": task["task_id"],
                "task_name": task["task_name"],
                "estimated_effort_hours": round(effort, 2),
                "member_id": member_id,
                "ml_suitability_probability": round(
                    float(candidate["ml_suitability_probability"]), 6
                ),
                "start_date": start_day.isoformat(),
                "end_date": end_day.isoformat(),
                "working_days": len({day for day, _ in segments}),
                "daily_allocation": [
                    {"date": day.isoformat(), "hours": round(hours, 2)}
                    for day, hours in segments
                ],
                "status": "BASELINE_SCHEDULED",
            }

        # Roll back provisional daily allocation if this candidate could not
        # complete the task.
        for day, hours in segments:
            member_load[member_id][day] -= hours

    return None


def topological_order(tasks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    by_id = {task["task_id"]: task for task in tasks}
    pending = set(by_id)
    ordered: List[Dict[str, Any]] = []

    while pending:
        ready = [
            task_id for task_id in pending
            if all(dep not in by_id or dep not in pending
                   for dep in by_id[task_id]["depends_on"])
        ]
        if not ready:
            cycle_or_missing = {
                task_id: [
                    dep for dep in by_id[task_id]["depends_on"]
                    if dep in pending
                ]
                for task_id in pending
            }
            raise ValueError(
                "Dependency cycle detected among tasks, or unresolved dependency "
                f"references remain: {cycle_or_missing}"
            )

        ready.sort()
        for task_id in ready:
            ordered.append(by_id[task_id])
            pending.remove(task_id)

    return ordered


def main():
    print("=" * 65)
    print("COMPONENT 3 - INITIAL SCHEDULING ENGINE")
    print("=" * 65)

    project_config = load_project_config(PROJECT_CONFIG)
    print(f"Loaded project configuration: {PROJECT_CONFIG}")

    tasks = load_duration_tasks(DURATION_JSON)
    candidate_map = build_candidate_map(HYBRID_CSV)

    task_ids = {task["task_id"] for task in tasks}
    scheduled: Dict[str, Dict[str, Any]] = {}
    member_load: Dict[str, Dict[date, float]] = defaultdict(lambda: defaultdict(float))
    member_total_allocated: Dict[str, float] = defaultdict(float)
    unscheduled: List[Dict[str, str]] = []

    ordered_tasks = topological_order(tasks)

    for task in ordered_tasks:
        missing_candidates = candidate_map.get(task["task_id"], [])
        if not missing_candidates:
            unscheduled.append({
                "task_id": task["task_id"],
                "reason": "No eligible hybrid resource candidate found for this task."
            })
            continue

        dependency_end_dates = []
        blocked_dependencies = []
        for dependency_id in task["depends_on"]:
            if dependency_id in task_ids and dependency_id not in scheduled:
                blocked_dependencies.append(dependency_id)
            elif dependency_id in scheduled:
                dependency_end_dates.append(
                    date.fromisoformat(scheduled[dependency_id]["end_date"])
                )

        if blocked_dependencies:
            unscheduled.append({
                "task_id": task["task_id"],
                "reason": (
                    "Waiting for prerequisite task(s) that were not scheduled: "
                    + ", ".join(blocked_dependencies)
                )
            })
            continue

        earliest_start = PROJECT_START_DATE
        if dependency_end_dates:
            earliest_start = max(
                earliest_start,
                max(dependency_end_dates) + timedelta(days=1)
            )

        allocation = allocate_task(
            task,
            missing_candidates,
            earliest_start,
            member_load,
            member_total_allocated,
        )

        if allocation is None:
            unscheduled.append({
                "task_id": task["task_id"],
                "reason": (
                    "No eligible candidate had enough remaining capacity to "
                    "schedule this task."
                )
            })
        else:
            scheduled[task["task_id"]] = allocation

    # Sprint window is measured in working days from the configured start date.
    sprint_end_date = add_working_days(PROJECT_START_DATE, SPRINT_WORKING_DAYS - 1)
    for item in scheduled.values():
        item["within_configured_sprint"] = (
            date.fromisoformat(item["end_date"]) <= sprint_end_date
        )
        if not item["within_configured_sprint"]:
            item["status"] = "SCHEDULED_OUTSIDE_SPRINT"

    output = {
        "schedule_name": "Initial Baseline Schedule",
        "project_start_date": PROJECT_START_DATE.isoformat(),
        "hours_per_workday": HOURS_PER_WORKDAY,
        "working_days": project_config["working_days"],
        "daily_work_start_time": DAILY_WORK_START_TIME,
        "holidays": sorted(day.isoformat() for day in HOLIDAYS),
        "sprint_working_days": SPRINT_WORKING_DAYS,
        "sprint_end_date": sprint_end_date.isoformat(),
        "project_config_snapshot": project_config,
        "scheduling_method": "Dependency-aware greedy resource-constrained scheduling",
        "scheduled_task_count": len(scheduled),
        "unscheduled_task_count": len(unscheduled),
        "scheduled_tasks": list(scheduled.values()),
        "unscheduled_tasks": unscheduled,
        "limitations": [
            "This initial version assigns one primary team member per task.",
            "Project-configured public holidays are skipped; individual member leave calendars still need integration.",
            "Multi-member effort splitting and adaptive re-optimization are later steps.",
            "The schedule uses synthetic-model effort estimates unless real project data is supplied."
        ]
    }

    OUTPUT_DIR.mkdir(exist_ok=True)
    with SCHEDULE_JSON.open("w", encoding="utf-8") as file:
        json.dump(output, file, indent=4)

    flat_rows = []
    for item in scheduled.values():
        flat_rows.append({
            "task_id": item["task_id"],
            "task_name": item["task_name"],
            "estimated_effort_hours": item["estimated_effort_hours"],
            "member_id": item["member_id"],
            "ml_suitability_probability": item["ml_suitability_probability"],
            "start_date": item["start_date"],
            "end_date": item["end_date"],
            "working_days": item["working_days"],
            "within_configured_sprint": item["within_configured_sprint"],
            "status": item["status"],
        })

    pd.DataFrame(flat_rows).to_csv(SCHEDULE_CSV, index=False, encoding="utf-8-sig")

    print(f"Project start date: {PROJECT_START_DATE}")
    print(f"Working hours per day: {HOURS_PER_WORKDAY}")
    print(f"Working days: {', '.join(project_config['working_days'])}")
    print(f"Daily start time: {DAILY_WORK_START_TIME}")
    print(f"Sprint length: {SPRINT_WORKING_DAYS} working days")
    print(f"Configured holidays: {len(HOLIDAYS)}")
    print(f"Sprint end date: {sprint_end_date}")
    print("-" * 65)
    print(f"Tasks found: {len(tasks)}")
    print(f"Tasks scheduled: {len(scheduled)}")
    print(f"Tasks not scheduled: {len(unscheduled)}")

    if scheduled:
        print("\nBASELINE SCHEDULE")
        print(pd.DataFrame(flat_rows).to_string(index=False))

    if unscheduled:
        print("\nUNSCHEDULED TASKS")
        for item in unscheduled:
            print(f"{item['task_id']}: {item['reason']}")

    print("\nSaved files:")
    print(f"  {SCHEDULE_CSV}")
    print(f"  {SCHEDULE_JSON}")
    print("\nReview the schedule and unscheduled-task reasons before using it as a baseline.")


if __name__ == "__main__":
    main()
