
from pathlib import Path
import json

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from typing import Any, Dict, Optional
from pydantic import BaseModel, Field
from nlp.requirements_to_tasks_pipeline_v18 import (
    run_requirements_to_tasks_pipeline,
)

app = FastAPI(
    title="InSpiD TECH Component 3 API",
    description="API for requirement-driven adaptive scheduling",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = Path(__file__).resolve().parent

PROJECT_DIR = (
    BASE_DIR / "output" / "projects" / "PROJECT-001"
)

REVIEW_FILE = PROJECT_DIR / "project_pm_review_duration.json"
APPROVED_FILE = PROJECT_DIR / "project_approved_duration.json"


class RequirementInput(BaseModel):
    requirement_id: str = Field(..., min_length=1)
    description: str = Field(..., min_length=1)

    acceptance_criteria: list[Dict[str, Any]] = Field(
        default_factory=list
    )

    project_config: Dict[str, Any] = Field(
        default_factory=dict
    )

    domain_id: Optional[str] = None

    min_confidence: float = Field(
        default=0.80,
        ge=0,
        le=1
    )

    resource_capacity: Optional[Dict[str, Any]] = None

    quality_config: Optional[Dict[str, Any]] = None


@app.get("/health")
def health_check():
    return {
        "success": True,
        "message": "Component 3 API is running"
    }


@app.get("/api/projects/{project_id}/status")
def get_project_status(project_id: str):

    if project_id != "PROJECT-001":
        raise HTTPException(
            status_code=404,
            detail="Project not found"
        )

    if not REVIEW_FILE.exists():
        raise HTTPException(
            status_code=404,
            detail="Project review file not found"
        )

    try:
        with open(REVIEW_FILE, "r", encoding="utf-8") as file:
            review = json.load(file)

        summary = review.get("summary", {})
        approval = review.get("approval_details", {})
        model = review.get("duration_model", {})

        return {
            "success": True,
            "project_id": review.get("project_id"),
            "project_name": review.get("project_name"),
            "pipeline_version": review.get("pipeline_version"),

            "summary": {
                "requirement_count": summary.get("requirement_count"),
                "parent_task_count": summary.get("parent_task_count"),
                "subtask_count": summary.get("subtask_count"),
                "dependency_count": summary.get("dependency_count"),
                "total_estimated_effort_hours": summary.get(
                    "total_estimated_effort_hours"
                )
            },

            "duration_model": {
                "model_name": model.get("model_name"),
                "target_unit": model.get("target_unit"),
                "training_data": model.get("training_data")
            },

            "approval_details": approval,

            "approved_file_exists": APPROVED_FILE.exists()
        }

    except json.JSONDecodeError:
        raise HTTPException(
            status_code=500,
            detail="Project review JSON is invalid"
        )


@app.post("/api/requirements/generate-tasks")
def generate_requirement_tasks(data: RequirementInput):

    requirement = {
        "requirement_id": data.requirement_id.strip(),
        "description": data.description.strip(),
        "acceptance_criteria": data.acceptance_criteria,
    }

    if not requirement["requirement_id"]:
        raise HTTPException(
            status_code=400,
            detail="Requirement ID is required."
        )

    if not requirement["description"]:
        raise HTTPException(
            status_code=400,
            detail="Requirement description is required."
        )

    try:
        result = run_requirements_to_tasks_pipeline(
            requirement=requirement,
            project_config=data.project_config,
            domain_id=data.domain_id,
            min_confidence=data.min_confidence,
            resource_capacity=data.resource_capacity,
            quality_config=data.quality_config,
        )

        return result

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Task generation failed: {str(exc)}"
        )
