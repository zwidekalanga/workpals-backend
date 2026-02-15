"""Shared patch applicator for applying fix patches to structured CV data.

Used by both pdf_builder (for export) and scoring service (for rescore).
"""

import copy
import json
from typing import Any


def apply_structured_patches(
    structured: dict[str, Any],
    fix_patches: dict[str, Any],
    applied_patches: list[int],
) -> dict[str, Any]:
    """Apply patches to structured CV data.

    Modifies a copy of the structured data based on applied patch indices.
    Supports section-level patches (professional_summary, skills) and
    role-level experience patches via role_index.
    """
    data = copy.deepcopy(structured)
    patches = fix_patches.get("patches", [])

    for idx in applied_patches:
        if idx < 0 or idx >= len(patches):
            continue
        patch = patches[idx]
        section = patch.get("section", "")
        patched = patch.get("patched", "")
        if not patched:
            continue

        if section == "professional_summary":
            data["professional_summary"] = patched

        elif section == "experience":
            role_index = patch.get("role_index")
            experience = data.get("experience", [])
            if role_index is not None and 0 <= role_index < len(experience):
                try:
                    bullets = json.loads(patched)
                    if isinstance(bullets, list):
                        experience[role_index]["description"] = bullets
                    else:
                        experience[role_index]["description"] = [patched]
                except (ValueError, TypeError):
                    experience[role_index]["description"] = [
                        line.strip() for line in patched.split("\n") if line.strip()
                    ]

        elif section == "skills":
            try:
                skills_data = json.loads(patched)
                if isinstance(skills_data, list):
                    data["skills"] = skills_data
            except (ValueError, TypeError):
                names = [s.strip() for s in patched.split(",") if s.strip()]
                data["skills"] = [{"name": n} for n in names]

    return data
