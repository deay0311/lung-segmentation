"""Read user-provided, local patient links without publishing study identifiers."""

import json
import re


def load_patient_groups(path):
    try:
        groups = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        raise ValueError("Provide local data/private/patient_groups.json before validation.") from exc
    if not isinstance(groups, list):
        raise ValueError("Patient groups must be an array of arrays of case stems.")
    for group in groups:
        if (
            not isinstance(group, list)
            or len(group) < 2
            or not all(isinstance(stem, str) and re.fullmatch(r"MCUCXR_\d+_[01]", stem) for stem in group)
            or len(set(group)) != len(group)
        ):
            raise ValueError("Each patient group needs at least two distinct valid case stems.")
    return groups
