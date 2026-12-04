"""Default profile names use the sampling hour in UTC."""
from datetime import UTC, datetime


def default_output_stem(sample):
    timestamp = datetime.fromisoformat(sample["DATE_TIME"])
    if timestamp.tzinfo is None:
        raise ValueError("Sample DATE_TIME must include a UTC offset")
    identifier = str(sample["ID"])
    if not identifier or any(c in identifier for c in ("/", "\\")) or identifier in {".", ".."}:
        raise ValueError("Sample ID must be usable as a filename")
    return f"{timestamp.astimezone(UTC):%Y%m%dZ%H00}_{identifier}"
