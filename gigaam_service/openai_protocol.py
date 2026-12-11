"""OpenAI transcription form: validation, request metrics and response bodies."""

from starlette.datastructures import FormData, UploadFile

from gigaam_service.config import MODEL
from gigaam_service.transcription import Result

MODELS = frozenset({MODEL.name, "whisper-1"})
RESPONSE_FORMATS = ("json", "text", "verbose_json")
OPTIONAL_DEFAULTS: dict[str, tuple[str | None, ...]] = {
    "language": (None, "", "ru", "en"),
    "prompt": (None, ""),
    "temperature": (None, "", "0", "0.0"),
    "chunking_strategy": (None, "auto"),
}
FORM_FIELDS = {"file", "model", "response_format", "stream", "timestamp_granularities[]", "timestamp_granularities"}
LANGUAGES = {"ru": "russian", "en": "english"}


def _supplied_timecodes(form: FormData) -> list[str | UploadFile]:
    return form.getlist("timestamp_granularities[]") + form.getlist("timestamp_granularities")


def requested_timecodes(form: FormData, response_format: str | UploadFile) -> list[str]:
    if response_format != "verbose_json":
        return []
    return [value for value in _supplied_timecodes(form) if isinstance(value, str) and value in {"segment", "word"}]


def _logged(value: str | UploadFile) -> object:
    if isinstance(value, UploadFile):
        return {"filename": value.filename, "content_type": value.content_type, "size": value.size}
    return value


def _field_value(form: FormData, name: str) -> object:
    values = [_logged(value) for value in form.getlist(name)]
    return values[0] if len(values) == 1 else values


def _ignored_options(form: FormData, granularities: list[str]) -> dict[str, object]:
    ignored = {
        name: _field_value(form, name) for name, defaults in OPTIONAL_DEFAULTS.items() if form.get(name) not in defaults
    }
    dropped = [value for value in _supplied_timecodes(form) if value not in granularities]
    if dropped:
        ignored["timestamp_granularities"] = [_logged(value) for value in dropped]
    return ignored


def record_form_metrics(metrics: dict[str, object], form: FormData, granularities: list[str]) -> None:
    file = form.get("file")
    model = form.get("model")
    response_format = form.get("response_format", "json")
    stream = form.get("stream")
    unknown = sorted(set(form) - FORM_FIELDS - OPTIONAL_DEFAULTS.keys())
    metrics.update(
        upload_bytes=file.size if isinstance(file, UploadFile) else None,
        ignored_options=_ignored_options(form, granularities),
        unknown_fields={name: _field_value(form, name) for name in unknown},
        form_fields=sorted(form),
        requested_model=model if model in MODELS else None,
        response_format=response_format if response_format in RESPONSE_FORMATS else None,
        timestamp_granularities=granularities,
        stream=stream if stream in ("true", "false", "True", "False", "0", "1") else None,
    )


def validate_form(
    form: FormData,
    file: str | UploadFile | None,
    model: str | UploadFile | None,
    response_format: str | UploadFile,
) -> str | None:
    if not isinstance(file, UploadFile):
        return "An audio file is required"
    if model not in MODELS:
        return f"Use model {MODEL.name}"
    if response_format not in RESPONSE_FORMATS:
        return f"Supported response formats: {', '.join(RESPONSE_FORMATS)}"
    if form.get("stream") not in (None, "", "false", "False", "0"):
        return "Streaming is not supported"
    return None


def format_result(
    result: Result,
    response_format: str | UploadFile,
    granularities: list[str],
    language: str | UploadFile | None,
) -> str | dict[str, object]:
    """Return plain text for ``text`` and a JSON body for the other formats."""
    text = result["text"]
    if response_format == "text":
        return text
    if response_format == "json":
        return {"text": text}
    response: dict[str, object] = {
        "task": "transcribe",
        "language": LANGUAGES.get(language, "unknown") if isinstance(language, str) else "unknown",
        "duration": result["duration"],
        "text": text,
    }
    if not granularities or "segment" in granularities:
        response["segments"] = [
            {"id": i, "start": segment["start"], "end": segment["end"], "text": segment["text"]}
            for i, segment in enumerate(result["segments"])
        ]
    if "word" in granularities:
        response["words"] = [word for segment in result["segments"] for word in segment["words"]]
    return response
