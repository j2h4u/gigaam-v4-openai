import io

import pytest
from starlette.datastructures import FormData, UploadFile

from gigaam_service.openai_protocol import format_result, record_form_metrics, requested_timecodes, validate_form
from gigaam_service.transcription import Result

RESULT: Result = {
    "text": "привет мир. пока",
    "duration": 3.5,
    "segments": [
        {
            "text": "привет мир.",
            "start": 0.0,
            "end": 2.0,
            "words": [{"word": "привет", "start": 0.0, "end": 1.0}, {"word": "мир.", "start": 1.0, "end": 2.0}],
        },
        {"text": "пока", "start": 2.5, "end": 3.5, "words": [{"word": "пока", "start": 2.5, "end": 3.5}]},
    ],
}
SEGMENTS = [
    {"id": 0, "start": 0.0, "end": 2.0, "text": "привет мир."},
    {"id": 1, "start": 2.5, "end": 3.5, "text": "пока"},
]
WORDS = [
    {"word": "привет", "start": 0.0, "end": 1.0},
    {"word": "мир.", "start": 1.0, "end": 2.0},
    {"word": "пока", "start": 2.5, "end": 3.5},
]


def audio() -> UploadFile:
    return UploadFile(io.BytesIO(b"abc"), size=3, filename="a.wav")


def check(**fields: str | UploadFile | None) -> str | None:
    form = FormData([(name, value) for name, value in fields.items() if value is not None])
    return validate_form(form, form.get("file"), form.get("model"), form.get("response_format", "json"))


@pytest.mark.parametrize("model", ["gigaam-v4", "whisper-1"])
@pytest.mark.parametrize("response_format", [None, "json", "text", "verbose_json"])
@pytest.mark.parametrize("stream", [None, "", "false", "False", "0"])
def test_accepts_supported_requests(model: str, response_format: str | None, stream: str | None) -> None:
    assert check(file=audio(), model=model, response_format=response_format, stream=stream) is None


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"model": "gigaam-v4"}, "An audio file is required"),
        ({"file": "not-a-file", "model": "gigaam-v4"}, "An audio file is required"),
        ({"file": audio()}, "Use model gigaam-v4"),
        ({"file": audio(), "model": "gpt-4o-transcribe"}, "Use model gigaam-v4"),
        (
            {"file": audio(), "model": "gigaam-v4", "response_format": "srt"},
            "Supported response formats: json, text, verbose_json",
        ),
        ({"file": audio(), "model": "gigaam-v4", "stream": "true"}, "Streaming is not supported"),
        ({"file": audio(), "model": "gigaam-v4", "stream": "1"}, "Streaming is not supported"),
    ],
)
def test_rejects_unsupported_requests(fields: dict[str, str | UploadFile], message: str) -> None:
    assert check(**fields) == message


@pytest.mark.parametrize(
    ("items", "response_format", "expected"),
    [
        ([("timestamp_granularities[]", "word")], "json", []),
        ([("timestamp_granularities[]", "word")], "text", []),
        ([], "verbose_json", []),
        (
            [("timestamp_granularities[]", "word"), ("timestamp_granularities", "segment")],
            "verbose_json",
            ["word", "segment"],
        ),
        ([("timestamp_granularities[]", "char"), ("timestamp_granularities[]", "word")], "verbose_json", ["word"]),
    ],
)
def test_requested_timecodes(
    items: list[tuple[str, str | UploadFile]], response_format: str, expected: list[str]
) -> None:
    assert requested_timecodes(FormData(items), response_format) == expected


def test_records_metrics_for_a_minimal_request() -> None:
    metrics: dict[str, object] = {"metrics_version": 6}

    record_form_metrics(metrics, FormData([("file", audio()), ("model", "whisper-1")]), [])

    assert metrics == {
        "metrics_version": 6,
        "upload_bytes": 3,
        "prompt_ignored": False,
        "ignored_options": [],
        "form_fields": ["file", "model"],
        "unknown_option_count": 0,
        "requested_model": "whisper-1",
        "response_format": "json",
        "timestamp_granularities": [],
        "stream": None,
    }


def test_records_ignored_unknown_and_unsafe_values() -> None:
    form = FormData(
        [
            ("file", "text instead of upload"),
            ("model", "gpt-4o"),
            ("response_format", "srt"),
            ("stream", "yes"),
            ("language", "de"),
            ("prompt", "имена"),
            ("temperature", "0"),
            ("timestamp_granularities[]", "char"),
            ("extra_option", "x"),
            ("bad name!", "x"),
        ]
    )
    metrics: dict[str, object] = {}

    record_form_metrics(metrics, form, [])

    assert metrics == {
        "upload_bytes": None,
        "prompt_ignored": True,
        "ignored_options": ["language", "prompt", "timestamp_granularities"],
        "form_fields": [
            "extra_option",
            "file",
            "language",
            "model",
            "prompt",
            "response_format",
            "stream",
            "temperature",
            "timestamp_granularities[]",
        ],
        "unknown_option_count": 2,
        "requested_model": None,
        "response_format": None,
        "timestamp_granularities": [],
        "stream": None,
    }


def test_formats_text_and_json() -> None:
    assert format_result(RESULT, "text", [], "ru") == "привет мир. пока"
    assert format_result(RESULT, "json", [], "ru") == {"text": "привет мир. пока"}


@pytest.mark.parametrize(
    ("granularities", "parts"),
    [
        ([], {"segments": SEGMENTS}),
        (["segment"], {"segments": SEGMENTS}),
        (["word"], {"words": WORDS}),
        (["word", "segment"], {"segments": SEGMENTS, "words": WORDS}),
    ],
)
def test_formats_verbose_json(granularities: list[str], parts: dict[str, object]) -> None:
    assert format_result(RESULT, "verbose_json", granularities, "en") == {
        "task": "transcribe",
        "language": "english",
        "duration": 3.5,
        "text": "привет мир. пока",
        **parts,
    }


@pytest.mark.parametrize(("language", "name"), [("ru", "russian"), ("de", "unknown"), (None, "unknown")])
def test_verbose_json_names_the_language(language: str | None, name: str) -> None:
    body = format_result(RESULT, "verbose_json", ["segment"], language)

    assert isinstance(body, dict)
    assert body["language"] == name


def test_verbose_json_language_from_an_upload_is_unknown() -> None:
    body = format_result(RESULT, "verbose_json", ["segment"], audio())

    assert isinstance(body, dict)
    assert body["language"] == "unknown"
