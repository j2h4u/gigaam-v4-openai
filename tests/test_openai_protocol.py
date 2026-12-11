import io
import json

import pytest
from starlette.datastructures import FormData, Headers, UploadFile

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
    metrics: dict[str, object] = {"metrics_version": 7}

    record_form_metrics(metrics, FormData([("file", audio()), ("model", "whisper-1"), ("prompt", "")]), [])

    assert metrics == {
        "metrics_version": 7,
        "upload_bytes": 3,
        "ignored_options": {},
        "unknown_fields": {},
        "form_fields": ["file", "model", "prompt"],
        "requested_model": "whisper-1",
        "response_format": "json",
        "timestamp_granularities": [],
        "stream": None,
    }


def test_records_ignored_and_unknown_values_in_full() -> None:
    prompt = "Имена: Анна, Борис. " * 200
    attachment = UploadFile(
        io.BytesIO(b"hint"), size=4, filename="hint.txt", headers=Headers({"content-type": "text/plain"})
    )
    form = FormData(
        [
            ("file", "text instead of upload"),
            ("model", "gpt-4o"),
            ("response_format", "verbose_json"),
            ("stream", "yes"),
            ("language", "de"),
            ("prompt", prompt),
            ("temperature", "0.2"),
            ("chunking_strategy", "manual"),
            ("timestamp_granularities[]", "word"),
            ("timestamp_granularities[]", "char"),
            ("client_hint", "dictation"),
            ("tag", "a"),
            ("tag", "b"),
            ("attachment", attachment),
            ('bad "name"\n!', "x"),
        ]
    )
    metrics: dict[str, object] = {}

    record_form_metrics(metrics, form, ["word"])

    assert metrics == {
        "upload_bytes": None,
        "ignored_options": {
            "language": "de",
            "prompt": prompt,
            "temperature": "0.2",
            "chunking_strategy": "manual",
            "timestamp_granularities": ["word", "char"],
        },
        "unknown_fields": {
            "attachment": {"filename": "hint.txt", "content_type": "text/plain", "size": 4},
            'bad "name"\n!': "x",
            "client_hint": "dictation",
            "tag": ["a", "b"],
        },
        "form_fields": [
            "attachment",
            'bad "name"\n!',
            "chunking_strategy",
            "client_hint",
            "file",
            "language",
            "model",
            "prompt",
            "response_format",
            "stream",
            "tag",
            "temperature",
            "timestamp_granularities[]",
        ],
        "requested_model": None,
        "response_format": "verbose_json",
        "timestamp_granularities": ["word"],
        "stream": None,
    }
    assert json.loads(json.dumps(metrics, ensure_ascii=False)) == metrics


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
