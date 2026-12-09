"""``--text-tokens auto``: count what a request needs, then size the budget to fit it."""

import argparse
import json
from pathlib import Path

import pytest
from PIL import Image
from tokenizers import Tokenizer, models, pre_tokenizers

from h3stream import cli
from h3stream.config import DEFAULT_TEXT_TOKENS, MAX_TEXT_TOKENS, H3Request
from h3stream.text_budget import (
    AUTO_TEXT_TOKENS,
    TextTokenBudgetError,
    TextTokenNeed,
    fit_text_tokens_budget,
    image_vision_tokens,
    largest_fitting_size,
    measure_text_tokens,
    parse_text_tokens,
)


def _word_level_tokenizer(path: Path) -> Path:
    """Save a tokenizer with one token per whitespace-separated word (punctuation stays attached)."""

    vocabulary = {"[UNK]": 0}
    for word in ("<Picture", "<Audio", "1>:"):
        vocabulary.setdefault(word, len(vocabulary))
    tokenizer = Tokenizer(models.WordLevel(vocabulary, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(path))
    return path


def _words(count: int) -> str:
    return " ".join(f"w{index}" for index in range(count))


def _models(tmp_path: Path) -> Path:
    """A model directory holding only the tokenizer file the budget measurement reads."""

    return _word_level_tokenizer(tmp_path / "tokenizer.json").parent


def test_text_tokens_flag_accepts_auto_or_a_bounded_integer():
    assert parse_text_tokens("384") == 384
    assert parse_text_tokens(" Auto ") == AUTO_TEXT_TOKENS
    for value in ("0", str(MAX_TEXT_TOKENS + 1), "-1", "many"):
        with pytest.raises(argparse.ArgumentTypeError):
            parse_text_tokens(value)


@pytest.mark.parametrize(
    ("required", "budget"),
    [(1, 256), (DEFAULT_TEXT_TOKENS, 256), (257, 320), (302, 320), (2000, 2048), (MAX_TEXT_TOKENS, 2048)],
)
def test_budget_rounds_up_to_64s_and_never_drops_below_the_default(required, budget):
    need = TextTokenNeed(prompt=required, vision_blocks=0, labels=0)
    assert fit_text_tokens_budget(need) == budget


def test_budget_refuses_what_the_text_path_cannot_hold():
    need = TextTokenNeed(prompt=MAX_TEXT_TOKENS + 1, vision_blocks=0, labels=0)
    with pytest.raises(TextTokenBudgetError, match="2049 text-encoder tokens"):
        fit_text_tokens_budget(need)


def test_image_rows_match_the_runner_check():
    image = Image.new("RGB", (640, 384))
    assert image_vision_tokens(image) == (384 // 32) * (640 // 32) + 3


def test_measure_splits_prompt_vision_blocks_and_labels(tmp_path):
    tokenizer = _word_level_tokenizer(tmp_path / "tokenizer.json")
    frame = tmp_path / "frame.png"
    Image.new("RGB", (640, 384)).save(frame)
    reference = tmp_path / "reference.png"
    Image.new("RGB", (320, 320)).save(reference)
    audio = tmp_path / "voice.wav"
    audio.write_bytes(b"RIFF")

    keyframe = measure_text_tokens(tokenizer, H3Request(prompt="a red fox", first_frame=str(frame)))
    assert (keyframe.prompt, keyframe.vision_blocks, keyframe.labels) == (3, 243, 2)
    assert keyframe.image_sizes == ((640, 384),)

    refs = measure_text_tokens(
        tokenizer,
        H3Request(prompt="a red fox", reference_images=(str(reference),), reference_audios=(str(audio),)),
    )
    assert (refs.prompt, refs.vision_blocks, refs.labels) == (3, 103, 4)
    assert refs.image_sizes == ((320, 320),)


@pytest.mark.parametrize(
    ("width", "height", "rows", "expected"),
    [(1672, 941, 518, (960, 544)), (1672, 941, 3, (0, 0)), (640, 384, 10_000, (640, 384))],
)
def test_largest_fitting_size_keeps_the_aspect_ratio(width, height, rows, expected):
    assert largest_fitting_size(width, height, rows) == expected


def test_over_the_cap_names_the_largest_images_that_fit(tmp_path):
    tokenizer = _word_level_tokenizer(tmp_path / "tokenizer.json")
    large = tmp_path / "large.png"
    Image.new("RGB", (1672, 941)).save(large)
    prompt = _words(1000)
    request = H3Request(prompt=prompt, reference_images=(str(large), str(large)))

    # 1000 prompt + 2 * (1508 vision + 3) + 2 * 2 label tokens; each image may then keep
    # (2048 - 1000 - 4) // 2 rows.
    with pytest.raises(TextTokenBudgetError, match="needs 4026 text-encoder tokens") as refused:
        fit_text_tokens_budget(measure_text_tokens(tokenizer, request))
    assert "each takes at most 522 text-encoder rows" in str(refused.value)
    assert "image 1 at most about 960x544, image 2 at most about 960x544" in str(refused.value)

    # Following the advice makes the same request fit under the cap.
    small = tmp_path / "small.png"
    Image.new("RGB", (960, 544)).save(small)
    shrunk = measure_text_tokens(tokenizer, H3Request(prompt=prompt, reference_images=(str(small), str(small))))
    assert fit_text_tokens_budget(shrunk) == MAX_TEXT_TOKENS


def test_over_the_cap_with_no_room_left_for_the_image(tmp_path):
    tokenizer = _word_level_tokenizer(tmp_path / "tokenizer.json")
    frame = tmp_path / "frame.png"
    Image.new("RGB", (640, 384)).save(frame)
    request = H3Request(prompt=_words(MAX_TEXT_TOKENS), first_frame=str(frame))
    with pytest.raises(TextTokenBudgetError, match="leave no room for this image"):
        fit_text_tokens_budget(measure_text_tokens(tokenizer, request))


def test_text_only_request_needs_no_image_library(tmp_path, monkeypatch):
    import sys

    tokenizer = _word_level_tokenizer(tmp_path / "tokenizer.json")
    monkeypatch.setitem(sys.modules, "PIL", None)
    need = measure_text_tokens(tokenizer, H3Request(prompt="a red fox"))
    assert (need.prompt, need.vision_blocks, need.labels) == (3, 0, 0)


def test_request_builder_needs_no_models_while_auto_is_unresolved():
    request = cli._request_from_args(cli.build_parser().parse_args(["generate"]))
    assert request.text_tokens_budget == DEFAULT_TEXT_TOKENS


def test_plan_auto_is_the_default_and_sizes_the_budget(tmp_path, capsys):
    model_dir = _models(tmp_path)
    for extra in ([], ["--text-tokens", "auto"]):
        assert cli.main(["plan", "--model-dir", str(model_dir), "--prompt", _words(302), "--json", *extra]) == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["request"]["text_tokens_budget"] == 320
        assert payload["text_tokens"] == {
            "mode": "auto",
            "budget": 320,
            "required": 302,
            "prompt": 302,
            "vision_blocks": 0,
            "labels": 0,
        }


def test_plan_counts_a_keyframe_image(tmp_path, capsys):
    model_dir = _models(tmp_path)
    frame = tmp_path / "frame.png"
    Image.new("RGB", (640, 384)).save(frame)
    assert cli.main(["plan", "--model-dir", str(model_dir), "--prompt", _words(200), "--first-frame", str(frame), "--json"]) == 0
    report = json.loads(capsys.readouterr().out)["text_tokens"]
    assert report["required"] == 200 + 243 + 2
    assert report["budget"] == 448


def test_explicit_budget_stays_a_strict_cap(tmp_path, capsys):
    assert cli.main(["plan", "--prompt", _words(900), "--text-tokens", "384", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["request"]["text_tokens_budget"] == 384
    assert "text_tokens" not in payload


def test_plan_without_a_tokenizer_keeps_the_default_and_says_so(tmp_path, capsys):
    assert cli.main(["plan", "--model-dir", str(tmp_path / "nowhere"), "--prompt", _words(302)]) == 0
    assert "暂按默认 256 估算" in capsys.readouterr().out


def test_prepare_records_the_resolved_budget(tmp_path):
    model_dir = _models(tmp_path)
    run_root = tmp_path / "runs"
    assert cli.main(["prepare", "--model-dir", str(model_dir), "--run-root", str(run_root), "--prompt", _words(302)]) == 0
    run_dir = next(run_root.glob("h3-*"))
    assert json.loads((run_dir / "request.json").read_text(encoding="utf-8"))["text_tokens_budget"] == 320
    assert json.loads((run_dir / "plan.json").read_text(encoding="utf-8"))["text_tokens"]["budget"] == 320


def test_generate_refuses_to_guess_without_a_tokenizer(tmp_path, capsys):
    code = cli.main(
        [
            "generate",
            "--model-dir",
            str(tmp_path / "nowhere"),
            "--run-dir",
            str(tmp_path / "run"),
            "--output",
            str(tmp_path / "out.mp4"),
            "--i-understand-experimental",
        ]
    )
    captured = capsys.readouterr()
    assert code == 2
    assert "文字预算无法确定" in captured.err and "--text-tokens auto" in captured.err
    assert not (tmp_path / "run").exists()


def test_generate_stops_when_the_request_outgrows_the_cap(tmp_path, capsys):
    model_dir = _models(tmp_path)
    code = cli.main(
        [
            "generate",
            "--model-dir",
            str(model_dir),
            "--run-dir",
            str(tmp_path / "run"),
            "--prompt",
            _words(MAX_TEXT_TOKENS + 1),
            "--i-understand-experimental",
        ]
    )
    captured = capsys.readouterr()
    assert code == 2
    assert "2049 text-encoder tokens" in captured.err
    assert not (tmp_path / "run").exists()
