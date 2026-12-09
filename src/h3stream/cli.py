"""Command-line interface for the disk-light H3 streaming toolkit."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from datetime import datetime
import json
from pathlib import Path
import sys

from .benchmark import run_mps_probe
from .config import DEFAULT_TEXT_TOKENS, H3Request, frames_for_seconds
from .doctor import run_doctor
from .layout import build_virtual_layout, save_virtual_layout
from .manifest import format_bytes, get_artifact, iter_artifacts, total_download_size
from .planner import PlanReport, build_plan
from .runner import (
    ExperimentalConsentError,
    ModelSetError,
    generate_experimental,
    verify_model_paths,
)
from .storage import StorageError, artifact_path, download_artifact, preflight_artifacts
from .text_budget import (
    AUTO_TEXT_TOKENS,
    TextTokenBudgetError,
    fit_text_tokens_budget,
    measure_text_tokens,
    parse_text_tokens,
)


def _json(value: object) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2))


def _request_from_args(args: argparse.Namespace) -> H3Request:
    return H3Request(
        prompt=args.prompt,
        width=args.width,
        height=args.height,
        frames=frames_for_seconds(args.seconds),
        steps=args.steps,
        seed=args.seed,
        # ``auto`` is resolved against the model directory by _resolve_text_tokens; the
        # default budget stands in until then so the request can be validated on its own.
        text_tokens_budget=args.text_tokens if isinstance(args.text_tokens, int) else DEFAULT_TEXT_TOKENS,
        query_chunk=args.query_chunk,
        decode_audio=args.audio,
        lora=str(args.lora) if args.lora else "",
        lora_strength=args.lora_strength,
        schedule=args.schedule,
        max_raw_t=args.max_raw_t,
        min_raw_t=args.min_raw_t,
        final_step_size_scale=args.final_step_size_scale,
        dwd_decode=args.dwd,
        transformer_path=str(args.transformer) if args.transformer else "",
        first_frame=str(args.first_frame) if args.first_frame else "",
        last_frame=str(args.last_frame) if args.last_frame else "",
        reference_images=tuple(str(path) for path in args.reference_image) if args.reference_image else (),
        reference_audios=tuple(str(path) for path in args.reference_audio) if args.reference_audio else (),

    )


def _text_tokens_note(report: dict[str, object]) -> str:
    if report["required"] is None:
        return (
            f"文字预算（--text-tokens auto）：{report['reason']}，"
            f"暂按默认 {report['budget']} 估算；模型就位后重新运行即得准确值"
        )
    return (
        f"文字预算（--text-tokens auto）：实际需要 {report['required']} token"
        f"（提示词 {report['prompt']}、视觉块 {report['vision_blocks']}、标签 {report['labels']}），"
        f"预算设为 {report['budget']}"
    )


def _resolve_text_tokens(
    request: H3Request, args: argparse.Namespace
) -> tuple[H3Request, dict[str, object] | None]:
    """Apply ``--text-tokens``: an integer is a strict cap; ``auto`` counts the request first.

    ``generate`` needs the tokenizer anyway, so a missing one is an error there. ``plan`` and
    ``prepare`` must work before any model exists, so they keep the default budget and say so.
    Returns the request to run plus a report on what ``auto`` decided, or ``None`` when the
    caller passed an explicit integer.
    """

    if args.text_tokens != AUTO_TEXT_TOKENS:
        return request, None
    tokenizer = artifact_path(args.model_dir, get_artifact("tokenizer"))
    if not tokenizer.is_file():
        if args.command == "generate":
            raise TextTokenBudgetError(f"--text-tokens auto 要先数清提示词，但找不到分词器文件：{tokenizer}")
        return request, {
            "mode": AUTO_TEXT_TOKENS,
            "budget": request.text_tokens_budget,
            "required": None,
            "reason": f"分词器文件不存在（{tokenizer}）",
        }
    try:
        need = measure_text_tokens(tokenizer, request)
    except OSError as exc:
        raise TextTokenBudgetError(f"--text-tokens auto 读取提示词或条件文件失败：{exc}") from exc
    budget = fit_text_tokens_budget(need)
    return replace(request, text_tokens_budget=budget), {
        "mode": AUTO_TEXT_TOKENS,
        "budget": budget,
        "required": need.total,
        "prompt": need.prompt,
        "vision_blocks": need.vision_blocks,
        "labels": need.labels,
    }


def _plan_payload(plan: PlanReport, text_tokens: dict[str, object] | None) -> dict[str, object]:
    payload = plan.as_dict()
    if text_tokens is not None:
        payload["text_tokens"] = text_tokens
    return payload


def cmd_doctor(args: argparse.Namespace) -> int:
    report = run_doctor(args.model_dir, exercise_bfloat16=not args.no_mps_exercise)
    _json(report.as_dict()) if args.json else print(report.render_text())
    return 0 if report.ready else 2


def cmd_manifest(args: argparse.Namespace) -> int:
    artifacts = list(iter_artifacts(include_optional=args.audio))
    if args.json:
        _json({"total_bytes": sum(a.size for a in artifacts), "artifacts": [asdict(a) | {"url": a.url} for a in artifacts]})
    else:
        for item in artifacts:
            print(f"{item.name:30} {format_bytes(item.size):>10}  {item.repo_path}")
        print(f"合计: {format_bytes(sum(a.size for a in artifacts))}")
    return 0


def cmd_plan(args: argparse.Namespace) -> int:
    request, text_tokens = _resolve_text_tokens(_request_from_args(args), args)
    plan = build_plan(request)
    payload = _plan_payload(plan, text_tokens)
    if args.json:
        _json(payload)
    else:
        print(plan.render_text())
        if text_tokens is not None:
            print(_text_tokens_note(text_tokens))
    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        args.save.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


def cmd_download(args: argparse.Namespace) -> int:
    if not args.accept_model_license:
        print("拒绝下载：请先阅读模型仓库许可，并显式加入 --accept-model-license。", file=sys.stderr)
        return 2
    artifacts = tuple(iter_artifacts(include_optional=args.audio))

    try:
        preflight_artifacts(args.model_dir, artifacts)
        results = []
        for item in artifacts:
            def progress(done: int, total: int, *, _name: str = item.name) -> None:
                percentage = 100.0 * done / total
                print(
                    f"\r{_name}: {percentage:6.2f}%  {format_bytes(done)}/{format_bytes(total)}",
                    end="",
                    flush=True,
                )

            results.append(
                download_artifact(
                    item,
                    artifact_path(args.model_dir, item),
                    verify_sha256=not args.no_sha256,
                    progress=progress,
                )
            )
            print()
    except (StorageError, OSError) as exc:
        print(f"下载失败：{exc}", file=sys.stderr)
        return 2
    for result in results:
        print(f"完成: {result.path} ({format_bytes(result.size)})")
    return 0


def cmd_index(args: argparse.Namespace) -> int:
    try:
        layout = build_virtual_layout(args.transformer, args.text_encoder)
        save_virtual_layout(args.output, layout)
    except (OSError, ValueError) as exc:
        print(f"建立索引失败：{exc}", file=sys.stderr)
        return 2
    print(f"已写入虚拟逐层索引：{args.output}")
    print(f"组数：{len(layout['groups'])}；没有复制权重数据。")
    return 0


def cmd_benchmark(args: argparse.Namespace) -> int:
    try:
        result = run_mps_probe(sequence=args.sequence, query_chunk=args.query_chunk, full_h3_dims=args.full_h3_dims)
    except (RuntimeError, ValueError) as exc:
        print(f"基准测试失败：{exc}", file=sys.stderr)
        return 2
    _json(result.as_dict()) if args.json else print(
        f"MPS probe: seq={result.sequence}, linear={result.linear_seconds:.4f}s, "
        f"chunk-attention={result.attention_seconds:.4f}s, peak={format_bytes(result.peak_bytes or 0)}"
    )
    return 0


def cmd_prepare(args: argparse.Namespace) -> int:
    """Create a resumable run directory without claiming the model can generate yet."""

    request, text_tokens = _resolve_text_tokens(_request_from_args(args), args)
    plan = build_plan(request)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = args.run_root / f"h3-{stamp}"
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "request.json").write_text(json.dumps(request.as_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (run_dir / "plan.json").write_text(
        json.dumps(_plan_payload(plan, text_tokens), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (run_dir / "STATUS.txt").write_text(
        "Prepared only. Real generation is available only through the explicit experimental-consent flag.\n",
        encoding="utf-8",
    )
    print(f"实验目录已准备：{run_dir}")
    if text_tokens is not None:
        print(_text_tokens_note(text_tokens))
    print("没有下载模型，也没有开始生成。")
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    try:
        paths = verify_model_paths(args.model_dir, audio=args.audio, verify_sha256=args.sha256)
    except (ModelSetError, OSError) as exc:
        print(f"模型校验失败：{exc}", file=sys.stderr)
        return 2
    for component, path in paths.items():
        print(f"通过: {component}: {path}")
    print("SHA-256 已验证。" if args.sha256 else "文件大小已验证；加入 --sha256 可执行完整哈希。")
    return 0


def cmd_generate(args: argparse.Namespace) -> int:
    request, text_tokens = _resolve_text_tokens(_request_from_args(args), args)
    if text_tokens is not None:
        print(_text_tokens_note(text_tokens), file=sys.stderr)
    try:
        summary = generate_experimental(
            request,
            model_dir=args.model_dir,
            run_dir=args.run_dir,
            output_path=args.output,
            accept_experimental=args.i_understand_experimental,
            verify_sha256=args.sha256,
            resume=not args.no_resume,
            memory_limit_gib=args.memory_limit_gib,
        )
    except (ExperimentalConsentError, ModelSetError, MemoryError, RuntimeError, OSError) as exc:
        print(f"生成未开始或已安全停止：{exc}", file=sys.stderr)
        return 2
    print(f"完成：{summary.output_path}")
    print(
        f"耗时：{summary.wall_seconds / 3600:.2f} 小时；"
        f"DiT 推理：{summary.steps} 次；运行目录：{summary.run_dir}"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="h3stream", description="MiniMax H3 16GB Mac experimental streaming toolkit")
    sub = parser.add_subparsers(dest="command", required=True)

    doctor = sub.add_parser("doctor", help="检查 Mac、MPS、内存、磁盘与 ffmpeg")
    doctor.add_argument("--model-dir", type=Path, default=Path("models"))
    doctor.add_argument("--no-mps-exercise", action="store_true")
    doctor.add_argument("--json", action="store_true")
    doctor.set_defaults(func=cmd_doctor)

    manifest = sub.add_parser("manifest", help="显示固定版本的模型文件清单，不下载")
    manifest.add_argument("--audio", action="store_true")
    manifest.add_argument("--json", action="store_true")
    manifest.set_defaults(func=cmd_manifest)

    def add_request_flags(p: argparse.ArgumentParser) -> None:
        p.add_argument("--prompt", default="A red fox walks through a misty forest, cinematic light")
        p.add_argument("--width", type=int, default=512)
        p.add_argument("--height", type=int, default=288)
        p.add_argument("--seconds", type=float, default=5.0)
        p.add_argument("--steps", type=int, default=16)
        p.add_argument("--seed", type=int, default=42)
        p.add_argument(
            "--text-tokens",
            type=parse_text_tokens,
            default=AUTO_TEXT_TOKENS,
            help="文字编码 token 预算：auto（默认）先数清提示词和条件图再定；整数则是严格上限（1–2048）",
        )
        p.add_argument("--query-chunk", type=int, default=256)
        p.add_argument("--audio", action="store_true")
        p.add_argument("--lora", type=Path, default=None, help="LoRA 适配器 safetensors 路径；缺省不加载")
        p.add_argument("--lora-strength", type=float, default=1.0, help="LoRA 强度倍率（适配器自身 scale 为 1.0）")
        p.add_argument("--schedule", choices=("uniform", "piflow"), default="uniform",
                       help="sigma 网格：uniform 为原版 linspace，piflow 为 pi-H3 少步数调度")
        p.add_argument("--max-raw-t", type=float, default=0.93, help="pi-Flow 起始 raw t（2 步 pi-H3 推荐 0.93）")
        p.add_argument("--min-raw-t", type=float, default=0.0, help="pi-Flow 终点 raw t 下限")
        p.add_argument("--final-step-size-scale", type=float, default=0.6,
                       help="pi-Flow 末步尺度系数（pi-H3 推荐 0.6）")
        p.add_argument("--dwd", action="store_true",
                       help="末步用 DWD 像素头直出画面，跳过视频 VAE 解码（需 pi-H3 剪枝基座）")
        p.add_argument("--transformer", type=Path, default=None,
                       help="替换基座检查点（如 pi-H3 剪枝版 pih3_transformer_mlx_q4.safetensors）")
        p.add_argument("--first-frame", type=Path, default=None,
                       help="首帧条件图（FL2VA 图生视频）；需要 models/vision_tower.safetensors，"
                            "先用 scripts/extract_vision_tower.py 提取")
        p.add_argument("--last-frame", type=Path, default=None,
                       help="尾帧条件图（与 --first-frame 组合成首尾帧锚定；可单独使用）")
        p.add_argument("--reference-image", type=Path, action="append", default=None,
                       help="Ref2VA 内容参考图，可重复传入多张；只经视觉塔约束主体/风格，"
                            "不作为视频帧、不加锚点行；需要 models/vision_tower.safetensors")
        p.add_argument("--reference-audio", type=Path, action="append", default=None,
                       help="Ref2VA 音频参考，可重复传入多个；文本侧加 <Audio j>: 标签，"
                            "隐空间以干净条件行（t=1.0）排在目标音频前")

    plan = sub.add_parser("plan", help="计算帧数、token、空间、内存与时间")
    add_request_flags(plan)
    plan.add_argument("--model-dir", type=Path, default=Path("models"), help="--text-tokens auto 据此读取分词器")
    plan.add_argument("--save", type=Path)
    plan.add_argument("--json", action="store_true")
    plan.set_defaults(func=cmd_plan)

    download = sub.add_parser("download", help="以后空间足够时断点下载固定权重")
    download.add_argument("--model-dir", type=Path, default=Path("models"))
    download.add_argument("--audio", action="store_true")
    download.add_argument("--accept-model-license", action="store_true")
    download.add_argument("--no-sha256", action="store_true")
    download.set_defaults(func=cmd_download)

    index = sub.add_parser("index", help="为已有权重建立逐层虚拟索引，不复制大文件")
    index.add_argument("--transformer", type=Path, required=True)
    index.add_argument("--text-encoder", type=Path, required=True)
    index.add_argument("--output", type=Path, default=Path("models/stream-layout.json"))
    index.set_defaults(func=cmd_index)

    bench = sub.add_parser("benchmark", help="不使用模型权重的安全 MPS 合成测试")
    bench.add_argument("--sequence", type=int, default=1024)
    bench.add_argument("--query-chunk", type=int, default=128)
    bench.add_argument("--full-h3-dims", action="store_true")
    bench.add_argument("--json", action="store_true")
    bench.set_defaults(func=cmd_benchmark)

    prepare = sub.add_parser("prepare", help="建立以后可续跑的实验目录，不下载、不生成")
    add_request_flags(prepare)
    prepare.add_argument("--model-dir", type=Path, default=Path("models"), help="--text-tokens auto 据此读取分词器")
    prepare.add_argument("--run-root", type=Path, default=Path("runs"))
    prepare.set_defaults(func=cmd_prepare)

    verify = sub.add_parser("verify", help="检查以后下载的模型文件；默认只查大小")
    verify.add_argument("--model-dir", type=Path, default=Path("models"))
    verify.add_argument("--audio", action="store_true")
    verify.add_argument("--sha256", action="store_true")
    verify.set_defaults(func=cmd_verify)

    generate = sub.add_parser("generate", help="真实权重低内存生成入口；必须显式接受实验风险")
    add_request_flags(generate)
    generate.add_argument("--model-dir", type=Path, default=Path("models"))
    generate.add_argument("--run-dir", type=Path, default=Path("runs/current"))
    generate.add_argument("--output", type=Path, default=Path("runs/current/output.mp4"))
    generate.add_argument("--memory-limit-gib", type=float, default=12.5)
    generate.add_argument("--sha256", action="store_true")
    generate.add_argument("--no-resume", action="store_true")
    generate.add_argument("--i-understand-experimental", action="store_true")
    generate.set_defaults(func=cmd_generate)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except KeyboardInterrupt:
        print("\n已中止；.part 文件会保留供下次续传。", file=sys.stderr)
        return 130
    except TextTokenBudgetError as exc:
        print(f"文字预算无法确定：{exc}", file=sys.stderr)
        return 2
    except ValueError as exc:
        parser.error(str(exc))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
