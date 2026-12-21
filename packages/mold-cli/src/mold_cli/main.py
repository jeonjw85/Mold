"""Mold CLI — Pre-flight LLM architecture analysis, codegen, and project scaffolding."""

from __future__ import annotations

import functools
import json
import socket
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any, Literal, TypeVar

import typer
from pydantic import ValidationError
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from mold_core.analyzer import (
    AnalysisReport,
    ParallelismConfig,
    TrainingSimConfig,
    analyze,
)
from mold_core.analyzer.metrics import GIB, MIB
from mold_core.codegen import generate_pytorch_project
from mold_core.ir import (
    ArchitectureSpec,
    DataPrepStageConfig,
    ExportStageConfig,
    ModelSourceConfig,
    MoldProjectSpec,
    PretrainStageConfig,
    TokenizerStageConfig,
)
from mold_core.presets import PRESETS, get_preset, list_presets

app = typer.Typer(
    name="mold",
    help="Local-first LLM Architecture Composer, Static Analyzer, and From-Scratch Build Tool.",
    no_args_is_help=True,
)
console = Console()
_F = TypeVar("_F", bound=Callable[..., Any])


def _cli_guard(fn: _F) -> _F:
    """Convert expected runtime/validation/IO errors into concise CLI exit messages."""

    @functools.wraps(fn)
    def _wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return fn(*args, **kwargs)
        except typer.Exit:
            raise
        except KeyboardInterrupt:
            console.print("\n[yellow]Interrupted by user.[/yellow]")
            raise typer.Exit(code=130) from None
        except (
            FileNotFoundError,
            PermissionError,
            OSError,
            ValueError,
            KeyError,
            RuntimeError,
            ValidationError,
            json.JSONDecodeError,
        ) as exc:
            console.print(f"[bold red]Error:[/bold red] {exc}")
            raise typer.Exit(code=1) from exc

    return _wrapper  # type: ignore[return-value]


def _fmt_num(n: float) -> str:
    abs_n = abs(n)
    if abs_n >= 1e18:
        return f"{n / 1e18:.2f}E"
    if abs_n >= 1e15:
        return f"{n / 1e15:.2f}P"
    if abs_n >= 1e12:
        return f"{n / 1e12:.2f}T"
    if abs_n >= 1e9:
        return f"{n / 1e9:.2f}B"
    if abs_n >= 1e6:
        return f"{n / 1e6:.2f}M"
    if abs_n >= 1e3:
        return f"{n / 1e3:.2f}K"
    return f"{n:.0f}"


def _fmt_bytes(num_bytes: int) -> str:
    if num_bytes >= GIB:
        return f"{num_bytes / GIB:.2f} GiB"
    if num_bytes >= MIB:
        return f"{num_bytes / MIB:.1f} MiB"
    if num_bytes >= 1024:
        return f"{num_bytes / 1024:.1f} KiB"
    return f"{num_bytes} B"


def _load_spec(target: str) -> ArchitectureSpec:
    if target in PRESETS:
        return get_preset(target)

    path = Path(target)
    if not path.exists():
        presets_str = ", ".join(PRESETS)
        console.print(
            f"[red]Error:[/red] '{target}' is neither an existing file nor a built-in preset "
            f"({presets_str})."
        )
        raise typer.Exit(code=1)

    if path.is_dir():
        candidate = path / "arch.json"
        if not candidate.exists():
            console.print(f"[red]Error:[/red] No arch.json found in directory '{path}'.")
            raise typer.Exit(code=1)
        path = candidate

    try:
        if path.suffix in (".yaml", ".yml"):
            project = MoldProjectSpec.from_yaml_file(path)
            arch_path = (path.parent / project.model.arch).resolve()
            return ArchitectureSpec.from_json_file(arch_path)

        return ArchitectureSpec.from_json_file(path)
    except (OSError, ValueError, ValidationError, json.JSONDecodeError) as exc:
        console.print(f"[red]Error:[/red] Failed to load architecture spec '{path}': {exc}")
        raise typer.Exit(code=1) from exc


@app.command()
def presets() -> None:
    """List built-in reference LLM architecture presets."""
    table = Table(title="Built-in Reference Presets", show_lines=False)
    table.add_column("Preset", style="bold cyan")
    table.add_column("Layers", justify="right")
    table.add_column("d_model", justify="right")
    table.add_column("Total Params", justify="right")
    table.add_column("Active Params", justify="right")
    table.add_column("Seq Len", justify="right")
    table.add_column("Description")

    for spec in list_presets():
        rep = analyze(spec)
        table.add_row(
            spec.name,
            str(spec.total_layers),
            str(spec.d_model),
            _fmt_num(rep.parameters.total_params),
            _fmt_num(rep.parameters.active_params),
            str(spec.max_seq_len),
            spec.description,
        )
    console.print(table)


@app.command()
@_cli_guard
def init(
    directory: Annotated[Path, typer.Argument(help="Target directory for the new Mold project")],
    preset: Annotated[
        str, typer.Option("--preset", "-p", help="Starting architecture preset")
    ] = "llama-150m",
    name: Annotated[str | None, typer.Option("--name", "-n", help="Project name")] = None,
) -> None:
    """Initialize a new from-scratch Mold LLM project (`mold.yaml` + `arch.json`)."""
    try:
        spec = get_preset(preset)
    except KeyError as exc:
        console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    project_name = name or directory.resolve().name
    spec.name = project_name

    directory.mkdir(parents=True, exist_ok=True)
    arch_path = spec.save_json(directory / "arch.json")

    rep = analyze(spec)
    project = MoldProjectSpec(
        project=project_name,
        model=ModelSourceConfig(source="scratch", arch="./arch.json"),
        pipeline=[
            TokenizerStageConfig(vocab_size=spec.vocab_size),
            DataPrepStageConfig(seq_len=spec.max_seq_len),
            PretrainStageConfig(max_tokens=rep.scaling.chinchilla_optimal_tokens),
            ExportStageConfig(),
        ],
    )
    yaml_path = project.save_yaml(directory / "mold.yaml")

    console.print(
        Panel.fit(
            f"[bold green]Initialized Mold project '{project_name}'[/bold green]\n"
            f"  Preset: [cyan]{preset}[/cyan] ({_fmt_num(rep.parameters.total_params)} params)\n"
            f"  Spec:   {arch_path}\n"
            f"  Config: {yaml_path}\n\n"
            f"Next:\n"
            f"  [bold]mold analyze {arch_path}[/bold]\n"
            f"  [bold]mold codegen {arch_path} --out {directory / 'generated'}[/bold]",
            title="Mold Init",
        )
    )


def _render_report(report: AnalysisReport) -> None:
    p = report.parameters
    f = report.flops
    m = report.memory
    s = report.scaling
    sim = report.sim_config

    status_badge = (
        "[bold green]VALID[/bold green]" if report.is_valid else "[bold red]INVALID[/bold red]"
    )
    console.print(
        Panel.fit(
            f"[bold]{report.architecture_name}[/bold]  |  Status: {status_badge}  |  "
            f"Layers: {report.total_layers}  |  "
            f"Errors: {report.error_count}, Warnings: {report.warning_count}\n"
            f"Sim: precision={sim.precision}, opt={sim.optimizer}, batch={sim.micro_batch_size}, "
            f"seq={f.seq_len}, ckpt={sim.activation_checkpointing}, "
            f"dp={sim.parallelism.dp}, tp={sim.parallelism.tp}, zero={sim.parallelism.zero_stage}",
            title="Mold Pre-Flight Analysis",
        )
    )

    if report.diagnostics:
        diag_table = Table(title="Diagnostics", show_lines=False)
        diag_table.add_column("Sev", width=8)
        diag_table.add_column("Code", width=6)
        diag_table.add_column("Location")
        diag_table.add_column("Message & Suggestion")
        style_map = {"error": "bold red", "warning": "yellow", "info": "cyan"}
        for d in report.diagnostics:
            msg = d.message if not d.suggestion else f"{d.message}\n[dim]-> {d.suggestion}[/dim]"
            diag_table.add_row(
                f"[{style_map[d.severity]}]{d.severity.upper()}[/{style_map[d.severity]}]",
                d.code,
                d.location,
                msg,
            )
        console.print(diag_table)

    # Parameters & Compute
    param_table = Table(title="Parameters & Compute", show_lines=False)
    param_table.add_column("Metric", style="bold")
    param_table.add_column("Value", justify="right")
    param_table.add_column("Detail", style="dim")

    param_table.add_row("Total Parameters", f"{p.total_params:,}", _fmt_num(p.total_params))
    param_table.add_row(
        "Active Parameters / Token",
        f"{p.active_params:,}",
        f"{(p.active_params / max(1, p.total_params)) * 100:.1f}% of total",
    )
    param_table.add_row(
        "Non-Embedding (Active)",
        f"{p.active_non_embedding_params:,}",
        _fmt_num(p.active_non_embedding_params),
    )
    param_table.add_row(
        "Embeddings + LM Head",
        f"{p.token_embedding + p.pos_embedding + p.lm_head:,}",
        "tied" if p.tied_embeddings else "untied",
    )
    param_table.add_row(
        "Mixers (Attn / MLA / SSM)",
        f"{p.attention + p.mla + p.ssm:,}",
        f"attn={_fmt_num(p.attention)}, mla={_fmt_num(p.mla)}, ssm={_fmt_num(p.ssm)}",
    )
    moe_active = _fmt_num(p.ffn_moe_routed_active + p.ffn_moe_shared)
    param_table.add_row(
        "FFN (Dense / MoE)",
        f"{p.ffn_dense + p.ffn_moe_router + p.ffn_moe_routed_total + p.ffn_moe_shared:,}",
        f"dense={_fmt_num(p.ffn_dense)}, moe_active={moe_active}",
    )
    quad_fwd = _fmt_num(f.attention_quad_fwd_flops_per_token)
    param_table.add_row(
        "Train FLOPs / Token",
        f"{_fmt_num(f.total_train_flops_per_token)}FLOPs",
        f"{f.exact_to_6n_ratio:.2f}x vs 6N rule (attn O(L^2)={quad_fwd} fwd)",
    )
    param_table.add_row(
        "Chinchilla Optimal (20x)",
        f"{_fmt_num(s.chinchilla_optimal_tokens)} tokens",
        f"100x overtrain = {_fmt_num(s.overtrained_100x_tokens)} tokens",
    )
    console.print(param_table)

    # Memory breakdown
    mem_table = Table(title="Per-Device Memory Breakdown", show_lines=False)
    mem_table.add_column("Component", style="bold")
    mem_table.add_column("Size", justify="right")
    mem_table.add_column("Share", justify="right")

    def _add_mem(label: str, val: int) -> None:
        pct = (val / max(1, m.total_training_bytes)) * 100.0
        mem_table.add_row(label, _fmt_bytes(val), f"{pct:.1f}%")

    _add_mem("Model Weights", m.weights_bytes)
    _add_mem("Gradients", m.gradients_bytes)
    _add_mem("Optimizer States", m.optimizer_bytes)
    _add_mem("Activations", m.activations_bytes)
    _add_mem("Logits + CE Loss Buffer (FP32)", m.logits_buffer_bytes)
    _add_mem("Runtime Overhead Buffer", m.runtime_overhead_bytes)
    mem_table.add_row(
        "[bold]Total Training VRAM / Device[/bold]",
        f"[bold]{_fmt_bytes(m.total_training_bytes)}[/bold]",
        "[bold]100.0%[/bold]",
    )
    kv_info = (
        f"KV={_fmt_bytes(m.kv_cache_bytes_at_seq_len)} "
        f"({_fmt_bytes(m.kv_cache_bytes_per_token)}/tok), "
        f"SSM={_fmt_bytes(m.ssm_state_bytes)}"
    )
    mem_table.add_row(
        f"Inference (B=1, L={f.seq_len})",
        _fmt_bytes(m.total_inference_bytes_at_seq_len),
        kv_info,
    )
    console.print(mem_table)

    # Hardware fit table
    hw_title = (
        f"Hardware Fit & Estimate (Target: {_fmt_num(s.configured_tokens)} tokens "
        f"@ MFU={sim.mfu:.0%})"
    )
    hw_table = Table(title=hw_title, show_lines=False)
    hw_table.add_column("Hardware")
    hw_table.add_column("Train Fit", justify="center")
    hw_table.add_column("VRAM %", justify="right")
    hw_table.add_column("Est. tok/s", justify="right")
    hw_table.add_column("Est. Time", justify="right")
    hw_table.add_column("Est. Cloud", justify="right")

    for fit in report.hardware_fits:
        badge = "[green]FIT[/green]" if fit.fits_training else "[red]OOM[/red]"
        hours = fit.estimated_train_hours
        time_str = f"{hours / 24:.1f}d" if hours >= 48 else f"{hours:.1f}h"
        cost_str = (
            f"${fit.estimated_cloud_cost_usd:,.0f}"
            if fit.estimated_cloud_cost_usd is not None
            else "Local"
        )
        name = (
            f"{fit.num_devices}x {fit.profile.name}" if fit.num_devices > 1 else fit.profile.name
        )
        hw_table.add_row(
            name,
            badge,
            f"{fit.training_vram_pct:.1f}%",
            _fmt_num(fit.estimated_tokens_per_sec),
            time_str,
            cost_str,
        )
    console.print(hw_table)


@app.command("analyze")
@_cli_guard
def analyze_cmd(
    target: Annotated[
        str, typer.Argument(help="Path to arch.json, mold.yaml, directory, or preset name")
    ],
    seq_len: Annotated[int | None, typer.Option("--seq-len", "-L")] = None,
    batch_size: Annotated[int, typer.Option("--batch-size", "-B")] = 4,
    precision: Annotated[Literal["bf16", "fp16", "fp32"], typer.Option("--precision")] = "bf16",
    optimizer: Annotated[
        Literal["adamw", "adamw_8bit", "sgd"], typer.Option("--optimizer")
    ] = "adamw",
    ckpt: Annotated[Literal["none", "selective", "full"], typer.Option("--ckpt")] = "selective",
    flash: Annotated[bool, typer.Option("--flash/--no-flash")] = True,
    dp: Annotated[int, typer.Option("--dp")] = 1,
    tp: Annotated[int, typer.Option("--tp")] = 1,
    zero: Annotated[int, typer.Option("--zero")] = 0,
    tokens: Annotated[int | None, typer.Option("--tokens")] = None,
    mfu: Annotated[float, typer.Option("--mfu")] = 0.35,
    as_json: Annotated[bool, typer.Option("--json", help="Emit machine-readable JSON")] = False,
) -> None:
    """Run pre-flight static analysis (shape lint, exact params, VRAM, FLOPs, GPU fit)."""
    if zero not in (0, 1, 2, 3):
        console.print("[red]Error:[/red] --zero must be one of 0, 1, 2, 3.")
        raise typer.Exit(code=1)

    spec = _load_spec(target)
    sim = TrainingSimConfig(
        precision=precision,
        optimizer=optimizer,
        micro_batch_size=batch_size,
        seq_len=seq_len,
        activation_checkpointing=ckpt,
        flash_attention=flash,
        parallelism=ParallelismConfig(dp=dp, tp=tp, zero_stage=zero),  # type: ignore[arg-type]
        total_tokens=tokens,
        mfu=mfu,
    )
    report = analyze(spec, sim)

    if as_json:
        typer.echo(report.model_dump_json(indent=2))
    else:
        _render_report(report)

    if not report.is_valid:
        raise typer.Exit(code=2)


@app.command()
@_cli_guard
def codegen(
    target: Annotated[
        str, typer.Argument(help="Path to arch.json, mold.yaml, directory, or preset name")
    ],
    out: Annotated[Path, typer.Option("--out", "-o", help="Output directory")] = Path(
        "./generated"
    ),
    stdout: Annotated[bool, typer.Option("--stdout", help="Print model.py to stdout")] = False,
) -> None:
    """Generate clean, standalone PyTorch `model.py`, `config.json`, and `verify.py`."""
    spec = _load_spec(target)
    try:
        generated = generate_pytorch_project(spec)
    except ValueError as exc:
        console.print(f"[red]Codegen blocked:[/red] {exc}")
        raise typer.Exit(code=2) from exc

    if stdout:
        typer.echo(generated.model_py)
        return

    paths = generated.write(out)
    console.print(f"[bold green]Generated standalone PyTorch model for '{spec.name}':[/bold green]")
    for p in paths:
        console.print(f"  - {p}")
    console.print(
        f"\nVerify zero-memory shape & param parity:\n  [bold]python {out / 'verify.py'}[/bold]"
    )


@app.command()
@_cli_guard
def schema(
    out: Annotated[
        Path | None, typer.Option("--out", "-o", help="Write JSON Schema to file")
    ] = None,
) -> None:
    """Export JSON Schema for ArchitectureSpec (used by Studio UI and editors)."""
    payload = json.dumps(ArchitectureSpec.model_json_schema(), indent=2) + "\n"
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(payload, encoding="utf-8")
        console.print(f"[green]Wrote ArchitectureSpec JSON Schema to {out}[/green]")
    else:
        typer.echo(payload)


@app.command()
@_cli_guard
def studio(
    target: Annotated[
        str | None,
        typer.Argument(help="Optional path to arch.json, mold.yaml, directory, or preset name"),
    ] = None,
    host: Annotated[str, typer.Option("--host")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port", "-p")] = 8420,
    preset: Annotated[
        str, typer.Option("--preset", help="Default preset when no file is given")
    ] = "deepseek-mla-300m",
    open_browser: Annotated[bool, typer.Option("--open/--no-open")] = True,
) -> None:
    """Launch Mold Studio visual architecture composer and live pre-flight analyzer."""
    import threading
    import webbrowser

    import uvicorn

    from mold_server import create_app

    arch_file: Path | None = None
    selected_preset = preset

    if target is not None:
        if target in PRESETS:
            selected_preset = target
        else:
            path = Path(target)
            if path.is_dir():
                arch_file = path / "arch.json"
            elif path.suffix in (".yaml", ".yml"):
                proj = MoldProjectSpec.from_yaml_file(path)
                arch_file = (path.parent / proj.model.arch).resolve()
            else:
                arch_file = path.resolve()

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        if sys.platform == "win32" and hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        else:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind((host, port))
        except OSError as exc:
            console.print(
                f"[bold red]Error:[/bold red] Cannot bind {host}:{port} ({exc}).\n"
                f"  Try another port: [bold]mold studio --port {port + 1}[/bold]"
            )
            raise typer.Exit(code=1) from exc

    fastapi_app = create_app(arch_file=arch_file, preset=selected_preset)
    url = f"http://{host}:{port}"
    console.print(
        Panel.fit(
            f"[bold cyan]Mold Studio[/bold cyan] running at [bold]{url}[/bold]\n"
            f"  Source: {arch_file if arch_file else f'preset:{selected_preset}'}\n"
            f"  Press Ctrl+C to stop.",
            title="Mold Studio",
        )
    )
    if open_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()

    uvicorn.run(fastapi_app, host=host, port=port, log_level="warning")


tokenizer_app = typer.Typer(help="Train and inspect Byte-Level BPE tokenizers.")
app.add_typer(tokenizer_app, name="tokenizer")


@tokenizer_app.command("train")
@_cli_guard
def tokenizer_train_cmd(
    out: Annotated[Path, typer.Option("--out", "-o", help="Output directory")] = Path(
        "./tokenizer"
    ),
    corpus: Annotated[
        list[Path] | None,
        typer.Option("--corpus", "-c", help="Input .txt or .jsonl files (defaults to sample)"),
    ] = None,
    vocab_size: Annotated[int, typer.Option("--vocab-size", "-v")] = 4096,
) -> None:
    """Train a Byte-Level BPE tokenizer from local corpus files or the built-in sample."""
    from mold_runtime import get_sample_corpus, iter_corpus_texts, train_bpe_tokenizer

    texts = list(iter_corpus_texts(corpus)) if corpus else get_sample_corpus(repeat=40)
    _, manifest = train_bpe_tokenizer(texts, out, vocab_size=vocab_size)
    console.print(
        Panel.fit(
            f"[bold green]Trained BPE Tokenizer[/bold green]\n"
            f"  Vocab:   {manifest.actual_vocab_size:,} (target {manifest.vocab_size:,})\n"
            f"  Path:    {manifest.tokenizer_path}\n"
            f"  SHA-256: {manifest.sha256[:16]}...",
            title="Mold Tokenizer Lab",
        )
    )


@tokenizer_app.command("inspect")
@_cli_guard
def tokenizer_inspect_cmd(
    tokenizer_path: Annotated[Path, typer.Argument(help="Path to tokenizer.json or directory")],
    text: Annotated[str, typer.Argument(help="Text to tokenize and inspect")],
) -> None:
    """Inspect token boundaries, fertility (tokens/word), and byte compression."""
    from mold_runtime import inspect_tokenization, load_tokenizer

    tok = load_tokenizer(tokenizer_path)
    insp = inspect_tokenization(tok, text)
    console.print(
        Panel.fit(
            f"Tokens: [bold cyan]{insp.token_count}[/bold cyan]  |  "
            f"Fertility: [bold]{insp.fertility:.2f}[/bold] tok/word  |  "
            f"Compression: [bold]{insp.bytes_per_token:.2f}[/bold] bytes/tok\n\n"
            + " ".join(f"[reverse]{p.text}[/reverse]" for p in insp.pieces),
            title="Token Inspection",
        )
    )


@app.command("shard")
@_cli_guard
def shard_cmd(
    corpus: Annotated[
        list[Path], typer.Option("--corpus", "-c", help="Input .txt/.jsonl corpus files")
    ],
    tokenizer_path: Annotated[
        Path, typer.Option("--tokenizer", "-t", help="Path to tokenizer.json or directory")
    ],
    out: Annotated[Path, typer.Option("--out", "-o", help="Output shard directory")] = Path(
        "./shards"
    ),
    shard_size: Annotated[
        int, typer.Option("--shard-size", help="Max tokens per .bin shard (streaming)")
    ] = 100_000_000,
    val_ratio: Annotated[float, typer.Option("--val-ratio")] = 0.05,
) -> None:
    """Stream-tokenize large corpora into multi-shard uint16/uint32 memmap `.bin` files."""
    from mold_runtime import build_memmap_shards, iter_corpus_texts, load_tokenizer

    tok = load_tokenizer(tokenizer_path)
    manifest = build_memmap_shards(
        iter_corpus_texts(corpus),
        tok,
        out,
        val_ratio=val_ratio,
        shard_size_tokens=shard_size,
    )
    console.print(
        Panel.fit(
            f"[bold green]Shards Built ({manifest.dtype})[/bold green]\n"
            f"  Documents:    {manifest.num_documents:,}\n"
            f"  Tokens:       {manifest.total_tokens:,} "
            f"(train={manifest.train_tokens:,}, val={manifest.val_tokens:,})\n"
            f"  Shard files:  {len(manifest.resolved_train_shards())} train / "
            f"{len(manifest.resolved_val_shards())} val\n"
            f"  Manifest:     {out / 'manifest.json'}",
            title="Mold Streaming Sharder",
        )
    )


@app.command("train")
@_cli_guard
def train_cmd(
    target: Annotated[
        str, typer.Argument(help="Path to arch.json, mold.yaml, directory, or preset name")
    ],
    shards: Annotated[Path, typer.Option("--shards", help="Prebuilt shard directory")],
    tokenizer_path: Annotated[
        Path, typer.Option("--tokenizer", "-t", help="Path to tokenizer.json or directory")
    ],
    out: Annotated[Path, typer.Option("--out", "-o", help="Run output directory")] = Path(
        "./runs/train"
    ),
    steps: Annotated[int, typer.Option("--steps", "-s")] = 200,
    seq_len: Annotated[int, typer.Option("--seq-len", "-L")] = 512,
    batch_size: Annotated[int, typer.Option("--batch-size", "-B")] = 4,
    grad_accum: Annotated[int, typer.Option("--grad-accum", "-g")] = 1,
    lr: Annotated[float, typer.Option("--lr")] = 3e-4,
    schedule: Annotated[Literal["wsd", "cosine", "constant"], typer.Option("--schedule")] = "wsd",
    precision: Annotated[
        Literal["auto", "bf16", "fp16", "fp32"], typer.Option("--precision")
    ] = "auto",
    ckpt: Annotated[Literal["none", "full"], typer.Option("--ckpt")] = "none",
    compile_model: Annotated[bool, typer.Option("--compile/--no-compile")] = False,
    distributed: Annotated[
        Literal["auto", "none", "ddp", "fsdp"], typer.Option("--distributed")
    ] = "auto",
    device: Annotated[Literal["auto", "cuda", "mps", "cpu"], typer.Option("--device")] = "auto",
    backend: Annotated[
        Literal["pytorch_local", "mlx_local"], typer.Option("--backend", "-b")
    ] = "pytorch_local",
    resume_from: Annotated[
        Path | None, typer.Option("--resume", help="Resume from checkpoint directory")
    ] = None,
) -> None:
    """Train directly on prebuilt shards (supports `torchrun` DDP / FSDP2 multi-GPU clusters)."""
    from mold_runtime import PretrainRunConfig, TrainStepEvent, run_mlx_pretrain, run_pretrain

    spec = _load_spec(target)
    cfg = PretrainRunConfig(
        run_name=spec.name,
        output_dir=str(out),
        max_steps=steps,
        seq_len=seq_len,
        micro_batch_size=batch_size,
        grad_accum_steps=grad_accum,
        lr=lr,
        lr_schedule=schedule,
        precision=precision,
        activation_checkpointing=ckpt,
        compile_model=compile_model,
        distributed=distributed,
        device=device,
        eval_interval=max(1, steps // 4),
        checkpoint_interval=max(1, steps // 2),
    )

    def _on_step(ev: TrainStepEvent) -> None:
        if ev.step == 1 or ev.step % max(1, steps // 8) == 0 or ev.step == ev.max_steps:
            val_part = f" | val={ev.val_loss:.4f}" if ev.val_loss is not None else ""
            console.print(
                f"  step {ev.step:>4}/{ev.max_steps} | loss={ev.train_loss:.4f}{val_part} | "
                f"lr={ev.lr:.2e} | grad={ev.grad_norm:.2f} | {ev.tokens_per_sec:,.0f} tok/s"
            )

    if backend == "mlx_local":
        res = run_mlx_pretrain(
            spec=spec, shard_dir=shards, tokenizer_path_or_dir=tokenizer_path,
            config=cfg, on_step=_on_step,
        )
    else:
        res = run_pretrain(
            spec=spec, shard_dir=shards, tokenizer_path_or_dir=tokenizer_path,
            config=cfg, resume_from=resume_from, on_step=_on_step,
        )

    if res.metrics:
        console.print(
            Panel.fit(
                f"[bold green]Training Complete[/bold green] ({res.elapsed_sec:.1f}s on "
                f"[cyan]{res.device}[/cyan], {res.precision}, "
                f"{res.distributed_strategy} x{res.world_size})\n"
                f"  Params:     {res.total_params:,}\n"
                f"  Tokens:     {res.tokens_seen:,}\n"
                f"  Final Loss: train={res.final_train_loss:.4f}, val={res.final_val_loss}\n"
                f"  Checkpoint: {res.checkpoint_dir}",
                title="Mold Train Summary",
            )
        )


@app.command("build")
@_cli_guard
def build_cmd(
    target: Annotated[
        str, typer.Argument(help="Path to arch.json, mold.yaml, directory, or preset name")
    ],
    out: Annotated[Path, typer.Option("--out", "-o", help="Build output directory")] = Path(
        "./mold_build"
    ),
    corpus: Annotated[
        list[Path] | None,
        typer.Option("--corpus", "-c", help="Input .txt/.jsonl files (defaults to sample corpus)"),
    ] = None,
    vocab_size: Annotated[int | None, typer.Option("--vocab-size")] = None,
    shard_size: Annotated[
        int, typer.Option("--shard-size", help="Max tokens per streaming shard")
    ] = 100_000_000,
    steps: Annotated[int, typer.Option("--steps", "-s")] = 40,
    seq_len: Annotated[int, typer.Option("--seq-len", "-L")] = 128,
    batch_size: Annotated[int, typer.Option("--batch-size", "-B")] = 4,
    grad_accum: Annotated[int, typer.Option("--grad-accum", "-g")] = 1,
    lr: Annotated[float, typer.Option("--lr")] = 1e-3,
    schedule: Annotated[Literal["wsd", "cosine", "constant"], typer.Option("--schedule")] = "wsd",
    precision: Annotated[
        Literal["auto", "bf16", "fp16", "fp32"], typer.Option("--precision")
    ] = "auto",
    ckpt: Annotated[Literal["none", "full"], typer.Option("--ckpt")] = "none",
    compile_model: Annotated[bool, typer.Option("--compile/--no-compile")] = False,
    device: Annotated[Literal["auto", "cuda", "mps", "cpu"], typer.Option("--device")] = "auto",
    backend: Annotated[
        Literal["pytorch_local", "mlx_local"], typer.Option("--backend", "-b")
    ] = "pytorch_local",
    gguf: Annotated[Literal["f16", "f32", "q8_0", "none"], typer.Option("--gguf")] = "f16",
) -> None:
    """Run an end-to-end from-scratch LLM build (Tokenizer -> Shards -> Pretrain -> Export)."""
    from mold_runtime import PretrainRunConfig, TrainStepEvent, run_e2e_build

    spec = _load_spec(target)
    cfg = PretrainRunConfig(
        run_name=spec.name,
        max_steps=steps,
        seq_len=seq_len,
        micro_batch_size=batch_size,
        grad_accum_steps=grad_accum,
        lr=lr,
        lr_schedule=schedule,
        precision=precision,
        activation_checkpointing=ckpt,
        compile_model=compile_model,
        device=device,
        eval_interval=max(1, steps // 4),
        checkpoint_interval=max(1, steps // 2),
    )

    console.print(f"[bold cyan]Starting from-scratch build for '{spec.name}'...[/bold cyan]")

    def _on_step(ev: TrainStepEvent) -> None:
        if ev.step == 1 or ev.step % max(1, steps // 8) == 0 or ev.step == ev.max_steps:
            val_part = f" | val={ev.val_loss:.4f}" if ev.val_loss is not None else ""
            console.print(
                f"  step {ev.step:>4}/{ev.max_steps} | loss={ev.train_loss:.4f}{val_part} | "
                f"lr={ev.lr:.2e} | grad={ev.grad_norm:.2f} | {ev.tokens_per_sec:,.0f} tok/s"
            )

    res = run_e2e_build(
        spec=spec,
        work_dir=out,
        corpus_paths=corpus,
        vocab_size=vocab_size,
        train_config=cfg,
        backend=backend,
        export_gguf_dtype=None if gguf == "none" else gguf,
        shard_size_tokens=shard_size,
        on_step=_on_step,
    )

    exp_lines = "\n".join(
        f"  - [{e.format}] {e.output_path} ({_fmt_bytes(e.size_bytes)})" for e in res.exports
    )
    console.print(
        Panel.fit(
            f"[bold green]Build Complete[/bold green] ({res.training.elapsed_sec:.1f}s on "
            f"[cyan]{res.training.device}[/cyan])\n"
            f"  Params:     {res.training.total_params:,}\n"
            f"  Final Loss: train={res.training.final_train_loss:.4f}, "
            f"val={res.training.final_val_loss}\n"
            f"  Checkpoint: {res.training.checkpoint_dir}\n"
            f"  Exports:\n{exp_lines}",
            title="Mold Build Summary",
        )
    )


@app.command("generate")
@_cli_guard
def generate_cmd(
    checkpoint_dir: Annotated[Path, typer.Argument(help="Trained checkpoint directory")],
    prompt: Annotated[str, typer.Option("--prompt", "-p")] = "Transformers ",
    max_tokens: Annotated[int, typer.Option("--max-tokens", "-n")] = 32,
    temperature: Annotated[float, typer.Option("--temp", "-t")] = 0.8,
    top_k: Annotated[int, typer.Option("--top-k", "-k")] = 20,
    show_logprobs: Annotated[bool, typer.Option("--logprobs")] = False,
) -> None:
    """Generate text from a trained checkpoint with optional token logprob/entropy table."""
    from mold_runtime import generate_with_logprobs

    res = generate_with_logprobs(
        checkpoint_dir=checkpoint_dir,
        prompt=prompt,
        max_new_tokens=max_tokens,
        temperature=temperature,
        top_k=top_k,
    )
    console.print(
        Panel.fit(
            f"[dim]{res.prompt}[/dim][bold cyan]{res.generated_text}[/bold cyan]\n\n"
            f"[dim]{len(res.tokens)} tokens · {res.tokens_per_sec:.1f} tok/s on {res.device}[/dim]",
            title="Mold Playground",
        )
    )
    if show_logprobs:
        tbl = Table(title="Per-Token Logprob & Entropy")
        tbl.add_column("#", justify="right")
        tbl.add_column("Token")
        tbl.add_column("Prob", justify="right")
        tbl.add_column("Logprob", justify="right")
        tbl.add_column("Entropy (bits)", justify="right")
        for idx, tok in enumerate(res.tokens, 1):
            tbl.add_row(
                str(idx),
                repr(tok.text),
                f"{tok.prob * 100:.1f}%",
                f"{tok.logprob:.3f}",
                f"{tok.entropy:.2f}",
            )
        console.print(tbl)


@app.command("run")
@_cli_guard
def run_pipeline_cmd(
    project_yaml: Annotated[Path, typer.Argument(help="Path to mold.yaml project file")],
    work_dir: Annotated[Path | None, typer.Option("--work-dir", "-o")] = None,
    max_steps: Annotated[
        int | None, typer.Option("--max-steps", "-s", help="Override step count for train stages")
    ] = None,
    use_sample_corpus: Annotated[
        bool,
        typer.Option(
            "--use-sample-corpus",
            help="Allow falling back to built-in sample corpus if input glob matches no files",
        ),
    ] = False,
    device: Annotated[Literal["auto", "cuda", "mps", "cpu"], typer.Option("--device")] = "auto",
) -> None:
    """Execute the declarative stage pipeline defined in `mold.yaml`."""
    from mold_runtime import run_project_pipeline

    res = run_project_pipeline(
        project_yaml,
        work_dir=work_dir,
        max_steps_override=max_steps,
        use_sample_corpus=use_sample_corpus,
        device=device,
    )
    console.print(
        Panel.fit(
            f"[bold green]Pipeline Complete: '{res.project}'[/bold green]\n"
            f"  Stages:     {' -> '.join(res.executed_stages)}\n"
            f"  Checkpoint: {res.active_checkpoint}\n"
            f"  Exports:    {len(res.exports)} artifact(s) in {res.work_dir}",
            title="Mold Project Pipeline",
        )
    )


@app.command("export")
@_cli_guard
def export_cmd(
    checkpoint_dir: Annotated[Path, typer.Argument(help="Trained checkpoint directory")],
    out: Annotated[Path, typer.Option("--out", "-o")] = Path("./exports"),
    fmt: Annotated[
        Literal["safetensors", "gguf_f16", "gguf_f32", "gguf_q8_0"], typer.Option("--format", "-f")
    ] = "gguf_f16",
    chat_template: Annotated[
        str | None,
        typer.Option(
            "--chat-template",
            help="Jinja2 chat template string, .jinja file path, or 'default' for llama.cpp chat",
        ),
    ] = None,
) -> None:
    """Export a trained checkpoint to a Safetensors bundle or GGUF v3 binary."""
    from mold_runtime import export_gguf, export_safetensors_bundle

    if fmt == "safetensors":
        art = export_safetensors_bundle(checkpoint_dir, out)
    else:
        dtype: Literal["f16", "f32", "q8_0"] = fmt.removeprefix("gguf_")  # type: ignore[assignment]
        target_file = out if out.suffix == ".gguf" else out / f"model-{dtype}.gguf"
        art = export_gguf(checkpoint_dir, target_file, dtype=dtype, chat_template=chat_template)
    console.print(
        f"[bold green]Exported [{art.format}][/bold green]: {art.output_path} "
        f"({_fmt_bytes(art.size_bytes)}, {art.tensor_count} tensors)"
    )


@app.command("import-hf")
@_cli_guard
def import_hf_cmd(
    source: Annotated[str, typer.Argument(help="Local HF model directory or Hugging Face repo ID")],
    out: Annotated[Path, typer.Option("--out", "-o")] = Path("./imported_model"),
    name: Annotated[str | None, typer.Option("--name", "-n")] = None,
) -> None:
    """Import a Hugging Face open-weight Llama/Qwen/Mistral/GPT-2 model into a Mold checkpoint."""
    from mold_runtime import import_hf_checkpoint

    res = import_hf_checkpoint(source, out, name=name)
    warn_block = (
        "\n" + "\n".join(f"  [yellow]Warning:[/yellow] {w}" for w in res.warnings)
        if res.warnings
        else ""
    )
    console.print(
        Panel.fit(
            f"[bold green]Imported Open-Weight Checkpoint[/bold green]\n"
            f"  Family:     {res.model_type}\n"
            f"  Name:       {res.architecture_name}\n"
            f"  Params:     {res.total_params:,} ({res.mapped_tensors} tensors mapped)\n"
            f"  Checkpoint: {res.checkpoint_dir}{warn_block}",
            title="Mold Open-Weight Import",
        )
    )


@app.command("posttrain")
@_cli_guard
def posttrain_cmd(
    checkpoint_dir: Annotated[Path, typer.Argument(help="Base Mold checkpoint directory")],
    method: Annotated[Literal["sft", "dpo", "grpo"], typer.Option("--method", "-m")] = "sft",
    out: Annotated[Path, typer.Option("--out", "-o")] = Path("./posttrained"),
    data: Annotated[
        Path | None,
        typer.Option("--data", "-d", help="Optional JSONL dataset matching the posttrain method"),
    ] = None,
    chat_template: Annotated[
        str | None,
        typer.Option(
            "--chat-template",
            help="Jinja2 chat template ('default', file path, or raw Jinja) saved into checkpoint",
        ),
    ] = None,
    steps: Annotated[int, typer.Option("--steps", "-s")] = 20,
    lr: Annotated[float, typer.Option("--lr")] = 3e-4,
    grad_accum: Annotated[int, typer.Option("--grad-accum", "-g")] = 1,
    precision: Annotated[
        Literal["auto", "bf16", "fp16", "fp32"], typer.Option("--precision")
    ] = "auto",
    ckpt: Annotated[
        bool, typer.Option("--ckpt/--no-ckpt", help="Activation checkpointing")
    ] = False,
    lora_rank: Annotated[int, typer.Option("--lora-rank", help="0 disables LoRA (full FT)")] = 8,
    lora_alpha: Annotated[float, typer.Option("--lora-alpha")] = 16.0,
    beta: Annotated[float, typer.Option("--beta", help="DPO temperature beta")] = 0.1,
    group_size: Annotated[int, typer.Option("--group-size", help="GRPO rollouts per prompt")] = 4,
    device: Annotated[Literal["auto", "cuda", "mps", "cpu"], typer.Option("--device")] = "auto",
    backend: Annotated[
        Literal["pytorch_local", "mlx_local"], typer.Option("--backend", "-b")
    ] = "pytorch_local",
) -> None:
    """Run LoRA or full post-training (SFT, DPO, or GRPO/RLVR) on a Mold checkpoint."""
    from mold_runtime import (
        DpoExample,
        GrpoPrompt,
        LoraConfig,
        SftExample,
        run_dpo,
        run_grpo,
        run_mlx_sft,
        run_sft,
    )

    def _load_jsonl_items(path: Path, model_cls: type) -> list:
        if not path.is_file():
            raise FileNotFoundError(f"Post-training dataset file not found: {path}")
        items = []
        for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                items.append(model_cls.model_validate_json(stripped))
            except Exception as exc:
                raise ValueError(f"Invalid JSONL record at {path}:{idx}: {exc}") from exc
        if not items:
            raise ValueError(f"Post-training dataset file is empty: {path}")
        return items

    lora_cfg = LoraConfig(rank=lora_rank, alpha=lora_alpha) if lora_rank > 0 else None
    if method == "sft":
        sft_examples = _load_jsonl_items(data, SftExample) if data is not None else None
        if backend == "mlx_local":
            res = run_mlx_sft(
                checkpoint_dir,
                out,
                examples=sft_examples,
                max_steps=steps,
                lr=lr,
                lora=lora_cfg,
                precision=precision,
                grad_accum_steps=grad_accum,
                activation_checkpointing=ckpt,
                chat_template=chat_template,
            )
        else:
            res = run_sft(
                checkpoint_dir,
                out,
                examples=sft_examples,
                max_steps=steps,
                lr=lr,
                lora=lora_cfg,
                device_pref=device,
                precision=precision,
                grad_accum_steps=grad_accum,
                activation_checkpointing=ckpt,
                chat_template=chat_template,
            )
    elif method == "dpo":
        dpo_examples = _load_jsonl_items(data, DpoExample) if data is not None else None
        res = run_dpo(
            checkpoint_dir,
            out,
            examples=dpo_examples,
            beta=beta,
            max_steps=steps,
            lr=lr,
            lora=lora_cfg,
            device_pref=device,
            precision=precision,
            grad_accum_steps=grad_accum,
            activation_checkpointing=ckpt,
        )
    else:
        grpo_prompts = _load_jsonl_items(data, GrpoPrompt) if data is not None else None
        res = run_grpo(
            checkpoint_dir,
            out,
            prompts=grpo_prompts,
            group_size=group_size,
            max_steps=steps,
            lr=lr,
            lora=lora_cfg,
            device_pref=device,
            precision=precision,
            activation_checkpointing=ckpt,
        )

    lora_line = (
        f"  LoRA:       rank={res.lora.rank}, trainable={res.lora.trainable_params:,} "
        f"({res.lora.trainable_pct:.2f}%)\n"
        if res.lora
        else "  LoRA:       disabled (full fine-tuning)\n"
    )
    console.print(
        Panel.fit(
            f"[bold green]Post-Training Complete ({res.method.upper()})[/bold green] "
            f"in {res.elapsed_sec:.1f}s on [cyan]{res.device}[/cyan]\n"
            f"  Loss:       {res.initial_loss:.4f} -> {res.final_loss:.4f}\n"
            f"{lora_line}"
            f"  Checkpoint: {res.checkpoint_dir}",
            title="Mold Post-Training",
        )
    )


@app.command("curate")
@_cli_guard
def curate_cmd(
    inputs: Annotated[
        list[Path], typer.Argument(help="Input .txt, .md, .jsonl, .parquet, or .pdf files")
    ],
    out: Annotated[
        Path, typer.Option("--out", "-o", help="Output .jsonl or .parquet path")
    ] = Path("./curated.jsonl"),
    min_chars: Annotated[int, typer.Option("--min-chars")] = 32,
    mask_pii: Annotated[bool, typer.Option("--mask-pii/--no-mask-pii")] = True,
    near_dedup: Annotated[bool, typer.Option("--minhash/--no-minhash")] = True,
    threshold: Annotated[float, typer.Option("--threshold")] = 0.80,
) -> None:
    """Ingest Parquet/PDF/JSONL/TXT, filter quality, mask PII, and MinHash deduplicate."""
    from mold_runtime import CuratorConfig, curate_documents, ingest_documents

    raw_docs = ingest_documents(inputs)
    cfg = CuratorConfig(
        min_chars=min_chars,
        mask_pii=mask_pii,
        near_dedup=near_dedup,
        minhash_threshold=threshold,
    )
    _, rep = curate_documents(raw_docs, config=cfg, output_path=out)
    console.print(
        Panel.fit(
            f"[bold green]Data Curation Complete[/bold green]\n"
            f"  Input -> Kept: {rep.input_docs:,} -> [bold cyan]{rep.kept_docs:,}[/bold cyan]\n"
            f"  Dropped:       len={rep.dropped_length}, quality={rep.dropped_quality}, "
            f"exact_dup={rep.dropped_exact_dup}, minhash_dup={rep.dropped_near_dup}\n"
            f"  PII Redacted:  {rep.pii_redactions}\n"
            f"  Output:        {rep.output_path} ({rep.output_format})",
            title="Mold Data Curator",
        )
    )


@app.command("eval")
@_cli_guard
def eval_cmd(
    checkpoint_dir: Annotated[Path, typer.Argument(help="Checkpoint directory to evaluate")],
    compare: Annotated[
        Path | None, typer.Option("--compare", help="Optional base checkpoint for regression diff")
    ] = None,
    device: Annotated[Literal["auto", "cuda", "mps", "cpu"], typer.Option("--device")] = "auto",
) -> None:
    """Evaluate Perplexity, Bits-Per-Byte, and Log-Likelihood MCQ (with regression diff)."""
    from mold_runtime import compare_checkpoints, evaluate_checkpoint

    if compare is not None:
        diff = compare_checkpoints(compare, checkpoint_dir, device_pref=device)
        badge = (
            "[bold red]REGRESSED[/bold red]" if diff.regressed else "[bold green]PASS[/bold green]"
        )
        console.print(
            Panel.fit(
                f"Status: {badge}\n"
                f"  Perplexity: {diff.base_perplexity:.2f} -> {diff.candidate_perplexity:.2f} "
                f"(delta {diff.perplexity_delta:+.2f})\n"
                f"  Bits/Byte:  {diff.base_bpb:.3f} -> {diff.candidate_bpb:.3f} "
                f"(delta {diff.bpb_delta:+.3f})\n"
                f"  MCQ Acc:    {diff.base_mcq_accuracy:.1%} -> {diff.candidate_mcq_accuracy:.1%} "
                f"(delta {diff.mcq_accuracy_delta:+.1%})",
                title="Mold Regression Eval",
            )
        )
        return

    rep = evaluate_checkpoint(checkpoint_dir, device_pref=device)
    console.print(
        Panel.fit(
            f"[bold]{rep.architecture_name}[/bold] ({rep.device}, {rep.elapsed_sec:.2f}s)\n"
            f"  Perplexity:    [bold cyan]{rep.perplexity:.3f}[/bold cyan] "
            f"(loss={rep.cross_entropy_loss:.4f})\n"
            f"  Bits-Per-Byte: {rep.bits_per_byte:.4f} BPB "
            f"({rep.eval_tokens} tok / {rep.eval_bytes} B)\n"
            f"  MCQ Accuracy:  [bold]{rep.mcq_accuracy:.1%}[/bold] "
            f"({rep.mcq_correct}/{rep.mcq_total})",
            title="Mold Eval Report",
        )
    )


@app.command("collect")
@_cli_guard
def collect_cmd(
    source: Annotated[
        Literal["hf_dataset", "wikipedia", "arxiv", "git_repo", "urls"],
        typer.Option("--source", "-s", help="Collection source"),
    ] = "hf_dataset",
    name: Annotated[str, typer.Option("--name", "-n")] = "collected",
    out: Annotated[Path, typer.Option("--out", "-o", help="Datasets output directory")] = Path(
        "./datasets"
    ),
    preset: Annotated[
        str | None,
        typer.Option("--preset", help="HF preset (tinystories, fineweb-edu, ko-wikipedia, ...)"),
    ] = None,
    repo: Annotated[str | None, typer.Option("--repo", help="HF dataset repo ID")] = None,
    config: Annotated[str, typer.Option("--config")] = "default",
    lang: Annotated[str, typer.Option("--lang", help="Wikipedia lang (ko, en, ...)")] = "ko",
    query: Annotated[str | None, typer.Option("--query", "-q")] = None,
    target: Annotated[
        str | None, typer.Option("--target", help="Local path or Git repo URL")
    ] = None,
    url: Annotated[list[str] | None, typer.Option("--url", help="Public URL(s) to collect")] = None,
    max_docs: Annotated[int, typer.Option("--max-docs")] = 100,
    max_mb: Annotated[float, typer.Option("--max-mb")] = 200.0,
    curate: Annotated[bool, typer.Option("--curate/--no-curate")] = True,
) -> None:
    """Automatically collect & curate training corpora from HF, Wikipedia, arXiv, Git, or URLs."""
    from mold_runtime import CollectRequest, run_collection

    req = CollectRequest(
        source=source,
        name=name,
        hf_preset=preset,
        hf_repo_id=repo,
        hf_config=config,
        wiki_lang=lang,
        wiki_query=query,
        arxiv_query=query or "cat:cs.CL OR cat:cs.LG",
        git_target=target,
        urls=url or [],
        max_docs=max_docs,
        max_mb=max_mb,
        run_curator=curate,
    )
    _, res = run_collection(req, datasets_dir=out)
    console.print(
        Panel.fit(
            f"[bold green]Collected '{res.dataset_name}' ({res.source})[/bold green] "
            f"in {res.elapsed_sec:.1f}s\n"
            f"  Raw -> Kept: {res.raw_docs:,} -> [bold cyan]{res.kept_docs:,}[/bold cyan] docs "
            f"({res.total_chars:,} chars)\n"
            f"  Saved to:    {res.dataset_path}\n\n"
            f"Train directly on this dataset:\n"
            f"  [bold]uv run mold build llama-150m --corpus {res.dataset_path}[/bold]",
            title="Mold Data Collector",
        )
    )


if __name__ == "__main__":
    app()
