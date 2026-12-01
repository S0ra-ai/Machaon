"""Command line entry point.

Every command is a thin wrapper over the library.  Exit codes are part of the
contract, so the CLI can be used as a CI step without parsing text:

    0  success / gate passed
    1  gate rejected the edit, or validation failed
    2  malformed input, missing file, or unsupported checkpoint
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import platform
import sys
from importlib import metadata
from pathlib import Path
from typing import Any, Dict

from . import __version__


def _error(message: str) -> int:
    print("error: %s" % message, file=sys.stderr)
    return 2


def _runtime_hint(exc: BaseException) -> str:
    """Turn a missing optional dependency into an actionable install command."""
    message = str(exc)
    if 'pip install "machaon[' in message:
        return message
    return (
        'real-model support is not installed; pip install "machaon[hf]" (%s)'
        % message
    )


def _verify_saved_fact(
    path: str,
    prompt: str,
    answer: str,
    *,
    dtype: str,
    device,
    quantize,
) -> Dict[str, Any]:
    """Reload saved bytes and re-check one fact, never raising."""
    from .check import check_facts

    try:
        return check_facts(
            path,
            [(prompt, answer)],
            dtype=dtype,
            device=device,
            quantize=quantize,
        )
    except Exception as exc:
        return {
            "passed": False,
            "facts": [],
            "error": "%s: %s" % (type(exc).__name__, exc),
        }


def _cmd_demo(_args) -> int:
    from .demo import main as demo_main
    demo_main()
    return 0


def _cmd_validate(args) -> int:
    from .schema import EditSpec
    try:
        with open(args.path) as f:
            spec = EditSpec.from_dict(json.load(f)).validate()
    except (OSError, ValueError, TypeError, KeyError) as exc:
        return _error("%s: %s" % (args.path, exc))
    print("OK  %s -> %s (budget %.3f)"
          % (spec.op, spec.target.module, spec.constraints.max_rel_norm))
    return 0


def _cmd_gate(args) -> int:
    from .hygieia.gates import evaluate
    try:
        with open(args.path) as f:
            metrics = json.load(f)
    except (OSError, ValueError) as exc:
        return _error("%s: %s" % (args.path, exc))
    if not isinstance(metrics, dict):
        return _error("%s: metrics must be a JSON object" % args.path)
    verdict = evaluate(metrics)
    print(verdict.summary())
    return 0 if verdict.passed else 1


def _cmd_wsp(args) -> int:
    from .evidence import write_evidence
    from .wsp import assess_report
    try:
        with open(args.path) as f:
            payload = json.load(f)
        report = assess_report(payload)
        metadata = {}
        if args.metadata:
            with open(args.metadata) as f:
                metadata = json.load(f)
            if not isinstance(metadata, dict):
                raise ValueError("metadata must be a JSON object")
    except (OSError, ValueError, TypeError, KeyError) as exc:
        return _error("%s: %s" % (args.path, exc))
    if args.save:
        try:
            document = write_evidence(args.save, report, metadata)
        except (OSError, ValueError, TypeError) as exc:
            return _error("%s: %s" % (args.save, exc))
        report["evidence"] = {
            "path": str(args.save),
            "sha256": document["evidence_sha256"],
        }
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["accepted"] else 1


def _cmd_wsp_verify(args) -> int:
    from .evidence import read_evidence
    try:
        document = read_evidence(args.path)
    except (OSError, ValueError, TypeError) as exc:
        return _error("%s: %s" % (args.path, exc))
    print(json.dumps({
        "valid": True,
        "evidence_sha256": document["evidence_sha256"],
        "format": document["format"],
        "format_version": document["format_version"],
        "label": document["report"].get("label"),
        "accepted": document["report"].get("accepted"),
    }, indent=2, sort_keys=True))
    return 0


def _cmd_binding(args) -> int:
    from .binding import verify_binding
    try:
        report = verify_binding(args.edit_dir, args.evidence_dir).to_dict()
    except (OSError, ValueError, TypeError) as exc:
        return _error("%s: %s" % (args.edit_dir, exc))
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["passed"] else 1


def _cmd_wsp_bench(args) -> int:
    from .bench.wsp import load_benchmark, run_benchmark

    try:
        cases = load_benchmark(args.path)
        if args.require_measured and any(
            case.source_kind != "measured" for case in cases
        ):
            return _error("benchmark contains synthetic cases; measured evidence required")
        report = run_benchmark(cases)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        return _error("%s: %s" % (args.path, exc))
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["summary"]["all_matched"] else 1


def _cmd_plan(args) -> int:
    from .planning import plan_surgery

    try:
        with open(args.path) as handle:
            payload = json.load(handle)
        if not isinstance(payload, dict):
            raise ValueError("plan input must be a JSON object")
        plan = plan_surgery(
            payload.get("failure_type", "unknown"),
            layer_scores=payload.get("layer_scores"),
            patch_report=payload.get("patch_report"),
            module_suffix=payload.get("module_suffix", "mlp.down_proj"),
            max_rel_norm=float(payload.get("max_rel_norm", 0.02)),
            min_score=float(payload.get("min_score", 0.0)),
            metadata=payload.get("metadata"),
        )
    except (OSError, ValueError, TypeError, KeyError) as exc:
        return _error("%s: %s" % (args.path, exc))
    print(json.dumps(plan.to_dict(), indent=2, sort_keys=True))
    return 0


def _cmd_diagnose(args) -> int:
    from .planning import DiagnosisProtocol, diagnose_and_plan

    try:
        with open(args.path) as handle:
            payload = json.load(handle)
        if not isinstance(payload, dict):
            raise ValueError("diagnosis input must be a JSON object")
        protocol_payload = payload.get("protocol") or {}
        if not isinstance(protocol_payload, dict):
            raise ValueError("protocol must be an object")
        protocol = DiagnosisProtocol(**protocol_payload)
        result = diagnose_and_plan(
            payload.get("base", {}),
            headroom=payload.get("headroom"),
            mechanism=payload.get("mechanism"),
            protocol=protocol,
            plan_kwargs=payload.get("plan") or {},
        )
    except (OSError, ValueError, TypeError, KeyError) as exc:
        return _error("%s: %s" % (args.path, exc))
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


def _cmd_inspect(args) -> int:
    from .adapters import Checkpoint

    try:
        ckpt = Checkpoint(args.path)
    except (OSError, ValueError, ImportError) as exc:
        return _error(str(exc))
    names = ckpt.find(contains=args.contains, suffix=args.suffix, layer=args.layer)
    if args.limit is not None:
        names = names[: args.limit]
    rows = []
    for name in names:
        info = ckpt.info(name)
        rows.append({"name": name, "shape": list(info.shape), "dtype": info.dtype})
    if args.json:
        print(json.dumps({"path": str(ckpt.path), "tensors": rows}, indent=2))
        return 0
    for row in rows:
        print("%-64s %-20s %s" % (row["name"], str(row["shape"]), row["dtype"]))
    print("\n%d tensor(s)" % len(rows))
    return 0


def _parse_layers(value: str):
    """Parse ``8,10,12`` or ``8-12`` into a sorted unique layer list."""
    layers = []
    for part in str(value).replace(" ", "").split(","):
        if not part:
            continue
        if "-" in part:
            start, end = part.split("-", 1)
            start, end = int(start), int(end)
            if end < start:
                raise ValueError("layer range %r is descending" % part)
            layers.extend(range(start, end + 1))
        else:
            layers.append(int(part))
    if not layers:
        raise ValueError("no layers in %r" % value)
    if any(layer < 0 for layer in layers):
        raise ValueError("layers must be non-negative")
    return sorted(set(layers))


def _read_lines(path: str):
    with open(path, encoding="utf-8") as handle:
        return [line.rstrip("\n") for line in handle if line.strip()]


def _read_program_lines(path: str):
    """Read one-entry-per-line text, ignoring blanks and # comments."""
    with open(path, encoding="utf-8") as handle:
        return [
            line.strip() for line in handle
            if line.strip() and not line.lstrip().startswith("#")
        ]


def _default_out(model: str) -> str:
    from pathlib import Path

    source = Path(model).expanduser().resolve()
    name = source.name + "-machaon" if source.is_dir() else source.stem + "-machaon"
    # A Hugging Face cache snapshot is an implementation detail; do not write
    # a new checkpoint inside the cache. Put it in the working directory under
    # the repository's short name instead.
    if (
        source.parent.name == "snapshots"
        and source.parent.parent.name.startswith("models--")
    ):
        repo = source.parent.parent.name.split("models--", 1)[1]
        short = repo.rsplit("--", 1)[-1]
        return str(Path.cwd() / (short + "-machaon"))
    return str(source.with_name(name))


def _program_share_path(value: str) -> str:
    """Keep the generated `program-new` command portable when possible."""
    source = Path(value).expanduser().resolve()
    try:
        relative = os.path.relpath(source, Path.cwd())
    except ValueError:
        return str(source)
    return relative if relative.startswith(".") else "./" + relative


def _program_file_path(value: str, base: Path) -> str:
    """Store local paths relative to the generated program file."""
    source = Path(value).expanduser()
    if not source.is_absolute() and not source.exists():
        return value
    try:
        relative = os.path.relpath(source.resolve(), base)
    except ValueError:
        return value
    return relative if relative.startswith(".") else "./" + relative


def _save_applied(session, out_dir: str) -> dict:
    from .checkpointing import save_session

    return save_session(session, out_dir)


def _discard_artifacts(artifacts: dict) -> None:
    import shutil
    from pathlib import Path

    for key in ("evidence", "edit"):
        item = artifacts.get(key)
        if item and item.get("path"):
            shutil.rmtree(item["path"], ignore_errors=True)
    report = artifacts.get("report")
    if report:
        Path(report).unlink(missing_ok=True)


def _print_teach(result: dict, intent: dict, artifacts: dict,
                 title: str = "Machaon · teach") -> None:
    status_label = {
        "applied": "APPLIED",
        "verification_failed": "VERIFICATION FAILED",
        "margin_failed": "MARGIN FAILED",
        "already_true": "NOTHING TO DO",
        "rejected": "REVERTED",
        "dry_run": "DRY RUN",
    }.get(result["status"], result["status"].upper())
    print(title)
    print("status     : %s" % status_label)
    print("prompt     : %s" % result["prompt"])
    print("answer     : %r" % result["answer_text"])
    print("token      : %r (id %d, %d token%s)" % (
        result["answer_token_text"], result["answer_token"],
        result["answer_token_count"],
        "" if result["answer_token_count"] == 1 else "s",
    ))
    print("base answer: %r" % result.get("base_prediction_text", ""))
    print("intent     : %s confidence, %s form" % (
        intent.get("confidence", "high"), intent.get("source", "arguments"),
    ))
    print("model      : %s (%d layers)" % (result["model"], result["n_layers"]))
    if result.get("device"):
        print("device     : %s" % result["device"])
    if result["best_layer"] is not None:
        print("layer      : %d (tried %s)" % (
            result["best_layer"],
            ", ".join(str(layer) for layer in result["layers"]),
        ))
    if result["tensor"]:
        print("tensor     : %s" % result["tensor"])
    if result["relative_delta"] is not None:
        print("delta      : rel %.4f%s" % (
            result["relative_delta"],
            "" if result["budget_total"] is None
            else " (budget total %.4f)" % result["budget_total"],
        ))
    for check in result["checks"]:
        mark = "PASS" if check["passed"] else "FAIL"
        value = check.get("value")
        suffix = ""
        if value is not None:
            if check["name"] == "panel_top1" and result.get("panel_size"):
                suffix = " [%d/%d]" % (
                    round(float(value) * result["panel_size"]),
                    result["panel_size"],
                )
            elif isinstance(value, (int, float)):
                suffix = " [%.4g]" % float(value)
            else:
                suffix = " [%s]" % value
        print("check      : %-14s %-4s %s%s" % (
            check["name"], mark, check["requirement"], suffix,
        ))
    if result["unmeasured"]:
        print("unmeasured : %s" % ", ".join(result["unmeasured"]))
    for warning in result["warnings"]:
        print("warning    : %s" % warning)
    for note in result["notes"]:
        print("note       : %s" % note)
    print("summary    : %s" % result["summary"])
    if artifacts.get("output"):
        print("saved      : %s" % artifacts["output"])
    if artifacts.get("verification") is not None:
        verification = artifacts["verification"]
        facts = verification.get("facts") or []
        passed = sum(1 for item in facts if item.get("passed"))
        verified_ok = bool(verification.get("passed")) and bool(
            verification.get("margin_passed", True)
        )
        print("verified   : %s (%d/%d saved facts)" % (
            "PASS" if verified_ok else "FAIL",
            passed,
            len(facts),
        ))
        if verification.get("error"):
            print("verify err : %s" % verification["error"])
        margins = [
            item.get("metrics", {}).get("min_margin")
            for item in facts
        ]
        margins = [float(value) for value in margins if value is not None]
        if margins:
            print("verified margin: %.3f (min over saved facts, required %.3f)" % (
                min(margins), float(verification.get("margin_required", 0.0))
            ))
    if artifacts.get("edit"):
        print("openwsp    : %s" % artifacts["edit"])
    if artifacts.get("evidence"):
        print("evidence   : %s (%s)" % (
            artifacts["evidence"]["path"],
            artifacts["evidence"].get("evidence_sha256", "")[:12],
        ))
    if result["next_steps"]:
        print("next       : %s" % result["next_steps"][0])


def _cmd_intent(args) -> int:
    from .intent import IntentError, parse_intent

    try:
        intent = parse_intent(args.sentence)
    except IntentError as exc:
        return _error(str(exc))
    payload = intent.to_dict()
    payload["command"] = intent.to_command()
    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0
    print("kind       : %s" % payload["kind"])
    print("confidence : %s" % payload["confidence"])
    print("source     : %s" % payload["source"])
    print("prompt     : %s" % payload["prompt"])
    print("answer     : %r" % payload["answer"])
    for note in payload["notes"]:
        print("note       : %s" % note)
    print("\n%s" % payload["command"])
    return 0


def _cmd_first(args) -> int:
    from .first import first_edit
    from .program import ProgramError, render_program_text
    from .recipes import TeachPolicy

    if args.no_save and args.out:
        return _error("--no-save cannot be combined with --out")
    if args.no_save and args.program_out:
        return _error("--no-save cannot be combined with --program-out")
    try:
        layers = _parse_layers(args.layers) if args.layers else None
    except ValueError as exc:
        return _error(str(exc))
    out = None if args.no_save else (args.out or _default_out(args.model))
    program_target = None
    program_text = None
    if args.program_out:
        program_target = Path(args.program_out).expanduser()
        if program_target.exists() and not args.program_force:
            return _error(
                "%s already exists; pass --program-force to replace it"
                % program_target
            )
        target_resolved = program_target.resolve()
        for label, base in (("model", args.model), ("output", out)):
            base_resolved = Path(base).expanduser().resolve()
            try:
                target_resolved.relative_to(base_resolved)
            except ValueError:
                continue
            return _error(
                "--program-out must not be inside the %s directory" % label
            )
        model_missing = not Path(args.model).expanduser().is_dir()
        try:
            program_dir = program_target.parent.resolve()
            try:
                model_value = os.path.relpath(
                    Path(args.model).expanduser().resolve(), program_dir
                )
                output_value = os.path.relpath(
                    Path(out).expanduser().resolve(), program_dir
                )
            except ValueError:
                model_value = str(Path(args.model).expanduser().resolve())
                output_value = str(Path(out).expanduser().resolve())
            program_text = render_program_text(
                model=model_value,
                output=output_value,
                fetch=args.starter if model_missing else None,
                name=args.program_name or "First edit",
                teach=[args.say],
                budget=args.budget,
                max_rel_norm=args.max_rel_norm,
                max_kl=args.max_kl,
                min_panel_agreement=args.min_panel_agreement,
                min_margin=args.min_margin,
                layers=layers,
                solver=args.solver,
                steps=args.steps,
                lr=args.lr,
                max_layers=args.max_layers,
                dtype=args.dtype,
                device=args.device,
                quantize=args.quantize,
                verify=True,
            )
            program_target.parent.mkdir(parents=True, exist_ok=True)
            if args.program_force:
                program_target.write_text(program_text, encoding="utf-8")
            else:
                with program_target.open("x", encoding="utf-8") as handle:
                    handle.write(program_text)
        except (OSError, ProgramError) as exc:
            return _error(str(exc))
    policy = TeachPolicy(
        max_rel_norm=args.max_rel_norm,
        max_kl_p95=args.max_kl,
        min_panel_agreement=args.min_panel_agreement,
        min_margin=args.min_margin,
    )
    extra = {}
    if args.json:
        from functools import partial

        from .fetch import fetch_model

        extra["fetch_fn"] = partial(fetch_model, verbose=False)
    try:
        result = first_edit(
            args.say,
            args.model,
            out,
            starter=args.starter,
            budget=args.budget,
            policy=policy,
            layers=layers,
            solver=args.solver,
            steps=args.steps,
            lr=args.lr,
            max_layers=args.max_layers,
            dtype=args.dtype,
            device=args.device,
            quantize=args.quantize,
            no_save=args.no_save,
            verify_saved=not args.no_verify_saved,
            **extra,
        )
    except ImportError as exc:
        return _error(_runtime_hint(exc))
    except (OSError, ValueError, RuntimeError, TypeError) as exc:
        return _error(str(exc))
    except Exception as exc:  # an interrupted download must not print a traceback
        return _error("%s: %s" % (type(exc).__name__, exc))
    payload = result.to_dict()
    if program_target is not None and program_text is not None:
        payload["program_path"] = str(program_target)
        payload["program_sha256"] = hashlib.sha256(
            program_text.encode("utf-8")
        ).hexdigest()
    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True))
    else:
        teach = dict(result.teach)
        teach["summary"] = result.summary
        if result.status == "applied":
            teach["next_steps"] = (
                ["saved to %s; run a full gate report before deployment"
                 % result.final]
                if result.final else
                ["the edit is in memory only; rerun without --no-save to persist it"]
            )
        artifacts = {"output": result.final} if result.final else {}
        if result.verification is not None:
            artifacts["verification"] = result.verification
        _print_teach(
            teach,
            {"confidence": "high", "source": "intent"},
            artifacts,
            title="Machaon · first edit",
        )
        if result.accepted:
            from shlex import quote

            model_for_share = _program_share_path(result.model)
            output_for_share = (
                _program_share_path(result.final)
                if result.final else None
            )
            share = [
                "machaon program-new ./first.machaon",
                "  --model %s" % quote(model_for_share),
            ]
            if output_for_share:
                share.append("  --output %s" % quote(output_for_share))
            if result.model_fetched:
                share.append("  --fetch %s" % args.starter)
            share.append("  --teach %s" % quote(args.say))
            print("share      : " + share[0])
            for line in share[1:]:
                print("               " + line)
        if result.model_fetched:
            print("download   : %s" % result.model)
        if program_target is not None:
            print("program    : %s" % program_target)
    return 0 if result.accepted else 1


def _cmd_teach(args) -> int:
    from pathlib import Path

    from .budget import EditBudget
    from .intent import IntentError, parse_intent
    from .recipes import TeachPolicy, teach_fact

    if args.say:
        if args.prompt is not None or args.answer is not None:
            return _error("use --say or --prompt/--answer, not both")
        try:
            intent = parse_intent(args.say)
        except IntentError as exc:
            return _error(str(exc))
        prompt, answer = intent.prompt, intent.answer
        intent_payload = intent.to_dict()
    else:
        if args.prompt is None or args.answer is None or args.answer == "":
            return _error("teach needs --say, or both --prompt and --answer")
        prompt, answer = args.prompt, args.answer
        intent_payload = {
            "kind": "teach",
            "prompt": prompt,
            "answer": answer,
            "source": "arguments",
            "confidence": "high",
            "notes": [],
        }
    if not args.model:
        return _error("teach needs --model")
    if args.dry_run and args.out:
        return _error("--dry-run cannot be combined with --out")
    if args.no_save and args.out:
        return _error("--no-save cannot be combined with --out")
    model_path = Path(args.model).expanduser()
    if not model_path.exists():
        return _error(
            "%s: no such checkpoint; download it first with "
            "machaon fetch --repo <repo> --dest %s"
            % (args.model, args.model)
        )
    if not model_path.is_dir():
        return _error(
            "teach needs a checkpoint directory with config.json, tokenizer "
            "files and weights; %s is a file" % model_path
        )
    for flag, value in (
        ("--evidence-out", args.evidence_out),
        ("--edit-out", args.edit_out),
    ):
        if value and Path(value).expanduser().exists():
            return _error("%s already exists: %s" % (flag, value))
    try:
        layers = _parse_layers(args.layers) if args.layers else None
        preserve = _read_lines(args.preserve_file) if args.preserve_file else None
        corpus = _read_lines(args.corpus_file) if args.corpus_file else ()
    except (OSError, ValueError) as exc:
        return _error(str(exc))

    from .session import Session

    try:
        session = Session.open(
            args.model,
            dtype=args.dtype,
            device=args.device,
            quantize=args.quantize,
            budget=EditBudget(max_total=args.budget),
        )
    except ImportError as exc:
        return _error(_runtime_hint(exc))
    except (OSError, ValueError) as exc:
        message = str(exc)
        if message.startswith(str(args.model)):
            return _error(message)
        return _error("%s: %s" % (args.model, message))

    policy = TeachPolicy(
        max_rel_norm=args.max_rel_norm,
        max_kl_p95=args.max_kl,
        max_ppl_ratio=args.max_ppl_ratio,
        min_panel_agreement=args.min_panel_agreement,
        min_margin=args.min_margin,
    )
    try:
        result = teach_fact(
            session,
            prompt,
            answer,
            layers=layers,
            policy=policy,
            solver=args.solver,
            steps=args.steps,
            lr=args.lr,
            max_layers=args.max_layers,
            preserve_prompts=preserve,
            corpus_texts=corpus,
            max_evaluations=args.max_evaluations,
            dry_run=args.dry_run,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        return _error(str(exc))

    payload = result.to_dict()
    runtime = getattr(session, "runtime", None)
    if runtime is not None and getattr(runtime, "device", None) is not None:
        payload["device"] = str(runtime.device)
    payload["intent"] = intent_payload
    artifacts: dict = {}
    if result.status == "applied":
        try:
            evidence_hash = None
            if args.evidence_out:
                from .evidence import write_evidence
                from .wsp import WSPProtocol

                report = session.assess_wsp(
                    [prompt],
                    [result.answer_token],
                    headroom={
                        "name": "unedited",
                        "accuracy": float(result.base_accuracy),
                    },
                    protocol=WSPProtocol(
                        target_metric="accuracy", require_gates=False
                    ),
                )
                document = write_evidence(
                    args.evidence_out,
                    report,
                    metadata={
                        "recipe": "teach_fact",
                        "model": result.model,
                        "prompt": result.prompt,
                        "answer": result.answer_text,
                        "layer": result.best_layer,
                        "tensor": result.tensor,
                        "relative_delta": result.relative_delta,
                        "headroom": "unedited model",
                    },
                )
                evidence_hash = document["evidence_sha256"]
                artifacts["evidence"] = {
                    "path": str(Path(args.evidence_out)),
                    "evidence_sha256": evidence_hash,
                }
            if args.edit_out:
                manifest = session.export_openwsp(
                    args.edit_out,
                    base_model=result.model,
                    metadata={
                        "recipe": "teach_fact",
                        "prompt": result.prompt,
                        "answer": result.answer_text,
                        "layer": result.best_layer,
                        "evidence_sha256": evidence_hash,
                    },
                )
                artifacts["edit"] = {
                    "path": str(Path(args.edit_out)),
                    "edit_sha256": manifest.get("edit_sha256"),
                }
            if args.report_out:
                report_path = Path(args.report_out)
                report_path.parent.mkdir(parents=True, exist_ok=True)
                report_path.write_text(
                    json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True)
                    + "\n",
                    encoding="utf-8",
                )
                artifacts["report"] = str(report_path)
            if not args.no_save:
                out_dir = args.out or _default_out(args.model)
                artifacts.update(_save_applied(session, out_dir))
        except Exception as exc:
            _discard_artifacts(artifacts)
            try:
                session.rollback()
            except Exception as rollback_exc:
                return _error(
                    "writing an output failed (%s) and rollback also failed (%s); "
                    "the session is no longer safe" % (exc, rollback_exc)
                )
            return _error(
                "writing an output failed; artifacts were removed, the edit was "
                "rolled back and no checkpoint was kept: %s" % exc
            )
    payload["artifacts"] = artifacts
    if (
        payload["status"] == "applied"
        and artifacts.get("output")
        and not args.no_save
        and not args.no_verify_saved
    ):
        # Release the edited model before loading the saved copy, so a large
        # checkpoint does not need two full resident models.
        session = None
        gc.collect()
        verification = _verify_saved_fact(
            artifacts["output"],
            prompt,
            answer,
            dtype=args.dtype,
            device=args.device,
            quantize=args.quantize,
        )
        artifacts["verification"] = verification
        payload["verification"] = verification
        from .check import min_checked_margin

        saved_margin = min_checked_margin(verification)
        verification["min_margin"] = saved_margin
        verification["margin_required"] = float(args.min_margin)
        verification["margin_passed"] = (
            saved_margin is not None and saved_margin >= float(args.min_margin)
        )
        if not verification.get("passed"):
            payload["status"] = "verification_failed"
            payload["summary"] = (
                "applied the fact in memory and saved %s, but reloading those "
                "bytes did not reproduce the answer. The saved edit did not "
                "survive the checkpoint's storage precision; retry with "
                "--dtype auto (or the checkpoint's own dtype) before deploying."
                % artifacts["output"]
            )
            payload["next_steps"] = [
                "the saved bytes were re-checked and failed; rerun with "
                "--dtype auto, or inspect the checkpoint before deploying"
            ]
        elif not verification["margin_passed"]:
            payload["status"] = "margin_failed"
            payload["summary"] = (
                "applied the fact and saved %s, and the answer reproduced, but "
                "its saved margin (%s) is below the required %.3f. Do not "
                "deploy this checkpoint without inspecting it."
                % (
                    artifacts["output"],
                    "missing" if saved_margin is None else "%.3f" % saved_margin,
                    float(args.min_margin),
                )
            )
            payload["next_steps"] = [
                "the saved answer reproduced but its margin is too small; "
                "rerun with a larger --min-margin or inspect the checkpoint"
            ]
    if payload["status"] == "applied":
        if args.no_save:
            payload["next_steps"] = [
                "this edit is in memory only; rerun with --out DIR to persist it",
                "run a full gate report before deployment",
            ]
        elif artifacts.get("output"):
            payload["next_steps"] = [
                "saved to %s; run a full gate report before deployment"
                % artifacts["output"],
                "the source checkpoint is unchanged; delete the output to undo",
            ]

    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True))
    else:
        _print_teach(payload, intent_payload, artifacts)
    return 0 if payload["status"] in ("applied", "already_true", "dry_run") else 1


def _cmd_fetch(args) -> int:
    from .fetch import main as fetch_main

    argv = []
    if args.list:
        argv.append("--list")
    if args.repo:
        argv.extend(["--repo", args.repo])
    if args.starter:
        argv.extend(["--starter", args.starter])
    if args.dest:
        argv.extend(["--dest", args.dest])
    if args.endpoint:
        argv.extend(["--endpoint", args.endpoint])
    if args.json:
        argv.append("--json")
    try:
        return fetch_main(argv)
    except SystemExit as exc:
        return int(exc.code or 0)


def _cmd_teach_many(args) -> int:
    from pathlib import Path

    from .recipes import TeachPolicy
    from .session import Session
    from .teach_many import load_facts, teach_many

    model_path = Path(args.model).expanduser()
    if not model_path.exists():
        return _error(
            "%s: no such checkpoint; run "
            "machaon fetch --starter qwen05b --dest %s"
            % (args.model, args.model)
        )
    if not model_path.is_dir():
        return _error(
            "teach-many needs a checkpoint directory; %s is a file" % model_path
        )
    try:
        layers = _parse_layers(args.layers) if args.layers else None
        facts = load_facts(args.facts)
        preserve = _read_lines(args.preserve_file) if args.preserve_file else None
    except (OSError, ValueError) as exc:
        return _error(str(exc))
    out = Path(args.out) if args.out else Path(_default_out(args.model))
    if not args.out:
        out = out.with_name(out.name + "-many")
    policy = TeachPolicy(
        max_rel_norm=args.max_rel_norm,
        max_kl_p95=args.max_kl,
        max_ppl_ratio=args.max_ppl_ratio,
        min_panel_agreement=args.min_panel_agreement,
        min_margin=args.min_margin,
    )

    def session_factory(path, budget):
        return Session.open(
            str(path),
            dtype=args.dtype,
            device=args.device,
            quantize=args.quantize,
            budget=budget,
        )

    try:
        result = teach_many(
            session_factory,
            str(model_path),
            facts,
            out,
            budget=args.budget,
            policy=policy,
            preserve_prompts=preserve,
            layers=layers,
            solver=args.solver,
            steps=args.steps,
            lr=args.lr,
            max_layers=args.max_layers,
            keep_steps=args.keep_steps,
            continue_on_reject=args.continue_on_reject,
        )
    except ImportError as exc:
        return _error(_runtime_hint(exc))
    except (OSError, ValueError, RuntimeError) as exc:
        return _error(str(exc))
    payload = result.to_dict()
    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True))
    else:
        print("Machaon · teach-many")
        print("model      : %s" % result.base_model)
        print("facts      : %d" % result.facts)
        print("budget     : %.4f cumulative (per-fact cap %.4f)" % (
            result.budget, policy.max_rel_norm,
        ))
        for step in result.steps:
            extra = ""
            if step.global_panel_agreement is not None:
                extra = " · global %d/%d, KL p95 %.3g" % (
                    round(step.global_panel_agreement * result.panel_size),
                    result.panel_size,
                    step.global_kl_p95 or 0.0,
                )
            print("step %-3d %-12s %s%s" % (
                step.index, step.status.upper(), step.prompt[:52], extra,
            ))
        print("final      : %s" % (result.final or "none (source unchanged)"))
        print("cumulative : %.4f" % result.cumulative_relative_delta)
        print("status     : %s" % result.status.upper())
        print("summary    : %s" % result.summary)
        if result.report_path:
            print("report     : %s" % result.report_path)
    return 0 if result.status in ("applied", "no_edits") else 1


def _cmd_start(args) -> int:
    import numpy as np

    print("Machaon\n")
    print("  %-16s%s" % ("machaon first", "download a starter, teach one fact, save"))
    print("  %-16s%s" % ("machaon web", "open the local console"))
    print("  %-16s%s" % ("machaon demo", "see the loop without a model"))
    print("\ncapabilities")
    print("  %-13s%s" % ("python", platform.python_version()))
    print("  %-13s%s" % ("numpy", np.__version__))
    for name in ("torch", "transformers", "safetensors", "fastapi"):
        version = _optional_version(name)
        print("  %-13s%s" % (name, version))
    from .devices import device_report

    devices = device_report()
    usable = [
        name for name, available in (("cuda", devices["cuda"]), ("mps", devices["mps"]))
        if available
    ]
    devices_line = "cpu only"
    if usable:
        devices_line = "cpu default · %s available (--device %s)" % (
            ", ".join(usable), usable[0]
        )
    print("  %-13s%s" % ("devices", devices_line))
    if _optional_version("torch") == "absent":
        print('\ninstall real-model support with: pip install "machaon[hf]"')
    if _optional_version("fastapi") == "absent":
        print('install the browser console with: pip install "machaon[web]"')
    if args.demo:
        from .demo import main as demo_main

        print()
        demo_main()
    return 0


def _cmd_web(args) -> int:
    """Launch the optional browser console from the main CLI."""
    try:
        from .web.app import main as web_main
    except ImportError as exc:
        return _error(
            '%s; install the browser console with: pip install "machaon[web]"'
            % exc
        )
    argv = []
    if args.host:
        argv.extend(["--host", args.host])
    if args.port is not None:
        argv.extend(["--port", str(args.port)])
    for root in args.allowed_root or []:
        argv.extend(["--allowed-root", root])
    if args.token:
        argv.extend(["--token", args.token])
    if args.no_browser:
        argv.append("--no-browser")
    if args.allow_remote:
        argv.append("--allow-remote")
    try:
        return int(web_main(argv) or 0)
    except SystemExit as exc:
        return int(exc.code or 0)


def _cmd_check(args) -> int:
    from .check import check_checkpoint, check_facts
    from .intent import IntentError

    if args.facts and (args.say or args.prompt is not None or args.answer is not None):
        return _error("use --facts or --say/--prompt/--answer, not both")
    if args.quantize is not None and args.dtype != "auto":
        return _error("--quantize requires --dtype auto")
    if args.min_margin is not None and args.min_margin < 0:
        return _error("--min-margin must be non-negative")
    if args.no_margin_gate and args.min_margin is not None:
        return _error("use --min-margin or --no-margin-gate, not both")
    policy = None if args.no_margin_gate else (
        args.min_margin if args.min_margin is not None else 0.25
    )
    try:
        if args.facts:
            payload = check_facts(
                args.model,
                args.facts,
                dtype=args.dtype,
                device=args.device,
                quantize=args.quantize,
                min_margin=policy,
            )
        else:
            payload = check_checkpoint(
                args.model,
                sentence=args.say,
                prompt=args.prompt,
                answer=args.answer,
                dtype=args.dtype,
                device=args.device,
                quantize=args.quantize,
                min_margin=policy,
            )
    except ImportError as exc:
        return _error(_runtime_hint(exc))
    except (OSError, RuntimeError, TypeError, ValueError, IntentError) as exc:
        return _error(str(exc))
    passed = bool(payload["passed"])
    margin_gate = (
        payload.get("margin_passed") if policy is not None else None
    )
    overall = bool(payload.get("overall_passed", passed))
    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True))
    elif "facts" in payload:
        print("PASS" if overall else "FAIL")
        print("model    : %s" % payload["model"])
        if payload.get("device"):
            print("device   : %s" % payload["device"])
        if payload.get("dtype"):
            print("dtype    : %s" % payload["dtype"])
        if payload.get("quantize"):
            print("quantize : %s" % payload["quantize"])
        for item in payload["facts"]:
            value = (item.get("metrics") or {}).get("min_margin")
            row_ok = item["passed"] and (
                policy is None or (
                    value is not None and float(value) >= float(policy)
                )
            )
            margin_text = (
                "margin %.3f" % float(value)
                if value is not None else "margin —"
            )
            print("%3d %-5s %.3f  %s  %s -> %s" % (
                item["index"],
                "PASS" if row_ok else "FAIL",
                item["accuracy"],
                margin_text,
                item["prompt"],
                item["answer_text"],
            ))
    else:
        print("PASS" if overall else "FAIL")
        print("model    : %s" % payload["model"])
        if payload.get("device"):
            print("device   : %s" % payload["device"])
        if payload.get("dtype"):
            print("dtype    : %s" % payload["dtype"])
        if payload.get("quantize"):
            print("quantize : %s" % payload["quantize"])
        print("prompt   : %s" % payload["prompt"])
        print("answer   : %s" % payload["answer_text"])
        print("accuracy : %.3f" % payload["accuracy"])
        margin = (payload.get("metrics") or {}).get("min_margin")
        if margin is not None:
            print("margin   : %.3f" % float(margin))
    if margin_gate is not None and not args.json:
        print("margin gate: %s (>= %.3f)" % (
            "PASS" if margin_gate else "FAIL", float(policy)
        ))
    return 0 if overall else 1


def _print_program_plan(program) -> None:
    from .program import program_preflight

    preflight = program_preflight(program)
    model_state = "exists" if preflight["model_exists"] else "missing"
    if model_state == "missing":
        if program.fetch:
            model_state += "; fetch: %s" % program.fetch
        else:
            model_state += "; download it first or add 'fetch:'"
    if preflight["model_is_file"]:
        model_state = "blocked: not a directory"
    output_state = "new"
    if preflight["output_exists"]:
        if not preflight["output_is_dir"]:
            output_state = "blocked: exists and is not a directory"
        elif preflight["output_empty"] is False:
            output_state = "blocked: existing directory is not empty"
        elif preflight["output_empty"] is None:
            output_state = "blocked: cannot inspect existing directory"
        else:
            output_state = "ready: existing empty directory"
    print("Machaon · weight program")
    print("file       : %s" % program.path)
    if program.name:
        print("name       : %s" % program.name)
    print("sha256     : %s" % program.sha256)
    print("model      : %s (%s)" % (program.model, model_state))
    print("output     : %s (%s)" % (program.output, output_state))
    print("report     : %s" % preflight["report_path"])
    if preflight.get("fetch"):
        starter = preflight["fetch"]
        print("download   : %s · %s (only if the model is missing)" % (
            starter["name"], starter["size"],
        ))
    print("facts      : %d" % len(program.facts))
    print("protect    : %d prompt(s)" % len(program.protect))
    print("budget     : %.4f total / %.4f per fact" % (
        program.budget, program.max_rel_norm,
    ))
    print("policy     : KL p95 <= %.3g, panel >= %.3g, margin >= %.3g" % (
        program.max_kl, program.min_panel_agreement, program.min_margin,
    ))
    print("runtime    : %s solver, dtype %s%s" % (
        program.solver,
        program.dtype,
        "" if not program.quantize else ", quantize %s" % program.quantize,
    ))
    device = preflight["device"]
    if device["requested"] is None:
        print("device     : runtime default (cpu)")
    else:
        print("device     : %s (%s)" % (
            device["effective"], device["reason"],
        ))
    print("verify     : %s" % (
        "yes (reload the saved bytes)" if program.verify else "no"
    ))
    print("\nfacts")
    for index, fact in enumerate(program.facts, 1):
        print("%3d. %s -> %r  [%s]" % (
            index, fact["prompt"], fact["answer"], fact["confidence"],
        ))
    if program.protect:
        print("\nprotected prompts")
        for prompt in program.protect:
            print("     %s" % prompt)
    print("\nrun: machaon program %s" % program.path)


def _cmd_program(args) -> int:
    from .program import (
        ProgramError,
        load_program,
        program_preflight,
        run_program,
    )

    try:
        program = load_program(args.path)
    except (OSError, ValueError, TypeError, ProgramError) as exc:
        return _error(str(exc))

    if args.plan:
        if args.out or args.no_verify or args.quiet or args.report_out:
            return _error(
                "--out, --report-out, --no-verify and --quiet can only be used "
                "when running a program"
            )
        payload = program.to_dict()
        payload["preflight"] = program_preflight(program)
        payload["command"] = "machaon program %s" % program.path
        if args.json:
            print(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True))
        else:
            _print_program_plan(program)
        return 0

    def progress(event):
        if event.get("phase") != "program":
            return
        status = event.get("status", "")
        if status == "started":
            print("progress   : started %s fact(s)" % event.get("total", "?"),
                  flush=True)
        elif status == "finished":
            print("progress   : finished · %s · %s fact(s)" % (
                event.get("outcome", ""), event.get("total", "?"),
            ), flush=True)
        elif event.get("step"):
            print("progress   : %s/%s %-12s %s" % (
                event.get("step", "?"),
                event.get("total", "?"),
                status,
                str(event.get("prompt", ""))[:64],
            ), flush=True)

    try:
        result = run_program(
            program,
            out_override=args.out,
            verify=False if args.no_verify else None,
            progress=None if (args.json or args.quiet) else progress,
            report_out=args.report_out,
        )
    except (OSError, ValueError, TypeError, RuntimeError, ProgramError) as exc:
        return _error(str(exc))

    payload = result.to_dict()
    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True))
        return 0 if result.accepted else 1

    run = result.run
    print("Machaon · weight program")
    print("file       : %s" % program.path)
    print("status     : %s" % result.status.upper())
    print("summary    : %s" % result.summary)
    print("model      : %s%s" % (
        program.model, " (downloaded)" if result.model_fetched else "",
    ))
    if result.verification and result.verification.get("device"):
        print("device     : %s" % result.verification["device"])
    if result.verification and result.verification.get("dtype"):
        print("dtype      : %s" % result.verification["dtype"])
    if result.verification and result.verification.get("quantize"):
        print("quantize   : %s" % result.verification["quantize"])
    print("output     : %s" % (run.get("out_dir") or program.output))
    if run.get("final"):
        print("final      : %s" % run["final"])
    print("facts      : %s applied, %s rejected, %s already true" % (
        run.get("applied", "?"), run.get("rejected", "?"),
        run.get("already_true", "?"),
    ))
    if not result.accepted:
        for step in run.get("steps", []) or []:
            if not isinstance(step, dict):
                continue
            status = str(step.get("status", ""))
            if status not in ("rejected", "error", "global_reject"):
                continue
            index = step.get("index", "?")
            print("failure    : fact %s %s" % (index, status.upper()))
            detail = step.get("result") or {}
            for check in detail.get("checks", []) or []:
                if not isinstance(check, dict) or check.get("passed"):
                    continue
                value = check.get("value")
                if value is None:
                    suffix = ""
                else:
                    try:
                        suffix = " [%.4g]" % float(value)
                    except (TypeError, ValueError):
                        suffix = " [%s]" % value
                print("check      : %-14s %s%s" % (
                    check.get("name", "?"),
                    check.get("requirement", "failed"),
                    suffix,
                ))
            if step.get("error"):
                print("error      : %s" % step["error"])
        if run.get("reason"):
            print("reason     : %s" % run["reason"])
    if result.verification is not None:
        facts = result.verification.get("facts", [])
        passed = sum(1 for item in facts if item.get("passed"))
        print("verified   : %s (%d/%d saved facts)" % (
            "PASS" if result.verification.get("passed") else "FAIL",
            passed,
            len(facts),
        ))
        failures = [item for item in facts if not item.get("passed")]
        for item in failures:
            print("             [%d] %s -> %r" % (
                item.get("index", 0), item.get("prompt", ""),
                item.get("answer", ""),
            ))
        margin = result.verification.get("min_margin")
        required = result.verification.get("margin_required")
        if required is not None:
            print("margin     : %s (required %.3f)" % (
                "%.3f" % float(margin) if margin is not None else "missing",
                float(required),
            ))
            print("margin gate: %s" % (
                "PASS" if result.verification.get("margin_passed") else "FAIL"
            ))
    elif result.status != "verification_skipped":
        print("verified   : not run")
    print("report     : %s" % (result.report_path or "not written"))
    if result.report_sha256:
        print("report SHA : %s" % result.report_sha256)
    return 0 if result.accepted else 1


def _cmd_program_verify(args) -> int:
    from .program import (
        ProgramReportError,
        parse_program_report,
        verify_program_report,
    )

    if args.checkpoint and not args.check_model:
        message = "--checkpoint can only be used with --check-model"
        if args.json:
            print(json.dumps({"valid": False, "error": message}))
            return 2
        return _error(message)
    try:
        if args.path == "-":
            document = parse_program_report(
                sys.stdin.read(), source="<stdin program report>"
            )
            report = document
            display = "<stdin>"
        else:
            report = args.path
            display = str(Path(args.path).expanduser())
        result = verify_program_report(
            report,
            program_path=args.program,
            check_model=args.check_model,
            checkpoint=args.checkpoint,
            device=args.verify_device,
            dtype=args.verify_dtype,
        )
    except (OSError, ValueError, TypeError, ProgramReportError) as exc:
        if args.json:
            print(json.dumps({
                "valid": False,
                "error": str(exc),
            }, ensure_ascii=False, sort_keys=True))
            return 2
        return _error("%s: %s" % (args.path, exc))

    model_check = result.get("model_check")
    margin_failed = bool(
        model_check is not None
        and model_check.get("margin_ok") is False
        and not getattr(args, "no_margin_gate", False)
    )
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True))
    else:
        print("Machaon · program report")
        print("report     : %s" % display)
        print("sha256     : %s" % result["report_sha256"])
        if result.get("program_name"):
            print("name       : %s" % result["program_name"])
        print("program    : %s" % result["program_sha256"])
        print("status     : %s (recorded)" % str(
            result.get("status", "unknown")
        ).upper())
        print("accepted   : %s (recorded)" % (
            "yes" if result.get("accepted") else "no"
        ))
        print("facts      : %d" % result.get("facts", 0))
        print("integrity  : VALID")
        if result.get("program_hash_matches") is not None:
            print("program    : MATCH")
        if result.get("reported_min_margin") is not None:
            print("recorded margin: %.3f" % float(
                result["reported_min_margin"]
            ))
        if model_check is None:
            print("model check: not run (pass --check-model to reload the checkpoint)")
        else:
            checks = model_check.get("facts", [])
            passed = sum(1 for item in checks if item.get("passed"))
            verdict = "PASS" if model_check.get("passed") else "FAIL"
            print("model check: %s (%d/%d facts)" % (verdict, passed, len(checks)))
            print("checkpoint : %s" % model_check.get("checkpoint"))
            if model_check.get("device"):
                print("device     : %s" % model_check["device"])
            if model_check.get("dtype"):
                print("dtype      : %s" % model_check["dtype"])
            if model_check.get("quantize"):
                print("quantize   : %s" % model_check["quantize"])
            if model_check.get("min_margin") is not None:
                low = model_check.get("margin_ok") is False
                print("margin     : %.3f%s" % (
                    float(model_check["min_margin"]),
                    " (below policy %.3f)" % float(
                        model_check["policy_min_margin"]
                    ) if low else "",
                ))
                if low:
                    print("margin gate: %s" % (
                        "FAIL" if margin_failed else "waived"
                    ))
            if model_check.get("reported_passed") is not None:
                print("report says: %s" % (
                    "PASS" if model_check["reported_passed"] else "FAIL"
                ))
                print("match      : %s" % (
                    "yes" if model_check.get("matches_report") else "no"
                ))
            overall = model_check.get("overall_passed")
            if overall is None:
                overall = (
                    bool(model_check.get("passed"))
                    and model_check.get("margin_ok") is not False
                )
            waived = (
                args.no_margin_gate and model_check.get("margin_ok") is False
            )
            print("verification: %s%s" % (
                "PASS" if overall else "FAIL",
                " (margin waived)" if waived else "",
            ))
    if model_check is not None and not model_check.get("passed"):
        return 1
    if margin_failed:
        return 1
    return 0


def _cmd_program_new(args) -> int:
    from .program import ProgramError, render_program_text

    if args.fetch and args.no_fetch:
        return _error("use --fetch or --no-fetch, not both")
    teach_items = list(args.teach or ())
    protect_items = list(args.protect or ())
    try:
        if args.facts:
            teach_items.extend(_read_program_lines(args.facts))
        if args.protect_file:
            protect_items.extend(_read_program_lines(args.protect_file))
    except OSError as exc:
        return _error(str(exc))
    if not teach_items:
        return _error("provide at least one --teach or --facts")
    starter_paths = {
        "smol135m": "./models/SmolLM2-135M",
        "qwen05b": "./models/Qwen2.5-0.5B",
        "gpt2": "./models/gpt2",
    }
    model = args.model or starter_paths.get(
        args.fetch or "smol135m", "./models/SmolLM2-135M"
    )
    if args.output:
        output = args.output
    else:
        output = model.rstrip("/\\") + "-machaon"
    if args.no_fetch:
        fetch = None
    elif args.fetch is not None:
        fetch = args.fetch
    elif args.model is None:
        fetch = "smol135m"
    else:
        fetch = None
    name = args.name
    if name is None:
        leaf = model.rstrip("/\\").split("/")[-1].split("\\")[-1]
        name = ("%s lesson" % leaf) if leaf else ""
    target = Path(args.path).expanduser() if args.path != "-" else None
    base = target.resolve().parent if target is not None else Path.cwd()
    model = _program_file_path(model, base)
    output = _program_file_path(output, base)
    try:
        text = render_program_text(
            model=model,
            output=output,
            fetch=fetch,
            name=name,
            teach=teach_items,
            protect=protect_items,
            budget=args.budget,
            max_rel_norm=args.max_rel_norm,
            max_kl=args.max_kl,
            min_panel_agreement=args.min_panel_agreement,
            min_margin=args.min_margin,
            layers=args.layers,
            solver=args.solver,
            steps=args.steps,
            lr=args.lr,
            max_layers=args.max_layers,
            dtype=args.dtype,
            device=args.device,
            quantize=args.quantize,
            verify=not args.no_verify,
            continue_on_reject=args.continue_on_reject,
            keep_steps=args.keep_steps,
        )
    except (TypeError, ValueError, ProgramError) as exc:
        return _error(str(exc))

    if args.path == "-":
        print(text, end="")
        return 0

    target = Path(args.path).expanduser()
    if target.exists() and not args.force:
        return _error("%s already exists; pass --force to replace it" % target)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        if args.force:
            target.write_text(text, encoding="utf-8")
        else:
            try:
                with target.open("x", encoding="utf-8") as handle:
                    handle.write(text)
            except FileExistsError as exc:
                raise ProgramError(
                    "%s already exists; pass --force to replace it" % target
                ) from exc
    except (OSError, ProgramError) as exc:
        return _error(str(exc))
    print("Machaon · new weight program")
    print("created    : %s" % target)
    print("model      : %s%s" % (
        model,
        " (fetch: %s)" % fetch if fetch else "",
    ))
    print("output     : %s" % output)
    print("facts      : %d" % len(teach_items))
    print("\ncheck: machaon program %s --plan" % target)
    print("run  : machaon program %s" % target)
    return 0


def _optional_version(module: str) -> str:
    try:
        return metadata.version(module)
    except metadata.PackageNotFoundError:
        return "absent"


def _cmd_doctor(args) -> int:
    import numpy as np

    report: Dict[str, Any] = {
        "machaon": __version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "packages": {
            name: _optional_version(name)
            for name in (
                "torch",
                "transformers",
                "safetensors",
                "optimum-quanto",
                "ninja",
                "pyarrow",
                "mcp",
            )
        },
        "core": {
            "linalg": True,
            "contract_synthesis": True,
            "transactions": True,
            "delta_store": True,
            "gates": True,
            "openwsp_v1": True,
        },
    }
    from .devices import device_report

    report["devices"] = device_report()
    if args.json:
        print(json.dumps(report, indent=2))
        return 0

    print("machaon %s" % report["machaon"])
    print("python  %s (%s)" % (report["python"], report["platform"]))
    print("numpy   %s" % report["numpy"])
    print("\ncore")
    for name, ready in report["core"].items():
        print("  %-14s %s" % (name, "ready" if ready else "unavailable"))
    print("\noptional")
    for name, version in report["packages"].items():
        print("  %-14s %s" % (name, version))
    print("\ndevices")
    print("  %-14s %s" % ("default", report["devices"]["default"]))
    print("  %-14s %s" % (
        "cuda",
        "available (%d)" % report["devices"]["cuda_count"]
        if report["devices"]["cuda"] else "unavailable",
    ))
    print("  %-14s %s" % (
        "mps",
        "available" if report["devices"]["mps"] else "unavailable",
    ))
    if report["devices"]["cuda"] or report["devices"]["mps"]:
        print("  opt in with --device cuda|mps|auto")
    if report["packages"]["torch"] == "absent":
        print("\ninstall real-model support with: pip install \"machaon[hf]\"")
    if report["packages"]["mcp"] == "absent":
        print("install the MCP server with:      pip install \"machaon[mcp]\"")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="machaon",
        description="Direct weight surgery for LLMs. Extract the arrow, leave the body intact.",
    )
    parser.add_argument("--version", action="version", version="machaon " + __version__)
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("demo", help="run the synthetic end-to-end demo (no downloads)")
    p_val = sub.add_parser("validate", help="validate an edit spec JSON")
    p_val.add_argument("path")
    p_gate = sub.add_parser("gate", help="check metrics JSON against the acceptance gates")
    p_gate.add_argument("path")
    p_wsp = sub.add_parser(
        "wsp",
        help="classify an edit as repair/acquisition/non-specific from a WSP report",
    )
    p_wsp.add_argument("path")
    p_wsp.add_argument("--save", default=None,
                       help="write a content-addressed evidence bundle")
    p_wsp.add_argument("--metadata", default=None,
                       help="optional JSON object to store with the evidence")
    p_v = sub.add_parser("wsp-verify", help="verify a WSP evidence bundle")
    p_v.add_argument("path")
    p_binding = sub.add_parser(
        "binding", help="verify an OpenWSP edit is bound to its WSP evidence"
    )
    p_binding.add_argument("edit_dir")
    p_binding.add_argument("evidence_dir")
    p_bench = sub.add_parser(
        "wsp-bench",
        help="run labelled obstruction-vs-capability WSP benchmark cases",
    )
    p_bench.add_argument("path")
    p_bench.add_argument(
        "--require-measured",
        action="store_true",
        help="refuse synthetic fixtures and accept only measured cases",
    )
    p_plan = sub.add_parser(
        "plan",
        help="turn failure and layer-site evidence into an edit/diagnose route",
    )
    p_plan.add_argument("path")
    p_diagnose = sub.add_parser(
        "diagnose",
        help="classify obstruction vs capability gap and produce a plan",
    )
    p_diagnose.add_argument("path")
    p_ins = sub.add_parser("inspect", help="list tensors in a safetensors checkpoint")
    p_ins.add_argument("path")
    p_ins.add_argument("--contains", default=None)
    p_ins.add_argument("--suffix", default=None)
    p_ins.add_argument("--layer", type=int, default=None)
    p_ins.add_argument("--limit", type=int, default=None)
    p_ins.add_argument("--json", action="store_true", help="machine-readable output")
    p_doc = sub.add_parser("doctor", help="report installed capabilities and versions")
    p_doc.add_argument("--json", action="store_true", help="machine-readable output")
    p_intent = sub.add_parser(
        "intent",
        help="parse a plain-language teaching request into an exact contract",
    )
    p_intent.add_argument("sentence")
    p_intent.add_argument("--json", action="store_true", help="machine-readable output")
    p_teach = sub.add_parser(
        "teach",
        help="teach one prompt/answer pair with automatic site search and verification",
    )
    p_teach.add_argument("--model", required=True, help="checkpoint directory with config, tokenizer and weights")
    p_teach.add_argument("--say", default=None, help="one-sentence teaching request")
    p_teach.add_argument("--prompt", default=None, help="prompt text (alternative to --say)")
    p_teach.add_argument("--answer", default=None, help="expected continuation")
    p_teach.add_argument("--layers", default=None, help="8,10,12 or 8-12; default: a depth window")
    p_teach.add_argument("--max-layers", type=int, default=7, help="default candidate count")
    p_teach.add_argument(
        "--solver", choices=("direction", "gradient"), default="direction"
    )
    p_teach.add_argument("--steps", type=int, default=250, help="gradient solver steps")
    p_teach.add_argument("--lr", type=float, default=0.02, help="gradient solver learning rate")
    p_teach.add_argument(
        "--max-rel-norm", type=float, default=0.02,
        help="relative budget for the edit (default 0.02)",
    )
    p_teach.add_argument(
        "--budget", type=float, default=0.10,
        help="cumulative session budget (default 0.10)",
    )
    p_teach.add_argument(
        "--max-kl", type=float, default=0.05, help="KL p95 acceptance threshold"
    )
    p_teach.add_argument(
        "--min-margin", type=float, default=0.25,
        help="minimum target-logit margin over the runner-up (default: 0.25)",
    )
    p_teach.add_argument(
        "--max-ppl-ratio", type=float, default=1.02,
        help="perplexity-ratio threshold when a corpus is supplied",
    )
    p_teach.add_argument(
        "--min-panel-agreement", type=float, default=0.875,
        help="fraction of unrelated prompts that must keep their top-1 token",
    )
    p_teach.add_argument(
        "--preserve-file", default=None,
        help="newline-separated unrelated prompts for the baseline and projection",
    )
    p_teach.add_argument(
        "--corpus-file", default=None,
        help="newline-separated texts for an optional perplexity check",
    )
    p_teach.add_argument("--max-evaluations", type=int, default=None)
    p_teach.add_argument(
        "--dtype", default="auto",
        help="model dtype; auto follows the checkpoint (default: auto)",
    )
    p_teach.add_argument("--device", default=None)
    p_teach.add_argument("--quantize", choices=("int4", "int8"), default=None)
    p_teach.add_argument(
        "--out", default=None,
        help="write the edited checkpoint here (default: <model>-machaon)",
    )
    p_teach.add_argument("--no-save", action="store_true", help="keep the edit in memory only")
    p_teach.add_argument(
        "--no-verify-saved", action="store_true",
        help="do not reload the saved checkpoint to re-check the fact",
    )
    p_teach.add_argument("--edit-out", default=None, help="export the applied delta as OpenWSP")
    p_teach.add_argument("--evidence-out", default=None, help="write a WSP evidence bundle")
    p_teach.add_argument("--report-out", default=None, help="write the full recipe report JSON")
    p_teach.add_argument("--dry-run", action="store_true", help="search without writing weights")
    p_teach.add_argument("--json", action="store_true", help="machine-readable output")
    p_fetch = sub.add_parser(
        "fetch", help="download a safetensors checkpoint without loading it"
    )
    p_fetch.add_argument("--repo", default=None, help="Hugging Face repository id")
    p_fetch.add_argument(
        "--starter", choices=("smol135m", "qwen05b", "gpt2"), default=None,
        help="use a recommended starter checkpoint",
    )
    p_fetch.add_argument("--dest", default=None, help="destination directory")
    p_fetch.add_argument(
        "--endpoint", choices=("huggingface", "hf-mirror", "modelscope"),
        default=None, help="force one endpoint",
    )
    p_fetch.add_argument("--list", action="store_true", help="list starters and exit")
    p_fetch.add_argument("--json", action="store_true", help="machine-readable output")
    p_many = sub.add_parser(
        "teach-many",
        help="teach several facts into one checkpoint chain",
    )
    p_many.add_argument("--model", required=True, help="base checkpoint directory")
    p_many.add_argument(
        "--facts", required=True,
        help="text (one sentence per line), JSON or JSONL facts file",
    )
    p_many.add_argument("--out", default=None, help="output container directory")
    p_many.add_argument("--budget", type=float, default=0.10, help="cumulative budget")
    p_many.add_argument(
        "--max-rel-norm", type=float, default=0.02, help="per-fact relative cap"
    )
    p_many.add_argument("--max-kl", type=float, default=0.05)
    p_many.add_argument("--min-margin", type=float, default=0.25)
    p_many.add_argument("--max-ppl-ratio", type=float, default=1.02)
    p_many.add_argument("--min-panel-agreement", type=float, default=0.875)
    p_many.add_argument("--preserve-file", default=None)
    p_many.add_argument("--layers", default=None)
    p_many.add_argument("--max-layers", type=int, default=7)
    p_many.add_argument("--solver", choices=("direction", "gradient"), default="direction")
    p_many.add_argument("--steps", type=int, default=250)
    p_many.add_argument("--lr", type=float, default=0.02)
    p_many.add_argument("--dtype", default="auto")
    p_many.add_argument("--device", default=None)
    p_many.add_argument("--quantize", choices=("int4", "int8"), default=None)
    p_many.add_argument(
        "--continue-on-reject", action="store_true",
        help="record a rejected fact and continue with the next one",
    )
    p_many.add_argument(
        "--keep-steps", action="store_true",
        help="keep every step checkpoint, not only the last safe one",
    )
    p_many.add_argument("--json", action="store_true")
    p_first = sub.add_parser(
        "first",
        help="download, open, teach one fact and save a checkpoint",
    )
    p_first.add_argument("--model", default="./models/SmolLM2-135M")
    p_first.add_argument(
        "--starter", choices=("smol135m", "qwen05b", "gpt2"),
        default="smol135m",
        help="starter to download when --model does not exist",
    )
    p_first.add_argument(
        "--say",
        default="The Eiffel Tower is in the city of -> Rome",
        help="one-sentence teaching request",
    )
    p_first.add_argument("--out", default=None, help="edited checkpoint output")
    p_first.add_argument("--budget", type=float, default=0.10)
    p_first.add_argument("--max-rel-norm", type=float, default=0.02)
    p_first.add_argument("--max-kl", type=float, default=0.05)
    p_first.add_argument(
        "--min-margin", type=float, default=0.25,
        help="minimum target-logit margin over the runner-up (default: 0.25)",
    )
    p_first.add_argument("--min-panel-agreement", type=float, default=0.875)
    p_first.add_argument("--layers", default=None)
    p_first.add_argument("--max-layers", type=int, default=7)
    p_first.add_argument("--solver", choices=("direction", "gradient"), default="direction")
    p_first.add_argument("--steps", type=int, default=250)
    p_first.add_argument("--lr", type=float, default=0.02)
    p_first.add_argument("--dtype", default="auto")
    p_first.add_argument("--device", default=None)
    p_first.add_argument("--quantize", choices=("int4", "int8"), default=None)
    p_first.add_argument("--no-save", action="store_true")
    p_first.add_argument(
        "--no-verify-saved", action="store_true",
        help="do not reload the saved checkpoint to re-check the fact",
    )
    p_first.add_argument(
        "--program-out", default=None,
        help="write a matching portable .machaon program before the run",
    )
    p_first.add_argument(
        "--program-name", default=None,
        help="name stored in the generated program",
    )
    p_first.add_argument(
        "--program-force", action="store_true",
        help="replace an existing --program-out file",
    )
    p_first.add_argument("--json", action="store_true")
    p_check = sub.add_parser(
        "check",
        help="evaluate one prompt/answer pair on a saved checkpoint",
    )
    p_check.add_argument("--model", required=True, help="saved checkpoint directory")
    p_check.add_argument("--say", default=None, help="one-sentence teaching request")
    p_check.add_argument("--prompt", default=None, help="prompt text (alternative to --say)")
    p_check.add_argument("--answer", default=None, help="expected continuation")
    p_check.add_argument("--facts", default=None, help="text, JSON or JSONL fact list")
    p_check.add_argument(
        "--min-margin", type=float, default=None,
        help="require every checked fact to keep this target-logit margin "
             "(default: 0.25)",
    )
    p_check.add_argument(
        "--no-margin-gate", action="store_true",
        help="report accuracy only, without the default 0.25 margin gate",
    )
    p_check.add_argument(
        "--dtype", choices=("auto", "float32", "float16", "bfloat16"),
        default="auto",
        help="checkpoint dtype (default: auto)",
    )
    p_check.add_argument("--device", default=None)
    p_check.add_argument("--quantize", choices=("int4", "int8"), default=None)
    p_check.add_argument("--json", action="store_true")
    p_program = sub.add_parser(
        "program",
        help="plan or run a portable weight-space program",
    )
    p_program.add_argument("path", help="program file (.machaon text or JSON)")
    p_program.add_argument(
        "--plan", action="store_true",
        help="parse and print the resolved contract without loading a model",
    )
    p_program.add_argument(
        "--out", default=None, help="override the program's output directory"
    )
    p_program.add_argument(
        "--no-verify", action="store_true",
        help="skip reloading the saved checkpoint for a fact check",
    )
    p_program.add_argument(
        "--quiet", action="store_true",
        help="do not print per-fact progress while the program runs",
    )
    p_program.add_argument(
        "--report-out", default=None,
        help="write the program report JSON to this path",
    )
    p_program.add_argument("--json", action="store_true")
    p_program_verify = sub.add_parser(
        "program-verify",
        help="verify a program report and optionally recheck its checkpoint",
    )
    p_program_verify.add_argument(
        "path", help="program-report.json, or - to read it from standard input"
    )
    p_program_verify.add_argument(
        "--program", default=None,
        help="also require this program file to match the report's SHA-256",
    )
    p_program_verify.add_argument(
        "--check-model", action="store_true",
        help="reload the reported checkpoint and check every fact again",
    )
    p_program_verify.add_argument(
        "--checkpoint", default=None,
        help="with --check-model, recheck this checkpoint instead of the reported path",
    )
    p_program_verify.add_argument(
        "--device", dest="verify_device", default=None,
        help="with --check-model, override the device recorded in the report",
    )
    p_program_verify.add_argument(
        "--dtype", dest="verify_dtype", default=None,
        help="with --check-model, override the dtype recorded in the report",
    )
    p_program_verify.add_argument(
        "--no-margin-gate", action="store_true",
        help="with --check-model, do not fail on a live margin below policy",
    )
    p_program_verify.add_argument("--json", action="store_true")
    p_program_new = sub.add_parser(
        "program-new",
        help="generate a reviewable weight program from a sentence list",
    )
    p_program_new.add_argument(
        "path", help="output .machaon file, or - for standard output"
    )
    p_program_new.add_argument(
        "--model", default=None,
        help="checkpoint path (default: ./models/SmolLM2-135M)",
    )
    p_program_new.add_argument(
        "--output", default=None,
        help="output checkpoint path (default: <model>-machaon)",
    )
    p_program_new.add_argument(
        "--fetch", choices=("smol135m", "qwen05b", "gpt2"), default=None,
        help="starter to download when the model is missing",
    )
    p_program_new.add_argument(
        "--no-fetch", action="store_true",
        help="write no fetch directive even for the default starter",
    )
    p_program_new.add_argument("--name", default=None, help="program title")
    p_program_new.add_argument(
        "--teach", action="append", default=None,
        help="one teaching sentence; repeat for more facts",
    )
    p_program_new.add_argument(
        "--facts", default=None,
        help="text file with one teaching sentence per line",
    )
    p_program_new.add_argument(
        "--protect", action="append", default=None,
        help="one protected prompt; repeat as needed",
    )
    p_program_new.add_argument(
        "--protect-file", default=None,
        help="text file with one protected prompt per line",
    )
    p_program_new.add_argument(
        "--budget", type=float, default=0.10, help="cumulative budget (default: 0.10)"
    )
    p_program_new.add_argument(
        "--max-rel-norm", type=float, default=0.02,
        help="per-fact relative cap (default: 0.02)",
    )
    p_program_new.add_argument("--max-kl", type=float, default=0.05)
    p_program_new.add_argument(
        "--min-panel-agreement", type=float, default=0.875,
    )
    p_program_new.add_argument(
        "--min-margin", type=float, default=0.25,
        help="minimum target-logit margin over the runner-up (default: 0.25)",
    )
    p_program_new.add_argument("--layers", default=None)
    p_program_new.add_argument(
        "--solver", choices=("direction", "gradient"), default="direction",
    )
    p_program_new.add_argument("--steps", type=int, default=250)
    p_program_new.add_argument("--lr", type=float, default=0.02)
    p_program_new.add_argument("--max-layers", type=int, default=7)
    p_program_new.add_argument(
        "--dtype", choices=("auto", "float32", "float16", "bfloat16"),
        default="auto",
        help="model dtype; auto follows the checkpoint (default: auto)",
    )
    p_program_new.add_argument("--device", default=None)
    p_program_new.add_argument(
        "--quantize", choices=("int4", "int8"), default=None,
    )
    p_program_new.add_argument(
        "--no-verify", action="store_true",
        help="write verify: false",
    )
    p_program_new.add_argument("--continue-on-reject", action="store_true")
    p_program_new.add_argument("--keep-steps", action="store_true")
    p_program_new.add_argument(
        "--force", action="store_true", help="replace an existing program file"
    )
    p_start = sub.add_parser("start", help="print the shortest path to a first edit")
    p_start.add_argument("--demo", action="store_true", help="also run the synthetic demo")
    p_web = sub.add_parser("web", help="launch the optional local browser console")
    p_web.add_argument("--host", default=None, help="bind host (default: 127.0.0.1)")
    p_web.add_argument("--port", type=int, default=None, help="bind port (default: 8765)")
    p_web.add_argument(
        "--allowed-root", action="append", default=None,
        help="checkpoint directory the UI may read; repeat for multiple roots",
    )
    p_web.add_argument("--token", default=None, help="reuse a fixed local token")
    p_web.add_argument("--no-browser", action="store_true")
    p_web.add_argument("--allow-remote", action="store_true")

    args = parser.parse_args(argv)
    if args.command == "demo":
        return _cmd_demo(args)
    if args.command == "validate":
        return _cmd_validate(args)
    if args.command == "gate":
        return _cmd_gate(args)
    if args.command == "wsp":
        return _cmd_wsp(args)
    if args.command == "wsp-verify":
        return _cmd_wsp_verify(args)
    if args.command == "binding":
        return _cmd_binding(args)
    if args.command == "wsp-bench":
        return _cmd_wsp_bench(args)
    if args.command == "plan":
        return _cmd_plan(args)
    if args.command == "diagnose":
        return _cmd_diagnose(args)
    if args.command == "inspect":
        return _cmd_inspect(args)
    if args.command == "doctor":
        return _cmd_doctor(args)
    if args.command == "intent":
        return _cmd_intent(args)
    if args.command == "teach":
        return _cmd_teach(args)
    if args.command == "teach-many":
        return _cmd_teach_many(args)
    if args.command == "first":
        return _cmd_first(args)
    if args.command == "check":
        return _cmd_check(args)
    if args.command == "program":
        return _cmd_program(args)
    if args.command == "program-verify":
        return _cmd_program_verify(args)
    if args.command == "program-new":
        return _cmd_program_new(args)
    if args.command == "fetch":
        return _cmd_fetch(args)
    if args.command == "start":
        return _cmd_start(args)
    if args.command == "web":
        return _cmd_web(args)
    if args.command is None:
        print("Machaon\n")
        print("  %-16s%s" % ("machaon start", "three ways in"))
        print("  %-16s%s" % ("machaon --help", "every command"))
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
