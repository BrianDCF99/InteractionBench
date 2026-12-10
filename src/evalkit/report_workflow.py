"""The text and files of `evalkit report`, shared by the command and by InteractionBench's
integrated evaluation.

`report_text()` assembles report.txt exactly as `evalkit report` prints it; `write_outputs()`
writes report.txt, report.json, report.csv, the hug human CSVs and (optionally) the figures into
one folder.
"""

from __future__ import annotations

from pathlib import Path


def report_text(
    runs,
    keys,
    *,
    origins=(),
    physics_part: str = "",
    expect=None,
    existing=None,
    limits=None,
    only_selected: bool = False,
) -> str:
    """report.txt: selected-metrics table and its not-run lines, then the full text (or only the
    warnings), the physics section and the references footer. `limits` = {label: {joint: [lo,
    hi]}} for the observation lines (INFERRED cross-model comparisons)."""
    from .metric_tags import metrics_text
    from .report import (
        comparison_tables,
        hand_gap_text,
        hug_diagnostics_text,
        observations_text,
        pdf_wrist_text,
        penetration_text,
        reproduction_text,
        summary_table,
        warnings_text,
    )
    from .selection import not_run_reasons, references_footer, selected_table

    existing = existing or {}
    sel = [
        selected_table(runs, keys),
        *[
            f"not run: {k}: {why} ({', '.join(who)})"
            for (k, why), who in not_run_reasons(runs, keys).items()
        ],
    ]
    full = [
        summary_table(runs),
        hand_gap_text(runs),
        warnings_text(runs),
        reproduction_text(runs, expect),
        hug_diagnostics_text(runs, existing),
        pdf_wrist_text(runs, expect=expect, tau=expect[1] if expect else 0.2),
        penetration_text(runs, existing),
        comparison_tables(runs),
        observations_text(runs, limits or {}),
        metrics_text(),
    ]
    scn_names = sorted({r.result["meta"]["scenario"] for r in runs})
    parts = [
        *origins,
        "\n".join(sel),
        *([warnings_text(runs)] if only_selected else full),
        physics_part,
        references_footer(keys, scn_names),
    ]
    return "\n\n".join(p for p in parts if p)


def write_outputs(
    runs, out, keys, text: str, *, plots: bool = True, theme: str = "light", plot_tau: float = 0.35
):
    """Write report.txt, report.json, report.csv, the hug human CSVs and, with `plots`, the
    figures. Returns [report.txt, report.json, report.csv, ...] (every file written)."""
    from .report import write_csv, write_hug_human_csv, write_json

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.txt").write_text(text + "\n")
    jpath = write_json(out / "report.json", runs)
    written = [
        out / "report.txt",
        jpath,
        write_csv(out / "report.csv", runs),
        *write_hug_human_csv(out, runs),
    ]
    if plots:
        from .plots import make_all_plots

        written += make_all_plots(
            runs, out, theme=theme, tau=plot_tau, json_path=jpath, metrics=keys
        )
    return written
