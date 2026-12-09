"""Link another campaign's photutils and AutoProf results into an isoster-only re-fit.

A re-fit of the isoster arms alone (session B, unit B5) leaves the other tools' fits where
they are. The round-2 scorer (``analysis/round2_small_sample.py``) reads
``<dataset>/<galaxy__scenario>/<tool>/arms/*/run_record.json`` of one campaign folder, so
this script puts a symbolic link ``<target>/<dataset>/<input>/<tool>`` pointing at
``<source>/<dataset>/<input>/<tool>`` into every input folder that the re-fit created.

Nothing is copied, moved or overwritten: an existing link to the same folder is left as it
is, anything else already at a link's place stops the script before any link is made. Each
input's ``MANIFEST.json`` must agree between the two campaigns (image path, initial
geometry, reference radius, image shape), so a link never pairs fits of different images.
The links made are listed in ``<target>/linked_tool_results_<dataset>.json``.

Run with::

    uv run python -m benchmarks.exhausted.campaigns.link_tool_results \\
        --source <output_root>/round2_huang2013_2026_10_10 \\
        --target <output_root>/round2_huang2013_2026_12_05 --dataset huang2013 [--dry-run]
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

MANIFEST_KEYS = ("initial_geometry", "effective_Re_pix", "image_shape")


def same_input(source_manifest: dict, target_manifest: dict) -> bool:
    """True when both manifests describe the same image and starting geometry."""
    if source_manifest["extra"]["fits_path"] != target_manifest["extra"]["fits_path"]:
        return False
    return all(source_manifest[key] == target_manifest[key] for key in MANIFEST_KEYS)


def plan_links(source: Path, target: Path, dataset: str, tools: list[str]) -> tuple[list[tuple[Path, Path]], list[str]]:
    """Every (link, destination) pair to make, and every problem that forbids making them."""
    links, problems = [], []
    inputs = sorted(p for p in (target / dataset).glob("*__*") if (p / "MANIFEST.json").is_file())
    if not inputs:
        problems.append(f"no input folders with MANIFEST.json in {target / dataset}")
    for input_dir in inputs:
        source_input = source / dataset / input_dir.name
        if not (source_input / "MANIFEST.json").is_file():
            problems.append(f"{input_dir.name}: not in the source campaign")
            continue
        source_manifest = json.loads((source_input / "MANIFEST.json").read_text())
        target_manifest = json.loads((input_dir / "MANIFEST.json").read_text())
        if not same_input(source_manifest, target_manifest):
            problems.append(f"{input_dir.name}: MANIFEST.json differs between the campaigns")
            continue
        for tool in tools:
            destination = source_input / tool
            link = input_dir / tool
            if not destination.is_dir() or destination.is_symlink():
                problems.append(f"{input_dir.name}: source {tool} folder missing or itself a link")
            elif link.is_symlink():
                if Path(os.readlink(link)) != destination:
                    problems.append(f"{link}: a link to another folder already exists")
            elif link.exists():
                problems.append(f"{link}: already exists and is not a link")
            else:
                links.append((link, destination))
    return links, problems


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, required=True, help="campaign folder holding the other tools' fits")
    parser.add_argument("--target", type=Path, required=True, help="campaign folder of the isoster re-fit")
    parser.add_argument("--dataset", required=True, help="dataset folder inside both campaigns")
    parser.add_argument("--tools", nargs="+", default=["photutils", "autoprof"])
    parser.add_argument("--dry-run", action="store_true", help="check and count, make no link")
    args = parser.parse_args()
    source, target = args.source.resolve(), args.target.resolve()
    if source == target or source in target.parents or target in source.parents:
        raise SystemExit("source and target must be two separate campaign folders")
    if "isoster" in args.tools:
        raise SystemExit("isoster is the re-fitted tool; it is never linked")

    links, problems = plan_links(source, target, args.dataset, args.tools)
    if problems:
        print("\n".join(problems[:50]))
        raise SystemExit(f"{len(problems)} problem(s); no link made")
    print(f"{len(links)} links to make ({', '.join(args.tools)}) in {target / args.dataset}")
    if args.dry_run:
        return
    for link, destination in links:
        link.symlink_to(destination, target_is_directory=True)

    # What the scorer will see: run records through the links, per tool.
    records = {
        tool: len(list((target / args.dataset).glob(f"*__*/{tool}/arms/*/run_record.json")))
        for tool in ["isoster"] + args.tools
    }
    print(f"run records visible per tool: {records}")
    log = target / f"linked_tool_results_{args.dataset}.json"
    previous = json.loads(log.read_text()) if log.is_file() else []
    previous.append(
        dict(
            source=str(source),
            dataset=args.dataset,
            tools=args.tools,
            links_made=len(links),
            run_records_visible=records,
            time=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        )
    )
    log.write_text(json.dumps(previous, indent=2) + "\n")


if __name__ == "__main__":
    main()
