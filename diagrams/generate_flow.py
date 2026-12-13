"""Flowchart of the Genesis workflow: from script to trained organism."""
import os
from pathlib import Path

from graphviz import Digraph

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_STEM = BASE_DIR / "flow_genesis"


def _graphviz_on_path() -> None:
    if not os.environ.get("PATH", "").lower().find("graphviz") >= 0:
        candidate = r"C:\Program Files\Graphviz\bin"
        if (Path(candidate) / "dot.exe").is_file():
            os.environ["PATH"] += os.pathsep + candidate


def build_flow() -> Digraph:
    graph = Digraph("genesis_flow", format="png", engine="dot")
    graph.attr(
        rankdir="TB",
        splines="polyline",
        nodesep="0.5",
        ranksep="0.6",
        pad="0.5",
        bgcolor="white",
        dpi="160",
        fontname="Arial",
        fontsize="16",
        labelloc="t",
        label="WORKFLOW FLOWCHART - GENESIS SANDBOX SYSTEM\n ",
    )
    graph.attr("node", fontname="Arial", fontsize="10", margin="0.16,0.10")
    graph.attr(
        "edge", fontname="Arial", fontsize="9", arrowsize="0.75", color="#526579"
    )

    graph.node("start", "Start: a phenomenon idea", shape="oval",
               style="filled", fillcolor="#E2E8F0", color="#64748B")
    graph.node("script", "Write a script in examples/\n(challenge or place)",
               shape="box", style="rounded,filled",
               fillcolor="#eaf1fb", color="#6e8fb7")
    graph.node("check", "Validate & register\n(--check-challenge / --check-place)",
               shape="box", style="rounded,filled",
               fillcolor="#eaf1fb", color="#6e8fb7")
    graph.node("valid", "Valid?", shape="diamond", style="filled",
               fillcolor="#FFF8E7", color="#C59B27", height="1.1")
    graph.node("fix", "Fix the script", shape="box",
               style="rounded,filled", fillcolor="#FDECEA", color="#C0564F")

    graph.node("pick", "Choose a path", shape="diamond", style="filled",
               fillcolor="#FFF8E7", color="#C59B27", height="1.2")

    graph.node("ec", "EC lab / dashboard\n(isolated, fresh organism)",
               shape="box", style="rounded,filled",
               fillcolor="#F0EAFB", color="#805AD5")
    graph.node("shock", "Disturb: strike / bolt /\nfly / dunk; set tempo",
               shape="box", style="rounded,filled",
               fillcolor="#F0EAFB", color="#805AD5")
    graph.node("watch", "Watch impacts, welfare &\nthe realtime ECG trace",
               shape="box", style="rounded,filled",
               fillcolor="#F0EAFB", color="#805AD5")

    graph.node("train", "Training: --train-until-benchmark\n(5 lava scenarios, etc.)",
               shape="box", style="rounded,filled",
               fillcolor="#E6F4EA", color="#2F855A")
    graph.node("memwrite", "Model memory WRITTEN\n(adaptive-model-memory.json)",
               shape="box", style="rounded,filled",
               fillcolor="#E6F4EA", color="#2F855A")
    graph.node("exam", "Frozen exam: held-out\nscenarios, 9 cases",
               shape="box", style="rounded,filled",
               fillcolor="#E6F4EA", color="#2F855A")
    graph.node("pass", "Pass?", shape="diamond", style="filled",
               fillcolor="#FFF8E7", color="#C59B27", height="1.1")

    graph.node("ecload", "EC with --ec-load-model\n(memory READ ONLY)",
               shape="box", style="rounded,filled",
               fillcolor="#FEF3C7", color="#B7791F")
    graph.node("compare", "Compare resilience:\nfresh vs trained",
               shape="box", style="rounded,filled",
               fillcolor="#FEF3C7", color="#B7791F")

    graph.node("place", "Place experiment: --place-run\n(impulses, floods, recovery)",
               shape="box", style="rounded,filled",
               fillcolor="#EAF2FB", color="#4A7FB5")

    graph.node("done", "New knowledge about adaptation",
               shape="oval", style="filled",
               fillcolor="#E2E8F0", color="#64748B")

    graph.edge("start", "script")
    graph.edge("script", "check")
    graph.edge("check", "valid")
    graph.edge("valid", "fix", label=" no ")
    graph.edge("fix", "check", constraint="false")
    graph.edge("valid", "pick", label=" yes ")
    graph.edge("pick", "ec", label=" free\n experiment ")
    graph.edge("pick", "train", label=" school\n Genesis ")
    graph.edge("pick", "place", label=" 3D world ")
    graph.edge("ec", "shock")
    graph.edge("shock", "watch")
    graph.edge("watch", "done")
    graph.edge("train", "memwrite")
    graph.edge("memwrite", "exam")
    graph.edge("exam", "pass")
    graph.edge("pass", "train", label=" not yet:\n another round ")
    graph.edge("pass", "ecload", label=" yes ")
    graph.edge("ecload", "compare")
    graph.edge("compare", "done")

    return graph


def main() -> None:
    _graphviz_on_path()
    graph = build_flow()
    source_path = OUTPUT_STEM.with_suffix(".dot")
    source_path.write_text(graph.source, encoding="utf-8")
    output_path = Path(graph.render(filename=str(OUTPUT_STEM), cleanup=True))
    print(f"Graphviz source: {source_path}")
    print(f"Rendered flowchart: {output_path}")


if __name__ == "__main__":
    main()
