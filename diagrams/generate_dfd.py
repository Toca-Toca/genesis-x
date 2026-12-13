"""DFD of the Genesis sandbox: who touches which data, and who never does."""
import os
from pathlib import Path

from graphviz import Digraph

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_STEM = BASE_DIR / "dfd_genesis"


def _graphviz_on_path() -> None:
    if not os.environ.get("PATH", "").lower().find("graphviz") >= 0:
        candidate = r"C:\Program Files\Graphviz\bin"
        if (Path(candidate) / "dot.exe").is_file():
            os.environ["PATH"] += os.pathsep + candidate


def build_dfd() -> Digraph:
    graph = Digraph("genesis_dfd", format="png", engine="dot")
    graph.attr(
        rankdir="LR",
        splines="polyline",
        nodesep="0.65",
        ranksep="1.6",
        pad="0.5",
        bgcolor="white",
        dpi="160",
        fontname="Arial",
        fontsize="16",
        labelloc="t",
        label=(
            "DATA FLOW DIAGRAM (DFD) - GENESIS SANDBOX SYSTEM\n"
            "Hidden targets & rewards never flow into Genesis; "
            "the EC lab reads model memory without ever writing it\n "
        ),
    )
    graph.attr("node", fontname="Arial", fontsize="10", margin="0.16,0.12")
    graph.attr(
        "edge", fontname="Arial", fontsize="9", arrowsize="0.75", color="#526579"
    )

    # 1. External entities (kolom kiri)
    with graph.subgraph(name="cluster_entities") as c:
        c.attr(style="invis")
        c.attr(rank="same")
        c.attr(
            "node", shape="box", style="filled", fillcolor="#eaf1fb", color="#6e8fb7"
        )
        c.node("user", "User")
        c.node("genesis", "Genesis\n(digital organism)")

    # 2. Processes (kolom tengah)
    with graph.subgraph(name="cluster_processes") as c:
        c.attr(style="invis")
        c.attr(rank="same")
        c.attr(
            "node",
            shape="circle",
            style="filled",
            fillcolor="#fff4d6",
            color="#c9a855",
            width="1.75",
            height="1.75",
            fixedsize="true",
        )
        c.node("p1", "P1: genesis\nCLI (__main__)")
        c.node("p2", "P2: Sandbox\n(challenge &\nplace worlds)")
        c.node("p3", "P3: EC Lab +\nDashboard")
        c.node("p4", "P4: Training &\nBenchmark")

    # 3. Data stores (kolom kanan)
    with graph.subgraph(name="cluster_stores") as c:
        c.attr(style="invis")
        c.attr(rank="same")
        c.attr(
            "node",
            shape="record",
            style="filled",
            fillcolor="#edf6ef",
            color="#729780",
            width="2.8",
            height="0.55",
        )
        c.node("d1", "{D1: registered-challenges.json|Challenge/place registry}")
        c.node("d2", "{D2: adaptive-model-memory.json|Genesis's trained models}")
        c.node("d3", "{D3: log & loop output|.jsonl transcripts}")
        c.node("d4", "{D4: world checkpoints|Challenge & place state}")

    # User flow
    graph.edge("user", "p1", dir="both",
               label=" CLI commands / EC commands /\n results & dashboard views ")
    graph.edge("p1", "d1", dir="both", label=" validate & register\n scripts ")
    graph.edge("p1", "d3", label=" write transcripts\n (--log, --ec-log) ")

    # Alur dunia
    graph.edge("p1", "p2", label=" build worlds from\n scripts/registry ")
    graph.edge("p2", "d4", dir="both",
               label=" save & load\n checkpoints (atomic) ")
    graph.edge("genesis", "p2", dir="both",
               label=" 6-feature observations /\n internal model adaptation ")
    graph.edge("p2", "p1", label=" reward & evaluator state\n (evaluation only) ",
               constraint="false")

    # Alur Lab EC
    graph.edge("p1", "p3", label=" import challenges,\n optional model load ")
    graph.edge("genesis", "p3", dir="both",
               label=" EC experiences /\n observations without reward ")
    graph.edge("p3", "d2", label=" READ ONLY\n (read-only) ",
               style="bold", color="#2F855A")

    # Alur Training
    graph.edge("p1", "p4", label=" --train-until-benchmark /\\n --benchmark ")
    graph.edge("p4", "d2", dir="both",
               label=" train & save model /\\n load frozen model ")
    graph.edge("p4", "p2", label=" run training &\n exam scenarios ")

    graph.attr(
        label=(
            "DATA FLOW DIAGRAM (DFD) - GENESIS SANDBOX SYSTEM\n"
            "Note: double arrows = two-way flow; P3 (EC Lab) deliberately "
            "has no write edge to D2 to preserve experiment isolation.\n "
        )
    )

    return graph


def main() -> None:
    _graphviz_on_path()
    graph = build_dfd()
    source_path = OUTPUT_STEM.with_suffix(".dot")
    source_path.write_text(graph.source, encoding="utf-8")
    output_path = Path(graph.render(filename=str(OUTPUT_STEM), cleanup=True))
    print(f"Graphviz source: {source_path}")
    print(f"Rendered DFD: {output_path}")


if __name__ == "__main__":
    main()
