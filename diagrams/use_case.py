"""Use case diagram of the Genesis sandbox: actors are the user and Genesis."""
import os
from pathlib import Path

from graphviz import Digraph

from icons import create_genesis_blob_png, create_stick_figure_png

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_STEM = BASE_DIR / "usecase_genesis"


def _graphviz_on_path() -> None:
    if not os.environ.get("PATH", "").lower().find("graphviz") >= 0:
        candidate = r"C:\Program Files\Graphviz\bin"
        if (Path(candidate) / "dot.exe").is_file():
            os.environ["PATH"] += os.pathsep + candidate


def build_usecase(actor_icon: Path, genesis_icon: Path) -> Digraph:
    graph = Digraph("genesis_usecase", format="png", engine="dot")
    graph.attr(
        rankdir="LR",
        splines="polyline",
        nodesep="0.45",
        ranksep="1.35",
        pad="0.45",
        bgcolor="white",
        dpi="180",
        fontname="Arial",
        fontsize="15",
        labelloc="t",
        label="USE CASE DIAGRAM - GENESIS SANDBOX SYSTEM\n ",
    )
    graph.attr("node", fontname="Arial", fontsize="10")
    graph.attr(
        "edge", fontname="Arial", fontsize="8.5", arrowsize="0.75", color="#4A5568"
    )

    # 1. Left actor: User
    with graph.subgraph(name="cluster_left_actors") as left:
        left.attr(style="invis")
        left.attr("node", shape="plaintext", fontsize="10")
        left.node(
            "user",
            f"""<
                <TABLE BORDER="0" CELLBORDER="0" CELLSPACING="2">
                  <TR><TD><IMG SRC="{actor_icon.name}"/></TD></TR>
                  <TR><TD><B>User (Experimenter)</B></TD></TR>
                </TABLE>
            >""",
        )

    # 2. System boundary
    with graph.subgraph(name="cluster_system") as sys:
        sys.attr(
            label="Genesis Sandbox System (CLI + EC Lab + Dashboard + Training)",
            labelloc="t",
            fontsize="12",
            fontname="Arial Bold",
            style="rounded,filled",
            fillcolor="#F8FAFC",
            color="#64748B",
            penwidth="1.5",
            margin="22",
        )
        sys.attr(
            "node",
            shape="oval",
            style="filled",
            fillcolor="#FFF8E7",
            color="#C59B27",
            width="2.5",
            height="0.65",
        )
        sys.node("uc1", "Write & register\nchallenge/place scripts")
        sys.node("uc2", "Train Genesis\n(--train-until-benchmark)")
        sys.node("uc3", "Evaluate benchmark\n(frozen model)")
        sys.node("uc4", "Open the EC lab\n& realtime dashboard")
        sys.node("uc5", "Inflict disturbances\n(strike/bolt/fly/dunk)")
        sys.node("uc6", "Control tempo,\npause & resume")
        sys.node("uc7", "Run place experiments\n(--place-run)")
        sys.node("uc8", "Review impacts,\nwelfare & logs")

        sys.node("uc10", "Observe the environment\n(observe, 6 features)")
        sys.node("uc11", "Adapt\n(update internal model)")
        sys.node("uc12", "Experience EC\ndisturbances")
        sys.node("uc13", "Recover\nafter trauma")
        sys.node("uc14", "Save model\nto memory (training)")
        sys.node("uc15", "Load trained model\nin the EC lab (read-only)")

    # 3. Aktor kanan: Genesis (makhluk hidup digital)
    with graph.subgraph(name="cluster_right_actors") as right:
        right.attr(style="invis")
        right.attr("node", shape="plaintext", fontsize="10")
        right.node(
            "genesis",
            f"""<
                <TABLE BORDER="0" CELLBORDER="0" CELLSPACING="2">
                  <TR><TD><IMG SRC="{genesis_icon.name}"/></TD></TR>
                  <TR><TD><B>Genesis</B></TD></TR>
                  <TR><TD><FONT POINT-SIZE="8">&lt;&lt;digital organism&gt;&gt;</FONT></TD></TR>
                </TABLE>
            >""",
        )

    # User relations
    graph.edge("user", "uc1", arrowhead="none")
    graph.edge("user", "uc2", arrowhead="none")
    graph.edge("user", "uc3", arrowhead="none")
    graph.edge("user", "uc4", arrowhead="none")
    graph.edge("user", "uc5", arrowhead="none")
    graph.edge("user", "uc6", arrowhead="none")
    graph.edge("user", "uc7", arrowhead="none")
    graph.edge("user", "uc8", arrowhead="none")

    # Relasi Genesis
    graph.edge("genesis", "uc10", arrowhead="none")
    graph.edge("genesis", "uc11", arrowhead="none")
    graph.edge("genesis", "uc12", arrowhead="none")
    graph.edge("genesis", "uc13", arrowhead="none")

    # <<include>> / <<extend>>
    graph.edge("uc5", "uc12", style="dashed", label=" <<include>> ")
    graph.edge("uc12", "uc10", style="dashed", label=" <<include>> ")
    graph.edge("uc11", "uc10", style="dashed", label=" <<include>> ")
    graph.edge("uc13", "uc12", style="dashed", label=" <<extend>> ",
               constraint="false")
    graph.edge("uc2", "uc14", style="dashed", label=" <<include>> ")
    graph.edge("uc4", "uc15", style="dashed", label=" <<include>> ")

    return graph


def main() -> None:
    _graphviz_on_path()
    actor_icon = BASE_DIR / "icon_actor.png"
    genesis_icon = BASE_DIR / "icon_genesis.png"
    create_stick_figure_png(actor_icon)
    create_genesis_blob_png(genesis_icon)

    prev_cwd = os.getcwd()
    os.chdir(BASE_DIR)
    try:
        graph = build_usecase(actor_icon, genesis_icon)
        source_path = OUTPUT_STEM.with_suffix(".dot")
        source_path.write_text(graph.source, encoding="utf-8")
        output_path = Path(graph.render(filename=str(OUTPUT_STEM), cleanup=True))
        print(f"Rendered Use Case Diagram: {output_path}")
    finally:
        os.chdir(prev_cwd)


if __name__ == "__main__":
    main()
