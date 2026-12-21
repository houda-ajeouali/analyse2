"""Download and cache Casablanca's OSM pedestrian network as GraphML.

Example:
    python scripts/collect_pedestrian_network.py
    python scripts/collect_pedestrian_network.py --place "Casablanca, Morocco"
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import osmnx as ox

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "data" / "geographic" / "pedestrian" / "casablanca_walk.graphml"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--place", default="Casablanca, Morocco")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--network-type", choices=("walk", "all"), default="walk")
    args = parser.parse_args()

    ox.settings.use_cache = True
    ox.settings.log_console = True
    ox.settings.requests_timeout = 180

    print(f"Extraction OSM : {args.place} (network_type={args.network_type})")
    graph = ox.graph_from_place(
        args.place,
        network_type=args.network_type,
        simplify=True,
        retain_all=False,
        truncate_by_edge=True,
    )
    if graph.number_of_nodes() == 0 or graph.number_of_edges() == 0:
        raise RuntimeError("OSM returned an empty pedestrian network.")

    graph = ox.project_graph(graph, to_crs="EPSG:32629")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    ox.save_graphml(graph, filepath=args.output)

    metadata = {
        "place": args.place,
        "network_type": args.network_type,
        "source": "OpenStreetMap contributors",
        "license": "ODbL 1.0",
        "attribution": "© OpenStreetMap contributors",
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "crs": "EPSG:32629",
        "nodes": graph.number_of_nodes(),
        "edges": graph.number_of_edges(),
        "total_edge_length_km": round(
            sum(float(data.get("length", 0)) for _, _, data in graph.edges(data=True)) / 1000,
            2,
        ),
        "graph_file": args.output.name,
        "method_note": (
            "OSM walking graph; completeness and pedestrian access restrictions "
            "depend on OpenStreetMap tagging and coverage."
        ),
    }
    metadata_path = args.output.with_suffix(".metadata.json")
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Graph sauvegardé : {args.output}")
    print(f"Nœuds : {metadata['nodes']:,} | Arêtes : {metadata['edges']:,}")
    print(f"Longueur totale des arêtes : {metadata['total_edge_length_km']:.2f} km")
    print(f"Métadonnées : {metadata_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
