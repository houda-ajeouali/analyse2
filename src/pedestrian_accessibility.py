"""Pedestrian-network accessibility analytics for Casablanca.

Distances are shortest-path distances on the OSM walking graph (metres), not
Euclidean buffers. Service-area polygons are cartographic approximations made
by buffering reachable network edges; they are not population coverage.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import geopandas as gpd
import networkx as nx
import osmnx as ox
import pandas as pd
from shapely.geometry import LineString, Point
from shapely.ops import unary_union

METRIC_CRS = "EPSG:32629"
DEFAULT_WALKING_SPEED_KMH = 4.5
DEFAULT_THRESHOLDS_MIN = (5, 10, 15)


def load_pedestrian_graph(path: str | Path, target_crs: str = METRIC_CRS) -> nx.MultiDiGraph:
    """Load a locally cached OSMnx GraphML graph and project it to metric CRS."""
    graph_path = Path(path)
    if not graph_path.is_file():
        raise FileNotFoundError(
            f"Pedestrian graph not found: {graph_path}. "
            "Run scripts/collect_pedestrian_network.py first."
        )
    graph = ox.load_graphml(filepath=graph_path)
    if graph.number_of_nodes() == 0 or graph.number_of_edges() == 0:
        raise ValueError("The pedestrian graph is empty.")
    graph_crs = graph.graph.get("crs")
    if graph_crs is None:
        raise ValueError("The pedestrian graph has no CRS metadata.")
    if str(graph_crs) != target_crs:
        graph = ox.project_graph(graph, to_crs=target_crs)
    return graph


def _validate_graph(graph: nx.MultiDiGraph) -> None:
    if not isinstance(graph, (nx.MultiDiGraph, nx.MultiGraph)):
        raise TypeError("graph must be a NetworkX MultiGraph or MultiDiGraph.")
    if graph.number_of_nodes() == 0 or graph.number_of_edges() == 0:
        raise ValueError("graph must contain at least one node and one edge.")
    if not graph.graph.get("crs"):
        raise ValueError("graph must declare its coordinate reference system.")


def _station_identifier(row: pd.Series, index: object) -> str:
    for column in ("station_id", "id", "name", "name_fr", "nom"):
        value = row.get(column)
        if pd.notna(value) and str(value).strip():
            return str(value).strip()
    return str(index)


def _reachable_nodes(
    graph: nx.MultiDiGraph,
    source_node: int,
    cutoff_m: float,
) -> dict[int, float]:
    return nx.single_source_dijkstra_path_length(
        graph, source=source_node, cutoff=cutoff_m, weight="length"
    )


def compute_station_accessibility(
    graph: nx.MultiDiGraph,
    stations_gdf: gpd.GeoDataFrame,
    thresholds_min: Iterable[int] = DEFAULT_THRESHOLDS_MIN,
    walking_speed_kmh: float = DEFAULT_WALKING_SPEED_KMH,
) -> pd.DataFrame:
    """Compute graph-based reachable nodes/edges and snap distance per station."""
    _validate_graph(graph)
    if stations_gdf is None or stations_gdf.empty:
        raise ValueError("stations_gdf must contain at least one station.")
    if stations_gdf.crs is None:
        raise ValueError("stations_gdf must declare a CRS.")
    if walking_speed_kmh <= 0:
        raise ValueError("walking_speed_kmh must be positive.")

    thresholds = sorted({int(value) for value in thresholds_min})
    if not thresholds or thresholds[0] <= 0:
        raise ValueError("thresholds_min must contain positive minute values.")

    stations = stations_gdf.to_crs(graph.graph["crs"]).copy()
    rows: list[dict[str, object]] = []
    for index, station in stations.iterrows():
        point = station.geometry
        if point is None or point.is_empty or point.geom_type != "Point":
            continue
        node = ox.distance.nearest_nodes(graph, X=point.x, Y=point.y)
        node_data = graph.nodes[node]
        snap_distance = float(point.distance(
            Point(node_data["x"], node_data["y"])
        ))
        distances = _reachable_nodes(graph, node, max(
            (walking_speed_kmh * 1000 / 60) * thresholds[-1] - snap_distance, 0
        ))
        row: dict[str, object] = {
            "station_id": _station_identifier(station, index),
            "nearest_node": str(node),
            "snap_distance_m": round(snap_distance, 1),
        }
        for minutes in thresholds:
            budget_m = walking_speed_kmh * 1000 / 60 * minutes
            reachable = {n for n, distance in distances.items()
                         if distance + snap_distance <= budget_m}
            row[f"reachable_nodes_{minutes}min"] = len(reachable)
            row[f"reachable_edges_{minutes}min"] = sum(
                1 for u, _v, data in graph.edges(data=True)
                if u in distances
                and distances[u] + float(data.get("length", 0)) + snap_distance <= budget_m
            )
            row[f"walking_distance_{minutes}min_km"] = round(budget_m / 1000, 2)
        rows.append(row)
    return pd.DataFrame(rows)


def build_station_service_area(
    graph: nx.MultiDiGraph,
    station: gpd.GeoSeries,
    minutes: int = 10,
    walking_speed_kmh: float = DEFAULT_WALKING_SPEED_KMH,
    edge_buffer_m: float = 20.0,
    station_crs: str | None = None,
):
    """Return a conservative visual corridor around network edges reachable in time.

    The returned geometry is in the graph CRS. It is not a true pedestrian
    isochrone polygon: it buffers reachable street segments for map display.
    """
    _validate_graph(graph)
    if station.geometry is None or station.geometry.is_empty:
        raise ValueError("station must have a non-empty point geometry.")
    if minutes <= 0 or walking_speed_kmh <= 0 or edge_buffer_m <= 0:
        raise ValueError("minutes, walking speed and edge buffer must be positive.")

    # iterrows()/iloc[0] return a plain pandas Series and drop GeoDataFrame.crs.
    # Callers may pass station_crs explicitly; otherwise coordinates are assumed
    # to already use the graph CRS (the common case for a graph-aligned layer).
    source_crs = station_crs or getattr(station, "crs", None) or graph.graph["crs"]
    point = gpd.GeoSeries([station.geometry], crs=source_crs).to_crs(
        graph.graph["crs"]
    ).iloc[0]
    if point.geom_type != "Point":
        raise ValueError("station geometry must be a Point.")
    source = ox.distance.nearest_nodes(graph, X=point.x, Y=point.y)
    node_data = graph.nodes[source]
    snap_distance = point.distance(Point(node_data["x"], node_data["y"]))
    budget_m = walking_speed_kmh * 1000 / 60 * minutes - snap_distance
    if budget_m <= 0:
        return point.buffer(edge_buffer_m)

    distances = _reachable_nodes(graph, source, budget_m)
    reachable = set(distances)
    edge_buffers = []
    for u, v, data in graph.edges(data=True):
        if u not in reachable or v not in reachable:
            continue
        geometry = data.get("geometry")
        if geometry is None:
            geometry = LineString([
                (graph.nodes[u]["x"], graph.nodes[u]["y"]),
                (graph.nodes[v]["x"], graph.nodes[v]["y"]),
            ])
        edge_buffers.append(geometry.buffer(edge_buffer_m))
    if not edge_buffers:
        return point.buffer(edge_buffer_m)
    return unary_union(edge_buffers).buffer(0)


def accessibility_methodology() -> str:
    """Return the user-facing methodological disclaimer."""
    return (
        "Distances de plus court chemin sur le réseau piéton OSM, à vitesse "
        "constante de 4,5 km/h. Les surfaces affichées sont des corridors "
        "cartographiques obtenus par tamponnage des segments accessibles ; "
        "elles ne constituent ni une isochrone piétonne exacte, ni une mesure "
        "de population desservie. La qualité dépend de l'exhaustivité OSM."
    )
