"""Unit tests for graph-based pedestrian accessibility."""
import geopandas as gpd
import networkx as nx
import pandas as pd
import pytest
from shapely.geometry import LineString, Point

from src.pedestrian_accessibility import (
    accessibility_methodology,
    build_station_service_area,
    compute_station_accessibility,
)


@pytest.fixture
def walking_graph():
    graph = nx.MultiDiGraph(crs="EPSG:32629")
    graph.add_node(1, x=500000.0, y=3700000.0)
    graph.add_node(2, x=500100.0, y=3700000.0)
    graph.add_node(3, x=500200.0, y=3700000.0)
    graph.add_edge(1, 2, length=100.0, geometry=LineString([
        (500000.0, 3700000.0), (500100.0, 3700000.0)
    ]))
    graph.add_edge(2, 3, length=100.0, geometry=LineString([
        (500100.0, 3700000.0), (500200.0, 3700000.0)
    ]))
    return graph


@pytest.fixture
def stations():
    return gpd.GeoDataFrame(
        {"name": ["Station test"]},
        geometry=[Point(500000.0, 3700000.0)],
        crs="EPSG:32629",
    )


def test_accessibility_counts_reachable_network(walking_graph, stations):
    result = compute_station_accessibility(
        walking_graph, stations, thresholds_min=[2], walking_speed_kmh=6.0
    )
    assert len(result) == 1
    assert result.loc[0, "station_id"] == "Station test"
    assert result.loc[0, "reachable_nodes_2min"] == 3
    assert result.loc[0, "reachable_edges_2min"] == 2


def test_service_area_is_polygonal_and_non_empty(walking_graph, stations):
    area = build_station_service_area(
        walking_graph, stations.iloc[0], minutes=1, walking_speed_kmh=6.0
    )
    assert not area.is_empty
    assert area.area > 0


def test_rejects_missing_crs(walking_graph):
    no_crs = gpd.GeoDataFrame(geometry=[Point(0, 0)])
    with pytest.raises(ValueError, match="CRS"):
        compute_station_accessibility(walking_graph, no_crs)


def test_rejects_invalid_speed(walking_graph, stations):
    with pytest.raises(ValueError, match="positive"):
        compute_station_accessibility(walking_graph, stations, walking_speed_kmh=0)


def test_methodology_discloses_approximation():
    note = accessibility_methodology().lower()
    assert "ne constitue" in note
    assert "osm" in note
