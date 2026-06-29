"""Tests for GRAPH_SCHEMA v1.0 scene graph schema and validation."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from src.scene_graph.schema import (
    Edge,
    Node,
    Pose,
    SceneGraph,
    load_scene_graph,
    save_scene_graph,
    validate_scene_graph,
)
from src.scene_graph.validator import (
    DIRECTION_VOCAB_V1,
    MAX_NODES,
    SCHEMA_VERSION,
    SchemaValidationError,
    validate_raw_edge_dict,
)


@pytest.fixture
def feature_dim() -> int:
    """Small feature dimension for fast tests."""
    return 4


@pytest.fixture
def sample_pose() -> Pose:
    """Valid pose fixture."""
    return Pose(
        translation=(128.4, 0.0, 45.2),
        rotation=(0.998, 0.01, 0.02, 0.05),
    )


@pytest.fixture
def sample_node(feature_dim: int) -> Node:
    """Valid node fixture."""
    return Node(
        id=0,
        label_id=11,
        label="chair",
        score=0.91,
        bbox2d=(120.5, 80.0, 280.0, 420.0),
        mask_path="masks/000123/000.png",
        center3d=(1.02, 0.45, 3.21),
        size3d=(0.55, 0.82, 0.48),
        feature=tuple(0.01 * index for index in range(feature_dim)),
    )


@pytest.fixture
def sample_edge() -> Edge:
    """Valid edge fixture."""
    return Edge(
        src=0,
        dst=1,
        direction="left_of",
        dx=-1.05,
        dy=-0.12,
        dz=0.88,
        distance=1.32,
    )


@pytest.fixture
def sample_graph(feature_dim: int, sample_pose: Pose, sample_node: Node) -> SceneGraph:
    """Valid single-node graph without edges."""
    return SceneGraph(
        schema_version=SCHEMA_VERSION,
        sequence_id="00",
        frame_id=123,
        feature_dim=feature_dim,
        timestamp=None,
        pose=sample_pose,
        nodes=[sample_node],
        edges=[],
    )


@pytest.fixture
def sample_graph_two_nodes(
    feature_dim: int,
    sample_pose: Pose,
    sample_node: Node,
    sample_edge: Edge,
) -> SceneGraph:
    """Valid two-node graph with one edge."""
    node_one = Node(
        id=1,
        label_id=12,
        label="table",
        score=0.88,
        bbox2d=(300.0, 200.0, 580.0, 450.0),
        mask_path="masks/000123/001.png",
        center3d=(0.15, 0.52, 2.80),
        size3d=(1.20, 0.75, 0.90),
        feature=tuple(0.02 * index for index in range(feature_dim)),
    )
    return SceneGraph(
        schema_version=SCHEMA_VERSION,
        sequence_id="00",
        frame_id=123,
        feature_dim=feature_dim,
        timestamp=1.5,
        pose=sample_pose,
        nodes=[sample_node, node_one],
        edges=[sample_edge],
    )


class TestDataclassFields:
    """Ensure dataclasses expose all required fields."""

    def test_pose_fields(self, sample_pose: Pose) -> None:
        """Pose must contain translation and rotation."""
        assert len(sample_pose.translation) == 3
        assert len(sample_pose.rotation) == 4

    def test_node_fields(self, sample_node: Node) -> None:
        """Node must contain all GRAPH_SCHEMA node fields."""
        assert sample_node.id == 0
        assert sample_node.label_id == 11
        assert sample_node.label == "chair"
        assert sample_node.score == 0.91
        assert len(sample_node.bbox2d) == 4
        assert sample_node.mask_path
        assert len(sample_node.center3d) == 3
        assert len(sample_node.size3d) == 3
        assert len(sample_node.feature) == 4

    def test_edge_fields(self, sample_edge: Edge) -> None:
        """Edge must contain all GRAPH_SCHEMA edge fields."""
        assert sample_edge.src == 0
        assert sample_edge.dst == 1
        assert sample_edge.direction == "left_of"
        assert sample_edge.dx == -1.05
        assert sample_edge.dy == -0.12
        assert sample_edge.dz == 0.88
        assert sample_edge.distance == 1.32

    def test_scene_graph_fields(self, sample_graph_two_nodes: SceneGraph) -> None:
        """SceneGraph must contain all top-level fields."""
        graph = sample_graph_two_nodes
        assert graph.schema_version == SCHEMA_VERSION
        assert graph.sequence_id == "00"
        assert graph.frame_id == 123
        assert graph.feature_dim == 4
        assert graph.timestamp == 1.5
        assert isinstance(graph.pose, Pose)
        assert len(graph.nodes) == 2
        assert len(graph.edges) == 1


class TestJsonRoundTrip:
    """JSON serialization round-trip tests."""

    def test_to_dict_from_dict(self, sample_graph_two_nodes: SceneGraph) -> None:
        """SceneGraph survives dict round-trip."""
        restored = SceneGraph.from_dict(sample_graph_two_nodes.to_dict())
        assert restored == sample_graph_two_nodes
        validate_scene_graph(restored)

    def test_save_load_round_trip(
        self,
        sample_graph_two_nodes: SceneGraph,
        tmp_path: Path,
    ) -> None:
        """Saved JSON can be loaded back identically."""
        path = tmp_path / "000123.json"
        save_scene_graph(sample_graph_two_nodes, path)
        loaded = load_scene_graph(path)
        assert loaded == sample_graph_two_nodes

    def test_json_file_structure(
        self,
        sample_graph_two_nodes: SceneGraph,
        tmp_path: Path,
    ) -> None:
        """Written JSON contains all required top-level keys."""
        path = tmp_path / "000123.json"
        save_scene_graph(sample_graph_two_nodes, path)
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        assert set(payload.keys()) == {
            "schema_version",
            "sequence_id",
            "frame_id",
            "feature_dim",
            "timestamp",
            "pose",
            "nodes",
            "edges",
        }


class TestFeatureDimValidation:
    """feature_dim and feature length checks."""

    def test_valid_feature_dim(self, sample_graph: SceneGraph) -> None:
        """Matching feature length passes validation."""
        validate_scene_graph(sample_graph)

    def test_feature_dim_must_be_positive(self, sample_graph: SceneGraph) -> None:
        """feature_dim <= 0 is rejected."""
        graph = SceneGraph(
            schema_version=sample_graph.schema_version,
            sequence_id=sample_graph.sequence_id,
            frame_id=sample_graph.frame_id,
            feature_dim=0,
            timestamp=sample_graph.timestamp,
            pose=sample_graph.pose,
            nodes=sample_graph.nodes,
            edges=sample_graph.edges,
        )
        with pytest.raises(SchemaValidationError, match="feature_dim must be > 0"):
            validate_scene_graph(graph)

    def test_feature_length_must_match_feature_dim(
        self,
        sample_graph: SceneGraph,
        sample_node: Node,
    ) -> None:
        """Node feature length must equal graph.feature_dim."""
        bad_node = Node(
            id=sample_node.id,
            label_id=sample_node.label_id,
            label=sample_node.label,
            score=sample_node.score,
            bbox2d=sample_node.bbox2d,
            mask_path=sample_node.mask_path,
            center3d=sample_node.center3d,
            size3d=sample_node.size3d,
            feature=(0.1, 0.2),
        )
        graph = SceneGraph(
            schema_version=sample_graph.schema_version,
            sequence_id=sample_graph.sequence_id,
            frame_id=sample_graph.frame_id,
            feature_dim=sample_graph.feature_dim,
            timestamp=sample_graph.timestamp,
            pose=sample_graph.pose,
            nodes=[bad_node],
            edges=[],
        )
        with pytest.raises(
            SchemaValidationError, match="len\\(feature\\) must equal feature_dim"
        ):
            validate_scene_graph(graph)


class TestLabelIdValidation:
    """label_id constraints."""

    def test_label_id_must_be_at_least_one(self, sample_graph: SceneGraph) -> None:
        """JSON nodes must use label_id >= 1."""
        node = sample_graph.nodes[0]
        bad_node = Node(
            id=node.id,
            label_id=0,
            label=node.label,
            score=node.score,
            bbox2d=node.bbox2d,
            mask_path=node.mask_path,
            center3d=node.center3d,
            size3d=node.size3d,
            feature=node.feature,
        )
        graph = SceneGraph(
            schema_version=sample_graph.schema_version,
            sequence_id=sample_graph.sequence_id,
            frame_id=sample_graph.frame_id,
            feature_dim=sample_graph.feature_dim,
            timestamp=sample_graph.timestamp,
            pose=sample_graph.pose,
            nodes=[bad_node],
            edges=[],
        )
        with pytest.raises(SchemaValidationError, match="label_id must be >= 1"):
            validate_scene_graph(graph)

    def test_label_must_be_non_empty(self, sample_graph: SceneGraph) -> None:
        """Empty label string is rejected."""
        node = sample_graph.nodes[0]
        bad_node = Node(
            id=node.id,
            label_id=node.label_id,
            label="",
            score=node.score,
            bbox2d=node.bbox2d,
            mask_path=node.mask_path,
            center3d=node.center3d,
            size3d=node.size3d,
            feature=node.feature,
        )
        graph = SceneGraph(
            schema_version=sample_graph.schema_version,
            sequence_id=sample_graph.sequence_id,
            frame_id=sample_graph.frame_id,
            feature_dim=sample_graph.feature_dim,
            timestamp=sample_graph.timestamp,
            pose=sample_graph.pose,
            nodes=[bad_node],
            edges=[],
        )
        with pytest.raises(
            SchemaValidationError, match="label must be a non-empty string"
        ):
            validate_scene_graph(graph)


class TestEdgeValidation:
    """Edge endpoint and field checks."""

    def test_valid_edge(self, sample_graph_two_nodes: SceneGraph) -> None:
        """Valid edge passes validation."""
        validate_scene_graph(sample_graph_two_nodes)

    def test_invalid_src_reference(self, sample_graph_two_nodes: SceneGraph) -> None:
        """Edge src must reference an existing node."""
        graph = sample_graph_two_nodes
        bad_edge = Edge(
            src=5,
            dst=1,
            direction="left_of",
            dx=1.0,
            dy=0.0,
            dz=0.0,
            distance=1.0,
        )
        bad_graph = SceneGraph(
            schema_version=graph.schema_version,
            sequence_id=graph.sequence_id,
            frame_id=graph.frame_id,
            feature_dim=graph.feature_dim,
            timestamp=graph.timestamp,
            pose=graph.pose,
            nodes=graph.nodes,
            edges=[bad_edge],
        )
        with pytest.raises(SchemaValidationError, match="src must be in"):
            validate_scene_graph(bad_graph)

    def test_invalid_dst_reference(self, sample_graph_two_nodes: SceneGraph) -> None:
        """Edge dst must reference an existing node."""
        graph = sample_graph_two_nodes
        bad_edge = Edge(
            src=0,
            dst=9,
            direction="left_of",
            dx=1.0,
            dy=0.0,
            dz=0.0,
            distance=1.0,
        )
        bad_graph = SceneGraph(
            schema_version=graph.schema_version,
            sequence_id=graph.sequence_id,
            frame_id=graph.frame_id,
            feature_dim=graph.feature_dim,
            timestamp=graph.timestamp,
            pose=graph.pose,
            nodes=graph.nodes,
            edges=[bad_edge],
        )
        with pytest.raises(SchemaValidationError, match="dst must be in"):
            validate_scene_graph(bad_graph)

    def test_edge_with_empty_graph_rejected(self, sample_graph: SceneGraph) -> None:
        """Edges cannot exist when there are zero nodes."""
        bad_edge = Edge(
            src=0,
            dst=0,
            direction="overlap",
            dx=0.0,
            dy=0.0,
            dz=0.0,
            distance=0.0,
        )
        graph = SceneGraph(
            schema_version=sample_graph.schema_version,
            sequence_id=sample_graph.sequence_id,
            frame_id=sample_graph.frame_id,
            feature_dim=sample_graph.feature_dim,
            timestamp=sample_graph.timestamp,
            pose=sample_graph.pose,
            nodes=[],
            edges=[bad_edge],
        )
        with pytest.raises(
            SchemaValidationError, match="edges require at least one node"
        ):
            validate_scene_graph(graph)

    def test_negative_distance_rejected(
        self, sample_graph_two_nodes: SceneGraph
    ) -> None:
        """Edge distance must be non-negative."""
        graph = sample_graph_two_nodes
        bad_edge = Edge(
            src=0,
            dst=1,
            direction="left_of",
            dx=1.0,
            dy=0.0,
            dz=0.0,
            distance=-0.5,
        )
        bad_graph = SceneGraph(
            schema_version=graph.schema_version,
            sequence_id=graph.sequence_id,
            frame_id=graph.frame_id,
            feature_dim=graph.feature_dim,
            timestamp=graph.timestamp,
            pose=graph.pose,
            nodes=graph.nodes,
            edges=[bad_edge],
        )
        with pytest.raises(
            SchemaValidationError, match="distance must be non-negative"
        ):
            validate_scene_graph(bad_graph)

    @pytest.mark.parametrize("forbidden_field", ["support", "overlap"])
    def test_forbidden_v1_edge_fields(self, forbidden_field: str) -> None:
        """v1 edges must not contain support/overlap fields."""
        edge_dict = {
            "src": 0,
            "dst": 1,
            "direction": "left_of",
            "dx": 1.0,
            "dy": 0.0,
            "dz": 0.0,
            "distance": 1.0,
            forbidden_field: 0.5,
        }
        with pytest.raises(
            SchemaValidationError, match="v1 edges must not contain fields"
        ):
            validate_raw_edge_dict(edge_dict)


class TestDirectionEnumValidation:
    """direction enum checks."""

    @pytest.mark.parametrize("direction", sorted(DIRECTION_VOCAB_V1))
    def test_valid_directions(
        self, direction: str, sample_graph_two_nodes: SceneGraph
    ) -> None:
        """All v1 direction enum values are accepted."""
        graph = sample_graph_two_nodes
        edge = Edge(
            src=0,
            dst=1,
            direction=direction,
            dx=0.1,
            dy=0.0,
            dz=0.1,
            distance=0.2,
        )
        valid_graph = SceneGraph(
            schema_version=graph.schema_version,
            sequence_id=graph.sequence_id,
            frame_id=graph.frame_id,
            feature_dim=graph.feature_dim,
            timestamp=graph.timestamp,
            pose=graph.pose,
            nodes=graph.nodes,
            edges=[edge],
        )
        validate_scene_graph(valid_graph)

    def test_invalid_direction_rejected(
        self, sample_graph_two_nodes: SceneGraph
    ) -> None:
        """Unknown direction strings are rejected."""
        graph = sample_graph_two_nodes
        bad_edge = Edge(
            src=0,
            dst=1,
            direction="left_behind",
            dx=1.0,
            dy=0.0,
            dz=0.0,
            distance=1.0,
        )
        bad_graph = SceneGraph(
            schema_version=graph.schema_version,
            sequence_id=graph.sequence_id,
            frame_id=graph.frame_id,
            feature_dim=graph.feature_dim,
            timestamp=graph.timestamp,
            pose=graph.pose,
            nodes=graph.nodes,
            edges=[bad_edge],
        )
        with pytest.raises(SchemaValidationError, match="direction must be one of"):
            validate_scene_graph(bad_graph)


class TestInvalidJsonParsing:
    """Invalid JSON and schema parsing tests."""

    def test_unknown_top_level_field_rejected(self, sample_graph: SceneGraph) -> None:
        """Unexpected top-level fields are rejected."""
        payload = sample_graph.to_dict()
        payload["extra"] = True
        with pytest.raises(SchemaValidationError, match="unexpected fields"):
            SceneGraph.from_dict(payload)

    def test_unknown_node_field_rejected(self, sample_graph: SceneGraph) -> None:
        """Unexpected node fields are rejected."""
        payload = sample_graph.to_dict()
        payload["nodes"][0]["support"] = 0.1
        with pytest.raises(SchemaValidationError, match="unexpected fields"):
            SceneGraph.from_dict(payload)

    def test_non_continuous_node_ids_rejected(self, sample_graph: SceneGraph) -> None:
        """Node ids must be continuous from zero."""
        node = sample_graph.nodes[0]
        bad_node = Node(
            id=1,
            label_id=node.label_id,
            label=node.label,
            score=node.score,
            bbox2d=node.bbox2d,
            mask_path=node.mask_path,
            center3d=node.center3d,
            size3d=node.size3d,
            feature=node.feature,
        )
        graph = SceneGraph(
            schema_version=sample_graph.schema_version,
            sequence_id=sample_graph.sequence_id,
            frame_id=sample_graph.frame_id,
            feature_dim=sample_graph.feature_dim,
            timestamp=sample_graph.timestamp,
            pose=sample_graph.pose,
            nodes=[bad_node],
            edges=[],
        )
        with pytest.raises(
            SchemaValidationError, match="nodes\\[\\].id must be continuous"
        ):
            validate_scene_graph(graph)

    def test_too_many_nodes_rejected(
        self, sample_graph: SceneGraph, sample_node: Node
    ) -> None:
        """More than MAX_NODES nodes are rejected."""
        nodes = [
            Node(
                id=index,
                label_id=1,
                label=f"obj_{index}",
                score=0.5,
                bbox2d=sample_node.bbox2d,
                mask_path=f"masks/{index:03d}.png",
                center3d=sample_node.center3d,
                size3d=sample_node.size3d,
                feature=sample_node.feature,
            )
            for index in range(MAX_NODES + 1)
        ]
        graph = SceneGraph(
            schema_version=sample_graph.schema_version,
            sequence_id=sample_graph.sequence_id,
            frame_id=sample_graph.frame_id,
            feature_dim=sample_graph.feature_dim,
            timestamp=sample_graph.timestamp,
            pose=sample_graph.pose,
            nodes=nodes,
            edges=[],
        )
        with pytest.raises(SchemaValidationError, match=f"must be <= {MAX_NODES}"):
            validate_scene_graph(graph)

    def test_invalid_schema_version(self, sample_graph: SceneGraph) -> None:
        """schema_version must be 1.0."""
        graph = SceneGraph(
            schema_version="2.0",
            sequence_id=sample_graph.sequence_id,
            frame_id=sample_graph.frame_id,
            feature_dim=sample_graph.feature_dim,
            timestamp=sample_graph.timestamp,
            pose=sample_graph.pose,
            nodes=sample_graph.nodes,
            edges=[],
        )
        with pytest.raises(SchemaValidationError, match="schema_version must be"):
            validate_scene_graph(graph)

    def test_score_out_of_range(self, sample_graph: SceneGraph) -> None:
        """Node score must lie in [0, 1]."""
        node = sample_graph.nodes[0]
        bad_node = Node(
            id=node.id,
            label_id=node.label_id,
            label=node.label,
            score=1.5,
            bbox2d=node.bbox2d,
            mask_path=node.mask_path,
            center3d=node.center3d,
            size3d=node.size3d,
            feature=node.feature,
        )
        graph = SceneGraph(
            schema_version=sample_graph.schema_version,
            sequence_id=sample_graph.sequence_id,
            frame_id=sample_graph.frame_id,
            feature_dim=sample_graph.feature_dim,
            timestamp=sample_graph.timestamp,
            pose=sample_graph.pose,
            nodes=[bad_node],
            edges=[],
        )
        with pytest.raises(SchemaValidationError, match="score must be in \\[0, 1\\]"):
            validate_scene_graph(graph)

    def test_non_finite_feature_rejected(self, sample_graph: SceneGraph) -> None:
        """Node features must contain only finite JSON numbers."""
        node = sample_graph.nodes[0]
        bad_node = Node(
            id=node.id,
            label_id=node.label_id,
            label=node.label,
            score=node.score,
            bbox2d=node.bbox2d,
            mask_path=node.mask_path,
            center3d=node.center3d,
            size3d=node.size3d,
            feature=(math.nan,) * sample_graph.feature_dim,
        )
        graph = SceneGraph(
            schema_version=sample_graph.schema_version,
            sequence_id=sample_graph.sequence_id,
            frame_id=sample_graph.frame_id,
            feature_dim=sample_graph.feature_dim,
            timestamp=sample_graph.timestamp,
            pose=sample_graph.pose,
            nodes=[bad_node],
            edges=[],
        )
        with pytest.raises(SchemaValidationError, match="feature"):
            validate_scene_graph(graph)

    def test_pose_rotation_must_be_unit_quaternion(
        self, sample_graph: SceneGraph
    ) -> None:
        """Pose rotation must be a unit quaternion."""
        graph = SceneGraph(
            schema_version=sample_graph.schema_version,
            sequence_id=sample_graph.sequence_id,
            frame_id=sample_graph.frame_id,
            feature_dim=sample_graph.feature_dim,
            timestamp=sample_graph.timestamp,
            pose=Pose(translation=(0.0, 0.0, 0.0), rotation=(2.0, 0.0, 0.0, 0.0)),
            nodes=sample_graph.nodes,
            edges=[],
        )
        with pytest.raises(SchemaValidationError, match="unit quaternion"):
            validate_scene_graph(graph)

    def test_frame_id_filename_mismatch_on_load(
        self,
        sample_graph: SceneGraph,
        tmp_path: Path,
    ) -> None:
        """load_scene_graph enforces frame_id matches filename."""
        path = tmp_path / "000999.json"
        with path.open("w", encoding="utf-8") as handle:
            json.dump(sample_graph.to_dict(), handle)
        with pytest.raises(SchemaValidationError, match="frame_id must match filename"):
            load_scene_graph(path)

    def test_load_missing_file(self, tmp_path: Path) -> None:
        """Missing files raise FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            load_scene_graph(tmp_path / "000001.json")

    def test_invalid_json_content(self, tmp_path: Path) -> None:
        """Non-object JSON raises SchemaValidationError."""
        path = tmp_path / "000001.json"
        path.write_text("[1, 2, 3]", encoding="utf-8")
        with pytest.raises(
            SchemaValidationError, match="Top-level JSON value must be an object"
        ):
            load_scene_graph(path)
