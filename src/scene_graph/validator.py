"""Validation logic for GRAPH_SCHEMA v1.0 scene graphs."""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.scene_graph.schema import Edge, Node, Pose, SceneGraph

logger = logging.getLogger(__name__)

SCHEMA_VERSION: str = "1.0"
MAX_NODES: int = 64
DIRECTION_VOCAB_V1: frozenset[str] = frozenset(
    {"overlap", "left_of", "right_of", "front_of", "behind"}
)
FORBIDDEN_EDGE_FIELDS_V1: frozenset[str] = frozenset({"support", "overlap"})


class SchemaValidationError(ValueError):
    """Raised when a scene graph violates GRAPH_SCHEMA v1.0 constraints."""


def validate_scene_graph(
    graph: SceneGraph,
    *,
    expected_frame_id_from_path: int | None = None,
) -> None:
    """Validate a scene graph against GRAPH_SCHEMA v1.0 constraints.

    Args:
        graph: Parsed scene graph instance.
        expected_frame_id_from_path: If provided, ``graph.frame_id`` must match
            the frame id encoded in the JSON filename (``{frame_id:06d}.json``).

    Raises:
        SchemaValidationError: If any constraint is violated.
    """
    logger.debug(
        "Validating scene graph sequence=%s frame_id=%s",
        graph.sequence_id,
        graph.frame_id,
    )

    _validate_top_level(graph, expected_frame_id_from_path)
    _validate_pose(graph.pose)
    _validate_nodes(graph.nodes, graph.feature_dim)
    _validate_edges(graph.edges, num_nodes=len(graph.nodes))

    logger.debug(
        "Scene graph validation passed sequence=%s frame_id=%s",
        graph.sequence_id,
        graph.frame_id,
    )


def _validate_top_level(
    graph: SceneGraph,
    expected_frame_id_from_path: int | None,
) -> None:
    """Validate top-level SceneGraph fields."""
    if graph.schema_version != SCHEMA_VERSION:
        raise SchemaValidationError(
            f"schema_version must be {SCHEMA_VERSION!r}, got {graph.schema_version!r}"
        )

    if not graph.sequence_id:
        raise SchemaValidationError("sequence_id must be a non-empty string")

    if graph.frame_id < 0:
        raise SchemaValidationError(f"frame_id must be >= 0, got {graph.frame_id}")

    if (
        expected_frame_id_from_path is not None
        and graph.frame_id != expected_frame_id_from_path
    ):
        raise SchemaValidationError(
            "frame_id must match filename: "
            f"expected {expected_frame_id_from_path}, got {graph.frame_id}"
        )

    if graph.feature_dim <= 0:
        raise SchemaValidationError(f"feature_dim must be > 0, got {graph.feature_dim}")

    if graph.timestamp is not None:
        _validate_finite_number(graph.timestamp, name="timestamp")


def _validate_pose(pose: Any) -> None:
    """Validate Pose translation and rotation vectors."""
    if len(pose.translation) != 3:
        raise SchemaValidationError(
            f"pose.translation must have length 3, got {len(pose.translation)}"
        )
    if len(pose.rotation) != 4:
        raise SchemaValidationError(
            f"pose.rotation must have length 4, got {len(pose.rotation)}"
        )

    for index, value in enumerate(pose.translation):
        _validate_finite_number(value, name=f"pose.translation[{index}]")

    for index, value in enumerate(pose.rotation):
        _validate_finite_number(value, name=f"pose.rotation[{index}]")

    rotation_norm = math.sqrt(sum(value * value for value in pose.rotation))
    if not math.isclose(rotation_norm, 1.0, rel_tol=1e-3, abs_tol=1e-3):
        raise SchemaValidationError(
            "pose.rotation must be a unit quaternion, " f"got norm {rotation_norm}"
        )


def _validate_nodes(nodes: list[Node], feature_dim: int) -> None:
    """Validate node count, ids, label_id, score, and feature lengths."""
    if len(nodes) > MAX_NODES:
        raise SchemaValidationError(
            f"nodes.length must be <= {MAX_NODES}, got {len(nodes)}"
        )

    expected_ids = list(range(len(nodes)))
    actual_ids = [node.id for node in nodes]
    if actual_ids != expected_ids:
        raise SchemaValidationError(
            "nodes[].id must be continuous from 0: "
            f"expected {expected_ids}, got {actual_ids}"
        )

    for node in nodes:
        _validate_single_node(node, feature_dim)


def _validate_single_node(node: Node, feature_dim: int) -> None:
    """Validate a single node field constraints."""
    if node.label_id < 1:
        raise SchemaValidationError(
            f"node id={node.id}: label_id must be >= 1, got {node.label_id}"
        )

    if not node.label:
        raise SchemaValidationError(
            f"node id={node.id}: label must be a non-empty string"
        )

    if not (0.0 <= node.score <= 1.0):
        raise SchemaValidationError(
            f"node id={node.id}: score must be in [0, 1], got {node.score}"
        )

    if len(node.bbox2d) != 4:
        raise SchemaValidationError(
            f"node id={node.id}: bbox2d must have length 4, got {len(node.bbox2d)}"
        )

    if not node.mask_path:
        raise SchemaValidationError(f"node id={node.id}: mask_path must be non-empty")

    if len(node.center3d) != 3:
        raise SchemaValidationError(
            f"node id={node.id}: center3d must have length 3, got {len(node.center3d)}"
        )

    if len(node.size3d) != 3:
        raise SchemaValidationError(
            f"node id={node.id}: size3d must have length 3, got {len(node.size3d)}"
        )

    if len(node.feature) != feature_dim:
        raise SchemaValidationError(
            f"node id={node.id}: len(feature) must equal feature_dim "
            f"({feature_dim}), got {len(node.feature)}"
        )

    for index, value in enumerate(node.bbox2d):
        _validate_finite_number(value, name=f"node id={node.id}: bbox2d[{index}]")
    for index, value in enumerate(node.center3d):
        _validate_finite_number(value, name=f"node id={node.id}: center3d[{index}]")
    for index, value in enumerate(node.size3d):
        _validate_finite_number(value, name=f"node id={node.id}: size3d[{index}]")
    for index, value in enumerate(node.feature):
        _validate_finite_number(value, name=f"node id={node.id}: feature[{index}]")


def _validate_edges(edges: list[Edge], num_nodes: int) -> None:
    """Validate edge endpoints, direction enum, and forbidden v1 fields."""
    for edge in edges:
        _validate_single_edge(edge, num_nodes=num_nodes)


def _validate_single_edge(edge: Edge, num_nodes: int) -> None:
    """Validate a single edge."""
    if edge.direction not in DIRECTION_VOCAB_V1:
        raise SchemaValidationError(
            f"edge src={edge.src} dst={edge.dst}: direction must be one of "
            f"{sorted(DIRECTION_VOCAB_V1)}, got {edge.direction!r}"
        )

    if num_nodes == 0:
        raise SchemaValidationError(
            f"edge src={edge.src} dst={edge.dst}: edges require at least one node"
        )

    if not (0 <= edge.src < num_nodes):
        raise SchemaValidationError(
            f"edge src={edge.src} dst={edge.dst}: src must be in [0, {num_nodes - 1}]"
        )

    if not (0 <= edge.dst < num_nodes):
        raise SchemaValidationError(
            f"edge src={edge.src} dst={edge.dst}: dst must be in [0, {num_nodes - 1}]"
        )

    for name, component in (
        ("dx", edge.dx),
        ("dy", edge.dy),
        ("dz", edge.dz),
        ("distance", edge.distance),
    ):
        _validate_finite_number(
            component,
            name=f"edge src={edge.src} dst={edge.dst}: {name}",
        )

    if edge.distance < 0:
        raise SchemaValidationError(
            f"edge src={edge.src} dst={edge.dst}: distance must be non-negative, "
            f"got {edge.distance}"
        )


def _validate_finite_number(value: Any, *, name: str) -> None:
    """Validate a value is numeric and finite."""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise SchemaValidationError(f"{name} must be numeric, got {value!r}")
    if not math.isfinite(float(value)):
        raise SchemaValidationError(f"{name} must be finite, got {value!r}")


def validate_raw_edge_dict(edge_dict: dict[str, Any]) -> None:
    """Reject forbidden v1 edge fields present in raw JSON.

    Args:
        edge_dict: Raw edge mapping loaded from JSON.

    Raises:
        SchemaValidationError: If forbidden fields are present.
    """
    forbidden = FORBIDDEN_EDGE_FIELDS_V1.intersection(edge_dict.keys())
    if forbidden:
        raise SchemaValidationError(
            f"v1 edges must not contain fields {sorted(forbidden)}"
        )
