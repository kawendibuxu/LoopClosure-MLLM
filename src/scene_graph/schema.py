"""Scene graph dataclasses and I/O for GRAPH_SCHEMA v1.0."""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.scene_graph.validator import (
    MAX_NODES,
    SCHEMA_VERSION,
    SchemaValidationError,
)

logger = logging.getLogger(__name__)

_SCENE_GRAPH_FIELDS: frozenset[str] = frozenset(
    {
        "schema_version",
        "sequence_id",
        "frame_id",
        "feature_dim",
        "timestamp",
        "pose",
        "nodes",
        "edges",
    }
)
_NODE_FIELDS: frozenset[str] = frozenset(
    {
        "id",
        "label_id",
        "label",
        "score",
        "bbox2d",
        "mask_path",
        "center3d",
        "size3d",
        "feature",
    }
)
_EDGE_FIELDS: frozenset[str] = frozenset(
    {"src", "dst", "direction", "dx", "dy", "dz", "distance"}
)
_POSE_FIELDS: frozenset[str] = frozenset({"translation", "rotation"})


@dataclass(frozen=True)
class Pose:
    """Camera or body pose (GRAPH_SCHEMA v1.0 §2.2)."""

    translation: tuple[float, float, float]
    rotation: tuple[float, float, float, float]

    def to_dict(self) -> dict[str, Any]:
        """Serialize pose to a JSON-compatible dict."""
        return {
            "translation": list(self.translation),
            "rotation": list(self.rotation),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Pose:
        """Parse pose from a JSON dict."""
        _ensure_exact_keys(data, _POSE_FIELDS, context="pose")
        translation = _as_float_tuple(
            data["translation"], length=3, name="pose.translation"
        )
        rotation = _as_float_tuple(data["rotation"], length=4, name="pose.rotation")
        return cls(translation=translation, rotation=rotation)


@dataclass(frozen=True)
class Node:
    """Scene graph node (GRAPH_SCHEMA v1.0 §3)."""

    id: int
    label_id: int
    label: str
    score: float
    bbox2d: tuple[float, float, float, float]
    mask_path: str
    center3d: tuple[float, float, float]
    size3d: tuple[float, float, float]
    feature: tuple[float, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize node to a JSON-compatible dict."""
        return {
            "id": self.id,
            "label_id": self.label_id,
            "label": self.label,
            "score": self.score,
            "bbox2d": list(self.bbox2d),
            "mask_path": self.mask_path,
            "center3d": list(self.center3d),
            "size3d": list(self.size3d),
            "feature": list(self.feature),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Node:
        """Parse node from a JSON dict."""
        _ensure_exact_keys(data, _NODE_FIELDS, context="node")
        return cls(
            id=_as_int(data["id"], name="node.id"),
            label_id=_as_int(data["label_id"], name="node.label_id"),
            label=_as_str(data["label"], name="node.label"),
            score=_as_float(data["score"], name="node.score"),
            bbox2d=_as_float_tuple(data["bbox2d"], length=4, name="node.bbox2d"),
            mask_path=_as_str(data["mask_path"], name="node.mask_path"),
            center3d=_as_float_tuple(data["center3d"], length=3, name="node.center3d"),
            size3d=_as_float_tuple(data["size3d"], length=3, name="node.size3d"),
            feature=_as_float_tuple(data["feature"], length=None, name="node.feature"),
        )


@dataclass(frozen=True)
class Edge:
    """Scene graph edge (GRAPH_SCHEMA v1.0 §4)."""

    src: int
    dst: int
    direction: str
    dx: float
    dy: float
    dz: float
    distance: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize edge to a JSON-compatible dict."""
        return {
            "src": self.src,
            "dst": self.dst,
            "direction": self.direction,
            "dx": self.dx,
            "dy": self.dy,
            "dz": self.dz,
            "distance": self.distance,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Edge:
        """Parse edge from a JSON dict."""
        from src.scene_graph.validator import validate_raw_edge_dict

        validate_raw_edge_dict(data)
        _ensure_exact_keys(data, _EDGE_FIELDS, context="edge")
        return cls(
            src=_as_int(data["src"], name="edge.src"),
            dst=_as_int(data["dst"], name="edge.dst"),
            direction=_as_str(data["direction"], name="edge.direction"),
            dx=_as_float(data["dx"], name="edge.dx"),
            dy=_as_float(data["dy"], name="edge.dy"),
            dz=_as_float(data["dz"], name="edge.dz"),
            distance=_as_float(data["distance"], name="edge.distance"),
        )


@dataclass
class SceneGraph:
    """Top-level scene graph (GRAPH_SCHEMA v1.0 §2)."""

    schema_version: str
    sequence_id: str
    frame_id: int
    feature_dim: int
    timestamp: float | None
    pose: Pose
    nodes: list[Node] = field(default_factory=list)
    edges: list[Edge] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize scene graph to a JSON-compatible dict."""
        return {
            "schema_version": self.schema_version,
            "sequence_id": self.sequence_id,
            "frame_id": self.frame_id,
            "feature_dim": self.feature_dim,
            "timestamp": self.timestamp,
            "pose": self.pose.to_dict(),
            "nodes": [node.to_dict() for node in self.nodes],
            "edges": [edge.to_dict() for edge in self.edges],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SceneGraph:
        """Parse scene graph from a JSON dict."""
        _ensure_exact_keys(data, _SCENE_GRAPH_FIELDS, context="scene_graph")

        timestamp = data["timestamp"]
        if timestamp is not None:
            timestamp = _as_float(timestamp, name="timestamp")

        nodes_raw = data["nodes"]
        edges_raw = data["edges"]
        if not isinstance(nodes_raw, list):
            raise SchemaValidationError("nodes must be a list")
        if not isinstance(edges_raw, list):
            raise SchemaValidationError("edges must be a list")

        return cls(
            schema_version=_as_str(data["schema_version"], name="schema_version"),
            sequence_id=_as_str(data["sequence_id"], name="sequence_id"),
            frame_id=_as_int(data["frame_id"], name="frame_id"),
            feature_dim=_as_int(data["feature_dim"], name="feature_dim"),
            timestamp=timestamp,
            pose=Pose.from_dict(data["pose"]),
            nodes=[Node.from_dict(item) for item in nodes_raw],
            edges=[Edge.from_dict(item) for item in edges_raw],
        )


def load_scene_graph(path: str | Path) -> SceneGraph:
    """Load and validate a scene graph JSON file.

    Args:
        path: Path to ``{frame_id:06d}.json`` under ``cache/scene_graphs/``.

    Returns:
        Validated ``SceneGraph`` instance.

    Raises:
        FileNotFoundError: If the file does not exist.
        SchemaValidationError: If parsing or validation fails.
        json.JSONDecodeError: If the file is not valid JSON.
    """
    file_path = Path(path)
    logger.info("Loading scene graph from %s", file_path)

    if not file_path.is_file():
        raise FileNotFoundError(f"Scene graph file not found: {file_path}")

    with file_path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)

    if not isinstance(raw, dict):
        raise SchemaValidationError("Top-level JSON value must be an object")

    graph = SceneGraph.from_dict(raw)
    expected_frame_id = _parse_frame_id_from_filename(file_path)
    validate_scene_graph(graph, expected_frame_id_from_path=expected_frame_id)
    return graph


def save_scene_graph(graph: SceneGraph, path: str | Path) -> None:
    """Validate and save a scene graph to JSON.

    Args:
        graph: Scene graph instance to persist.
        path: Destination JSON path.

    Raises:
        SchemaValidationError: If validation fails before writing.
    """
    file_path = Path(path)
    logger.info(
        "Saving scene graph sequence=%s frame_id=%s to %s",
        graph.sequence_id,
        graph.frame_id,
        file_path,
    )

    expected_frame_id = _parse_frame_id_from_filename(file_path)
    validate_scene_graph(graph, expected_frame_id_from_path=expected_frame_id)

    file_path.parent.mkdir(parents=True, exist_ok=True)
    with file_path.open("w", encoding="utf-8") as handle:
        json.dump(graph.to_dict(), handle, indent=2, allow_nan=False)
        handle.write("\n")

    logger.debug("Scene graph saved to %s", file_path)


def validate_scene_graph(
    graph: SceneGraph,
    *,
    expected_frame_id_from_path: int | None = None,
) -> None:
    """Validate a scene graph against GRAPH_SCHEMA v1.0.

    Args:
        graph: Scene graph to validate.
        expected_frame_id_from_path: Optional frame id implied by filename.

    Raises:
        SchemaValidationError: If any constraint is violated.
    """
    from src.scene_graph.validator import validate_scene_graph as _validate_impl

    _validate_impl(
        graph,
        expected_frame_id_from_path=expected_frame_id_from_path,
    )


def _parse_frame_id_from_filename(path: Path) -> int | None:
    """Parse ``frame_id`` from ``{frame_id:06d}.json`` filename."""
    stem = path.stem
    if len(stem) == 6 and stem.isdigit():
        return int(stem)
    return None


def _ensure_exact_keys(
    data: dict[str, Any],
    allowed: frozenset[str],
    *,
    context: str,
) -> None:
    """Ensure a dict contains exactly the allowed keys."""
    keys = set(data.keys())
    extra = keys - allowed
    missing = allowed - keys
    if extra:
        raise SchemaValidationError(f"{context}: unexpected fields {sorted(extra)}")
    if missing:
        raise SchemaValidationError(f"{context}: missing fields {sorted(missing)}")


def _as_int(value: Any, *, name: str) -> int:
    """Coerce a JSON value to int."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise SchemaValidationError(f"{name} must be int, got {type(value).__name__}")
    return value


def _as_float(value: Any, *, name: str) -> float:
    """Coerce a JSON value to float."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SchemaValidationError(
            f"{name} must be numeric, got {type(value).__name__}"
        )
    result = float(value)
    if not math.isfinite(result):
        raise SchemaValidationError(f"{name} must be finite, got {value!r}")
    return result


def _as_str(value: Any, *, name: str) -> str:
    """Coerce a JSON value to str."""
    if not isinstance(value, str):
        raise SchemaValidationError(f"{name} must be str, got {type(value).__name__}")
    return value


def _as_float_tuple(
    value: Any,
    *,
    length: int | None,
    name: str,
) -> tuple[float, ...]:
    """Coerce a JSON list to a tuple of floats with optional fixed length."""
    if not isinstance(value, list):
        raise SchemaValidationError(
            f"{name} must be a list, got {type(value).__name__}"
        )
    if length is not None and len(value) != length:
        raise SchemaValidationError(
            f"{name} must have length {length}, got {len(value)}"
        )
    result: list[float] = []
    for index, item in enumerate(value):
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise SchemaValidationError(
                f"{name}[{index}] must be numeric, got {item!r}"
            )
        number = float(item)
        if not math.isfinite(number):
            raise SchemaValidationError(f"{name}[{index}] must be finite, got {item!r}")
        result.append(number)
    return tuple(result)
