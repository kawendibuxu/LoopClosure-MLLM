"""Tests for graph builder pipeline orchestration (PR2)."""

from __future__ import annotations

import pytest

from src.graph_builder.base_builder import BaseGraphBuilder
from src.graph_builder.builder import GraphBuilder


class RecordingGraphBuilder(BaseGraphBuilder):
    """Test double that records stage call order."""

    def __init__(self) -> None:
        self.call_order: list[str] = []
        self.fail_at: str | None = None

    def detect(self) -> None:
        """Record detect stage."""
        self.call_order.append("detect")
        if self.fail_at == "detect":
            raise RuntimeError("detect failed")

    def segment(self) -> None:
        """Record segment stage."""
        self.call_order.append("segment")
        if self.fail_at == "segment":
            raise RuntimeError("segment failed")

    def project_depth(self) -> None:
        """Record project_depth stage."""
        self.call_order.append("project_depth")
        if self.fail_at == "project_depth":
            raise RuntimeError("project_depth failed")

    def extract_features(self) -> None:
        """Record extract_features stage."""
        self.call_order.append("extract_features")
        if self.fail_at == "extract_features":
            raise RuntimeError("extract_features failed")

    def construct_graph(self) -> None:
        """Record construct_graph stage."""
        self.call_order.append("construct_graph")
        if self.fail_at == "construct_graph":
            raise RuntimeError("construct_graph failed")

    def save_graph(self) -> None:
        """Record save_graph stage."""
        self.call_order.append("save_graph")
        if self.fail_at == "save_graph":
            raise RuntimeError("save_graph failed")


EXPECTED_PIPELINE_ORDER: list[str] = [
    "detect",
    "segment",
    "project_depth",
    "extract_features",
    "construct_graph",
    "save_graph",
]


class TestBaseGraphBuilder:
    """BaseGraphBuilder ABC and build() tests."""

    def test_cannot_instantiate_abstract_class(self) -> None:
        """BaseGraphBuilder cannot be instantiated directly."""
        with pytest.raises(TypeError):
            BaseGraphBuilder()  # type: ignore[abstract]

    def test_build_runs_stages_in_fixed_order(self) -> None:
        """build() calls stages in the exact frozen pipeline order."""
        builder = RecordingGraphBuilder()
        builder.build()
        assert builder.call_order == EXPECTED_PIPELINE_ORDER

    def test_build_stops_on_first_stage_failure(self) -> None:
        """When a stage fails, subsequent stages must not run."""
        builder = RecordingGraphBuilder()
        builder.fail_at = "project_depth"
        with pytest.raises(RuntimeError, match="project_depth failed"):
            builder.build()
        assert builder.call_order == ["detect", "segment", "project_depth"]


class TestGraphBuilder:
    """GraphBuilder default stub behavior."""

    @pytest.mark.parametrize(
        "method_name",
        EXPECTED_PIPELINE_ORDER,
    )
    def test_stage_methods_raise_not_implemented(self, method_name: str) -> None:
        """Each stage raises NotImplementedError in PR2."""
        builder = GraphBuilder()
        stage_method = getattr(builder, method_name)
        with pytest.raises(NotImplementedError):
            stage_method()

    def test_build_fails_at_first_stage(self) -> None:
        """Full build() fails immediately at detect() in PR2."""
        builder = GraphBuilder()
        with pytest.raises(NotImplementedError, match="detect\\(\\)"):
            builder.build()
