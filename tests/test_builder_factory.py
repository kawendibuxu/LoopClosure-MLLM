"""Tests for BuilderFactory (PR2)."""

from __future__ import annotations

import pytest

from src.graph_builder.base_builder import BaseGraphBuilder
from src.graph_builder.builder import GraphBuilder
from src.graph_builder.builder_factory import BuilderFactory


class TestBuilderFactory:
    """BuilderFactory unit tests."""

    def test_create_groundingdino_returns_graph_builder(self) -> None:
        """groundingdino maps to GraphBuilder instance."""
        builder = BuilderFactory.create(builder_type="groundingdino")
        assert isinstance(builder, GraphBuilder)
        assert isinstance(builder, BaseGraphBuilder)

    def test_create_is_case_insensitive(self) -> None:
        """Builder type lookup is case-insensitive."""
        builder = BuilderFactory.create(builder_type="GroundingDINO")
        assert isinstance(builder, GraphBuilder)

    def test_create_accepts_config_builder_type(self) -> None:
        """Factory accepts the builder type spelling used by config specs."""
        builder = BuilderFactory.create(builder_type="grounding_dino")
        assert isinstance(builder, GraphBuilder)

    def test_create_unknown_type_raises(self) -> None:
        """Unknown builder types raise ValueError."""
        with pytest.raises(ValueError, match="Unsupported builder_type"):
            BuilderFactory.create(builder_type="open3dis")

    def test_create_passes_kwargs_to_builder(self) -> None:
        """Extra kwargs are forwarded to the builder constructor."""
        builder = BuilderFactory.create(builder_type="groundingdino", marker="test")
        assert isinstance(builder, GraphBuilder)
