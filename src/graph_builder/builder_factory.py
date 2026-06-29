"""Factory for creating graph builder instances."""

from __future__ import annotations

import logging
from typing import Any, ClassVar

from src.graph_builder.base_builder import BaseGraphBuilder
from src.graph_builder.builder import GraphBuilder

logger = logging.getLogger(__name__)


class BuilderFactory:
    """Create graph builder instances by type.

    See ``GRAPH_BUILDER_FRAMEWORK_SPEC.md`` §5.
    """

    _BUILDERS: ClassVar[dict[str, type[BaseGraphBuilder]]] = {
        "groundingdino": GraphBuilder,
        "grounding_dino": GraphBuilder,
    }

    @classmethod
    def create(cls, builder_type: str, **kwargs: Any) -> BaseGraphBuilder:
        """Instantiate a graph builder for the given type.

        Args:
            builder_type: Builder identifier (e.g. ``"groundingdino"``).
            **kwargs: Forwarded to the builder constructor.

        Returns:
            A ``BaseGraphBuilder`` instance.

        Raises:
            ValueError: If ``builder_type`` is not registered.
        """
        normalized_type = builder_type.strip().lower()
        logger.info("Creating graph builder: type=%s", normalized_type)

        builder_cls = cls._BUILDERS.get(normalized_type)
        if builder_cls is None:
            supported = sorted(cls._BUILDERS.keys())
            logger.error(
                "Unsupported builder type: %s (supported: %s)",
                normalized_type,
                supported,
            )
            raise ValueError(
                f"Unsupported builder_type {builder_type!r}. Supported: {supported}"
            )

        builder = builder_cls(**kwargs)
        logger.debug("Created builder instance: %s", builder_cls.__name__)
        return builder
