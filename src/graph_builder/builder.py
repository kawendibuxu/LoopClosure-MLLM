"""Default graph builder framework implementation (stages deferred to PR3–PR7)."""

from __future__ import annotations

import logging
from typing import Any

from src.graph_builder.base_builder import BaseGraphBuilder

logger = logging.getLogger(__name__)


class GraphBuilder(BaseGraphBuilder):
    """Framework-only graph builder.

    Perception stages are not implemented in PR2. Each stage raises
    ``NotImplementedError`` until PR3–PR7 land.
    """

    def __init__(self, **kwargs: Any) -> None:
        """Initialize GraphBuilder.

        Args:
            **kwargs: Reserved for future configuration (PR3+). Unused in PR2.
        """
        if kwargs:
            logger.debug(
                "GraphBuilder received unused kwargs in PR2: %s",
                sorted(kwargs.keys()),
            )

    def detect(self) -> None:
        """Object detection stage."""
        logger.debug("GraphBuilder.detect is not implemented in PR2")
        raise NotImplementedError(
            "detect() is not implemented. Implement in PR3 (GroundingDINO Detector)."
        )

    def segment(self) -> None:
        """Instance segmentation stage."""
        logger.debug("GraphBuilder.segment is not implemented in PR2")
        raise NotImplementedError(
            "segment() is not implemented. Implement in PR4 (SAM2 Segmenter)."
        )

    def project_depth(self) -> None:
        """Depth projection stage."""
        logger.debug("GraphBuilder.project_depth is not implemented in PR2")
        raise NotImplementedError(
            "project_depth() is not implemented. Implement in PR5 (Depth Projector)."
        )

    def extract_features(self) -> None:
        """Feature extraction stage."""
        logger.debug("GraphBuilder.extract_features is not implemented in PR2")
        raise NotImplementedError(
            "extract_features() is not implemented. "
            "Implement in PR6 (DINOv2 Extractor)."
        )

    def construct_graph(self) -> None:
        """Graph construction stage."""
        logger.debug("GraphBuilder.construct_graph is not implemented in PR2")
        raise NotImplementedError(
            "construct_graph() is not implemented. "
            "Implement in PR7 (Graph Constructor)."
        )

    def save_graph(self) -> None:
        """Persist SceneGraph to JSON (+ optional masks)."""
        logger.debug("GraphBuilder.save_graph is not implemented in PR2")
        raise NotImplementedError(
            "save_graph() is not implemented. Implement in PR7 output wiring."
        )
