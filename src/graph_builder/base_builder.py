"""Abstract base class for graph builder pipeline orchestration."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod

logger = logging.getLogger(__name__)

_PIPELINE_STAGES: tuple[str, ...] = (
    "detect",
    "segment",
    "project_depth",
    "extract_features",
    "construct_graph",
    "save_graph",
)


class BaseGraphBuilder(ABC):
    """All builders orchestrate the same pipeline stages.

    See ``GRAPH_BUILDER_FRAMEWORK_SPEC.md`` §4.1–§4.2.
    """

    @abstractmethod
    def detect(self) -> None:
        """Object detection stage."""
        ...

    @abstractmethod
    def segment(self) -> None:
        """Instance segmentation stage."""
        ...

    @abstractmethod
    def project_depth(self) -> None:
        """Depth projection stage."""
        ...

    @abstractmethod
    def extract_features(self) -> None:
        """Feature extraction stage."""
        ...

    @abstractmethod
    def construct_graph(self) -> None:
        """Graph construction stage."""
        ...

    @abstractmethod
    def save_graph(self) -> None:
        """Persist SceneGraph to JSON (+ optional masks)."""
        ...

    def build(self) -> None:
        """Run full pipeline in fixed order (see GRAPH_BUILDER_FRAMEWORK_SPEC §4.2).

        Executes exactly::

            detect()
            segment()
            project_depth()
            extract_features()
            construct_graph()
            save_graph()

        No additional processing is allowed in this orchestration method.
        """
        logger.info("Starting graph builder pipeline")
        stage_methods = (
            self.detect,
            self.segment,
            self.project_depth,
            self.extract_features,
            self.construct_graph,
            self.save_graph,
        )
        for stage_name, stage_method in zip(
            _PIPELINE_STAGES, stage_methods, strict=True
        ):
            logger.debug("Running pipeline stage: %s", stage_name)
            try:
                stage_method()
            except Exception:
                logger.exception(
                    "Graph builder pipeline failed at stage: %s", stage_name
                )
                raise
        logger.info("Graph builder pipeline completed")
