"""Annotation writer classes for RoboKudo.

This module provides annotators for writing and publishing annotations.
"""

# %% Imports
from __future__ import annotations

import json
import logging
import os
import shutil
from dataclasses import dataclass, field
from timeit import default_timer

from py_trees.common import Status
from typing_extensions import TYPE_CHECKING
from rclpy.publisher import Publisher
from semantic_digital_twin.adapters.ros.node_registry import ROSNodeRegistry
from std_msgs.msg import String

from robokudo.annotators.core import BaseAnnotator
from robokudo.datastructures.annotator_descriptor import AnnotatorDescriptor
from robokudo.datastructures.annotator_parameters import AnnotatorParameters
from robokudo.io.cas_annotation_codecs import serialize_annotations

if TYPE_CHECKING:
    from robokudo.cas import CAS


# %% AnnotationStorageWriter parameters

logger = logging.getLogger(__name__)


@dataclass(kw_only=True)
class AnnotationStorageWriterParameters(AnnotatorParameters):
    """Parameters for configuring annotation storage."""

    basic_path: str = "annotations"
    """Base directory for storing annotations"""

    suffix: str = "json"
    """File extension for annotation files"""


# %% AnnotationStorageWriter descriptor


@dataclass(kw_only=True)
class AnnotationStorageWriterDescriptor(
    AnnotatorDescriptor[AnnotationStorageWriterParameters]
):
    """Declarative configuration of :class:`AnnotationStorageWriter`."""

    parameters: AnnotationStorageWriterParameters = field(
        default_factory=AnnotationStorageWriterParameters.from_defaults
    )
    """Effective settings initialized from application and annotator defaults."""


# %% AnnotationStorageWriter annotator


@dataclass(kw_only=True, eq=False)
class AnnotationStorageWriter(BaseAnnotator[AnnotationStorageWriterDescriptor]):
    """Annotator for writing annotations to storage in JSON format.

    This annotator writes the current CAS annotations to files in a specified
    directory, using JSON serialization.
    """

    counter: int = field(default=-1, init=False, repr=False)
    """Counter for generating sequential filenames"""

    def update(self) -> Status:
        """Write current CAS annotations to storage.

        Serializes the current annotations to JSON and writes them to a file
        in the configured directory. Files are numbered sequentially.

        :return: SUCCESS after writing annotations
        """
        start_timer = default_timer()

        self.counter = write_annotation_file(
            cas=self.get_cas(),
            annotator_name=self.name,
            parameters=self.descriptor.parameters,
            counter=self.counter,
        )

        end_timer = default_timer()
        self.feedback_message = f"Processing took {(end_timer - start_timer):.4f}s"
        return Status.SUCCESS


# %% AnnotationPublisherWriter parameters


@dataclass(kw_only=True)
class AnnotationPublisherWriterParameters(AnnotatorParameters):
    """Parameters for configuring annotation publishing."""

    topic_name: str = "/annotations"
    """Name of the ROS topic to publish on"""


# %% AnnotationPublisherWriter descriptor


@dataclass(kw_only=True)
class AnnotationPublisherWriterDescriptor(
    AnnotatorDescriptor[AnnotationPublisherWriterParameters]
):
    """Declarative configuration of :class:`AnnotationPublisherWriter`."""

    parameters: AnnotationPublisherWriterParameters = field(
        default_factory=AnnotationPublisherWriterParameters.from_defaults
    )
    """Effective settings initialized from application and annotator defaults."""


# %% AnnotationPublisherWriter annotator


@dataclass(kw_only=True, eq=False)
class AnnotationPublisherWriter(BaseAnnotator[AnnotationPublisherWriterDescriptor]):
    """Annotator for publishing annotations via ROS topics.

    This annotator publishes the current CAS annotations as JSON-encoded
    strings over a ROS topic.
    """

    publisher: Publisher | None = field(default=None, init=False, repr=False)
    """ROS publisher for annotations"""

    def setup(self, *, timeout: float) -> None:
        """Set up the ROS2 publisher for annotation messages.

        :param timeout: Maximum time to wait for setup completion
        """
        logger.debug("%s.setup()" % self.__class__.__name__)

        node = ROSNodeRegistry().get()
        self.publisher = node.create_publisher(
            String, self.descriptor.parameters.topic_name, 10
        )

    def update(self) -> Status:
        """Publish current CAS annotations.

        Serializes the current annotations to JSON and publishes them
        on the configured ROS topic.

        :return: SUCCESS after publishing annotations
        """
        start_timer = default_timer()

        if self.publisher is None:
            raise RuntimeError("Publisher is not initialized. Call setup() first.")
        self.publisher.publish(encode_annotation_message(cas=self.get_cas()))

        end_timer = default_timer()
        self.feedback_message = f"Processing took {(end_timer - start_timer):.4f}s"
        return Status.SUCCESS


# %% Annotation output encoding


def encode_annotation_message(*, cas: CAS) -> String:
    """Encode annotations using the shared RoboKudo serialization format."""
    return String(data=json.dumps(serialize_annotations(cas.annotations)))


def write_annotation_file(
    *,
    cas: CAS,
    annotator_name: str,
    parameters: AnnotationStorageWriterParameters,
    counter: int,
) -> int:
    """Save the frame's annotations and return its sequential file number."""
    data = encode_annotation_message(cas=cas).data
    directory = os.path.join(parameters.basic_path, annotator_name)
    next_file_number = counter + 1
    if next_file_number == 0 and os.path.exists(directory):
        shutil.rmtree(directory)
    os.makedirs(directory, exist_ok=True)
    file_path = os.path.join(directory, f"{next_file_number}.{parameters.suffix}")
    with open(file_path, "w") as stream:
        stream.write(data)
    return next_file_number
