"""
Store or publish annotations from the current CAS.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass, field

from semantic_digital_twin.adapters.ros.node_registry import ROSNodeRegistry
from std_msgs.msg import String
from typing_extensions import TYPE_CHECKING

from robokudo.annotators.annotation_writer import (
    AnnotationPublisherWriterParameters,
    AnnotationStorageWriterParameters,
    encode_annotation_message,
    write_annotation_file,
)
from robokudo.statechart.nodes import AnnotatorNode

if TYPE_CHECKING:
    from robokudo.annotators.outputs import AnnotatorOutputStruct
    from rclpy.node import Node
    from rclpy.publisher import Publisher

    from robokudo.cas import CAS

# %% Annotation effects


@dataclass(eq=False, repr=False, kw_only=True)
class AnnotationStorageWriter(AnnotatorNode):
    """
    Write annotation records in sequential files.
    """

    parameters: AnnotationStorageWriterParameters = field(
        default_factory=AnnotationStorageWriterParameters.from_defaults
    )
    """
    Output path and suffix.
    """

    _last_file: int = field(default=-1, init=False, repr=False)
    """
    Most recently committed file number.
    """

    def annotate(
        self, *, cas: CAS, visualization_output: AnnotatorOutputStruct
    ) -> bool:
        self._last_file = write_annotation_file(
            cas=cas,
            annotator_name=self.name,
            parameters=self.parameters,
            counter=self._last_file,
        )
        return True


@dataclass(eq=False, repr=False, kw_only=True)
class AnnotationPublisherWriter(AnnotatorNode):
    """
    Publish JSON annotations through the process-owned ROS node.
    """

    parameters: AnnotationPublisherWriterParameters = field(
        default_factory=AnnotationPublisherWriterParameters.from_defaults
    )
    """
    Topic receiving the annotation records.
    """

    _node: Node = field(init=False, repr=False)
    """
    Borrowed node that owns this publisher.
    """

    _publisher: Publisher | None = field(default=None, init=False, repr=False)
    """
    Publisher created for the compiled chart.
    """

    def set_up(self) -> None:
        """
        Open the topic at :meth:`AnnotatorNode.set_up`.
        """
        super().set_up()
        self._node = ROSNodeRegistry().get()
        self._publisher = self._node.create_publisher(
            String, self.parameters.topic_name, 10
        )

    def annotate(
        self, *, cas: CAS, visualization_output: AnnotatorOutputStruct
    ) -> bool:
        if self._publisher is None:
            return False
        self._publisher.publish(encode_annotation_message(cas=cas))
        return True

    def cleanup(self) -> None:
        """
        Release the topic at :meth:`AnnotatorNode.cleanup`.
        """
        if self._publisher is not None:
            self._node.destroy_publisher(self._publisher)
            self._publisher = None
        super().cleanup()
