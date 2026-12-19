"""
Refine object hypothesis point clouds with statistical filtering.
"""

from __future__ import annotations

# %% Imports

from dataclasses import asdict, dataclass, field, replace

from krrood.patterns.called_positionally import called_positionally
from rclpy.parameter import Parameter
from semantic_digital_twin.adapters.ros.node_registry import ROSNodeRegistry
from typing_extensions import TYPE_CHECKING

from robokudo.annotators.outlier_removal_objecthypothesis import (
    ClusterOutlierRemoval,
    OutlierRemovalOnObjectHypothesisParameters,
)
from robokudo.statechart.nodes import ThreadedAnnotatorNode

if TYPE_CHECKING:
    from robokudo.annotators.outputs import AnnotatorOutputStruct
    from rclpy.node import Node

    from robokudo.cas import CAS

# %% Cluster refinement


@dataclass(eq=False, repr=False, kw_only=True)
class OutlierRemovalOnObjectHypothesisAnnotator(ThreadedAnnotatorNode):
    """
    Refine each hypothesis cloud and display the retained points.
    """

    parameters: OutlierRemovalOnObjectHypothesisParameters = field(
        default_factory=OutlierRemovalOnObjectHypothesisParameters.from_defaults
    )
    """
    Filtering settings and class exemptions.
    """

    _parameter_node: Node | None = field(default=None, init=False, repr=False)
    """
    Borrowed ROS node, if live parameter binding is available.
    """

    _declared_parameters: list[str] = field(
        default_factory=list, init=False, repr=False
    )
    """
    Parameter names declared by this annotator.
    """

    _parameter_fields: dict[str, str] = field(default_factory=dict, init=False)
    """
    ROS parameter names mapped to their configuration fields.
    """

    def set_up(self) -> None:
        """
        Bind live settings at :meth:`ThreadedAnnotatorNode.set_up`.
        """
        super().set_up()
        registry = ROSNodeRegistry()
        if not registry.has_node():
            return
        node = registry.get()
        defaults = asdict(self.parameters)
        settings = {}
        for field_name, default in defaults.items():
            parameter_name = f"{self.name}/{field_name}"
            if not node.has_parameter(parameter_name):
                if isinstance(default, list):
                    node.declare_parameter(
                        parameter_name,
                        value=default or Parameter.Type.STRING_ARRAY,
                    )
                else:
                    node.declare_parameter(parameter_name, value=default)
                self._declared_parameters.append(parameter_name)
            self._parameter_fields[parameter_name] = field_name
            parameter = node.get_parameter_or(parameter_name)
            settings[field_name] = (
                default if parameter.value is None else parameter.value
            )
        self.parameters = replace(self.parameters, **settings)
        node.add_post_set_parameters_callback(self._refresh_parameters)
        self._parameter_node = node

    @called_positionally
    def _refresh_parameters(self, parameters: list[Parameter]) -> None:
        """
        Replace the settings snapshot used by future worker invocations.
        """
        updates = {
            self._parameter_fields[parameter.name]: parameter.value
            for parameter in parameters
            if parameter.name in self._parameter_fields
        }
        if updates:
            self.parameters = replace(self.parameters, **updates)

    def cleanup(self) -> None:
        """
        Release parameter bindings at :meth:`ThreadedAnnotatorNode.cleanup`.
        """
        node = self._parameter_node
        if node is not None:
            node.remove_post_set_parameters_callback(self._refresh_parameters)
            for parameter_name in self._declared_parameters:
                node.undeclare_parameter(parameter_name)
            self._declared_parameters.clear()
            self._parameter_fields.clear()
            self._parameter_node = None
        super().cleanup()

    def annotate(
        self, *, cas: CAS, visualization_output: AnnotatorOutputStruct
    ) -> bool:
        return ClusterOutlierRemoval(parameters=self.parameters).refine(
            cas=cas, output=visualization_output
        )
