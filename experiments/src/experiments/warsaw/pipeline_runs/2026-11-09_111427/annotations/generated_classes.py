from __future__ import annotations

from dataclasses import dataclass

from semantic_digital_twin.exceptions import ComposedClassCannotAct
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Agent,
    Container,
    Tool,
    Wall,
)


@dataclass(eq=False)
class Ceiling(Wall):
    pass


@dataclass(eq=False)
class CuttingBoard(Tool):
    def tool_alignment(self, *arguments, **keywords):
        """
        Refuse to answer tool_alignment, which no run composing CuttingBoard could know.
        """
        raise ComposedClassCannotAct(class_name="CuttingBoard", method="tool_alignment")


@dataclass(eq=False)
class Jar(Container):
    pass


@dataclass(eq=False)
class Robot(Agent):
    pass
