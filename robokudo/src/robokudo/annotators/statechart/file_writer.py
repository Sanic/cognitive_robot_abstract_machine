"""
Save the acquired RGB-D frame for later file playback.
"""

from __future__ import annotations

# %% Imports

import logging
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

from typing_extensions import TYPE_CHECKING

from robokudo.annotators.file_writer import (
    FileWriterParameters,
    recorded_frame_path,
    write_sensor_frame,
)
from robokudo.statechart.nodes import AnnotatorNode

if TYPE_CHECKING:
    from robokudo.cas import CAS

# %% File recording


@dataclass(eq=False, repr=False, kw_only=True)
class FileWriter(AnnotatorNode):
    """
    Write images and camera metadata for the active run.
    """

    parameters: FileWriterParameters = field(
        default_factory=FileWriterParameters.from_defaults
    )
    """
    Destination and filename prefix.
    """

    def annotate(self, *, cas: CAS) -> bool:
        directory = Path(self.parameters.target_directory)
        if not directory.is_dir():
            logging.getLogger(__name__).error(
                "Frame output directory %s does not exist.", directory
            )
            return False
        write_sensor_frame(
            cas=cas,
            frame_path=partial(
                recorded_frame_path,
                cas=cas,
                directory=directory,
                filename_prefix=self.parameters.filename_prefix,
            ),
        )
        return True
