"""
Access split-specific tabletop assets from the RoboCasa LightWheel collection.
"""

from __future__ import annotations

# %% Imports
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

from semantic_digital_twin.adapters.robocasa_dataset.loader import RoboCasaDatasetLoader
from semantic_digital_twin.world import World

# %% Asset library


class RoboCasaCategory(StrEnum):
    """
    Tabletop categories selected from the LightWheel assets.
    """

    CUBE = "rubix_cube"
    KETTLE = "kettle"

    @property
    def label(self) -> str:
        """
        Return the class name used in the detection benchmark.
        """
        return "puzzle cube" if self is RoboCasaCategory.CUBE else self.value


@dataclass(kw_only=True)
class RoboCasaAssets:
    """
    Subset of cached RoboCasa objects loadable as independent SDT worlds.
    """

    directory: Path
    """
    RoboCasa asset root with the usual objects subdirectory.
    """

    archive: Path
    """
    Cache for the upstream LightWheel pack or its VLAForge mirror.
    """

    def prepare(self) -> None:
        """
        Extract only the categories used by the tabletop experiment.
        """
        if all(
            (self.directory / "objects" / "lightwheel" / category).is_dir()
            for category in RoboCasaCategory
        ):
            return
        self.archive.parent.mkdir(parents=True, exist_ok=True)
        if not self.archive.is_file():
            urlretrieve(
                "https://huggingface.co/datasets/Livfour/robocasa-assets/resolve/main/lightwheel.zip?download=true",
                self.archive,
            )
        root = self.directory / "objects"
        with ZipFile(self.archive) as source:
            for member in source.namelist():
                parts = Path(member).parts
                if (
                    len(parts) >= 3
                    and parts[0] == "lightwheel"
                    and parts[1] in list(RoboCasaCategory)
                ):
                    source.extract(member, path=root)

    def load(self, *, category: RoboCasaCategory, index: int) -> World:
        """
        Import one variant with the SDT's native collision and semantic mapping.
        """
        return RoboCasaDatasetLoader(directory=self.directory).load_object(
            category=category, instance_index=index
        )
