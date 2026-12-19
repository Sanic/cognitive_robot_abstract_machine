"""
Persist the pipeline's CAS and world snapshot in MongoDB.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass, field

from typing_extensions import TYPE_CHECKING

from robokudo.annotators.storage import (
    StorageWriterParameters,
    store_cas_with_world_snapshot,
)
from robokudo.io.storage import Storage
from robokudo.statechart.nodes import AnnotatorNode

if TYPE_CHECKING:
    from robokudo.annotators.outputs import AnnotatorOutputStruct
    from robokudo.cas import CAS

# %% Storage writing


@dataclass(eq=False, repr=False, kw_only=True)
class StorageWriter(AnnotatorNode):
    """
    Record the current CAS and associated world state in the storage database.
    """

    parameters: StorageWriterParameters = field(
        default_factory=StorageWriterParameters.from_defaults
    )
    """
    Database and initialization settings.
    """

    _storage: Storage = field(init=False, repr=False)
    """
    Storage connection used by the compiled writer.
    """

    def set_up(self) -> None:
        """
        Prepare storage at :meth:`AnnotatorNode.set_up`.
        """
        super().set_up()
        self._storage = Storage(self.parameters.database_name)
        if self.parameters.drop_database_on_storage:
            self._storage.drop_database()

    def annotate(
        self, *, cas: CAS, visualization_output: AnnotatorOutputStruct
    ) -> bool:
        return store_cas_with_world_snapshot(
            cas=cas, world=self.context.world, storage=self._storage
        )
