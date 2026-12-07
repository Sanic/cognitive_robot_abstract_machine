"""
Access dataset bytes through named storage backends and a local cache.
"""

from __future__ import annotations

# %% Imports
from dataclasses import dataclass, field
from functools import cached_property
from hashlib import file_digest
from os.path import expandvars
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile

import fsspec
from fsspec.spec import AbstractFileSystem

from cognitive_robot_abstract_machine.dataset_management.exceptions import (
    DatasetManagementError,
)
from cognitive_robot_abstract_machine.dataset_management.models import FileDigest

# %% Backend and streamed file integrity
type StorageOption = (
    str | int | float | bool | None | dict[str, StorageOption] | list[StorageOption]
)


@dataclass(kw_only=True)
class Storage:
    """
    A rooted filesystem configured apart from every dataset.
    """

    root: str
    """
    Root at this backend, including the scheme for HTTP URLs.
    """

    protocol: str = "file"
    """
    Configured fsspec backend name.
    """

    options: dict[str, StorageOption] = field(default_factory=dict)
    """
    Backend parameters possibly referencing deployment variables.
    """

    @classmethod
    def from_config(cls, *, config: dict[str, StorageOption]) -> Storage:
        """
        Expand deployment variables without persisting resolved credentials.
        """
        options = dict(config)
        protocol = str(options.pop("protocol"))
        root = str(options.pop("root", options.pop("bucket", "")))
        return cls(root=root, protocol=protocol, options=options)

    @cached_property
    def filesystem(self) -> AbstractFileSystem:
        """
        Open a named backend only for an operation that needs it.
        """
        expanded = {
            key: self._expand_option(value=value) for key, value in self.options.items()
        }
        protocol = self.protocol
        if protocol == "ftps":
            protocol = "ftp"
            expanded["tls"] = True
        return fsspec.filesystem(protocol, **expanded)

    def _expand_option(self, *, value: StorageOption) -> StorageOption:
        """
        Resolve variables in backend options including nested client settings.
        """
        if isinstance(value, str):
            return self._expand(value=value) if value else value
        if isinstance(value, dict):
            return {
                key: self._expand_option(value=option) for key, option in value.items()
            }
        if isinstance(value, list):
            return [self._expand_option(value=option) for option in value]
        return value

    @staticmethod
    def _expand(*, value: str) -> str:
        """
        Resolve deployment variables without including secrets in errors.
        """
        result = expandvars(value)
        if not result or "${" in result:
            raise DatasetManagementError(
                problem="A configured storage root or environment variable is missing."
            )
        return result

    def address(self, *, relative: str) -> str:
        """
        Resolve a portable relative name inside the configured root.
        """
        path = PurePosixPath(relative)
        if path.is_absolute() or ".." in path.parts or path.as_posix() != relative:
            raise DatasetManagementError(problem=f"Invalid storage path: {relative!r}")
        return self._expand(value=self.root).rstrip("/") + "/" + relative

    def digest(self, *, relative: str, registered_name: str) -> FileDigest:
        """
        Read a warehouse object end-to-end to verify its bytes.
        """
        address = self.address(relative=relative)
        with self.filesystem.open(address, "rb") as source:
            checksum = file_digest(source, "sha256").hexdigest()
        size = self.filesystem.size(address)
        return FileDigest(path=registered_name, sha256=checksum, size=size)

    def upload(self, *, relative: str, filename: Path) -> None:
        """
        Transfer one file without exposing a catalogue entry.
        """
        address = self.address(relative=relative)
        self.filesystem.makedirs(address.rsplit("/", 1)[0], exist_ok=True)
        self.filesystem.put_file(str(filename), address)


@dataclass(kw_only=True)
class LocalCache:
    """
    Materialize verified warehouse content for ordinary dataset consumers.
    """

    root: Path
    """
    Directory owned by the evaluator or training host.
    """

    def fetch(
        self, *, storage: Storage, prefix: str, target: Path, expected: FileDigest
    ) -> None:
        """
        Restore one file atomically and reuse a valid local copy.
        """
        if (
            target.is_file()
            and self.digest(file=target, name=expected.path) == expected
        ):
            return

        target.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=target.parent, delete=False) as temporary:
            temporary_path = Path(temporary.name)
        try:
            storage.filesystem.get_file(
                storage.address(relative=f"{prefix}/{expected.path}"),
                str(temporary_path),
            )
            if self.digest(file=temporary_path, name=expected.path) != expected:
                raise DatasetManagementError(
                    problem=f"Checksum mismatch: {expected.path}"
                )
            temporary_path.replace(target)
        finally:
            temporary_path.unlink(missing_ok=True)

    @staticmethod
    def digest(*, file: Path, name: str) -> FileDigest:
        """
        Sign a local file without buffering the payload in memory.
        """
        with file.open("rb") as source:
            checksum = file_digest(source, "sha256").hexdigest()
            size = source.tell()
        return FileDigest(path=name, sha256=checksum, size=size)
