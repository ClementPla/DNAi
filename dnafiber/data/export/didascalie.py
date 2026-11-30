"""Export DNAi segmentations to a Didascalie project (`.dida`).

Didascalie (https://didascalie.readthedocs.io/) is an annotation application;
its project file is an SQLite database written here with `pydidascalie`
(imported as `didascalie`).

Images are referenced, not copied into the file. The project records an image
folder (`input_folder`, absolute) and each frame's path relative to it, so the
images must stay there; if they move, Didascalie asks for the folder's new
location. The only exception is an image assembled from two files (one per
analog): a frame cannot point at two files, so the image DNAi analysed is
embedded as a PNG.

Each image becomes a sequence holding one frame, with the fibers DNAi kept
drawn as masks on two labels, one per analog.

Microscopy files (CZI, ND2, DV, OME-TIFF...) are recorded the way Didascalie
records the files it imports: a `frames` row named `<file>#s<series>/t<t>/z<z>`
and a `frame_sources` row giving the file, series, plane and channels. Unlike
Didascalie's own import, the frame has no embedded data: the application reads
the plane from the file.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path, PurePath
from typing import Any, Callable, Optional

import numpy as np

DIDASCALIE_DOCS_URL = "https://didascalie.readthedocs.io/"
DIDASCALIE_EXTENSION = ".dida"

# Read by Didascalie directly (see the application's IMAGE_EXTENSIONS).
NATIVE_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
# Read by Didascalie through its Bio-Formats bridge. `.ome.tif(f)` is checked
# separately: its pages are Z, C and T planes, not one image.
MICROSCOPY_EXTENSIONS = {
    ".czi", ".lif", ".nd2", ".lsm", ".oib", ".oif", ".ims", ".vsi", ".svs",
    ".ndpi", ".scn", ".bif", ".dv", ".r3d", ".zvi", ".dm3", ".dm4", ".stk",
}  # fmt: skip

_INSTALL = "pip install -U git+https://github.com/ClementPla/pydidascalie.git"


def _import_didascalie():
    try:
        import didascalie
    except ImportError as e:  # pragma: no cover - depends on the environment
        raise ImportError(f"Exporting to Didascalie needs pydidascalie: {_INSTALL}") from e
    if not hasattr(didascalie.DidascalieProject, "add_frame_reference"):
        raise ImportError(
            f"This version of pydidascalie ({didascalie.__version__}) cannot "
            f"reference images without opening them; update it: {_INSTALL}"
        )
    return didascalie


def is_microscopy(path: PurePath) -> bool:
    name = path.name.lower()
    if name.endswith(".ome.tif") or name.endswith(".ome.tiff"):
        return True
    return path.suffix.lower() in MICROSCOPY_EXTENSIONS


@dataclass
class FrameStorage:
    """How one queue entry is stored in the project."""

    kind: str  # "image" (referenced), "microscopy" (referenced), "embedded"
    path: Optional[Path] = None  # the referenced file, absolute
    channels: list[int] = field(default_factory=list)  # file channels used


def frame_storage(entry: dict[str, Any]) -> FrameStorage:
    """Referenced when the entry reads a single file, embedded otherwise."""
    sources = entry["sources"]
    paths = {Path(p).resolve() for p, _ in sources.values()}
    if len(paths) != 1:
        return FrameStorage(kind="embedded")
    path = paths.pop()
    channels = sorted({int(ch) for _, ch in sources.values()})
    if is_microscopy(path):
        return FrameStorage(kind="microscopy", path=path, channels=channels)
    if path.suffix.lower() in NATIVE_IMAGE_EXTENSIONS:
        return FrameStorage(kind="image", path=path, channels=channels)
    return FrameStorage(kind="embedded")


def image_folder(entries: list[dict[str, Any]]) -> Optional[Path]:
    """The folder the referenced images are stored relative to: the deepest
    folder holding all of them. None when every image is embedded."""
    parents = [
        str(s.path.parent)
        for s in map(frame_storage, entries)
        if s.kind != "embedded"
    ]
    if not parents:
        return None
    return Path(os.path.commonpath(parents))


def dida_path(folder: str | Path, name: str) -> Path:
    """`folder/name.dida`, whatever extension `name` was typed with."""
    name = name.strip()
    if name.lower().endswith(DIDASCALIE_EXTENSION):
        name = name[: -len(DIDASCALIE_EXTENSION)]
    if not name or any(c in name for c in '/\\:*?"<>|'):
        raise ValueError(f"Invalid project name: {name!r}")
    return Path(folder).expanduser() / f"{name}{DIDASCALIE_EXTENSION}"


@dataclass
class ExportItem:
    entry: dict[str, Any]
    fibers: Any  # dnafiber.postprocess.fiber.Fibers, already filtered
    height: int
    width: int
    # The RGB uint8 image DNAi analysed; only called for embedded frames.
    image: Callable[[], np.ndarray]


@dataclass
class ExportReport:
    path: Path
    image_folder: Optional[Path]
    referenced: int = 0
    microscopy: int = 0
    embedded: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def _unique(name: str, taken: set[str]) -> str:
    candidate, i = name, 2
    while candidate in taken:
        candidate = f"{name} ({i})"
        i += 1
    taken.add(candidate)
    return candidate


def export_to_didascalie(
    path: str | Path,
    items: list[ExportItem],
    *,
    label_names: tuple[str, str] = ("CldU", "IdU"),
    label_colors: tuple[str, str] = ("#FF0000", "#00FF00"),
    fiber_width: int = 3,
    project_name: Optional[str] = None,
    overwrite: bool = False,
    progress: Optional[Callable[[int, int, str], None]] = None,
) -> ExportReport:
    """Write a Didascalie project with one sequence per item.

    The fibers become masks on `label_names[0]` (first analog) and
    `label_names[1]` (second analog), each fiber drawn `fiber_width` px wide.
    """
    didascalie = _import_didascalie()
    path = Path(path)
    folder = image_folder([it.entry for it in items])
    report = ExportReport(path=path, image_folder=folder)

    config = didascalie.ProjectConfig(
        name=project_name or path.stem,
        input_folder=str(folder) if folder else None,
        images_embedded=folder is None,
        segmentation_enabled=True,
    )
    project = didascalie.DidascalieProject.create(
        path, config=config, overwrite=overwrite
    )
    try:
        with project.bulk():
            label_ids = [
                project.add_label(didascalie.Label(name=n, color=c, sort_order=i))
                for i, (n, c) in enumerate(zip(label_names, label_colors))
            ]

            sequence_names: set[str] = set()
            for i, item in enumerate(items):
                name = item.entry["display_name"]
                if progress:
                    progress(i, len(items), name)
                storage = frame_storage(item.entry)
                sequence_id = project.add_sequence(_unique(name, sequence_names))
                try:
                    frame_id = _add_frame(
                        didascalie, project, sequence_id, storage, folder, item
                    )
                except Exception as e:
                    report.errors.append(f"{name}: {e}")
                    project.delete_sequence(sequence_id)
                    continue

                if storage.kind == "embedded":
                    report.embedded.append(name)
                elif storage.kind == "microscopy":
                    report.microscopy += 1
                else:
                    report.referenced += 1

                labelmap = item.fibers.get_labelmap(
                    item.height, item.width, fiber_width
                )
                for value, label_id in enumerate(label_ids, start=1):
                    mask = labelmap == value
                    if mask.any():
                        project.add_annotation(
                            frame_id, label_id, mask.astype(np.uint8) * 255
                        )
            if progress:
                progress(len(items), len(items), "")
    except BaseException:
        project.close()
        path.unlink(missing_ok=True)
        raise
    project.close()
    return report


def _add_frame(didascalie, project, sequence_id, storage, folder, item) -> int:
    if storage.kind == "embedded":
        return project.add_frame(sequence_id, item.image(), embed=True)

    relative = storage.path.relative_to(folder).as_posix()
    source = None
    if storage.kind == "microscopy":
        # Series 0, first time point and slice: the plane DNAi reads.
        source = didascalie.FrameSource(
            source_path=relative, series=0, level=0, t=0, z=0, channels=storage.channels
        )
    return project.add_frame_reference(
        sequence_id,
        None if source else relative,
        item.width,
        item.height,
        source=source,
    )
