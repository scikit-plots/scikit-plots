# scikitplot/corpus/_readers/_image.py
#
# flake8: noqa: D213
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
scikitplot.corpus._readers._image
=================================

OCR-based text extraction from raster image files.

Supported formats: PNG, JPEG/JPG, GIF, WEBP, TIFF/TIF, BMP.

Backend selection:

1. **pytesseract** (default) — wraps Google's Tesseract OCR engine.
   Installed via ``pip install pytesseract``; requires ``tesseract``
   binary on ``PATH``. Returns per-word confidence scores that are aggregated
   to a chunk-level mean confidence.
2. **easyocr** (explicit) — deep-learning OCR; slower but often more accurate
   on low-quality scans and non-Latin scripts. It is selected only with
   ``backend="easyocr"`` because first use may download model weights.
3. **custom** (explicit) — delegates extraction to ``custom_extractor``.

There is deliberately **no automatic pytesseract -> easyocr fallback**. Missing
or broken Tesseract is visible unless the caller explicitly chooses another
backend; a fallback that can download a model would change network/resource
policy rather than merely change implementation.

Multi-frame support:

GIF and TIFF files may contain multiple frames or pages. Each frame is
extracted and yielded as a separate chunk with a ``page_number`` metadata
key. Single-frame images yield exactly one chunk.

Design:

* **Lazy imports** — neither ``PIL``, ``pytesseract``, nor ``easyocr``
  is imported at module level. ``ImportError`` only fires at first
  ``get_raw_chunks()`` call, never at import time.
* **CI/Docker safety** — no network calls, no model downloads at import
  time. ``easyocr`` lazily downloads its model weights on first use;
  callers must explicitly opt in via ``backend="easyocr"``.
* **Section type** — all chunks are labelled
  :attr:`~scikitplot.corpus._schema.SectionType.TEXT`. Callers that need
  finer-grained section detection (title vs body) can post-process
  ``metadata["image_width"]`` and ``metadata["image_height"]``.

Python compatibility:

Python 3.8-3.15. ``Pillow``, ``pytesseract``, and ``easyocr`` are
all optional runtime dependencies.
"""  # noqa: D205, D400

from __future__ import annotations

import itertools
import logging
from dataclasses import dataclass, field
from typing import (  # noqa: F401
    Any,
    Callable,
    ClassVar,
    Dict,
    Generator,
    List,
    Optional,
    Tuple,
)

from .._base import DocumentReader
from .._schema import SectionType, SourceType

logger = logging.getLogger(__name__)

__all__ = ["ImageReader"]

# ---------------------------------------------------------------------------
# Recognised image extensions registered by this reader
# ---------------------------------------------------------------------------
_IMAGE_EXTENSIONS: list[str] = [
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".webp",
    ".tiff",
    ".tif",
    ".bmp",
]

# ---------------------------------------------------------------------------
# OCR backend identifiers
# ---------------------------------------------------------------------------
_BACKEND_TESSERACT = "tesseract"
_BACKEND_EASYOCR = "easyocr"
_BACKEND_CUSTOM = "custom"
_VALID_BACKENDS: tuple[str, ...] = (
    _BACKEND_TESSERACT,
    _BACKEND_EASYOCR,
    _BACKEND_CUSTOM,
)  # noqa: UP006

# Pillow's names of the formats whose frames follow each other in time. The
# frames of the others (TIFF) are pages: two equal pages are two pages.
_ANIMATED_FORMATS: frozenset[str] = frozenset({"GIF", "PNG", "WEBP"})


def _ocr_tesseract(
    image: Any,
    lang: str | None,
) -> tuple[str, float]:
    """
    Run Tesseract OCR on a PIL Image and return ``(text, mean_confidence)``.

    Parameters
    ----------
    image : PIL.Image.Image
        Image to process. Must already be converted to RGB or L mode.
    lang : str or None
        Tesseract language string (e.g. ``"eng"``, ``"deu"``, ``"eng+deu"``).
        ``None`` uses Tesseract's default (usually English).

    Returns
    -------
    text : str
        Extracted text with newlines preserved.
    mean_confidence : float
        Mean confidence score normalised to ``[0.0, 1.0]``. Returns ``0.0``
        if no words were detected. Tesseract reports ``[0, 100]`` internally;
        this function divides by 100 so both backends use the same scale.

    Raises
    ------
    ImportError
        If ``pytesseract`` is not installed.
    pytesseract.TesseractNotFoundError
        If the Tesseract program is not on ``PATH`` (an ``OSError``; the
        ``pytesseract`` package installs without it).
    """
    try:
        import pytesseract  # noqa: PLC0415
    except ImportError as exc:
        raise ImportError(
            "pytesseract is required for ImageReader with backend='tesseract'."
            " Install it with:\n"
            "  pip install pytesseract\n"
            "And install the Tesseract binary:\n"
            "  apt-get install tesseract-ocr   # Debian/Ubuntu\n"
            "  brew install tesseract           # macOS"
        ) from exc

    kwargs: dict[str, Any] = {}
    if lang is not None:
        kwargs["lang"] = lang

    try:
        # image_to_data returns per-word confidence; image_to_string is simpler
        # but loses confidence info. We call image_to_data for confidence then
        # image_to_string for clean text with layout preservation.
        text = pytesseract.image_to_string(image, **kwargs)

        # Compute mean confidence from data output
        import pandas as pd  # noqa: F401, PLC0415

        data = pytesseract.image_to_data(
            image, output_type=pytesseract.Output.DATAFRAME, **kwargs
        )
        conf_col = data["conf"]
        # Tesseract uses -1 for non-word entries; filter those out.
        valid_conf = conf_col[conf_col >= 0]
        # Tesseract reports confidence in [0, 100]; normalise to [0.0, 1.0]
        # so both backends use the same scale.  CorpusDocument.confidence
        # is validated to be in [0.0, 1.0].
        raw_mean = float(valid_conf.mean()) if len(valid_conf) > 0 else 0.0
        mean_conf = raw_mean / 100.0

    except ImportError:
        # pandas not available — skip confidence computation
        text = pytesseract.image_to_string(image, **kwargs)
        mean_conf = 0.0  # unknown confidence; 0.0 is safe default in [0.0, 1.0]
        logger.debug("ImageReader: pandas not installed; OCR confidence not computed.")

    return text, mean_conf


def _ocr_easyocr(
    image: Any,
    lang: str | None,
    easyocr_reader: Any | None,
) -> tuple[str, float, Any]:
    """
    Run easyocr OCR on a PIL Image and return ``(text, mean_confidence, reader)``.

    Parameters
    ----------
    image : PIL.Image.Image
        Image to process.
    lang : str or None
        Language code list string for easyocr, e.g. ``"en"`` or ``"en,de"``.
        Defaults to ``"en"`` if ``None``.
    easyocr_reader : easyocr.Reader or None
        Pre-constructed easyocr ``Reader`` instance (for caching). If
        ``None``, a new ``Reader`` is created for the given language.
        The created reader is returned as the third element so the caller
        can cache it and avoid reloading model weights for subsequent frames.

    Returns
    -------
    text : str
        Extracted text joined with newlines.
    mean_confidence : float
        Mean confidence score in ``[0.0, 1.0]``. Returns ``0.0`` when no
        text regions are detected. easyocr natively returns ``[0.0, 1.0]``;
        no normalisation required.
    reader : easyocr.Reader
        The ``Reader`` instance used (created or the one passed in). Callers
        MUST cache this and pass it back on subsequent calls to avoid
        reloading model weights (~100 MB per language) on every frame.

    Raises
    ------
    ImportError
        If ``easyocr`` or ``numpy`` is not installed.
    """
    try:
        import easyocr  # type: ignore[] # noqa: PLC0415
        import numpy as np  # noqa: PLC0415
    except ImportError as exc:
        raise ImportError(
            "easyocr is required for ImageReader with backend='easyocr'."
            " Install it with:\n"
            "  pip install easyocr"
        ) from exc

    # easyocr accepts a language list; default to English
    lang_list = [lang] if lang else ["en"]

    reader_obj = easyocr_reader
    if reader_obj is None:
        logger.debug(
            "ImageReader: creating easyocr.Reader for languages %s.", lang_list
        )
        reader_obj = easyocr.Reader(lang_list)

    # Convert PIL image to numpy array for easyocr
    img_array = np.array(image)
    results = reader_obj.readtext(img_array)

    if not results:
        return "", 0.0, reader_obj

    # results is list of (bounding_box, text, confidence)
    texts = [r[1] for r in results]
    confidences = [r[2] for r in results]
    text = "\n".join(texts)
    mean_conf = float(sum(confidences) / len(confidences))

    return text, mean_conf, reader_obj


class _LazyFrames:
    """
    The frames of an open image as a sized iterable, copied one at a time.

    Parameters
    ----------
    img : PIL.Image.Image
        Open image object; it must stay open while the frames are read.

    Notes
    -----
    **Developer note:** Frames are found the way the eager list found them:
    ``seek`` to the next frame until ``EOFError``; an image without ``seek``
    has one frame. Counting seeks without copying a frame.
    """

    def __init__(self, img: Any) -> None:
        self._img = img
        self._count: int | None = None

    def __len__(self) -> int:
        if self._count is None:
            count = 1
            try:
                while True:
                    self._img.seek(count)
                    count += 1
            except (EOFError, AttributeError):
                pass
            self._count = count
        return self._count

    def __iter__(self) -> Generator[Any, None, None]:
        for index in range(len(self)):
            if index or self._count != 1:
                self._img.seek(index)
            # Copy the frame so it stays valid after the next seek.
            yield self._img.copy()


def _look(frame: Any, tolerance: int) -> Any:
    """
    Return what :func:`_looks_same` compares of a frame.

    Parameters
    ----------
    frame : PIL.Image.Image
        The frame as the OCR engine gets it.
    tolerance : int
        ``0`` keeps every pixel. Above it, each 2 by 2 pixels become their
        average, so that the scattered dots of a palette do not count.

    Returns
    -------
    PIL.Image.Image
        An ``"RGBA"`` image: a decoder may give equal frames of one file in
        different modes, and text can differ in colour or transparency only.
    """
    look = frame.convert("RGBA")
    return look.reduce(2) if tolerance else look


def _looks_same(look: Any, other: Any, tolerance: int) -> bool:
    """
    Whether no channel of two looks differs by more than ``tolerance``.

    Parameters
    ----------
    look, other : PIL.Image.Image
        Results of :func:`_look`.
    tolerance : int
        Largest difference, in steps of 255.

    Returns
    -------
    bool
        ``True`` when the frames count as the same picture.
    """
    from PIL import ImageChops  # noqa: PLC0415

    return look.size == other.size and all(
        high <= tolerance for _, high in ImageChops.difference(look, other).getextrema()
    )


def _text_lines(text: str) -> list[str]:
    """Return the lines of ``text`` that are not blank, spaces made single."""
    return [" ".join(line.split()) for line in text.splitlines() if line.strip()]


def _adds_no_line(text: str, earlier: str) -> bool:
    """Whether ``earlier`` has every line of ``text``, in the same order."""
    rest = iter(_text_lines(earlier))
    return all(line in rest for line in _text_lines(text))


def _goes_on(text: str, earlier: str) -> bool:
    """
    Whether ``text`` has all of ``earlier`` and only goes on from there.

    Parameters
    ----------
    text : str
        Text of a frame; not blank.
    earlier : str
        Text of the frames before it; not blank.

    Returns
    -------
    bool
        ``True`` when every line of ``earlier`` is in ``text``, in the same
        order. The last one may be the beginning of the line in its place, as
        in text that is being typed; a number at its end must be whole there,
        because ``"Score: 1"`` and ``"Score: 12"`` are two texts.
    """
    *lines, last = _text_lines(earlier)
    rest = iter(_text_lines(text))
    if not all(line in rest for line in lines):
        return False
    begun = last + " " if last[-1].isdigit() else last
    following = list(rest)
    return last in following or (bool(following) and following[0].startswith(begun))


@dataclass
class ImageReader(DocumentReader):
    """
    OCR-based text extraction from raster image files.

    A single image gives one chunk, and a multi-page TIFF one chunk per page.
    In an animated image (GIF, WebP, PNG), OCR runs on each frame whose
    picture changed, and text that stays on screen gives one chunk; see
    ``frame_tolerance``.

    Parameters
    ----------
    input_path : pathlib.Path
        Path to the image file.
    backend : str, optional
        OCR backend to use. One of ``"tesseract"`` (default) or
        ``"easyocr"``. ``"tesseract"`` requires the Tesseract binary on
        ``PATH`` plus ``pip install pytesseract``.  ``"easyocr"``
        requires ``pip install easyocr`` and downloads model weights on
        first use.
    ocr_lang : str or None, optional
        Language hint for the OCR engine.

        - For Tesseract: standard Tesseract language string, e.g.
          ``"eng"``, ``"deu"``, ``"eng+deu"``.
        - For easyocr: ISO 639-1 language code, e.g. ``"en"``, ``"de"``.

        ``None`` uses each backend's default (usually English).
    min_confidence : float, optional
        Minimum mean OCR confidence in ``[0.0, 1.0]`` (both backends).
        Chunks with lower confidence are still yielded but logged at
        ``DEBUG`` with a warning flag. Set to ``None`` to disable
        threshold-based logging. Default: ``None``.
    max_file_bytes : int, optional
        Maximum file size in bytes. Files larger than this limit raise
        ``ValueError`` before any bytes are read. Default: 100 MB.
    max_frames : int or None, optional
        Largest number of frames read from one file. Frames past the
        limit are not decoded, and a warning says how many were left
        unread. ``None`` reads every frame. Default: 64.
    frame_tolerance : int or None, optional
        How repeated frames of an animated GIF, WebP or PNG are found.

        - ``0`` (default): a frame with exactly the same picture as the last
          one read is not read again.
        - ``1`` to ``255``: a frame that is nearly the same is not read
          again either. Nearly means that no average of 2 by 2 pixels
          differs by more than this many of 255 steps, in any colour or in
          transparency. This can save OCR runs on noisy recordings, but pale
          or very thin text can be lost: OCR can read text that is only 2
          steps darker than its background.
        - ``None``: every frame is read and gives its own chunk.

        Unless it is ``None``, a frame that was read and has no new line
        joins the chunk before it, and so does one whose text only goes on
        from there; the fuller text stays. ``frame_range`` in the metadata
        names the first and the last frame of the chunk. With ``yield_raw``
        or ``yield_raw_bytes``, only exactly equal pictures share a chunk,
        whatever the number, so no picture is lost.
    preprocess_grayscale : bool, optional
        When ``True``, convert each frame to grayscale (``"L"`` mode)
        before OCR. This often improves Tesseract accuracy on coloured
        backgrounds. Default: ``False``.
    chunker : ChunkerBase or None, optional
        Inherited from :class:`~scikitplot.corpus._base.DocumentReader`.
    filter_ : FilterBase or None, optional
        Inherited from :class:`~scikitplot.corpus._base.DocumentReader`.
    filename_override : str or None, optional
        Inherited from :class:`~scikitplot.corpus._base.DocumentReader`.
    default_language : str or None, optional
        Inherited from :class:`~scikitplot.corpus._base.DocumentReader`.

    Attributes
    ----------
    file_types : list of str
        Class variable. Registered extensions:
        ``[".png", ".jpg", ".jpeg", ".gif", ".webp", ".tiff", ".tif", ".bmp"]``.

    Raises
    ------
    ValueError
        If ``backend`` is not one of the supported values.
    ValueError
        If ``max_frames`` or ``frame_tolerance`` is out of range.
    ValueError
        If the file exceeds ``max_file_bytes``.
    ImportError
        If the required OCR library (or Pillow) is not installed.

    See Also
    --------
    scikitplot.corpus._readers.VideoReader : Video transcription reader.
    scikitplot.corpus._readers.PDFReader : PDF text extraction reader.

    Notes
    -----
    **Tesseract accuracy tips:**

    - Use ``preprocess_grayscale=True`` for images with coloured text
      backgrounds.
    - Install additional Tesseract language packs for non-English corpora:
      ``apt-get install tesseract-ocr-deu`` (German), etc.
    - Very low-resolution images (< 150 DPI) tend to produce poor results.
      Consider upscaling with Pillow before passing to the reader.

    **easyocr note:** Model weights (~100 MB per language) are downloaded
    automatically on first use. This is a side effect; in CI/Docker
    pipelines, pre-cache the weights or use Tesseract instead.

    Examples
    --------
    Default Tesseract backend:

    >>> from pathlib import Path
    >>> reader = ImageReader(input_path=Path("scan.png"), ocr_lang="eng")
    >>> docs = list(reader.get_documents())
    >>> print(docs[0].text[:100])

    Multi-page TIFF:

    >>> reader = ImageReader(input_path=Path("document.tiff"))
    >>> docs = list(reader.get_documents())
    >>> print(f"Extracted {len(docs)} pages")
    """

    file_type: ClassVar[str | None] = None
    file_types: ClassVar[list[str] | None] = _IMAGE_EXTENSIONS

    backend: str = field(default=_BACKEND_TESSERACT)
    """OCR backend. One of ``"tesseract"`` (default) or ``"easyocr"``."""

    ocr_lang: str | None = field(default=None)
    """Language hint for the OCR engine. ``None`` uses the backend default."""

    min_confidence: float | None = field(default=None)
    """Minimum OCR confidence for debug logging. ``None`` disables logging."""

    max_file_bytes: int = field(default=100 * 1024 * 1024)
    """Maximum file size in bytes. Default: 100 MB."""

    preprocess_grayscale: bool = field(default=False)
    """Convert frames to grayscale before OCR when ``True``."""

    yield_raw: bool = field(default=False)
    """Include raw pixel array in output chunks.

    When ``True``, each chunk includes ``"raw_tensor"`` (numpy ndarray,
    shape ``(H, W, C)`` uint8 RGB) and sets ``"modality"`` to
    ``"multimodal"`` (when OCR text is also present) or ``"image"``
    (when text is empty).  Requires numpy (always available with Pillow).
    Default: ``False``."""

    yield_raw_bytes: bool = field(default=False)
    """Include raw encoded file bytes in output chunks.

    When ``True``, each chunk includes ``"raw_bytes"`` containing the
    compressed image bytes (JPEG/PNG/etc.) — useful for
    ``tf.io.decode_image`` or CV2 ``imdecode``.  Default: ``False``."""

    max_frames: int | None = field(default=64)
    """Most frames read from one multi-frame image (animated GIF, WebP or
    PNG, multi-page TIFF). Frames past it are not decoded or OCRed; a warning
    names how many were left, and ``total_frames`` in each chunk still gives
    the file's count. ``None`` reads every frame. Default: ``64``."""

    frame_tolerance: int | None = field(default=0)
    """Largest difference, in steps of 255, at which a frame of an animated
    image counts as the picture that was read last, and is not read again.
    ``0`` is exactly the same picture; with a higher number pale text can be
    lost. ``None`` gives every frame its own chunk. Default: ``0``."""

    # BUG-08/09 fix: custom_extractor and custom_extractor_kwargs are
    # inherited from DocumentReader. Redeclaring them here changed the
    # dataclass __init__ field order (subclass fields come after base fields
    # in MRO but re-declaration moved them to the subclass position). Removed.

    # Internal: easyocr Reader instance (cached across frames to avoid
    # reloading ~100 MB model weights on every frame).
    _easyocr_reader: Any | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        """Validate constructor fields and set OCR backend.

        Raises
        ------
        ValueError
            If ``backend`` is not in
            ``{"tesseract", "easyocr", "custom"}``.
        TypeError
            If ``custom_extractor`` is not callable (and not ``None``).
        ValueError
            If ``max_file_bytes <= 0``, or ``max_frames`` or
            ``frame_tolerance`` is out of range.
        """
        super().__post_init__()
        if self.backend not in _VALID_BACKENDS:
            raise ValueError(
                f"ImageReader: backend must be one of {_VALID_BACKENDS};"
                f" got {self.backend!r}."
            )
        if self.custom_extractor is not None and not callable(self.custom_extractor):
            raise TypeError(
                f"ImageReader: custom_extractor must be callable or None; "
                f"got {type(self.custom_extractor).__name__!r}."
            )
        if self.max_file_bytes <= 0:
            raise ValueError(
                f"ImageReader: max_file_bytes must be > 0; got {self.max_file_bytes!r}."
            )
        if self.max_frames is not None and (
            isinstance(self.max_frames, bool)
            or not isinstance(self.max_frames, int)
            or self.max_frames < 1
        ):
            raise ValueError(
                "ImageReader: max_frames must be a positive int or None;"
                f" got {self.max_frames!r}."
            )
        if self.frame_tolerance is not None and (
            isinstance(self.frame_tolerance, bool)
            or not isinstance(self.frame_tolerance, int)
            or not 0 <= self.frame_tolerance <= 255  # noqa: PLR2004
        ):
            raise ValueError(
                "ImageReader: frame_tolerance must be an int from 0 to 255 or None;"
                f" got {self.frame_tolerance!r}."
            )

    # ------------------------------------------------------------------
    # DocumentReader contract
    # ------------------------------------------------------------------

    def _custom_extractor_source_type(self) -> SourceType:
        """Return :attr:`~scikitplot.corpus._schema.SourceType.IMAGE` for custom-extractor chunks."""
        return SourceType.IMAGE

    def get_raw_chunks(self) -> Generator[dict[str, Any], None, None]:
        """
        Run OCR on the frames of the image and yield one chunk per text.

        Every page of a TIFF gives a chunk. In an animated image, a frame
        that repeats what is on screen joins the chunk before it, as
        :attr:`frame_tolerance` says.

        When ``backend="custom"`` and :attr:`custom_extractor` is set,
        delegates entirely to the callable and normalises its output via
        :func:`~scikitplot.corpus._readers._custom.normalize_extractor_output`.
        The custom path bypasses PIL frame extraction and all OCR engines.

        Yields
        ------
        dict
            Keys:

            ``"source_type"``
                Always :attr:`~scikitplot.corpus._schema.SourceType.IMAGE`.
                Promoted to :attr:`CorpusDocument.source_type`.
            ``"text"``
                OCR-extracted text for this frame.
            ``"section_type"``
                Always :attr:`~scikitplot.corpus._schema.SectionType.TEXT`.
            ``"page_number"``
                Zero-based frame/page index within the file: the frame that
                the text was read from.
                Promoted to :attr:`CorpusDocument.page_number`.
            ``"image_width"``
                Width of the frame in pixels (goes to ``metadata``).
            ``"image_height"``
                Height of the frame in pixels (goes to ``metadata``).
            ``"confidence"``
                Mean confidence score in ``[0.0, 1.0]`` (both backends).
                Promoted to :attr:`CorpusDocument.confidence`.
            ``"ocr_engine"``
                Name of the backend that produced this chunk.
                Promoted to :attr:`CorpusDocument.ocr_engine`.
            ``"total_frames"``
                Total number of frames/pages in the image file
                (goes to ``metadata``).
            ``"frame_range"``
                ``[first, last]``: the frames of an animated image that this
                chunk covers, both included (goes to ``metadata``). The text
                can be gone for some frames between them. Absent for pages,
                for a single image and with ``frame_tolerance=None``.

        Raises
        ------
        ValueError
            If the file exceeds ``max_file_bytes``.
        ImportError
            If Pillow or the OCR library is not installed.
        """
        # ── Custom extractor path ──────────────────────────────────────
        if self.backend == _BACKEND_CUSTOM and self.custom_extractor is None:
            raise ValueError(
                "ImageReader: backend='custom' requires a "
                "'custom_extractor' callable.  Pass one via "
                "custom_extractor=my_fn, or choose a built-in backend."
            )
        if self.custom_extractor is not None:
            yield from self._iter_custom_extractor_chunks()
            return

        waiting: list[dict[str, Any]] = []
        try:
            yield from self._read_frames(waiting)
        except Exception:
            # A file can break in the middle: what was read is handed over.
            yield from waiting
            raise
        yield from waiting

    def _read_frames(  # noqa: PLR0912
        self, waiting: list[dict[str, Any]]
    ) -> Generator[dict[str, Any], None, None]:
        """
        Read the frames with OCR and yield each chunk that is finished.

        Parameters
        ----------
        waiting : list of dict
            Empty at the start. Holds the chunk of an animated image that
            the next frames may still join; what is in it at the end was not
            yielded.

        Yields
        ------
        dict
            See :meth:`get_raw_chunks`.
        """
        try:
            from PIL import Image  # noqa: PLC0415
        except ImportError as exc:
            raise ImportError(
                "Pillow is required for ImageReader."
                " Install it with:\n"
                "  pip install Pillow"
            ) from exc

        file_size = self.input_path.stat().st_size
        if file_size > self.max_file_bytes:
            raise ValueError(
                f"ImageReader: {self.file_name} is {file_size:,} bytes,"
                f" which exceeds max_file_bytes={self.max_file_bytes:,}."
            )

        logger.info(
            "ImageReader: opening %s (backend=%s).", self.file_name, self.backend
        )

        with Image.open(self.input_path) as img:
            frames = self._extract_frames(img)
            total = len(frames)
            logger.debug("ImageReader: %d frame(s) in %s.", total, self.file_name)
            limit = total if self.max_frames is None else min(total, self.max_frames)
            if limit < total:
                logger.warning(
                    "ImageReader: %s has %d frames; reading the first %d"
                    " (max_frames=%d) and leaving %d unread. Pass max_frames=None"
                    " to read them all.",
                    self.file_name,
                    total,
                    limit,
                    self.max_frames,
                    total - limit,
                )

            # Pictures are handed over: only equal ones may share a chunk.
            pictures = self.yield_raw or self.yield_raw_bytes
            tolerance = None
            if total > 1 and img.format in _ANIMATED_FORMATS:
                tolerance = (
                    0 if pictures and self.frame_tolerance else self.frame_tolerance
                )
            last_look = None  # of the last frame that was read
            has_text = False  # whether that frame had text
            runs = 0

            for page_idx, frame in enumerate(itertools.islice(frames, limit)):
                if self.preprocess_grayscale and frame.mode != "L":
                    frame = frame.convert("L")  # noqa: PLW2901
                elif frame.mode not in ("RGB", "RGBA", "L"):
                    frame = frame.convert("RGB")  # noqa: PLW2901

                width, height = frame.size

                if tolerance is not None:
                    look = _look(frame, tolerance)
                    if last_look is not None and _looks_same(
                        look, last_look, tolerance
                    ):
                        if has_text:
                            waiting[0]["frame_range"][1] = page_idx
                        continue
                    last_look = look

                text, confidence = self._run_ocr(frame)
                runs += 1
                has_text = bool(text.strip())

                if not has_text:
                    logger.debug(
                        "ImageReader: frame %d of %s yielded no text.",
                        page_idx,
                        self.file_name,
                    )
                    continue

                if self.min_confidence is not None and confidence < self.min_confidence:
                    logger.debug(
                        "ImageReader: frame %d confidence %.1f < min %.1f.",
                        page_idx,
                        confidence,
                        self.min_confidence,
                    )

                # Build raw tensor and bytes if requested
                _raw_tensor = None
                _raw_bytes = None
                if self.yield_raw or self.yield_raw_bytes:
                    try:
                        import numpy as _np  # noqa: ICN001, PLC0415

                        if self.yield_raw:
                            _pil_rgb = frame.convert("RGB")
                            _raw_tensor = _np.array(_pil_rgb)
                        if self.yield_raw_bytes:
                            import io as _io  # noqa: PLC0415

                            _buf = _io.BytesIO()
                            frame.save(_buf, format=frame.format or "PNG")
                            _raw_bytes = _buf.getvalue()
                    except Exception as _ex:  # noqa: BLE001
                        logger.debug(
                            "ImageReader: raw tensor/bytes extraction failed: %s", _ex
                        )

                # Modality: multimodal when we have both text and tensor
                _modality = "image"
                if text and _raw_tensor is not None:
                    _modality = "multimodal"
                elif not text and _raw_tensor is not None:
                    _modality = "image"
                else:
                    _modality = "text"

                _chunk: dict[str, Any] = {
                    "text": text,
                    # raw_text: verbatim OCR bytes before any NLP processing.
                    #
                    # Populated here so CorpusDocument.raw_text carries the
                    # exact Tesseract / easyocr output for user audit and
                    # three-tier comparison (raw_text → text → normalized_text).
                    #
                    # NOTE: accuracy depends on ocr_lang.  With ocr_lang=None,
                    # Tesseract uses English-only and silently garbles non-Latin
                    # glyphs (Arabic, Hebrew, Greek) into Latin lookalikes.
                    # The raw_text here accurately reflects what was returned —
                    # it is NOT the visual content of the image.  Fix at the
                    # pipeline caller by passing the correct ocr_lang string.
                    "raw_text": text,
                    "section_type": SectionType.TEXT.value,
                    # promoted → CorpusDocument.source_type
                    "source_type": SourceType.IMAGE.value,
                    # promoted → CorpusDocument.page_number
                    "page_number": page_idx,
                    "image_width": width,  # non-promoted → metadata
                    "image_height": height,  # non-promoted → metadata
                    "confidence": round(
                        confidence, 4
                    ),  # promoted → CorpusDocument.confidence
                    "ocr_engine": self.backend,  # promoted → CorpusDocument.ocr_engine
                    "total_frames": total,  # non-promoted → metadata
                    # Raw media fields (promoted)
                    "modality": _modality,
                }
                if _raw_tensor is not None:
                    _chunk["raw_tensor"] = _raw_tensor
                    _chunk["raw_shape"] = tuple(_raw_tensor.shape)
                    _chunk["raw_dtype"] = str(_raw_tensor.dtype)
                if _raw_bytes is not None:
                    _chunk["raw_bytes"] = _raw_bytes
                if tolerance is None:
                    yield _chunk
                    continue

                _chunk["frame_range"] = [page_idx, page_idx]
                if waiting:
                    earlier = waiting.pop()
                    if not pictures and _adds_no_line(text, earlier["text"]):
                        earlier["frame_range"][1] = page_idx
                        _chunk = earlier
                    elif not pictures and _goes_on(text, earlier["text"]):
                        _chunk["frame_range"][0] = earlier["frame_range"][0]
                    else:
                        yield earlier
                waiting.append(_chunk)

        logger.info(
            "ImageReader: finished %s — %d frame(s) processed, %d read by OCR.",
            self.file_name,
            limit,
            runs,
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _extract_frames(self, img: Any) -> _LazyFrames:
        """
        Return the frames of a potentially multi-frame image, read on demand.

        Parameters
        ----------
        img : PIL.Image.Image
            Open image object.

        Returns
        -------
        sized iterable of PIL.Image.Image
            ``len()`` is the number of frames/pages (one for a single-frame
            format); iterating copies one frame at a time, so the frames of
            an animation are never all held in memory (finding CX-15).
        """
        return _LazyFrames(img)

    def _run_ocr(self, frame: Any) -> tuple[str, float]:
        """
        Dispatch to the configured OCR backend.

        Parameters
        ----------
        frame : PIL.Image.Image
            Single image frame to OCR.

        Returns
        -------
        text : str
            Extracted text.
        confidence : float
            Mean OCR confidence in ``[0.0, 1.0]``.

        Notes
        -----
        For the ``easyocr`` backend, the ``easyocr.Reader`` instance is
        created on the first call and cached in ``self._easyocr_reader``
        via ``object.__setattr__`` (required because the parent dataclass
        is frozen-compatible).  Subsequent calls reuse the cached reader,
        avoiding the ~100 MB per-language model-weight reload on every frame.
        """
        if self.backend == _BACKEND_TESSERACT:
            return _ocr_tesseract(frame, self.ocr_lang)
        # easyocr path — unpack 3-tuple (text, confidence, reader)
        text, conf, reader_obj = _ocr_easyocr(
            frame, self.ocr_lang, self._easyocr_reader
        )
        # Cache the reader after first creation so subsequent frames reuse it.
        # This avoids reloading ~100 MB model weights on every frame.
        if self._easyocr_reader is None:
            self._easyocr_reader = reader_obj
        return text, conf
