---
title: "ImageReader reads every frame of a noisy screen recording, and its chunks still repeat (CX-51)"
status: open
kind: "other"
area: "scikitplot/corpus"
discovered_during: "Real-data media sample of a private mixed research archive (2026-11-23)"
release_note: "required"
towncrier_section: "scikitplot.corpus"
towncrier_type: "efficiency"
towncrier_fragment: ""
---

# ImageReader reads every frame of a noisy screen recording, and its chunks still repeat (CX-51)

## Summary

PR 1502 solved this for animations whose text stays readable: a frame with
exactly the same picture is not read again, and a frame without a new line
joins the chunk before it. A line that is typed letter by letter is a new
line at each step and still gives a chunk for each. A noisy recording gains
little. Something moves in every frame (a video behind the window, a
pointer, the scattered dots of a reduced palette), so no two pictures are
equal, and OCR misreads the same line a little differently each time, so
each frame seems to have a new line.

## Why it matters

Time: about 1.5 s a frame, 94 to 116 s for one 800x1000 GIF; a folder of
127 such GIFs would take about 4 hours. Quality: dozens of overlapping
chunks per image crowd out other sources in a search.

## Current evidence

After PR 1502, tesseract 5.3.4, CPython 3.13, every frame allowed:
`docs/source/user_guide/cleanprompt/demo.gif` (498 frames, a screen
recording; 496 chunks before).

| `frame_tolerance` | OCR runs | Chunks | Lines lost against every frame |
|---|---|---|---|
| `None` (as before) | 498 | 496 | 0 |
| `0` (default) | 498 | 460 | 0 |
| 4 | 498 | 460 | 0 |
| 8 | 496 | 459 | 2 |
| 16 | 483 | 456 | 22 |

The 460 chunks hold 73,899 words, 4,211 of them different. The private GIFs
of the first report (64 chunks each, 94 to 116 s) were not tried again.

## Root cause / current understanding

Verified: OCR has no memory. Each frame is read alone, so what is noise in
one frame and what is text can only be told by comparing the results of
several frames, line by line and with the place of each line.

## Expected behavior

A noisy recording costs fewer OCR runs, or at least gives each line once,
and no line that OCR read reliably is lost.

## Affected paths and ownership

`scikitplot/corpus/_readers/_image.py` (`_read_frames`). Owner:
`maintenances/corpus`.

## Constraints and non-goals

- The default loses no text: OCR reads text that is only 2 of 255 steps
  darker than its background, and text that differs from it in colour only.
- `frame_tolerance=None` stays the result of one chunk per frame.
- Deterministic; `max_frames` stays the hard ceiling.
- Video frames and subtitles are out of scope.

## Tried and dropped

Merging chunks that share many words (Jaccard 0.3 to 0.8, or the share of
the smaller text), keeping every line that is new. On `demo.gif` it built
single chunks of about 5,000 to 20,000 words, mostly the same lines misread
again and again. Keeping only the fullest frame of a group lost up to 387
of the 1,314 words that three or more frames show.

## Proposed direction

Two ideas, neither tried: read only the part of the picture that changed;
or compare lines by their place on the screen (`image_to_data` gives it)
and keep, of the readings of one place, the one with the highest confidence.

## Verification / acceptance criteria

On `demo.gif`: fewer OCR runs or clearly fewer words than in the table, and
every line that several frames show is still there.

## Documentation impact

`ImageReader` docstring.

## Release-note promotion

Required: `scikitplot.corpus` / `efficiency`.
