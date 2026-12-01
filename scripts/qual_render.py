#!/usr/bin/env python3
"""QUAL-1, step 3 of 3, as amended by AM-27a (AM-27 items 3 to 6; Items 4 to 6 of the panel's final-defense
revisions): Figures 4.9 to 4.13, drawn again from the arrays that the predict steps of the run of DL-267 saved. No
model is loaded and nothing is predicted, selected or scored here.

Gate (AM-27 item 4; AM-27a item 3): on TEST the step draws nothing unless every predict record exists, names the
same select/S.json, checked every tile it must (teacher 9; E1, E3 and E6 9 clean + 3 x 3 corrupted) and passed each
one; every array is re-hashed against the record that wrote it; and every one of those 63 tiles is checked again
before anything is drawn: the evaluator's own per-image disease-only mIoU (src.eval.metrics.per_image_miou, the call
that evaluate_model makes) of the saved prediction against the saved mask must equal the official value of record
within 1e-6.

Figures (AM-27a item 2; the panel's Items 4 to 6; the final-defense manuscript's numbering):
  fig4_9.png          the 50th-percentile image (position 2), one row of six panels: (a) the input photograph as read;
                      (b) the 512 x 512 canvas; (c) E6's predicted mask; (d) that mask over the image; (e) the
                      ground-truth mask; (f) E6's agreement map, with E6's per-image disease-only mIoU of record under it
  fig4_10{a,b,c}.png  k = 9, S[0..2], S[3..5], S[6..8]: input, Teacher, E1, E3, E6, ground truth, the masks over the
                      image; under each prediction its per-image disease-only mIoU of record
  fig4_11{a,b,c}.png  k = 9, the same parts: input and the error maps of the four models in four colours
  fig4_12{a,b,c}.png  k = 3, S[0], S[1], S[2]: clean, motion blur, Gaussian noise and fog (severity 2) rows; input,
                      E1, E3, E6 and ground-truth columns
  fig4_13.png         k = 3: input and the class-confusion overlays of the four models, each with the class pairs it
                      confuses (QUAL-A-1 Q5; "and further pairs" without a number: QUAL-AUD-1 F-05; names wrapped at a
                      space, never cut: F-07)
Display (the panel's Item 6; AM-27a item 2): every class keeps one fixed colour, Item 6's palette() by class index
(the function that Item 6 gives the demo, pinned by WARM_SHA256), hues from magenta through red and orange to
yellow; over a
photograph the photograph is drawn in grey (UNDER_LO..UNDER_HI), the background class is not painted, every other
label is painted at ALPHA (60%) with an OUTLINE_PX (2-pixel) outline in its own colour, and the padding (255) is
painted PAD, opaque, whatever was predicted there; mask panels (Figure 4.9 (c) and (e)) are solid, background black.
Error maps and confusion overlays use Item 6's four colours: yellow correct, red missed, orange wrong disease,
magenta false alarm (QUAL-A-1 Q4's class-level rule, its false negatives split into missed and wrong disease).
Class maps and category maps are scaled with nearest and photographs with the box filter, both to the panel's size,
before the blend; the only numbers a figure prints are per-image values of record (AM-27 item 4; QUAL-A-1 Q8).
PNG, 300 dpi, 6.5 in wide (1,950 px), Arial or Liberation Sans in black, no title inside, column headers inside.
A re-render from the saved arrays goes into a new folder (AM-27 item 5; QUAL-A-1 Q10: --rerender, from a commit that
differs from the predict commit in scripts/qual_render.py alone).

Writes <run>/<out>/ (the figures, PNG files only) and <run>/manifest_<out>.json, outside the figures folder
(QUAL-AUD-1 N-06; AM-27 item 6: the identities of S, the sha256 of every input and output, per position the sha256 of
the image, mask and cached copy read, all thirteen records' files_sha256, each tile's check and its recheck, the
largest gaps, the versions). Prints counts, hashes and PASS, NOTE or STOP lines only.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.qual_select import (CELLS, CLEAN, CONDITIONS, K_ALL, K_CELLS, MODEL_ORDER, MODELS,  # noqa: E402
                                 P50_POSITION, RECORD_FORMAT, TIE_READING, QualStop, canonical_bytes,
                                 expected_commit, k_of, no_test, read_s, repo_state, run_dir, run_step, say,
                                 sha256_bytes, sha256_file, strict_json, write_new)

DPI = 300
WIDTH = 1950                       # 6.5 in at 300 dpi
MARGIN = 6
GAP = 10
HEADER_PT, TEXT_PT = 8, 7
FONT_FAMILIES = ("Arial", "Liberation Sans")
ROW_LABELS = {CLEAN: "Clean", "motion_blur_s2": "Motion blur", "gaussian_noise_s2": "Gaussian noise",
              "fog_s2": "Fog"}
NUM_CLASSES = 116                  # 0 background, 1..115 diseases (the evaluator's class map)
IGNORE = 255                       # the evaluator's ignore_index: the canvas padding of the ground truth
BACKGROUND = (0, 0, 0)             # class 0 in a mask panel; never painted over a photograph (Item 6)
PAD = (215, 215, 215)              # the padding, opaque: lighter than every pixel of the grey photograph
FIG_BG = (255, 255, 255)
BORDER = (160, 160, 160)
ALPHA = 0.60                       # Item 6: 60% opacity
OUTLINE_PX = 2                     # Item 6: a 2-pixel outline in the region's own colour
# The photograph under a coloured layer: its luminance mapped into [UNDER_LO, UNDER_HI], so that the warm colours
# stand out on it (Item 6: "so the warm colours stand out") and the padding stays lighter than any of it.
UNDER_LO, UNDER_HI = 40, 175
GREY_KEY = ((108, 108, 108), "Image in grey: background (not painted)")
PAD_KEY = (PAD, "Padding (ignored)")
BACKGROUND_KEY = (BACKGROUND, "Background")
# Item 6's error-map colours. Error maps (ruling QUAL-A-1 Q4) stay class-level, so that a map agrees with the metric
# of record: on a ground-truth disease pixel "correct" when the prediction is its own class, "wrong" when it is another
# disease class, "missed" when it is background; "fp" (false alarm) is a background pixel predicted as a disease class;
# the padding is PAD whatever was predicted; a background pixel predicted as background has no colour.
CATEGORY = {"tp": (0xFF, 0xD7, 0x00), "missed": (0xE0, 0x00, 0x00), "wrong": (0xFF, 0x8C, 0x00),
            "fp": (0xFF, 0x00, 0xFF)}
CATEGORY_CODE = {"tp": 1, "missed": 2, "wrong": 3, "fp": 4}
ERROR_TEXT = {"tp": "Correct (its own class)", "missed": "Missed (predicted background)",
              "wrong": "Wrong disease class", "fp": "False alarm (background predicted as disease)"}
ERROR_KEYS = ("tp", "missed", "wrong", "fp")
ERROR_MAP_RULE = "class"
PALETTE_RULE = "item6_by_class_index"
# sha256 of json.dumps(warm_palette(116)): the list Item 6's palette() gives, pinned so that a figure and the demo
# draw a class in one colour (AM-27a item 2).
WARM_SHA256 = "59caa1bdd3cfafcc82b22c4bd8b18fb26cd288d34abb460830eef6fb2f96cf3d"
CLOSE_RGB = 30                     # information only: two classes of one part this close in RGB are counted (NOTE)
RECHECK_TOL = 1e-6                 # AM-27 item 4 on the record's device class; AM-27a item 3


def pt(points: float) -> int:
    return round(points * DPI / 72)


# --------------------------------------------------------------------------------------------- the inputs
class Inputs:
    """S, the predict records, the checks and the arrays of one run, re-verified."""

    def __init__(self, run: Path, split: str, select_sha256: str | None):
        self.run, self.split = run, split
        self.s, self.s_sha = read_s(run, select_sha256)
        if self.s["split"] != split:
            raise QualStop("s_split", "S.json is of another split")
        self.select_record_bytes = (run / "select" / "record.json").read_bytes()
        self.select_record = strict_json(self.select_record_bytes, "select record")
        if (self.select_record.get("outputs") or {}).get("select/S.json") != self.s_sha:
            raise QualStop("record_invalid", "the select record does not name this S.json")
        self.repos = {"select": self.select_record.get("repo")}
        self.records, self.checks, self.values, self.files = {}, {}, {}, {}
        for model in MODEL_ORDER:
            p = run / "records" / f"predict_{model}.json"
            if not p.is_file():
                raise QualStop("record_missing", f"no predict record of {model}")
            data = p.read_bytes()
            rec = strict_json(data, f"predict record {model}")
            self.files[f"records/predict_{model}.json"] = sha256_bytes(data)
            if rec.get("format") != RECORD_FORMAT or rec.get("model") != model or rec.get("split") != split \
                    or rec.get("select_sha256") != self.s_sha or rec.get("streamcheck") is not None:
                raise QualStop("record_invalid", f"the predict record of {model} is not this run's")
            for name, rel in (("checks", f"checks/{model}.json"), ("values", f"values/{model}.json")):
                data = (run / rel).read_bytes()
                if sha256_bytes(data) != rec["outputs"][name]:
                    raise QualStop("record_changed", f"{rel} is not the file its record names")
                self.files[rel] = sha256_bytes(data)
                getattr(self, name)[model] = strict_json(data, rel)
            for rel, digest in rec["outputs"]["arrays"].items():
                if sha256_file(run / rel) != digest:
                    raise QualStop("array_changed", f"{rel} is not the array its record names")
                self.files[rel] = digest
            self.records[model] = rec
            self.repos[model] = rec.get("repo")
        self.gate()

    def gate(self) -> None:
        """AM-27 item 4: every tile of every figure checked and passed (TEST); VAL draws regardless."""
        self.n_tiles, self.largest = 0, None
        for model in MODEL_ORDER:
            tiles = self.checks[model]
            for t in tiles:
                if t["gap"] is not None:
                    self.largest = t["gap"] if self.largest is None else max(self.largest, t["gap"])
            self.n_tiles += len(tiles)
            if self.split != "test":
                continue
            need = sum(k_of(c) for c in CONDITIONS[model])
            got = {(t["condition"], t.get("position")) for t in tiles if t["pass"]}
            want = {(c, p) for c in CONDITIONS[model] for p in range(1, k_of(c) + 1)}
            if len(tiles) != need or got != want or not self.records[model]["summary"]["all_pass"]:
                raise QualStop("check_incomplete", f"{model}: not every tile was checked and passed; nothing is drawn")

    def array(self, rel: str):
        import numpy as np
        from PIL import Image
        if rel not in self.files:
            raise QualStop("array_unrecorded", f"{rel} is not an array a predict record wrote")
        with Image.open(io.BytesIO((self.run / rel).read_bytes())) as im:
            return np.asarray(im).copy()

    def pred(self, model: str, condition: str, pos: int):
        return self.array(f"arrays/pred/{model}/{condition}/{pos}.png")

    def canvas(self, condition: str, pos: int):
        return self.array(f"arrays/input/{condition}/{pos}.png")

    def mask(self, pos: int):
        return self.array(f"arrays/mask/{pos}.png")

    def value(self, model: str, condition: str, pos: int):
        return (self.values.get(model) or {}).get(condition, {}).get(str(pos))


# ------------------------------------------------------------------------------- the recheck (AM-27a item 3)
def disease_only_value(pred, mask):
    """The evaluator's own per-image disease-only mIoU of a saved prediction against its saved mask: the call that
    src.eval.evaluate.evaluate_model makes (per_image_miou, 116 classes, every class but background 0, ignore 255),
    and its NaN read as undefined (None), as _finite_or_none does."""
    import numpy as np
    import torch
    from src.eval.metrics import per_image_miou
    p = torch.from_numpy(np.asarray(pred).astype(np.int64))[None]
    t = torch.from_numpy(np.asarray(mask).astype(np.int64))[None]
    idx = torch.tensor([c for c in range(NUM_CLASSES) if c != 0], dtype=torch.long)
    v = per_image_miou(p, t, NUM_CLASSES, class_indices=idx, ignore_index=IGNORE)[0]
    return None if (v is None or math.isnan(v)) else float(v)


def recheck(inp) -> dict:
    """AM-27a item 3: every tile the figures can show (teacher 9 clean; E1, E3 and E6 9 clean and 3 per cell; 63 in
    all), recomputed from the saved arrays and compared with the official value of record within RECHECK_TOL. On TEST
    one miss stops the step before anything is drawn; on VAL the outcome is a NOTE."""
    rows, largest, misses = [], None, 0
    for model in MODEL_ORDER:
        for cond in CONDITIONS[model]:
            for p in range(1, k_of(cond) + 1):
                off = inp.value(model, cond, p)
                mine = disease_only_value(inp.pred(model, cond, p), inp.mask(p))
                ok = all(isinstance(v, float) and math.isfinite(v) for v in (off, mine))
                gap = abs(mine - off) if ok else None
                passed = bool(ok and gap <= RECHECK_TOL)
                misses += not passed
                if gap is not None:
                    largest = gap if largest is None else max(largest, gap)
                rows.append({"model": model, "condition": cond, "position": p, "recomputed": mine, "official": off,
                             "gap": gap, "pass": passed})
    if misses and inp.split == "test":
        raise QualStop("recheck", f"{misses} of {len(rows)} tiles do not give their official value again; nothing "
                                  "is drawn")
    return {"tiles": len(rows), "misses": misses, "largest_gap": largest, "tolerance": RECHECK_TOL,
            "function": "src.eval.metrics.per_image_miou (classes 1..115, ignore 255)", "rows": rows}


# ------------------------------------------------------------------------------------------------ colours
def warm_palette(n: int) -> list:
    """Item 6's palette(), the function that Item 6 gives demo/common.py, the same arithmetic: hues from magenta
    (300 deg) through red and orange
    to yellow (55 deg), never green or blue; class 0 is never painted. Display only."""
    import colorsys
    cols = [(0, 0, 0)]
    for i in range(1, n):
        t = (i * 0.618033988749895) % 1.0
        h = ((300.0 + 115.0 * t) % 360.0) / 360.0
        s = 0.85 + 0.15 * (i % 2)
        v = 1.00 - 0.12 * ((i * 5) % 3) / 2.0
        r, g, b = colorsys.hsv_to_rgb(h, s, v)
        cols.append((int(round(r * 255)), int(round(g * 255)), int(round(b * 255))))
    return cols


def hex_of(rgb) -> str:
    return "#{:02X}{:02X}{:02X}".format(*(int(v) for v in rgb))


def class_lut():
    """A 256 x 3 lookup table: background black, padding PAD, class c in Item 6's colour c."""
    import numpy as np
    cols = warm_palette(NUM_CLASSES)
    lut = np.zeros((256, 3), dtype=np.uint8)
    lut[:] = (0, 255, 0)                                  # never shown: a value outside 0..115 and 255 is an error
    for c in range(1, NUM_CLASSES):
        lut[c] = cols[c]
    lut[0], lut[IGNORE] = BACKGROUND, PAD
    return lut


def category_lut():
    import numpy as np
    lut = np.zeros((256, 3), dtype=np.uint8)
    lut[:] = (0, 255, 0)                                  # never shown
    for k, code in CATEGORY_CODE.items():
        lut[code] = CATEGORY[k]
    lut[0], lut[IGNORE] = BACKGROUND, PAD
    return lut


def check_values(arr) -> None:
    import numpy as np
    vals = set(int(v) for v in np.unique(arr))
    if not vals <= set(range(NUM_CLASSES)) | {IGNORE}:
        raise QualStop("class_range", "a map holds a value outside 0..115 and 255")


def colourise(arr, lut):
    check_values(arr)
    return lut[arr]


def underlay(canvas):
    """The photograph under a coloured layer: its luminance mapped into [UNDER_LO, UNDER_HI], in grey."""
    import numpy as np
    y = 0.299 * canvas[..., 0] + 0.587 * canvas[..., 1] + 0.114 * canvas[..., 2]
    g = np.clip(np.rint(UNDER_LO + y * (UNDER_HI - UNDER_LO) / 255.0), 0, 255).astype(np.uint8)
    return np.repeat(g[..., None], 3, axis=2)


def error_layers(gt, pred) -> dict:
    """Ruling QUAL-A-1 Q4, class-level, as the metric of record: on a ground-truth disease pixel `tp` when the
    prediction is its own class, `wrong` when it is another disease class, `missed` when it is background; `fp` is a
    background pixel predicted as a disease class; `pad` is the padding (255), which is none of them."""
    pad = gt == IGNORE
    g_d = ~pad & (gt >= 1)
    return {"tp": g_d & (pred == gt), "wrong": g_d & (pred >= 1) & (pred != gt), "missed": g_d & (pred == 0),
            "fp": ~pad & (gt == 0) & (pred >= 1), "pad": pad}


def category_map(gt, pred):
    """The category codes of an error map or a confusion overlay: 0 nothing, CATEGORY_CODE, 255 padding."""
    import numpy as np
    check_values(gt)
    check_values(pred)
    lay = error_layers(gt, pred)
    out = np.zeros(gt.shape, dtype=np.uint8)
    for k, code in CATEGORY_CODE.items():
        out[lay[k]] = code
    out[lay["pad"]] = IGNORE
    return out


def over_image(gt, pred):
    """A class map to lay over the photograph: the prediction, with the padding (255) wherever the ground truth is
    padding, whatever was predicted there."""
    import numpy as np
    check_values(pred)
    return np.where(gt == IGNORE, IGNORE, pred).astype(np.uint8)


def confused_pairs(gt, pred) -> list:
    """(ground-truth class, predicted class, pixels) of the wrong-disease-class pixels, most pixels first, ties to
    the lower (ground-truth class, predicted class) (ruling QUAL-A-1 Q5)."""
    import numpy as np
    lay = error_layers(gt, pred)["wrong"]
    if not lay.any():
        return []
    pairs, counts = np.unique(np.stack([gt[lay], pred[lay]], axis=1), axis=0, return_counts=True)
    out = [(int(a), int(b), int(n)) for (a, b), n in zip(pairs, counts)]
    return sorted(out, key=lambda t: (-t[2], t[0], t[1]))


def outline_mask(lab, r: int):
    """True where a pixel has, within r pixels (Chebyshev, inside the panel), a pixel of another label: the inner
    band of every region, r pixels wide. The panel's own edge draws no outline."""
    import numpy as np
    h, w = lab.shape
    padded = np.pad(lab, r, mode="edge")
    diff = np.zeros((h, w), dtype=bool)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dy or dx:
                diff |= padded[r + dy:r + dy + h, r + dx:r + dx + w] != lab
    return diff


def close_pairs(classes, lut) -> int:
    """How many pairs of the classes one part shows lie within CLOSE_RGB of each other in RGB (information only)."""
    cs = sorted(classes)
    return sum(math.dist(tuple(int(v) for v in lut[a]), tuple(int(v) for v in lut[b])) < CLOSE_RGB
               for i, a in enumerate(cs) for b in cs[i + 1:])


# ------------------------------------------------------------------------------------------------ drawing
class Canvas:
    """A figure being drawn: a white page 1,950 px wide that grows downward. `placed` lists every panel drawn, as
    (left, top, width, height) on the page."""

    def __init__(self, fonts):
        from PIL import Image, ImageDraw
        self.fonts = fonts
        self.img = Image.new("RGB", (WIDTH, 8000), FIG_BG)
        self.draw = ImageDraw.Draw(self.img)
        self.y = MARGIN
        self.placed = []

    def text_size(self, text, size):
        box = self.draw.textbbox((0, 0), text, font=self.fonts[size])
        return box[2] - box[0], box[3] - box[1]

    def text(self, x, y, text, size, *, anchor="la"):
        self.draw.text((x, y), text, fill=(0, 0, 0), font=self.fonts[size], anchor=anchor)

    def fits(self, text, size, width) -> bool:
        return self.text_size(text, size)[0] <= width

    def _place(self, im, x, y, side):
        ox, oy = x + (side - im.size[0]) // 2, y + (side - im.size[1]) // 2
        self.img.paste(im, (ox, oy))
        self.draw.rectangle([ox - 1, oy - 1, ox + im.size[0], oy + im.size[1]], outline=BORDER, width=1)
        self.placed.append((ox, oy, im.size[0], im.size[1]))

    @staticmethod
    def _size(w, h, side):
        s = side / max(w, h)
        return max(1, round(w * s)), max(1, round(h * s))

    def tile(self, arr, x, y, side, *, nearest=False):
        """One panel: the array scaled into a side x side box, aspect kept, centred, with a thin border. A class map
        is scaled with nearest (`nearest`); a photograph with the box filter."""
        from PIL import Image
        im = Image.fromarray(arr)
        nw, nh = self._size(*im.size, side)
        self._place(im.resize((nw, nh), Image.NEAREST if nearest else Image.BOX), x, y, side)

    def overlay(self, photo, labels, lut, x, y, side):
        """Item 6 over a photograph: `photo` (the canvas) in grey, scaled with the box filter; `labels` (class indices
        or category codes, the photograph's size; 0 nothing, 255 padding) scaled with nearest to the same size; every
        label but 0 and 255 painted at ALPHA over the grey, with an OUTLINE_PX outline in its own colour; the padding
        painted PAD, opaque."""
        import numpy as np
        from PIL import Image
        if labels.shape != photo.shape[:2]:
            raise QualStop("layout", "a label map is not the size of its photograph")
        check_values(labels)
        under = Image.fromarray(underlay(photo))
        nw, nh = self._size(*under.size, side)
        g = np.asarray(under.resize((nw, nh), Image.BOX)).astype(np.float64)
        lab = np.asarray(Image.fromarray(np.ascontiguousarray(labels)).resize((nw, nh), Image.NEAREST))
        col = lut[lab].astype(np.float64)
        paint = (lab != 0) & (lab != IGNORE)
        out = g.copy()
        out[paint] = ALPHA * col[paint] + (1.0 - ALPHA) * g[paint]
        edge = outline_mask(lab, OUTLINE_PX) & paint
        out[edge] = col[edge]
        out[lab == IGNORE] = PAD
        self._place(Image.fromarray(np.clip(np.rint(out), 0, 255).astype(np.uint8)), x, y, side)

    def headers(self, xs, side, labels, size=HEADER_PT):
        h = self.text_size("Ag", size)[1]
        for x, lab in zip(xs, labels):
            if not self.fits(lab, size, side):
                raise QualStop("layout", f"the header {lab!r} does not fit its column")
            self.text(x + side // 2, self.y + h, lab, size, anchor="ms")
        self.y += h + pt(3)

    def labels_under(self, texts: dict, side):
        """Lines of text centred under the panels of one row: {x: [line, ...]}."""
        if not texts:
            return
        h = self.text_size("Ag", TEXT_PT)[1] + pt(1)
        for x, lines in texts.items():
            for j, t in enumerate(lines):
                if not self.fits(t, TEXT_PT, side):
                    raise QualStop("layout", "a value label does not fit its column")
                self.text(x + side // 2, self.y + (j + 1) * h, t, TEXT_PT, anchor="ms")
        self.y += max(len(v) for v in texts.values()) * h + pt(2)

    def legend(self, entries, size=TEXT_PT):
        """A flowing key: (rgb, label) entries left to right, wrapped at the page width."""
        sw = pt(TEXT_PT)
        lh = max(sw, self.text_size("Ag", size)[1]) + pt(2)
        x = MARGIN
        self.y += pt(3)
        for rgb, label in entries:
            w = sw + pt(2) + self.text_size(label, size)[0] + pt(8)
            if x + w > WIDTH - MARGIN and x > MARGIN:
                x, self.y = MARGIN, self.y + lh
            self.draw.rectangle([x, self.y, x + sw, self.y + sw], fill=tuple(int(v) for v in rgb), outline=(0, 0, 0),
                                width=1)
            self.text(x + sw + pt(2), self.y + sw // 2, label, size, anchor="lm")
            x += w
        self.y += lh

    def note(self, text):
        """One line of text, or several broken at spaces, under a legend."""
        lh = self.text_size("Ag", TEXT_PT)[1] + pt(2)
        for line in wrap(self, text, WIDTH - 2 * MARGIN):
            self.text(MARGIN, self.y + lh - pt(2), line, TEXT_PT, anchor="ls")
            self.y += lh

    def png(self) -> bytes:
        im = self.img.crop((0, 0, WIDTH, self.y + MARGIN))
        buf = io.BytesIO()
        im.save(buf, format="PNG", dpi=(DPI, DPI))
        return buf.getvalue()


def columns(n: int, left: int = 0) -> tuple:
    side = (WIDTH - 2 * MARGIN - left - (n - 1) * GAP) // n
    xs = [MARGIN + left + i * (side + GAP) for i in range(n)]
    return xs, side


def name_of(names, c: int) -> str:
    return names[c].replace("_", " ")


def wrap(cv, text, width) -> list:
    """`text` on as few lines as fit `width`, broken at spaces only (ruling QUAL-AUD-1 F-07: never cut, no
    ellipsis); a single word wider than the column stops the step (layout)."""
    lines, cur = [], ""
    for word in text.split(" "):
        cand = word if not cur else f"{cur} {word}"
        if cv.fits(cand, TEXT_PT, width):
            cur = cand
            continue
        if not cv.fits(word, TEXT_PT, width):
            raise QualStop("layout", "a word is wider than its column")
        lines.append(cur)
        cur = word
    if cur:
        lines.append(cur)
    return lines


# ------------------------------------------------------------------------------------------------ figures
class Notes:
    """Counts kept for the manifest and the console: class pairs within CLOSE_RGB, per figure part."""

    def __init__(self):
        self.close = {}


def class_legend(cv, classes, lut, names, *, background: bool, grey: bool, padding: bool):
    """Every class the part shows, by the dataset's own names; black "Background" only where a mask panel shows it
    (QUAL-AUD-1 F-08); the grey image key where a photograph lies under the colours; the padding key only when a
    panel shows padding."""
    cv.legend(([BACKGROUND_KEY] if background else []) + [(lut[c], name_of(names, c)) for c in sorted(classes)]
              + ([GREY_KEY] if grey else []) + ([PAD_KEY] if padding else []))


def map_legend(cv, texts, padding: bool, prefix: str = ""):
    cv.legend([(CATEGORY[k], prefix + texts[k]) for k in ERROR_KEYS] + [GREY_KEY] + ([PAD_KEY] if padding else []))


def has_pad(*masks) -> bool:
    return any(bool((m == IGNORE).any()) for m in masks)


def classes_in(*arrays) -> set:
    import numpy as np
    out = set()
    for a in arrays:
        out |= set(int(v) for v in np.unique(a))
    return out - {0, IGNORE}


def value_of(inp, model, cond, pos):
    """Ruling QUAL-A-1 Q8: the per-image value of record from the official artifact (never the recomputed one)."""
    v = inp.value(model, cond, pos)
    if v is None:
        if inp.split == "test":
            raise QualStop("value_missing", "a prediction shown has no per-image value of record")
        return None
    return v


def percent(v) -> str:
    return "no VAL record" if v is None else f"{100.0 * v:.2f}%"


def value_block(cv, v, width) -> list:
    """Figure 4.9 (f): E6's per-image disease-only mIoU of record on as few lines as fit."""
    for lines in ([f"Disease-only mIoU: {percent(v)}"], ["Disease-only mIoU:", percent(v)],
                  ["Disease-only", "mIoU:", percent(v)]):
        if all(cv.fits(t, TEXT_PT, width) for t in lines):
            return lines
    raise QualStop("layout", "a value label does not fit its column")


def fig4_9(inp, cv, lut, names, notes, key):
    p = P50_POSITION
    xs, side = columns(6)
    rgb = inp.array(f"arrays/original/{p}_image.png")
    canvas, gt = inp.canvas(CLEAN, p), inp.mask(p)
    pr = inp.pred("E6", CLEAN, p)
    cv.headers(xs, side, ["(a) Input", "(b) Canvas", "(c) E6 mask", "(d) E6 over image", "(e) Ground truth",
                          "(f) Agreement"])
    cv.tile(rgb, xs[0], cv.y, side)
    cv.tile(canvas, xs[1], cv.y, side)
    cv.tile(colourise(pr, lut), xs[2], cv.y, side, nearest=True)
    cv.overlay(canvas, over_image(gt, pr), lut, xs[3], cv.y, side)
    cv.tile(colourise(gt, lut), xs[4], cv.y, side, nearest=True)
    cv.overlay(canvas, category_map(gt, pr), category_lut(), xs[5], cv.y, side)
    cv.y += side + pt(2)
    cv.labels_under({xs[5]: value_block(cv, value_of(inp, "E6", CLEAN, p), side)}, side)
    classes = classes_in(pr, over_image(gt, pr), gt)
    notes.close[key] = close_pairs(classes, lut)
    class_legend(cv, classes, lut, names, background=True, grey=False, padding=False)
    map_legend(cv, ERROR_TEXT, padding=has_pad(gt), prefix="(f) ")              # the grey and padding keys, once
    return cv.png()


def fig4_10(inp, cv, lut, names, positions, notes, key):
    xs, side = columns(6)
    cv.headers(xs, side, ["Input"] + [MODELS[m]["header"] for m in MODEL_ORDER] + ["Ground truth"])
    classes, gts = set(), []
    for i, p in enumerate(positions):
        canvas, gt = inp.canvas(CLEAN, p), inp.mask(p)
        gts.append(gt)
        cv.tile(canvas, xs[0], cv.y, side)
        texts = {}
        for x, m in zip(xs[1:5], MODEL_ORDER):
            lab = over_image(gt, inp.pred(m, CLEAN, p))
            classes |= classes_in(lab)
            cv.overlay(canvas, lab, lut, x, cv.y, side)
            texts[x] = [percent(value_of(inp, m, CLEAN, p))]
        classes |= classes_in(gt)
        cv.overlay(canvas, gt, lut, xs[5], cv.y, side)
        cv.y += side + pt(1)
        cv.labels_under(texts, side)
        cv.y += GAP if i < len(positions) - 1 else 0
    notes.close[key] = close_pairs(classes, lut)
    class_legend(cv, classes, lut, names, background=False, grey=True, padding=has_pad(*gts))
    cv.note("Under each prediction: the image's per-image disease-only mIoU of record.")
    return cv.png()


def fig4_11(inp, cv, positions):
    xs, side = columns(5)
    cv.headers(xs, side, ["Input"] + [MODELS[m]["header"] for m in MODEL_ORDER])
    gts, lut = [], category_lut()
    for i, p in enumerate(positions):
        canvas, gt = inp.canvas(CLEAN, p), inp.mask(p)
        gts.append(gt)
        cv.tile(canvas, xs[0], cv.y, side)
        for x, m in zip(xs[1:], MODEL_ORDER):
            cv.overlay(canvas, category_map(gt, inp.pred(m, CLEAN, p)), lut, x, cv.y, side)
        cv.y += side + (GAP if i < len(positions) - 1 else pt(2))
    map_legend(cv, ERROR_TEXT, padding=has_pad(*gts))
    return cv.png()


def fig4_12(inp, cv, lut, names, pos, notes, key):
    from PIL import Image, ImageDraw
    label_w = cv.text_size("Ag", TEXT_PT)[1] + pt(6)
    xs, side = columns(5, left=label_w)
    cv.headers(xs, side, ["Input"] + [MODELS[m]["header"] for m in ("E1", "E3", "E6")] + ["Ground truth"])
    gt = inp.mask(pos)
    classes = classes_in(gt)
    for i, cond in enumerate((CLEAN, *CELLS)):
        lab = ROW_LABELS[cond]
        box = cv.draw.textbbox((0, 0), lab, font=cv.fonts[TEXT_PT])
        if box[2] - box[0] > side:
            raise QualStop("layout", f"the row label {lab!r} does not fit")
        strip = Image.new("RGB", (box[2] + 4, box[3] + 4), FIG_BG)
        ImageDraw.Draw(strip).text((2, 2), lab, fill=(0, 0, 0), font=cv.fonts[TEXT_PT])
        strip = strip.rotate(90, expand=True)
        cv.img.paste(strip, (MARGIN, cv.y + (side - strip.size[1]) // 2))
        canvas = inp.canvas(cond, pos)
        cv.tile(canvas, xs[0], cv.y, side)
        for x, m in zip(xs[1:4], ("E1", "E3", "E6")):
            lab_map = over_image(gt, inp.pred(m, cond, pos))
            classes |= classes_in(lab_map)
            cv.overlay(canvas, lab_map, lut, x, cv.y, side)
        cv.overlay(canvas, gt, lut, xs[4], cv.y, side)
        cv.y += side + (GAP if i < len(CELLS) else pt(2))
    notes.close[key] = close_pairs(classes, lut)
    class_legend(cv, classes, lut, names, background=False, grey=True, padding=has_pad(gt))
    return cv.png()


MAX_PAIRS = 3     # ruling QUAL-A-1 Q5: up to three pairs a panel by pixel count, then FURTHER_PAIRS
# Ruling QUAL-AUD-1 F-05 (AM-27 item 4: "The only numbers a figure prints are per-image values of record"): the
# legend says that further pairs exist, without their number.
FURTHER_PAIRS = "and further pairs"
CONFUSION_TEXT = {"tp": "Correct class", "wrong": "Wrong disease class", "missed": "Missed (predicted background)",
                  "fp": "False alarm (background predicted as disease)"}


def pair_lines(cv, names, pairs, width) -> list:
    """The panel's legend lines: each pair "ground truth → predicted" on one line, or, when it does not fit, the
    ground truth and the arrow, then the prediction, each wrapped at a space (F-07); then FURTHER_PAIRS (F-05)."""
    out = []
    for a, b, _ in pairs[:MAX_PAIRS]:
        one = f"{name_of(names, a)} → {name_of(names, b)}"
        if cv.fits(one, TEXT_PT, width):
            out.append(one)
        else:
            out += wrap(cv, f"{name_of(names, a)} →", width) + wrap(cv, name_of(names, b), width)
    if len(pairs) > MAX_PAIRS:
        out.append(FURTHER_PAIRS)
    return out or ["No wrong-class pixels"]


def fig4_13(inp, cv, names, positions):
    xs, side = columns(5)
    cv.headers(xs, side, ["Input"] + [MODELS[m]["header"] for m in MODEL_ORDER])
    gts, lut = [], category_lut()
    for i, p in enumerate(positions):
        canvas, gt = inp.canvas(CLEAN, p), inp.mask(p)
        gts.append(gt)
        cv.tile(canvas, xs[0], cv.y, side)
        lines = {}
        for x, m in zip(xs[1:], MODEL_ORDER):
            pr = inp.pred(m, CLEAN, p)
            cv.overlay(canvas, category_map(gt, pr), lut, x, cv.y, side)
            lines[x] = pair_lines(cv, names, confused_pairs(gt, pr), side)
        cv.y += side + pt(1)
        cv.labels_under(lines, side)
        cv.y += GAP if i < len(positions) - 1 else 0
    map_legend(cv, CONFUSION_TEXT, padding=has_pad(*gts))
    return cv.png()


# ---------------------------------------------------------------------------------------------------- run
def load_fonts(path, synthetic: bool):
    from PIL import ImageFont
    p = Path(path)
    sizes = {s: ImageFont.truetype(str(p), pt(s)) for s in (HEADER_PT, TEXT_PT, TEXT_PT - 1)}
    family, style = sizes[TEXT_PT].getname()
    if family not in FONT_FAMILIES and not synthetic:
        raise QualStop("font", f"the font is {family}, not one of {FONT_FAMILIES}")
    return sizes, {"family": family, "style": style, "sha256": sha256_file(p), "name": p.name}


def present_classes(inp) -> list:
    import numpy as np
    seen = set()
    for p in range(1, K_ALL + 1):
        seen |= set(int(v) for v in np.unique(inp.mask(p)))
        for m in MODEL_ORDER:
            seen |= set(int(v) for v in np.unique(inp.pred(m, CLEAN, p)))
    for p in range(1, K_CELLS + 1):
        for m in ("E1", "E3", "E6"):
            for c in CELLS:
                seen |= set(int(v) for v in np.unique(inp.pred(m, c, p)))
    seen |= set(int(v) for v in np.unique(inp.array(f"arrays/original/{P50_POSITION}_mask.png")))
    if seen - set(range(0, NUM_CLASSES)) - {IGNORE}:
        raise QualStop("class_range", "a map holds a value outside 0..115 and 255")
    return sorted(seen - {0, IGNORE})


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", required=True, choices=("test", "val"))
    ap.add_argument("--select-sha256", required=True)
    ap.add_argument("--font", required=True, help="Arial or Liberation Sans, regular (a .ttf file)")
    ap.add_argument("--out", default="figures", help="the folder under the run for this rendering (never reused)")
    ap.add_argument("--synthetic", action="store_true", help="smoke only: any font, synthetic class names")
    ap.add_argument("--expect-commit", help="the commit this step runs from (TEST: required; the audited commit, "
                                            "or for a re-render the render commit)")
    ap.add_argument("--rerender", help="a re-render from the saved arrays (ruling QUAL-A-1 Q10): its reason; on TEST "
                                       "the decision-log row (DL-n) that records it")
    ap.add_argument("--predict-commit", help="TEST re-render: the audited commit the select and predict steps ran from")
    return ap


def render_only_change(repo: Path, base: str, head: str) -> list:
    """Ruling QUAL-A-1 Q10: the paths that differ between the predict commit `base` and the render commit `head`, by
    git in the checkout; `base` must be an ancestor of `head`."""
    import subprocess
    env = dict(os.environ, GIT_OPTIONAL_LOCKS="0")
    anc = subprocess.run(["git", "-C", str(repo), "merge-base", "--is-ancestor", base, head], env=env,
                         capture_output=True, text=True)
    if anc.returncode != 0:
        raise QualStop("rerender_refused", "the predict commit is not an ancestor of the render commit",
                       private=anc.stderr)
    diff = subprocess.run(["git", "-C", str(repo), "diff", "--name-only", base, head], env=env, capture_output=True,
                          text=True)
    if diff.returncode != 0:
        raise QualStop("rerender_refused", "git could not compare the two commits", private=diff.stderr)
    return sorted(x for x in diff.stdout.splitlines() if x)


def rerender_check(args, repo: dict, repos: dict):
    """One checkout for every step (a first rendering), or a re-render (Q10): the select and predict steps from one
    commit, the render step from a later one that differs from it in scripts/qual_render.py alone; on TEST also a
    decision-log row and the audited commit named. Returns the re-render's record, or None."""
    commits = {(r or {}).get("commit") for r in repos.values()}
    if len(commits) != 1 or None in commits:
        raise QualStop("repo_mismatch", "the select and predict steps did not all run from one checkout")
    base = next(iter(commits))
    if base == repo["commit"]:
        return {"reason": args.rerender, "predict_commit": base, "changed": []} if args.rerender else None
    if not args.rerender:
        raise QualStop("repo_mismatch", "the select, predict and render steps did not all run from this checkout")
    if args.split == "test":
        if not re.fullmatch(r"DL-[0-9]+", args.rerender):
            raise QualStop("rerender_refused", "on TEST a re-render names the decision-log row of its fault (DL-n)")
        if args.predict_commit != base:
            raise QualStop("rerender_refused", "the select and predict steps did not run from the audited commit named")
    changed = render_only_change(REPO, base, repo["commit"])
    if changed != ["scripts/qual_render.py"]:
        raise QualStop("rerender_refused", f"the render commit changes {len(changed)} paths; only "
                                           "scripts/qual_render.py may differ from the predict commit")
    say("PASS", f"re-render ({args.rerender}): the render commit {repo['commit'][:12]}... differs from the predict "
                f"commit {base[:12]}... in scripts/qual_render.py alone")
    return {"reason": args.rerender, "predict_commit": base, "changed": changed}


def main(argv=None, *, class_names=None) -> int:
    args = build_parser().parse_args(argv)
    return run_step("render", args, lambda a: _main(a, class_names))


def _main(args, class_names) -> int:
    import platform
    import numpy as np
    import PIL
    run = run_dir(args.run)
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,40}", args.out) or args.out in (".", ".."):
        raise QualStop("cli", f"--out {args.out!r} is not a plain folder name")
    out = no_test(run / args.out)
    manifest_rel = f"manifest_{args.out}.json"                  # QUAL-AUD-1 N-06: outside the figures folder
    if out.exists() or (run / manifest_rel).exists():           # N-03: before any read
        raise QualStop("output_exists", f"the folder {args.out} or {manifest_rel} exists already; a rendering is "
                                        "never overwritten")
    if args.synthetic and args.split == "test":
        raise QualStop("cli", "--synthetic is for the smoke only")
    repo = repo_state(expected_commit(args))
    # Everything that needs no array first, so that none of it can stop the step after the recheck has run.
    if sha256_bytes(json.dumps(warm_palette(NUM_CLASSES)).encode()) != WARM_SHA256:
        raise QualStop("palette", "the palette is not Item 6's list")
    fonts, font_info = load_fonts(args.font, args.synthetic)
    if class_names is None:
        from src.eval.adapters import load_class_map
        class_names = [e["name"] for e in load_class_map().entries]
    if not args.synthetic and len(class_names) != NUM_CLASSES:
        raise QualStop("class_map", "the class map does not name 116 classes")
    inp = Inputs(run, args.split, args.select_sha256)
    rerender = rerender_check(args, repo, inp.repos)
    say("PASS", f"inputs: S.json {inp.s_sha[:12]}..., 4 predict records, {len(inp.files)} files re-hashed; "
                f"{inp.n_tiles} tiles checked" + (", every one passed" if args.split == "test" else "")
                + (f"; every step ran from {repo['commit'][:12]}..." if rerender is None
                   else f"; rendered again from {repo['commit'][:12]}..."))
    # The run's own records by sha256, to be held against the row of the run that wrote them (DL-267).
    say("PASS", f"records: S.json {inp.s_sha}; select record {sha256_bytes(inp.select_record_bytes)}; "
                + "; ".join(f"predict {m} {inp.files[f'records/predict_{m}.json']}" for m in MODEL_ORDER))
    present = present_classes(inp)                               # the named STOP class_range before the metric
    again = recheck(inp)
    say("PASS" if not again["misses"] else "NOTE",
        f"recheck (AM-27a item 3): {again['tiles'] - again['misses']} of {again['tiles']} tiles give their official "
        f"value again from the saved arrays, within {RECHECK_TOL:g}; largest gap {again['largest_gap']!r}")
    lut = class_lut()
    notes = Notes()
    figs = {
        "fig4_9.png": fig4_9(inp, Canvas(fonts), lut, class_names, notes, "fig4_9"),
        "fig4_10a.png": fig4_10(inp, Canvas(fonts), lut, class_names, [1, 2, 3], notes, "fig4_10a"),
        "fig4_10b.png": fig4_10(inp, Canvas(fonts), lut, class_names, [4, 5, 6], notes, "fig4_10b"),
        "fig4_10c.png": fig4_10(inp, Canvas(fonts), lut, class_names, [7, 8, 9], notes, "fig4_10c"),
        "fig4_11a.png": fig4_11(inp, Canvas(fonts), [1, 2, 3]),
        "fig4_11b.png": fig4_11(inp, Canvas(fonts), [4, 5, 6]),
        "fig4_11c.png": fig4_11(inp, Canvas(fonts), [7, 8, 9]),
        "fig4_12a.png": fig4_12(inp, Canvas(fonts), lut, class_names, 1, notes, "fig4_12a"),
        "fig4_12b.png": fig4_12(inp, Canvas(fonts), lut, class_names, 2, notes, "fig4_12b"),
        "fig4_12c.png": fig4_12(inp, Canvas(fonts), lut, class_names, 3, notes, "fig4_12c"),
        "fig4_13.png": fig4_13(inp, Canvas(fonts), class_names, [1, 2, 3]),
    }
    digests = {name: write_new(out / name, data) for name, data in figs.items()}
    manifest = {
        "format": "qual1-manifest/1", "split": args.split, "out": args.out, "repo": repo, "step_repos": inp.repos,
        "rerender": rerender, "amendment": "AM-27a", "s": inp.s, "select_sha256": inp.s_sha,
        "select_record": {"sha256": sha256_bytes(inp.select_record_bytes), "inputs": inp.select_record["inputs"],
                          "tie_readings": inp.select_record.get("tie_readings")},
        "rules": {"ruling": "QUAL-A-1, QUAL-AUD-1, as AM-27a amends them", "tie_reading": TIE_READING,
                  "error_map": ERROR_MAP_RULE, "palette": PALETTE_RULE, "palette_sha256": WARM_SHA256,
                  "alpha": ALPHA, "outline_px": OUTLINE_PX, "underlay": [UNDER_LO, UNDER_HI],
                  "padding_rgb": list(PAD), "categories": {k: hex_of(v) for k, v in CATEGORY.items()},
                  "max_pairs": MAX_PAIRS, "pair_ties": "lower (ground truth, predicted)",
                  "further_pairs": FURTHER_PAIRS, "names": "wrapped at a space, never cut (F-07)",
                  "legend_background": BACKGROUND_KEY[1], "scaling": "label maps nearest and photographs box, to "
                  "the panel's size, then the blend", "value_label": "xx.xx% under each prediction (Figure 4.10); "
                  "Disease-only mIoU: xx.xx% (Figure 4.9 (f)); the official value of record",
                  "close_rgb": CLOSE_RGB},
        "versions": {"python": platform.python_version(), "pillow": PIL.__version__, "numpy": np.__version__},
        "font": font_info, "dpi": DPI, "width_px": WIDTH,
        "palette": {str(c): hex_of(lut[c]) for c in present},
        "predict_inputs": {m: inp.records[m]["inputs"] for m in MODEL_ORDER},
        "predict_conditions": {m: inp.records[m].get("conditions") for m in MODEL_ORDER},
        "select_records": inp.select_record.get("records"),
        "select_preflight": inp.select_record.get("preflight"),
        "predict_versions": {m: inp.records[m]["versions"] for m in MODEL_ORDER},
        "nmf": inp.records["teacher"].get("nmf"),
        "files": inp.files, "figures": digests,
        "checks": {m: inp.checks[m] for m in MODEL_ORDER}, "tiles": inp.n_tiles, "largest_gap": inp.largest,
        "recheck": again, "close_pairs": notes.close,
    }
    man_sha = write_new(run / manifest_rel, canonical_bytes(manifest))
    for name, d in digests.items():
        say("FIGURE", f"{name} sha256 {d}")
    n_close = sum(notes.close.values())
    say("NOTE" if n_close else "PASS", f"class colours: {n_close} pair(s) of classes shown in one part lie within "
                                       f"{CLOSE_RGB} RGB units (information only; Item 6 fixes the colours)")
    say("RESULT:", f"QUAL RENDER OK: {len(digests)} figure files; {inp.n_tiles} tiles; largest gap {inp.largest!r}; "
                   f"recheck {again['tiles'] - again['misses']} of {again['tiles']}; {manifest_rel} sha256 {man_sha}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
