"""Shared confusion counts so recall and contact preservation use the same numbers."""

from __future__ import annotations

import numpy as np


def confusion_counts(y, yhat) -> dict:
    """y: should-contact, yhat: is-contact (bool per frame). n_contact_frames = TP + FN."""
    y, yhat = np.asarray(y, dtype=bool), np.asarray(yhat, dtype=bool)
    if y.shape != yhat.shape or y.ndim != 1:
        raise ValueError(
            f"y and yhat must be 1-D and the same length, got {y.shape} and {yhat.shape}"
        )
    tp = int(np.sum(y & yhat))
    fn = int(np.sum(y & ~yhat))
    fp = int(np.sum(~y & yhat))
    tn = int(np.sum(~y & ~yhat))
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "n_contact_frames": tp + fn,
        "n_frames": int(y.size),
    }


def prf(c: dict) -> dict:
    """Precision, recall, F1, accuracy from confusion_counts output; always carries
    n_contact_frames (TP+FN) and n_frames.

    Recall and F1 are NaN when there are no should-contact frames (n_contact_frames == 0):
    there is nothing to find, so neither 0 nor 1 is right. With should-contact frames but no
    true positives, F1 is 0 (the PDF's 'never reaches out' case); precision is NaN if the
    robot never touched.

    `degenerate` is True when n_contact_frames is 0 or equals n_frames: with every frame (or no
    frame) a contact frame, a robot that always (or never) touches scores the same as a perfect
    one, so the F1 carries no information and reports print "degenerate" instead of the number.
    """
    tp, fp, fn, tn = c["tp"], c["fp"], c["fn"], c["tn"]
    nan = float("nan")
    precision = tp / (tp + fp) if tp + fp > 0 else nan
    recall = tp / (tp + fn) if tp + fn > 0 else nan
    if c["n_contact_frames"] == 0:
        f1 = nan
    elif tp == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": (tp + tn) / c["n_frames"] if c["n_frames"] else nan,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "n_contact_frames": c["n_contact_frames"],
        "n_frames": c["n_frames"],
        "degenerate": bool(c["n_contact_frames"] == 0 or c["n_contact_frames"] == c["n_frames"]),
    }
