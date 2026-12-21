import numpy as np


def evaluate(prediction_masks, labels):
    masks = np.asarray(prediction_masks, dtype=bool)
    labels = np.asarray(labels)
    if (
        masks.ndim != 3
        or min(masks.shape) < 1
        or labels.shape != (len(masks),)
        or not np.issubdtype(labels.dtype, np.integer)
        or ((labels < 0) | (labels >= masks.shape[2])).any()
    ):
        raise ValueError("provide (n, stages, classes) masks and integer labels")
    if (masks[:, 1:] & ~masks[:, :-1]).any():
        raise ValueError("prediction sets must be nested")
    stages = masks.shape[1]
    included = masks[np.arange(len(labels))[:, None], np.arange(stages), labels[:, None]]
    sizes = masks.sum(axis=2)
    singleton = sizes == 1
    stopping = np.where(singleton.any(axis=1), singleton.argmax(axis=1) + 1, stages + 1)
    return {
        "amr": float((~included).any(axis=1).mean()),
        "cumulative_miscoverage": np.maximum.accumulate(~included, axis=1).mean(axis=0).tolist(),
        "mean_set_size": sizes.mean(axis=0).tolist(),
        "empty_set_rate": (sizes == 0).mean(axis=0).tolist(),
        "mean_stopping_stage": float(stopping.mean()),
        "unresolved_rate": float((stopping == stages + 1).mean()),
    }


def compare(method, masks, labels, classes, queries, raw=None):
    """Allow re-entry for adaptive policies and track ever-missed separately."""
    n, stages, _ = masks.shape
    indices = np.arange(n)
    hit = masks[indices, :, labels]
    raw_hit = hit if raw is None else raw[indices, :, labels]
    survived = np.logical_and.accumulate(hit, axis=1)
    asked = np.column_stack([np.zeros(n), np.cumsum(queries >= 0, axis=1)])
    summary, conditional = [], []
    for t in range(stages):
        summary.append(
            {
                "method": method,
                "stage": t,
                "miscoverage": (~hit[:, t]).mean(),
                "raw_miscoverage": (~raw_hit[:, t]).mean(),
                "cumulative_miscoverage": (~survived[:, t]).mean(),
                "mean_set_size": masks[:, t].sum(axis=1).mean(),
                "mean_queries": asked[:, t].mean(),
            }
        )
        for k, label in enumerate(classes):
            idx = labels == k
            conditional.append(
                {
                    "method": method,
                    "stage": t,
                    "label": label,
                    "n": idx.sum(),
                    "coverage": hit[idx, t].mean() if idx.any() else None,
                    "cumulative_coverage": survived[idx, t].mean() if idx.any() else None,
                }
            )
    return summary, conditional
