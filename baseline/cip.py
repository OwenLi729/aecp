import numpy as np


def thresholds(cal, labels, alpha):
    true = cal[np.arange(len(labels)), :, labels]
    return -np.quantile(-true, 1 - alpha, axis=0, method="higher")


def bound(posterior, joint, threshold, alpha, n):
    """Integrate the official included/excluded log-size bound over (response, label)."""
    sets = posterior >= threshold
    sizes = sets.sum(axis=-1)

    def term(weights, lengths):
        mass = weights.sum(axis=-1)
        return (weights * np.log2(np.maximum(1, lengths))).sum(axis=-1) / np.where(mass, mass, 1)

    inside = term((joint * sets).sum(axis=-1), sizes)
    outside = term((joint * ~sets).sum(axis=-1), sets.shape[-1] - sizes)
    # Binary entropy is constant across queries.
    return (1 - alpha + 1 / (n + 1)) * inside + alpha * outside


def predict(model, patients, cutoffs, alpha, n):
    p = model.start(patients.intake)
    masks = [p >= cutoffs[0]]
    rows = np.arange(len(p))
    available = np.ones_like(patients.answers)
    available[rows, patients.intake[:, 2]] = False
    queries = np.empty((len(p), len(cutoffs) - 1), dtype=int)
    for t, cutoff in enumerate(cutoffs[1:]):
        q = queries[:, t]
        for i, belief in enumerate(p):
            legal = np.flatnonzero(available[i])
            prob, post = model.branches(belief, legal)
            scores = bound(post, prob[..., None] * post, cutoff, alpha, n)
            q[i] = legal[scores.argmin()]
        available[rows, q] = False
        p = model.update(p, q, patients.answers[rows, q])
        masks.append(p >= cutoff)
    return np.stack(masks, axis=1), queries
