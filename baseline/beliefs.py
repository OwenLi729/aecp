from dataclasses import dataclass

import numpy as np

from .scores import fit_stage_models


def normalize(x):
    return x / x.sum(axis=-1, keepdims=True)


def demographics(intake):
    return np.minimum(intake[:, 0] // 10, 10), intake[:, 1]


@dataclass
class Belief:
    prior: np.ndarray
    age: np.ndarray
    sex: np.ndarray
    likelihood: np.ndarray
    logistic: object = None

    def start(self, intake):
        if self.logistic is not None:
            return self.logistic.predict_proba(intake.astype(object))
        age, sex = demographics(intake)
        return normalize(self.prior * self.age[age] * self.sex[sex] * self.likelihood[intake[:, 2]])

    def update(self, p, q, answer):
        positive = self.likelihood[q]
        return normalize(p * np.where(np.asarray(answer)[..., None], positive, 1 - positive))

    def branches(self, p, questions):
        positive = self.likelihood[questions]
        joint = p * np.stack([1 - positive, positive], axis=1)
        return joint.sum(axis=-1), normalize(joint)


def fit(train, safety=False, regularization_c=None):
    n_classes = train.differential.shape[1]
    weights = train.differential if safety else np.eye(n_classes)[train.labels]
    counts = weights.sum(axis=0)
    age, sex = demographics(train.intake)

    def categorical(values, bins):
        return (np.eye(bins)[values].T @ weights + 1) / (counts + bins)

    likelihood = (train.answers.T @ weights + 1) / (counts + 2)
    model = Belief(normalize(counts + 1), categorical(age, 11), categorical(sex, 2), likelihood)
    if regularization_c is not None and not safety:
        if np.any(counts == 0):
            raise ValueError("logistic intake needs all classes in training")
        model.logistic = fit_stage_models(
            train.intake.astype(object),
            train.labels,
            [[0, 1, 2]],
            categorical=(1, 2),
            regularization_c=regularization_c,
        )[0].classifier
    return model


def random_queries(patients, budget, rng):
    keys = rng.random(patients.answers.shape)
    keys[np.arange(len(keys)), patients.intake[:, 2]] = np.inf
    return keys.argsort(axis=1)[:, :budget]


def trajectory(model, patients, queries):
    p = model.start(patients.intake)
    states = [p]
    for q in queries.T:
        p = model.update(p, q, patients.answers[np.arange(len(p)), q])
        states.append(p)
    return np.stack(states, axis=1)
