import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)

X = np.random.randn(1000, 2)

true_labels = (
    (X[:, 0] + X[:, 1]) > 0
).astype(int)

labels = true_labels.copy()

noise_ratio = 0.20

noise_count = int(len(labels) * noise_ratio)

noise_indices = np.random.choice(
    len(labels),
    noise_count,
    replace=False
)

labels[noise_indices] = (
    1 - labels[noise_indices]
)

print("Dataset size:", len(X))
print("Incorrect labels:", noise_count)


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def predict_probability(X, weights, bias):
    return sigmoid(X @ weights + bias)


def train_model(X, y, q, epochs=100, lr=0.05):

    weights = np.zeros(X.shape[1])
    bias = 0.0

    for epoch in range(epochs):

        probabilities = predict_probability(
            X, weights, bias
        )

        target_probability = np.where(
            y == 1,
            probabilities,
            1 - probabilities
        )

        target_probability = np.clip(
            target_probability,
            0.05,
            1.0
        )

        amplification = target_probability ** (-q)

        predictions = probabilities

        error = predictions - y

        gradient = (
            amplification * error
        )[:, None] * X

        grad_weights = gradient.mean(axis=0)
        grad_bias = np.mean(
            amplification * error
        )

        grad_weights = np.clip(
            grad_weights, -5, 5
        )

        grad_bias = np.clip(
            grad_bias, -5, 5
        )

        weights -= lr * grad_weights
        bias -= lr * grad_bias

    return weights, bias


commitment_values = [0.0, 0.75, 1.0]

results = {}

for q in commitment_values:

    weights, bias = train_model(
        X,
        labels,
        q=q
    )

    predictions = (
        predict_probability(X, weights, bias) >= 0.5
    ).astype(int)

    accuracy = np.mean(
        predictions == true_labels
    )

    results[q] = accuracy

    print(
        f"Commitment q={q}: "
        f"Accuracy={accuracy:.4f}"
    )

q_values = list(results.keys())

accuracy_values = list(results.values())

plt.figure(figsize=(9, 5))

plt.bar(
    [str(q) for q in q_values],
    accuracy_values
)

plt.xlabel("Commitment Value (q)")
plt.ylabel("Accuracy on Clean Labels")

plt.title(
    "Simplified Commitment Tuning Experiment"
)

plt.ylim(0, 1)

plt.show()
