import numpy as np

from rbia import ImprintModel, equivalent_histories, exponential_means, simulate


def main() -> None:
    means = exponential_means(
        baseline=[0, 0, 0],
        signatures=[[5, -3, 2], [0, 3, 4]],
        ages=[[0, 0], [0, 0], [2, 0], [0, 1]],
        decay=[0.5, 0.3],
        strengths=[[0, 0], [1, 0], [1, 0], [1, 1]],
    )
    model = ImprintModel(
        means, 0.7, [0.4, 0.2, 0.2, 0.2],
        ["baseline", "recent A", "older A", "A and B"],
    )
    data, labels = simulate(model, 10000, seed=42, missing_rate=0.1)
    posterior = model.predict_proba(data)
    predicted = posterior.argmax(axis=1)
    actual = np.eye(len(model.names))[labels]
    print("Candidate histories:", model.names)
    print("First five posterior rows:\n", posterior[:5].round(3))
    print(f"Synthetic accuracy: {(predicted == labels).mean():.4f}")
    print(f"Multiclass Brier score: {np.mean(np.sum((posterior - actual) ** 2, axis=1)):.4f}")
    print("Equivalent histories:", equivalent_histories(model))


if __name__ == "__main__":
    main()
