"""Backpropagate through time to remember who did what to whom."""

import numpy as np
from report import run, save, softmax


def main():
    rng = np.random.default_rng(17)
    # Pair each prefix with a second sentence that swaps the animals.
    words = ["cat", "dog", "quietly", "often", "sometimes", "quickly", "chases"]

    def build(n):
        pairs = []
        for _ in range(n):
            middle = rng.integers(2, 6, 5).tolist() + [6]
            pairs.extend([[0, *middle, 1], [1, *middle, 0]])
        return np.array(pairs)

    X = build(240)
    held = build(200)
    seen = set(map(tuple, X))
    T = np.array([r for r in held if tuple(r) not in seen])[:120]
    # Remove the final animal to eliminate a last-word shortcut.
    X = X[:, :-1]
    T = T[:, :-1]
    A = rng.normal(0, 0.2, (7, 12))
    W = rng.normal(0, 0.235, (12, 12))
    V = rng.normal(0, 0.2, (12, 2))

    def forward(x):
        h = [np.zeros((len(x), 12))]
        for column in x.T:
            h.append(np.tanh(A[column] + h[-1] @ W))
        return h, softmax(h[-1] @ V)

    history = []
    runs = []
    for step in range(1, 101):
        h, p = forward(X)
        g = (p - np.eye(2)[X[:, 0]]) / len(X)
        dV = h[-1].T @ g
        dh = g @ V.T
        dA = np.zeros_like(A)
        dW = np.zeros_like(W)
        for t in reversed(range(X.shape[1])):
            dz = dh * (1 - h[t + 1] ** 2)
            dW += h[t].T @ dz
            np.add.at(dA, X[:, t], dz)
            dh = dz @ W.T
        for weight, grad in [(W, dW), (A, dA), (V, dV)]:
            weight -= 0.4 * grad / max(1, np.linalg.norm(grad))
        h, p = forward(T)
        truth = T[:, 0]
        loss = -np.log(p[np.arange(len(T)), truth]).mean()
        history.append(loss)
        if step not in [1, 20, 100]:
            continue
        runs.append(
            run(
                str(step),
                [
                    int(sum(p.argmax(1) == truth)),
                    round(100 * np.mean(p.argmax(1) == truth), 2),
                    round(loss, 4),
                ],
                "Memory after each word",
                np.array(h[1:])[:, 0],
                range(1, 13),
                [words[t] for t in T[0]],
                [
                    [
                        f"Example {j+1}",
                        " ".join(words[t] for t in T[j]) + " …",
                        f"First word · {words[truth[j]]} · P(cat) {p[j,0]:.2%}",
                    ]
                    for j in range(6)
                ],
                "Rows show the first example in reading order. The twelve hidden values update after each word. The missing final noun is never shown.",
                history,
            )
        )
    save(["Updates", "Correct", "Accuracy (%)", "Test loss"], runs)


if __name__ == "__main__":
    main()
