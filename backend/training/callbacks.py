"""Training callbacks such as early stopping and checkpoint tracking."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class EarlyStopping:
    """Early stopping utility that monitors validation score improvements."""

    patience: int = 10
    min_delta: float = 1e-5

    def __post_init__(self) -> None:
        self.best_score: float | None = None
        self.counter: int = 0
        self.should_stop: bool = False

    def step(self, score: float) -> bool:
        """Update early stopping state with new validation score.

        Args:
            score: Current metric value (higher is better).

        Returns:
            Whether training should stop.
        """
        if self.best_score is None or score > (self.best_score + self.min_delta):
            self.best_score = score
            self.counter = 0
            self.should_stop = False
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        return self.should_stop
