"""Per-session sentence construction and temporal stabilization for ASL streaming.

Designed to be instantiated inside ``gr.State`` per browser session so user text
buffers and dwell timers remain isolated across concurrent users.
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
import time


@dataclass(slots=True)
class SentenceUpdateResult:
    """Snapshot returned after processing one frame or manual action."""

    text: str
    raw_label: str | None
    smoothed_label: str | None
    dwell_progress: float
    committed_label: str | None
    committed_action: str | None
    status_message: str


class TemporalPredictionFilter:
    """Majority-vote temporal filter over a sliding window of frame predictions."""

    def __init__(
        self,
        window_size: int = 5,
        min_votes: int = 3,
        confidence_threshold: float = 0.45,
        max_missed_frames: int = 3,
    ) -> None:
        if window_size < 1:
            raise ValueError("window_size must be >= 1.")
        if min_votes < 1 or min_votes > window_size:
            raise ValueError("min_votes must be between 1 and window_size.")

        self.window_size = int(window_size)
        self.min_votes = int(min_votes)
        self.confidence_threshold = float(confidence_threshold)
        self.max_missed_frames = int(max_missed_frames)
        self._history: deque[str] = deque(maxlen=self.window_size)
        self._missed_frames = 0

    def configure(
        self,
        window_size: int | None = None,
        min_votes: int | None = None,
        confidence_threshold: float | None = None,
    ) -> None:
        """Update filter settings dynamically from UI sliders."""
        if window_size is not None and window_size != self.window_size:
            if window_size < 1:
                raise ValueError("window_size must be >= 1.")
            recent = list(self._history)[-window_size:]
            self.window_size = int(window_size)
            self._history = deque(recent, maxlen=self.window_size)

        if min_votes is not None:
            self.min_votes = max(1, min(int(min_votes), self.window_size))
        elif self.min_votes > self.window_size:
            self.min_votes = self.window_size

        if confidence_threshold is not None:
            self.confidence_threshold = float(confidence_threshold)

    def reset(self) -> None:
        """Clear buffered frame predictions."""
        self._history.clear()
        self._missed_frames = 0

    def _quorum_label(self) -> str | None:
        if not self._history:
            return None
        top_label, top_count = Counter(self._history).most_common(1)[0]
        return top_label if top_count >= self.min_votes else None

    def update(
        self,
        label: str | None,
        confidence: float | None = None,
    ) -> str | None:
        """Push a frame label and return the stabilized label if quorum is met."""
        is_valid = label is not None and (
            confidence is None or confidence >= self.confidence_threshold
        )
        if not is_valid:
            self._missed_frames += 1
            if self._missed_frames >= self.max_missed_frames:
                self._history.clear()
                return None
            # Tolerate brief single-frame flickers without dropping an active quorum.
            return self._quorum_label()

        self._missed_frames = 0
        self._history.append(str(label))
        return self._quorum_label()


class SentenceBuilder:
    """Manages an ASL text buffer with Dwell Time stabilization and anti-repeat."""

    def __init__(
        self,
        dwell_time: float = 1.2,
        release_time: float = 0.4,
        window_size: int = 5,
        min_votes: int = 3,
        confidence_threshold: float = 0.45,
    ) -> None:
        if dwell_time < 0.0:
            raise ValueError("dwell_time must be >= 0.0.")
        if release_time < 0.0:
            raise ValueError("release_time must be >= 0.0.")

        self.text: str = ""
        self.dwell_time = float(dwell_time)
        self.release_time = float(release_time)
        self.temporal_filter = TemporalPredictionFilter(
            window_size=window_size,
            min_votes=min_votes,
            confidence_threshold=confidence_threshold,
        )

        self._candidate_label: str | None = None
        self._candidate_since: float | None = None
        self._locked_label: str | None = None
        self._last_absent_since: float | None = None

    def configure(
        self,
        dwell_time: float | None = None,
        confidence_threshold: float | None = None,
        window_size: int | None = None,
    ) -> None:
        """Apply UI control changes without erasing the current sentence."""
        if dwell_time is not None:
            self.dwell_time = max(0.0, float(dwell_time))
        if window_size is not None:
            min_votes = max(1, (int(window_size) // 2) + 1)
            self.temporal_filter.configure(
                window_size=int(window_size),
                min_votes=min_votes,
                confidence_threshold=confidence_threshold,
            )
        elif confidence_threshold is not None:
            self.temporal_filter.configure(confidence_threshold=confidence_threshold)

    def apply_token(self, label: str | None) -> str | None:
        """Apply a confirmed ASL token to the sentence buffer immediately.

        Args:
            label: Predicted label (letter, ``'space'``, ``'del'``, or ``'nothing'``).

        Returns:
            Human-readable action string describing what changed, or ``None``.
        """
        if label is None:
            return None

        cleaned = str(label).strip()
        lowered = cleaned.lower()

        if not cleaned or lowered == "nothing":
            return None
        if lowered == "space":
            self.text += " "
            return "Added space"
        if lowered in {"del", "delete", "backspace"}:
            if not self.text:
                return "Delete ignored (sentence is empty)"
            self.text = self.text[:-1]
            return "Deleted last character"

        self.text += cleaned
        return f"Added '{cleaned}'"

    def add_space(self) -> str:
        """Append a literal space character manually."""
        self.apply_token("space")
        return self.text

    def delete_last(self) -> str:
        """Delete the last character manually."""
        self.apply_token("del")
        return self.text

    def clear(self) -> str:
        """Clear the entire sentence and reset streaming dwell timers."""
        self.text = ""
        self.reset_tracking()
        return self.text

    def reset_tracking(self) -> None:
        """Reset temporal smoothing, dwell timer, and anti-repeat lock."""
        self.temporal_filter.reset()
        self._candidate_label = None
        self._candidate_since = None
        self._locked_label = None
        self._last_absent_since = None

    def process_prediction(
        self,
        label: str | None,
        confidence: float | None = None,
        timestamp: float | None = None,
    ) -> SentenceUpdateResult:
        """Process one streaming prediction with smoothing, Dwell Time, and anti-repeat.

        A character/command is committed only after the temporally smoothed label
        remains unchanged for ``dwell_time`` seconds. Once committed, the same
        label is locked until the user switches to a different stable sign or
        releases the sign (no hand / low confidence) for ``release_time`` seconds.
        """
        now = time.monotonic() if timestamp is None else float(timestamp)
        smoothed = self.temporal_filter.update(label, confidence=confidence)

        if smoothed is None or smoothed.strip().lower() == "nothing":
            self._candidate_label = None
            self._candidate_since = None
            if self._locked_label is not None:
                if self._last_absent_since is None:
                    self._last_absent_since = now
                elif (now - self._last_absent_since) >= self.release_time:
                    self._locked_label = None
                    self._last_absent_since = None

            status = (
                "No hand detected — waiting for sign..."
                if label is None
                else "Stabilizing prediction..."
            )
            return SentenceUpdateResult(
                text=self.text,
                raw_label=label,
                smoothed_label=None,
                dwell_progress=0.0,
                committed_label=None,
                committed_action=None,
                status_message=status,
            )

        self._last_absent_since = None

        # Anti-repeat lock: keep locked until the sign changes or is released.
        if self._locked_label == smoothed:
            return SentenceUpdateResult(
                text=self.text,
                raw_label=label,
                smoothed_label=smoothed,
                dwell_progress=1.0,
                committed_label=None,
                committed_action=None,
                status_message=(
                    f"Locked '{smoothed}' to prevent repeat — change sign or lower hand."
                ),
            )

        # Switching to a different sign clears any previous lock.
        if self._locked_label is not None and self._locked_label != smoothed:
            self._locked_label = None

        if self._candidate_label != smoothed:
            self._candidate_label = smoothed
            self._candidate_since = now

        elapsed = 0.0 if self._candidate_since is None else max(0.0, now - self._candidate_since)
        progress = 1.0 if self.dwell_time == 0.0 else min(1.0, elapsed / self.dwell_time)

        if elapsed >= self.dwell_time:
            action = self.apply_token(smoothed)
            self._locked_label = smoothed
            self._candidate_label = None
            self._candidate_since = None
            return SentenceUpdateResult(
                text=self.text,
                raw_label=label,
                smoothed_label=smoothed,
                dwell_progress=1.0,
                committed_label=smoothed,
                committed_action=action,
                status_message=f"Confirmed: {action}",
            )

        return SentenceUpdateResult(
            text=self.text,
            raw_label=label,
            smoothed_label=smoothed,
            dwell_progress=progress,
            committed_label=None,
            committed_action=None,
            status_message=f"Hold '{smoothed}' steady ({progress:.0%})",
        )
