
import pygame

from sequence_mode import (
    SequenceGame,
    LABELS,
    WIDTH,
    SONG_DURATION,
    CORRECT_COLOR,
    WRONG_COLOR,
    WAIT_COLOR,
    BLUE,
    WHITE,
    MUTED
)

# ==========================================
# Motion Beat V0.10.2
# Gesture Sequence + Combo Bonus
# Firmware: V0.9.1
# ==========================================

# Basic score for each correct gesture.
BASE_SCORE = 1000

# Extra score per combo.
COMBO_BONUS = 100

# Allow late AI recognition.
NOTE_GRACE_MS = 2000

# Extra waiting time after music ends.
END_GRACE_MS = 3000

VALID_GESTURES = (
    "Vertical",
    "Horizontal",
    "Circle"
)


class ComboGame(SequenceGame):

    def __init__(self):

        super().__init__()

        self.total_bonus = 0
        self.last_bonus = 0
        self.bonus_until = 0
        self.finished = False

        self.input_mode = "ESP32"

        pygame.display.set_caption(
            "Motion Beat V0.10.2 - Combo Mode"
        )

    # ======================================
    # Reset all scores
    # ======================================

    def start_game(self):

        super().start_game()

        self.score = 0
        self.combo = 0
        self.max_combo = 0

        self.correct_count = 0
        self.wrong_count = 0
        self.ignored_count = 0

        self.miss = 0
        self.note_index = 0

        self.total_bonus = 0
        self.last_bonus = 0
        self.bonus_until = 0

        self.finished = False

        self.last_gesture = "-"
        self.last_reason = "READY"

        print()
        print("=" * 55)
        print("Motion Beat V0.10.2")
        print("Combo Mode")
        print("Base score:", BASE_SCORE)
        print("Combo bonus:", COMBO_BONUS)
        print("Note grace:", NOTE_GRACE_MS, "ms")
        print("=" * 55)

    # ======================================
    # Combo settlement
    # ======================================

    def settle_combo(self):

        old_combo = self.combo

        if old_combo <= 0:
            return 0

        bonus = old_combo * COMBO_BONUS

        self.score += bonus
        self.total_bonus += bonus

        self.last_bonus = bonus
        self.bonus_until = self.now() + 1800

        self.combo = 0

        print(
            f"[COMBO BONUS] "
            f"Combo={old_combo} | "
            f"Bonus=+{bonus} | "
            f"Total score={self.score}"
        )

        return bonus

    # ======================================
    # Accuracy
    # ======================================

    def accuracy(self):

        total = (
            self.correct_count
            + self.wrong_count
            + self.miss
        )

        if total == 0:
            return 0.0

        return (
            self.correct_count / total
        ) * 100.0

    # ======================================
    # Log extra score information
    # ======================================

    def record_event(
        self,
        gesture,
        expected,
        result,
        latency=0,
        confidence=0
    ):

        super().record_event(
            gesture,
            expected,
            result,
            latency,
            confidence
        )

        self.event_logs[-1].update({
            "total_bonus": self.total_bonus,
            "max_combo": self.max_combo,
            "correct_count": self.correct_count,
            "wrong_count": self.wrong_count,
            "miss_count": self.miss
        })

    # ======================================
    # Finish all notes
    # ======================================

    def finish_combo_if_complete(self):

        if self.note_index < len(self.notes):
            return

        if self.finished:
            return

        bonus = self.settle_combo()

        self.finished = True

        if bonus > 0:

            self.record_event(
                "-",
                "-",
                "FINAL_COMBO_BONUS"
            )

    # ======================================
    # Skip expired notes
    # ======================================

    def expire_notes(self):

        if self.state != "playing":
            return

        song_ms = self.song_time()

        while self.note_index < len(self.notes):

            note = self.current_note()

            deadline = (
                self.note_time(note)
                + NOTE_GRACE_MS
            )

            if song_ms <= deadline:
                break

            expected = note["gesture"]

            note["status"] = "miss"

            self.miss += 1
            self.note_index += 1

            bonus = self.settle_combo()

            self.last_reason = "MISS"

            if bonus > 0:

                self.show_feedback(
                    f"MISS | BONUS +{bonus}",
                    WAIT_COLOR
                )

            else:

                self.show_feedback(
                    "MISS",
                    WRONG_COLOR
                )

            self.record_event(
                "-",
                expected,
                "MISS"
            )

        self.finish_combo_if_complete()

    # ======================================
    # Gesture judgment
    # ======================================

    def judge(
        self,
        gesture,
        hit_time=None,
        latency=0,
        confidence=0
    ):

        if self.state != "playing":
            return

        if gesture not in VALID_GESTURES:
            return

        self.received_count += 1
        self.last_gesture = gesture

        # Remove expired notes first.
        self.expire_notes()

        note = self.current_note()

        if note is None:

            self.last_reason = "ALL COMPLETE"
            return

        expected = note["gesture"]
        song_ms = self.song_time()

        # Do not accept notes that have
        # not appeared on screen yet.
        if not self.note_available(
            note,
            song_ms
        ):

            self.ignored_count += 1
            self.last_reason = "TOO EARLY"

            self.show_feedback(
                "WAIT FOR NOTE",
                WAIT_COLOR
            )

            self.record_event(
                gesture,
                expected,
                "TOO_EARLY",
                latency,
                confidence
            )

            return

        lane = LABELS.index(gesture)

        self.lane_flash[lane] = (
            self.now() + 200
        )

        # ==================================
        # Correct gesture
        # ==================================

        if gesture == expected:

            note["status"] = "correct"

            self.correct_count += 1
            self.score += BASE_SCORE

            self.combo += 1

            self.max_combo = max(
                self.max_combo,
                self.combo
            )

            self.note_index += 1

            self.last_reason = "CORRECT"

            self.show_feedback(
                f"CORRECT +{BASE_SCORE}",
                CORRECT_COLOR
            )

            self.record_event(
                gesture,
                expected,
                "CORRECT",
                latency,
                confidence
            )

        # ==================================
        # Wrong gesture
        # ==================================

        else:

            note["status"] = "wrong"

            self.wrong_count += 1

            # Skip current note immediately.
            self.note_index += 1

            # Settle combo once, then reset.
            bonus = self.settle_combo()

            self.last_reason = "WRONG / SKIP"

            if bonus > 0:

                self.show_feedback(
                    f"WRONG | BONUS +{bonus}",
                    WAIT_COLOR
                )

            else:

                self.show_feedback(
                    "WRONG / SKIP",
                    WRONG_COLOR
                )

            self.record_event(
                gesture,
                expected,
                "WRONG",
                latency,
                confidence
            )

        self.finish_combo_if_complete()

    # ======================================
    # Automatic miss update
    # ======================================

    def update_misses(self):

        if self.state != "playing":
            return

        self.expire_notes()

        if pygame.mixer.music.get_busy():
            return

        song_ms = self.song_time()

        if song_ms < (
            SONG_DURATION + END_GRACE_MS
        ):
            return

        # Mark remaining notes as missed.
        while self.note_index < len(self.notes):

            note = self.current_note()
            expected = note["gesture"]

            note["status"] = "miss"

            self.miss += 1
            self.note_index += 1

            self.settle_combo()

            self.record_event(
                "-",
                expected,
                "END_MISS"
            )

        self.finish_combo_if_complete()

        self.save_log()

    # ======================================
    # Menu overlay
    # ======================================

    def draw_menu(self):

        super().draw_menu()

        # Replace previous rule panel.
        self.panel(100, 385, 900, 255)

        connected = self.serial.connected

        self.text(
            "ESP32: CONNECTED"
            if connected
            else "ESP32: DISCONNECTED",
            125,
            405,
            CORRECT_COLOR
            if connected
            else WRONG_COLOR
        )

        self.text(
            f"[TAB] Input: {self.input_mode}",
            125,
            445
        )

        self.text(
            "Correct: +1000 / Combo +1",
            125,
            485,
            CORRECT_COLOR
        )

        self.text(
            "Wrong or Miss: Skip current note",
            125,
            520,
            WRONG_COLOR
        )

        self.text(
            "Combo ends: Bonus = Combo x 100",
            125,
            555,
            WAIT_COLOR
        )

        self.text(
            f"Note grace: {NOTE_GRACE_MS} ms",
            125,
            590,
            BLUE
        )

    # ======================================
    # Game overlay
    # ======================================

    def draw_game(self):

        super().draw_game()

        # Additional score information.
        self.panel(20, 580, 260, 115)

        self.text(
            f"BONUS: {self.total_bonus}",
            40,
            595,
            WAIT_COLOR
        )

        self.text(
            f"MISS: {self.miss}",
            40,
            630,
            WRONG_COLOR
        )

        self.text(
            f"GRACE: {NOTE_GRACE_MS} ms",
            40,
            665,
            MUTED,
            self.small
        )

        # Show combo bonus temporarily.
        if self.now() < self.bonus_until:

            self.text(
                f"COMBO BONUS +{self.last_bonus}",
                WIDTH // 2,
                365,
                WAIT_COLOR,
                self.font,
                True
            )

        # Remaining time of current note.
        target = self.current_note()

        if target is not None:

            song_ms = self.song_time()

            if self.note_available(
                target,
                song_ms
            ):

                deadline = (
                    self.note_time(target)
                    + NOTE_GRACE_MS
                )

                remaining = max(
                    0,
                    deadline - song_ms
                )

                self.text(
                    f"TIME LEFT: {remaining / 1000:.1f}s",
                    WIDTH // 2,
                    575,
                    WAIT_COLOR,
                    self.small,
                    True
                )

    # ======================================
    # Final results
    # ======================================

    def draw_results(self):

        # Prevent losing the final combo.
        if self.combo > 0:

            self.settle_combo()

            self.record_event(
                "-",
                "-",
                "FINAL_COMBO_BONUS"
            )

        self.save_log()

        self.text(
            "TRACK COMPLETE",
            WIDTH // 2,
            75,
            BLUE,
            self.title_font,
            True
        )

        self.panel(
            210, 135, 680, 550
        )

        self.text(
            f"{self.score:07d}",
            WIDTH // 2,
            190,
            WHITE,
            self.title_font,
            True
        )

        items = [
            (
                "BASE SCORE",
                self.correct_count * BASE_SCORE,
                WHITE
            ),
            (
                "COMBO BONUS",
                self.total_bonus,
                WAIT_COLOR
            ),
            (
                "CORRECT",
                self.correct_count,
                CORRECT_COLOR
            ),
            (
                "WRONG",
                self.wrong_count,
                WRONG_COLOR
            ),
            (
                "MISS",
                self.miss,
                WRONG_COLOR
            ),
            (
                "MAX COMBO",
                self.max_combo,
                BLUE
            ),
            (
                "ACCURACY",
                f"{self.accuracy():.2f}%",
                WHITE
            ),
            (
                "CHART COMPLETION",
                f"{self.completion():.2f}%",
                CORRECT_COLOR
            )
        ]

        for i, (
            name,
            value,
            color
        ) in enumerate(items):

            y = 265 + i * 48

            self.text(
                name,
                250,
                y,
                color
            )

            self.text(
                value,
                735,
                y,
                color
            )

        self.text(
            "R - Restart | ENTER - Menu",
            WIDTH // 2,
            720,
            WHITE,
            self.font,
            True
        )


# ==========================================
# Entry point
# ==========================================

if __name__ == "__main__":

    game = ComboGame()

    game.run()

