
import queue
import pygame

from combo_mode import (
    ComboGame,
    VALID_GESTURES,
    BASE_SCORE,
    NOTE_GRACE_MS,
    CORRECT_COLOR,
    WRONG_COLOR,
    WAIT_COLOR,
    BLUE,
    WHITE,
    MUTED
)

from sequence_mode import LABELS, WIDTH

# ==========================================
# Motion Beat V0.10.4
# Continuous Gesture Mode
# ESP32 Firmware V0.9.1
# ==========================================

CONFIDENCE_THRESHOLD = 50.0

POLL_INTERVAL_MS = 100

# No gesture lock.
# No cooldown.
# No idle requirement.
# No FSM scoring requirement.


class ContinuousGame(ComboGame):

    def __init__(self):

        super().__init__()

        self.input_mode = "ESP32"

        self.reset_continuous_state()

        pygame.display.set_caption(
            "Motion Beat V0.10.4 - Continuous"
        )

    # ======================================
    # Reset continuous recognition
    # ======================================

    def reset_continuous_state(self):

        self.last_poll_ms = -10000

        self.live_samples = 0
        self.live_events = 0
        self.fsm_events = 0

        self.active_gesture = "-"
        self.active_confidence = 0.0

        self.live_status = "WAITING"

    # ======================================
    # Start game
    # ======================================

    def start_game(self):

        super().start_game()

        self.reset_continuous_state()

        print()
        print("=" * 55)
        print("Motion Beat V0.10.4")
        print("Continuous Gesture Mode")
        print("Confidence:", CONFIDENCE_THRESHOLD)
        print("Gesture lock: OFF")
        print("Cooldown: OFF")
        print("Idle requirement: OFF")
        print("Wrong gesture penalty: OFF")
        print("FSM scoring: OFF")
        print("Early gesture: ON")
        print("=" * 55)

    # ======================================
    # Normalize gesture
    # ======================================

    def normalize_gesture(self, value):

        mapping = {
            "vertical": "Vertical",
            "horizontal": "Horizontal",
            "circle": "Circle",
            "idle": "Idle",
            "unknown": "Unknown"
        }

        return mapping.get(
            str(value).strip().lower(),
            "Unknown"
        )

    # ======================================
    # Read confidence
    # ======================================

    def get_confidence(self):

        try:

            value = float(
                self.serial.confidence
            )

            return max(
                0.0,
                min(100.0, value)
            )

        except (TypeError, ValueError):

            return 0.0

    # ======================================
    # Continuous gesture judgment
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

        gesture = self.normalize_gesture(
            gesture
        )

        if gesture not in VALID_GESTURES:
            return

        # Skip expired notes.
        # Only MISS resets the combo.

        self.expire_notes()

        note = self.current_note()

        if note is None:

            self.live_status = "ALL COMPLETE"

            return

        song_ms = self.song_time()

        # Early gestures are allowed.
        # A note can score as soon as
        # it appears on screen.

        if not self.note_available(
            note,
            song_ms
        ):

            self.live_status = "WAIT FOR NOTE"

            return

        expected = note["gesture"]

        # Wrong gestures do not consume
        # the note or reset the combo.

        if gesture != expected:

            self.live_status = "WAIT FOR MATCH"

            return

        # Prevent duplicate note scoring.

        if note["status"] != "pending":

            return

        # ==================================
        # Correct gesture
        # ==================================

        note["status"] = "correct"

        self.correct_count += 1

        self.score += BASE_SCORE

        self.combo += 1

        self.max_combo = max(
            self.max_combo,
            self.combo
        )

        self.note_index += 1

        self.received_count += 1

        self.live_events += 1

        self.last_gesture = gesture

        self.last_reason = "CORRECT"

        self.live_status = "MATCHED"

        lane = LABELS.index(gesture)

        self.lane_flash[lane] = (
            self.now() + 200
        )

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

        print(
            f"[CONTINUOUS HIT] "
            f"Gesture={gesture} | "
            f"Score={self.score} | "
            f"Combo={self.combo}"
        )

        self.finish_combo_if_complete()

    # ======================================
    # Continuous AI processing
    # ======================================

    def process_continuous_ai(self):

        if self.input_mode != "ESP32":
            return

        if self.state != "playing":
            return

        if not self.serial.connected:

            self.active_gesture = "-"

            self.live_status = "OFFLINE"

            return

        now_ms = pygame.time.get_ticks()

        if (
            now_ms - self.last_poll_ms
            < POLL_INTERVAL_MS
        ):

            return

        self.last_poll_ms = now_ms

        self.live_samples += 1

        raw = self.normalize_gesture(
            self.serial.raw
        )

        output = self.normalize_gesture(
            self.serial.output
        )

        confidence = self.get_confidence()

        self.active_confidence = confidence

        # Use the latest raw prediction.
        # Confidence belongs to raw prediction.
        # No need to wait for stabilized output.

        if raw not in VALID_GESTURES:

            self.active_gesture = raw

            self.live_status = "WAITING FOR AI"

            return

        if confidence < CONFIDENCE_THRESHOLD:

            self.active_gesture = raw

            self.live_status = "LOW CONFIDENCE"

            return

        self.active_gesture = raw

        self.live_status = "AI ACTIVE"

        # ==================================
        # No lock.
        # No cooldown.
        # No rearm.
        # No requirement to stop moving.
        # ==================================

        self.judge(
            raw,
            latency="",
            confidence=confidence / 100.0
        )

    # ======================================
    # Serial event processing
    # ======================================

    def process_serial(self):

        while True:

            try:

                event = (
                    self.serial.events.get_nowait()
                )

            except queue.Empty:

                break

            event_type = event.get(
                "type",
                ""
            )

            # Keep the physical pause button.

            if event_type == "pause":

                if self.state in (
                    "playing",
                    "paused"
                ):

                    self.toggle_pause()

                    self.last_poll_ms = (
                        pygame.time.get_ticks()
                    )

                continue

            # Count FSM events for reference.
            # Do not use FSM events for scoring.

            if event_type == "gesture":

                self.fsm_events += 1

                continue

        self.process_continuous_ai()

    # ======================================
    # Accuracy
    # ======================================

    def accuracy(self):

        total = (
            self.correct_count
            + self.miss
        )

        if total == 0:

            return 0.0

        return (
            self.correct_count / total
        ) * 100.0

    # ======================================
    # Menu
    # ======================================

    def draw_menu(self):

        super().draw_menu()

        self.panel(
            100, 385, 900, 255
        )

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
            "CONTINUOUS GESTURE MODE",
            125,
            485,
            BLUE
        )

        self.text(
            "Keep moving to hit matching notes",
            125,
            520,
            CORRECT_COLOR
        )

        self.text(
            "No stop / No lock / Early input OK",
            125,
            555,
            WAIT_COLOR
        )

        self.text(
            "Only MISS resets combo",
            125,
            590,
            MUTED
        )

    # ======================================
    # Game screen
    # ======================================

    def draw_game(self):

        super().draw_game()

        # Replace right-side AI panel.

        self.panel(
            815, 135, 265, 555
        )

        self.text(
            "CONTINUOUS AI",
            835,
            155,
            BLUE
        )

        self.text(
            self.input_mode,
            835,
            190
        )

        self.text(
            "CONNECTED"
            if self.serial.connected
            else "OFFLINE",
            835,
            225,
            CORRECT_COLOR
            if self.serial.connected
            else WRONG_COLOR
        )

        self.text(
            f"Raw: {self.serial.raw}",
            835,
            260,
            WHITE,
            self.small
        )

        self.text(
            f"Output: {self.serial.output}",
            835,
            290,
            WHITE,
            self.small
        )

        confidence = self.get_confidence()

        self.text(
            f"Conf: {confidence:.1f}%",
            835,
            325,
            CORRECT_COLOR
            if confidence >= CONFIDENCE_THRESHOLD
            else WAIT_COLOR
        )

        self.text(
            "ACTIVE GESTURE",
            835,
            365,
            MUTED,
            self.small
        )

        self.text(
            self.active_gesture.upper(),
            835,
            395,
            BLUE,
            self.font
        )

        self.text(
            f"Hits: {self.live_events}",
            835,
            435,
            CORRECT_COLOR
        )

        self.text(
            f"FSM Events: {self.fsm_events}",
            835,
            470,
            MUTED,
            self.small
        )

        self.text(
            self.live_status,
            835,
            505,
            BLUE,
            self.small
        )

        self.text(
            "GESTURE LOCK: OFF",
            835,
            545,
            CORRECT_COLOR,
            self.small
        )

        self.text(
            "EARLY INPUT: ON",
            835,
            575,
            CORRECT_COLOR,
            self.small
        )

        self.text(
            "NO STOP REQUIRED",
            835,
            605,
            CORRECT_COLOR,
            self.small
        )

        self.text(
            "ONLY MISS RESETS",
            835,
            635,
            WAIT_COLOR,
            self.small
        )

    # ======================================
    # Results screen
    # ======================================

    def draw_results(self):

        super().draw_results()


# ==========================================
# Entry point
# ==========================================

if __name__ == "__main__":

    game = ContinuousGame()

    game.run()
