import csv
import queue
from datetime import datetime

import pygame

from main import (
    MotionBeat,
    LABELS,
    COLORS,
    DIFFICULTIES,
    KEY_MAP,
    WIDTH,
    HEIGHT,
    LANE_X,
    LANE_WIDTH,
    LANE_TOP,
    HIT_Y,
    APPROACH_MS,
    SONG_DURATION,
    WHITE,
    MUTED,
    ROOT
)

# ==========================================
# Motion Beat V0.10.1
# Gesture Sequence Mode
# ESP32 Firmware V0.9.1
# ==========================================

LOG_DIR = ROOT / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

CORRECT_COLOR = (55, 225, 150)
WRONG_COLOR = (255, 85, 105)
WAIT_COLOR = (255, 205, 65)
BLUE = (100, 195, 255)

# Allow gesture input when the note
# becomes visible on screen.
VISIBLE_LEAD_MS = APPROACH_MS

# Extra time after the music finishes.
END_GRACE_MS = 3000


class SequenceGame(MotionBeat):

    def __init__(self):

        super().__init__()

        pygame.display.set_caption(
            "Motion Beat V0.10.1 - Sequence Mode"
        )

        # ESP32 mode by default.
        self.input_mode = "ESP32"

        self.note_index = 0

        self.correct_count = 0
        self.wrong_count = 0
        self.ignored_count = 0

        self.received_count = 0

        self.last_gesture = "-"
        self.last_reason = "WAITING"

        self.event_logs = []
        self.log_saved = False

        self.session_id = ""

    # ======================================
    # Start game
    # ======================================

    def start_game(self):

        self.save_log()

        super().start_game()

        self.note_index = 0

        self.correct_count = 0
        self.wrong_count = 0
        self.ignored_count = 0

        self.received_count = 0

        self.last_gesture = "-"
        self.last_reason = "WAITING"

        self.event_logs = []
        self.log_saved = False

        self.session_id = datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )

        print()
        print("=" * 55)
        print("Motion Beat V0.10.1")
        print("Gesture Sequence Mode")
        print("Difficulty:", DIFFICULTIES[self.difficulty])
        print("Input:", self.input_mode)
        print("Total notes:", len(self.notes))
        print("Timing restriction: DISABLED")
        print("=" * 55)

    # ======================================
    # Accuracy
    # ======================================

    def accuracy(self):

        total = (
            self.correct_count
            + self.wrong_count
        )

        if total == 0:
            return 0.0

        return (
            self.correct_count / total
        ) * 100.0

    def completion(self):

        if not self.notes:
            return 0.0

        return (
            self.correct_count
            / len(self.notes)
        ) * 100.0

    # ======================================
    # Current target
    # ======================================

    def current_note(self):

        if self.note_index >= len(self.notes):
            return None

        return self.notes[self.note_index]

    def note_available(self, note, song_ms):

        appear_time = (
            self.note_time(note)
            - VISIBLE_LEAD_MS
        )

        return song_ms >= appear_time

    # ======================================
    # Event logging
    # ======================================

    def record_event(
        self,
        gesture,
        expected,
        result,
        latency=0,
        confidence=0
    ):

        row = {
            "song_ms": round(self.song_time(), 2),
            "gesture": gesture,
            "expected": expected,
            "result": result,
            "latency_ms": latency,
            "confidence": confidence,
            "note_index": self.note_index,
            "score": self.score,
            "combo": self.combo,
            "accuracy": round(self.accuracy(), 2)
        }

        self.event_logs.append(row)

        print(
            f"[{result}] "
            f"Gesture={gesture} | "
            f"Expected={expected} | "
            f"Latency={latency}ms | "
            f"Combo={self.combo} | "
            f"Score={self.score}"
        )

    def save_log(self):

        if not self.event_logs:
            return

        if self.log_saved:
            return

        path = LOG_DIR / (
            f"sequence_{self.session_id}.csv"
        )

        with path.open(
            "w",
            newline="",
            encoding="utf-8-sig"
        ) as f:

            writer = csv.DictWriter(
                f,
                fieldnames=list(
                    self.event_logs[0].keys()
                )
            )

            writer.writeheader()
            writer.writerows(self.event_logs)

        self.log_saved = True

        print("Log saved:", path)

    # ======================================
    # Sequence judgment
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

        if gesture not in LABELS:
            return

        self.received_count += 1
        self.last_gesture = gesture

        note = self.current_note()

        if note is None:

            self.last_reason = "ALL COMPLETE"

            return

        expected = note["gesture"]

        song_ms = self.song_time()

        # Ignore input before the target appears.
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

        # Correct gesture.
        if gesture == expected:

            note["status"] = "correct"

            self.correct_count += 1

            self.score += 1000

            self.combo += 1

            self.max_combo = max(
                self.max_combo,
                self.combo
            )

            self.note_index += 1

            self.last_reason = "CORRECT"

            self.show_feedback(
                "CORRECT",
                CORRECT_COLOR
            )

            self.record_event(
                gesture,
                expected,
                "CORRECT",
                latency,
                confidence
            )

        # Wrong gesture.
        else:

            self.wrong_count += 1

            self.combo = 0

            self.last_reason = "WRONG"

            self.show_feedback(
                "WRONG GESTURE",
                WRONG_COLOR
            )

            self.record_event(
                gesture,
                expected,
                "WRONG",
                latency,
                confidence
            )

            # Do not advance the note index.
            # Player can retry the same target.

    # ======================================
    # ESP32 serial processing
    # ======================================

    def process_serial(self):

        while True:

            try:

                event = (
                    self.serial.events.get_nowait()
                )

            except queue.Empty:
                break

            # Physical pause button.
            if event["type"] == "pause":

                if self.state in (
                    "playing",
                    "paused"
                ):

                    self.toggle_pause()

                continue

            if self.input_mode != "ESP32":
                continue

            if self.state != "playing":
                continue

            if event["type"] != "gesture":
                continue

            event_key = (
                event["id"],
                event["confirm"]
            )

            # Prevent duplicate scoring.
            if event_key in self.seen_events:
                continue

            self.seen_events.add(event_key)

            received = event["received"]

            latency = event["latency"]

            estimated_onset = (
                received - latency
            )

            # Ignore stale gestures from
            # before game start or resume.
            if estimated_onset < self.resume_time:

                self.ignored_count += 1

                self.last_reason = "STALE EVENT"

                self.record_event(
                    event["gesture"],
                    "-",
                    "STALE_EVENT",
                    latency,
                    event["confidence"]
                )

                continue

            # IMPORTANT:
            # No AI latency rejection.
            # No Perfect / Good timing window.
            # No timing compensation for scoring.

            self.judge(
                event["gesture"],
                latency=latency,
                confidence=event["confidence"]
            )

    # ======================================
    # End of song
    # ======================================

    def update_misses(self):

        # Notes do not expire during the song.

        song_ms = self.song_time()

        if pygame.mixer.music.get_busy():
            return

        if song_ms < (
            SONG_DURATION + END_GRACE_MS
        ):
            return

        # Only count unfinished notes
        # when the song is over.
        for note in self.notes:

            if note["status"] == "pending":

                note["status"] = "miss"

                self.miss += 1

        self.save_log()

    # ======================================
    # Menu
    # ======================================

    def draw_menu(self):

        self.text(
            "MOTION BEAT",
            WIDTH // 2,
            75,
            BLUE,
            self.title_font,
            True
        )

        self.text(
            "GESTURE SEQUENCE MODE",
            WIDTH // 2,
            135,
            CORRECT_COLOR,
            self.font,
            True
        )

        self.panel(100, 175, 900, 85)

        self.text(
            "MOTION BEAT 01",
            125,
            190
        )

        self.text(
            "143.55 BPM | Original MP3",
            125,
            225,
            MUTED
        )

        for i, name in enumerate(
            DIFFICULTIES
        ):

            x = 100 + i * 305

            rect = (
                x, 280, 290, 80
            )

            pygame.draw.rect(
                self.screen,
                (20, 28, 43),
                rect,
                border_radius=10
            )

            if self.difficulty == i:

                pygame.draw.rect(
                    self.screen,
                    COLORS[i],
                    rect,
                    width=3,
                    border_radius=10
                )

            self.text(
                f"[{i + 1}] {name}",
                x + 145,
                320,
                COLORS[i],
                self.font,
                True
            )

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
            "Follow the gesture sequence.",
            125,
            485
        )

        self.text(
            "Correct gesture = +1000 / Combo +1",
            125,
            520,
            CORRECT_COLOR
        )

        self.text(
            "Wrong gesture = Retry / Combo reset",
            125,
            555,
            WRONG_COLOR
        )

        self.text(
            "AI latency restriction: OFF",
            125,
            590,
            BLUE
        )

        self.text(
            "[ENTER] START GAME",
            WIDTH // 2,
            690,
            BLUE,
            self.large,
            True
        )

        self.text(
            "A / S / D | Physical Button: Pause",
            WIDTH // 2,
            735,
            MUTED,
            self.small,
            True
        )

    # ======================================
    # Draw game
    # ======================================

    def draw_game(self):

        song_ms = self.song_time()

        self.text(
            "MOTION BEAT",
            25,
            20,
            BLUE,
            self.large
        )

        self.text(
            "SEQUENCE MODE",
            30,
            70,
            CORRECT_COLOR
        )

        # Music progress.

        progress = max(
            0,
            min(
                1,
                song_ms / SONG_DURATION
            )
        )

        pygame.draw.rect(
            self.screen,
            (20, 28, 43),
            (310, 95, 480, 7),
            border_radius=3
        )

        pygame.draw.rect(
            self.screen,
            BLUE,
            (
                310,
                95,
                int(480 * progress),
                7
            ),
            border_radius=3
        )

        # Score panel.

        self.panel(
            20, 135, 260, 440
        )

        self.text(
            "SCORE", 40, 155, MUTED
        )

        self.text(
            f"{self.score:07d}",
            40, 185,
            WHITE,
            self.large
        )

        self.text(
            "COMBO", 40, 245, MUTED
        )

        self.text(
            self.combo,
            40, 275,
            BLUE,
            self.large
        )

        self.text(
            f"MAX COMBO: {self.max_combo}",
            40, 335
        )

        self.text(
            f"CORRECT: {self.correct_count}",
            40, 375,
            CORRECT_COLOR
        )

        self.text(
            f"WRONG: {self.wrong_count}",
            40, 410,
            WRONG_COLOR
        )

        self.text(
            f"ACC: {self.accuracy():.1f}%",
            40, 445
        )

        self.text(
            f"NOTES: {self.correct_count}/{len(self.notes)}",
            40, 480
        )

        self.text(
            f"TIME: {song_ms / 1000:.1f}s",
            40, 520,
            MUTED
        )

        # AI panel.

        self.panel(
            815, 135, 265, 440
        )

        self.text(
            "EDGE AI",
            835, 155,
            BLUE
        )

        self.text(
            self.input_mode,
            835, 190
        )

        self.text(
            "CONNECTED"
            if self.serial.connected
            else "OFFLINE",
            835, 225,
            CORRECT_COLOR
            if self.serial.connected
            else WRONG_COLOR
        )

        self.text(
            f"Raw: {self.serial.raw}",
            835, 265,
            WHITE,
            self.small
        )

        self.text(
            f"Output: {self.serial.output}",
            835, 295,
            WHITE,
            self.small
        )

        self.text(
            f"Conf: {self.serial.confidence:.1f}%",
            835, 330
        )

        self.text(
            f"AI: {self.serial.latency} ms",
            835, 365
        )

        self.text(
            f"Events: {self.received_count}",
            835, 400
        )

        self.text(
            f"Last: {self.last_gesture}",
            835, 435,
            WHITE,
            self.small
        )

        self.text(
            self.last_reason,
            835, 470,
            BLUE,
            self.small
        )

        self.text(
            "LATENCY LIMIT: OFF",
            835, 520,
            CORRECT_COLOR,
            self.small
        )

        # Three lanes.

        for lane in range(3):

            x = LANE_X + lane * LANE_WIDTH

            pygame.draw.rect(
                self.screen,
                (18, 25, 40),
                (
                    x + 3,
                    LANE_TOP,
                    LANE_WIDTH - 6,
                    HIT_Y - LANE_TOP + 55
                ),
                border_radius=8
            )

            self.text(
                LABELS[lane].upper(),
                x + LANE_WIDTH // 2,
                118,
                COLORS[lane],
                self.small,
                True
            )

            receptor = (
                x + 15,
                HIT_Y - 18,
                LANE_WIDTH - 30,
                36
            )

            pygame.draw.rect(
                self.screen,
                COLORS[lane],
                receptor,
                width=(
                    0 if self.now()
                    < self.lane_flash[lane]
                    else 3
                ),
                border_radius=8
            )

            self.text(
                ["A", "S", "D"][lane],
                x + LANE_WIDTH // 2,
                675,
                COLORS[lane],
                self.large,
                True
            )

        # Current target.

        target = self.current_note()

        # Draw upcoming notes.
        # The current target remains visible
        # until the correct gesture is received.

        speed = (
            HIT_Y - LANE_TOP
        ) / APPROACH_MS

        for i in range(
            self.note_index,
            len(self.notes)
        ):

            note = self.notes[i]

            if note["status"] != "pending":
                continue

            delta = (
                self.note_time(note)
                - song_ms
            )

            if delta > APPROACH_MS:
                break

            is_target = (
                i == self.note_index
            )

            # Old queued notes are represented
            # by the sequence queue below.
            if not is_target and delta < 0:
                continue

            y = HIT_Y - delta * speed

            # Never let the current target
            # disappear below the hit line.
            y = min(HIT_Y, y)

            if y < LANE_TOP - 20:
                continue

            lane = note["lane"]

            x = (
                LANE_X
                + lane * LANE_WIDTH
            )

            rect = (
                x + 15,
                int(y) - 15,
                LANE_WIDTH - 30,
                30
            )

            pygame.draw.rect(
                self.screen,
                COLORS[lane],
                rect,
                border_radius=7
            )

            if is_target:

                pygame.draw.rect(
                    self.screen,
                    WHITE,
                    (
                        x + 10,
                        int(y) - 20,
                        LANE_WIDTH - 20,
                        40
                    ),
                    width=3,
                    border_radius=9
                )

                self.text(
                    "NOW",
                    x + LANE_WIDTH // 2,
                    int(y),
                    (10, 14, 24),
                    self.small,
                    True
                )

        # Current required gesture.

        self.panel(
            310, 395, 480, 105
        )

        if target is None:

            self.text(
                "ALL NOTES COMPLETE",
                WIDTH // 2,
                445,
                CORRECT_COLOR,
                self.font,
                True
            )

        elif self.note_available(
            target,
            song_ms
        ):

            self.text(
                "DO THIS GESTURE",
                WIDTH // 2,
                415,
                MUTED,
                self.small,
                True
            )

            self.text(
                target["gesture"].upper(),
                WIDTH // 2,
                460,
                COLORS[target["lane"]],
                self.large,
                True
            )

        else:

            self.text(
                "WAIT FOR NEXT NOTE",
                WIDTH // 2,
                445,
                WAIT_COLOR,
                self.font,
                True
            )

        # Upcoming gesture queue.

        visible_notes = []

        for note in self.notes[
            self.note_index:
        ]:

            if not self.note_available(
                note,
                song_ms
            ):
                break

            visible_notes.append(note)

        self.text(
            f"Pending gestures: {len(visible_notes)}",
            WIDTH // 2,
            515,
            MUTED,
            self.small,
            True
        )

        for i, note in enumerate(
            visible_notes[:5]
        ):

            x = 355 + i * 80

            pygame.draw.rect(
                self.screen,
                COLORS[note["lane"]],
                (x, 535, 65, 25),
                border_radius=5
            )

            self.text(
                ["V", "H", "C"][note["lane"]],
                x + 32,
                547,
                (10, 14, 24),
                self.small,
                True
            )

        # Feedback.

        if self.now() < self.feedback_until:

            self.text(
                self.feedback,
                WIDTH // 2,
                335,
                self.feedback_color,
                self.large,
                True
            )

        self.text(
            "Follow the sequence | Physical Button: Pause",
            WIDTH // 2,
            725,
            MUTED,
            self.small,
            True
        )

    # ======================================
    # Results
    # ======================================

    def draw_results(self):

        self.save_log()

        self.text(
            "TRACK COMPLETE",
            WIDTH // 2,
            85,
            BLUE,
            self.title_font,
            True
        )

        self.panel(
            240, 155, 620, 500
        )

        self.text(
            f"{self.score:07d}",
            WIDTH // 2,
            215,
            WHITE,
            self.title_font,
            True
        )

        items = [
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
                "UNFINISHED",
                self.miss,
                WAIT_COLOR
            ),
            (
                "MAX COMBO",
                self.max_combo,
                BLUE
            ),
            (
                "GESTURE ACCURACY",
                f"{self.accuracy():.2f}%",
                WHITE
            ),
            (
                "CHART COMPLETION",
                f"{self.completion():.2f}%",
                CORRECT_COLOR
            ),
            (
                "IGNORED EVENTS",
                self.ignored_count,
                MUTED
            )
        ]

        for i, (
            name,
            value,
            color
        ) in enumerate(items):

            y = 285 + i * 46

            self.text(
                name,
                275, y,
                color
            )

            self.text(
                value,
                730, y,
                color
            )

        self.text(
            "R - Restart | ENTER - Menu",
            WIDTH // 2,
            700,
            WHITE,
            self.font,
            True
        )

    # ======================================
    # Keyboard controls
    # ======================================

    def handle_key(self, key):

        if key == pygame.K_ESCAPE:

            self.save_log()

        # Retain existing menu, restart,
        # keyboard mode and pause controls.
        super().handle_key(key)

    def return_menu(self):

        self.save_log()

        super().return_menu()

    def run(self):

        try:

            super().run()

        finally:

            self.save_log()


# ==========================================
# Entry point
# ==========================================

if __name__ == "__main__":

    game = SequenceGame()

    game.run()