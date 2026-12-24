
import pygame
import math

from fast_mode import (
    FastGame,
    CONFIDENCE_THRESHOLD
)

from sequence_mode import (
    LABELS,
    COLORS,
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
    BLUE,
    CORRECT_COLOR,
    WRONG_COLOR,
    WAIT_COLOR
)

# ==========================================
# Motion Beat V0.11.4
# Clean UI Edition
# FreeRTOS + Fast Edge AI
# ==========================================

PANEL_COLOR = (18, 25, 40)
DARK_TEXT = (10, 14, 24)

GESTURE_NAMES = [
    "UP / DOWN",
    "LEFT / RIGHT",
    "DRAW CIRCLE"
]

GESTURE_KEYS = ["A", "S", "D"]

GESTURE_SHORT = ["V", "H", "C"]


class CleanGame(FastGame):

    def __init__(self):

        super().__init__()

        pygame.display.set_caption(
            "Motion Beat V0.11.4 - Clean UI"
        )

    # ======================================
    # Menu
    # ======================================

    def draw_menu(self):

        super().draw_menu()

        self.panel(100, 385, 900, 255)

        self.text(
            "MOTION BEAT V0.11.4 - CLEAN UI",
            125, 405, BLUE
        )

        connected = self.serial.connected

        self.text(
            "ESP32: CONNECTED"
            if connected
            else "ESP32: DISCONNECTED",
            125, 445,
            CORRECT_COLOR
            if connected
            else WRONG_COLOR
        )

        self.text(
            f"[TAB] Input: {self.input_mode}",
            125, 480
        )

        self.text(
            "W30 / 600 ms / 10 Hz",
            125, 515,
            CORRECT_COLOR
        )

        self.text(
            "A: Up/Down | S: Left/Right | D: Circle",
            125, 550,
            WHITE
        )

        self.text(
            "Keep moving | Only MISS resets combo",
            125, 590,
            WAIT_COLOR
        )

    # ======================================
    # Gesture instruction arrows
    # ======================================

    def draw_gesture_icon(
        self,
        lane,
        cx,
        cy
    ):

        color = COLORS[lane]

        if lane == 0:

            # Up / Down

            pygame.draw.line(
                self.screen,
                color,
                (cx, cy - 11),
                (cx, cy + 11),
                3
            )

            pygame.draw.lines(
                self.screen,
                color,
                False,
                [
                    (cx - 7, cy - 4),
                    (cx, cy - 11),
                    (cx + 7, cy - 4)
                ],
                3
            )

            pygame.draw.lines(
                self.screen,
                color,
                False,
                [
                    (cx - 7, cy + 4),
                    (cx, cy + 11),
                    (cx + 7, cy + 4)
                ],
                3
            )

        elif lane == 1:

            # Left / Right

            pygame.draw.line(
                self.screen,
                color,
                (cx - 16, cy),
                (cx + 16, cy),
                3
            )

            pygame.draw.lines(
                self.screen,
                color,
                False,
                [
                    (cx - 9, cy - 7),
                    (cx - 16, cy),
                    (cx - 9, cy + 7)
                ],
                3
            )

            pygame.draw.lines(
                self.screen,
                color,
                False,
                [
                    (cx + 9, cy - 7),
                    (cx + 16, cy),
                    (cx + 9, cy + 7)
                ],
                3
            )

        else:

            # Circular motion

            radius = 12

            start_angle = 0.0
            end_angle = math.pi * 1.75

            points = []

            for i in range(31):

                angle = (
                    start_angle
                    + (end_angle - start_angle)
                    * i / 30
                )

                x = cx + radius * math.cos(angle)
                y = cy + radius * math.sin(angle)

                points.append(
                    (int(x), int(y))
                )

            pygame.draw.lines(
                self.screen,
                color,
                False,
                points,
                3
            )

            tip_x, tip_y = points[-1]

            direction = (
                end_angle + math.pi / 2
            )

            arrow_size = 9

            left = (
                int(
                    tip_x - arrow_size
                    * math.cos(direction - 0.5)
                ),
                int(
                    tip_y - arrow_size
                    * math.sin(direction - 0.5)
                )
            )

            right = (
                int(
                    tip_x - arrow_size
                    * math.cos(direction + 0.5)
                ),
                int(
                    tip_y - arrow_size
                    * math.sin(direction + 0.5)
                )
            )

            pygame.draw.lines(
                self.screen,
                color,
                False,
                [
                    left,
                    (tip_x, tip_y),
                    right
                ],
                3
            )

    # ======================================
    # Header and music progress
    # ======================================

    def draw_header(self, song_ms):

        self.text(
            "MOTION BEAT",
            25, 20,
            BLUE,
            self.large
        )

        self.text(
            "FAST EDGE AI MODE",
            30, 70,
            CORRECT_COLOR
        )

        self.text(
            "V0.11.4",
            990, 35,
            MUTED,
            self.small,
            True
        )

        progress = max(
            0.0,
            min(
                1.0,
                song_ms / SONG_DURATION
            )
        )

        pygame.draw.rect(
            self.screen,
            (20, 28, 43),
            (310, 95, 480, 7),
            border_radius=3
        )

        progress_width = int(
            480 * progress
        )

        if progress_width > 0:

            pygame.draw.rect(
                self.screen,
                BLUE,
                (
                    310,
                    95,
                    progress_width,
                    7
                ),
                border_radius=3
            )

    # ======================================
    # Left score panel
    # ======================================

    def draw_score_panel(self, song_ms):

        self.panel(
            20, 135, 260, 440
        )

        self.text(
            "SCORE",
            40, 155,
            MUTED
        )

        self.text(
            f"{self.score:07d}",
            40, 185,
            WHITE,
            self.large
        )

        self.text(
            "COMBO",
            40, 245,
            MUTED
        )

        self.text(
            str(self.combo),
            40, 275,
            BLUE,
            self.large
        )

        self.text(
            f"MAX COMBO: {self.max_combo}",
            40, 335,
            WHITE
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
            40, 445,
            WHITE
        )

        self.text(
            f"NOTES: {self.correct_count}/{len(self.notes)}",
            40, 480,
            WHITE
        )

        self.text(
            f"TIME: {song_ms / 1000:.1f}s",
            40, 520,
            MUTED
        )

        # Bonus and miss panel.

        self.panel(
            20, 585, 260, 155
        )

        total_bonus = getattr(
            self,
            "total_bonus",
            0
        )

        self.text(
            f"BONUS: {total_bonus}",
            40, 605,
            WAIT_COLOR
        )

        self.text(
            f"MISS: {self.miss}",
            40, 640,
            WRONG_COLOR
        )

        self.text(
            "ONLY MISS RESETS",
            40, 675,
            MUTED,
            self.small
        )

        bonus_until = getattr(
            self,
            "bonus_until",
            0
        )

        last_bonus = getattr(
            self,
            "last_bonus",
            0
        )

        if self.now() < bonus_until:

            self.text(
                f"COMBO BONUS +{last_bonus}",
                40, 710,
                WAIT_COLOR,
                self.small
            )

        else:

            self.text(
                "COMBO BONUS: x100",
                40, 710,
                MUTED,
                self.small
            )

    # ======================================
    # Three clean gesture lanes
    # ======================================

    def draw_lanes(self):

        for lane in range(3):

            x = (
                LANE_X
                + lane * LANE_WIDTH
            )

            cx = (
                x + LANE_WIDTH // 2
            )

            color = COLORS[lane]

            # Lane background.

            pygame.draw.rect(
                self.screen,
                PANEL_COLOR,
                (
                    x + 3,
                    LANE_TOP,
                    LANE_WIDTH - 6,
                    HIT_Y - LANE_TOP + 55
                ),
                border_radius=8
            )

            # Lane title.

            self.text(
                LABELS[lane].upper(),
                cx, 118,
                color,
                self.small,
                True
            )

            # Hit receptor.

            receptor = (
                x + 15,
                HIT_Y - 18,
                LANE_WIDTH - 30,
                36
            )

            flashing = (
                self.now()
                < self.lane_flash[lane]
            )

            pygame.draw.rect(
                self.screen,
                color,
                receptor,
                width=0 if flashing else 3,
                border_radius=8
            )

            # Keyboard key.

            self.text(
                GESTURE_KEYS[lane],
                cx, 670,
                color,
                self.large,
                True
            )

            # Motion instruction arrow.

            self.draw_gesture_icon(
                lane,
                cx,
                705
            )

            # Motion instruction text.

            self.text(
                GESTURE_NAMES[lane],
                cx, 735,
                color,
                self.small,
                True
            )

    # ======================================
    # Draw falling notes
    # ======================================

    def draw_falling_notes(self, song_ms):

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

            # Old queued notes are shown
            # in the right-side queue.

            if not is_target and delta < 0:

                continue

            y = HIT_Y - delta * speed

            y = min(
                HIT_Y,
                y
            )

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

            # White border identifies
            # the current target note.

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

    # ======================================
    # Right-side AI panel
    # ======================================

    def draw_ai_panel(self):

        self.panel(
            815, 135, 265, 390
        )

        self.text(
            "FAST EDGE AI",
            835, 155,
            BLUE
        )

        self.text(
            "W30 / 600 ms / 10 Hz",
            835, 185,
            WHITE,
            self.small
        )

        self.text(
            self.input_mode,
            835, 215,
            WHITE
        )

        connected = self.serial.connected

        self.text(
            "CONNECTED"
            if connected
            else "OFFLINE",
            835, 245,
            CORRECT_COLOR
            if connected
            else WRONG_COLOR,
            self.small
        )

        self.text(
            "ACTIVE GESTURE",
            835, 280,
            MUTED,
            self.small
        )

        gesture_colors = {
            "Vertical": COLORS[0],
            "Horizontal": COLORS[1],
            "Circle": COLORS[2],
            "Idle": MUTED,
            "Unknown": WRONG_COLOR
        }

        gesture_color = gesture_colors.get(
            self.active_gesture,
            WHITE
        )

        self.text(
            self.active_gesture.upper(),
            835, 305,
            gesture_color,
            self.font
        )

        confidence = self.active_confidence

        self.text(
            f"Conf: {confidence:.1f}%",
            835, 340,
            CORRECT_COLOR
            if confidence >= CONFIDENCE_THRESHOLD
            else WAIT_COLOR
        )

        age = self.get_live_age()

        age_text = (
            "--"
            if age is None
            else f"{age:.0f} ms"
        )

        self.text(
            f"Data age: {age_text}",
            835, 375,
            WHITE,
            self.small
        )

        self.text(
            f"LIVE: {self.live_packets}",
            835, 405,
            WHITE,
            self.small
        )

        self.text(
            f"AI ID: {self.last_prediction_id}",
            835, 435,
            MUTED,
            self.small
        )

        self.text(
            self.fast_status,
            835, 465,
            BLUE,
            self.small
        )

        self.text(
            f"Stale: {self.stale_packets}",
            835, 495,
            MUTED,
            self.small
        )

    # ======================================
    # Pending gesture queue
    # ======================================

    def draw_gesture_queue(self, song_ms):

        self.panel(
            815, 535, 265, 205
        )

        self.text(
            "GESTURE QUEUE",
            835, 550,
            BLUE,
            self.font
        )

        visible_notes = []

        for note in self.notes[
            self.note_index:
        ]:

            if not self.note_available(
                note,
                song_ms
            ):

                break

            if note["status"] == "pending":

                visible_notes.append(note)

        pending_count = len(
            visible_notes
        )

        self.text(
            f"Pending: {pending_count}",
            835, 580,
            MUTED,
            self.small
        )

        # Display up to 8 pending gestures.
        # Left to right, top to bottom.

        for i, note in enumerate(
            visible_notes[:8]
        ):

            lane = note["lane"]

            col = i % 4

            row = i // 4

            x = 835 + col * 56

            y = 610 + row * 42

            rect = (
                x, y, 48, 32
            )

            pygame.draw.rect(
                self.screen,
                COLORS[lane],
                rect,
                border_radius=5
            )

            # First pending gesture.

            if i == 0:

                pygame.draw.rect(
                    self.screen,
                    WHITE,
                    rect,
                    width=3,
                    border_radius=5
                )

            self.text(
                GESTURE_SHORT[lane],
                x + 24,
                y + 16,
                DARK_TEXT,
                self.font,
                True
            )

        if pending_count == 0:

            if self.note_index >= len(
                self.notes
            ):

                message = "ALL COMPLETE"

                color = CORRECT_COLOR

            else:

                message = "WAITING..."

                color = MUTED

            self.text(
                message,
                947, 650,
                color,
                self.small,
                True
            )

        elif pending_count > 8:

            self.text(
                f"+{pending_count - 8} more",
                835, 695,
                MUTED,
                self.small
            )

        self.text(
            "NO STOP REQUIRED",
            835, 720,
            CORRECT_COLOR,
            self.small
        )

    # ======================================
    # Feedback
    # Moved above the lanes.
    # ======================================

    def draw_clean_feedback(self):

        if self.now() >= self.feedback_until:

            return

        self.text(
            self.feedback,
            WIDTH // 2,
            65,
            self.feedback_color,
            self.font,
            True
        )

    # ======================================
    # Main game rendering
    #
    # Do NOT call super().draw_game().
    # This removes all old center overlays.
    # ======================================

    def draw_game(self):

        song_ms = self.song_time()

        # Header.

        self.draw_header(
            song_ms
        )

        # Left side.

        self.draw_score_panel(
            song_ms
        )

        # Center lanes.

        self.draw_lanes()

        self.draw_falling_notes(
            song_ms
        )

        # Right side.

        self.draw_ai_panel()

        self.draw_gesture_queue(
            song_ms
        )

        # Feedback above lanes.

        self.draw_clean_feedback()


# ==========================================
# Entry point
# ==========================================

if __name__ == "__main__":

    game = CleanGame()

    game.run()
