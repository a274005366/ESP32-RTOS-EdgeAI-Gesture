
from clean_mode import *


# ==========================================
# Motion Beat V0.11.5
# Line UI Edition
# ==========================================
# 1. Horizontal hit line
# 2. Remove WRONG display
# 3. Keep original scoring system
# 4. Keep continuous gesture recognition
# 5. Keep ESP32 physical button
# ==========================================


class LineGame(CleanGame):

    def __init__(self):

        super().__init__()

        pygame.display.set_caption(
            "Motion Beat V0.11.5 - Line UI"
        )

    # ======================================
    # Header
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
            "V0.11.5",
            990, 35,
            MUTED,
            self.small,
            True
        )

        progress = max(
            0.0,
            min(1.0, song_ms / SONG_DURATION)
        )

        pygame.draw.rect(
            self.screen,
            (20, 28, 43),
            (310, 95, 480, 7),
            border_radius=3
        )

        if progress > 0:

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

    # ======================================
    # Score Panel
    # ======================================

    def draw_score_panel(self, song_ms):

        self.panel(20, 135, 260, 440)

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
            f"ACC: {self.accuracy():.1f}%",
            40, 415,
            WHITE
        )

        self.text(
            f"NOTES: {self.correct_count}/{len(self.notes)}",
            40, 455,
            WHITE
        )

        self.text(
            f"TIME: {song_ms / 1000:.1f}s",
            40, 495,
            MUTED
        )

        # ==================================
        # Bonus and Miss Panel
        # ==================================

        self.panel(20, 585, 260, 155)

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
    # Three Gesture Lanes
    # ======================================

    def draw_lanes(self):

        for lane in range(3):

            x = LANE_X + lane * LANE_WIDTH

            cx = x + LANE_WIDTH // 2

            color = COLORS[lane]

            # Lane background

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

            # Lane name

            self.text(
                LABELS[lane].upper(),
                cx, 118,
                color,
                self.small,
                True
            )

            # Keyboard control

            self.text(
                GESTURE_KEYS[lane],
                cx, 670,
                color,
                self.large,
                True
            )

            # Gesture direction icon

            self.draw_gesture_icon(
                lane,
                cx,
                705
            )

            self.text(
                GESTURE_NAMES[lane],
                cx, 735,
                color,
                self.small,
                True
            )

        # No rectangular hit boxes

    # ======================================
    # Horizontal Hit Line
    # ======================================

    def draw_hit_line(self):

        start_x = LANE_X + 5

        end_x = (
            LANE_X
            + 3 * LANE_WIDTH
            - 5
        )

        # Main white horizontal line

        pygame.draw.line(
            self.screen,
            WHITE,
            (start_x, HIT_Y),
            (end_x, HIT_Y),
            3
        )

        # Gesture hit flash

        for lane in range(3):

            if self.now() < self.lane_flash[lane]:

                x = (
                    LANE_X
                    + lane * LANE_WIDTH
                )

                pygame.draw.line(
                    self.screen,
                    COLORS[lane],
                    (x + 5, HIT_Y),
                    (
                        x + LANE_WIDTH - 5,
                        HIT_Y
                    ),
                    8
                )

    # ======================================
    # Feedback
    # Hide WRONG message
    # ======================================

    def draw_clean_feedback(self):

        if self.now() >= self.feedback_until:

            return

        feedback = str(
            self.feedback
        ).upper()

        if "WRONG" in feedback:

            return

        super().draw_clean_feedback()

    # ======================================
    # Main Game Screen
    # ======================================

    def draw_game(self):

        # Keep original game rendering

        super().draw_game()

        # Draw horizontal hit line
        # above falling notes

        self.draw_hit_line()

    # ======================================
    # Results Screen
    # ======================================

    def draw_results(self):

        # Preserve original result processing,
        # combo settlement and log saving.

        super().draw_results()

        # Redraw result panel without WRONG.

        self.panel(
            200,
            100,
            700,
            570
        )

        self.text(
            "RESULTS",
            WIDTH // 2,
            145,
            BLUE,
            self.large,
            True
        )

        self.text(
            f"SCORE: {self.score:07d}",
            WIDTH // 2,
            215,
            WHITE,
            self.large,
            True
        )

        self.text(
            f"MAX COMBO: {self.max_combo}",
            WIDTH // 2,
            285,
            BLUE,
            self.font,
            True
        )

        self.text(
            f"CORRECT: {self.correct_count}",
            WIDTH // 2,
            330,
            CORRECT_COLOR,
            self.font,
            True
        )

        self.text(
            f"MISS: {self.miss}",
            WIDTH // 2,
            375,
            WRONG_COLOR,
            self.font,
            True
        )

        self.text(
            f"ACCURACY: {self.accuracy():.1f}%",
            WIDTH // 2,
            420,
            WHITE,
            self.font,
            True
        )

        total_bonus = getattr(
            self,
            "total_bonus",
            0
        )

        self.text(
            f"BONUS: {total_bonus}",
            WIDTH // 2,
            465,
            WAIT_COLOR,
            self.font,
            True
        )

        self.text(
            f"NOTES: {self.correct_count}/{len(self.notes)}",
            WIDTH // 2,
            510,
            WHITE,
            self.font,
            True
        )

        self.text(
            "ESC - BACK TO MENU",
            WIDTH // 2,
            610,
            MUTED,
            self.small,
            True
        )


# ==========================================
# Program Entry
# ==========================================

if __name__ == "__main__":

    game = LineGame()

    game.run()
