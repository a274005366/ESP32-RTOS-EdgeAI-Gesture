import json
import time
import queue
import threading
from pathlib import Path

import pygame
import serial

# ==========================================
# Motion Beat V0.10.0
# ESP32 FreeRTOS + Edge AI Rhythm Game
# Firmware: V0.9.1
# ==========================================

ROOT = Path(__file__).resolve().parent
SONG_DIR = ROOT / "songs" / "motion_beat_01"

MUSIC_FILE = SONG_DIR / "music.mp3"
SETTINGS_FILE = ROOT / "settings.json"

SERIAL_PORT = "COM4"
BAUD_RATE = 115200

WIDTH = 1100
HEIGHT = 760
FPS = 120

SONG_DURATION = 76080

PERFECT_MS = 150
GOOD_MS = 300
APPROACH_MS = 1800

LABELS = ["Vertical", "Horizontal", "Circle"]

COLORS = [
    (65, 155, 255),
    (255, 205, 65),
    (55, 225, 150)
]

KEY_MAP = {
    pygame.K_a: "Vertical",
    pygame.K_s: "Horizontal",
    pygame.K_d: "Circle"
}

DIFFICULTIES = ["Easy", "Normal", "Hard"]

BG = (10, 14, 24)
PANEL = (20, 28, 43)
WHITE = (235, 242, 255)
MUTED = (135, 150, 175)

LANE_X = 310
LANE_WIDTH = 160
LANE_TOP = 135
HIT_Y = 590


# ==========================================
# Settings
# ==========================================

def load_settings():

    settings = {
        "chart_offset": 0,
        "ai_extra_offset": 0,
        "ai_grace": 500,
        "compensation": True
    }

    try:
        saved = json.loads(
            SETTINGS_FILE.read_text(
                encoding="utf-8"
            )
        )

        for key in settings:
            if key in saved:
                settings[key] = saved[key]

    except (OSError, ValueError):
        pass

    return settings


def save_settings(settings):

    SETTINGS_FILE.write_text(
        json.dumps(settings, indent=4),
        encoding="utf-8"
    )


# ==========================================
# Chart loader
# ==========================================

def load_chart(difficulty):

    path = SONG_DIR / (
        difficulty.lower() + ".json"
    )

    with path.open(
        "r",
        encoding="utf-8-sig"
    ) as f:

        chart = json.load(f)

    notes = []

    for item in chart["notes"]:

        gesture = item["gesture"]
        timestamp = float(item["time_ms"])

        if gesture not in LABELS:
            raise ValueError(
                f"Invalid gesture: {gesture}"
            )

        if not 0 <= timestamp <= SONG_DURATION:
            raise ValueError(
                f"Invalid time: {timestamp}"
            )

        notes.append({
            "time": timestamp,
            "gesture": gesture,
            "lane": LABELS.index(gesture),
            "status": "pending"
        })

    notes.sort(key=lambda n: n["time"])

    return chart, notes


# ==========================================
# Serial manager
# Background thread
# ==========================================

class SerialManager:

    def __init__(self):

        self.events = queue.Queue()

        self.connected = False
        self.running = True

        self.raw = "-"
        self.output = "-"
        self.confidence = 0.0
        self.latency = 0

        self.error = ""
        self.device = None

        self.thread = threading.Thread(
            target=self.worker,
            daemon=True
        )

        self.thread.start()

    def worker(self):

        while self.running:

            try:

                self.device = serial.Serial(
                    SERIAL_PORT,
                    BAUD_RATE,
                    timeout=0.1
                )

                self.connected = True
                self.error = ""

                self.device.reset_input_buffer()

                buffer = bytearray()

                while self.running:

                    data = self.device.read(
                        self.device.in_waiting or 1
                    )

                    buffer.extend(data)

                    while b"\n" in buffer:

                        line, _, rest = buffer.partition(
                            b"\n"
                        )

                        buffer = bytearray(rest)

                        self.parse(
                            line.decode(
                                "utf-8",
                                errors="ignore"
                            ).strip()
                        )

                    if len(buffer) > 16384:
                        buffer.clear()

            except (serial.SerialException, OSError) as e:

                self.error = str(e)

            finally:

                self.connected = False

                if self.device is not None:

                    try:
                        self.device.close()
                    except Exception:
                        pass

                self.device = None

            if self.running:
                time.sleep(2)

    def parse(self, line):

        received = time.perf_counter() * 1000

        if line.startswith("Raw:"):

            try:

                fields = line.split("|")

                self.raw = fields[0].split(
                    ":", 1
                )[1].strip()

                self.output = fields[1].split(
                    ":", 1
                )[1].strip()

                self.confidence = float(
                    fields[2].split(
                        ":", 1
                    )[1].replace("%", "").strip()
                )

            except (ValueError, IndexError):
                pass

        elif line.startswith("GESTURE,"):

            # Expected:
            # GESTURE,id,label,confidence,
            # onset_ms,confirm_ms,latency_ms

            try:

                fields = line.split(",")

                if len(fields) != 7:
                    return

                event = {
                    "type": "gesture",
                    "id": int(fields[1]),
                    "gesture": fields[2],
                    "confidence": float(fields[3]),
                    "onset": int(fields[4]),
                    "confirm": int(fields[5]),
                    "latency": int(fields[6]),
                    "received": received
                }

                if event["gesture"] not in LABELS:
                    return

                if event["latency"] < 0:
                    return

                self.latency = event["latency"]

                self.events.put(event)

            except (ValueError, IndexError):
                pass

        elif line.startswith(
            "BUTTON,PAUSE_TOGGLE,"
        ):

            try:

                fields = line.split(",")

                self.events.put({
                    "type": "pause",
                    "id": int(fields[2]),
                    "received": received
                })

            except (ValueError, IndexError):
                pass

    def clear(self):

        while True:

            try:
                self.events.get_nowait()

            except queue.Empty:
                break

    def close(self):

        self.running = False


# ==========================================
# Game engine
# ==========================================

class MotionBeat:

    def __init__(self):

        pygame.mixer.pre_init(
            44100, -16, 2, 512
        )

        pygame.init()

        self.screen = pygame.display.set_mode(
            (WIDTH, HEIGHT)
        )

        pygame.display.set_caption(
            "Motion Beat V0.10.0"
        )

        self.clock = pygame.time.Clock()

        self.font = pygame.font.SysFont(
            "consolas", 20
        )

        self.small = pygame.font.SysFont(
            "consolas", 15
        )

        self.large = pygame.font.SysFont(
            "consolas", 40, bold=True
        )

        self.title_font = pygame.font.SysFont(
            "consolas", 65, bold=True
        )

        self.settings = load_settings()

        self.serial = SerialManager()

        self.running = True
        self.state = "menu"

        self.difficulty = 0

        # Keyboard mode by default
        self.input_mode = "Keyboard"

        self.chart = {}
        self.notes = []

        self.score = 0
        self.combo = 0
        self.max_combo = 0

        self.perfect = 0
        self.good = 0
        self.miss = 0
        self.extra = 0

        self.feedback = ""
        self.feedback_color = WHITE
        self.feedback_until = 0

        self.lane_flash = [0, 0, 0]

        self.last_error = 0

        self.music_start = 0
        self.pause_started = 0
        self.paused_total = 0
        self.resume_time = 0

        self.last_music_position = 0

        self.seen_events = set()

    # --------------------------------------
    # Drawing helpers
    # --------------------------------------

    def text(
        self, text, x, y,
        color=WHITE,
        font=None,
        center=False
    ):

        font = font or self.font

        image = font.render(
            str(text), True, color
        )

        rect = image.get_rect()

        if center:
            rect.center = (x, y)
        else:
            rect.topleft = (x, y)

        self.screen.blit(image, rect)

    def panel(self, x, y, w, h):

        pygame.draw.rect(
            self.screen,
            PANEL,
            (x, y, w, h),
            border_radius=12
        )

    # --------------------------------------
    # Game clock
    # --------------------------------------

    def now(self):

        return time.perf_counter() * 1000

    def song_time(self):

        if self.state == "paused":

            return self.last_music_position

        position = pygame.mixer.music.get_pos()

        if position >= 0:

            self.last_music_position = position

            return position

        # Allow final judgment after music ends.

        elapsed = (
            self.now()
            - self.music_start
            - self.paused_total
        )

        return max(
            self.last_music_position,
            elapsed
        )

    # --------------------------------------
    # Start / restart
    # --------------------------------------

    def start_game(self):

        difficulty = DIFFICULTIES[
            self.difficulty
        ]

        self.chart, self.notes = load_chart(
            difficulty
        )

        pygame.mixer.music.stop()

        pygame.mixer.music.load(
            str(MUSIC_FILE)
        )

        pygame.mixer.music.set_volume(0.7)

        self.score = 0
        self.combo = 0
        self.max_combo = 0

        self.perfect = 0
        self.good = 0
        self.miss = 0
        self.extra = 0

        self.feedback = ""
        self.feedback_until = 0
        self.last_error = 0

        self.lane_flash = [0, 0, 0]

        self.seen_events.clear()
        self.serial.clear()

        self.paused_total = 0
        self.last_music_position = 0

        pygame.mixer.music.play()

        self.music_start = self.now()
        self.resume_time = self.music_start

        self.state = "playing"

    # --------------------------------------
    # Pause / resume
    # --------------------------------------

    def toggle_pause(self):

        if self.state == "playing":

            self.last_music_position = (
                self.song_time()
            )

            pygame.mixer.music.pause()

            self.pause_started = self.now()
            self.state = "paused"

        elif self.state == "paused":

            now = self.now()

            self.paused_total += (
                now - self.pause_started
            )

            self.resume_time = now

            self.serial.clear()

            pygame.mixer.music.unpause()

            self.state = "playing"

    def return_menu(self):

        pygame.mixer.music.stop()

        self.state = "menu"

        self.serial.clear()

        save_settings(self.settings)

    # --------------------------------------
    # Judgment
    # --------------------------------------

    def note_time(self, note):

        return (
            note["time"]
            + self.settings["chart_offset"]
        )

    def accuracy(self):

        total = (
            self.perfect
            + self.good
            + self.miss
            + self.extra
        )

        if total == 0:
            return 100.0

        return 100.0 * (
            self.perfect
            + self.good * 0.5
        ) / total

    def show_feedback(self, text, color):

        self.feedback = text
        self.feedback_color = color

        self.feedback_until = (
            self.now() + 600
        )

    def judge(self, gesture, hit_time):

        if self.state != "playing":
            return

        lane = LABELS.index(gesture)

        self.lane_flash[lane] = (
            self.now() + 150
        )

        candidates = []

        for note in self.notes:

            if note["status"] != "pending":
                continue

            if note["gesture"] != gesture:
                continue

            error = (
                hit_time - self.note_time(note)
            )

            if abs(error) <= GOOD_MS:

                candidates.append(
                    (abs(error), error, note)
                )

        if not candidates:

            self.extra += 1
            self.combo = 0

            self.show_feedback(
                "EXTRA INPUT",
                (255, 100, 110)
            )

            return

        _, error, note = min(
            candidates,
            key=lambda item: item[0]
        )

        self.last_error = error

        if abs(error) <= PERFECT_MS:

            note["status"] = "perfect"

            self.perfect += 1
            self.score += 1000

            self.show_feedback(
                "PERFECT",
                (65, 230, 170)
            )

        else:

            note["status"] = "good"

            self.good += 1
            self.score += 500

            self.show_feedback(
                "GOOD",
                (255, 210, 70)
            )

        self.combo += 1

        self.max_combo = max(
            self.max_combo,
            self.combo
        )

    # --------------------------------------
    # Delayed Miss
    # --------------------------------------

    def update_misses(self):

        now = self.song_time()

        grace = 0

        if self.input_mode == "ESP32":

            grace = self.settings["ai_grace"]

        for note in self.notes:

            if note["status"] != "pending":
                continue

            deadline = (
                self.note_time(note)
                + GOOD_MS
                + grace
            )

            if now > deadline:

                note["status"] = "miss"

                self.miss += 1
                self.combo = 0

                self.show_feedback(
                    "MISS",
                    (255, 85, 105)
                )

    # --------------------------------------
    # ESP32 event processing
    # --------------------------------------

    def process_serial(self):

        while True:

            try:

                event = (
                    self.serial.events.get_nowait()
                )

            except queue.Empty:

                break

            if event["type"] == "pause":

                if self.state in (
                    "playing", "paused"
                ):

                    self.toggle_pause()

                continue

            if self.input_mode != "ESP32":
                continue

            if self.state != "playing":
                continue

            event_key = (
                event["id"],
                event["confirm"]
            )

            if event_key in self.seen_events:
                continue

            self.seen_events.add(event_key)

            received = event["received"]

            # Discard events from before resume.

            estimated_onset = (
                received - event["latency"]
            )

            if estimated_onset < self.resume_time:
                continue

            # Reject events older than the
            # configured AI latency budget.

            if (
                event["latency"]
                > self.settings["ai_grace"]
            ):

                self.show_feedback(
                    "AI TOO LATE",
                    (255, 120, 80)
                )

                continue

            # Convert receipt time into
            # current song timeline.

            queue_age = max(
                0,
                self.now() - received
            )

            hit_time = (
                self.song_time() - queue_age
            )

            if self.settings["compensation"]:

                hit_time -= event["latency"]

            hit_time -= (
                self.settings["ai_extra_offset"]
            )

            self.judge(
                event["gesture"],
                hit_time
            )

    # --------------------------------------
    # Keyboard controls
    # --------------------------------------

    def handle_key(self, key):

        if key == pygame.K_ESCAPE:

            if self.state == "menu":
                self.running = False

            else:
                self.return_menu()

            return

        if self.state == "menu":

            if key in (
                pygame.K_1,
                pygame.K_2,
                pygame.K_3
            ):

                self.difficulty = (
                    key - pygame.K_1
                )

            elif key == pygame.K_TAB:

                self.input_mode = (
                    "ESP32"
                    if self.input_mode == "Keyboard"
                    else "Keyboard"
                )

            elif key == pygame.K_RETURN:

                self.start_game()

            elif key == pygame.K_LEFT:

                self.settings[
                    "chart_offset"
                ] -= 10

            elif key == pygame.K_RIGHT:

                self.settings[
                    "chart_offset"
                ] += 10

            elif key == pygame.K_UP:

                self.settings[
                    "ai_extra_offset"
                ] += 10

            elif key == pygame.K_DOWN:

                self.settings[
                    "ai_extra_offset"
                ] -= 10

            elif key == pygame.K_c:

                self.settings["compensation"] = (
                    not self.settings["compensation"]
                )

            elif key in (
                pygame.K_EQUALS,
                pygame.K_KP_PLUS
            ):

                self.settings["ai_grace"] = min(
                    2000,
                    self.settings["ai_grace"] + 50
                )

            elif key in (
                pygame.K_MINUS,
                pygame.K_KP_MINUS
            ):

                self.settings["ai_grace"] = max(
                    0,
                    self.settings["ai_grace"] - 50
                )

            save_settings(self.settings)

            return

        if key == pygame.K_SPACE:

            self.toggle_pause()

        elif key == pygame.K_r:

            self.start_game()

        elif (
            self.state == "playing"
            and self.input_mode == "Keyboard"
            and key in KEY_MAP
        ):

            self.judge(
                KEY_MAP[key],
                self.song_time()
            )

        elif (
            self.state == "results"
            and key == pygame.K_RETURN
        ):

            self.return_menu()

    # --------------------------------------
    # Background
    # --------------------------------------

    def draw_background(self):

        self.screen.fill(BG)

        for x in range(0, WIDTH, 40):

            pygame.draw.line(
                self.screen,
                (15, 21, 34),
                (x, 0),
                (x, HEIGHT)
            )

        for y in range(0, HEIGHT, 40):

            pygame.draw.line(
                self.screen,
                (15, 21, 34),
                (0, y),
                (WIDTH, y)
            )

    # --------------------------------------
    # Menu
    # --------------------------------------

    def draw_menu(self):

        self.text(
            "MOTION BEAT",
            WIDTH // 2, 90,
            (100, 195, 255),
            self.title_font,
            True
        )

        self.text(
            "FreeRTOS  /  Edge AI  /  Rhythm Game",
            WIDTH // 2, 145,
            MUTED,
            self.font,
            True
        )

        self.panel(100, 195, 900, 85)

        self.text(
            "MOTION BEAT 01",
            125, 210
        )

        self.text(
            "143.55 BPM  |  76.08 sec",
            125, 245,
            MUTED
        )

        for i, name in enumerate(
            DIFFICULTIES
        ):

            x = 100 + i * 305

            selected = (
                self.difficulty == i
            )

            pygame.draw.rect(
                self.screen,
                PANEL,
                (x, 305, 290, 85),
                border_radius=10
            )

            if selected:

                pygame.draw.rect(
                    self.screen,
                    COLORS[i],
                    (x, 305, 290, 85),
                    width=3,
                    border_radius=10
                )

            self.text(
                f"[{i + 1}] {name}",
                x + 145, 335,
                COLORS[i],
                self.font,
                True
            )

            count = [58, 70, 70][i]

            self.text(
                f"{count} NOTES",
                x + 145, 365,
                MUTED,
                self.small,
                True
            )

        self.panel(100, 415, 900, 230)

        status = (
            "CONNECTED"
            if self.serial.connected
            else "DISCONNECTED"
        )

        status_color = (
            (55, 225, 150)
            if self.serial.connected
            else (255, 100, 110)
        )

        self.text(
            f"ESP32: {status}",
            125, 435,
            status_color
        )

        self.text(
            f"[TAB] Input: {self.input_mode}",
            125, 470
        )

        offset = self.settings[
            "chart_offset"
        ]

        extra = self.settings[
            "ai_extra_offset"
        ]

        grace = self.settings["ai_grace"]

        comp = (
            "ON"
            if self.settings["compensation"]
            else "OFF"
        )

        self.text(
            f"[LEFT/RIGHT] Chart offset: {offset:+d} ms",
            125, 505
        )

        self.text(
            f"[UP/DOWN] AI extra offset: {extra:+d} ms",
            125, 535
        )

        self.text(
            f"[-/+] AI grace: {grace} ms",
            125, 565
        )

        self.text(
            f"[C] AI compensation: {comp}",
            125, 595
        )

        self.text(
            "[ENTER] START GAME",
            WIDTH // 2, 690,
            (100, 195, 255),
            self.large,
            True
        )

        self.text(
            "A / S / D: Gesture keys  |  SPACE: Pause",
            WIDTH // 2, 735,
            MUTED,
            self.small,
            True
        )

    # --------------------------------------
    # Game screen
    # --------------------------------------

    def draw_game(self):

        song_ms = self.song_time()

        self.text(
            "MOTION BEAT",
            25, 25,
            (100, 195, 255),
            self.large
        )

        self.text(
            DIFFICULTIES[self.difficulty],
            30, 80,
            MUTED
        )

        # Progress bar

        progress = min(
            1.0,
            max(0.0, song_ms / SONG_DURATION)
        )

        pygame.draw.rect(
            self.screen,
            PANEL,
            (310, 95, 480, 7),
            border_radius=3
        )

        pygame.draw.rect(
            self.screen,
            (65, 155, 255),
            (310, 95, int(480 * progress), 7),
            border_radius=3
        )

        # Score panel

        self.panel(20, 135, 260, 360)

        self.text("SCORE", 40, 155, MUTED)

        self.text(
            f"{self.score:07d}",
            40, 185,
            WHITE,
            self.large
        )

        self.text("COMBO", 40, 250, MUTED)

        self.text(
            self.combo,
            40, 280,
            (100, 195, 255),
            self.large
        )

        self.text(
            f"MAX COMBO: {self.max_combo}",
            40, 345
        )

        self.text(
            f"ACCURACY: {self.accuracy():.1f}%",
            40, 385
        )

        self.text(
            f"TIME: {song_ms / 1000:.1f}s",
            40, 425,
            MUTED
        )

        # AI telemetry panel

        self.panel(815, 135, 265, 360)

        self.text(
            "EDGE AI",
            835, 155,
            (100, 195, 255)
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
            COLORS[2]
            if self.serial.connected
            else (255, 100, 110)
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
            835, 325
        )

        self.text(
            f"AI: {self.serial.latency} ms",
            835, 365
        )

        self.text(
            f"Grace: {self.settings['ai_grace']} ms",
            835, 405
        )

        self.text(
            f"Offset: {self.settings['chart_offset']:+d} ms",
            835, 445,
            MUTED,
            self.small
        )

        # Three lanes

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

            pygame.draw.line(
                self.screen,
                COLORS[lane],
                (x + 4, LANE_TOP),
                (x + 4, HIT_Y + 55),
                2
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

            if self.now() < self.lane_flash[lane]:

                pygame.draw.rect(
                    self.screen,
                    COLORS[lane],
                    receptor,
                    border_radius=8
                )

            else:

                pygame.draw.rect(
                    self.screen,
                    COLORS[lane],
                    receptor,
                    width=3,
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

        # Falling notes

        speed = (
            HIT_Y - LANE_TOP
        ) / APPROACH_MS

        for note in self.notes:

            if note["status"] != "pending":
                continue

            delta = (
                self.note_time(note) - song_ms
            )

            if delta > APPROACH_MS:
                continue

            y = HIT_Y - delta * speed

            if y < LANE_TOP - 20:
                continue

            if y > HIT_Y + 55:
                continue

            lane = note["lane"]

            x = (
                LANE_X
                + lane * LANE_WIDTH
            )

            rect = (
                x + 15,
                int(y) - 13,
                LANE_WIDTH - 30,
                26
            )

            pygame.draw.rect(
                self.screen,
                COLORS[lane],
                rect,
                border_radius=7
            )

            pygame.draw.line(
                self.screen,
                WHITE,
                (x + 25, int(y) - 8),
                (
                    x + LANE_WIDTH - 25,
                    int(y) - 8
                ),
                2
            )

        # Judgment feedback

        if self.now() < self.feedback_until:

            self.text(
                self.feedback,
                WIDTH // 2,
                530,
                self.feedback_color,
                self.large,
                True
            )

            if self.feedback in (
                "PERFECT", "GOOD"
            ):

                self.text(
                    f"{self.last_error:+.0f} ms",
                    WIDTH // 2,
                    560,
                    WHITE,
                    self.small,
                    True
                )

        self.text(
            "SPACE / Physical Button: Pause",
            WIDTH // 2, 725,
            MUTED,
            self.small,
            True
        )

    # --------------------------------------
    # Pause overlay
    # --------------------------------------

    def draw_pause(self):

        overlay = pygame.Surface(
            (WIDTH, HEIGHT),
            pygame.SRCALPHA
        )

        overlay.fill((0, 0, 0, 190))

        self.screen.blit(
            overlay,
            (0, 0)
        )

        self.panel(300, 235, 500, 290)

        self.text(
            "PAUSED",
            WIDTH // 2, 290,
            (100, 195, 255),
            self.title_font,
            True
        )

        self.text(
            "SPACE / Physical Button",
            WIDTH // 2, 370,
            WHITE,
            self.font,
            True
        )

        self.text(
            "R - Restart",
            WIDTH // 2, 420,
            MUTED,
            self.font,
            True
        )

        self.text(
            "ESC - Main Menu",
            WIDTH // 2, 465,
            MUTED,
            self.font,
            True
        )

    # --------------------------------------
    # Results
    # --------------------------------------

    def draw_results(self):

        self.text(
            "TRACK COMPLETE",
            WIDTH // 2, 90,
            (100, 195, 255),
            self.title_font,
            True
        )

        self.panel(260, 165, 580, 465)

        self.text(
            f"{self.score:07d}",
            WIDTH // 2, 220,
            WHITE,
            self.title_font,
            True
        )

        items = [
            ("PERFECT", self.perfect, COLORS[2]),
            ("GOOD", self.good, COLORS[1]),
            ("MISS", self.miss, (255, 90, 110)),
            ("EXTRA INPUT", self.extra, MUTED),
            ("MAX COMBO", self.max_combo, COLORS[0]),
            (
                "ACCURACY",
                f"{self.accuracy():.2f}%",
                WHITE
            )
        ]

        for i, (name, value, color) in enumerate(
            items
        ):

            y = 295 + i * 48

            self.text(
                name,
                310, y,
                color
            )

            self.text(
                value,
                720, y,
                color
            )

        self.text(
            "R - Restart  |  ENTER - Menu",
            WIDTH // 2, 690,
            WHITE,
            self.font,
            True
        )

    # --------------------------------------
    # Main loop
    # --------------------------------------

    def run(self):

        try:

            while self.running:

                for event in pygame.event.get():

                    if event.type == pygame.QUIT:

                        self.running = False

                    elif event.type == pygame.KEYDOWN:

                        self.handle_key(event.key)

                self.process_serial()

                if self.state == "playing":

                    self.update_misses()

                    all_finished = all(
                        n["status"] != "pending"
                        for n in self.notes
                    )

                    if (
                        all_finished
                        and not pygame.mixer.music.get_busy()
                    ):

                        self.state = "results"

                self.draw_background()

                if self.state == "menu":

                    self.draw_menu()

                elif self.state == "playing":

                    self.draw_game()

                elif self.state == "paused":

                    self.draw_game()
                    self.draw_pause()

                elif self.state == "results":

                    self.draw_results()

                pygame.display.flip()

                self.clock.tick(FPS)

        finally:

            save_settings(self.settings)

            self.serial.close()

            pygame.mixer.music.stop()

            pygame.quit()


# ==========================================
# Entry point
# ==========================================

if __name__ == "__main__":

    game = MotionBeat()
    game.run()