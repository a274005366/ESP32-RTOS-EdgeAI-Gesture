
import time
import queue
import threading

import pygame
import serial

# ==========================================
# Motion Beat V0.11.3
# Fast Edge AI Integration
# ESP32 Firmware V0.11.2
# ==========================================

CONFIDENCE_THRESHOLD = 50.0

MAX_DATA_AGE_MS = 300

VALID_GESTURES = (
    "Vertical",
    "Horizontal",
    "Circle"
)

# ==========================================
# LIVE prediction queue
# ==========================================

LIVE_QUEUE = queue.Queue(maxsize=128)

ORIGINAL_SERIAL = serial.Serial


def push_live(event):

    try:

        LIVE_QUEUE.put_nowait(event)

    except queue.Full:

        try:
            LIVE_QUEUE.get_nowait()

        except queue.Empty:
            pass

        try:
            LIVE_QUEUE.put_nowait(event)

        except queue.Full:
            pass


# ==========================================
# Parse LIVE telemetry
#
# LIVE,id,sample_ms,prediction_ms,
# raw,output,confidence
# ==========================================

def parse_live(line):

    if not line.startswith("LIVE,"):
        return

    parts = line.strip().split(",")

    if len(parts) != 7:
        return

    try:

        prediction_id = int(parts[1])

        sample_ms = int(parts[2])

        prediction_ms = int(parts[3])

        raw = parts[4].strip()

        output = parts[5].strip()

        confidence = float(parts[6])

        if not 0.0 <= confidence <= 1.0:
            return

        event = {

            "id": prediction_id,

            "sample_ms": sample_ms,

            "prediction_ms": prediction_ms,

            "raw": raw,

            "output": output,

            "confidence": confidence * 100.0,

            "received": time.monotonic()
        }

        push_live(event)

    except (ValueError, IndexError):

        return


# ==========================================
# Serial capture
#
# Reuse the original COM connection.
# Do not open a second serial port.
# ==========================================

class LiveSerial(ORIGINAL_SERIAL):

    def __init__(self, *args, **kwargs):

        self._live_buffer = bytearray()

        self._live_lock = threading.Lock()

        super().__init__(*args, **kwargs)

    def read(self, size=1):

        data = super().read(size)

        if data:

            with self._live_lock:

                self._live_buffer.extend(data)

                while b"\n" in self._live_buffer:

                    line, _, remaining = (

                        self._live_buffer.partition(
                            b"\n"
                        )
                    )

                    self._live_buffer = bytearray(
                        remaining
                    )

                    text = line.decode(

                        "utf-8",

                        errors="ignore"

                    ).strip()

                    parse_live(text)

                if len(self._live_buffer) > 8192:

                    self._live_buffer.clear()

        return data


# Install before importing the game.

serial.Serial = LiveSerial

from continuous_mode import ContinuousGame

from sequence_mode import (
    BLUE,
    WHITE,
    MUTED,
    CORRECT_COLOR,
    WRONG_COLOR,
    WAIT_COLOR
)


# ==========================================
# Fast game
# ==========================================

class FastGame(ContinuousGame):

    def __init__(self):

        super().__init__()

        self.input_mode = "ESP32"

        self.reset_fast_state()

        pygame.display.set_caption(

            "Motion Beat V0.11.3 - Fast Edge AI"
        )

    # ======================================
    # Reset counters
    # ======================================

    def reset_fast_state(self):

        self.last_prediction_id = -1

        self.last_device_time = None

        self.last_live_received = None

        self.last_live_event = None

        self.accepted_after = time.monotonic()

        self.live_packets = 0

        self.duplicate_packets = 0

        self.stale_packets = 0

        self.low_confidence_packets = 0

        self.unknown_packets = 0

        self.idle_packets = 0

        self.device_resets = 0

        self.fast_status = "WAITING FOR LIVE"

        self.live_status = self.fast_status

        self.active_gesture = "-"

        self.active_confidence = 0.0

        self.compute_delay = 0

        self.clear_live_queue()

    # ======================================
    # Clear old predictions
    # ======================================

    def clear_live_queue(self):

        while True:

            try:

                LIVE_QUEUE.get_nowait()

            except queue.Empty:

                break

    # ======================================
    # Start game
    # ======================================

    def start_game(self):

        super().start_game()

        self.reset_fast_state()

        print()

        print("=" * 55)

        print("Motion Beat V0.11.3")

        print("Fast Edge AI Mode")

        print("Firmware: V0.11.2")

        print("Window: 600 ms")

        print("AI update: 100 ms")

        print("Confidence:", CONFIDENCE_THRESHOLD)

        print("Max data age:", MAX_DATA_AGE_MS)

        print("Continuous gesture: ON")

        print("Early gesture: ON")

        print("Gesture lock: OFF")

        print("Idle requirement: OFF")

        print("=" * 55)

    # ======================================
    # Pause / resume
    # ======================================

    def toggle_pause(self):

        super().toggle_pause()

        self.clear_live_queue()

        self.accepted_after = time.monotonic()

        self.last_live_received = None

        self.last_live_event = None

        self.active_gesture = "-"

        self.active_confidence = 0.0

        self.fast_status = "WAITING FOR LIVE"

        self.live_status = self.fast_status

    # ======================================
    # Receive actual AI prediction
    # ======================================

    def process_live_event(self, event):

        if self.input_mode != "ESP32":
            return

        if self.state != "playing":
            return

        if not self.serial.connected:
            return

        self.live_packets += 1

        prediction_id = event["id"]

        device_time = event["prediction_ms"]

        # ----------------------------------
        # Reject data received before
        # game start or resume
        # ----------------------------------

        if event["received"] < self.accepted_after:

            self.stale_packets += 1

            return

        # ----------------------------------
        # Check local receive age
        # ----------------------------------

        age_ms = (

            time.monotonic()

            - event["received"]

        ) * 1000.0

        if age_ms > MAX_DATA_AGE_MS:

            self.stale_packets += 1

            self.fast_status = "STALE DATA"

            return

        # ----------------------------------
        # Detect probable ESP32 reset
        # ----------------------------------

        if self.last_device_time is not None:

            if (

                device_time < self.last_device_time

                and prediction_id
                    < self.last_prediction_id

            ):

                self.last_prediction_id = -1

                self.device_resets += 1

        # ----------------------------------
        # Reject duplicate predictions
        # ----------------------------------

        if prediction_id <= self.last_prediction_id:

            self.duplicate_packets += 1

            return

        self.last_prediction_id = prediction_id

        self.last_device_time = device_time

        self.last_live_received = event["received"]

        self.last_live_event = event

        self.live_samples += 1

        raw = event["raw"]

        confidence = event["confidence"]

        self.active_gesture = raw

        self.active_confidence = confidence

        self.compute_delay = (

            event["prediction_ms"]

            - event["sample_ms"]

        ) & 0xFFFFFFFF

        # ----------------------------------
        # Confidence filtering
        # ----------------------------------

        if confidence < CONFIDENCE_THRESHOLD:

            self.low_confidence_packets += 1

            self.fast_status = "LOW CONFIDENCE"

            self.live_status = self.fast_status

            return

        # ----------------------------------
        # Idle / Unknown
        #
        # Do not score.
        # Do not reset combo.
        # ----------------------------------

        if raw == "Idle":

            self.idle_packets += 1

            self.fast_status = "IDLE"

            self.live_status = self.fast_status

            return

        if raw not in VALID_GESTURES:

            self.unknown_packets += 1

            self.fast_status = "UNKNOWN"

            self.live_status = self.fast_status

            return

        # ----------------------------------
        # Score directly using fresh AI data.
        #
        # No lock.
        # No cooldown.
        # No rearm.
        # No idle requirement.
        # ----------------------------------

        self.fast_status = "AI ACTIVE"

        self.live_status = self.fast_status

        previous_hits = self.correct_count

        self.judge(

            raw,

            latency="",

            confidence=confidence / 100.0
        )

        if self.correct_count > previous_hits:

            self.fast_status = "MATCHED"

        else:

            self.fast_status = self.live_status

    # ======================================
    # Disable previous polling method
    #
    # Never reuse an old Raw prediction.
    # ======================================

    def process_continuous_ai(self):

        return

    # ======================================
    # Serial event processing
    # ======================================

    def process_serial(self):

        # Original serial event queue:
        # preserve the physical pause button.

        while True:

            try:

                event = (

                    self.serial.events.get_nowait()
                )

            except queue.Empty:

                break

            event_type = event.get("type", "")

            if event_type == "pause":

                if self.state in (

                    "playing",

                    "paused"

                ):

                    self.toggle_pause()

            elif event_type == "gesture":

                # Legacy FSM events are not
                # used for scoring.

                self.fsm_events += 1

        # New LIVE prediction queue.

        if (

            self.state != "playing"

            or self.input_mode != "ESP32"

        ):

            self.clear_live_queue()

            return

        if not self.serial.connected:

            self.clear_live_queue()

            self.active_gesture = "-"

            self.active_confidence = 0.0

            self.fast_status = "OFFLINE"

            self.live_status = self.fast_status

            return

        # Process only the newest available
        # prediction to avoid backlog scoring.

        latest = None

        while True:

            try:

                latest = LIVE_QUEUE.get_nowait()

            except queue.Empty:

                break

        if latest is not None:

            self.process_live_event(latest)

        # ----------------------------------
        # Live stream timeout
        # ----------------------------------

        if self.last_live_received is not None:

            age_ms = (

                time.monotonic()

                - self.last_live_received

            ) * 1000.0

            if age_ms > MAX_DATA_AGE_MS:

                self.active_gesture = "-"

                self.active_confidence = 0.0

                self.fast_status = "NO FRESH DATA"

                self.live_status = self.fast_status

    # ======================================
    # LIVE age display
    # ======================================

    def get_live_age(self):

        if self.last_live_received is None:

            return None

        return max(

            0.0,

            (

                time.monotonic()

                - self.last_live_received

            ) * 1000.0
        )

    # ======================================
    # Menu
    # ======================================

    def draw_menu(self):

        super().draw_menu()

        self.panel(

            100, 385, 900, 255
        )

        self.text(

            "FAST EDGE AI - V0.11.3",

            125,

            405,

            BLUE
        )

        self.text(

            "ESP32: CONNECTED"

            if self.serial.connected

            else "ESP32: DISCONNECTED",

            125,

            445,

            CORRECT_COLOR

            if self.serial.connected

            else WRONG_COLOR
        )

        self.text(

            f"[TAB] Input: {self.input_mode}",

            125,

            480
        )

        self.text(

            "W30 / 600 ms / 10 Hz",

            125,

            515,

            CORRECT_COLOR
        )

        self.text(

            "Keep moving - No stop required",

            125,

            550,

            WAIT_COLOR
        )

        self.text(

            "Early input OK / Only MISS resets combo",

            125,

            590,

            MUTED
        )

    # ======================================
    # Game screen
    # ======================================

    def draw_game(self):

        super().draw_game()

        self.panel(

            815, 135, 265, 555
        )

        self.text(

            "FAST EDGE AI",

            835,

            155,

            BLUE
        )

        self.text(

            "W30 / 600 ms / 10 Hz",

            835,

            190,

            WHITE,

            self.small
        )

        self.text(

            self.input_mode,

            835,

            220
        )

        self.text(

            "CONNECTED"

            if self.serial.connected

            else "OFFLINE",

            835,

            250,

            CORRECT_COLOR

            if self.serial.connected

            else WRONG_COLOR,

            self.small
        )

        self.text(

            "ACTIVE GESTURE",

            835,

            285,

            MUTED,

            self.small
        )

        self.text(

            self.active_gesture.upper(),

            835,

            315,

            BLUE,

            self.font
        )

        confidence = self.active_confidence

        self.text(

            f"Conf: {confidence:.1f}%",

            835,

            350,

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

            835,

            385,

            CORRECT_COLOR

            if age is not None
            and age <= MAX_DATA_AGE_MS

            else WAIT_COLOR,

            self.small
        )

        self.text(

            f"AI ID: {self.last_prediction_id}",

            835,

            415,

            WHITE,

            self.small
        )

        self.text(

            f"LIVE: {self.live_packets}",

            835,

            445,

            WHITE,

            self.small
        )

        self.text(

            f"Hits: {self.live_events}",

            835,

            475,

            CORRECT_COLOR
        )

        self.text(

            f"Stale: {self.stale_packets}",

            835,

            510,

            MUTED,

            self.small
        )

        self.text(

            f"Duplicate: {self.duplicate_packets}",

            835,

            540,

            MUTED,

            self.small
        )

        self.text(

            self.fast_status,

            835,

            575,

            BLUE,

            self.small
        )

        self.text(

            "NO STOP REQUIRED",

            835,

            610,

            CORRECT_COLOR,

            self.small
        )

        self.text(

            "ONLY MISS RESETS",

            835,

            640,

            WAIT_COLOR,

            self.small
        )

    # ======================================
    # Save diagnostic fields in CSV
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

        if not self.event_logs:
            return

        event = self.last_live_event

        row = self.event_logs[-1]

        row["ai_prediction_id"] = (

            event["id"]

            if event is not None

            else ""
        )

        row["device_sample_ms"] = (

            event["sample_ms"]

            if event is not None

            else ""
        )

        row["device_prediction_ms"] = (

            event["prediction_ms"]

            if event is not None

            else ""
        )

        row["ai_window_ms"] = 600

        row["live_packets"] = self.live_packets

        row["stale_packets"] = self.stale_packets

        row["duplicate_packets"] = (

            self.duplicate_packets
        )

    # ======================================
    # Results
    # ======================================

    def draw_results(self):

        super().draw_results()


# ==========================================
# Entry point
# ==========================================

if __name__ == "__main__":

    game = FastGame()

    game.run()
