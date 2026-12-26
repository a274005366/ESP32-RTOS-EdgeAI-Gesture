import time
import queue

import pygame
import serial

from line_mode import LineGame

from main import (
    WIDTH,
    HEIGHT,
    FPS,
    WHITE,
    MUTED,
    save_settings
)

from sequence_mode import (
    BLUE,
    CORRECT_COLOR,
    WRONG_COLOR,
    WAIT_COLOR
)

# ==========================================
# Motion Beat V0.13.0
# Hardware Idle Countdown Edition
# ==========================================

COUNTDOWN_QUEUE = queue.Queue(maxsize=128)

PreviousSerial = serial.Serial


# ==========================================
# UART countdown receiver
# ==========================================

class CountdownSerial(PreviousSerial):

    def __init__(self, *args, **kwargs):

        self.countdown_buffer = bytearray()

        super().__init__(*args, **kwargs)

    def read(self, size=1):

        data = super().read(size)

        if not data:
            return data

        self.countdown_buffer.extend(data)

        while b"\n" in self.countdown_buffer:

            line, _, remaining = (
                self.countdown_buffer.partition(b"\n")
            )

            self.countdown_buffer = bytearray(
                remaining
            )

            text = line.decode(
                "utf-8",
                errors="ignore"
            ).strip()

            if not text.startswith("COUNTDOWN,"):
                continue

            fields = text.split(",")

            if len(fields) != 3:
                continue

            try:

                session = int(fields[1])

            except ValueError:

                continue

            event = {

                "session": session,

                "state": fields[2],

                "received": time.monotonic()
            }

            try:

                COUNTDOWN_QUEUE.put_nowait(event)

            except queue.Full:

                try:
                    COUNTDOWN_QUEUE.get_nowait()

                except queue.Empty:
                    pass

                try:
                    COUNTDOWN_QUEUE.put_nowait(event)

                except queue.Full:
                    pass

        if len(self.countdown_buffer) > 8192:

            self.countdown_buffer.clear()

        return data


serial.Serial = CountdownSerial


# ==========================================
# Hardware Countdown Game
# ==========================================

class CountdownGame(LineGame):

    def __init__(self):

        super().__init__()

        self.countdown_session = 0

        self.countdown_status = "WAIT"

        self.countdown_message = ""

        self.countdown_ack = False

        self.countdown_sent_at = 0.0

        self.countdown_device = None

        self.start_banner_until = 0

        self.countdown_font = pygame.font.SysFont(
            "consolas",
            180,
            bold=True
        )

        pygame.display.set_caption(
            "Motion Beat V0.13.0 - Hardware Countdown"
        )

    # ======================================
    # UART command
    # ======================================

    def send_countdown_command(self, command):

        if not self.serial.connected:
            return False

        device = self.serial.device

        if device is None:
            return False

        try:

            message = (
                f"COUNTDOWN,{command},"
                f"{self.countdown_session}\n"
            )

            device.write(
                message.encode("ascii")
            )

            print("[UART TX]", message.strip())

            return True

        except (
            serial.SerialException,
            OSError
        ) as error:

            print("[UART ERROR]", error)

            return False

    # ======================================
    # Clear countdown packets
    # ======================================

    def clear_countdown_queue(self):

        while True:

            try:

                COUNTDOWN_QUEUE.get_nowait()

            except queue.Empty:

                break

    # ======================================
    # ENTER / Restart
    # ======================================

    def start_game(self):

        if self.state == "countdown":
            return

        # Keyboard mode keeps original behavior.

        if self.input_mode == "Keyboard":

            super().start_game()

            return

        if not self.serial.connected:

            self.countdown_message = (
                "ESP32 NOT CONNECTED"
            )

            return

        pygame.mixer.music.stop()

        self.clear_live_queue()

        self.clear_countdown_queue()

        self.serial.clear()

        self.countdown_session = (
            time.monotonic_ns() & 0xFFFFFFFF
        )

        self.countdown_status = "WAIT"

        self.countdown_message = ""

        self.countdown_ack = False

        self.countdown_sent_at = time.monotonic()

        self.countdown_device = self.serial.device

        self.state = "countdown"

        if not self.send_countdown_command("ARM"):

            self.state = "menu"

            self.countdown_message = (
                "UART COMMAND FAILED"
            )

    # ======================================
    # Cancel countdown
    # ======================================

    def cancel_countdown(self):

        self.send_countdown_command("CANCEL")

        self.clear_countdown_queue()

        self.clear_live_queue()

        self.countdown_status = "WAIT"

        self.countdown_ack = False

        self.countdown_device = None

    def return_menu(self):

        if self.state == "countdown":

            self.cancel_countdown()

        super().return_menu()

    # ======================================
    # Actual game start
    # ======================================

    def begin_actual_game(self):

        self.clear_countdown_queue()

        self.clear_live_queue()

        self.serial.clear()

        # Only start music after hardware START.

        super().start_game()

        self.start_banner_until = (
            self.now() + 700
        )

        self.countdown_status = "START"

        self.countdown_device = None

        print()
        print("=" * 50)
        print("HARDWARE COUNTDOWN COMPLETE")
        print("Continuous AI Idle: 3 seconds")
        print("Hardware Timer: ESP32")
        print("Music started")
        print("=" * 50)

    # ======================================
    # Process hardware countdown
    # ======================================

    def process_countdown(self):

        if self.state != "countdown":

            self.clear_countdown_queue()

            return

        if (

            not self.serial.connected

            or self.serial.device
                is not self.countdown_device

        ):

            self.return_menu()

            self.countdown_message = (
                "ESP32 DISCONNECTED"
            )

            return

        while True:

            try:

                event = COUNTDOWN_QUEUE.get_nowait()

            except queue.Empty:

                break

            if (
                event["session"]
                != self.countdown_session
            ):

                continue

            status = event["state"]

            print("[COUNTDOWN]", status)

            self.countdown_ack = True

            if status == "START":

                self.begin_actual_game()

                return

            if status == "CANCELLED":

                self.return_menu()

                return

            if status in (

                "WAIT",
                "RESET",
                "3",
                "2",
                "1"

            ):

                self.countdown_status = status

        # Communication timeout only.
        # Not used for countdown timing.

        if not self.countdown_ack:

            elapsed = (
                time.monotonic()
                - self.countdown_sent_at
            )

            if elapsed > 5.0:

                self.return_menu()

                self.countdown_message = (
                    "NO COUNTDOWN RESPONSE"
                )

    # ======================================
    # Serial processing
    # ======================================

    def process_serial(self):

        super().process_serial()

        self.process_countdown()

    # ======================================
    # Keyboard controls
    # ======================================

    def handle_key(self, key):

        if self.state == "countdown":

            if key == pygame.K_ESCAPE:

                self.return_menu()

            return

        super().handle_key(key)

    # ======================================
    # Main menu
    # ======================================

    def draw_menu(self):

        super().draw_menu()

        self.panel(
            100,
            385,
            900,
            255
        )

        self.text(

            "HARDWARE IDLE COUNTDOWN - V0.13.0",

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

            "Press ENTER and keep the sensor still",

            125,
            515,
            WHITE
        )

        self.text(

            "AI Idle for 3 seconds to start",

            125,
            550,
            CORRECT_COLOR
        )

        self.text(

            "Hardware Timer / ISR / FreeRTOS",

            125,
            585,
            MUTED
        )

        if self.countdown_message:

            self.text(

                self.countdown_message,

                WIDTH // 2,
                655,
                WRONG_COLOR,
                self.small,
                True
            )

    # ======================================
    # Countdown screen
    # ======================================

    def draw_countdown(self):

        self.text(

            "MOTION BEAT",

            WIDTH // 2,
            75,
            BLUE,
            self.title_font,
            True
        )

        self.text(

            "HARDWARE IDLE COUNTDOWN",

            WIDTH // 2,
            145,
            CORRECT_COLOR,
            self.font,
            True
        )

        self.panel(
            250,
            195,
            600,
            390
        )

        status = self.countdown_status

        if status in ("3", "2", "1"):

            self.text(

                status,

                WIDTH // 2,
                345,
                WHITE,
                self.countdown_font,
                True
            )

            self.text(

                "KEEP STILL",

                WIDTH // 2,
                475,
                CORRECT_COLOR,
                self.large,
                True
            )

        elif status == "RESET":

            self.text(

                "RESET",

                WIDTH // 2,
                340,
                WRONG_COLOR,
                self.title_font,
                True
            )

            self.text(

                "Non-Idle detected",

                WIDTH // 2,
                445,
                WAIT_COLOR,
                self.font,
                True
            )

        else:

            self.text(

                "WAIT",

                WIDTH // 2,
                340,
                WAIT_COLOR,
                self.title_font,
                True
            )

            self.text(

                "Waiting for AI Idle",

                WIDTH // 2,
                445,
                WHITE,
                self.font,
                True
            )

        output = str(self.serial.output)

        confidence = float(
            self.serial.confidence
        )

        color = (

            CORRECT_COLOR

            if output == "Idle"

            else WAIT_COLOR
        )

        self.text(

            f"AI: {output.upper()}",

            WIDTH // 2,
            525,
            color,
            self.font,
            True
        )

        self.text(

            f"Confidence: {confidence:.1f}%",

            WIDTH // 2,
            555,
            MUTED,
            self.small,
            True
        )

        self.text(

            "Hardware Timer: 1 MHz",

            WIDTH // 2,
            625,
            BLUE,
            self.font,
            True
        )

        self.text(

            "Move = Reset countdown",

            WIDTH // 2,
            665,
            MUTED,
            self.font,
            True
        )

        self.text(

            "ESC - Cancel",

            WIDTH // 2,
            715,
            MUTED,
            self.small,
            True
        )

    # ======================================
    # Original Line UI
    # ======================================

    def draw_game(self):

        super().draw_game()

        pygame.draw.rect(

            self.screen,

            (10, 14, 24),

            (925, 15, 150, 40)
        )

        self.text(

            "V0.13.0",

            990,
            35,
            MUTED,
            self.small,
            True
        )

        if (

            self.state == "playing"

            and self.now()
                < self.start_banner_until

        ):

            self.panel(
                350,
                250,
                400,
                150
            )

            self.text(

                "START!",

                WIDTH // 2,
                325,
                CORRECT_COLOR,
                self.title_font,
                True
            )

    # ======================================
    # Main loop
    # ======================================

    def run(self):

        try:

            while self.running:

                for event in pygame.event.get():

                    if event.type == pygame.QUIT:

                        self.running = False

                    elif event.type == pygame.KEYDOWN:

                        self.handle_key(event.key)

                if not self.running:

                    break

                self.process_serial()

                if self.state == "playing":

                    self.update_misses()

                    all_finished = all(

                        note["status"] != "pending"

                        for note in self.notes
                    )

                    if (

                        all_finished

                        and not pygame.mixer.music.get_busy()

                    ):

                        self.state = "results"

                self.draw_background()

                if self.state == "menu":

                    self.draw_menu()

                elif self.state == "countdown":

                    self.draw_countdown()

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

            if self.state == "countdown":

                self.cancel_countdown()

            self.save_log()

            save_settings(self.settings)

            self.serial.close()

            pygame.mixer.music.stop()

            pygame.quit()


# ==========================================
# Entry Point
# ==========================================

if __name__ == "__main__":

    game = CountdownGame()

    game.run()