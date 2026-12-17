"""Keyboard episode controls (lehome dataset_record.py key bindings)."""

from __future__ import annotations

import logging
import os
import select
import sys
import threading
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class EpisodeFlags:
    """Shared flags between keyboard thread and record loop."""

    start: bool = False
    success: bool = False
    remove: bool = False
    delete_last: bool = False
    abort: bool = False


class EpisodeKeyboard:
    """
    Register keys (defaults; a viewer that already uses them can pass others):
      S — start / resume logging frames for the current episode
      N — finish episode (save on next loop tick)
      D — discard buffered frames and re-record current episode
      delete_last (off unless given a key) — delete the last saved take (humanoid-record uses D)
      ESC — stop session and finalize dataset (esc_aborts=False ignores it)

    terminal=True: when stdin is a terminal, read the keys from it (one key, no Enter) instead of the whole
    desktop. pynput hears no key typed into a native Wayland window, and only keys meant for this program count.
    """

    def __init__(self, flags: EpisodeFlags, start: str = "s", save: str = "n", discard: str | None = "d",
                 esc_aborts: bool = True, delete_last: str | None = None, terminal: bool = False) -> None:
        self.flags = flags
        keys = {start: "start", save: "success", discard: "remove", delete_last: "delete_last"}
        self._keys = {k: v for k, v in keys.items() if k is not None}
        self._esc_aborts = esc_aborts
        self._terminal = terminal
        self._listener = None
        self._pynput = None
        self._tty = None   # (fd, saved termios attributes) while reading the terminal
        self._tty_stop = threading.Event()

    def _press_esc(self) -> bool:
        """Handle ESC; True when it aborted (the reader then stops)."""
        if not self._esc_aborts:
            return False
        self.flags.abort = True
        logger.info("[ESC] Abort recording.")
        return True

    def _press_char(self, char: str) -> None:
        flag = self._keys.get(char.lower())
        if flag is not None:
            setattr(self.flags, flag, True)
            logger.info("[%s] %s", char.upper(), flag)

    def _start_terminal(self) -> None:
        import termios
        import tty

        fd = sys.stdin.fileno()
        self._tty = (fd, termios.tcgetattr(fd))
        tty.setcbreak(fd)   # one key at a time, no echo; Ctrl+C still interrupts
        self._tty_stop.clear()

        def read() -> None:
            while not self._tty_stop.is_set():
                if not select.select([fd], [], [], 0.1)[0]:
                    continue
                char = os.read(fd, 1).decode(errors="ignore")
                if char == "\x1b":
                    # A lone ESC aborts; arrow and function keys send ESC plus more bytes at once: ignore those.
                    if select.select([fd], [], [], 0.05)[0]:
                        os.read(fd, 32)
                    elif self._press_esc():
                        return
                elif char:
                    self._press_char(char)

        threading.Thread(target=read, name="episode-keys", daemon=True).start()

    def start(self) -> bool:
        if self._terminal and sys.stdin.isatty():
            self._start_terminal()
            logger.info("Keys are read from this terminal: keep it focused.")
            return True
        try:
            from pynput import keyboard as kb
        except ImportError:
            logger.warning(
                "pynput not installed; keyboard controls disabled. "
                "Use timed mode (--episode_time_s) or pip install pynput."
            )
            return False

        self._pynput = kb

        def on_press(key):
            try:
                if key == kb.Key.esc:
                    return False if self._press_esc() else None
                char = getattr(key, "char", None)
                if char:
                    self._press_char(char)
            except Exception:
                logger.exception("Keyboard callback error")

        self._listener = kb.Listener(on_press=on_press)
        self._listener.daemon = True
        self._listener.start()
        return True

    def stop(self) -> None:
        if self._tty is not None:
            import termios

            self._tty_stop.set()
            fd, saved = self._tty
            termios.tcsetattr(fd, termios.TCSADRAIN, saved)
            self._tty = None
        if self._listener is not None:
            self._listener.stop()
            self._listener = None
