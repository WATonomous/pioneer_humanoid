"""Read-only desktop monitor for the LeaderArm preview's encoder feed."""
from __future__ import annotations

import argparse
from pathlib import Path
import tempfile
import time
import tkinter as tk
from dataclasses import dataclass

CHANNELS = (("A", 2), ("B", 3), ("C", 1), ("D", 5), ("E", 4), ("F", 7), ("G", 6), ("H", 8))
JOINT_NAMES = {
    1: "Shoulder roll",
    2: "Shoulder pitch",
    3: "Bicep yaw",
    4: "Wrist roll",
    8: "Forearm yaw",
    5: "Bicep pitch",
    6: "Gripper",
    7: "Wrist pitch",
}
COUNTS_PER_TURN = 4096
LIVE_SECONDS = 0.8
POLL_MS = 85

BACKGROUND = "#131923"
PANEL = "#1b2332"
HEADER = "#243044"
TEXT = "#f0f4fa"
MUTED = "#a3b1c4"
DIM = "#7e8da3"
LIVE = "#7fe1b1"
AMBER = "#efc483"


def encoder_degrees(count: int) -> float:
    return (count % COUNTS_PER_TURN) * 360.0 / COUNTS_PER_TURN


def latest_feed() -> Path | None:
    feeds = Path(tempfile.gettempdir()).glob("leaderarm-step-sim-*/joint_sweep.csv")
    return max(feeds, key=lambda path: path.stat().st_mtime_ns, default=None)


@dataclass
class Reading:
    count: int
    received_at: float


class EncoderFeed:
    def __init__(self, path: Path):
        self.path = path
        self.offset = 0
        self.file_id = None
        self.pending = b""
        self.last_frame = None
        self.last_timestamp = None
        self.readings: dict[str, Reading] = {}

    def poll(self, now: float) -> None:
        try:
            info = self.path.stat()
            identity = (info.st_dev, info.st_ino)
            if self.file_id is None:
                self.file_id = identity
                self.offset = info.st_size
                return
            if identity != self.file_id or info.st_size < self.offset:
                self.file_id = identity
                self.offset = 0
                self.pending = b""
                self.last_frame = self.last_timestamp = None
                self.readings.clear()
            with self.path.open("rb") as stream:
                stream.seek(self.offset)
                chunk = stream.read(64 * 1024)
                self.offset = stream.tell()
        except OSError:
            return
        if not chunk:
            return
        lines = (self.pending + chunk).split(b"\n")
        self.pending = lines.pop()
        for line in lines:
            self._read_line(line, now)

    def _read_line(self, line: bytes, now: float) -> None:
        parts = line.rstrip(b"\r").split(b",")
        if len(parts) != len(CHANNELS) + 1:
            return
        try:
            timestamp = float(parts[0])
        except ValueError:
            return
        if self.last_timestamp is not None and timestamp < self.last_timestamp:
            self.readings.clear()
        self.last_timestamp = timestamp
        self.last_frame = now
        for (channel, _), value in zip(CHANNELS, parts[1:]):
            if value:
                try:
                    self.readings[channel] = Reading(int(value), now)
                except ValueError:
                    continue

    def live(self, now: float) -> dict[str, Reading]:
        return {label: reading for label, reading in self.readings.items()
                if now - reading.received_at <= LIVE_SECONDS}


class Monitor:
    def __init__(self, root: tk.Tk, source: Path):
        self.root = root
        self.feed = EncoderFeed(source)
        self.cells = {}
        root.title("LeaderArm Encoder Monitor")
        root.configure(bg=BACKGROUND)
        root.minsize(645, 460)
        x = max(20, root.winfo_screenwidth() - 749)
        root.geometry(f"710x480+{x}+74")

        content = tk.Frame(root, bg=BACKGROUND, padx=20, pady=17)
        content.pack(fill="both", expand=True)
        heading = tk.Frame(content, bg=BACKGROUND)
        heading.pack(fill="x", pady=(0, 13))
        tk.Label(heading, text="LeaderArm encoders", font=("Segoe UI", 18, "bold"),
                 fg=TEXT, bg=BACKGROUND).pack(side="left")
        self.summary = tk.Label(heading, text="Waiting for feed", font=("Segoe UI", 10, "bold"),
                                fg=AMBER, bg=BACKGROUND)
        self.summary.pack(side="right", pady=(4, 0))

        table = tk.Frame(content, bg=PANEL, highlightbackground=HEADER, highlightthickness=1)
        table.pack(fill="both", expand=True)
        for index, name in enumerate(("Channel", "Bus ID", "Joint", "Raw count", "Angle", "Status")):
            table.grid_columnconfigure(index, weight=(1, 1, 3, 2, 2, 2)[index])
            tk.Label(table, text=name, anchor="w", padx=12, pady=8,
                     font=("Segoe UI", 9, "bold"), fg=MUTED, bg=HEADER).grid(row=0, column=index, sticky="nsew")
        for index, (channel, device_id) in enumerate(CHANNELS, 1):
            table.grid_rowconfigure(index, weight=1)
            row_color = PANEL if index % 2 else "#1e2839"
            for column, val in enumerate((channel, str(device_id), JOINT_NAMES.get(device_id, "Unassigned"), "—", "—", "Offline")):
                font = ("Consolas", 13) if column in (3, 4) else ("Segoe UI", 10, "bold")
                cell = tk.Label(table, text=val, anchor="w", padx=12, pady=4, font=font,
                                fg=TEXT if column <= 2 else DIM, bg=row_color)
                cell.grid(row=index, column=column, sticky="nsew")
                self.cells[channel, column] = cell

        footer = tk.Frame(content, bg=BACKGROUND)
        footer.pack(fill="x", pady=(10, 0))
        self.feed_status = tk.Label(footer, text="Waiting for live samples from MuJoCo", font=("Segoe UI", 9),
                                    fg=MUTED, bg=BACKGROUND)
        self.feed_status.pack(side="left")
        tk.Label(footer, text="4,096 counts / turn", font=("Segoe UI", 9),
                 fg=MUTED, bg=BACKGROUND).pack(side="right")
        self.tick()

    def tick(self) -> None:
        now = time.monotonic()
        self.feed.poll(now)
        active = self.feed.live(now)
        feed_live = self.feed.last_frame is not None and now - self.feed.last_frame <= LIVE_SECONDS
        self.summary.configure(text=f"{len(active)}/{len(CHANNELS)} live", fg=LIVE if active else AMBER)
        self.feed_status.configure(text="COM3  ·  MuJoCo feed" if feed_live else "Waiting for live samples from MuJoCo")
        for label, device_id in CHANNELS:
            reading = active.get(label)
            if reading:
                status = "Live"
                values = (f"{reading.count:,}", f"{encoder_degrees(reading.count):.1f}°", status)
            else:
                values = ("—", "—", "Offline")
            for column, value in enumerate(values, 3):
                if column == 5:
                    color = LIVE if reading else DIM
                else:
                    color = TEXT if reading else DIM
                cell = self.cells[label, column]
                if cell.cget("text") != value:
                    cell.configure(text=value, fg=color)
        self.root.after(POLL_MS, self.tick)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="MuJoCo encoder CSV to monitor")
    args = parser.parse_args()
    source = args.source or latest_feed()
    root = tk.Tk()
    if source is None:
        from tkinter import messagebox
        root.withdraw()
        messagebox.showinfo("LeaderArm Encoder Monitor", "Open the LeaderArm MuJoCo preview to start the encoder feed.")
        root.destroy()
        return
    Monitor(root, source)
    root.mainloop()


if __name__ == "__main__":
    main()

