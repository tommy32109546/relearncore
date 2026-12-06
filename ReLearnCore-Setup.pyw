"""
ReLearnCore easy setup app (Windows).

Standard library only (tkinter + urllib + subprocess). No extra packages are
needed to open this window. The buttons install the Python requirements,
start/stop the local API, open the dashboard, and add a desktop shortcut.

Everything stays on 127.0.0.1. Nothing is sent anywhere.

ReLearnCore is a local, provenance-safe memory and self-training system. It
does not use a cloud model. It remembers exactly what it is taught, labels
invented text as NOT VERIFIED, and runs entirely on your own computer.
"""

import os
import pathlib
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser

import tkinter as tk
from tkinter import scrolledtext

BASE = pathlib.Path(__file__).resolve().parent
HOST = "127.0.0.1"
PORT = 11435
HEALTH_URL = f"http://{HOST}:{PORT}/health"
UI_URL = f"http://{HOST}:{PORT}/ui"
LINKS = [
    ("YouTube", "https://www.youtube.com/@gamebeast4510"),
    ("Itch.io", "https://web-of-fear.itch.io"),
    ("GameJolt", "https://gamejolt.com/@tommy32109546/games"),
    ("Donate (optional)", "https://www.paypal.com/ncp/payment/9FFKCMQL5FXLJ"),
]
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

_proc = None


def _sibling(name):
    exe = pathlib.Path(sys.executable)
    candidate = exe.with_name(name)
    return candidate if candidate.exists() else None


def python_console():
    """Return python.exe when the app was opened with pythonw.exe."""
    if pathlib.Path(sys.executable).name.lower() == "pythonw.exe":
        found = _sibling("python.exe")
        if found:
            return str(found)
    return sys.executable


def python_window():
    """Return pythonw.exe when available, so shortcuts do not show a console."""
    if pathlib.Path(sys.executable).name.lower() == "python.exe":
        found = _sibling("pythonw.exe")
        if found:
            return str(found)
    return sys.executable


def is_running(timeout=1.5):
    try:
        with urllib.request.urlopen(HEALTH_URL, timeout=timeout) as resp:
            return resp.status == 200
    except Exception:
        return False


class App:
    def __init__(self, root):
        self.root = root
        root.title("ReLearnCore Setup")
        root.geometry("820x680")
        root.minsize(720, 600)

        header = tk.Frame(root, padx=16, pady=12)
        header.pack(fill="x")
        tk.Label(
            header, text="ReLearnCore", font=("Segoe UI", 20, "bold")
        ).pack(anchor="w")
        tk.Label(
            header,
            text="A local, provenance-safe memory and self-training system.",
            font=("Segoe UI", 10, "bold"),
        ).pack(anchor="w")
        tk.Label(
            header,
            text=(
                "It runs on your own computer and talks only to 127.0.0.1. "
                "It remembers exactly what it is taught, labels invented text as "
                "NOT VERIFIED, and never sends prompts or memory to a cloud model."
            ),
            font=("Segoe UI", 9),
            justify="left",
            wraplength=760,
        ).pack(anchor="w", pady=(6, 0))

        info = tk.LabelFrame(root, text=" What you can do here ", padx=10, pady=8)
        info.pack(fill="x", padx=16, pady=(0, 8))
        tk.Label(
            info,
            text=(
                "1. Install / Repair installs torch, numpy and Pillow (one time).\n"
                "2. Start ReLearnCore runs the local server and opens the dashboard.\n"
                "Stop closes it. Create Desktop Shortcut adds ReLearnCore to your Desktop.\n"
                "The dashboard shows health, memory, training progress and the neuron network."
            ),
            font=("Segoe UI", 9),
            justify="left",
            wraplength=740,
        ).pack(anchor="w")

        self.status = tk.StringVar(value="Checking...")
        tk.Label(
            root,
            textvariable=self.status,
            anchor="w",
            padx=16,
            font=("Segoe UI", 10, "bold"),
        ).pack(fill="x")

        grid = tk.Frame(root, padx=16, pady=8)
        grid.pack(fill="x")
        buttons = [
            ("1. Install / Repair", self.install, 0, 0),
            ("2. Start ReLearnCore", self.start, 0, 1),
            ("Stop ReLearnCore", self.stop, 0, 2),
            ("Open Dashboard", self.open_ui, 1, 0),
            ("Create Desktop Shortcut", self.shortcut, 1, 1),
            ("Open Folder", self.open_folder, 1, 2),
            ("Open README", self.open_readme, 2, 0),
            ("Open Privacy Notice", self.open_privacy, 2, 1),
            ("Open License (MIT)", self.open_license, 2, 2),
        ]
        for text, command, row, col in buttons:
            tk.Button(grid, text=text, command=command, width=24, height=2).grid(
                row=row, column=col, padx=4, pady=4, sticky="ew"
            )
        for col in range(3):
            grid.columnconfigure(col, weight=1)

        links = tk.Frame(root, padx=16)
        links.pack(fill="x")
        tk.Label(links, text="Find the author:", font=("Segoe UI", 9, "bold")).pack(
            side="left"
        )
        for text, url in LINKS:
            tk.Button(
                links,
                text=text,
                relief="flat",
                fg="#0645ad",
                cursor="hand2",
                command=lambda u=url: webbrowser.open(u),
            ).pack(side="left", padx=(8, 0))

        tk.Label(root, text="Log", anchor="w", padx=16).pack(fill="x", pady=(8, 0))
        self.log_box = scrolledtext.ScrolledText(
            root, height=12, wrap="word", font=("Consolas", 9)
        )
        self.log_box.pack(fill="both", expand=True, padx=16, pady=(0, 14))
        self.log_box.configure(state="disabled")

        self.log("ReLearnCore setup is ready.")
        self.log(f"Folder: {BASE}")
        if is_running():
            self.log(f"ReLearnCore already answers at {UI_URL}")
        self.refresh_status()
        self.root.after(4000, self.periodic)

    # ---------- helpers ----------
    def log(self, text):
        def write():
            self.log_box.configure(state="normal")
            self.log_box.insert("end", str(text).rstrip() + "\n")
            self.log_box.see("end")
            self.log_box.configure(state="disabled")

        self.root.after(0, write)

    def refresh_status(self):
        running = is_running()
        self.status.set(
            f"Status: RUNNING on http://{HOST}:{PORT}"
            if running
            else "Status: stopped"
        )
        return running

    def periodic(self):
        try:
            self.refresh_status()
        finally:
            self.root.after(4000, self.periodic)

    def run_bg(self, target):
        threading.Thread(target=target, daemon=True).start()

    # ---------- actions ----------
    def install(self):
        def work():
            self.log("Installing requirements (torch, numpy, Pillow)...")
            self.log("This can take a while the first time. torch is a large download.")
            cmd = [
                python_console(),
                "-m",
                "pip",
                "install",
                "--upgrade",
                "-r",
                str(BASE / "requirements.txt"),
            ]
            try:
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(BASE),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    creationflags=NO_WINDOW,
                )
                for line in proc.stdout:
                    line = line.rstrip()
                    if line:
                        self.log(line)
                code = proc.wait()
                self.log(f"Install finished with exit code {code}.")
                if code != 0:
                    self.log(
                        "If this failed, install Python 3 from python.org, tick "
                        "'Add python.exe to PATH', and try again."
                    )
            except Exception as exc:
                self.log(f"Install error: {exc}")

        self.run_bg(work)

    def start(self):
        global _proc
        if self.refresh_status():
            self.log("Already running.")
            self.open_ui()
            return

        def work():
            global _proc
            logs = BASE / "logs"
            logs.mkdir(parents=True, exist_ok=True)
            out = open(logs / "setup_stdout.log", "ab")
            err = open(logs / "setup_stderr.log", "ab")
            cmd = [
                python_console(),
                str(BASE / "api_v33.py"),
                "--host",
                HOST,
                "--port",
                str(PORT),
                "--model",
                "v33-learner:latest",
                "--no-web",
                "--open-ui",
            ]
            self.log("Starting ReLearnCore...")
            try:
                _proc = subprocess.Popen(
                    cmd,
                    cwd=str(BASE),
                    stdout=out,
                    stderr=err,
                    creationflags=NO_WINDOW,
                )
            except Exception as exc:
                self.log(f"Could not start: {exc}")
                return
            for _ in range(90):
                if is_running(2):
                    self.log(f"ReLearnCore is up at http://{HOST}:{PORT}")
                    self.refresh_status()
                    self.open_ui()
                    return
                if _proc.poll() is not None:
                    self.log(
                        "ReLearnCore stopped during startup. Install/Repair is "
                        "probably needed, or read the log below."
                    )
                    break
                time.sleep(1)
            self.log(f"Check {logs / 'setup_stderr.log'} for details.")
            self.refresh_status()

        self.run_bg(work)

    def stop(self):
        def work():
            self.log("Stopping ReLearnCore...")
            try:
                ps = (
                    "$c=Get-NetTCPConnection -LocalPort %d -State Listen "
                    "-ErrorAction SilentlyContinue; "
                    "if($c){$p=$c.OwningProcess|Select-Object -First 1;"
                    "Stop-Process -Id $p -Force; Write-Output ('stopped ' + $p)}"
                    "else{Write-Output 'not running'}" % PORT
                )
                out = subprocess.run(
                    ["powershell", "-NoProfile", "-Command", ps],
                    capture_output=True,
                    text=True,
                    timeout=30,
                    creationflags=NO_WINDOW,
                )
                self.log((out.stdout or out.stderr or "").strip() or "done")
            except Exception as exc:
                self.log(f"Stop error: {exc}")
            self.refresh_status()

        self.run_bg(work)

    def open_ui(self):
        webbrowser.open(UI_URL)

    def open_folder(self):
        try:
            os.startfile(str(BASE))
        except Exception as exc:
            self.log(f"Could not open folder: {exc}")

    def open_readme(self):
        self._open_file("README.md")

    def open_privacy(self):
        self._open_file("PRIVACY_NOTICE.md")

    def open_license(self):
        self._open_file("LICENSE.md")

    def _open_file(self, name):
        try:
            os.startfile(str(BASE / name))
        except Exception as exc:
            self.log(f"Could not open {name}: {exc}")

    def shortcut(self):
        def work():
            desktop = pathlib.Path(os.path.expanduser("~")) / "Desktop"
            target = BASE / "api_v33.py"
            lnk = desktop / "ReLearnCore.lnk"
            ps = (
                "$ws=New-Object -ComObject WScript.Shell;"
                f"$s=$ws.CreateShortcut('{lnk}');"
                f"$s.TargetPath='{python_window()}';"
                f"$s.Arguments='\"{target}\" --host {HOST} --port {PORT} --open-ui';"
                f"$s.WorkingDirectory='{BASE}';"
                "$s.Description='Start ReLearnCore';"
                "$s.Save()"
            )
            try:
                out = subprocess.run(
                    ["powershell", "-NoProfile", "-Command", ps],
                    capture_output=True,
                    text=True,
                    timeout=30,
                    creationflags=NO_WINDOW,
                )
                if lnk.exists():
                    self.log(f"Desktop shortcut created: {lnk}")
                else:
                    self.log(
                        "Shortcut failed: "
                        + (out.stderr or "unknown error").strip()
                    )
            except Exception as exc:
                self.log(f"Shortcut error: {exc}")

        self.run_bg(work)


def main():
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
