import json
import subprocess
import threading
import time

from streams import HERE, INTERFACE, SDK


class Motor:
    requires_front = True

    def __init__(self):
        self.proc = subprocess.Popen(
            [SDK, "-B", HERE / "motor_bridge.py", INTERFACE],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            bufsize=0,
        )
        self.fault = None
        self.ready = False
        self.waiting = 0
        self.last_ack = 0
        self.moving = False
        self.created = time.monotonic()
        threading.Thread(target=self.feedback, daemon=True).start()

    def feedback(self):
        for line in self.proc.stdout:
            if line.strip() == b"READY":
                self.ready = True
            if line.startswith(b"FAULT "):
                self.fault = line[6:].decode(errors="replace").strip()
            if line.startswith(b"ACK "):
                self.last_ack = float(line.split()[1])

    def check(self):
        now = time.monotonic()
        if self.waiting and self.last_ack >= self.waiting:
            self.waiting = 0
        if (
            self.fault
            or self.proc.poll() is not None
            or (not self.ready and now - self.created > 5)
            or (self.waiting and now - self.waiting > 0.6)
        ):
            raise RuntimeError("底盘未确认，请立即用遥控器接管")

    def send(self, speed, deadline=None):
        self.check()
        if not self.ready or (not any(speed) and not self.moving):
            return
        now = time.monotonic()
        self.waiting = self.waiting or now
        self.proc.stdin.write((json.dumps([now, speed, deadline]) + "\n").encode())
        self.moving = any(speed)

    def close(self):
        self.proc.stdin.close()
        try:
            if self.proc.wait(timeout=1.5) != 0:
                raise RuntimeError("停车未确认")
        finally:
            self.proc.stdout.close()
