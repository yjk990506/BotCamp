"""Minimal Minecraft RCON client (one persistent connection; the node rcon.js starts a process per command)."""
import socket, struct, os


class Rcon:
    def __init__(self, host="127.0.0.1", port=25576, password=None):
        self.s = socket.create_connection((host, port)); self.i = 0
        if self._req(3, password or os.environ["RCON_PW"]) is None: raise RuntimeError("rcon auth failed")

    def _pkt(self):
        n = struct.unpack("<i", self._read(4))[0]; d = self._read(n)
        rid, _ = struct.unpack("<ii", d[:8]); return rid, d[8:-2].decode("utf8", "replace")

    def _read(self, n):
        b = b""
        while len(b) < n:
            c = self.s.recv(n - len(b))
            if not c: raise RuntimeError("rcon closed")
            b += c
        return b

    def _req(self, typ, body):
        self.i += 1; p = struct.pack("<ii", self.i, typ) + body.encode() + b"\0\0"
        self.s.sendall(struct.pack("<i", len(p)) + p)
        rid, out = self._pkt()
        if typ == 3 and rid == -1: return None
        return out

    def __call__(self, cmd): return self._req(2, cmd)
