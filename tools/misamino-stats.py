#!/usr/bin/env python3
"""
Read-only memory telemetry & match statistics reader for MisaMino V1.4.5 (x86).

Strictly READ-ONLY (PROCESS_VM_READ | PROCESS_QUERY_INFORMATION) — never writes
to target process memory. Locates Player[0] and Player[1] (stride 0x4420) via
verified constant struct signature and reads all scoreboard metrics + game count.
"""
from __future__ import annotations

import argparse
import ctypes
import ctypes.wintypes as wt
import json
import struct
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

# Windows API constants (strictly read-only memory access)
PROCESS_VM_READ = 0x0010
PROCESS_QUERY_INFORMATION = 0x0400
TH32CS_SNAPPROCESS = 0x00000002
MEM_COMMIT = 0x1000
MEM_PRIVATE = 0x20000
PAGE_READWRITE = 0x04
PAGE_GUARD = 0x100
WM_KEYDOWN = 0x0100
WM_KEYUP = 0x0101
VK_F2 = 0x71

# Verified MisaMino V1.4.5 (x86) Player struct layout (stride = 0x4420)
PLAYER_STRIDE = 0x4420
# Verified field offsets within each Player struct (from scoreboard sprintf @ 0x0040B026..0x0040B155)
OFF_STATE = 0x0000        # int32: 4 = Game Over / Dead
OFF_FIELD_W = 0x09D0      # int8: 10
OFF_FIELD_H = 0x09D1      # int8: 22
OFF_FIELD_MASK = 0x09D8   # uint32: 0x000003FF ((1 << 10) - 1)
OFF_COMBO = 0x390C        # int32: current/displayed Combo
OFF_FRAMES = 0x3914       # int32: elapsed frames (60 fps)
OFF_CLEAR = 0x3934        # int32: Clear
OFF_B2B = 0x3938          # int32: B2B
OFF_CBA = 0x393C          # int32: CbA (Combo Attack)
OFF_T0 = 0x3940           # int32: T0 (T-Spin Mini / 0)
OFF_T1 = 0x3944           # int32: T1 (T-Spin Single)
OFF_T2 = 0x3948           # int32: T2 (T-Spin Double)
OFF_T3 = 0x394C           # int32: T3 (T-Spin Triple)
OFF_S1 = 0x3954           # int32: 1 (Single)
OFF_S2 = 0x3958           # int32: 2 (Double)
OFF_S3 = 0x395C           # int32: 3 (Triple)
OFF_S4 = 0x3960           # int32: 4 (Tetris)
OFF_NEED_THINK = 0x39A4   # int32: 0=idle, 1=need think, 2=re-think after attack
OFF_PIECES = 0x39A8       # int32: piece count (1-based on spawn)
OFF_WIN = 0x39BC          # int32: Win count
OFF_TOTAL_LINES = 0x39C0  # int32: Total cleared lines (APL denominator)
OFF_ATT = 0x39C4          # int32: Att (total attack)
OFF_SENT = 0x39C8         # int32: Sent
OFF_RECV = 0x39CC         # int32: Recv
OFF_NAME_STR = 0x43EC     # MSVC x86 std::string (24 bytes: buf[16]/ptr, size, cap)

kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
user32 = ctypes.WinDLL("user32", use_last_error=True)


class PROCESSENTRY32W(ctypes.Structure):
    _fields_ = [
        ("dwSize", wt.DWORD),
        ("cntUsage", wt.DWORD),
        ("th32ProcessID", wt.DWORD),
        ("th32DefaultHeapID", ctypes.c_size_t),
        ("th32ModuleID", wt.DWORD),
        ("cntThreads", wt.DWORD),
        ("th32ParentProcessID", wt.DWORD),
        ("pcPriClassBase", wt.LONG),
        ("dwFlags", wt.DWORD),
        ("szExeFile", wt.WCHAR * 260),
    ]


class MEMORY_BASIC_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("BaseAddress", ctypes.c_void_p),
        ("AllocationBase", ctypes.c_void_p),
        ("AllocationProtect", wt.DWORD),
        ("PartitionId", wt.WORD),
        ("RegionSize", ctypes.c_size_t),
        ("State", wt.DWORD),
        ("Protect", wt.DWORD),
        ("Type", wt.DWORD),
    ]


kernel32.CreateToolhelp32Snapshot.argtypes = [wt.DWORD, wt.DWORD]
kernel32.CreateToolhelp32Snapshot.restype = wt.HANDLE
kernel32.Process32FirstW.argtypes = [wt.HANDLE, ctypes.POINTER(PROCESSENTRY32W)]
kernel32.Process32FirstW.restype = wt.BOOL
kernel32.Process32NextW.argtypes = [wt.HANDLE, ctypes.POINTER(PROCESSENTRY32W)]
kernel32.Process32NextW.restype = wt.BOOL
kernel32.OpenProcess.argtypes = [wt.DWORD, wt.BOOL, wt.DWORD]
kernel32.OpenProcess.restype = wt.HANDLE
kernel32.CloseHandle.argtypes = [wt.HANDLE]
kernel32.CloseHandle.restype = wt.BOOL
kernel32.VirtualQueryEx.argtypes = [
    wt.HANDLE, ctypes.c_void_p, ctypes.POINTER(MEMORY_BASIC_INFORMATION), ctypes.c_size_t
]
kernel32.VirtualQueryEx.restype = ctypes.c_size_t
kernel32.ReadProcessMemory.argtypes = [
    wt.HANDLE, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t)
]
kernel32.ReadProcessMemory.restype = wt.BOOL

EnumWindowsProc = ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)
user32.EnumWindows.argtypes = [EnumWindowsProc, wt.LPARAM]
user32.EnumWindows.restype = wt.BOOL
user32.GetWindowThreadProcessId.argtypes = [wt.HWND, ctypes.POINTER(wt.DWORD)]
user32.GetWindowThreadProcessId.restype = wt.DWORD
user32.IsWindowVisible.argtypes = [wt.HWND]
user32.IsWindowVisible.restype = wt.BOOL
user32.PostMessageW.argtypes = [wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM]
user32.PostMessageW.restype = wt.BOOL


def find_main_hwnd(pid: int) -> int | None:
    found: list[int] = []

    @EnumWindowsProc
    def _cb(hwnd, _lp):
        wpid = wt.DWORD(0)
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(wpid))
        if wpid.value == pid and user32.IsWindowVisible(hwnd):
            found.append(int(hwnd))
            return False
        return True

    user32.EnumWindows(_cb, 0)
    return found[0] if found else None


def send_f2(pid: int) -> bool:
    """Send F2 keypress to start/restart a MisaMino match (pure window message, zero memory write)."""
    hwnd = find_main_hwnd(pid)
    if not hwnd:
        return False
    lparam_dn = (0x3C << 16) | 1
    lparam_up = (0x3C << 16) | 1 | (1 << 30) | (1 << 31)
    user32.PostMessageW(hwnd, WM_KEYDOWN, VK_F2, lparam_dn)
    time.sleep(0.05)
    user32.PostMessageW(hwnd, WM_KEYUP, VK_F2, lparam_up)
    return True


def find_process_id(exe_name: str = "misamino_V1.4.5.exe") -> int | None:
    snap = kernel32.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
    if snap == wt.HANDLE(-1).value:
        return None
    try:
        pe = PROCESSENTRY32W()
        pe.dwSize = ctypes.sizeof(pe)
        if not kernel32.Process32FirstW(snap, ctypes.byref(pe)):
            return None
        target = exe_name.lower()
        while True:
            if pe.szExeFile.lower() == target:
                return int(pe.th32ProcessID)
            if not kernel32.Process32NextW(snap, ctypes.byref(pe)):
                break
        return None
    finally:
        kernel32.CloseHandle(snap)


@dataclass
class PlayerStats:
    name: str
    state: int
    win: int
    pieces: int
    frames: int
    pps: float
    apm: float
    att: int
    sent: int
    recv: int
    apl: float
    app: float
    combo: int
    clear: int
    cba: int
    b2b: int
    t0: int
    t1: int
    t2: int
    t3: int
    s1: int
    s2: int
    s3: int
    s4: int
    total_lines: int


class MisaMinoReader:
    """Strictly read-only memory reader for MisaMino V1.4.5."""

    def __init__(self, pid: int):
        self.pid = pid
        self.handle = kernel32.OpenProcess(PROCESS_VM_READ | PROCESS_QUERY_INFORMATION, False, pid)
        if not self.handle:
            raise OSError(f"OpenProcess(READ) failed for PID {pid}, err={ctypes.get_last_error()}")
        self.p0_base: int | None = None

    def close(self) -> None:
        if self.handle:
            kernel32.CloseHandle(self.handle)
            self.handle = None

    def __enter__(self) -> "MisaMinoReader":
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def read_bytes(self, addr: int, size: int) -> bytes | None:
        buf = ctypes.create_string_buffer(size)
        nread = ctypes.c_size_t(0)
        ok = kernel32.ReadProcessMemory(self.handle, ctypes.c_void_p(addr), buf, size, ctypes.byref(nread))
        if not ok or nread.value != size:
            return None
        return buf.raw

    def _read_std_string(self, addr: int) -> str:
        raw = self.read_bytes(addr, 24)
        if not raw:
            return ""
        size, cap = struct.unpack_from("<II", raw, 16)
        if size == 0 or size > 256:
            return ""
        if cap < 16:
            data = raw[:size]
        else:
            ptr = struct.unpack_from("<I", raw, 0)[0]
            data = self.read_bytes(ptr, size) or b""
        return data.split(b"\x00", 1)[0].decode("gbk", errors="replace")

    def locate_players(self) -> int:
        """Scan committed private RW heap pages for Player[0] + Player[1]."""
        mbi = MEMORY_BASIC_INFORMATION()
        mbi_size = ctypes.sizeof(mbi)
        addr = 0x00010000
        # 32-bit process user address space limit
        max_addr = 0x7FFF0000
        while addr < max_addr:
            ret = kernel32.VirtualQueryEx(self.handle, ctypes.c_void_p(addr), ctypes.byref(mbi), mbi_size)
            if not ret:
                break
            base = int(mbi.BaseAddress or 0)
            size = int(mbi.RegionSize or 0)
            next_addr = base + max(size, 0x1000)
            if (
                mbi.State == MEM_COMMIT
                and mbi.Type == MEM_PRIVATE
                and (mbi.Protect & PAGE_READWRITE)
                and not (mbi.Protect & PAGE_GUARD)
                and PLAYER_STRIDE * 2 <= size <= 64 * 1024 * 1024
            ):
                blob = self.read_bytes(base, size)
                if blob:
                    # Universal style-independent invariant:
                    # P0 and P1 (= P0 + 0x4420) both have GameField (w=10, h=22, m_w_mask=0x3FF)
                    wh_pat = b"\x0a\x16"
                    pos = 0
                    while True:
                        idx = blob.find(wh_pat, pos)
                        if idx < 0:
                            break
                        pos = idx + 1
                        if idx < OFF_FIELD_W:
                            continue
                        rel0 = idx - OFF_FIELD_W
                        rel1 = rel0 + PLAYER_STRIDE
                        if rel1 + PLAYER_STRIDE > len(blob):
                            continue
                        if (
                            blob[rel1 + OFF_FIELD_W : rel1 + OFF_FIELD_W + 2] == wh_pat
                            and struct.unpack_from("<I", blob, rel0 + OFF_FIELD_MASK)[0] == 0x3FF
                            and struct.unpack_from("<I", blob, rel1 + OFF_FIELD_MASK)[0] == 0x3FF
                        ):
                            self.p0_base = base + rel0
                            return self.p0_base
            addr = next_addr
        raise RuntimeError("Could not locate MisaMino Player[0..1] in process heap (is game initialized?)")

    def _parse_player(self, base: int) -> PlayerStats:
        head = self.read_bytes(base, 4)
        block = self.read_bytes(base + 0x3908, 0xCC)
        if not head or not block:
            raise RuntimeError("ReadProcessMemory failed (process may have exited)")
        state = struct.unpack_from("<i", head, 0)[0]

        def i32(off: int) -> int:
            return struct.unpack_from("<i", block, off - 0x3908)[0]

        combo = i32(OFF_COMBO)
        frames = i32(OFF_FRAMES)
        clear = i32(OFF_CLEAR)
        b2b = i32(OFF_B2B)
        cba = i32(OFF_CBA)
        t0, t1, t2, t3 = i32(OFF_T0), i32(OFF_T1), i32(OFF_T2), i32(OFF_T3)
        s1, s2, s3, s4 = i32(OFF_S1), i32(OFF_S2), i32(OFF_S3), i32(OFF_S4)
        pieces = i32(OFF_PIECES)
        win = i32(OFF_WIN)
        total_lines = i32(OFF_TOTAL_LINES)
        att = i32(OFF_ATT)
        sent = i32(OFF_SENT)
        recv = i32(OFF_RECV)

        pps = ((pieces - 1) * 60.0 / frames) if frames > 0 else 0.0
        apm = (att * 3600.0 / frames) if frames > 0 else 0.0
        apl = (att / total_lines) if total_lines > 0 else 0.0
        app = (att / pieces) if pieces > 0 else 0.0
        name = self._read_std_string(base + OFF_NAME_STR)

        return PlayerStats(
            name=name, state=state, win=win, pieces=pieces, frames=frames,
            pps=round(pps, 3), apm=round(apm, 2), att=att, sent=sent, recv=recv,
            apl=round(apl, 3), app=round(app, 4), combo=combo, clear=clear,
            cba=cba, b2b=b2b, t0=t0, t1=t1, t2=t2, t3=t3,
            s1=s1, s2=s2, s3=s3, s4=s4, total_lines=total_lines,
        )

    def read_snapshot(self) -> dict:
        if self.p0_base is None:
            self.locate_players()
        assert self.p0_base is not None
        p1 = self._parse_player(self.p0_base)
        p2 = self._parse_player(self.p0_base + PLAYER_STRIDE)
        games = p1.win + p2.win
        return {
            "ts": round(time.time(), 3),
            "pid": self.pid,
            "p0_addr": hex(self.p0_base),
            "games_completed": games,
            "gameover": (p1.state == 4 or p2.state == 4),
            "p1": asdict(p1),
            "p2": asdict(p2),
        }


def fmt_player(tag: str, p: dict) -> str:
    return (
        f"{tag} [{p['name'] or '?'}] Win={p['win']} Pcs={p['pieces']} "
        f"PPS={p['pps']:.2f} APM={p['apm']:.1f} APP={p['app']:.3f} APL={p['apl']:.2f} "
        f"Att={p['att']} Sent={p['sent']} Recv={p['recv']} "
        f"Cmb={p['combo']} Clr={p['clear']} CbA={p['cba']} B2B={p['b2b']} "
        f"T0/1/2/3={p['t0']}/{p['t1']}/{p['t2']}/{p['t3']} "
        f"1/2/3/4={p['s1']}/{p['s2']}/{p['s3']}/{p['s4']}"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Read-only MisaMino V1.4.5 stats & match monitor")
    ap.add_argument("--exe", default="misamino_V1.4.5.exe", help="Target process name")
    ap.add_argument("--pid", type=int, default=0, help="Explicit PID (optional)")
    ap.add_argument("--watch", action="store_true", help="Continuously poll stats & log each finished game")
    ap.add_argument("--auto-f2", action="store_true", help="Auto-send F2 keypress when game is over to run continuous matches")
    ap.add_argument("--games", type=int, default=0, help="Stop watching after N completed games (0 = unlimited)")
    ap.add_argument("--interval", type=float, default=0.5, help="Poll interval in seconds (with --watch)")
    ap.add_argument("--jsonl", default="", help="Append per-game completion records to JSONL file")
    ap.add_argument("--json", action="store_true", help="Output raw JSON snapshot")
    args = ap.parse_args()

    pid = args.pid or find_process_id(args.exe)
    if not pid:
        print(f"[misamino-stats] Process '{args.exe}' not found.", file=sys.stderr)
        return 1

    with MisaMinoReader(pid) as reader:
        snap = reader.read_snapshot()
        if not args.watch:
            if args.auto_f2 and snap["gameover"]:
                send_f2(pid)
            if args.json:
                print(json.dumps(snap, ensure_ascii=False, indent=2))
            else:
                print(f"PID={snap['pid']} P0={snap['p0_addr']} Games={snap['games_completed']} GameOver={snap['gameover']}")
                print(fmt_player("P1", snap["p1"]))
                print(fmt_player("P2", snap["p2"]))
            return 0

        start_games = snap["games_completed"]
        last_games = start_games
        prev_snap = snap
        last_f2_ts = 0.0
        gameover_since = time.time() if snap["gameover"] else 0.0
        records: list[dict] = []
        out_fp = Path(args.jsonl).open("a", encoding="utf-8") if args.jsonl else None
        print(f"[misamino-stats] Watching PID={pid} P0={snap['p0_addr']} (Games={last_games}, auto_f2={args.auto_f2})", flush=True)
        try:
            while True:
                now_ts = time.time()
                if args.auto_f2 and prev_snap["gameover"] and gameover_since > 0.0 and (now_ts - gameover_since) >= 0.45 and (now_ts - last_f2_ts) >= 1.5:
                    if send_f2(pid):
                        last_f2_ts = now_ts
                time.sleep(args.interval)
                try:
                    cur = reader.read_snapshot()
                except RuntimeError:
                    print("[misamino-stats] Target process exited.", flush=True)
                    break
                if cur["gameover"]:
                    if gameover_since == 0.0:
                        gameover_since = time.time()
                else:
                    gameover_since = 0.0
                if cur["games_completed"] > last_games:
                    winner = "P1" if cur["p1"]["win"] > prev_snap["p1"]["win"] else "P2"
                    # If F2 already reset piece counters on this exact poll, use prev_snap's final stats
                    snap_p1 = prev_snap["p1"] if (cur["p1"]["pieces"] < prev_snap["p1"]["pieces"] and prev_snap["p1"]["pieces"] >= 5) else cur["p1"]
                    snap_p2 = prev_snap["p2"] if (cur["p2"]["pieces"] < prev_snap["p2"]["pieces"] and prev_snap["p2"]["pieces"] >= 5) else cur["p2"]
                    rec = {
                        "game": cur["games_completed"],
                        "winner": winner,
                        "score": f"{cur['p1']['win']}-{cur['p2']['win']}",
                        "p1_end": snap_p1,
                        "p2_end": snap_p2,
                    }
                    records.append(rec)
                    print(
                        f"\n=== Game #{rec['game']} finished | Winner={winner} | Score={rec['score']} ===",
                        flush=True,
                    )
                    print(" ", fmt_player("P1", snap_p1), flush=True)
                    print(" ", fmt_player("P2", snap_p2), flush=True)
                    if out_fp:
                        out_fp.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        out_fp.flush()
                    last_games = cur["games_completed"]
                    if args.games > 0 and (last_games - start_games) >= args.games:
                        p1w = sum(1 for r in records if r["winner"] == "P1")
                        n = len(records)
                        avg_app1 = sum(r["p1_end"]["app"] for r in records) / max(1, n)
                        avg_app2 = sum(r["p2_end"]["app"] for r in records) / max(1, n)
                        print(
                            f"\n[SUMMARY] {n} games | P1 Wins={p1w}/{n} ({100.0*p1w/max(1,n):.1f}%) | "
                            f"Avg APP P1={avg_app1:.3f} vs P2={avg_app2:.3f}",
                            flush=True,
                        )
                        break
                prev_snap = cur
        except KeyboardInterrupt:
            pass
        finally:
            if out_fp:
                out_fp.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
