#!/usr/bin/env python3
"""A53 CPU load and DDR bandwidth monitor for AM62D / AM62A (stdlib only).

Method follows TI's edgeai-gst-apps ``perf_stats`` without needing it installed:

- A53 load: deltas of ``/proc/stat`` counters (busy = total - idle - iowait), system-wide and
  per core; the calling process's own share comes from ``/proc/self/stat`` utime+stime.
- DDR bandwidth: DDRSS EMIF performance counters read through ``/dev/mem`` (root required).
  Counter 0 counts write and counter 1 read transactions, 64 B each; deltas are 32-bit
  wrap-safe. The counters are SoC-global: C7x, A53, DMA, R5F and Linux traffic all count.

The monitor never writes to the DDRSS registers. It trusts the counter configuration already
programmed by firmware and *verifies* it: the select register (``+0x100``) must read event
0x00 (write) for counter 0 and 0x01 (read) for counter 1, otherwise DDR is reported unavailable.
Calibrated on SK-AM62D (2026-12-02): a 2 GiB numpy read pass counted within 1 % of expected.

Library use::

    with PerfMonitor(interval_s=0.1) as pm:
        ...workload...
    stats = pm.summary()        # JSON-serialisable dict

CLI::

    python3 benchmarks/perf_monitor.py                    # live view, Ctrl-C to stop
    python3 benchmarks/perf_monitor.py --baseline --duration 5
"""

import argparse
import copy
import math
import mmap
import os
import struct
import sys
import threading
import time

DDRSS_BASE = 0x0F300000
SEL_OFF = 0x100                 # counter-select register: byte i = event code of counter i
CNT_OFF = (0x104, 0x108, 0x10C, 0x110)
EV_WRITE, EV_READ = 0x00, 0x01
CNT_WRITE, CNT_READ = 0, 1
BURST_BYTES = 64
MASK32 = 0xFFFFFFFF
MB = 1e6

CLK_TCK = os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") else 100
NCPU = os.cpu_count() or 1


def positive_float(text):
    """argparse type: a finite number > 0 (rejects 0, negatives, inf and nan)."""
    try:
        v = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number: {text!r}")
    if not math.isfinite(v) or v <= 0:
        raise argparse.ArgumentTypeError(f"must be a finite number > 0, got {text!r}")
    return v


# ---------------------------------------------------------------------------- CPU
def parse_proc_stat(text):
    """Return {name: (busy, total)} for the ``cpu`` and ``cpuN`` lines of /proc/stat."""
    out = {}
    for line in text.splitlines():
        if not line.startswith("cpu"):
            continue
        f = line.split()
        v = [int(x) for x in f[1:9]]        # user nice system idle iowait irq softirq steal
        total = sum(v)
        out[f[0]] = (total - v[3] - v[4], total)
    return out


def load_pct(prev, cur):
    """Busy % between two (busy, total) samples; 0 if no ticks elapsed."""
    dt = cur[1] - prev[1]
    return 100.0 * (cur[0] - prev[0]) / dt if dt > 0 else 0.0


def parse_self_stat(text):
    """Return utime+stime+cutime+cstime ticks from a /proc/<pid>/stat line."""
    f = text[text.rindex(")") + 2:].split()     # fields after the comm, starting at 'state'
    return sum(int(x) for x in f[11:15])        # fields 14..17 (1-based) in proc(5)


def _read(path):
    with open(path) as fh:
        return fh.read()


class CpuSampler:
    def __init__(self, stat_reader=None, self_reader=None):
        self._stat = stat_reader or (lambda: _read("/proc/stat"))
        self._self = self_reader or (lambda: _read("/proc/self/stat"))
        self.cores = []
        self.reset()

    def reset(self):
        s = parse_proc_stat(self._stat())
        self.cores = sorted((k for k in s if k != "cpu"), key=lambda k: int(k[3:]))
        self._first = self._last = s
        self._p0 = parse_self_stat(self._self())
        self.peak_total = 0.0
        self.peak_core = {c: 0.0 for c in self.cores}
        self.n = 0

    def sample(self):
        s = parse_proc_stat(self._stat())
        if s["cpu"][1] > self._last["cpu"][1]:      # skip if no tick elapsed
            self.peak_total = max(self.peak_total, load_pct(self._last["cpu"], s["cpu"]))
            for c in self.cores:
                self.peak_core[c] = max(self.peak_core[c], load_pct(self._last[c], s[c]))
            self.n += 1
        self._last = s

    def summary(self, wall_s):
        """Stats from reset() to the last sample() (call sample() at the window end first)."""
        f, l = self._first, self._last
        proc_ticks = parse_self_stat(self._self()) - self._p0
        proc_1core = 100.0 * proc_ticks / (CLK_TCK * wall_s) if wall_s > 0 else 0.0
        ncores = len(self.cores) or NCPU
        return dict(
            total_pct=load_pct(f["cpu"], l["cpu"]),
            peak_total_pct=self.peak_total if self.n else load_pct(f["cpu"], l["cpu"]),
            per_core_pct={c: load_pct(f[c], l[c]) for c in self.cores},
            per_core_peak_pct=dict(self.peak_core),
            proc_pct_1core=proc_1core,
            proc_pct_all=proc_1core / ncores,
            proc_cpu_s=proc_ticks / CLK_TCK,
            ncores=ncores,
        )


# ---------------------------------------------------------------------------- DDR
def delta32(prev, cur):
    return (cur - prev) & MASK32


class DevMemRegs:
    """Read-only 32-bit register access to one page of physical memory via /dev/mem."""

    def __init__(self, base=DDRSS_BASE):
        fd = os.open("/dev/mem", os.O_RDONLY | os.O_SYNC)
        try:
            self._m = mmap.mmap(fd, mmap.PAGESIZE, mmap.MAP_SHARED, mmap.PROT_READ, offset=base)
        finally:
            os.close(fd)

    def read(self, off):
        return struct.unpack_from("<I", self._m, off)[0]

    def close(self):
        self._m.close()


def check_select(sel):
    """Return None if the select register maps counter 0 = write and 1 = read, else a reason."""
    ev = [(sel >> (8 * i)) & 0xFF for i in range(4)]
    if ev[CNT_WRITE] != EV_WRITE or ev[CNT_READ] != EV_READ:
        return (f"DDR counter select 0x{sel:08x} is not counter0=write(0x00)/counter1=read(0x01); "
                "another tool may have reprogrammed it")
    return None


class DdrSampler:
    def __init__(self, regs=None):
        self.available, self.reason, self._regs = False, None, regs
        if regs is None:
            try:
                self._regs = DevMemRegs()
            except (OSError, ValueError) as e:
                self.reason = f"cannot map DDRSS registers via /dev/mem ({e}); run as root"
                return
        self.reason = check_select(self._regs.read(SEL_OFF))
        self.available = self.reason is None
        if self.available:
            self.reset()

    def _counts(self):
        return self._regs.read(CNT_OFF[CNT_READ]), self._regs.read(CNT_OFF[CNT_WRITE])

    def _check_window(self):
        """Invalidate the window if another tool reprogrammed the counter select."""
        if self.window_error is None:
            bad = check_select(self._regs.read(SEL_OFF))
            if bad:
                self.window_error = "counter select changed during the window: " + bad

    def reset(self):
        self.window_error = None
        self._check_window()
        self._last = self._counts()
        self._t = time.perf_counter()
        self.rd_bytes = self.wr_bytes = 0
        self.peak_rd = self.peak_wr = self.peak_total = 0.0

    def sample(self, now=None):
        now = time.perf_counter() if now is None else now
        self._check_window()
        c = self._counts()
        rd = delta32(self._last[0], c[0]) * BURST_BYTES
        wr = delta32(self._last[1], c[1]) * BURST_BYTES
        self.rd_bytes += rd
        self.wr_bytes += wr
        dt = now - self._t
        if dt > 0:
            self.peak_rd = max(self.peak_rd, rd / dt / MB)
            self.peak_wr = max(self.peak_wr, wr / dt / MB)
            self.peak_total = max(self.peak_total, (rd + wr) / dt / MB)
        self._last, self._t = c, now

    def summary(self, wall_s):
        """Stats from reset() to the last sample() (call sample() at the window end first)."""
        if not self.available:
            return dict(available=False, reason=self.reason)
        if self.window_error:
            return dict(available=False, reason=self.window_error)
        w = wall_s if wall_s > 0 else float("nan")
        return dict(
            available=True,
            rd_mbps=self.rd_bytes / w / MB, wr_mbps=self.wr_bytes / w / MB,
            total_mbps=(self.rd_bytes + self.wr_bytes) / w / MB,
            peak_rd_mbps=self.peak_rd, peak_wr_mbps=self.peak_wr, peak_total_mbps=self.peak_total,
            rd_mb=self.rd_bytes / MB, wr_mb=self.wr_bytes / MB,
            total_mb=(self.rd_bytes + self.wr_bytes) / MB,
        )

    def close(self):
        if self._regs is not None and hasattr(self._regs, "close"):
            self._regs.close()


# ---------------------------------------------------------------------------- monitor
class PerfMonitor:
    """Context manager sampling A53 load and DDR bandwidth on a daemon thread.

    DDR counters wrap at 2^32 transactions (256 GiB), so the interval only matters for the
    peak resolution, not correctness, as long as it is well under ~30 s.
    """

    def __init__(self, interval_s=0.1, ddr=True, cpu=None, ddr_sampler=None):
        self.interval_s = interval_s
        self.cpu = cpu or CpuSampler()
        self.ddr = ddr_sampler or (DdrSampler() if ddr else None)
        self._stop = threading.Event()
        self._thr = None
        self.wall_s = 0.0
        self._summary = None

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc):
        self.stop()

    def start(self):
        self.cpu.reset()
        if self.ddr and self.ddr.available:
            self.ddr.reset()
        self._stop.clear()
        self._summary = None
        self._t0 = time.perf_counter()
        self._thr = threading.Thread(target=self._loop, daemon=True)
        self._thr.start()

    def _loop(self):
        while not self._stop.wait(self.interval_s):
            self.sample()

    def sample(self):
        self.cpu.sample()
        if self.ddr and self.ddr.available:
            self.ddr.sample()

    def stop(self):
        """End the window: take the final sample and freeze the summary."""
        self._stop.set()
        if self._thr:
            self._thr.join()
            self._thr = None
        self.sample()
        self.wall_s = time.perf_counter() - self._t0
        out = dict(wall_s=self.wall_s, interval_s=self.interval_s,
                   cpu=self.cpu.summary(self.wall_s))
        out["ddr"] = (self.ddr.summary(self.wall_s) if self.ddr
                      else dict(available=False, reason="disabled"))
        self._summary = out

    def summary(self):
        """Snapshot of the stopped window (identical on repeated calls)."""
        if self._summary is None:
            raise RuntimeError("PerfMonitor.summary() called before stop()")
        return copy.deepcopy(self._summary)

    def close(self):
        if self.ddr:
            self.ddr.close()


def measure_baseline(seconds=3.0, interval_s=0.1):
    """Sample an (otherwise idle) system for `seconds` and return the summary dict."""
    pm = PerfMonitor(interval_s)
    with pm:
        time.sleep(seconds)
    s = pm.summary()
    pm.close()
    return s


def format_summary(s):
    c, d = s["cpu"], s["ddr"]
    cores = " ".join(f"{k}={v:5.1f}" for k, v in c["per_core_pct"].items())
    lines = [f"window {s['wall_s']:.2f} s @ {s['interval_s']} s",
             f"A53 total {c['total_pct']:5.1f} % (peak {c['peak_total_pct']:5.1f} %) | {cores}",
             f"this process {c['proc_pct_1core']:5.1f} % of 1 core"]
    if d.get("available"):
        lines.append(f"DDR rd {d['rd_mbps']:8.1f} MB/s | wr {d['wr_mbps']:8.1f} MB/s | "
                     f"total {d['total_mbps']:8.1f} MB/s (peak {d['peak_total_mbps']:.1f})")
    else:
        lines.append(f"DDR unavailable: {d.get('reason')}")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description="Live A53 load / DDR bandwidth monitor")
    p.add_argument("--interval", type=positive_float, default=0.5, help="refresh/sampling period (s)")
    p.add_argument("--duration", type=positive_float, default=None, help="stop after N seconds")
    p.add_argument("--baseline", action="store_true",
                   help="sample for --duration (default 3 s) at 0.1 s and print one summary")
    args = p.parse_args()

    if args.baseline:
        print(format_summary(measure_baseline(args.duration or 3.0, 0.1)))
        return

    cpu, ddr = CpuSampler(), DdrSampler()
    if not ddr.available:
        print(f"WARNING: DDR unavailable: {ddr.reason}", file=sys.stderr)
    t_end = time.time() + args.duration if args.duration else None
    try:
        while t_end is None or time.time() < t_end:
            pm = PerfMonitor(args.interval, cpu=cpu, ddr_sampler=ddr)
            pm.start()
            time.sleep(args.interval)
            pm.stop()
            s = pm.summary()
            c, d = s["cpu"], (s["ddr"] if s["ddr"].get("available") else None)
            cores = " ".join(f"{v:5.1f}" for v in c["per_core_pct"].values())
            line = f"A53 {c['total_pct']:5.1f} % [{cores}]"
            if d:
                line += (f" | DDR rd {d['rd_mbps']:7.1f} wr {d['wr_mbps']:7.1f} "
                         f"total {d['total_mbps']:7.1f} MB/s")
            print(line, flush=True)
    except KeyboardInterrupt:
        pass
    ddr.close()


if __name__ == "__main__":
    main()
