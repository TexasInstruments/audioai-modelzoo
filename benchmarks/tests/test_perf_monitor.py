"""Host-side tests for benchmarks/perf_monitor.py (no EVM needed).

    python3 -m unittest discover -s benchmarks/tests
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import perf_monitor as pmod  # noqa: E402


def stat_text(rows):
    """rows: {name: (user, idle)} -> /proc/stat text with other fields 0."""
    return "\n".join(f"{k} {u} 0 0 {i} 0 0 0 0 0 0" for k, (u, i) in rows.items()) + "\nintr 1 2\n"


SELF_STAT = "1234 (python3 (x)) R 1 2 3 4 5 6 7 8 9 10 {ut} {st} {cu} {cs} 20 0 1 0 100\n"


class FakeRegs:
    def __init__(self, sel, seq):
        self.sel, self.seq, self.i = sel, seq, 0   # seq: list of (wr_count, rd_count)

    def read(self, off):
        if off == pmod.SEL_OFF:
            return self.sel() if callable(self.sel) else self.sel
        wr, rd = self.seq[min(self.i, len(self.seq) - 1)]
        if off == pmod.CNT_OFF[pmod.CNT_READ]:
            return rd
        if off == pmod.CNT_OFF[pmod.CNT_WRITE]:
            self.i += 1              # _counts() reads read then write; advance after a pair
            return wr
        return 0


class TestCpu(unittest.TestCase):
    def test_parse_and_load(self):
        s0 = pmod.parse_proc_stat(stat_text({"cpu": (100, 300), "cpu0": (50, 150), "cpu1": (50, 150)}))
        s1 = pmod.parse_proc_stat(stat_text({"cpu": (200, 400), "cpu0": (140, 160), "cpu1": (60, 240)}))
        self.assertEqual(s0["cpu"], (100, 400))
        self.assertAlmostEqual(pmod.load_pct(s0["cpu"], s1["cpu"]), 50.0)
        self.assertAlmostEqual(pmod.load_pct(s0["cpu0"], s1["cpu0"]), 90.0)
        self.assertAlmostEqual(pmod.load_pct(s0["cpu1"], s1["cpu1"]), 10.0)
        self.assertEqual(pmod.load_pct(s0["cpu"], s0["cpu"]), 0.0)

    def test_iowait_counts_as_idle(self):
        s = pmod.parse_proc_stat("cpu 10 0 0 20 30 0 0 0 0 0\n")
        self.assertEqual(s["cpu"], (10, 60))

    def test_self_stat_handles_parens_in_comm(self):
        self.assertEqual(pmod.parse_self_stat(SELF_STAT.format(ut=7, st=3, cu=1, cs=1)), 12)

    def test_sampler_peak_and_proc_share(self):
        snaps = iter([
            stat_text({"cpu": (0, 0), "cpu0": (0, 0), "cpu1": (0, 0)}),
            stat_text({"cpu": (20, 180), "cpu0": (10, 90), "cpu1": (10, 90)}),     # 10 %
            stat_text({"cpu": (180, 220), "cpu0": (100, 100), "cpu1": (90, 110)}),  # peak burst
            stat_text({"cpu": (200, 400), "cpu0": (110, 190), "cpu1": (90, 210)}),
        ])
        selfs = iter([SELF_STAT.format(ut=0, st=0, cu=0, cs=0),
                      SELF_STAT.format(ut=150, st=50, cu=0, cs=0)])
        c = pmod.CpuSampler(lambda: next(snaps), lambda: next(selfs))
        self.assertEqual(c.cores, ["cpu0", "cpu1"])
        c.sample()
        c.sample()
        c.sample()
        s = c.summary(wall_s=2.0)
        self.assertAlmostEqual(s["total_pct"], 100 / 3)   # 200 busy of 600
        self.assertAlmostEqual(s["peak_total_pct"], 80.0)      # (180-20)/(400-200)
        self.assertAlmostEqual(s["per_core_peak_pct"]["cpu0"], 90.0)
        self.assertAlmostEqual(s["per_core_pct"]["cpu1"], 30.0)
        self.assertAlmostEqual(s["proc_pct_1core"], 100.0 * 200 / (pmod.CLK_TCK * 2.0))
        self.assertAlmostEqual(s["proc_pct_all"], s["proc_pct_1core"] / 2)


class TestDdr(unittest.TestCase):
    def test_delta32_wrap(self):
        self.assertEqual(pmod.delta32(10, 25), 15)
        self.assertEqual(pmod.delta32(0xFFFFFFF0, 0x10), 0x20)

    def test_check_select(self):
        self.assertIsNone(pmod.check_select(0x03020100))
        self.assertIsNotNone(pmod.check_select(0x03020001))   # swapped
        self.assertIsNotNone(pmod.check_select(0x68052900))

    def test_select_mismatch_unavailable(self):
        d = pmod.DdrSampler(FakeRegs(0x01000302, [(0, 0)]))
        self.assertFalse(d.available)
        self.assertIn("select", d.reason)
        self.assertEqual(d.summary(1.0)["available"], False)

    def test_accumulate_with_wrap_and_peak(self):
        seq = [(0xFFFFFF00, 1000),            # reset
               (0x00000100, 1000 + 2000),     # +0x200 wr (wrapped), +2000 rd
               (0x00000200, 1000 + 2100)]     # +0x100 wr, +100 rd
        d = pmod.DdrSampler(FakeRegs(0x03020100, seq))
        self.assertTrue(d.available)
        t0 = d._t
        d.sample(now=t0 + 0.1)
        d.sample(now=t0 + 0.2)
        self.assertEqual(d.wr_bytes, 0x300 * 64)
        self.assertEqual(d.rd_bytes, 2100 * 64)
        self.assertAlmostEqual(d.peak_rd, 2000 * 64 / 0.1 / 1e6)
        self.assertAlmostEqual(d.peak_total, (2000 + 0x200) * 64 / 0.1 / 1e6)
        s = d.summary(wall_s=0.2)
        self.assertAlmostEqual(s["total_mb"], (2100 + 0x300) * 64 / 1e6)
        self.assertAlmostEqual(s["rd_mbps"], 2100 * 64 / 0.2 / 1e6)


    def test_select_change_mid_window_invalidates(self):
        sel = {"v": 0x03020100}
        d = pmod.DdrSampler(FakeRegs(lambda: sel["v"], [(0, 0), (10, 10), (20, 20)]))
        self.assertTrue(d.available)
        d.sample()
        sel["v"] = 0x03020001       # another tool swaps the events ...
        d.sample()
        sel["v"] = 0x03020100       # ... and restores them before the window ends
        d.sample()
        s = d.summary(1.0)
        self.assertFalse(s["available"])
        self.assertIn("changed during the window", s["reason"])
        d.reset()                   # a new window starts clean
        d.sample()
        self.assertTrue(d.summary(1.0)["available"])


class TestArgs(unittest.TestCase):
    def test_positive_float(self):
        import argparse
        self.assertEqual(pmod.positive_float("0.5"), 0.5)
        for bad in ("0", "-1", "inf", "-inf", "nan", "abc"):
            with self.assertRaises(argparse.ArgumentTypeError, msg=bad):
                pmod.positive_float(bad)


class TestMonitor(unittest.TestCase):
    def _ddr_monitor(self):
        counts = {"n": 0}

        class Regs:
            def read(self, off):
                if off == pmod.SEL_OFF:
                    return 0x03020100
                counts["n"] += 1          # counters advance on every read
                return counts["n"] * 1000
        return pmod.PerfMonitor(interval_s=10, ddr_sampler=pmod.DdrSampler(Regs()))

    def test_summary_frozen_after_stop(self):
        if not Path("/proc/stat").exists():
            self.skipTest("no /proc")
        pm = self._ddr_monitor()
        with self.assertRaises(RuntimeError):
            pm.summary()
        with pm:
            pass
        a, b = pm.summary(), pm.summary()
        self.assertEqual(a, b)
        self.assertTrue(a["ddr"]["available"])
        self.assertGreater(a["ddr"]["total_mb"], 0)   # final sample taken at stop()
        a["ddr"]["total_mb"] = -1                     # callers get a copy
        self.assertNotEqual(pm.summary()["ddr"]["total_mb"], -1)


    def test_monitor_runs_without_ddr(self):
        if not Path("/proc/stat").exists():
            self.skipTest("no /proc")
        with pmod.PerfMonitor(interval_s=0.02, ddr=False) as pm:
            sum(i * i for i in range(200000))
        s = pm.summary()
        self.assertGreater(s["wall_s"], 0)
        self.assertFalse(s["ddr"]["available"])
        self.assertIn("total_pct", s["cpu"])


class TestReport(unittest.TestCase):
    """benchmark.format_perf labelling when DDR data is missing (no TVM/onnxruntime needed)."""

    @classmethod
    def setUpClass(cls):
        try:
            import benchmark   # noqa: F401  (needs numpy)
        except ImportError as e:
            raise unittest.SkipTest(f"benchmark import failed: {e}")
        cls.bm = benchmark

    @staticmethod
    def win(ddr, iters=None):
        s = dict(wall_s=10.0, interval_s=0.1,
                 cpu=dict(total_pct=5.0, peak_total_pct=20.0, proc_pct_1core=10.0,
                          per_core_peak_pct={"cpu0": 10.0, "cpu1": 80.0}),
                 ddr=ddr)
        if iters:
            s["iters"] = iters
        return s

    OK = dict(available=True, rd_mbps=100.0, wr_mbps=100.0, total_mbps=200.0,
              peak_total_mbps=300.0, total_mb=2000.0)

    def test_net_per_inference(self):
        row = self.bm._perf_row("m", self.win(self.OK, 10), 10, 100.0)
        self.assertEqual(len(row), 11)
        self.assertEqual(row[2], "10")
        self.assertEqual(row[3:5], ["5.0", "20.0"])
        self.assertEqual(row[-2:], ["200.00", "100.00"])    # (2000 - 100*10) / 10

    def test_net_na_without_baseline(self):
        base = self.win(dict(available=False, reason="no /dev/mem"))
        lines = self.bm.format_perf([dict(model="yamnet", perf=self.win(self.OK, 10))], base)
        row = next(l for l in lines if l.startswith("| YAMNet"))
        self.assertTrue(row.rstrip(" |").endswith("200.00 | n/a"), row)
        self.assertTrue(any("baseline unavailable: no /dev/mem" in l for l in lines))

    def test_model_level_ddr_failure_reported(self):
        base = self.win(self.OK)
        bad = self.win(dict(available=False, reason="counter select changed"), 10)
        lines = self.bm.format_perf([dict(model="gcrn", perf=bad)], base)
        self.assertTrue(any(l.startswith("- GCRN") and "counter select changed" in l
                            for l in lines))


if __name__ == "__main__":
    unittest.main()
