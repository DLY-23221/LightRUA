"""Benchmark scoping and odometry support, no native install required."""

import sqlite3
import unittest

from benchmark_stella import benchmark, motion_stats, sequence


class ReplayChecks(unittest.TestCase):
    def test_never_count_unpaired_gaps_or_lost_frames(self):
        t = [0, 0.1, 0.2, 1.6, 1.7, 1.8, 1.9, 2.0]
        rows = [(s, dict(x=i * 0.1, y=0)) for i, s in enumerate(t) if i != 6]
        result = motion_stats(
            t, [True, True, False, True, True, True, True, True], rows
        )
        self.assertEqual(result, dict(paired_m=0.4, covered_m=0.3))

    def test_reject_same_run_ambiguous_prefix_or_different_site(self):
        d = sqlite3.connect(":memory:")
        self.addCleanup(d.close)
        d.executescript("""
        create table run_rgb(site,run);
        create table demo_frames(site,run);
        insert into demo_frames values('A','abc');
        insert into run_rgb values('A','abb'),('A','abd'),('B','xxx');
        """)
        with self.assertRaises(ValueError):
            sequence(d, "abc")
        self.assertEqual(sequence(d, "abb"), ("A", "abb", "run"))
        for a, b in [("ab", "abb"), ("abb", "abb"), ("abb", "xxx")]:
            with self.assertRaises(ValueError):
                benchmark(d, a, b)
