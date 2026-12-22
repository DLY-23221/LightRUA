"""Competing registration hypotheses within an odometry epoch (CPU, SE2)."""

from collections import defaultdict
import math


class Belief:
    def __init__(self):
        self.epoch = None
        self.tracks = defaultdict(list)

    def update(self, epoch, key, proposals, conflicts=()):
        if epoch != self.epoch:
            self.tracks.clear()
            self.epoch = epoch
        for ref in conflicts:
            self.tracks.pop(ref, None)
        result = {}
        for ref, (t, pairs) in proposals.items():
            if ref in conflicts:
                continue
            modes = self.tracks[ref]
            current = next(
                (
                    m
                    for m in modes
                    if math.hypot(m[0].x - t.x, m[0].y - t.y) <= 0.65
                    and abs(math.remainder(m[0].yaw - t.yaw, math.tau)) <= 0.25
                ),
                None,
            )
            if current is None:
                current = [t, 0.0, None, set()]
                modes.append(current)
            if current[2] != key:
                evidence = {str(pair) for pair in pairs}
                novel = evidence - current[3]
                if novel:
                    for m in modes:
                        m[1] *= 0.65
                    current[1] += min(4, len(novel))
                    current[3].update(novel)
                current[2] = key
                modes.sort(key=lambda m: m[1], reverse=True)
                del modes[3:]
            if len(modes) == 1 or (
                modes[0] is current and current[1] > 1.6 * modes[1][1]
            ):
                result[ref] = (t, pairs)
        return result
