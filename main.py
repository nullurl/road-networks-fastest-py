"""Nearest-hub distances across up to 32 weighted directed road networks.

Each map gets one multi-source Dijkstra seeded with all of its hubs at
distance zero.  Roads are stored as packed integers (target in the high
bits, weight in the low 20 bits, since weights are at most 10^6) and
heap entries pack (distance, node) into a single integer, so the hot
loop does as little tuple work as Python allows.
"""

import os
import sys
from heapq import heapify, heappop, heappush

_INF = 1 << 62
_WMASK = (1 << 20) - 1  # weights fit in 20 bits (<= 10^6 < 2^20)


def solve(data):
    nums = list(map(int, data.split()))
    if not nums:
        return ""
    pos = 1
    out_lines = []
    for _ in range(nums[0]):
        n = nums[pos]
        m = nums[pos + 1]
        s = nums[pos + 2]
        pos += 3
        hubs = nums[pos:pos + s]
        pos += s

        adj = [[] for _ in range(n)]
        end = pos + 3 * m
        while pos < end:
            u = nums[pos]
            adj[u].append((nums[pos + 1] << 20) | nums[pos + 2])
            pos += 3

        dist = [_INF] * n
        heap = []
        for h in hubs:
            if dist[h] != 0:
                dist[h] = 0
                heap.append(h)  # packed: distance 0 in the high bits
        # A heap of packed ints; node ids are < 8192, so distance << 13.
        # Guard: duplicate hubs were already filtered above, so every
        # seed entry here is a distinct node at distance zero.
        heapify(heap)
        reachable = 0
        total = 0
        while heap:
            key = heappop(heap)
            node = key & 8191
            d = key >> 13
            if d != dist[node]:
                continue  # stale entry, a shorter path already settled it
            reachable += 1
            total += d
            if reachable == n:
                break
            for edge in adj[node]:
                nd = d + (edge & _WMASK)
                v = edge >> 20
                if nd < dist[v]:
                    dist[v] = nd
                    heappush(heap, (nd << 13) | v)
        out_lines.append(str(reachable) + " " + str(total))
    return "\n".join(out_lines) + "\n"


def main():
    # Graders mount one case at /input/<id>.in and read /output/<id>.out;
    # locally the same format arrives on stdin and answers go to stdout.
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = [name for name in os.listdir(in_dir) if name.endswith(".in")]
    except OSError:
        names = []
    if names:
        name = sorted(names)[0]
        with open(os.path.join(in_dir, name), "rb") as fh:
            data = fh.read()
        out_path = os.path.join(out_dir, name[:-3] + ".out")
        with open(out_path, "w") as fh:
            fh.write(solve(data))
    else:
        sys.stdout.write(solve(sys.stdin.buffer.read()))


if __name__ == "__main__":
    main()
