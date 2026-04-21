#!/usr/bin/env python3
"""
Benchmark & Evaluation Script

Usage:
  python benchmark.py --video video.mp4 --queries "person walking" "red car" "crowded area"
"""

import argparse
import time
import tracemalloc
import sys
import os
import json
import logging
from pathlib import Path

logging.basicConfig(level=logging.WARNING)
sys.path.insert(0, os.path.dirname(__file__))


def run_benchmark(video_path: str, test_queries: list[str], top_k: int = 5) -> dict:
    from src.indexer import VideoIndexer

    report = {}

    # ── Indexing benchmark ─────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("📊 INDEXING BENCHMARK")
    print("=" * 60)

    tracemalloc.start()
    t0 = time.perf_counter()

    indexer = VideoIndexer(
        index_dir="index_bench",
        thumbnail_dir="thumbnails_bench",
        fps_sample=1.0,
    )
    stats = indexer.index_video(video_path)
    indexer.save_index()

    t1 = time.perf_counter()
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    report["indexing"] = {
        "video": video_path,
        "frames_indexed": stats["frames_indexed"],
        "duration_sec": round(t1 - t0, 2),
        "throughput_fps": stats["throughput_fps"],
        "peak_memory_mb": round(peak / 1e6, 1),
    }

    print(f"  Frames indexed : {stats['frames_indexed']}")
    print(f"  Duration       : {t1 - t0:.2f}s")
    print(f"  Throughput     : {stats['throughput_fps']} frames/sec")
    print(f"  Peak memory    : {peak / 1e6:.1f} MB")

    # ── Query benchmark ────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("🔍 QUERY BENCHMARK")
    print("=" * 60)

    # Warm up
    indexer.query("warm up query", top_k=1)

    query_results = []
    for q in test_queries:
        latencies = []
        for _ in range(3):
            _, lat = indexer.query(q, top_k=top_k)
            latencies.append(lat)
        avg_lat = sum(latencies) / len(latencies)
        query_results.append({"query": q, "avg_latency_ms": round(avg_lat, 2)})
        print(f"  '{q[:50]}': avg {avg_lat:.1f}ms")

    report["queries"] = query_results
    report["avg_query_latency_ms"] = round(
        sum(r["avg_latency_ms"] for r in query_results) / len(query_results), 2
    )
    report["min_query_latency_ms"] = min(r["avg_latency_ms"] for r in query_results)
    report["max_query_latency_ms"] = max(r["avg_latency_ms"] for r in query_results)

    print(f"\n  Average latency : {report['avg_query_latency_ms']}ms")
    print(f"  Min latency     : {report['min_query_latency_ms']}ms")
    print(f"  Max latency     : {report['max_query_latency_ms']}ms")

    # ── Save ───────────────────────────────────────────────────────────────
    out_path = "results/benchmark_report.json"
    Path("results").mkdir(exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n📁 Benchmark saved: {out_path}")

    return report


def main():
    parser = argparse.ArgumentParser(description="VideoSearch Benchmark")
    parser.add_argument("--video", required=True)
    parser.add_argument("--queries", nargs="+", default=[
        "person walking",
        "car parked outside",
        "group of people",
        "empty corridor",
        "someone carrying a bag",
    ])
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    run_benchmark(args.video, args.queries, args.top_k)


if __name__ == "__main__":
    main()
