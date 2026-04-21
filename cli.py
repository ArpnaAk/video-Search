#!/usr/bin/env python3
"""
CLI for the Intelligent Video Search Engine.

Usage:
  # Index a video
  python cli.py index --input video.mp4

  # Index a directory
  python cli.py index --input ./clips/

  # Query
  python cli.py query --text "person near entrance carrying a bag"
  python cli.py query --text "red vehicle" --top-k 5
  python cli.py query --text "two people talking after 18:00"
  python cli.py query --text "unusual activity" --time-start 00:05:00 --time-end 00:20:00
"""

import argparse
import logging
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))
from src.indexer import VideoIndexer
from src.query_engine import parse_temporal_filter, decompose_query, merge_results
from src.output import save_results_json, save_results_csv, render_html_report

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("cli")


def cmd_index(args):
    indexer = VideoIndexer(
        index_dir=args.index_dir,
        thumbnail_dir=args.thumbnail_dir,
        fps_sample=args.fps,
        scene_threshold=args.scene_threshold,
        batch_size=args.batch_size,
    )
    input_path = args.input
    if os.path.isdir(input_path):
        stats = indexer.index_directory(input_path)
        for s in stats:
            print(f"  ✓ {s['video']} — {s['frames_indexed']} frames @ {s['throughput_fps']} fps")
    else:
        stats = indexer.index_video(input_path)
        print(f"✓ Indexed {stats['frames_indexed']} frames in {stats['duration_sec']}s "
              f"({stats['throughput_fps']} frames/sec)")

    indexer.save_index()
    print(f"\nIndex saved to: {args.index_dir}/")


def _hms_to_sec(hms: str) -> float:
    parts = hms.strip().split(":")
    if len(parts) == 3:
        return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
    elif len(parts) == 2:
        return int(parts[0]) * 3600 + int(parts[1]) * 60
    return float(hms)


def cmd_query(args):
    indexer = VideoIndexer(index_dir=args.index_dir, thumbnail_dir=args.thumbnail_dir)
    indexer.load_index()

    text = args.text
    time_start, time_end, cleaned_text = parse_temporal_filter(text)

    # Override with explicit CLI args
    if args.time_start:
        time_start = _hms_to_sec(args.time_start)
    if args.time_end:
        time_end = _hms_to_sec(args.time_end)

    # Query decomposition
    sub_queries = decompose_query(cleaned_text)

    if len(sub_queries) > 1:
        print(f"🔍 Decomposed into {len(sub_queries)} sub-queries:")
        for sq in sub_queries:
            print(f"   • {sq}")
        all_results = []
        total_latency = 0
        for sq in sub_queries:
            results, lat = indexer.query(
                sq, top_k=args.top_k * 2,
                time_start=time_start, time_end=time_end,
            )
            all_results.append(results)
            total_latency += lat
        results = merge_results(all_results, top_k=args.top_k)
        latency_ms = total_latency
    else:
        results, latency_ms = indexer.query(
            cleaned_text, top_k=args.top_k,
            time_start=time_start, time_end=time_end,
        )

    print(f"\n🎬 Results for: \"{text}\"")
    print(f"   {len(results)} hits | latency: {latency_ms:.1f}ms\n")

    for i, r in enumerate(results, 1):
        print(f"  [{i:2d}] {r['timestamp']:>10s}  score={r['score']:.4f}  {os.path.basename(r['video_path'])}")
        print(f"        thumb: {r['frame_path']}")

    if not results:
        print("  No results found.")
        return

    # Save outputs
    json_path = save_results_json(results, args.output_dir)
    csv_path = save_results_csv(results, args.output_dir)
    html_path = render_html_report(results, text, latency_ms, args.output_dir)
    print(f"\n📁 Saved: {json_path}")
    print(f"📁 Saved: {csv_path}")
    print(f"🌐 Report: {html_path}")


def main():
    parser = argparse.ArgumentParser(description="Intelligent Video Search Engine")
    parser.add_argument("--index-dir", default="index", help="Index directory")
    parser.add_argument("--thumbnail-dir", default="thumbnails", help="Thumbnail directory")

    sub = parser.add_subparsers(dest="command")

    # Index command
    idx = sub.add_parser("index", help="Index a video or directory")
    idx.add_argument("--input", required=True, help="Video file or directory")
    idx.add_argument("--fps", type=float, default=1.0, help="Sample rate (frames/sec)")
    idx.add_argument("--scene-threshold", type=float, default=0.3)
    idx.add_argument("--batch-size", type=int, default=32)

    # Query command
    qry = sub.add_parser("query", help="Search the index")
    qry.add_argument("--text", required=True, help="Natural language query")
    qry.add_argument("--top-k", type=int, default=10)
    qry.add_argument("--time-start", help="Filter: only after HH:MM:SS")
    qry.add_argument("--time-end", help="Filter: only before HH:MM:SS")
    qry.add_argument("--output-dir", default="results")

    args = parser.parse_args()
    if args.command == "index":
        cmd_index(args)
    elif args.command == "query":
        cmd_query(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
