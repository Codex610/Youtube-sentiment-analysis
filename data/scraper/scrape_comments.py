"""
scrape_comments.py
------------------
Scrapes YouTube comments using youtube-comment-downloader.
Accepts video URLs directly or via a text file.
Saves output to data/raw/youtube_comments.csv.
"""

import argparse
import csv
import hashlib
import os
import sys
import time
from pathlib import Path

from youtube_comment_downloader import YoutubeCommentDownloader, SORT_BY_POPULAR


def parse_args():
    parser = argparse.ArgumentParser(description="Scrape YouTube comments")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--url", type=str, help="Single YouTube video URL"
    )
    group.add_argument(
        "--url-file", type=str, help="Path to a text file containing one URL per line"
    )
    parser.add_argument(
        "--output", type=str,
        default="data/raw/youtube_comments.csv",
        help="Output CSV path"
    )
    parser.add_argument(
        "--max-comments", type=int, default=80000,
        help="Maximum number of comments to collect in total"
    )
    parser.add_argument(
        "--per-video", type=int, default=5000,
        help="Maximum comments to collect per video"
    )
    return parser.parse_args()


def extract_video_id(url: str) -> str:
    """Extract YouTube video ID from URL."""
    import re
    patterns = [
        r"(?:v=|\/)([0-9A-Za-z_-]{11}).*",
        r"(?:embed\/)([0-9A-Za-z_-]{11})",
        r"(?:youtu\.be\/)([0-9A-Za-z_-]{11})",
    ]
    for pattern in patterns:
        match = re.search(pattern, url)
        if match:
            return match.group(1)
    return url  # fallback: return the URL itself


def make_comment_id(video_id: str, comment_text: str) -> str:
    """Generate a stable comment ID from video_id + text hash."""
    raw = f"{video_id}::{comment_text}"
    return hashlib.md5(raw.encode("utf-8")).hexdigest()


def scrape_video(
    downloader: YoutubeCommentDownloader,
    url: str,
    max_per_video: int,
    seen_ids: set,
) -> list[dict]:
    """Scrape comments from a single video URL."""
    video_id = extract_video_id(url)
    comments = []
    count = 0

    print(f"  Scraping video: {video_id} (url={url})")

    try:
        # SORT_BY_POPULAR fetches popular comments first for quality data
        generator = downloader.get_comments_from_url(url, sort_by=SORT_BY_POPULAR)

        for comment in generator:
            if count >= max_per_video:
                break

            text = comment.get("text", "").strip()
            if not text:
                continue

            comment_id = make_comment_id(video_id, text)

            # Skip duplicates globally
            if comment_id in seen_ids:
                continue
            seen_ids.add(comment_id)

            row = {
                "comment_id": comment_id,
                "video_id": video_id,
                "comment_text": text,
                "likes": comment.get("votes", 0) or 0,
                "timestamp": comment.get("time", ""),
            }
            comments.append(row)
            count += 1

            # Provide progress feedback
            if count % 500 == 0:
                print(f"    {count} comments collected from {video_id}...")

    except Exception as exc:
        print(f"  WARNING: Error scraping {url}: {exc}")

    print(f"  Collected {len(comments)} comments from {video_id}")
    return comments


def save_to_csv(rows: list[dict], output_path: str):
    """Save comment rows to CSV, appending if file already exists."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = ["comment_id", "video_id", "comment_text", "likes", "timestamp"]
    file_exists = output_path.exists()

    with open(output_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerows(rows)

    print(f"Saved {len(rows)} new rows → {output_path}")


def main():
    args = parse_args()

    # Load URLs
    if args.url:
        urls = [args.url.strip()]
    else:
        url_file = Path(args.url_file)
        if not url_file.exists():
            print(f"ERROR: URL file not found: {url_file}")
            sys.exit(1)
        with open(url_file, "r", encoding="utf-8") as f:
            urls = [line.strip() for line in f if line.strip()]

    print(f"Loaded {len(urls)} URL(s) to scrape.")
    print(f"Target: {args.max_comments} total comments, up to {args.per_video} per video.")

    downloader = YoutubeCommentDownloader()
    seen_ids: set = set()

    # Check if output already has some data (for resumption)
    output_path = Path(args.output)
    if output_path.exists():
        import pandas as pd
        existing = pd.read_csv(output_path)
        seen_ids.update(existing["comment_id"].astype(str).tolist())
        total_collected = len(existing)
        print(f"Resuming: {total_collected} comments already in {output_path}")
    else:
        total_collected = 0

    for i, url in enumerate(urls):
        if total_collected >= args.max_comments:
            print(f"Reached max_comments={args.max_comments}. Stopping.")
            break

        remaining = args.max_comments - total_collected
        per_video = min(args.per_video, remaining)

        print(f"\n[{i+1}/{len(urls)}] Processing URL: {url}")

        comments = scrape_video(
            downloader=downloader,
            url=url,
            max_per_video=per_video,
            seen_ids=seen_ids,
        )

        if comments:
            save_to_csv(comments, args.output)
            total_collected += len(comments)

        # Polite rate limiting between videos
        if i < len(urls) - 1:
            print("  Sleeping 3s to respect rate limits...")
            time.sleep(3)

    print(f"\nScraping complete. Total comments: {total_collected}")
    print(f"Output: {args.output}")


if __name__ == "__main__":
    main()
