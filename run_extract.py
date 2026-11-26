"""Run stage 2 (extraction) on the transcripts saved by compare.py.

    python run_extract.py                                  # English, no project context
    python run_extract.py --language hinglish
    python run_extract.py --context-file my_project.txt    # rooms / people / materials
    python run_extract.py --only "Recording (3)"           # one transcript

Reads   outputs/transcripts/default/*.txt   (hand-corrected versions are fine)
Writes  outputs/extractions/<clip>.json  and prints each result.
The recording date is taken from the matching file in test_audio/ (its modified time),
falling back to today, or forced with --date YYYY-MM-DD.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import date, datetime
from pathlib import Path

from config import BASE_DIR
from extract import extract


def recording_date_for(stem: str, audio_dir: Path) -> date:
    for f in audio_dir.glob(f"{stem}.*"):
        return datetime.fromtimestamp(f.stat().st_mtime).date()
    return date.today()


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.INFO, format="  %(message)s")

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--provider", default="default", help="which transcripts folder to read")
    ap.add_argument("--language", choices=["english", "hinglish"], default="english")
    ap.add_argument("--context", default="", help="project context text")
    ap.add_argument("--context-file", help="file with project context")
    ap.add_argument("--date", help="force recording date YYYY-MM-DD")
    ap.add_argument("--only", help="only transcripts whose name contains this text")
    args = ap.parse_args()

    context = Path(args.context_file).read_text(encoding="utf-8") if args.context_file else args.context
    src = BASE_DIR / "outputs" / "transcripts" / args.provider
    out = BASE_DIR / "outputs" / "extractions"
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(src.glob("*.txt"))
    if args.only:   # exact name wins ("Recording" shouldn't also pick "Recording (2)")
        exact = [p for p in files if p.stem == args.only]
        files = exact or [p for p in files if args.only in p.stem]
    if not files:
        print(f"No transcripts in {src}. Run `python compare.py` first.")
        return 1

    for i, f in enumerate(files, 1):
        rec_date = date.fromisoformat(args.date) if args.date else recording_date_for(f.stem, BASE_DIR / "test_audio")
        print(f"\n[{i}/{len(files)}] {f.stem}  (recorded {rec_date}, {args.language})")
        try:
            result = extract(f.read_text(encoding="utf-8"), rec_date, context, args.language).to_dict()
        except Exception as e:
            print(f"  FAILED: {e}")
            continue
        (out / f"{f.stem}.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"\nSaved to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
