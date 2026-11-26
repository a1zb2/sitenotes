"""Transcribe every clip in test_audio/ and write a markdown report to check accuracy.

    python compare.py                          # the configured chain (ASR_PROVIDERS: groq, then gemini)
    python compare.py --providers groq,gemini  # each provider on its own, side by side

Outputs:
    outputs/asr_report.md                 summary table + full transcript per clip
    outputs/transcripts/<label>/<clip>.txt      one file per clip ("default" = the chain) (step 3 reads these;
                                                 you can hand-correct them first)
"""
from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime
from pathlib import Path

from asr import get_asr
from config import BASE_DIR

AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".ogg", ".opus", ".webm", ".aac", ".flac", ".mp4", ".amr"}


def find_clips(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in AUDIO_EXTS)


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # Devanagari in the Windows console
    logging.basicConfig(level=logging.INFO, format="  %(message)s")

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--providers", default="default",
                    help="'default' (the configured fallback chain) or comma-separated providers to compare")
    ap.add_argument("--audio-dir", default=str(BASE_DIR / "test_audio"))
    ap.add_argument("--out", default=str(BASE_DIR / "outputs"))
    args = ap.parse_args()

    audio_dir, out_dir = Path(args.audio_dir), Path(args.out)
    providers = [p.strip() for p in args.providers.split(",") if p.strip()]
    clips = find_clips(audio_dir) if audio_dir.exists() else []
    if not clips:
        print(f"No audio files found in {audio_dir}. Supported: {', '.join(sorted(AUDIO_EXTS))}")
        return 1

    # results[clip_name][provider] = dict(transcript, duration, time_taken, chunks, model_used) or {"error": msg}
    results: dict[str, dict[str, dict]] = {c.name: {} for c in clips}
    for provider in providers:
        print(f"\n== {provider} ==")
        try:
            asr = get_asr(None if provider == "default" else provider)
        except Exception as e:  # e.g. stub provider, missing key
            print(f"  could not start: {e}")
            for c in clips:
                results[c.name][provider] = {"error": f"provider failed to start: {e}"}
            continue

        txt_dir = out_dir / "transcripts" / provider
        txt_dir.mkdir(parents=True, exist_ok=True)
        for i, clip in enumerate(clips, 1):
            print(f"[{i}/{len(clips)}] {clip.name} ...", end=" ", flush=True)
            try:
                r = asr.transcribe(clip)
            except Exception as e:
                print(f"FAILED: {e}")
                results[clip.name][provider] = {"error": str(e)}
                continue
            print(f"{r.duration:.1f}s audio -> {r.time_taken:.1f}s")
            (txt_dir / f"{clip.stem}.txt").write_text(r.transcript, encoding="utf-8")
            results[clip.name][provider] = r.to_dict()

    report = out_dir / "asr_report.md"
    report.write_text(render_report(results, providers), encoding="utf-8")
    print(f"\nReport: {report}")
    return 0


def render_report(results: dict[str, dict[str, dict]], providers: list[str]) -> str:
    lines = [
        "# ASR report",
        "",
        f"Generated {datetime.now():%Y-%m-%d %H:%M} · providers: {', '.join(providers)}",
        "",
        "Time taken includes ffmpeg conversion and free-tier pacing waits between calls.",
        "",
        "## Summary",
        "",
        "| Clip | Audio (s) | " + " | ".join(f"{p} time (s)" for p in providers) + " |",
        "|---|---|" + "---|" * len(providers),
    ]
    for clip, by_provider in results.items():
        duration = next((r["duration"] for r in by_provider.values() if "duration" in r), "–")
        cells = [f"{r['time_taken']:.1f}" if "time_taken" in r else "error"
                 for r in (by_provider.get(p, {}) for p in providers)]
        lines.append(f"| {clip} | {duration} | " + " | ".join(cells) + " |")

    lines += ["", "## Transcripts", ""]
    for clip, by_provider in results.items():
        lines += [f"### {clip}", ""]
        for p in providers:
            r = by_provider.get(p, {})
            if "error" in r:
                lines += [f"**{p}**: ❌ {r['error']}", ""]
                continue
            lines += [
                f"**{p}** · `{r['model_used']}` · {r['time_taken']:.1f}s · {r['chunks']} chunk(s)",
                "",
                "> " + (r["transcript"] or "_(no speech detected)_").replace("\n", "\n> "),
                "",
            ]
        lines += ["Accuracy notes: _..._", "", "---", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
