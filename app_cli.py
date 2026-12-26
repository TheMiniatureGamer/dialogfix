import argparse
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from core.audio_processor import AudioProcessor
from core.mdx_engine import MDXEngine
from core.pipeline import process_file
from core.settings import ProcessingSettings
from gui.constants import (
    AUDIO_CODECS,
    AUDIO_SAMPLE_RATES,
    BACKGROUND_FILTERS,
    DEFAULT_MDX_MODEL,
    MEDIA_EXTENSIONS,
    MIX_MODES,
    TEMP_DIR,
)


def main():
    parser = argparse.ArgumentParser(description="DialogFix - AI-powered repair of badly mixed Polish movie audio (lightweight CLI)")
    parser.add_argument("--input", "-i", type=str, required=True, help="Path to video/audio file or folder")
    parser.add_argument("--bg_vol", type=float, default=0.20, help="Background volume ratio (0.0 to 1.0, default 0.20)")
    parser.add_argument("--lufs", type=float, default=-16.0, help="Target loudness in LUFS (default -16.0)")
    parser.add_argument("--compressor", type=str, default="-25:4:0.2:500:8", help="Compressor parameters (th:ratio:attack:release:knee)")
    parser.add_argument("--dehum", action="store_true", help="Enable multi-notch 50-400 Hz de-hum filter")
    parser.add_argument("--declick", action="store_true", help="Enable Pre-MDX AR-24 optical-film de-clicker before stem separation")
    parser.add_argument(
        "--denoise",
        nargs="?",
        const="Medium DSP (10 dB)",
        default="Off",
        help=(
            "Vocal de-noise mode (default Off). Pass --denoise alone for Medium DSP (10 dB), "
            "or specify a mode such as 'AI DPDFNet-HR (Uncapped - Deep)', "
            "'AI DPDFNet-HR (Bidirectional - Zero Tail)', 'AI DPDFNet-HR (18 dB - Strong)', "
            "'AI GTCRN (Complex STFT)', 'Mild DSP (6 dB)', 'Strong DSP (14 dB)'."
        ),
    )
    parser.add_argument("--soft_expander", action="store_true", help="Enable soft downward expander on dialogue pauses")
    parser.add_argument("--background_filter", type=str, default="Off",
                        choices=BACKGROUND_FILTERS,
                        help="Filter applied to the background/instrumental stem (default Off)")
    parser.add_argument("--mix_mode", type=str, default="Off (Standard)",
                        choices=MIX_MODES,
                        help="Mix mastering mode (default Off (Standard))")
    parser.add_argument("--audio_codec", type=str, default="AAC",
                        choices=list(AUDIO_CODECS.keys()),
                        help="Output audio codec (default AAC)")
    parser.add_argument("--audio_bitrate", type=str, default=None,
                        help="Output audio bitrate (e.g. 192k, 512k; default per codec)")
    parser.add_argument("--sample_rate", type=int, default=48000,
                        choices=[int(r) for r in AUDIO_SAMPLE_RATES],
                        help="Output sample rate in Hz (default 48000)")
    parser.add_argument("--no_original", action="store_true", help="Do not include original audio stream as secondary track")
    parser.add_argument("--model", type=str, default=str(DEFAULT_MDX_MODEL), help="Path to ONNX model")

    args = parser.parse_args()

    input_path = Path(args.input).resolve()
    if not input_path.exists():
        print(f"Error: Path {input_path} does not exist.")
        sys.exit(1)

    if input_path.is_file():
        files = [input_path]
    else:
        files = [
            f for f in sorted(input_path.iterdir(), key=lambda p: p.name.lower())
            if f.is_file() and f.suffix.lower() in MEDIA_EXTENSIONS and not f.stem.endswith("_FIXED")
        ]

    if not files:
        print("No eligible media files found to process.")
        sys.exit(0)

    settings = ProcessingSettings.from_dict(
        {
            "bg_vol": args.bg_vol,
            "lufs": args.lufs,
            "compressor": args.compressor,
            "keep_original": not args.no_original,
            "dehum": args.dehum,
            "declick": args.declick,
            "soft_expander": args.soft_expander,
            "denoise_level": args.denoise,
            "background_filter": args.background_filter,
            "mix_mode": args.mix_mode,
            "audio_codec": args.audio_codec,
            "audio_sample_rate": args.sample_rate,
            "audio_bitrate": args.audio_bitrate,
        }
    )

    print(f"Initializing AI engine (model: {Path(args.model).name})...")
    engine = MDXEngine(args.model)
    processor = AudioProcessor()

    total = len(files)
    print(f"Found {total} file(s) to process.\n")

    for idx, f in enumerate(files):
        print(f"[{idx+1}/{total}] Processing: {f.name}")
        out_file = f.parent / f"{f.stem}_FIXED.mp4"
        try:
            process_file(
                input_file=f,
                output_file=out_file,
                settings=settings,
                processor=processor,
                engine=engine,
                temp_root=TEMP_DIR,
                job_prefix="_cli_job_",
                on_stage=lambda msg: print(f"  {msg}"),
                on_log=lambda msg: print(f"  {msg}"),
            )
            print(f"  -> Successfully saved: {out_file.name}\n")
        except Exception as e:
            print(f"  -> ERROR: {e}\n")

    print("All tasks completed.")


if __name__ == "__main__":
    main()
