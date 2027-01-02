"""The vaanix command line."""
from __future__ import annotations

import argparse
import os
from pathlib import Path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="vaanix",
        description="VaaniX: free, self-hosted Telugu speech-to-text and text-to-speech.",
    )
    from telugu_speech import __version__

    parser.add_argument("--version", action="version", version=f"vaanix {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)
    serve = commands.add_parser("serve", help="Start the VaaniX API and website")
    serve.add_argument("--host", help="Address to listen on (default: 127.0.0.1)")
    serve.add_argument("--port", type=int, help="Port to listen on (default: 8030)")
    serve.add_argument(
        "--cors-origin",
        action="append",
        default=[],
        metavar="ORIGIN",
        help="Allow a website on this origin to call the API. Repeat for several origins.",
    )
    download = commands.add_parser(
        "download-voices",
        help="Download the Sravani and Srinivas voice files now (done automatically on first speech use)",
    )
    download.add_argument("--dir", help="Folder to put the voices in (default: the VaaniX cache)")
    download.add_argument("--force", action="store_true", help="Download again even if the voices are already installed")
    args = parser.parse_args(argv)
    if args.command == "download-voices":
        import sys

        from telugu_speech.asr.infer import ModelUnavailable
        from telugu_speech.tts import voices

        target = Path(args.dir).expanduser() if args.dir else voices._voice_cache()
        if not args.force and voices._pack_complete(target):
            print(f"Voices already installed in {target}")
            return
        try:
            folder = voices.download_voice_pack(target, force=args.force)
        except ModelUnavailable as exc:
            print(f"error: {exc}", file=sys.stderr)
            raise SystemExit(1)
        print(f"Voices ready in {folder}")
        return
    if args.host:
        os.environ["VAANI_HOST"] = args.host
    if args.port is not None:
        if not 1 <= args.port <= 65535:
            parser.error("--port must be between 1 and 65535")
        os.environ["VAANI_PORT"] = str(args.port)
    if args.cors_origin:
        os.environ["VAANI_CORS_ORIGINS"] = ",".join(args.cors_origin)

    from telugu_speech.api.main import main as serve_main

    serve_main([])


if __name__ == "__main__":
    main()
