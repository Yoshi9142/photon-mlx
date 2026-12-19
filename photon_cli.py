import argparse
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        prog="photon-mlx"
    )

    parser.add_argument(
        "--version",
        action="version",
        version="PHOTON-MLX 0.1.0"
    )

    sub = parser.add_subparsers(
        dest="command", required=True
    )

    serve = sub.add_parser("serve")
    serve.add_argument(
        "--bits",
        choices=["bf16", "8", "4"],
        default="4"
    )
    serve.add_argument("--port", type=int, default=8088)
    serve.add_argument(
        "--workspace",
        default="~/photon-mlx"
    )

    download = sub.add_parser("download")
    download.add_argument(
        "--bits",
        choices=["bf16", "8", "4"],
        default="4"
    )
    download.add_argument(
        "--workspace",
        default="~/photon-mlx"
    )

    args = parser.parse_args()

    if args.command == "download":
        import subprocess
        import sys
        import importlib.util
        from huggingface_hub import snapshot_download

        workspace = Path(args.workspace).expanduser()
        workspace.mkdir(parents=True, exist_ok=True)
        os.chdir(workspace)

        snapshot_download(
            repo_id="ChiTako/unofficial-photon-repro-ja-8b-a1b-v3",
            local_dir="weights/photon-8b"
        )

        if args.bits != "bf16":
            script = importlib.util.find_spec(
                "quantize_photon"
            ).origin

            subprocess.run(
                [sys.executable, script, args.bits],
                check=True
            )

        print("Model ready.")
        return

    if args.command == "serve":
        workspace = Path(args.workspace).expanduser()
        os.chdir(workspace)

        os.environ["PHOTON_PRECISION"] = args.bits

        import uvicorn

        uvicorn.run(
            "photon_server:app",
            host="127.0.0.1",
            port=args.port
        )


if __name__ == "__main__":
    main()
