"""Inspect an entry, package a grid player, or submit an Arena model."""

import argparse
import ast
from http.client import HTTPConnection, HTTPSConnection, HTTPException
import json
from pathlib import Path
from urllib.parse import urlsplit
from zipfile import ZipFile, ZIP_DEFLATED

from engine.grid import RULES
from .policy import EXAMPLES
from .onnx_policy import LIMIT

# Public request size, kept in sync with the server by tests/test_entry.py.
FILES = ("agent.py", "arena.json", "policy.json")
TEMPLATE = Path(__file__).with_name("grid_player.py")


def read(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected a regular file named {path.name}")
    with path.open("rb") as stream:
        raw = stream.read(LIMIT + 1)
    if len(raw) > LIMIT:
        raise ValueError(f"{path.name} exceeds 64 KiB")
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeError:
        raise ValueError(f"{path.name} must be UTF-8") from None
    if not text.strip() or "\0" in text:
        raise ValueError(f"Invalid text in {path.name}")
    return text


def load_onnx(path):
    from .onnx_policy import decode
    if path.suffix.lower() != ".onnx" or path.is_symlink() or not path.is_file():
        raise ValueError("Select a regular .onnx file")
    with path.open("rb") as stream:
        raw = stream.read(LIMIT + 1)
    if len(raw) > LIMIT:
        raise ValueError("Model exceeds 64 KiB")
    return raw, decode(raw)


def bundle(folder):
    """Check the grid starter layout without importing any submitted code."""
    from .grid import REFERENCES
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError("Choose a Python player directory")
    paths = {name: folder / name for name in FILES}
    # The checkout stores one shared template. The starter kit includes it per entry.
    parent = folder.resolve().parent
    shipped = parent == EXAMPLES / "grid" or (
        parent == EXAMPLES.parent / "reference" and folder.name in REFERENCES
    )
    if shipped and not paths["agent.py"].exists() and not paths["agent.py"].is_symlink():
        paths["agent.py"] = TEMPLATE
    files = {"agent.py": read(paths["agent.py"])}
    try:
        module = ast.parse(files["agent.py"])
    except SyntaxError as exc:
        raise ValueError(f"Check agent.py syntax on line {exc.lineno}") from None
    if not any(
        isinstance(cls, ast.ClassDef) and cls.name == "Player"
        and any(isinstance(fn, ast.FunctionDef) and fn.name == "act" for fn in cls.body)
        for cls in module.body
    ):
        raise ValueError("Define class Player(Agent) with def act(self, state) in agent.py")
    if (files["agent.py"] == read(TEMPLATE)
            or any(p.exists() or p.is_symlink() for p in (paths["arena.json"], paths["policy.json"]))):
        for name in FILES[1:]:
            files[name] = read(paths[name])
        arena, policy = (json.loads(files[k]) for k in FILES[1:])
        if not isinstance(arena, dict) or arena.get("rules") != RULES:
            raise ValueError("Use arena.json from the same grid rules as this kit")
        if not isinstance(policy, dict) or not policy:
            raise ValueError("Expected a nonempty JSON object in policy.json")
        json.dumps(policy, allow_nan=False)
    return checked_size(files)


def checked_size(files):
    encoded = json.dumps(files, ensure_ascii=False, separators=(",", ":")).encode()
    if len(encoded) > LIMIT:
        raise ValueError("Encoded player exceeds 64 KiB")
    return files


def package(folder, out):
    files = bundle(folder)
    if out.name == "agent.py":
        source = files["agent.py"]
        if len(files) > 1:
            if source != read(TEMPLATE):
                raise ValueError("Custom player with extra files requires a ZIP. Your code was left unchanged.")
            # Embed the two JSON values as data. Never import the submitted code.
            values = [json.loads(files[name]) for name in FILES[1:]]
            data = json.dumps(values, separators=(",", ":"), allow_nan=False)
            source += f"\nPlayer.checkpoint = json.loads({data!r})\n"
        checked_size({"agent.py": source})
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("x", encoding="utf-8") as stream:
            stream.write(source)
        return ["agent.py"]
    if out.suffix != ".zip":
        raise ValueError("Choose a new .zip filename or an agent.py file")
    out.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(out, "x", compression=ZIP_DEFLATED) as archive:
        for name, text in files.items():
            archive.writestr(name, text.encode())
    return list(files)


def destination(server):
    url = urlsplit(server)
    if (not url.hostname or url.username is not None or url.password is not None
            or url.query or url.fragment or url.path not in ("", "/")
            or any(ord(c) <= 32 or c in "\\?#" for c in server)):
        raise ValueError("Use the event origin only, with no credentials, path, query or fragment")
    if url.scheme == "https":
        connection = HTTPSConnection
    elif url.scheme == "http" and url.hostname in ("localhost", "127.0.0.1", "::1"):
        connection = HTTPConnection
    else:
        raise ValueError("Use HTTPS or a loopback rehearsal server")
    return connection(url.hostname, url.port, timeout=30)


def submit(path, server, key_file=None, *, send=False):
    body, _ = load_onnx(path)
    conn = destination(server)
    if not send:
        return f"Dry run. Structure checked ({len(body)} bytes). No request sent."
    if not key_file:
        raise ValueError("--send requires --key-file with a private team key")
    token = read(key_file).strip()
    if not token.isascii() or not token.isprintable() or " " in token:
        raise ValueError("Expected a team key on a single line")
    try:
        # Direct connection. Never follow redirects, repeat a POST or display remote text.
        conn.request("POST", "/api/submit", body=body, headers={
            "Content-Type": "application/onnx",
            "Authorization": "Bearer " + token,
        })
        response = conn.getresponse()
        code = response.status
        if code != 202:
            hint = {
                401: "Check your key. Google events require browser sign-in.",
                403: "Check your team's access.",
                429: "Wait for the upload quota to reset.",
            }.get(code, "Check the event URL, submission format and team page.")
            raise ValueError(f"Upload returned HTTP {code}. {hint}")
        try:
            receipt = json.loads(response.read(LIMIT))
        except (ValueError, RecursionError):
            receipt = None
        if not isinstance(receipt, dict) or type(receipt.get("number")) is not int:
            raise ValueError("Missing version number. Check My team before retrying.")
        return f"Version {receipt['number']} queued. Follow validation in My team."
    except (HTTPException, OSError):
        raise ValueError("Connection failed. Check My team before retrying.") from None
    finally:
        conn.close()


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(required=True, dest="command")
    commands.add_parser("list", help="List starter entries by event type")
    check = commands.add_parser("check", help="Run local ONNX self-play or inspect a grid player directory")
    check.add_argument("path", type=Path)
    check.add_argument("--structure-only", action="store_true",
                       help="Check ONNX structure without running a game")
    pack = commands.add_parser("pack", help="Bundle a grid player for sharing")
    pack.add_argument("folder", type=Path)
    pack.add_argument("--out", type=Path, required=True)
    upload = commands.add_parser("submit", help="Check a grid model locally, optionally queue it")
    upload.add_argument("path", type=Path)
    upload.add_argument("--server", required=True, help="Event origin, e.g. http://127.0.0.1:8000")
    upload.add_argument("--key-file", type=Path, help="Private key file for a team-key event")
    upload.add_argument("--send", action="store_true", help="Actually queue a new version")
    args = cli.parse_args(argv)
    try:
        if args.command == "list":
            from .grid import REFERENCES
            for group in ("*.onnx", "python/*/agent.py", "grid/*/policy.json"):
                for path in sorted(EXAMPLES.glob(group)):
                    if path.parent.name == "torch_player":
                        continue  # Template requires separately trained weights.
                    if group.startswith(("python", "grid")):
                        print("Python ", path.parent.relative_to(EXAMPLES.parent))
                    else:
                        print("ONNX   ", path.relative_to(EXAMPLES.parent))
            for name in REFERENCES:
                print("Python ", Path("reference") / name)
        elif args.command == "check":
            if args.path.is_dir():
                print("Grid files checked without execution:", ", ".join(bundle(args.path)))
            elif args.path.suffix.lower() == ".onnx":
                from arena import check_onnx, preflight_onnx
                if not args.structure_only:
                    print("Playing a local validation game…", flush=True)
                inspect = check_onnx if args.structure_only else preflight_onnx
                print(inspect(args.path))
            elif args.path.name == "agent.py":
                if len(bundle(args.path.parent)) != 1:
                    raise ValueError("Select a directory to check a player with separate data files")
                print("Single Python file checked without execution.")
            else:
                raise ValueError("Choose a full-grid .onnx model")
        elif args.command == "pack":
            names = package(args.folder, args.out)
            if args.out.name == "agent.py":
                print(f"Wrote {args.out}. Submit this one file at a Python event.")
            else:
                print(f"Wrote {args.out}. Contains {', '.join(names)} for Python events.")
        else:
            print(submit(args.path, args.server, args.key_file, send=args.send))
    except (ValueError, OSError, RecursionError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
