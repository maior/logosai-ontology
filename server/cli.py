"""logosai-ontology: connect an AI, review what it proposes, run the server."""
import os
import sys
from pathlib import Path
from typing import Callable, List, Optional

COMMANDS = {
    "demo": "see it work once with made-up documents (no API key)",
    "mcp": "connect an AI client (MCP over stdio)",
    "review": "decide on proposals: logosai-ontology review <project> [--by NAME]",
    "serve": "run your own local server in this terminal",
    "stop": "stop the local server that was started for you",
    "guide": "print the guide for AI tools",
}


def version() -> str:
    from ontology import __version__
    return __version__


def guide_text(short: bool = False) -> str:
    """The guide shipped with the package. short = the part an AI client needs while it works."""
    text = (Path(__file__).resolve().parents[1] / "llms.txt").read_text(encoding="utf-8")
    return text.split("<!-- working -->")[1].strip() if short else text


def main(argv: Optional[List[str]] = None, out=None, ask: Optional[Callable[[str], str]] = None, api=None) -> int:
    from . import mcp
    args = list(sys.argv[1:] if argv is None else argv)
    out = out or sys.stdout
    if ask is None and sys.stdin.isatty():
        ask = input
    command = args[0] if args else ""
    try:
        if command == "mcp":
            return mcp.serve()
        if command == "guide":
            print(guide_text().strip(), file=out)
            return 0
        if command == "demo":
            from . import demo
            return demo.run(out)
        if command == "serve":
            mcp.check_installed()
            mcp.data_dir().mkdir(parents=True, exist_ok=True)
            os.environ.update(mcp.server_env())
            cmd = mcp.server_command()
            print(f"API:    http://127.0.0.1:{mcp.local_port()}{mcp.PREFIX}   (all endpoints: /docs)\n"
                  f"data:   {mcp.data_dir()}\nsearch: {os.environ['ONTOLOGY_EMBEDDING_MODEL']}", file=sys.stderr, flush=True)
            os.execv(cmd[0], cmd)
        if command == "stop":
            print(mcp.stop_local_server(), file=out)
            return 0
        if command == "review" and len(args) in (2, 4) and (len(args) == 2 or args[2] == "--by"):
            return _review(api or mcp.HttpApi(), args[1], args[3] if len(args) == 4 else "", out, ask)
    except mcp.ApiError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    except (KeyboardInterrupt, EOFError):
        print("\nstopped; what you decided so far is saved", file=out)
        return 1
    print("usage: logosai-ontology <command>\n" + "\n".join(f"  {k:<8}{v}" for k, v in COMMANDS.items()),
          file=out if command in ("-h", "--help", "help") else sys.stderr)
    return 0 if command in ("-h", "--help", "help") else 2


def _review(api, project: str, by: str, out, ask) -> int:
    """Show each proposal with its evidence and ask. Without a terminal it only shows:
    an AI with a shell must not be able to approve its own proposals by passing a flag."""
    from .mcp import WHY, proposal_line
    items = api("GET", f"/graphs/{project}/proposals").get("items") or []
    if not items:
        print(f"Nothing waits for review in '{project}'.", file=out)
        return 0
    if ask is None:
        print("\n".join(proposal_line(i) for i in items), file=out)
        print("\nRun this command in a terminal to approve or reject.", file=out)
        return 0
    while not by.strip():
        by = ask("Your name (recorded with each decision): ")
    for number, item in enumerate(items, 1):
        print(f"\n[{number}/{len(items)}] {proposal_line(item)}", file=out)
        answer = ""
        while answer not in ("a", "r", "s"):
            answer = ask("[a]pprove  [r]eject  [s]kip: ").strip().lower()[:1]
        if answer == "s":
            continue
        reason = ""
        while answer == "r" and not reason.strip():
            reason = ask("Why? (it will not be proposed again): ")
        result = api("POST", f"/graphs/{project}/proposals/decide", body={
            "ids": [item["id"]], "decision": "approve" if answer == "a" else "reject",
            "actor": by.strip(), "reason": reason.strip()})
        for skipped in result.get("skipped") or []:
            print(f"    not done: {WHY.get(skipped['reason'], skipped['reason'])}", file=out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
