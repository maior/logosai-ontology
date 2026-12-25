"""`logosai-ontology demo` — see evidence, approval and search once, with made-up documents.

Uses the same tools an AI gets over MCP. Runs its own server on a free port with a temporary folder and removes both.
"""
import os
import shutil
import socket
import tempfile
import urllib.request

from . import mcp

DOCUMENTS = {
    "supplier-contract.md": "Norwell is the only supplier of the PVDF binder. The contract ends on 31 March 2027, "
                            "and qualifying a new supplier takes six months.",
    "safety-handbook.md": "Sulfide electrolytes react with moisture in the air and release toxic gas. "
                          "Cells that use them are assembled in a dry room.",
    "line-report.md": "Line 2 stopped for nine hours in May because the electrode coating peeled off. "
                      "The binder had arrived late and was used without a check.",
}
QUESTIONS = ("Who do we depend on for the binder?", "Why do we need a dry room?", "What made line 2 stop?")


def run(out) -> int:
    say = lambda text="": print(text, file=out, flush=True)
    mcp.check_installed(search=True)
    folder = tempfile.mkdtemp(prefix="logosai-ontology-demo-")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    before = dict(os.environ)
    os.environ.pop("ONTOLOGY_URL", None)
    os.environ.update(ONTOLOGY_DATA_DIR=folder, ONTOLOGY_PORT=str(port), ONTOLOGY_GRAPH_BACKEND="memory")
    os.environ["ONTOLOGY_EMBEDDING_MODEL"] = before.get("ONTOLOGY_EMBEDDING_MODEL") or "english"
    try:
        say("LogosAI Ontology demo. The documents are made up. No API key, no LLM call.")
        say("Starting a temporary server. The first run also downloads a search model (90 MB).\n")
        api = mcp.HttpApi()
        _story(mcp.McpServer(api), api, say)
        return 0
    finally:
        try:
            mcp.stop_local_server()
        finally:
            os.environ.clear()
            os.environ.update(before)
            shutil.rmtree(folder, ignore_errors=True)


def _story(ai: "mcp.McpServer", api: "mcp.HttpApi", say) -> None:
    say("1. Three documents are stored as passages")
    ids = {}
    for source, text in DOCUMENTS.items():
        saved = ai._ontology_save_text("demo", source, text, create_project=True)
        ids[source] = saved.split("id: ")[1].split()[0]
        say(f"   {source}")

    contract = ids["supplier-contract.md"]
    say("\n2. An AI proposes knowledge. The last one has a quote that is not in the document")
    say(_indent(ai._ontology_propose("demo", nodes=[
        {"type": "Supplier", "name": "Norwell", "chunk_id": contract, "quote": "Norwell is the only supplier"},
        {"type": "Material", "name": "PVDF binder", "chunk_id": contract, "quote": "the PVDF binder"},
        {"type": "Supplier", "name": "Adlin", "chunk_id": contract, "quote": "Adlin is the second supplier"},
    ])))
    say("\n3. A person decides. Here the demo approves what was accepted; normally you are asked one by one")
    _approve(api, say)
    ai._ontology_propose("demo", relations=[
        {"subject": "Supplier:Norwell", "predicate": "supplies", "object": "Material:PVDF binder",
         "chunk_id": contract, "quote": "only supplier of the PVDF binder"}])
    _approve(api, say)

    say("\n4. Questions come back with the passage they rest on")
    for question in QUESTIONS:
        say(f"\n   Question: {question}")
        say(_indent(ai._ontology_search("demo", question, top_k=1)))

    say("\n5. The knowledge leaves as standard OWL (Turtle)")
    with urllib.request.urlopen(f"{api.base}{mcp.PREFIX}/graphs/demo/export", timeout=30) as response:
        turtle = response.read().decode("utf-8")
    say(_indent("\n".join([line for line in turtle.splitlines() if "owl:" in line or "supplies" in line][:6])))

    say("""
Next, with your own documents:
   claude mcp add ontology -- logosai-ontology mcp     # let an AI search and propose
   logosai-ontology serve                              # or run the server and use the HTTP API""")


def _approve(api: "mcp.HttpApi", say) -> None:
    waiting = api("GET", "/graphs/demo/proposals").get("items") or []
    done = api("POST", "/graphs/demo/proposals/decide", body={
        "ids": [i["id"] for i in waiting], "decision": "approve", "actor": "demo"})["done"]
    for item in waiting:
        if item["id"] in done:
            say("   approved  " + mcp.proposal_label(item))


def _indent(text: str) -> str:
    return "\n".join("   " + line for line in text.splitlines())
