# LogosAI Ontology

[![PyPI](https://img.shields.io/pypi/v/logosai-ontology.svg)](https://pypi.org/project/logosai-ontology/)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**An ontology server that keeps the source passage behind what it knows.**

Load documents or records, turn them into typed nodes and relations, let a person review what an LLM
extracted, and ask questions that come back with the passage they rest on. It runs as one local process
and needs no external database.

```bash
pip install "logosai-ontology[server,embeddings]"     # Python 3.11+, about 1 GB with PyTorch
logosai-ontology demo                                 # documents, a proposal, an approval, three questions. No API key
```

- **Evidence.** Text is stored as passages linked to nodes. Search results say which passage matched and through which node.
- **Review.** Nodes an LLM extracts wait in a review queue. Rejected nodes leave a tombstone, so loading the same document again does not bring them back.
- **LLM only where you ask for it.** Records, hand-made nodes and plain text go in without any model call. Extraction from documents uses the provider you choose, including an OpenAI-compatible server on your own network.
- **Standard export.** Any namespace exports as OWL/Turtle or JSON.

<p align="center">
  <img src="https://raw.githubusercontent.com/maior/logosai-ontology/main/docs/architecture.png" alt="A passage in a document is linked to a typed node, a person confirms or rejects what the LLM extracted, and an answer returns the passage, its file and the node that led to it." width="720"/>
</p>

Extracted nodes are in the graph before they are reviewed; rejecting one takes it out and keeps it out.

## Which tool fits

| If you need | Look at | Why |
|---|---|---|
| Agent memory, or facts that change over time | [Graphiti](https://github.com/getzep/graphiti) | Every fact has a validity window; old facts are invalidated, not deleted |
| A graph built automatically from many documents, for question answering | [LightRAG](https://github.com/HKUDS/LightRAG) | LLM extraction with incremental updates, and several production storage backends |
| Knowledge that a person reviews, and that you can export as OWL | **LogosAI Ontology** | Review queue with remembered rejections, typed nodes you can also enter by hand without an LLM, Turtle export |

All three can trace an answer back to its source, and all three can start without a database server.
We have not measured retrieval quality against the other two.
Checked against each project's public README on 2026-12-23. If something is out of date, please open an issue.

## Install

```bash
python3 -m venv .venv && source .venv/bin/activate    # recommended
pip install "logosai-ontology[server,embeddings]"
logosai-ontology demo
```

`embeddings` installs sentence-transformers and PyTorch (about 1 GB in total) and downloads a search model on first use.
Without it the server still runs, but `search` and `retrieve` return nothing.

### Search model

Pick one with `ONTOLOGY_EMBEDDING_MODEL`. `logosai-ontology serve` and `mcp` remember the choice in the data folder.

| Name | Download | Right document first: English | Korean | Model |
|---|---|---|---|---|
| `multilingual` (default for a new folder) | 470 MB | 88.5% | 35% | `intfloat/multilingual-e5-small` |
| `english` | 90 MB | 87.5% | 0% | `sentence-transformers/all-MiniLM-L6-v2` |
| `korean` | 450 MB | 36.5% | 50% | `jhgan/ko-sroberta-nli` |

Any other sentence-transformers model name works too. A data folder made before 2.1 keeps the Korean model it was made
with. Changing the model rebuilds the search index the next time you search.
Measured on 2026-12-26 by passage search alone, without a graph: 200 English questions (MuSiQue) over 1,000 passages, and
40 Korean questions over 92 passages of an insurance contract. These are small samples.

## Connect an AI (MCP)

```bash
claude mcp add ontology -- logosai-ontology mcp
```

Other clients: `{"mcpServers": {"ontology": {"command": "logosai-ontology", "args": ["mcp"]}}}`

Nothing else has to be started. The first tool call starts a server on this computer only (`127.0.0.1:9276`, data in
`~/.logosai/ontology`). To use a server you already run, set `ONTOLOGY_URL=http://localhost:9274`.

The AI can search, open the passage behind an answer, save a text, and propose nodes and relations. A proposal needs an
exact quote from a stored passage and stays out of the graph until a person decides in a terminal:

```bash
logosai-ontology review battery        # shows each proposal with its quote: approve, reject or skip
```

There is no tool to approve. A rejected proposal is refused if the AI brings it back. The guide the AI reads is
[`llms.txt`](llms.txt) (`logosai-ontology guide` prints it).

## Quick start

No API key and no LLM call are needed for this part.

```bash
logosai-ontology serve        # http://127.0.0.1:9276, data in ~/.logosai/ontology
```

In another terminal, create a project with two nodes and a relation:

```bash
API=http://localhost:9276/api/v1/ontology
JSON='Content-Type: application/json'

curl -H "$JSON" $API/admin/projects -d '{"name": "demo"}'
curl -H "$JSON" $API/graphs/demo/nodes -d '{"node_type": "Material", "name": "Sulfide electrolyte"}'
curl -H "$JSON" $API/graphs/demo/nodes -d '{"node_type": "Hazard", "name": "Hydrogen sulfide gas"}'
curl -H "$JSON" $API/graphs/demo/edges \
  -d '{"source": "Material:Sulfide electrolyte", "predicate": "releases", "target": "Hazard:Hydrogen sulfide gas"}'
```

Attach a passage to a node, then ask a question:

```bash
curl -H "$JSON" $API/graphs/demo/documents/text \
  -d '{"source": "handbook.md", "node_id": "Material:Sulfide electrolyte", "text": "Sulfide electrolytes conduct ions well at room temperature. They react with moisture in the air and release toxic gas, so cells are assembled in a dry room."}'
curl -G $API/graphs/demo/retrieve --data-urlencode 'query=Why does sulfide need a dry room?'
```

The first call that needs the embedding model waits while it loads. The answer (shortened) carries the passage,
its position in the source, and the node that led to it:

```json
{
  "expansion": {"terms": ["Sulfide electrolyte", "Hydrogen sulfide gas"]},
  "hits": [{
    "text": "Sulfide electrolytes conduct ions well at room temperature. They react with moisture ...",
    "source": "handbook.md", "char_start": 0, "char_end": 156,
    "matched_via": ["Material:Sulfide electrolyte"],
    "channels": ["chunk", "graph"]
  }]
}
```

Go from a node to its passages, or export the graph:

```bash
curl -G $API/graphs/demo/node/chunks --data-urlencode 'node_id=Material:Sulfide electrolyte'
curl $API/graphs/demo/export
```

All endpoints are listed at `http://localhost:9276/docs`.

## Build a graph from documents (uses an LLM)

Reads `.txt`, `.md`, `.json`, `.jsonld`, `.csv`, `.pdf`, `.docx`, `.doc` and `.hwp`. PDF and Office files may need extra
system tools. Each passage is sent to the model, so cost grows with document length.

```bash
pip install "logosai-ontology[gemini]" && export GOOGLE_API_KEY=...     # before starting the server

curl -F files=@handbook.pdf $API/datasets                               # returns a dataset_id
curl -H "$JSON" $API/build -d '{"dataset_id": "<dataset_id>", "namespace": "handbook"}'   # returns a job_id
curl $API/jobs/<job_id>
curl $API/graphs/handbook/review                                        # what waits for a person
```

`llm_provider` accepts `google`, `openai`, `anthropic` and `openai_compatible` (with `llm_base_url`).
All but `google` also need `pip install "logosai-ontology[logosai]"`.

## Settings

| Variable | Default | Meaning |
|---|---|---|
| `ONTOLOGY_DATA_DIR` | `~/.logosai/ontology` | Where graphs, passages and datasets are kept |
| `ONTOLOGY_PORT` | `9276` | Port of `serve` and of the server that `mcp` starts |
| `ONTOLOGY_GRAPH_BACKEND` | `memory` | `memory` keeps JSON files; `sqlite` keeps one durable file |
| `ONTOLOGY_SQLITE_PATH` | in the data folder | Location of the SQLite file |
| `ONTOLOGY_EMBEDDING_MODEL` | `multilingual` for a new folder | `multilingual`, `english`, `korean`, or a model name. See [Search model](#search-model) |
| `ONTOLOGY_PG_DSN`, `ONTOLOGY_PG_NAMESPACES` | unset | PostgreSQL storage for the listed namespaces (`postgres` extra) |

These defaults belong to the `logosai-ontology` command. If you start `uvicorn ontology.server.main:app` yourself, set
`ONTOLOGY_DATA_DIR` (its default is inside the installed package, which a reinstall can remove) and
`ONTOLOGY_EMBEDDING_MODEL` (its default is the Korean model).

`python -m ontology.scripts.migrate_to_sqlite --from json --all` moves existing JSON graphs to SQLite. It can be run again safely.

## How search uses the graph

A question finds passages by meaning, and also finds nodes; the passages linked to those nodes get a second vote. While half
or fewer of the passages are linked to a node, unlinked passages are not held back for having no vote. Before 2.1 they were:
with 20% of the passages linked, the right document came first for 39% of 150 English questions; it is now 95%.

## Limits

- **The server has no login.** Keep it on localhost or behind your own gateway.
- It follows `is_a` hierarchies (rollup) but is not an OWL DL reasoner; export Turtle to one if you need that.
- Extraction quality depends on the model and the documents. That is why extracted nodes wait for review.
- Some API messages and documents in `docs/` are in Korean.
- Interfaces can change between minor versions.

## Web console

A Next.js console (graph explorer, review queue, search experiments) is in [`frontend/`](frontend/). It is not part of the
pip package:

```bash
ONTOLOGY_PORT=9274 logosai-ontology serve      # the console looks for the server on this port

git clone https://github.com/maior/logosai-ontology && cd logosai-ontology/frontend
npm install && npm run dev                     # http://localhost:9275
```

## Agent routing

The package also holds the planner that LogosAI uses to choose agents and arrange them in sequence or in parallel
(`ontology.orchestrator`, needs the `logosai` extra). The engine lives in `logosai.orchestration` of
[logosai](https://github.com/maior/logosai-framework); start there if you want to build and run agents.

## Development

```bash
git clone https://github.com/maior/logosai-ontology ontology    # the folder must be named "ontology"
pip install -e "./ontology[server,logosai]" pytest pytest-asyncio
python -m pytest ontology/tests
```

## License

[MIT](LICENSE)
