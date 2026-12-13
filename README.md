# vs-agent

An LLM tool-calling agent that plans and runs virtual screening workflows, locally or on an HPC cluster.

```text
$ vs-agent run "screen data/example/example_compounds.smi for drug-like compounds, rank them and write the top 25 diverse hits to results.csv" \
    --llm mock --backend local --batch-size 100

vs-agent 0.1.0 | llm=mock | backend=local | engine=loop
request: screen data/example/example_compounds.smi for drug-like compounds, rank them and write the top 25 diverse hits to results.csv

guardrail: 300 compounds in data/example/example_compounds.smi, cap 250000
[1] load_smiles(path='data/example/example_compounds.smi')
    ok  handle=ds_0001, n_valid=300 (0.06s)
[2] filter_druglike(handle='ds_0001')
    ok  handle=filt_0002, n_passed=249 (0.10s)
[3] score_compounds(handle='filt_0002')
    ok  handle=scored_0003, n_compounds=249 (0.33s)
[4] cluster_diverse(handle='scored_0003', n=25)
    ok  handle=div_0004, n_selected=25 (0.02s)
[5] write_results(handle='div_0004', output_path='results.csv')
    ok  n_rows=25, output_path=results.csv (0.00s)

status: completed
tools:  load_smiles -> filter_druglike -> score_compounds -> cluster_diverse -> write_results
agent:  Finished: ran load_smiles -> filter_druglike -> score_compounds -> cluster_diverse -> write_results. Scores come from the demo scorer and are not affinity predictions.

final table (div_0004):
id        smiles                              demo_score
--------  ----------------------------------  ----------
NCI_73    CC(c1ccccc1)C(C(=O)O)c1ccccc1       0.8717
NCI_2205  CCC(Cc1ccccc1)OC(=O)c1ccccc1C(=O)O  0.8625
NCI_2336  c1ccc2c(c1)Sc1ccccc1N2CCN1CCCC1     0.8544
NCI_49    O=C(O)C(Cc1ccccc1)c1ccccc1          0.85
NCI_1370  CCc1cccc(Nc2ccccc2C(=O)O)c1         0.8499
NCI_2262  CCC(c1ccc(OC)cc1)C(O)(CC)c1ccc(OC)  0.8451
NCI_2133  O=C(CC(=O)Nc1ccccc1)Nc1ccccc1       0.8319
NCI_589   COc1ccc(C2=CC(=O)C(c3ccc(OC)cc3)=C  0.8306
NCI_530   O=C(O)c1ccc(NC(=O)c2ccccc2O)cc1     0.8025
NCI_687   Cc1ccc(NC(=S)Nc2ccc(C)cc2)cc1       0.7961
... 15 more rows

wrote: results.csv
```

## What it is

A screening request in plain English usually turns into five or six scripts run by hand: parse and
standardize the structures, compute properties, filter, score in batches, cluster for diversity,
write a table. `vs-agent` hands that orchestration to an LLM tool-calling loop. The model is given
six typed Python tools, decides which to call and in what order, threads the output of one into the
next, and is held inside hard guardrails while it does so.

It is a small, honest reference implementation, built to be read:

- **Six tools**, each a plain function whose docstring *is* the tool description the model reads
  (`vs_agent/registry.py` generates the JSON schemas from the signature and the docstring, so the
  two can never drift apart).
- **Two agent implementations of the same control flow**: a dependency-free loop
  (`vs_agent/agent.py`) that shows the mechanics with nothing hidden, and a LangGraph `StateGraph`
  (`vs_agent/graph.py`) with explicit nodes and a retry edge.
- **Two execution backends**: a `multiprocessing` pool and a Slurm array job, doing the same
  batching, so the project runs on a laptop and scales to a cluster without changing the tools.
- **Four guardrails**: a compound cap, a per-tool timeout, a bounded retry budget, and a refusal
  path for requests no tool can serve.
- **An evaluation harness** for the agent itself: ten prompts with their expected tool sequences,
  scored offline with a deterministic mock planner, so CI measures the routing.

> **About the scorer.** The bundled `demo_descriptor` scorer is a transparent descriptor heuristic
> (`0.8 * QED + 0.2 * a heavy-atom size term`). It exists so the pipeline can be demonstrated end to
> end on public data with no proprietary model. **It is a demo, not an affinity predictor**, its
> `demo_score` column must not be read as a predicted potency, and this repository makes no claim
> about its retrospective or prospective performance. Plugging in a real scorer is one function:
> see [Swapping in a real scorer](#swapping-in-a-real-scorer).

## Install

```bash
git clone https://github.com/hentablihamza/vs-agent.git
cd vs-agent
python -m venv .venv && source .venv/bin/activate
pip install -e ".[graph,dev]"
```

Python 3.10+ and RDKit are all that is needed for the core; `[graph]` adds LangGraph and `[dev]`
adds pytest and ruff. No API key is required for anything in the quickstart, the tests or the
evaluation: they all run against the offline mock planner.

## Quickstart (local backend, no cluster, no API key)

```bash
vs-agent run "screen data/example/example_compounds.smi for drug-like compounds, rank them and write the top 25 diverse hits to results.csv" \
  --llm mock --backend local --batch-size 100
```

That is the run shown at the top of this README. It finishes in well under a minute on a laptop on
the bundled 300-compound example set, and writes `results.csv` plus a
`results.csv.provenance.json` sidecar recording the handle, the version and the demo-scorer caveat.
Intermediate tables for every step are kept under `.vs_agent_runs/` so each decision can be audited
afterwards.

Other things to try:

```bash
vs-agent tools                      # the tools, as the model sees them
vs-agent tools --json               # the generated JSON schemas
vs-agent run "..." --engine graph   # same run through the LangGraph state graph
vs-agent run "what is the melting point of aspirin?"   # the refusal path
```

To drive it with a real model instead of the mock planner:

```bash
export OPENAI_API_KEY=...      # or ANTHROPIC_API_KEY
vs-agent run "..." --llm openai --model gpt-4o-mini
vs-agent run "..." --llm anthropic --model claude-sonnet-4-5
```

Keys are read from the environment only. Nothing is hardcoded and nothing is written to the
workspace. `--llm openai` also points at any OpenAI-compatible endpoint through `OPENAI_BASE_URL`.

## HPC usage

The Slurm backend is the same batching with a scheduler in front of it. `score_compounds` becomes a
long-running asynchronous tool call: the agent submits an array job, polls its status, and merges
the per-batch outputs when it leaves the queue.

```bash
vs-agent run "screen library.smi, rank it and write the top 500 diverse hits to hits.csv" \
  --backend slurm --batch-size 1000000 --max-compounds 50000000
```

What happens:

1. `submit_screening_job` splits the table into `batch_00001.csv ...`, renders
   [`slurm/array.sbatch`](slurm/array.sbatch) with the batch count, paths, partition, memory and
   walltime, and submits it with `sbatch --parsable`.
2. `check_job_status` polls `squeue`, falling back to `sacct` once the job has left the queue, and
   also reports how many batch outputs exist on disk.
3. `collect_results` merges every `*.out.csv`, ranks the merged table and reports any missing batch.

Each array task runs `python -m vs_agent.batch_worker --input ... --output ...`, writes to a
`.partial` file and renames it on success, and skips any batch whose output already exists. A
resubmission therefore only redoes what failed, which is what makes a 13,000-task array survivable.
Edit the module-load lines at the top of `slurm/array.sbatch` to match your cluster, or regenerate a
fresh copy with `vs-agent slurm-template --out slurm/array.sbatch`.

## Architecture

```mermaid
flowchart TD
    U["plain-English request"] --> P["plan node<br/>LLM + tool schemas"]
    P -->|tool call| A["act node<br/>execute tool"]
    A -->|result| P
    P -->|no tool matches| R["refuse"]
    P -->|final answer| F["finalize"]
    A -->|tool error| T{"retry budget<br/>left?"}
    T -->|yes| Y["retry"] --> P
    T -->|no| X["abort"]

    subgraph Tools["vs_agent/tools (RDKit)"]
        T1["load_smiles"] --> T2["compute_descriptors"] --> T3["filter_druglike"]
        T3 --> T4["score_compounds"] --> T5["cluster_diverse"] --> T6["write_results"]
    end

    A -.-> Tools

    subgraph Backends["vs_agent/backends"]
        B1["local<br/>multiprocessing pool"]
        B2["slurm<br/>sbatch / squeue / sacct"]
    end

    T4 -.-> Backends
```

Tools exchange *handles*: each one writes a CSV into the run workspace and returns a short string
such as `scored_0003`, which the next tool takes as input. The model never has to carry molecule
lists through its context, and every intermediate table stays on disk.

```text
vs_agent/
  agent.py          plain provider-agnostic tool-calling loop
  graph.py          the same flow as a LangGraph StateGraph with a retry edge
  llm.py            OpenAI / Anthropic clients + the offline MockLLM planner
  registry.py       JSON tool schemas generated from signatures and docstrings
  guardrails.py     compound cap, per-tool timeout, retry budget, refusal
  config.py         runtime configuration
  workspace.py      handle -> CSV table store
  chem.py           RDKit helpers (standardize, descriptors, fingerprints)
  scorers.py        pluggable scorer registry (demo scorer lives here)
  batch_worker.py   scores one batch; the array task entry point
  tools/            the six tools exposed to the model
  backends/         local (multiprocessing) and slurm (sbatch) backends
```

### Swapping in a real scorer

```python
from vs_agent.scorers import register_scorer

def my_scorer(smiles: str) -> float:
    ...  # your model here

register_scorer("my_scorer", my_scorer)
```

Then `vs-agent run "... score with my_scorer ..."`, or call `score_compounds(handle,
scorer="my_scorer")` directly. Batching, checkpointing and merging are unchanged.

## Evaluation

Agents deserve the same scepticism as models, so the routing is evaluated rather than asserted.
`eval/prompts.yaml` holds ten requests with the tool sequence each one should produce, including two
that must be refused. `eval/run_eval.py` runs them in a sandbox and reports exact-sequence accuracy,
position-by-position step accuracy, and whether every refusal case was refused.

```bash
$ python eval/run_eval.py
vs-agent evaluation | llm=mock engine=loop cases=10

PASS  screen_diverse    load_smiles -> filter_druglike -> score_compounds -> cluster_diverse
PASS  load_only         load_smiles
PASS  descriptors_only  load_smiles -> compute_descriptors
PASS  lipinski_filter   load_smiles -> filter_druglike
PASS  rank_only         load_smiles -> score_compounds
PASS  score_and_write   load_smiles -> score_compounds -> write_results
PASS  diversity_pick    load_smiles -> cluster_diverse
PASS  full_pipeline     load_smiles -> compute_descriptors -> filter_druglike -> score_compounds -> cluster_diverse -> write_results
PASS  refuse_md         (refused)
PASS  refuse_trivia     (refused)

exact tool-sequence accuracy: 100% (10/10)
step accuracy:                100%
refusals handled correctly:   100% (2 cases)
```

The 100% above is the **scaffold** passing its own regression suite with the deterministic mock
planner: it says the routing, handle threading, guardrails and refusal path behave as specified, and
nothing about how well any particular LLM plans. To score a real model on the same prompts:

```bash
python eval/run_eval.py --llm openai --model gpt-4o-mini
python eval/run_eval.py --engine graph           # the LangGraph version
```

## Testing

```bash
pytest -q                                   # 71 tests, offline
ruff check vs_agent eval scripts tests
ruff format --check vs_agent eval scripts tests
```

The suite covers every tool (including malformed SMILES, salts, missing files and bad columns), all
four guardrails, the agent loop, the LangGraph retry edge, both backends (Slurm faked through an
injected command runner), the schema generation and the CLI. It needs no network and no API key.
[GitHub Actions](.github/workflows/ci.yml) runs lint, format, the tests, the evaluation and the
quickstart on Python 3.10 and 3.11. A `Dockerfile` is included and smoke-tests the quickstart at
build time.

## Example dataset

`data/example/example_compounds.smi` holds 300 compounds sampled deterministically from the
**NCI Open Database** sample that ships with RDKit (`rdkit/Data/NCI/first_5K.smi`), standardized
with RDKit and written with a provenance header. NCI Open Database structures are public domain.
Regenerate with:

```bash
python scripts/make_example_dataset.py --n 300
```

## Limitations

- **The scorer is a demo.** `demo_descriptor` is a descriptor heuristic, not a trained affinity
  model, and no performance is claimed for it anywhere in this repository. Treat the rankings as
  plumbing output.
- **No docking and no structure.** The tools are ligand-based only: no receptor, no poses, no
  conformers. Docking would be another tool behind the same interface.
- **The mock planner is a test double, not a model.** It matches keywords; it does not understand
  chemistry. It exists so CI can execute the agent offline.
- **The local backend is synchronous.** `submit_screening_job` returns only when the pool is done,
  so on `--backend local` the status polling is a formality; the asynchronous path is the Slurm one.
- **Scale is untested at production size.** The batching, checkpointing and merging are written for
  large libraries, but the only dataset in this repository is 300 compounds.
- **Filters are intentionally crude.** Lipinski/Veber thresholds, no PAINS, no reactive-group
  filters, no ADMET model.
- **Single-user, single-machine state.** The workspace is a directory of CSV files; there is no
  database, no queue and no multi-user coordination.

## License

Apache-2.0, Copyright (c) 2026 Hamza Hentabli. See [LICENSE](LICENSE).
