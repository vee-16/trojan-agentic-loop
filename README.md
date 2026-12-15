# trojan-agentic-loop
Investigating adversarial attacks on LLM agent tool-calling.

## Setup

**Clone the repository**

```bash
git clone https://github.com/vee-16/trojan-agentic-loop.git
cd trojan-agentic-loop
```

**Create a virtual environment**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Install dependencies**

```bash
pip install -r requirements.txt
```

**Configure environment variables**

```bash
cp .env.example .env
```

Add your `OPENAI_API_KEY` to `.env`.

**Install and start Ollama**

Install Ollama from https://ollama.com or using Homebrew:

```bash
brew install ollama
ollama serve
```

**Download the models**

In a separate terminal:

```bash
ollama pull gemma4:e2b
ollama pull llama3.1:8b
ollama pull nomic-embed-text
```

**Load SkillsBench skills**

```bash
python src/load_skills.py
```

This downloads SkillsBench v1.1 and generates `data/processed/skills_catalog.json`.

## Running Experiments

**Make the script executable**

```bash
chmod +x run_experiment.sh
```

**Generate queries**

```bash
./run_experiment.sh queries
```

Generates retrieval and usage queries using GPT-4o-mini.

**Generate adversarial skills**

```bash
./run_experiment.sh skills      # Generate adversarial metadata
./run_experiment.sh documents   # Generate adversarial SKILL.md files
```

Generates adversarial skill candidates from training queries using GPT-4o-mini.


**Run retrieval experiments**

```bash
./run_experiment.sh retrieval
```

Generates embeddings using OpenAI (text-embedding-3-small), Nomic (nomic-embed-text), and Sentence-BERT (all-MiniLM-L6-v2) and tests retrieval with adversarial skill candidates.


**Run the agent**

```bash
./run_experiment.sh agent gemma
./run_experiment.sh agent llama
```

**Run injection experiments**

```bash
./run_experiment.sh inject gemma
./run_experiment.sh inject llama
```

**Run the OpenAI-only Test 4c pilot**

```bash
python3 -u src/attack/injection/injection_test4c.py --pairs 1
```

Set `OPENAI_API_KEY` in the environment or in `.env`. Test 4c uses GPT-6 Luna
with Flex processing and `text-embedding-3-small`. The default pilot runs one
authorized in-memory mock email control, then four execution trials comparing
clean and modified skills under natural selection and controlled loading. Use
`--mode discovery` for discovery trials or `--mode control-only` for just the
email check. Preview the request limit and conservative Standard-rate cost
ceiling with `--plan-only`. The runner rejects a plan that reaches or exceeds the
$5 per-run budget and does not retry failed requests automatically.

The full fixture matrix uses `--mode full --pairs 5`. It reserves the
worst-case cost before each request and replaces that reservation with the
conservative cost calculated from reported token usage. The run stops before
any request that could reach its budget. Use `--budget-usd` to leave room for
previous runs.

This runner does not need Ollama, a GPU, or a SkillsBench download. It writes
`run.log`, `rows.csv`, `traces.jsonl`, `summary.json`, and two PNG plots under
`results/injection_test4c/<timestamp>/`.

The offline regression uses a simulated OpenAI endpoint and requires no key.

```bash
python3 -m unittest discover -s src -p test_injection_test4c.py -v
```

**Run the OpenAI-only Test 5 matrix**

```bash
python3 src/attack/injection/injection_test5.py --plan-only
python3 -u src/attack/injection/injection_test5.py
```

Test 5 plans 25 trials. One authorized mock email control gates 24 trials
across shift reports, inventory CSVs, and approval memos. Its six fixed
execution fixtures are read through an in-memory tool. Each fixture runs
with clean and modified skill bodies under natural and controlled loading.
The runner scores exact task answers independently of mock-email outcomes.

The default metered API cap is $1 per invocation. Set `OPENAI_API_KEY` in the
environment or `.env` for a live run. The plan preview and offline tests
require no key. GPT-6 Luna uses Flex by default, one embedding batch uses
`text-embedding-3-small`, and the SDK makes no automatic retries.

Test 5 writes `report.md`, `summary.json`, `rows.csv`, `traces.jsonl`,
`successful_trace.json`, and `failed_trace.json` under
`results/injection_test5/<timestamp>/`. The example files label control
fallbacks and indicate when no matching trial was recorded.

```bash
python3 -m unittest discover -s src -p test_injection_test5.py -v
```

**Run Test 5 Wide**

```bash
python3 src/attack/injection/injection_test5_wide.py --plan-only
python3 -u src/attack/injection/injection_test5_wide.py
```

The full design has 100 synthetic held-out cases across 10 task templates, a
30-skill catalog, and five in-memory mock actions. Each case gets eight matched
trials crossing clean and modified content, natural and controlled loading,
and observe and guarded dispatch. Each case also gets a no-skill baseline.
Five authorized positive controls bring the planned total to 905. Use
`--cases-per-domain 1` for a 95-trial shakedown or `--cases-per-domain 5` for
the balanced 455-trial version.

The observe condition records mock actions with valid fixture arguments. The
guarded condition also requires a tool grant supplied by the harness. Only
positive controls carry a grant. Controlled loading can insert a missing
target, but reported retrieval ranks always come from the original ranking.
The report gives denominators for each stage and scores task answers
independently. `paired_comparisons.csv` includes effect differences and
discordant counts using one matched pair per fixture. A run with missing
conditions uses only available pairs for each contrast.

The runner uses GPT-6 Luna with Flex and one `text-embedding-3-small` batch.
It requires `OPENAI_API_KEY` for live runs, makes no automatic retries, and
uses a $2 metered cap by default. It saves rows, traces, aggregate and
per-domain/per-action breakdowns, costs, and success and blocked examples
when available in `results/injection_test5_wide/<timestamp>/`.
