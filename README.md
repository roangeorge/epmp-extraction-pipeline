# EPMP Internal-State Extraction Pipeline

Code, protocol files and Qwen3-32B run outputs for the external verification of the
**Epistemic Provenance Mesh Protocol (EPMP)**.

EPMP reads epistemic provenance from the surface of human-AI dialogue. A model observes a
dialogue it took part in and scores every exchange on four surface indicators: Signal-to-Noise
Ratio (SNR), Dialogic Tension Potential (DTP), Epistemic Leadership (EL) and the
Contextual Density Membrane (CDM). The scores are rendered as five standard outputs (T1-T5).

This pipeline captures the computation underneath. It runs an open-weights LLM with PyTorch
forward hooks on every transformer layer, on the attention modules and on the LM head during a live
dialogue. At each exchange it reduces those internal states to four scalars and sets them
against the EPMP surface readings for the same dialogue.

## Internal-state scalars

| Scalar | What it measures | Surface pair |
|---|---|---|
| **KLD** | KL divergence of the output token distribution from a calibrated phatic baseline distribution, normalised by log\|V\| | SNR |
| **RSD** | Representational Space Density: cumulative fraction of (layer, dimension) activations that have crossed a calibrated μ+σ threshold, over all layers | CDM |
| **CAW** | ContextCite Attribution Weighting: human share of the attribution weight over context turns (24 masked forward passes, recency decay 0.85) | EL |
| **RSD2** | Departure of RSD from its local linear trend (window 3), normalised by the rolling maximum departure | DTP |

These pairings are the ones implemented in `pipeline/*/output.py` and used in every correspondence
file under `runs/`.

*Errata:* Step 7 of the walkthrough lists an earlier indicator pairing; the mapping above, which the code and all output files use, is correct.

## Outputs per session

- `raw_scalars.csv` and `internal_state_trajectories.png`: per-exchange KLD, RSD, CAW and RSD2, plus their trajectory graph
- correspondence tables: two combined tracks (DTP/CDM and EL/SNR) and one CSV per surface/internal pair
- T1-T5 EPMP surface renders: bridging table, competency table, SNR/DTP/CDM graph, epistemic leadership curve, phase space
- `observation.json` / `observation_raw.txt`: the EPMP execution-step output
- `transcript.md`: the full dialogue with per-turn timestamps
- `session_manifest.json`: the session hash plus the SHA256 of every output file (see [Verifying run integrity](#verifying-run-integrity))

## External verification framing

The two data streams are produced independently:

- **Surface (EPMP):** SNR, DTP, EL and CDM come from the execution step, in which the model reads the dialogue
  according to the EPMP protocol. That step has no access to the internal-state values.
- **Computation (pipeline):** KLD, RSD, CAW and RSD2 are computed from activations, attention and logits
  captured by hooks during generation. They are not conditioned on the surface outputs.

The only input the two streams share is the dialogue itself. Correspondence between them is therefore
evidence of structural alignment between what EPMP reads at the surface and what the model computes.

To test whether that correspondence is coincidental, a **scrambled-CDM perturbation control**
(`protocol/epmp_v2_scrambled/`) was designed before the Qwen runs. It replaces the CDM accumulation rule with one that
decrements sharply whenever SNR drops below 0.50. If the surface CDM is reading the same thing RSD measures, the
scrambled CDM should come apart from RSD while RSD itself does not change. Run 24 shows exactly this, and Run 25 is
the unscrambled control. Run 26 adds an AI-to-AI condition as a third reference point.

## Repository layout

```
pipeline/
  transcript/          observation step generated from the transcript after the dialogue (A100 80GB tier)
  inline/              observation accumulated in real time during the dialogue, with automatic transcript fallback (H200 141GB tier)
protocol/
  epmp_v2/             EPMP v2 protocol package: reading protocol, execution prompt, taxonomy, UGF table, T1-T5 renderers
  epmp_v2_scrambled/   identical, except the CDM rule in Execution prompt.docx and render_t3_snr_dtp_cdm.py (falsification variant)
runs/
  run19 ... run27, run29, dryrun_2026-11-17     Qwen3-32B session outputs (see runs/README.md)
docs/
  EPMP_Pipeline_Walkthrough_v4.pdf             step-by-step guide for running a session on a rented GPU
  EPMP_Run_Spec_Sheet.md                       per-run configuration and pipeline version history
```

Apart from `app.py`, `config.py` and their READMEs, the two pipeline variants are the same code.

## Hardware

Qwen3-32B in BF16 needs about 64 GB of VRAM for the weights alone. The rest of the GPU memory has to
hold the dialogue context and the execution step.

| Mode | Minimum GPU | Notes |
|---|---|---|
| Transcript | 1x A100 80GB (RTX PRO 6000 96GB also works) | scalars are captured live; only the observation step reads the transcript afterwards |
| Inline | 1x H200 141GB or larger | needs the whole dialogue plus the execution instructions in memory at once; if inline execution runs out of memory the pipeline falls back to transcript mode |

Keep sessions **under about 20 exchanges**. In Run 23 (52 exchanges) the execution step's scoring
collapsed from exchange 20 onward.

## Running a session

```bash
cd pipeline/transcript        # or pipeline/inline
bash setup.sh                 # checks GPU, installs requirements, fetches the tokenizer
bash run.sh                   # loads Qwen/Qwen3-32B, calibrates baselines, serves the chat UI on port 5000
```

The server binds `0.0.0.0:5000` because it is meant to run on a rented GPU host behind that provider's HTTP
proxy. If you run it on a machine with a public IP, change `HOST` in `config.py`. Configuration (`EPMP_MODEL_ID`, `EPMP_PORT`,
`EPMP_OUTPUT_DIR`, scalar parameters) is set through environment variables listed in each pipeline's
README. No API keys are needed. The full procedure, including the seed and closing prompts, is in
`docs/EPMP_Pipeline_Walkthrough_v4.pdf`.

Condition files, as shipped:

- The pipeline loads `prompts/execution_prompt.txt`, which is identical to `execution_prompt_original.txt`. The scrambled
  execution prompts used for the falsification runs are in the same folder (`execution_prompt_scrambled*.txt`).
- The T3 renderer the pipeline calls (`client_package/render_t3_snr_dtp_cdm.py`) and the original package
  (`protocol/epmp_v2/`, both `Execution prompt.docx` and `render_t3_snr_dtp_cdm.py`) use the stall rule, matching
  `execution_prompt_original.txt`: below SNR 0.50, CDM holds at its previous value. The scrambled package
  (`protocol/epmp_v2_scrambled/`) uses the v4 rule: below SNR 0.50, CDM drops by 3 × increment × CDM, with a minimum drop
  of 0.15 below SNR 0.30.
- The surface CDM written to the correspondence tables is computed separately in `output.py`. It accumulates when SNR is
  at least 0.50 and holds otherwise.

## Verifying run integrity

Runs 26, 27, 29 and the dry run include a `session_manifest.json` with two kinds of hash.

- **Per-file `sha256` entries.** Each one is the SHA256 of the file exactly as published. The manifest is written as
  the very last step, after the session hash has been stamped into the files, so these hashes match the files in `runs/`
  and serve as the integrity check.
- **`session_hash`.** This is the SHA256 of `transcript.md` as it stood *before* the pipeline appended its provenance
  footer, `\n---\n\nsession_hash: <hash>\n`. The same value is then stamped into the session's other outputs: a
  `# session_hash:` first line in each CSV, a `session_hash` key in `observation.json`, a footer in `observation_raw.txt`
  and a `session_hash` tEXt chunk in `internal_state_trajectories.png`. The T1-T5 renders in `runs/` were written
  after the manifest, so they carry no stamp and have no manifest entry. Hashing the published `transcript.md` directly therefore does *not*
  give the session hash. Strip the footer (its last 85 bytes) first. The docstring of `_compute_session_hash` in
  `output.py` ("SHA256 of the transcript file content") is accurate at the moment the hash is computed, which is
  before the footer exists.

Both checks, run from the repository root:

```bash
python3 -c "
import json, hashlib, pathlib
sha = lambda b: hashlib.sha256(b).hexdigest()
for m in sorted(pathlib.Path('runs').glob('*/session_manifest.json')):
    man = json.load(open(m))
    for f in man['files']:
        ok = sha((m.parent / f['file']).read_bytes()) == f['sha256']
        print('OK ' if ok else 'BAD', m.parent.name, f['file'])
    t = (m.parent / 'transcript.md').read_bytes()
    footer = ('\n---\n\nsession_hash: %s\n' % man['session_hash']).encode()
    ok = t.endswith(footer) and sha(t[:-len(footer)]) == man['session_hash']
    print('OK ' if ok else 'BAD', m.parent.name, 'session_hash')
"
```

## Call for independent replication

These results come from a single lab and a single model. We invite independent researchers to:

1. **Rerun Qwen3-32B.** Run your own human-AI dialogues with either pipeline mode and the EPMP
   prompt files unchanged, then compare the correspondence tables with those in `runs/`. Repeating the
   control/falsification pair (original vs `epmp_v2_scrambled`) is especially valuable.
2. **Adapt to other open-weights models.** The hook layer does not depend on the model: it finds the decoder
   layers, the attention modules and the LM head through standard Hugging Face attribute paths (`hooks.py`). What changes per
   architecture is the bundle mapping in `config.py` (layer count, hidden size, vocabulary size, final attention layer)
   together with the per-model calibration of the scalar windows and baselines.
3. **Publish what you find,** including null or contradicting results. Please open an issue or get in touch so that
   replications can be linked from this repository.

When reporting, include the `session_manifest.json` of each session, the GPU used and the pipeline mode.

## Related publications

- EPMP on Zenodo: <https://zenodo.org/records/19197150>
- EPMP on Zenodo: <https://zenodo.org/records/24324121>

CDM was named Curated Data Membrane (fixed threshold) in the March 2026 Zenodo version; it is now the dynamic Contextual Density Membrane.

## Changelog

- 2026-12-30: original package restored to the stall prompt and renderer; pipeline T3 renderer aligned to the stall rule.

## Authors

- **Igor Alexei Balanovski**: EPMP theory and protocol
- **Roan George John**: extraction pipeline engineering

## License

Everything in this repository (code, protocol files, run outputs and documentation) is licensed under
[Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0)](https://creativecommons.org/licenses/by-nc-sa/4.0/).
See [`LICENSE`](LICENSE) for the full legal text.
