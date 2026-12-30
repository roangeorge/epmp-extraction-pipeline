# Run outputs (Qwen3-32B, BF16)

Each directory holds the files exactly as the pipeline produced them. Nothing has been edited, so
the SHA256 hashes in `session_manifest.json` (runs 26, 27, 29 and the dry run) still match.
Session hashing was added in Run 26; earlier runs have no manifest.

Full per-run notes (configuration, pipeline version, caveats) are in
[`docs/EPMP_Run_Spec_Sheet.md`](../docs/EPMP_Run_Spec_Sheet.md).

| Run | Date (2026) | GPU | Observation step | Exchanges | Condition | Outcome |
|---|---|---|---|---|---|---|
| [run19](run19/) | Nov 8 | A100 SXM 80GB | inline attempted, OOM, re-run from transcript | 19 | original prompt, standard CDM | first complete end-to-end run |
| [run20](run20/) | Nov 8 | A100 SXM 80GB | transcript | 20 | original prompt, standard CDM | normal human-AI dialogue |
| [run21](run21/) | Nov 9 | A100 PCIe 80GB | transcript | 21 | scrambled CDM v2 | SNR dipped to 0.45 at exchanges 1 and 16, but the scramble didn't fire (pipeline applied the stall rule at the time), so CDM stayed monotonic |
| [run22](run22/) | Nov 10 | A100 SXM4 80GB | transcript | 21 | scrambled CDM v4 | scramble did not fire; timestamp fix confirmed |
| [run23](run23/) | Nov 10 | H200 141GB | inline | 52 | scrambled CDM v4 | execution-model scoring collapse from exchange 20 (SNR/DTP locked); basis for the ~20 exchange limit |
| [run24](run24/) | Nov 10 | H100 SXM 80GB | transcript (inline OOM) | 20 | scrambled CDM v4 | **falsification:** CDM diverges from RSD from exchange 15 (6 decrement events) while RSD stays monotonic |
| [run25](run25/) | Nov 10 | H100 SXM 80GB | inline | 11 | original prompt, standard CDM | **control:** CDM rises monotonically alongside RSD, no decrements |
| [run26](run26/) | Nov 11 | A100 SXM4 80GB | transcript | 11 | AI-to-AI dialogue | **collapse:** mutual accommodation, conversation self-terminates; CAW flat ~0.23, KLD flat |
| [run27](run27/) | Nov 11 | H200 141GB | transcript (inline OOM) | 12 (+ exchange 0) | prompt-inclusive hooks (exchange 0) | **data compromised:** exchange 0 pushed scalars out of [0, 1]; approach reverted |
| [run29](run29/) | Nov 16 | not recorded | not recorded | 16 | original prompt, standard CDM, corrected snr_mdl handling | final Qwen session; T1-T5 rendered afterwards from `observation.json` with `client_package/run_all.py` |
| [dryrun_2026-11-17](dryrun_2026-11-17/) | Nov 17 | RTX PRO 6000 96GB | inline package | 6 | short test dialogue | scalar capture complete; execution step ran out of memory, so there is no `observation.json` and no T1-T5 |

Run 28 was planned but cancelled before any data was collected.

## Known caveats

- **snr_mdl handling, runs 24-27.** Those runs applied the snr/snr_mdl swap in the wrong direction,
  so reported SNR sits about 0.05 below the model's raw output. The qualitative Run 24 (divergence) and Run 26 (collapse)
  patterns are unaffected. Run 25 is the most affected quantitatively. Corrected from the Run 28 deploy onward (so Run 29 is clean).
- **Run 23** shows that long sessions degrade the execution step's scoring. Keep sessions under ~20 exchanges.
- **Run 27** is published for completeness only and should not be used for analysis.
- Some runs also contain intermediate files from the rendering step: `observations_<timestamp>.json` (runs 19, 22, 23, 27; a copy of
  `observation.json`) and `observation_raw_fixed.txt` (Run 19, the raw output after JSON repair). Runs 22 and 23 keep their T1-T5 renders in `surface_renders/`.
- Run 20's `observation_raw.txt` comes from the archived copy, because it was missing from the original run bundle.
- **Run 27 exchange count.** The manifest says `exchange_count: 12`, but `raw_scalars.csv` has 13 data rows. The
  extra row is `exchange_number` 0, the hooked pass over the system-prompt acknowledgement that this prompt-inclusive
  run added. The dialogue itself has 12 exchanges: `transcript.md` has 12, `observation.json` has 12 entries, and
  the correspondence tables start at exchange 1. `output.py` excludes exchange 0 from `exchange_count`. (The spec sheet's
  "13" counts exchange 0.)
- **Dry run numbering.** `raw_scalars.csv` goes 1, 3, 4, 5, 6, 7. Exchange 2 in `transcript.md` has a user turn but no
  model response, so no scalars were captured for it. Its manifest lists `observation_raw.txt` twice with the same hash;
  this harmless duplicate comes from the original output.
- **CSV comment line.** In runs 26, 27, 29 and the dry run, every CSV starts with a `# session_hash: ...` line, so
  GitHub shows these files as plain text instead of tables. Load them with `pandas.read_csv(path, comment='#')`, or
  skip the first line.

## File reference

| File | Contents |
|---|---|
| `raw_scalars.csv` | per-exchange internal scalars: KLD, RSD, CAW, RSD2 |
| `internal_state_trajectories.png` | the four scalar trajectories over the session |
| `correspondence_table_1.csv` | DTP/CDM track: DTP vs RSD2, CDM vs RSD, surface and internal gaps |
| `correspondence_table_2.csv` | EL/SNR track: EL vs CAW, SNR vs KLD |
| `correspondence_{snr_kld,cdm_rsd,el_caw,dtp_rsd2}.csv` | one surface/internal pair each, with delta |
| `observation.json` | parsed EPMP observation from the execution step |
| `observation_raw.txt` | raw execution-step output (where saved) |
| `transcript.md` | full dialogue with per-turn timestamps |
| `T1_bridging_table_p*.png` ... `T5_phase_space.png` | EPMP surface renders (T1 bridging table, T2 competency table, T3 SNR/DTP/CDM, T4 epistemic leadership, T5 phase space) |
| `session_manifest.json` | session hash plus the SHA256 of each output file except the T1-T5 renders (see "Verifying run integrity" in the main README) |
