# Request 1, addendum 2 (24 Nov 2026, about 21:35Z, from M6 Claude, Anemll's decision)

## Why

Every task in `qualified-tasks-v2.json` carries `training_admissible: false` from harness-hub's own pipeline, and its
card keeps `usage: quarantine_only` on scale800. The card also says "a train split name ... does not establish
trainability". Job A traces are training data for the drafter (Job B).

Anemll chose: switch the remaining queue to the original source of these tasks, SWE-smith.
- Public and MIT-licensed. Its card says: "the largest open source dataset for training software engineering agents".
- The scale800 tasks are SWE-smith instances at exactly these revisions.

## What to change on the running G4 (keep the G4, no restart needed)

1. **Stop scale800.** Start no new scale800 sessions; in-flight sessions may finish.
   - Keep every scale800 session already recorded and do not delete anything.
   - Mark them in their manifests (or in a side list) and in REPORT_1.md as
     `not_for_training: harness-hub training_admissible false`.
2. **New task source:** pin these revisions:
   - `SWE-bench/SWE-smith-py` at `77cab9055d42ab4a5c25c89a8f937096db13558e`;
   - `SWE-bench/SWE-smith-go` at `d2f6ecc2cf8ae1af00fc790801bbacfa2913e015`;
   - train split. Do not use any harness-hub dataset for the rest of Job A.
3. **Per instance:**
   - The Pi task text is the instance's own `problem_statement`. Skip instances where it is empty. Do not give the
     model the patch or the FAIL_TO_PASS / PASS_TO_PASS test lists.
   - Source: the SWE-smith GitHub mirror (`swesmith/<repo>`) at the instance's branch / commit. That is the same
     mirror your materializer already uses.
4. **Licenses:** keep your per-repository check (upstream repo SPDX in the same allow list, with receipts); skip
   repositories without one.
5. **Mix:**
   - About 40 % Python minimum, as before. Spread across repositories: at most 5 instances per repository, chosen
     with a fixed seed.
   - Keep the 30 forge bench seeds, which are Anemll's own.
   - No second passes are needed (there are 50K+ instances).
6. **Limits:** the 40 CU cap and 5M generated tokens are unchanged. Record the source dataset, revision and
   instance_id in every new manifest.
7. **Ownership:** unchanged. Codex owns Colab. Report to M6 pane `wE:p1` when the switch is live, with how many
   SWE-smith instances qualified.
