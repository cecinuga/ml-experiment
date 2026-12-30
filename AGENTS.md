# AGENTS.md

Working rules for AI coding agents, and for people, in this repository: how to do research here,
how to write machine-learning code that is fast and light on memory, and how to keep the code base
clean, readable and commented. Read it before changing anything.

What the person asks in the conversation wins over this file. An `AGENTS.md` inside a folder (there
is none yet) wins over this one for the files in that folder. When a rule here turns out to be
wrong, fix the rule in the same pull request.

## 1. Nothing is valid until it is tested

Every proposal is a hypothesis until a test or a measurement made in this repository supports it:
a fix, a refactor, a speed-up, a new module, a research claim, and every rule in this file. "It
should work" and "it is faster" without numbers are not results.

| Proposal | It is valid when |
|---|---|
| Bug fix | a new test fails on the old code and passes on the new code, and it stays in the suite |
| Refactor, simplification, clean-up | the outputs are byte-identical to the old code's on a fixed-seed set of inputs (a golden master), and every existing test passes |
| Speed or memory change | before and after are measured on the same machine as in [section 6](#6-measuring), and the outputs are identical or within a tolerance you state and justify |
| New module, option or script | it has tests with known answers on synthetic inputs, its defaults leave the old outputs unchanged, and an end-to-end run (the smoke config) passes |
| Research idea or model change | the prediction was written before the run, there is a baseline, a held-out metric and two or more seeds, and the gain is larger than the spread between seeds |
| Rule in this file that states a fact | its check in [`tools/check_guidelines.py`](tools/check_guidelines.py) passes |

When you report, say what you ran, the numbers, the machine, and what you did not run or could not
test. A negative result is a result: record it, with the reason, instead of dropping it.

## 2. The repository

STWM (Style Transfer World Model) does video style transfer without labels, on a CPU. Each version
is a folder that changes one idea; what the versions share lives once, in `utils/`.

| Folder | What it holds |
|---|---|
| `utils/` | the package `stwm_utils` (encoders, decoder, transport, optical flow, data, metrics, training, benchmark) and, in `scripts/`, the dataset downloaders |
| `style-transfer-world-model.v0.N/` | one version: its pipeline (`stwm/`), configs, command-line scripts, tests, a README written as an article, and `docs/usage.md` with every command |
| `domain-generalizable-segmentation.v0.1/` | a separate line of work: instance segmentation trained in one visual domain and used in others. Same layout as a version; it trains on labels, which its drawn scenes provide |
| `mlruns/` | the MLflow record of every training and evaluation run of every folder, created on the first run and git-ignored |
| `datasets/` | all the data, shared by every version and git-ignored except for its READMEs. `world-transfer-model/`, `world-transfer-model.v0.2/` and `semantic-image-morphing/` keep their own photos in their `dataset/`, git-ignored too |
| `tools/` | repository tooling: `check_guidelines.py` checks the facts behind sections 5 and 6 |
| `world-swap.v0.N/` | WorldSwap, a separate project: replaces every object of a street video by its counterpart in a reference world. A PyTorch segmenter trained with labels and tracked in MLflow (`mlruns/`, git-ignored), then a runtime without learned weights |
| `world-transfer-model/` | World transfer: two small models that redraw a scene with the entities of another world, and the draft that defines the task. Prototypes, trained and scored on drawn worlds, without labels or pairs |
| `world-transfer-model.v0.2/` | The World Transfer Model document built on real photos, entity by entity: frozen encoder and decoder, purposes in closed form, one small trained network, no labels. Three sizes: toy, medium, big. Its dataset script uses that of `world-transfer-model/` |
| `semantic-image-morphing/` | A car becomes a dog: a small convolutional beta-VAE trained on photos without labels or pairs, morphs through its latent space, and a check of whether they are more than cross-fades |
| `semantic-image-morphing.v0.2/` | The object of one photo takes the appearance of the object of another and keeps its shape: patches matched with frozen VGG16 features, repainted by a small convolutional network that trains on photos of anything, without labels. Tested on kinds of objects kept out of the training |

- Each of these folders is its own uv project with its own `pyproject.toml`: run commands from inside the folder. The `pyproject.toml` at the
  root is not the STWM environment.
- Paths in configs and scripts are relative to the version folder (`../datasets/...`). Never
  hard-code an absolute path.
- Fix shared code once, in `utils/`, instead of copying it into a version. A change there reaches
  every version, so run the tests of `utils/` and of every version.
- A new version starts from the previous one and changes one idea. Keep the decoder checkpoint
  format compatible, so a decoder trained with one version works in the next.

Commands, from inside the folder they belong to:

```bash
uv sync --extra dev                                         # once per folder: its dependencies and pytest
uv run pytest                                               # the folder's tests: synthetic data, about a minute
uv run pytest tests/test_file.py::test_name -x              # one test, while fixing it
uv run scripts/train.py decoder --config configs/smoke.toml # a version end to end on procedural data, no download
uv run python ../tools/check_guidelines.py                  # from a version folder: the checked rules, about a minute
```

Validate in tiers:

- While fixing, re-run only the failing tests.
- Before you finish, run the whole suite of every folder you touched, and of every version if you
  touched `utils/`; if you touched training or stylising, also the smoke run.
- Before a run longer than a few minutes, run the smoke config first.

## 3. Project constraints

- **PyTorch for training.** Every training run is written in PyTorch: model, loss, gradients,
  optimiser and schedule. No other training framework is a dependency.
- **Low-resource target.** The code must run on a desktop CPU with no GPU and a few GB of RAM. For
  every new module give its parameter count, its weight size in MB and its working memory at 480p,
  as the version READMEs do.
- **Fewest learned weights.** When a classical algorithm (closed form, optimal transport, optical
  flow, filtering, clustering) solves the task, use it instead of a network. When it does not, it is
  still the baseline the network has to beat.
- **No supervised learning, little data.** Training uses no labels and no paired targets: objectives
  come from the data itself (reconstruction, self-supervision, statistics). Labelled data may be used
  to evaluate, never to train.
- **No flicker.** Video output must change smoothly when the input does: no hard decisions (argmax,
  thresholds) on per-frame values, and downsampling is blurred first. The design rules of the
  trained blocks are at the top of `utils/stwm_utils/nn.py`.
- **Licences.** Check the licence of pretrained weights and datasets before adding them, and state it
  in the README (the default encoder's weights are CC BY-NC 4.0).
- **Compilers and precision.** `torch.compile`, ONNX Runtime, OpenVINO or bfloat16 are adopted only
  when they measurably improve time or memory on a CPU (section 6).

## 4. Research

1. Read before writing: the version READMEs, their `docs/`, and the prior art (papers and their
   reference code). Cite what you reuse, mark which ideas are your own, and call them untested until
   section 1 says otherwise.
2. Write down the hypothesis, the prediction, and the result that would refute it, before running
   anything.
3. Run the smallest experiment that can refute it first: synthetic data with a known answer
   (`utils/stwm_utils/testing.py`), then a few real clips, then the full set.
4. Compare against baselines on the same data, seeds and compute budget: doing nothing, the
   classical method, and the previous version.
5. Change one thing at a time. An ablation removes one part and nothing else.
6. Use two or more seeds and report the mean and the spread. A gap smaller than the spread is not a
   finding.
7. Tune on training and validation data only. The test split (`datasets/davis/test`) is read by the
   evaluation scripts, once, at the end.
8. Measure what the goal needs, not a single score: for STWM, content (PSNR, SSIM, edges), style
   (colour statistics) and temporal stability (flicker), each with its pass gate. Look at the frames
   too: a contact sheet shows what an average hides.
9. Record with every result the commit, config, data, seeds, machine, wall time and peak RAM, and log
   training to MLflow. Keep conclusions in the version README, and keep failed ideas there
   with the reason they failed.

Before a long training run:

- Run the smoke config end to end.
- Overfit one small batch: the loss must get close to zero. If it cannot, there is a bug, not a
  hyperparameter problem.
- Check the loss at initialisation against the value you expect, and the shapes, dtypes and value
  ranges at every stage boundary (uint8 frames in 0-255 against float frames in 0-1).
- Count the trainable parameters and check that gradients reach exactly the modules meant to learn.
- Look at the inputs after augmentation and at the outputs after decoding.

## 5. Fast, memory-lean ML code

Get it correct first, then measure, then optimise the part the profiler points at (`torch.profiler`,
`cProfile`, `py-spy`). Before tuning code, write the algorithm's cost in time and memory in terms of
the frames T, the size H × W and the channels C, and switch to a cheaper algorithm if there is one
(for example, streaming statistics that hold C² numbers instead of all T·H·W·C values). Keep a change
only if the measurement of section 6 shows it helps.

Each rule with an ID states a fact that `tools/check_guidelines.py` checks. The numbers are what it
measured on a 4-core cloud CPU with PyTorch 2.15 and NumPy 2.5; yours will differ, the direction
should not.

**Memory**

- **M1** Run code that needs no gradient under `torch.inference_mode()` (inference) or
  `torch.no_grad()` (a frozen module inside a training step), and freeze frozen modules with
  `requires_grad_(False)`. Otherwise autograd keeps every activation: a forward pass peaked at 265 MB
  with autograd and about 100 MB without.
- **M2** Turn a loss into a number (`loss.item()`) before you keep or sum it. A loss tensor keeps its
  graph alive, and before the backward pass the graph holds every activation: a 10-batch validation
  loop peaked at about 850 MB summing tensors and 110 MB summing numbers.
- **M3** Preallocate the output and write into it. Building a list and calling `torch.stack`,
  `torch.cat` or `np.stack` holds two copies at the peak: 195 MB against 99 MB for 100 MB of frames.
- **M4** Process long inputs in chunks (frames, tiles, batches) and stream statistics, so peak
  memory follows the chunk and not the clip: 650 MB at once against about 100 MB in chunks of 2
  frames. Test that the chunked result equals the whole one (here it was identical).
- **M5** A slice is a view that keeps its whole buffer alive. `.clone()` (PyTorch) or `.copy()`
  (NumPy) a small piece you keep, and always before `torch.save`, which writes the whole storage of a
  view: 1000 floats sliced from a 64 MB tensor were saved as 64 MB.
- **M6** Activation checkpointing cut what autograd saved from 145 to 50 MB, at 10-60% more time per
  step, but peak RSS on the CPU fell by less than 10%. Use it only with a measured drop in peak RSS.
- **M7** In-place operations (`mul_`, `add_`, `clamp_`) save memory at inference: 2 MB extra
  instead of 258 MB on a 128 MB tensor. In training, autograd raises an error when an in-place
  operation changes a tensor it saved; go out of place there.

**Time**

- **T1** Vectorise: no Python loops over pixels or elements, only over chunks. A per-pixel loop was
  about 1,300 times slower than the same array operation.
- **T2** Memory layout changes speed: try `channels_last` on convolution stacks and keep it if it
  measures faster. A ConvNeXt-style block took half the time channels-last (21 ms against 41 ms).
- **T3** The same maths can run at different speeds: a library call is not always the fastest form
  for your layout. On a channels-last map, `x.norm` over H and W was 1.6 to 2.3 times slower than
  `(x * x).sum(...).sqrt()`, which is why the encoder's GRN layers are replaced (`FastGRN` in
  `utils/stwm_utils/nn.py`). Check the results still match after such a swap.

**Numerics**

- **N1** float16 overflows above 65504 and bfloat16 keeps 8 bits of mantissa: accumulate sums,
  means and norms in float32 (`x.float()` before the reduction). A sum of 25,000 squares with RMS 2
  is `inf` in float16.
- **N2** Fix dtypes where data enters. NumPy defaults to float64, which doubles memory and fails in
  float32 layers: `torch.from_numpy(rng.random(...))` is float64, and a convolution refuses it.
- **N3** Never compute a variance as E[x²] − E[x]² in float32. Centre first (two passes), subtract a
  shift, or accumulate in float64: on 10⁴ + N(0, 1) the one-pass formula was 700% off.
- **N4** Use the stable forms, such as `torch.logsumexp`, instead of composing `exp` and `log`:
  `log(sum(exp([1000, 1000])))` is `inf`.

**Reproducibility**

- **R1** Seed every source of randomness (`torch.manual_seed`, `np.random.default_rng(seed)`). On a
  CPU a seeded training run was then bit-identical in two separate processes, which is what makes
  golden-master comparisons (section 1) possible.

## 6. Measuring

- **Time.** Use `time.perf_counter`, discard the warm-up calls, and report the median of five or
  more runs with their spread (**B1**: the first call was up to 2 times slower than the steady state
  for convolutions, and 14 to 19 times for a checkpointed training step). Same machine, same thread
  count, nothing heavy running beside it, and say which CPU.
- **Memory.** Measure the peak resident memory (RSS) of a fresh process: `VmHWM` in
  `/proc/self/status`, `resource.getrusage`, or GNU `time -v` where it is installed. Not
  `tracemalloc`, which does not see PyTorch tensors (**B2**: it saw 0 MB of a 128 MB tensor).
  Measure a training loop over several steps (**B3**: four identical steps peaked at about +200,
  +250, +260 and +260 MB).
- **Like with like.** Same inputs, seeds, config and outputs. A speed-up that changes the output is
  a different algorithm and has to pass section 1 as one.
- Report in the units the READMEs use: seconds per frame at 480p, GB of peak RAM.

## 7. Clean, readable, commented code

- Read the surrounding code first and match its style, names and structure. Look in `utils/` before
  writing a helper: each concept has one implementation.
- One responsibility per function, class and module. Prefer short functions and early returns to
  deep nesting.
- Names say what a value is and, when it has one, its unit: `sigma_px`, `alpha`, `frames_u8`.
- Every public function and class has a docstring: what it does, the shapes, dtypes, value ranges and
  units of its arguments, what it returns, and its side effects. Every module starts with a docstring
  that says why it exists and which design rules it follows (`utils/stwm_utils/nn.py` is an example).
- Comments say why, not what: the reason, the trade-off, the paper or the measurement behind a
  choice. A constant that is not obvious says where it comes from.
- Type hints on public functions, and `from __future__ import annotations` at the top of a module.
- Settings a user may change live in `configs/*.toml` and the config dataclasses, with their default
  documented, not as numbers inside the code.
- No dead code, no commented-out code, no unused arguments, no generality nobody asked for. Delete
  it; git remembers.
- Validate inputs where they enter (command line, files) with errors that say what to do, assert
  internal invariants such as shapes, and never swallow an exception.
- A new dependency needs a reason that NumPy, PyTorch, OpenCV or the standard library cannot cover.
  Add it to that folder's `pyproject.toml` with a comment saying what it is for, as the others have.
- A new option defaults to the old behaviour, byte-identical, unless the person asked to change it.
- In a command-line script, `--help` holds a one-line summary, usage examples, and the options in
  titled argparse groups, each saying what it does and its default; no prose paragraphs. Every new
  option also goes in the option table of `docs/usage.md`.
- Documentation changes in the same pull request as the code. A version README is an article for
  outside readers (what, how, why, sizes, results, how it was trained and how to reproduce) and holds
  no commands; commands go in `docs/usage.md`.

## 8. Tests

- pytest, in each folder's `tests/`. Tests use random weights and synthetic inputs with known answers
  (`utils/stwm_utils/testing.py` has textures and panning clips with their exact optical flow). They
  never download anything or read real data, and a folder's suite finishes in about a minute.
- Every fix adds the test that would have caught the bug. Every new option adds a test that its
  default leaves the old output unchanged.
- Tolerances are explicit and follow from the dtype and the operation (about 1e-5 relative in
  float32, 1e-3 in float16). Expect byte-identical results when the code path is the same.
- Never skip, weaken or delete a test to get a green run. Fix the code, or explain in the pull
  request why the test was wrong.

## 9. Git, pull requests and data

- Update from `main` before you start, since `main` also receives direct commits. One branch per
  task.
- Small commits that each pass the tests, with a message that says what changed and why.
- A pull request description is written for an outside reader: what changes, why, how it was tested
  (the commands and the numbers), and what was not tested.
- This repository is public. Never commit secrets (`.env`, tokens), personal information, links to
  private chats or agent sessions, or absolute paths from a personal machine.
- Never commit data, checkpoints, MLflow runs or caches. They are git-ignored (`datasets/`, `dataset/`,
  `checkpoints/`, `mlruns/`, `cache/`); check `git status` before committing.
- Ask the person first before you delete or move data or checkpoints, change a default or a public
  function's signature, add a dependency or pretrained weights, start a run longer than about an
  hour, rewrite history or force-push, or do anything else that cannot be undone.

## 10. Keeping this file true

The rules with an ID are checked by `tools/check_guidelines.py`. Run it after upgrading PyTorch or
NumPy and on a new machine. When a check fails, correct or delete its rule here in the same pull
request. A new rule that states a fact comes with its check.
