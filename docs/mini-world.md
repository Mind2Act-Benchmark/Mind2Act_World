# Mind2Act Mini World

Mind2Act Mini World is an open subset for local training and evaluation: **8 tasks**, **1,200 training demonstrations**, and **720 evaluation episodes** across Mind, Act, and Mind2Act. Each task includes Easy, Medium, and Hard levels in Clean and Random settings.

**Already have a model?** Start with [Evaluation Setup](#3-evaluation-setup); only the evaluation assets are needed. For training or fine-tuning, also download the [Training Data](#2-training-data).

| Component | Repository | Contents |
| :-- | :-- | :-- |
| Training dataset | [`Mind2Act-World/Mind2Act-Mini-Train`](https://huggingface.co/datasets/Mind2Act-World/Mind2Act-Mini-Train) | `1,200` HDF5 episodes (`8 tasks × 3 levels × 50 demos`, `339.70 GiB`) |
| Evaluation assets | [`Mind2Act-World/Mind2Act-Mini-Assets`](https://huggingface.co/datasets/Mind2Act-World/Mind2Act-Mini-Assets) | `720` evaluation episodes (`8 tasks × 3 levels × 15 Clean + 15 Random`, `3.24 GiB` compressed across 9 `.tar.zst` archives) |
| Evaluator & CLI | [`Mind2Act/Mind2Act_World`](https://github.com/Mind2Act/Mind2Act_World) | Episode runner, layout verification (`env_cfg/mini_layouts.json`), and `summarize-mini` CLI |

## 1. Tasks and Scale

| View | Task ID | Task | Levels | Training Demos | Evaluation Episodes |
| :-- | :--: | :-- | :--: | :--: | :--: |
| Mind | `M1` | Workpiece Tracking and Route Reproduction | `easy`, `medium`, `hard` | `50 + 50 + 50` | `30 + 30 + 30` |
| Mind | `M2` | Memory Card Matching | `easy`, `medium`, `hard` | `50 + 50 + 50` | `30 + 30 + 30` |
| Act | `DR1` | Continuous Conveyor Picking | `easy`, `medium`, `hard` | `50 + 50 + 50` | `30 + 30 + 30` |
| Act | `PR1` | Linear Resistor Adjustment | `easy`, `medium`, `hard` | `50 + 50 + 50` | `30 + 30 + 30` |
| Mind2Act | `CP02` | Rotating Cake Decoration | `easy`, `medium`, `hard` | `50 + 50 + 50` | `30 + 30 + 30` |
| Mind2Act | `CP05` | Keyboard Sequence Reproduction | `easy`, `medium`, `hard` | `50 + 50 + 50` | `30 + 30 + 30` |
| Mind2Act | `CP06` | Produce Weighing and Balancing | `easy`, `medium`, `hard` | `50 + 50 + 50` | `30 + 30 + 30` |
| Mind2Act | `CP10` | Predictive Ball Return and Red-Ball Avoidance | `easy`, `medium`, `hard` | `50 + 50 + 50` | `30 + 30 + 30` |
| **Total** | **`8`** | | **`3` levels** | **`1,200`** | **`720`** (`360` Clean + `360` Random) |

- Each `(task, difficulty)` cell contains `15` Clean evaluation scenes and `15` paired Random evaluation scenes.
- The `10` validation layouts per cell in [`mind2act-dev-assets`](https://huggingface.co/datasets/Mind2Act-World/mind2act-dev-assets) remain separate for everyday development and debugging. Official online leaderboard rankings use the held-out 30-task, 9,000-episode benchmark.

## 2. Training Data

Download the training dataset from Hugging Face:

```sh
hf download Mind2Act-World/Mind2Act-Mini-Train --repo-type dataset --local-dir ./Mind2Act-Mini-Train
```

Demonstrations are stored at `data/<task_id>/<difficulty>/<episode_id>/episode.hdf5`. Each HDF5 file contains:

- Three `640 × 480` RGB camera streams at 30 Hz under `vision/{cam_head,cam_left_wrist,cam_right_wrist}/colors`.
- 14-dimensional dual-arm joint and gripper states and actions, with normalized gripper opening `g = (q7 + q8) / 0.088`.
- The English task instruction in `instructions`.

`manifests/MINI-TRAIN-1200.json` and `manifests/tasks/<TASK>.json` record byte counts and SHA-256 digests for every file. See [Policy interfaces](../policies/README.md) for the inference protocol used when evaluating trained policies.

## 3. Evaluation Setup

Evaluation requires Linux, an NVIDIA GPU, and the Python 3.11 launcher supplied with Isaac Sim 5.1 (`ISAAC_PYTHON`).

Set `ISAAC_PYTHON` and `MINI_ASSETS`, then download, verify, and extract `Mind2Act-Mini-Assets` in a subshell so your working directory stays unchanged:

```sh
export ISAAC_PYTHON=/path/to/isaacsim/python.sh
export MINI_ASSETS="$PWD/Mind2Act-Mini-Assets"

hf download Mind2Act-World/Mind2Act-Mini-Assets --repo-type dataset --local-dir "$MINI_ASSETS"
(cd "$MINI_ASSETS" && sha256sum -c SHA256SUMS && for archive in archives/*.tar.zst; do tar --zstd -xf "$archive"; done)
```

For a single-task smoke check, you only need to extract `archives/shared-common.tar.zst` and the matching `archives/mini-<TASK>.tar.zst` inside `"$MINI_ASSETS"`.

Install the [v1.0.4 evaluator wheel](https://github.com/Mind2Act/Mind2Act_World/releases/download/v1.0.4/mind2act_dev-1.0.4-py3-none-any.whl) (or use `"$MINI_ASSETS/code/mind2act_dev-1.0.4-py3-none-any.whl"`):

```sh
export MIND2ACT_WHEEL=/path/to/mind2act_dev-1.0.4-py3-none-any.whl
"$ISAAC_PYTHON" -m pip install "${MIND2ACT_WHEEL}[isaac,agent,g05]"
```

From a checkout of this repository, you can also install directly from source:

```sh
"$ISAAC_PYTHON" -m pip install ".[isaac,agent,g05]"
```

Before running evaluation, start your model service and create `config/e2e.json` following the [policy setup guide](../policies/README.md), including any adapter dependencies. The asset download does not include your model configuration. For agents, follow [Agent setup](agent-runtime.md) and use `config/agent.json`. Keep results from different models in separate output directories.

## 4. Running Evaluation and Scoring

`"$MINI_ASSETS/SCENES.json"` indexes all `720` evaluation episodes, while `SCENES-CLEAN.json` and `SCENES-RANDOM.json` list the `360` Clean and `360` Random episodes separately. Each JSON entry provides `mode`, `task_id`, `difficulty`, `instance_id`, `spec`, and `variation_manifest`.

### Run a single episode

Run a Clean episode with an end-to-end policy (`./config/e2e.json`):

```sh
"$ISAAC_PYTHON" -m mind2act_eval.cli run \
  --spec "$MINI_ASSETS/specs/PR1/medium/clean/PR1_medium_04b867fb0d33c0b3.json" \
  --asset-root "$MINI_ASSETS" \
  --config ./config/e2e.json \
  --e2e \
  --gpu 0 \
  --output-root ./outputs/mini-e2e/clean/PR1/medium/PR1_medium_04b867fb0d33c0b3
```

Run its paired Random episode (`--variation-manifest` defaults to `variation-<TASK>.json` on Mini World specs when omitted):

```sh
"$ISAAC_PYTHON" -m mind2act_eval.cli run \
  --spec "$MINI_ASSETS/specs/PR1/medium/random/PR1_medium_04b867fb0d33c0b3.json" \
  --asset-root "$MINI_ASSETS" \
  --variation-manifest variation-PR1.json \
  --config ./config/e2e.json \
  --e2e \
  --gpu 0 \
  --output-root ./outputs/mini-e2e/random/PR1/medium/PR1_medium_04b867fb0d33c0b3
```

To evaluate a multimodal tool agent, replace `--e2e --config ./config/e2e.json` with `--agent --config ./config/agent.json`; see [Agent runtime](agent-runtime.md) for runtime setup.

### Run the full 720-episode suite

Iterate over `"$MINI_ASSETS/SCENES.json"` and write each episode under `./outputs/mini-e2e/<mode>/<task_id>/<difficulty>/<instance_id>`. Completed episodes with an existing `score.json` are skipped automatically so interrupted runs can resume:

```sh
"$ISAAC_PYTHON" - <<'PY'
import json, os, shutil, subprocess, sys
from pathlib import Path

assets = Path(os.environ["MINI_ASSETS"])
scenes = json.loads((assets / "SCENES.json").read_text())

for row in scenes:
    out_dir = (
        Path("./outputs/mini-e2e")
        / row["mode"]
        / row["task_id"]
        / row["difficulty"]
        / row["instance_id"]
    )
    if any(out_dir.rglob("score.json")):
        continue
    shutil.rmtree(out_dir, ignore_errors=True)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "mind2act_eval.cli",
            "run",
            "--spec",
            str(assets / row["spec"]),
            "--asset-root",
            str(assets),
            "--config",
            "./config/e2e.json",
            "--e2e",
            "--gpu",
            os.environ.get("GPU", "0"),
            "--output-root",
            str(out_dir),
        ],
        check=True,
    )
PY
```

### Verify and summarize scores (`summarize-mini`)

Verify episode seals, scoring versions, and policy budgets, and compute the Mini World summary:

```sh
"$ISAAC_PYTHON" -m mind2act_eval.cli summarize-mini \
  --results-root ./outputs/mini-e2e \
  --output ./outputs/mini-e2e/mini-summary.json
```

Options:

- `--mode {all,clean,random}`: summarize all `720` episodes (default), the `360` Clean episodes, or the `360` Random episodes.
- `--allow-incomplete`: summarize partial runs during development (`complete: false` in the output JSON).
- `--json`: print the full JSON summary receipt to standard output.

`summarize-mini` reports **Overall Score** (0–100, including partial credit) and **Success Rate** (% of successful episodes). The terminal label **Weighted SR**, also abbreviated **WSR**, means weighted success rate; **Mini-720** refers to the 720-episode Mini evaluation set.

For Mini, both metrics use `25% Mind + 25% Act + 50% Mind2Act`, averaging difficulty levels and Clean/Random equally. With 2 Mind, 2 Act, and 4 Mind2Act tasks and equal episode counts, the complete-set success rate also equals the percentage of successful episodes across all 720 runs.

For a complete evaluation, check for **720/720 episodes** and **`complete: true`** in the summary. Use `--allow-incomplete` to inspect partial results while developing.

## 5. Citation

If you use Mind2Act Mini World, please cite our [technical report](https://arxiv.org/pdf/2611.26444):

```bibtex
@article{huang2026mind2actworld,
  title   = {{Mind2Act World}: A Diagnostic Benchmark for Embodied Mind, Physical Action, and Mind-Action Composition in Robotic Manipulation},
  author  = {Huang, Yuzhi and Wu, Jie and Huang, Fanding and Lin, Junchao and Zhang, Weichen and Xiong, Ziyi and Li, Yang and Xie, Zhengwei and Wang, Zhimin and Liu, Zhen and Huang, Jiazhen and Zhang, Yuzheng and Liu, Yuche and Yang, Hongyi and Tang, Chen and Tang, Shixiang and Aktas, Hakan and Wu, Adam and Wu, Duo and Ji, Kangye and Xie, Shuzhao and Liu, Huanan and Bu, Weijue and Li, Chenxin and Wang, Xinyuan and Bai, Tianyi and Mao, Yinan and Wang, Jiawei and Li, Minglei and Yu, Heng and Adeli, Ehsan and Li, Minchen and Li, Yong-Lu and Öztireli, Cengiz and Xu, Huazhe and Yu, Chao and Zhang, Jing and Zhang, Shanghang and Zhou, Weitao and Zhu, Wenwu and Chi, Cheng and Jiang, Jingyan and Wang, Zhi},
  journal = {arXiv preprint arXiv:2611.26444},
  year    = {2026},
  url     = {https://arxiv.org/abs/2611.26444}
}
```
