# Diffusion policy vs. behavior cloning for square nut assembly

![Evaluation success rate against gradient steps for behavior cloning and two diffusion policies](results/completion_vs_gradient_steps.png)

In robomimic's Square task, a simulated robot arm picks up a square nut and fits it over a peg. The policy sees two camera images (a front view and a wrist view) plus the gripper's position, orientation and finger state, and outputs small end-effector motions plus a gripper command. This project trains three visuomotor policies on the proficient-human demonstrations with the same image encoder and transformer backbone, so that the only difference is how actions are produced: a diffusion policy that predicts noise, a diffusion policy that predicts clean actions directly, and a behavior-cloning regressor. After 100,000 gradient steps the diffusion policies succeed in 72% and 76% of 25 evaluation episodes, against 20% for behavior cloning.

## How it works

- **Shared perception.** Each camera image goes through a ResNet-18 with group normalization and random crops. The image features and the robot state are combined into a single observation embedding.
- **Diffusion policy.** Instead of predicting one action, the model generates a sequence of 10 future actions. It starts from random noise and removes it over 50 denoising steps (DDPM), with every step conditioned on the observation. A small transformer does the denoising. The robot executes the first 8 actions, then plans again from the new observation.
- **Two training targets.** The eps model learns to predict the noise that was added to a demonstrated action sequence. The x0 model learns to predict the clean sequence itself. Both are standard ways to train the same kind of model; here they are compared side by side.
- **Behavior-cloning baseline.** The same transformer is called once with a blank input and trained with mean squared error to output the next action directly. It predicts one action per step and replans at every step.
- **Optional action reuse.** Consecutive plans overlap by two steps. `--reuse_weight` blends the actions left over from the previous plan into the new one.

![The x0 diffusion policy turning random noise into a smooth 10-step end-effector path](results/diffusion_policy_x0/reverse_diffusion_x0.gif)

*The x0 model denoising one 10-action plan, from pure noise at step 50 to the final path at step 0. The path is drawn from the end-effector's starting point (×), and the axes rescale every frame.*

Full-length videos of the reverse-diffusion process are in [`results/diffusion_policy_x0/reverse_diffusion_x0.mp4`](results/diffusion_policy_x0/reverse_diffusion_x0.mp4) and [`results/diffusion_policy_eps/reverse_diffusion_eps.mp4`](results/diffusion_policy_eps/reverse_diffusion_eps.mp4).

## Results

Success rate over 25 episodes, from `results/*/eval_metrics.csv`. Each run trained for 100,000 gradient steps.

| Policy | Best periodic evaluation | Final evaluation | Training time |
|---|---|---|---|
| Diffusion, clean-action target (x0) | 72% (100k steps) | 76% (19/25) | 6.0 h |
| Diffusion, noise target (eps) | 60% (60k, 80k, 90k steps) | 72% (18/25) | 6.0 h |
| Behavior cloning | 28% (70k steps) | 20% (5/25) | 5.2 h |

- Periodic evaluations ran every 10,000 steps. The final evaluation is a separate set of 25 episodes after training ends, which is why the plot shows two points at 100k.
- With only 25 episodes the estimates are noisy. The eps model scored 48% at its 100k checkpoint and 72% one gradient step later.
- Both diffusion policies improve over most of training. Behavior cloning peaks at 70k steps and then declines.
- Action reuse on the eps model (`results/bonus_reuse_eps_20261012/`) gave 60% with no reuse, 68% at weight 0.25 and 56% at weight 0.5, all within the evaluation noise.
- The logs also record mean reward, but the two scripts accumulate reward differently, so only success rate is compared.

## Setup

Tested on Ubuntu 22.04 and WSL2 with Python 3.10. You need Git, CMake, a C++ compiler, [uv](https://docs.astral.sh/uv/), and EGL or Mesa OSMesa for rendering. From the repository root:

```sh
uv venv --python 3.10 .venv
uv pip install --python .venv/bin/python -r requirements.txt
source .venv/bin/activate
```

## Quick check

The repository includes one complete 127-step human demonstration in `examples/square-demo.hdf5`. This runs a single training step and a two-step rollout on the CPU to confirm the setup works:

```sh
python diffusion_policy.py --dataset_path examples/square-demo.hdf5 --gradient_steps 1 --batch_size 2 --eval_episodes 1 --max_episode_steps 2 --diffusion_steps 3 --device cpu --results_dir runs/demo
```

## Full dataset and experiments

```sh
bash fetch-data.sh
python diffusion_policy.py                # noise target (eps)
python diffusion_policy.py --predict_x0   # clean-action target (x0)
python bc.py                              # behavior cloning
```

`fetch-data.sh` downloads both parts of the 2.60 GB Square proficient-human image dataset from this repository's `experiments-v1` release, reassembles the HDF5 file and verifies its SHA-256 checksum. The same release has `training-results.tar` with the original training metrics, plots, videos and checkpoints; extract it from the repository root to restore `results/`.

Full training runs 100,000 gradient steps by default. Training can overwrite checkpoints, so pass a new `--results_dir` for new experiments. To evaluate a saved checkpoint, use `--mode inference --model_path PATH` with the matching architecture and dataset.

## Credits

Developed from starter code for the University of Toronto course CSC2626. The Square task and demonstrations come from [robomimic](https://robomimic.github.io/docs/datasets/robomimic_v0.1.html) (Mandlekar et al., CoRL 2021, MIT License). The dataloader, diffusion process and network backbones are adapted from [CleanDiffuser](https://github.com/CleanDiffuserTeam/CleanDiffuser) (Apache License 2.0). See the module docstrings and the license texts in `licenses/`.
