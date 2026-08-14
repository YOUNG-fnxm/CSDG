# CSDG
<p align="center">
  <a href="[https://arxiv.org/abs/2608.02508](https://arxiv.org/abs/2608.03108)">
    <img src="https://img.shields.io/badge/ARXIV-PAPER-B31B1B?style=for-the-badge&logo=arxiv&logoColor=white&labelColor=555555" alt="arXiv Paper">
  </a>
</p>

# Convex-Hull-Neighborhood Smooth Dual Generalization: Controlling Local Correction Propagation in Offline RL
Implementation of the CSDG algorithm.

## Environment
[MuJoCo 210](https://mujoco.org/) 
[OpenAI gym 0.23.1](https://github.com/openai/gym) with the [D4RL datasets](https://github.com/Farama-Foundation/D4RL). 
and [PyTorch 1.13.0](https://github.com/pytorch/pytorch) and [Python 3.8](https://www.python.org/).

## Quick Start
For safety reasons during the review period, we provide pseudocode and code comments instead of the key parts of the code, but you can still use the following command to check the model file and get started quickly:
```
python eval_offline.py --env halfcheetah-medium-v2 --model actor_halfcheetah_medium.pth
python eval_offline.py --env hopper-medium-v2 --model actor_hopper_medium.pth
```
## Usage


### Offline RL Training

Use the following command to train offline RL on D4RL, including Gym locomotion and Antmaze tasks, and save the models.
```
python train_offline.py --env halfcheetah-medium-v2 --lam 0.25 --mu 0.5 --nu 0.1 --save_model
python train_offline.py --env antmaze-umaze-v2 --lam 0.25 --mu 0.5 --nu 0.5 --no_normalize --save_model
```
and use command to medium-expert or expert envs.

```
python train_offline.py --env halfcheetah-medium-expert-v2 --lam 0.25 --mu 0.5 --nu 10 --save_model
```

### Logging

You can view saved runs using TensorBoard.

```
tensorboard --logdir <run_dir>
```
## Citation

If you use RoMeRL in your research, please cite:

```bibtex
@article{yang2026convex,
  title={Convex-Hull-Neighborhood Smooth Dual Generalization: Controlling Local Correction Propagation in Offline RL},
  author={Yang, Yi and Chen, Zhennan and Lv, Mingfeng and Li, Hanlei and Ruan, Zhengsen and Yang, Lvqing},
  journal={arXiv preprint arXiv:2608.03108},
  year={2026}
}
}
