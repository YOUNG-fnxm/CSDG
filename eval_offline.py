import argparse, os, time, random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import gym
import d4rl

class Actor(nn.Module):
    def __init__(self, state_dim, action_dim, max_action):
        super().__init__()
        self.l1 = nn.Linear(state_dim, 256)
        self.l2 = nn.Linear(256, 256)
        self.l3 = nn.Linear(256, action_dim)
        self.max_action = max_action

    def forward(self, state):
        a = F.relu(self.l1(state))
        a = F.relu(self.l2(a))
        return self.max_action * torch.tanh(self.l3(a))

class Policy:
    def __init__(self, actor: Actor, device="cpu"):
        self.actor = actor.to(device)
        self.device = device

    def select_action(self, state: np.ndarray):
        with torch.no_grad():
            self.actor.eval()
            state = torch.FloatTensor(state).to(self.device)
            action = self.actor(state).cpu().numpy().flatten()
            self.actor.train()
        return action

def eval_policy(policy, env_name, seed, mean, std,
                seed_offset=100, eval_episodes=10):
    eval_env = gym.make(env_name)
    eval_env.seed(seed + seed_offset)
    eval_env.action_space.seed(seed + seed_offset)

    avg_reward = 0.0
    for ep in range(eval_episodes):
        state, done = eval_env.reset(), False
        while not done:
            state = (np.array(state).reshape(1, -1) - mean) / std
            action = policy.select_action(state)
            state, reward, done, _ = eval_env.step(action)
            avg_reward += reward

    avg_reward /= eval_episodes
    d4rl_score = eval_env.get_normalized_score(avg_reward) * 100

    print("---------------------------------------")
    print(f"Evaluation over {eval_episodes} episodes: "
          f"{avg_reward:.3f}, D4RL score: {d4rl_score:.3f}")
    print("---------------------------------------")
    return d4rl_score

def compute_dataset_stats(env_name):
    env = gym.make(env_name)
    dataset = d4rl.qlearning_dataset(env)
    obs = dataset["observations"]
    mean, std = obs.mean(0, keepdims=True), obs.std(0, keepdims=True) + 1e-6
    return mean, std

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def main(args):
    set_seed(args.seed)
    env = gym.make(args.env)
    state_dim  = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    max_action = float(env.action_space.high[0])

    actor = Actor(state_dim, action_dim, max_action)
    ckpt = torch.load(args.model, map_location=args.device)
    actor.load_state_dict(ckpt if isinstance(ckpt, dict) else ckpt["state_dict"])
    policy = Policy(actor, device=args.device)

    if args.mean is None or args.std is None:
        mean, std = compute_dataset_stats(args.env)
    else:
        mean = np.load(args.mean)
        std  = np.load(args.std)

    start = time.time()
    eval_policy(policy, args.env, args.seed, mean, std,
                eval_episodes=args.episodes)
    print(f"total time {time.time()-start:.1f}s")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", type=str, default="halfcheetah-medium-v2")
    parser.add_argument("--model", type=str, default="actor_halfcheetah_medium.pth")
    parser.add_argument("--mean", type=str, default=None)
    parser.add_argument("--std", type=str, default=None)
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str,
                        default="cuda" if torch.cuda.is_available() else "cpu")
    main(parser.parse_args())
