'''In this example, a random policy is constructed and its performance is
evaluated on a specified domain. 

The syntax for running this example is:

    python run_gym.py <domain> <instance> [<episodes>] [<seed>]
    
where:
    <domain> is the name of a domain located in the /Examples directory
    <instance> is the instance number
    <episodes> is a positive integer for the number of episodes to simulate
    (defaults to 1)
    <seed> is a positive integer RNG key (defaults to 42)
'''
import sys

import pyRDDLGym
from pyRDDLGym.core.policy import NoOpAgent, RandomAgent


def main(domain, instance, episodes=1, seed=42, agent='random', render=True, verbose=True):
    env = pyRDDLGym.make(domain, instance)
    if agent == 'random':
        policy = RandomAgent(env, seed=seed)
    elif agent == 'noop':
        policy = NoOpAgent(env.action_space)
    else:
        raise ValueError(f'Agent <{agent}> is invalid, must be one of [random, noop].')
    stats = policy.evaluate(env, episodes=episodes, verbose=verbose, render=render, seed=seed)
    env.close()
    print(f'episodes = {episodes}\n'
          f'return   = {stats["mean"]:.4f} +/- {stats["stderr"]:.4f} (mean +/- stderr)\n'
          f'           median {stats["median"]:.4f}, std {stats["std"]:.4f}, '
          f'min {stats["min"]:.4f}, max {stats["max"]:.4f}\n'
          f'steps    = {stats["lengths"].mean():.1f} on average')
    return stats


if __name__ == "__main__":
    args = sys.argv[1:]
    if len(args) < 2:
        print('python run_gym.py <domain> <instance> [<episodes>] [<seed>]')
        exit(1)
    kwargs = {'domain': args[0], 'instance': args[1]}
    if len(args) >= 3: kwargs['episodes'] = int(args[2])
    if len(args) >= 4: kwargs['seed'] = int(args[3])
    main(**kwargs)
