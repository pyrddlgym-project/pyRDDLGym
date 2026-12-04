import sys

import pyRDDLGym
from pyRDDLGym.core.server import RDDLSimServer


def main(domain, instance, rounds=30, time=300, port=2323, seed=None):
    env = pyRDDLGym.make(domain, instance)
    agent = RDDLSimServer(env.domain_text, env.instance_text, rounds, time,
                          port=port, seed=seed)
    agent.run()


if __name__ == "__main__":
    args = sys.argv[1:]
    domain, instance = "Wildfire", 0
    if len(args) == 2:
        domain, instance = args
    main(domain, instance)
