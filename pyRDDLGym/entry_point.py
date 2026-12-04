import argparse


EPILOG = 'For complete documentation, see https://pyrddlgym.readthedocs.io/en/latest/.'
DOMAIN_HELP = 'name of domain in rddlrepository or a valid file path'
INSTANCE_HELP = 'name of instance in rddlrepository or a valid file path'


def main():
    parser = argparse.ArgumentParser(prog='pyrddlgym',
                                     description='command line tools for pyRDDLGym',
                                     epilog=EPILOG)
    subparsers = parser.add_subparsers(dest='pyrddlgym', required=True)

    # simulation
    parser_run = subparsers.add_parser('run',
                                       help='simulate a policy on a RDDL problem and '
                                            'report statistics of its return',
                                       epilog=EPILOG)
    parser_run.add_argument('domain', type=str, help=DOMAIN_HELP)
    parser_run.add_argument('instance', type=str, help=INSTANCE_HELP)
    parser_run.add_argument('-a', '--agent', type=str, default='random',
                            choices=['random', 'noop'], help='policy to simulate')
    parser_run.add_argument('-e', '--episodes', type=int, default=1,
                            help='number of episodes to simulate')
    parser_run.add_argument('-s', '--seed', type=int, default=42, help='RNG seed')
    parser_run.add_argument('-r', '--render', action='store_true',
                            help='visualize the simulation')
    parser_run.add_argument('-q', '--quiet', action='store_true',
                            help='do not print the transitions at each step')

    # grounding
    parser_ground = subparsers.add_parser('ground',
                                          help='ground a RDDL problem and print the '
                                               'grounded domain and instance',
                                          epilog=EPILOG)
    parser_ground.add_argument('domain', type=str, help=DOMAIN_HELP)
    parser_ground.add_argument('instance', type=str, help=INSTANCE_HELP)

    # interval analysis
    parser_intervals = subparsers.add_parser('intervals',
                                             help='compute bounds on the return of a '
                                                  'policy with interval analysis',
                                             epilog=EPILOG)
    parser_intervals.add_argument('domain', type=str, help=DOMAIN_HELP)
    parser_intervals.add_argument('instance', type=str, help=INSTANCE_HELP)
    parser_intervals.add_argument('-p', '--policy', type=str, default='random',
                                  choices=['random', 'noop'], help='policy to bound')
    parser_intervals.add_argument('-m', '--method', type=str, default='support',
                                  help='how to bound random variables: support, mean, '
                                       'or a number p in (0, 0.5) for the [p, 1-p] '
                                       'percentiles')

    # formatting
    parser_format = subparsers.add_parser('format',
                                          help='format the source of RDDL files',
                                          epilog=EPILOG)
    parser_format.add_argument('files', type=str, nargs='+', help='RDDL file paths')
    parser_format.add_argument('-i', '--inplace', action='store_true',
                               help='overwrite the files instead of printing them')
    parser_format.add_argument('-w', '--width', type=int, default=100,
                               help='maximum line width')

    # rddlsim server
    parser_server = subparsers.add_parser('server',
                                          help='serve a RDDL problem to a rddlsim client',
                                          epilog=EPILOG)
    parser_server.add_argument('domain', type=str, help=DOMAIN_HELP)
    parser_server.add_argument('instance', type=str, help=INSTANCE_HELP)
    parser_server.add_argument('-r', '--rounds', type=int, default=30,
                               help='number of rounds')
    parser_server.add_argument('-t', '--time', type=int, default=300,
                               help='time allowed for the session, sent to the client')
    parser_server.add_argument('-p', '--port', type=int, default=2323, help='port')
    parser_server.add_argument('-s', '--seed', type=int, default=None, help='RNG seed')

    # dispatch
    args = parser.parse_args()
    if args.pyrddlgym == 'run':
        from pyRDDLGym.examples import run_gym
        run_gym.main(args.domain, args.instance, args.episodes, args.seed,
                     args.agent, args.render, not args.quiet)
    elif args.pyrddlgym == 'ground':
        from pyRDDLGym.examples import run_ground
        run_ground.main(args.domain, args.instance)
    elif args.pyrddlgym == 'intervals':
        from pyRDDLGym.examples import run_intervals
        run_intervals.main(args.domain, args.instance, args.policy, args.method)
    elif args.pyrddlgym == 'format':
        from pyRDDLGym.core.formatter import format_rddl
        for path in args.files:
            with open(path) as file:
                text = format_rddl(file.read(), args.width)
            if args.inplace:
                with open(path, 'w') as file:
                    file.write(text)
            else:
                print(text)
    elif args.pyrddlgym == 'server':
        from pyRDDLGym.examples import run_server
        run_server.main(args.domain, args.instance, args.rounds, args.time,
                        args.port, args.seed)
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
