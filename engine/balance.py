"""Count wins with each card offered and each card actually used by the tested policy."""
import argparse

import numpy as np

from engine import HEART, NAMES, load_params
from training.policy import read_policy
from training.rollout import turns


def counts(game, seat):
    """Track one game without saving snapshots or counting rejected orders."""
    _, before = next(game)
    present = np.zeros((2, HEART), dtype=bool)
    present[0, np.asarray(before.deck[seat, :4])] = True
    for moves, after in game:
        if after.accepted[seat]:
            card = int(before.deck[seat, moves[seat, 0]])
            present[1, card] = True
        before = after
    return np.stack((present, present & (int(before.winner) == seat)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--policy', default='house')
    parser.add_argument('--against', nargs='+', default=['rush', 'warden', 'random'])
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--games', type=int, required=True)
    parser.add_argument('--batch', type=int, default=32, help='Report progress after this many games')
    args = parser.parse_args()
    if min(args.games, args.batch) < 1:
        parser.error('games and batch must be positive')
    if not 0 <= args.seed <= 2**32 - (args.games + 1) // 2:
        parser.error('all seeds must fit in unsigned 32 bits')
    p = load_params(combat="grid")
    player = read_policy(args.policy)
    pool = [read_policy(name) for name in args.against]
    totals = np.zeros((2, 2, HEART), dtype=int)
    for i in range(args.games):
        pair, seat = divmod(i, 2)
        rival = pool[pair % len(pool)]
        a, b = (rival, player) if seat else (player, rival)
        totals += counts(turns(a, b, args.seed + pair, p), seat)
        if (i + 1) % args.batch == 0:
            print(f'{i + 1}/{args.games} games', flush=True)
    appearances, wins = totals
    print(f'{args.policy} vs {", ".join(args.against)}, {args.games} games')
    print('card            opening W/N     deployed W/N')
    for i, name in enumerate(NAMES[:HEART]):
        print(f'{name:16}' + ''.join(f'{wins[j, i]}/{appearances[j, i]}'.ljust(16) for j in range(2)))


if __name__ == '__main__':
    main()
