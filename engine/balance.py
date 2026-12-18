"""Count wins with each card offered and each card actually used by the tested policy."""
import argparse

import jax
import jax.numpy as jnp
import numpy as np

from engine import HEART, NAMES, load_params
from engine.model import COMBAT_MODES
from training.learn import schedule
from training.policy import FEATURES, pack, read_policy
from training.rollout import batch


@jax.jit
def counts(results, samples):
    """Count a card at most once per game. Exclude padded steps after the match."""
    columns = jnp.array([FEATURES.index('card:' + name) for name in NAMES[:HEART]])
    offered = samples.features[:, 0, :, :][:, :, columns].any(axis=1)
    selected = samples.features[jnp.arange(results.size)[:, None], jnp.arange(samples.valid.shape[1]),
                                samples.action]
    played = ((selected[:, :, columns] > 0) & samples.valid[:, :, None]).any(axis=1)
    present = jnp.stack([offered, played])
    return jnp.stack([present.sum(axis=1), (present & (results[:, None] > 0)).sum(axis=1)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--policy', default='house')
    parser.add_argument('--against', nargs='+', default=['rush', 'warden', 'random'])
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--games', type=int, required=True)
    parser.add_argument('--batch', type=int, required=True)
    parser.add_argument('--combat', choices=COMBAT_MODES, default='instant')
    args = parser.parse_args()
    if min(args.games, args.batch) < 1:
        parser.error('games and batch must be positive')
    p = load_params(combat=args.combat)
    player = pack(read_policy(args.policy))
    pool = np.stack([pack(read_policy(name)) for name in args.against])
    totals = np.zeros((2, 2, HEART), dtype=int)
    for start in range(0, args.games, args.batch):
        n = min(args.batch, args.games - start)
        inputs = schedule(player, pool, args.seed, n, offset=start)
        totals += np.asarray(counts(*batch(*inputs, p)))
    appearances, wins = totals
    print(f'{args.policy} vs {", ".join(args.against)}, {args.games} games')
    print('card            opening W/N     deployed W/N')
    for i, name in enumerate(NAMES[:HEART]):
        print(f'{name:16}' + ''.join(f'{wins[j, i]}/{appearances[j, i]}'.ljust(16) for j in range(2)))


if __name__ == '__main__':
    main()
