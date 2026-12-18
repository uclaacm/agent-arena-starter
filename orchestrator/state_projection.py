import math

import jax

from engine import NAMES, State, load_params, observe
from engine.compute import BUDGET
from orchestrator.entity_view import iter_live_entities, tower_health
from orchestrator.formats import PROTOCOL_VERSION

_observe = jax.jit(observe)


def project_state(battle: State, player_id: int, request_id: int, params=None) -> dict:
    """Serialize the same masked observation consumed by JAX policies."""
    p = load_params() if params is None else params
    obs = jax.device_get(_observe(battle, player_id, p))
    return dict(
        protocol_version=PROTOCOL_VERSION, request_id=request_id,
        compute_remaining=BUDGET - int(battle.clock.spent[player_id]),
        **encode_observation(obs))


def encode_observation(obs):
    """Serialize one masked host observation without exposing hidden board data."""
    return dict(
        tick=int(obs.tick), elixir=float(obs.elixir), legal=obs.legal.tolist(),
        hand=[NAMES[c] for c in obs.hand], next_card=NAMES[obs.next_card],
        own_troops=list(iter_live_entities(obs, 0)),
        enemy_troops=list(iter_live_entities(obs, 1)),
        towers=dict(own=tower_health(obs, 0), enemy=tower_health(obs, 1)))


def decode(response, hand):
    """Return the loggable action and [slot, x, y] for the engine. Reject bad coordinates."""
    wait = (-1, 0., 0.)
    if response is None:
        return None, wait
    card = response.get('card')
    x, y = response.get('x'), response.get('y')
    if response.get('action') != 'deploy' or not isinstance(card, str):
        return {'action': 'none'}, wait
    try:
        if not all(type(c) in (float, int) and math.isfinite(c) for c in (x, y)):
            return {'action': 'none'}, wait
    except OverflowError:
        return {'action': 'none'}, wait
    return (dict(action='deploy', card=card, x=x, y=y),
            (hand.index(card), x, y) if card in hand else wait)
