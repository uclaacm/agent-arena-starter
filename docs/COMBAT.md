# AAA combat reference

**Review draft • Grid v2** — detailed rules for [match §6](MATCH.md). The 16 playable cards and both permanent towers use the current AAA balance data. Each seat uses the same definitions. Where the overview leaves a choice open, this document supplies the proposed decision for implementation and tests.

**Status.** The numerical roster, tower activation, 10 Hz clock, formation size, target layers, cooldowns, building wear and spell reduction describe the prototype. The prototype also implements the integer range checks, mirrored spawn order, seeded center ties and rounded movement. The local grid event uses the fine attack clock in §5 with cell placement. The original instant profile applies ordinary damage on the firing tick. The two research profiles isolate timing and precision changes. All four modes share the same roster, deck rules, movement speeds, decision budget and spell delay. The grid pathfinder, collision weights and full mirror contract remain design targets. No experimental passive is enabled in this baseline. There is no direct unit control.

### Choose a clock for a reproducible experiment

| Mode | Combat step | Position spacing | Ordinary attacks | Agent prompt |
| --- | ---: | ---: | --- | ---: |
| `instant` | 100 ms | 0.005 tiles | Hit on release | 500 ms |
| `delayed` | 100 ms | 0.005 tiles | 100 ms wind-up, up to 500 ms in flight | 500 ms |
| `fine` | 10 ms | 0.0005 tiles | Same physical wind-up and maximum flight as delayed | 500 ms |
| `grid` | 10 ms | 0.0005 tiles | Fine combat with direct cell targeting | 500 ms |

The 100 Hz simulation makes ten movement, targeting, release, impact and death checks in each public tick. It carries fractional movement across steps to reduce diagonal drift. A 0.8 second attack period still lasts 0.8 seconds. Card activation, spell delay, resource credit, building decay, match deadlines and policy delivery keep their original 100 ms schedule. Fine mode uses integer positions, movement, collision spacing, attack clocks and projectile comparisons. The policy and spectator interfaces convert coordinates back to tiles. Fine mode credits energy in integer quanta of 1/28 so the first affordable tick is exact. Grid inputs use local cell numbers. Fine inputs retain continuous coordinates. A Heart loss or overtime tower lead stops the simulation at its first decisive substep. The public tick rounds up to the enclosing boundary.

Use `python -m engine.verify --seed 33` to play each mode twice with House versus Rush, compare full spectator snapshot streams and print their SHA-256 digests. An identical replay needs the same engine, configuration, platform, seed, policy files, seats and action delivery times. Live inference wall time is a separate input. A private timed trace records those durations for replay. Do not compare digests across different modes.

The verifier also sweeps 1,620 positive points on the Spire radius, spaced 0.005 tiles apart. For each distance d the continuous flight time is `500 ms × d / 8.1`. Arrival rounds up to the next simulation step. Compare the observed error with the expected mean of 49.846 ms in delayed mode and 4.969 ms in fine mode. This benchmark measures rounding in AAA’s flight model. It says nothing about win-rate quality, other games or rendering fidelity.

### Reproduce the timing experiment

Use the same seeds, opponents, seats, decks and weights. Run from the repo or the extracted starter kit with its dependencies installed.

```sh
python -m training data --combat instant --teacher house --against rush warden random --games 12 --seed 27 --out instant.npz
python -m training data --combat delayed --teacher house --against rush warden random --games 12 --seed 27 --out delayed.npz
python -m training play house rush --combat delayed --seed 27 --out logs/delayed.jsonl
```

Add a third run with `--combat fine --out fine.npz` to isolate resolution changes from instant versus delayed attacks. Each archive records the mode under `combat`, plus the seed, learner seat, policies, legal actions, choices, rewards and result per game. The paired archives share their opening conditions. Both policies act on the evolving state, so decisions can diverge once damage timing changes. Use `valid` to exclude padded and busy intervals. Measure the same policy under both timings before retraining. Treat twelve games as a smoke test.

```python
import numpy as np

with np.load("instant.npz") as a, np.load("delayed.npz") as b:
    for key in ("seed", "seat", "actor", "opponent", "decks"):
        np.testing.assert_array_equal(a[key], b[key])
    print("Changed outcomes", (a["result"] != b["result"]).sum())
    for run in (a, b):
        print(run["combat"].item(), run["valid"].sum(), "decisions")
```

### Which rules to train against

| Decision | Included simulator | Proposed grid v2 |
| --- | --- | --- |
| Pick an enemy | Keep a valid lock. Otherwise take the closest eligible enemy by squared distance. Permanent towers remain candidates outside sight. Break distance ties by current lane and spawn ID. The seeded preference resolves the centerline. | Keep the lock, then consider in-range enemies before reachable pursuits. Compare route lengths and use the original anchor at the centerline. |
| Cross the field | Ground units steer to the nearer bridge. In the river their centers are constrained to ±0.85 tiles from its center. Flying units travel directly. | Search open paths around hard footprints. Use the full two-tile deck. |
| Make space | Spread allies on the same layer horizontally. Clamp the push to a movement step. A stationary or engaged body stays put. | Resolve weighted overlap for both allies and enemies on the same layer. |
| Resolve a hit | Acquire and test range at the start of a step. An active attacker with zero cooldown hits in that step. Splash and due spells use the starting positions. | Use the optional delayed mode. Check again after movement. Wind up for one tick, then release. Resolve tracked and area shots on arrival. |
| Read the export | Cost, count, HP, speed, layers, sight, reach, raw damage, tower damage, period, splash, activation delay, building lifetime and spell delay describe the current simulator. | Delivery type, wind-up and ordinary flight apply in delayed mode. Mass and soft body radius remain proposals. |

For a stationary Pollen at the entrance and a ready Spire, the default mode records damage on steps **1, 9, 17, 25, 33, 41**, counting the first step as 1. Section 5 works through the same case with delayed projectile travel. Viewer effects never delay a policy observation.

## 1. Reading a unit

An attack period is the number of 100 ms ticks between consecutive releases against a continuously valid target. Speed is tiles per second. Sight, reach and splash are planar radii in tiles. HP and damage are **per body and per victim**. A group pays its energy cost once. A dash means the stat does not apply. Ground targets include buildings and towers. All means ground, air and structures. Structures means temporary defenses and towers only. Every hit is hostile-only. A spell's listed hit is before permanent tower reduction.

| Name | Class | Cost | Bodies | HP | Speed | Sight | Reach | Hit | Period | Splash | Targets | Delivery |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| Mossback | Ground | 5 | 1 | 810 | 1.55 | 5 | 1.35 | 86 | 13 | – | Structures | Contact |
| Pebbles | Ground | 2 | 3 | 96 | 2.85 | 5 | 1 | 28 | 8 | – | Ground | Contact |
| Pollen | Air | 3 | 1 | 205 | 2.15 | 5 | 4.5 | 51 | 8 | – | All | Tracked |
| Kiln | Ground | 4 | 1 | 335 | 1.85 | 5 | 3.9 | 78 | 14 | 2.25 | All | Area |
| Thorn | Ground | 3 | 1 | 390 | 2.45 | 5 | 1.2 | 72 | 8 | – | Ground | Contact |
| Lumen | Air | 4 | 1 | 355 | 2.95 | 5 | 1.5 | 124 | 10 | – | Structures | Contact |
| Puffcaps | Ground | 3 | 3 | 145 | 2.05 | 5 | 1.5 | 34 | 11 | 1.65 | Ground | Contact |
| Marble | Ground | 2 | 1 | 165 | 2.4 | 5 | 3.6 | 35 | 7 | – | All | Tracked |
| Bramble | Building | 3 | 1 | 405 | – | 4.7 | 4.7 | 52 | 7 | – | All | Tracked |
| Cairn | Building | 4 | 1 | 530 | – | 5.3 | 5.3 | 72 | 14 | 1.8 | All | Area |
| Roottusk | Ground | 5 | 1 | 725 | 1.65 | 5 | 1.65 | 96 | 14 | 1.75 | Ground | Contact |
| Hoppers | Ground | 3 | 3 | 124 | 3.25 | 5 | 1.15 | 49 | 8 | – | Structures | Contact |
| Wisp | Air | 3 | 2 | 105 | 2.35 | 5 | 3.6 | 33 | 8 | – | All | Tracked |
| Quill | Ground | 4 | 1 | 195 | 1.95 | 5.8 | 5.8 | 94 | 12 | – | All | Tracked |
| Sunburst | Spell | 4 | – | – | – | – | – | 205 | – | 2.75 | All | Cast |
| Hailbloom | Spell | 2 | – | – | – | – | – | 85 | – | 3.25 | All | Cast |
| Heart | Tower | – | 1 | 4920 | – | 5 | 5 | 49 | 9 | – | All | Tracked |
| Spire | Tower | – | 1 | 3300 | – | 8.1 | 8.1 | 40 | 8 | – | All | Tracked |

Use `python -m engine.reference` for the machine-readable profile or add `--table` to reproduce this table. The sources are `engine/roster.json`, `engine/arena.json`, `engine/decks.py` and the configured clock. Snapshot the exported profile with each rules hash. Damage per second is a convenient comparison, never an input to simulation. For one body hitting continuously it is `10 × hit / period`. For a group multiply by the number of surviving members that actually connect.

### What survives a hit

Each column starts with one full-health body. The Spire column assumes one tower, uninterrupted fire and no other hits. Measure from first **impact** to lethal impact to isolate the attack interval from the opening wind-up and travel. Zero HP means death. Each spell column tests one cast independently.

| Troop | Spire hits | First hit to lethal (s) | HP after Sunburst | HP after Hailbloom |
| --- | ---: | ---: | ---: | ---: |
| Mossback | 21 | 16.0 | 605 | 725 |
| Pebbles | 3 | 1.6 | 0 | 11 |
| Pollen | 6 | 4.0 | 0 | 120 |
| Kiln | 9 | 6.4 | 130 | 250 |
| Thorn | 10 | 7.2 | 185 | 305 |
| Lumen | 9 | 6.4 | 150 | 270 |
| Puffcaps | 4 | 2.4 | 0 | 60 |
| Marble | 5 | 3.2 | 0 | 80 |
| Roottusk | 19 | 14.4 | 520 | 640 |
| Hoppers | 4 | 2.4 | 0 | 39 |
| Wisp | 3 | 1.6 | 0 | 20 |
| Quill | 5 | 3.2 | 0 | 110 |

Sunburst removes a full Pollen exactly. Hailbloom alone kills no full-health troop in this roster. It leaves a Pebble on 11 HP and a Wisp on 20, so either falls to the next Spire shot. A single Spire must hit each Pebble three times to clear an intact trio. Lumen has 35 HP after eight Spire shots. It must release its attack by the tick of the ninth shot. Thorn cannot divert Lumen because it is a mobile ground unit and Lumen only seeks structures. A Bramble can pull Lumen, fire back and eventually expire.

## 2. Where a tower can hit

All coordinates below are continuous world coordinates. Origin is the bottom left for blue. The board measures 20 by 32. A unit's ground center determines range even in flight, during an attack pose or when the viewer spreads overlapping models. Test squared distance with an inclusive boundary. No bonus for sprite size, collision width, elevation, aim direction or team.

| Structure | Blue center | Red center | Radius | Single-target damage | Condition |
| --- | --- | --- | ---: | --- | --- |
| Left Spire | (4, 7) | (4, 25) | 8.1 | 40 every 8 ticks, 50 DPS | Awake at reset |
| Right Spire | (16, 7) | (16, 25) | 8.1 | 40 every 8 ticks, 50 DPS | Awake at reset |
| Heart | (10, 3) | (10, 29) | 5 | 49 every 9 ticks, 490/9 DPS | First positive damage to the Heart or destruction of either friendly Spire |

- A Spire can see its entire home bridge entrance. Blue's lip is y = 15, red's is y = 17. Bridge centers are x = 4 and x = 16, each with edges one tile either side. The worst corner has squared distance 65, under 65.61. Maximum lateral offset exactly on the lip is √1.61 ≈ 1.269 tiles. At the centerline of the lane the circle reaches 0.1 tile into the crossing. At midriver the distance is 9, outside reach.
- Both friendly Spires can cover the middle. At x = 10, the half-height of their overlap is √29.61 ≈ 5.442 around y = 7 or 25. Each independently attacks if eligible. A sleeping Heart does nothing, including against adjacent enemies. Waking is irreversible. If damage arrives at tick t, first acquisition is t+1, then normal wind-up. No free shot on awakening.
- Range is checked before release. A unit moving out of range immediately after release cannot cancel an existing tracked shot. Multiple defenders may commit to the same low-HP target. Excess damage never transfers. An airborne attacker does not extend or shorten the circle.

| Blue left Spire probe | Mirrored red right probe | Expected |
| --- | --- | --- |
| (3, 15) | (17, 17) | In range, outside corner |
| (4, 15.100) | (16, 16.900) | In range, exact limit |
| (4, 15.105) | (16, 16.895) | Out of range by one simulation unit |
| (4, 16) | (16, 16) | Out of range at midriver |
| (10, 11) | (10, 21) | Both friendly Spires have range |
| (10, 7) | (10, 25) | Both Spires plus the Heart if awake |

## 3. Tile, formation and collision rules

1. **Precision.** The baseline uses 200 integer units per tile. Fine mode uses 2,000. Values in this section use baseline units unless otherwise specified. The baseline scale is the least common denominator of the configured reaches, radii, formation spacing, cell centers and one tick of straight movement. An 8.1 Spire radius is 1,620 baseline units or 16,200 fine units. Use integer squared distances for all thresholds. Positions displayed in pixels are never read back into combat. For normalized motion round vector components to nearest integer, ties to even. Always subtract positions before normalization. Clamp the last step to the waypoint. No epsilon based on seat or direction.
2. **Deployment.** The anchor is the exact center of the chosen legal cell. A single member uses offset 0. A pair uses ±85 units. A trio uses 0 and ±170 units, horizontally. The anchor is the group center for an unobstructed pair. Number the center first when present, then the member toward the nearer side edge, then its opposite. At a footprint, border or locked territory, reserve the closest available legal cell centers for displaced members, sorted by squared distance to their ideal center, then smaller home depth, then toward the anchor's nearer edge. Keep at least 170 units between starting centers in that group. Validate and allocate the entire group together.
3. **Occupancy.** Each side has 12 non-permanent body slots shared by creatures and buildings. A group requires one per body, a building one, and a spell none. A card accepted on tick t starts its one-second deployment immediately. The new bodies can be attacked, cannot move or attack, and keep their slots until death. On t+10 surviving bodies become active. No refund if a body dies early.
4. **Geometry.** Ground centers may not enter the interior of a live structure footprint or water off a bridge. Contact at its boundary is allowed. A unit can fight from there. Treat a tower as its 2×2 footprint and a building as one occupied cell. Use swept center segments to prevent clipping corners. Air has independent occupancy and crosses the river directly. Air still obeys deployment territory. Bodies on different layers never displace one another.
5. **Crowding proposal.** Body radius is half the existing formation spacing, 85 units. It only resolves soft contact. Set mass to per-body maximum HP. From one post-movement snapshot collect every overlapping same-layer pair, allies and enemies. For overlap o, displace body A away from B by `o × massB / (massA + massB)`, with the reciprocal share for B. Deployed structures and inactive bodies are fixed. A fixed body yields no distance. For coincident centers use the earlier spawn's local outward direction, or opposite homeward directions across teams. Sum corrections once, cap each moving body's correction at its one-tick speed, project to the last valid point on the segment, and retry any remaining overlap next tick. The solver never grants an extra attack.
6. **Decay.** A building wears from activation. With `a` active ticks elapsed, cumulative decay is `floor(maxHP × min(a, 300) / 300)`. Subtract the difference from the previous tick plus enemy damage. Destruction at zero is final. At 150 active ticks a fresh Bramble has 203 HP and Cairn has 265. At 300 both have zero. Towers do not decay. No card creates a building except Bramble or Cairn.

## 4. Targeting and movement

Run this sequence independently for each living, active attacker. All decisions read the same snapshot. Sleeping Hearts and inactive or destroyed entities cannot initiate an attack.

1. **Eligibility.** Exclude friendly, dead and untargetable entities. Apply the targets column before nearest comparisons. Pending deployments are visible. Lumen, Mossback and Hoppers ignore mobile targets, even when attacked. Ground melee can never splash a flying victim. No cloaking, critical hits, accuracy rolls, evasion, heals, chain attacks, buffs or manual taunts.
2. **Stay locked.** Keep a living, eligible target within inclusive reach through cooldown. A newly closer enemy does not steal this lock. Revalidate by spawn identity on every tick. Death, range exit or ineligibility drops the lock immediately and cancels an unreleased attack. A new body occupying the same slot never inherits a lock.
3. **Acquire.** First consider enemies already within reach, nearest squared distance first. A stationary unit stops here. For a mobile unit with no attackable candidate, consider eligible enemies within sight. Pick the shortest reachable route to an attack point, then smaller squared distance. This is how a nearby defender or a temporary building pulls a push. Without a reachable visible candidate, route toward the reachable live enemy tower with the shortest attack path. Re-evaluate pursuit each tick. An entity with no path waits and retries. There is no hidden pursuit timeout.
4. **Exact ties.** After the distance keys prefer the same lane, then the older spawn, then the lower stable member ordinal. Use a seat-relative key for permanent structures, Heart first, then the near-lane Spire, then the other Spire. At the exact middle use the lane of the unit's original anchor. Only a permanently centered structure or a completely symmetric state needs the tie bit in §6. Do not read array order, team color or the rendering ID.
5. **Route.** For a target already in reach stop even across water. Otherwise, for ground movement use the shortest traversable route to any point within reach. Use cell centers and eight neighbors, segment visibility from the current point, and a direct final segment truncated at reach. No diagonal corner cutting. Straight links cost 200 and diagonal links cost 283. For other segments use Euclidean lengths rounded to integer units. Equal-cost routes prefer the current lane, then fewer turns, then a stable neighbor order in actor-local coordinates. In that order try forward, forward-inward, forward-outward, inward, outward, back-inward, back-outward and back. Inward points toward the middle from the chosen lane. Air uses a direct segment. Discard obsolete paths when a footprint changes or a target moves. Bridge entry and exit keep the body on the same deck until the far bank. Units meeting on a bridge may close laterally.
6. **Advance.** Move at most `speed × 20` units of intended path per tick. For example Hoppers advance 65, Thorn 49 and Mossback 31 on a straight unobstructed path. Move during recovery if the target is gone or out of reach. Hold during a valid wind-up. After separation, recheck range before starting or releasing. If a locked unit stepped out of reach there is no free parting hit.

## 5. Attack timeline and damage

The following is the **delayed research clock**. Fine mode multiplies attack periods, wind-up and maximum travel in steps by ten, evaluates travel in 10 ms increments and measures the same real durations. Here t is the zero-based index of the step being processed. A replay labels its resulting state t+1. A one-tick wind-up and a maximum flight of one prompt give a precise baseline for playtesting. Recovery is measured release to release. No client animation or participant latency changes an attack period.

- At the first valid post-motion snapshot t, start wind-up if the next permitted release is at most t+1. On t+1 recheck the target. If valid, release and set next permitted release to `release + period`. If the target was lost, cancel without spending recovery and require a fresh wind-up. Reacquisition never clears existing recovery.
- Contact hits immediately on release. For a contact splash use the locked target's center and the attacker's allowed layers. For a tracked or area shot let d be release distance and R the attacker's reach. Travel is `max(1, ceil(5 × d / R))` ticks, fixed at release. For exact arithmetic use the first k in 1…5 satisfying `k² × R² ≥ 25 × d²`. A tracked shot follows the same spawn to impact and dissipates if it dies. An area shot keeps the release point and checks the victims there at impact. Killing the source after launch does not remove the shot.
- Spells launch on acceptance and resolve exactly five ticks later at the selected world cell center. Apply each radius inclusively. Hit each eligible enemy once, including inactive deployments. Empty casts spend energy. Sunburst deals 205 to a creature or building and 62 to each permanent tower in its disk. Hailbloom deals 85 and 26 respectively. The rounding rule is `floor((damage × 30 + 50) / 100)`. No slow or knockback is implicit in a spell name.
- Sum all due damage and decay against the same pre-damage set. Same-tick releases survive the sender's death. Clamp HP to zero and remove casualties together. Invalidate locks, update tower activation and territory, then decide victory before any new arrivals. At the final tick count all due impacts and discard later travel. Detailed cancellation reasons are still planned.
- Worked case, Spire versus one stationary Pollen at the near bridge edge. On acquisition at tick 0, release at 1, 9, 17, 25, 33 and 41. Land at 6, 14, 22, 30, 38 and 46. Pollen's HP after each hit is 165, 125, 85, 45, 5 and 0. It dies on hit six. This isolated example excludes motion and other attackers. A live Pollen is free to move.

## 6. Exact mirrors and fairness

**Seat reflection** swaps both sides and maps world y to 32−y. Keep x unchanged. Cell y becomes 31−y. **Lane reflection** maps world x to 20−x, leaves y unchanged and swaps the two Spire columns. Cell x becomes 19−x. Combining both gives a half-turn. Reflect directions, aim points, reservations, incoming effects, projectile endpoints, camera overlays and actor-local tie keys with the same transform. Mirror the hand, energy, hidden queue, pending call and measured latency trace along with their owner. A paired evaluation with different shuffles is a fairness experiment, not a reflection test.

**Symmetric ties require a convention.** At the exact center two equally distant valid targets can be reflections of each other. Always choosing the left one biases a lane. Use a recorded binary lane preference shared by both seats, derived independently of deck shuffles. Reverse that preference under lane reflection, preserve it under seat reflection and balance it across paired fixtures. Apply it only after the preceding keys tie. A structure with no originating lane uses the preference as its lane. Compare mapped spawn identities and attack events, never storage indices. Strict reflection requires mirroring this bit too.

**Acceptance.** Replay the same input trace in identity, lane, seat and combined orientations. Undo the transform after every tick. Require integer equality for position, HP, attack timers, targets, shots, splash victims, deaths, accepted actions, draws, territory, score, terminal tick and winner after mapping. Compare canonical state hashes. Reversing slot allocation, changing batch neighbors, pausing a replay or changing renderer must produce the same result. Any first difference gets a minimized fixture with the seed, input tape, tick, entity and mismatched field. Do not report full mirror coverage from tower probes alone.
