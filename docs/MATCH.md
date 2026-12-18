# AAA • Match specification

**Design for review · grid rules v2 · one original 1v1 arena**

The player decides **what to play, where to place it and when to spend energy**. Every legal tile matters. After deployment, units navigate, acquire targets, attack and use any passive effects autonomously. There are no movement commands, focus orders or ability buttons. This applies equally to humans and agents.

This document defines the target for D06 in the competition backlog. The [grid demo](DECKS.md) implements the cell controls, direct aim, 100 Hz integer combat and private exports. The remainder describes the event target. The compact JSON model scores four legal candidates per slot, while Python players use the whole mask. The proposed rules below are specific to AAA. The scope runs from loading two seats to sealing a result and replay. Account progression, collection economies, team administration and other game modes are outside it.

## 1. What has to change

| Area | Local prototype | Required for the event |
| --- | --- | --- |
| Placement | Browser, GridDuel and grid Python players have 2,561 actions. Spells target any cell. | One cell convention, one card-specific mask, direct spell targeting and the same placement result on every surface |
| Deck | Eight shuffled cards, four visible, next card shown | Preserve ranked mirror decks and separate optional practice formats. Freeze draw rules and test paired seats |
| Battlefield | Two lanes, flying units, bridge steering, formation spacing, footprints, lane unlocks and building decay | Legal footprints, dynamic territory, crowd navigation, pulls, obstacles, no stalled bridge traffic |
| Combat | Range checks, locks, cooldowns, splash and spell delay. Grid combat uses substeps and recorded release and impact times | Authoritative wind-up, launch, travel, collision or impact, status and death events |
| Endgame | Three minutes plus up to two minutes of overtime, Heart and Spire scoring | Boundary fixtures for simultaneous losses, late hits, a visible tiebreak and dispute trace |
| Decisions | Separate credit and measured-time paths | Official measured time, one pending call per seat, prompt and arrival receipts, identical replay |
| Human play | Tap, drag, keyboard, legal previews, card details and private downloads | All cells, placement preview, touch and keyboard controls, private spatial demonstrations |
| Viewing | Original sprite and WebGL renderers, playback and live finals | Both renderers follow the same simulation events. Validate sound, readability, scrubbing and device performance |

## 2. Match setup and opening

1. Pin the rules, deck table, balance values, physics clock, action schema, observation schema, worker image and both entry hashes before loading. Give each seat an independent, clean worker. Load weights once. Readiness, countdown and shader compilation consume no game time.
2. Competition uses **Flash Current** for both seats. No draft, progression bonuses, randomized levels, hidden upgrades or mid-series deck editing. The immutable catalog in `engine/decks.py` defines membership. Practice can choose the same deck, any two of the eight presets, Grove versus Vale, or split eight pairs. Deck selection ends before reset and never enters the RL action space.
3. Shuffle each seat's eight distinct cards independently with the private match seed. Draw four slots, expose one next card and keep the remaining order private. The two deck lists are public. In paired evaluation, swap the players while preserving each seat's shuffle. Never pass the shuffle seed to a player.
4. At tick zero show the complete starting hand, next card, six energy, full towers and legal placement overlay on selection. Start both decision clocks on the same boundary. No seat acts during the countdown.
5. A successful play spends its listed cost once, fills that slot with the next card and puts the spent card at the back. Four more accepted plays bring it back. Waiting, invalid input, stale orders and poor connections never cycle cards. Store the card identity and hand revision with each order.

## 3. Every legal tile

### Coordinates

The field is **20 columns × 32 rows**. Cell indices are integers, x from 0 through 19 and y from 0 through 31. Each player sees home at the bottom. X increases rightward and y toward the enemy. For seat 1 convert to world cell `(x, 31-y)`. Continuous positions use `(x, 32-y)` for seat 1. A cell center is `(x+0.5, y+0.5)`. Resolve continuous movement on the [2,000-unit lattice](COMBAT.md) in the grid event. Round to whole cells only for picking or display. A tap selects the cell containing the projected point. Out-of-bounds taps cancel. Never clamp an off-board action to a legal tile.

| Geometry in local coordinates | Proposed rule |
| --- | --- |
| Home | Rows 0–14 inclusive. All 20 columns are selectable subject to the mask |
| River | Rows 15–16. Two traversable bridge decks at columns 3–4 and 15–16. No troop or building starts on the river or bridges |
| Away | Rows 17–31. Spells can strike here immediately |
| Heart | Center (10, 3). Footprint columns 9–10, rows 2–3 |
| Spires | Centers (4, 7) and (16, 7). Footprints columns 3–4 and 15–16, rows 6–7 |
| Enemy towers | Reflect the home footprints across the river. Live tower footprints block all troop and building drops. Destroyed footprints become ground after the destruction tick |
| Forward territory | After the left enemy Spire falls, unlock rows 17–19 in columns 0–9 for mobile deployments. The right Spire independently unlocks columns 10–19. The change is visible at the next observation. Defenders retain their home rights |

### Placement masks

The engine produces a boolean `legal[slot, y, x]` after checking match state, energy, capacity, territory, terrain and occupancy. The UI, SDK, JAX environment and host consume that definition. Report the first failed condition in the receipt. An optional geometry preview may show future placements while energy is low, with a separate visual treatment. It must never authorize a play.

| Card kind | Anchor rules | Resolution |
| --- | --- | --- |
| Ground troop | Any own or unlocked cell outside live structures and reserved building sites | Spawn locally and route over bridges. A nearby opponent can be intercepted |
| Flier | Same deployment zones as ground troops | Ignore water and ground obstacles after deployment. Ground-only defenders cannot acquire or splash air |
| Group | Same anchor as a single troop. Require space in the entity pool for the entire group | Center the group on the anchor and apply the [formation offsets](COMBAT.md). Reposition displaced members deterministically. Reject if the full formation cannot fit |
| Building | Practice only. Home rows 0–11, at least three continuous tiles from either live friendly Spire center. One-cell footprint clear of structures, reservations and grounded bodies | Reserve immediately. Reject if it seals either bridge's last route to the home Heart. No automatic relocation. Age out after 30 active seconds or earlier damage |
| Area spell | Any of the 640 cells, including water, friendly ground, enemy towers and empty ground | Strike the exact chosen center. Clip the effect at the board boundary. Check enemy targets at impact. No reflection, friendly fire or accidental snapping |

Moving units are soft obstacles for troop drops. Resolve contact at spawn. Static footprints are hard obstacles. Simultaneous mobile formations may contest the same legal point. Separate them by symmetric displacement. When a new building footprint conflicts with another valid simultaneous formation, reject the building reservation without spending its cost. Resolve all accepted reservations in the same tick. A later order cannot move an existing reservation.

**Opening fixture.** With sufficient energy and free slots, a single troop has 300 home cells less 12 occupied tower cells, or **288 legal anchors**. One enemy Spire loss adds 30. A spell always has 640 geometric targets. At insufficient energy the effective mask for that card is empty. Cover the far corners, cells directly behind each tower, the middle of both lanes, and both riverbanks. A deployment at (8, 11) must stay distinct from (9, 11). For slot 0 these are actions 229 and 230.

## 4. Actions, observation and learning

Use `wait()` or `deploy(slot, x, y)` for every player. Slots are 0–3. Coordinates always mean the actual destination. Do not accept booleans, fractions, strings, extra keys or a world-space coordinate from a seat-relative agent. Entity IDs are never player targets. A human can revise an unsent preview. After submission there is one pending action, subject to the same acceptance rules.

| Encoding | Contract |
| --- | --- |
| Transport | The host attaches match, seat, prompt ID, tick, expected card and hand revision. The agent returns only the action |
| Flat RL | 0 waits. A play is `1 + slot × 640 + y × 20 + x`. There are 2,561 indices including wait. Last index 2,560 is slot 3 at (19, 31) |
| Factorized RL | Sample wait or a playable slot, then a masked 32×20 distribution conditioned on that slot. An equivalent row then column model masks empty rows and illegal columns in the selected row. Sum conditional log probabilities for PPO |
| Masks | Flatten in slot, row, column order. Wait is legal at every live prompt. If every card is blocked, return wait without sampling an empty distribution. Terminal states have no prompt |
| Training | Support discrete policies, spatial PyTorch heads, behavior cloning, PPO and categorical diffusion. Apply legal masks after denoising and validate again at delivery. Do not allocate a feature vector for every card-cell pair at every tick |

**Worked example.** A player has Thorn in slot 0, six energy, a clear home field and no pending order. On tick 40 it sees a ground push in the left lane. It submits `deploy(0, 8, 11)`. The policy chose index 229. The local center is (8.5, 11.5). On the red seat that is world (8.5, 20.5). An adjacent drop at (9, 11) would yield a different path. Neither cell is replaced with a lane preset. At 501 ms measured latency the host delivers on tick 46, checks the original card, spends three energy, cycles the hand and reserves the unit. The next prompt is tick 50. Thorn becomes active at tick 56 if still alive.

**Receipt categories.** Store the proposal, the tick of settlement and one outcome. Use `accepted`, `wait`, `malformed`, `stale_prompt`, `changed_card`, `insufficient_energy`, `no_capacity`, `out_of_bounds`, `forbidden_zone`, `occupied`, `formation_blocked`, `path_blocked`, `conflict` or `match_ended`. Check ended matches first, then message structure and prompt ownership, then hand, energy, capacity and placement in that order. Only the judge can mark a worker failure. A rejected deployment never becomes a deferred action.

**Observation.** Provide version, local seat transform, tick, phase, time remaining, energy rate, own energy and capacity, hand, next card, known decks, card definitions, tile geometry, territory, legal mask, previous receipt and elapsed inference time. Provide visible towers and units with stable spawn IDs, owner, position, velocity, health, type, layer, active state, current visible target, cooldown, deployment timer and public effects. Include in-flight projectiles, spell centers, radii and due ticks once released. Include a padding mask for batched entity tensors. The hidden opponent hand, next draw, exact energy, unreleased action, model data and future events must never enter policy inputs. The public action history allows an agent to estimate resources.

**Recording.** For every real prompt keep the visible pre-decision state, legal mask, chosen action, submit time, measured duration, arrival, applied action, receipt, elapsed ticks, reward, termination and next prompt. Keep rejected choices separate from applied waits. Distinguish forced waits, deliberate waits, skipped prompts and padding. Skip unobserved intervals for imitation and discount RL returns by elapsed simulation time. Keep demonstrations seat-relative. Never turn a spectator replay into a privileged policy observation.

**Reference opponents and learning milestones.** Deliver random-legal, Bridge and Adaptive examples that query the same mask as entrants. Bridge saves four energy on offense. Adaptive prioritizes uncovered incoming threats and checks anti-air support before counterattacking. Include a spatial behavior-cloning baseline, an on-policy PPO loop and a discrete diffusion baseline with selectable denoising steps. Compare against identical seat-swapped opponents with fixed latency traces and then real measured times. The report must include win/draw/loss counts, sample size, decision latency quantiles, missed prompts and invalid-action rate. A player can improve a trained model without learning a second game interface.

**Migration.** Tag grid datasets, checkpoints, replays and submissions with the rules hash and schema version. The 17-action archive contains no off-site decisions. Preserve it as historical material and reject it in the grid trainer with a regeneration command. Regenerate synthetic games, retrain reference policies and run the workshop, private human export and held-out evaluation on the same frozen version before opening submissions.

## 5. Time, resource and verdict rules

| Game interval | Energy gain | End condition |
| --- | --- | --- |
| 0–120 s | 1× | Heart loss ends play |
| 120–180 s | 2× | Heart loss, then a tower lead at 180 s |
| 180–240 s | 2× | Sudden death on the first tower lead |
| 240–300 s | 3× | Sudden death continues, followed by a tiebreak |

Use the current 100 ms physics step and 500 ms prompt stride as the baseline pending the judging benchmark. At 1× earn one energy per 2.8 s, cap ten. Accumulate in integer units of 1/28 energy per tick at 10 Hz. Discard overflow at the cap. Use the multiplier at interval start, including the interval ending at the buzzer. No refill at overtime.

**Measured time.** Dispatch both eligible seats independently. Count monotonic time until the judge has the complete serialized answer. Arrival is prompt tick plus `max(1, ceil(elapsed_ns / tick_ns))`. The next prompt is the first stride boundary at or after arrival. A result observed at 0 ms and returned at 500 ms resolves on tick 5 before the next prompt. At 501 ms it resolves on tick 6 and the next prompt is tick 10. Slower models lose opportunities. Waiting also consumes inference time. No fabricated elapsed time, delayed prompt backlog or background computation. The credit simulator is a learning exercise only.

**One tick in order**

1. Advance the previous interval's energy, lifetimes, cooldowns, movement and projectiles. Activate due deployments. Resolve expired statuses before new attack decisions.
2. Check valid locks, acquire targets, wind up and release due attacks. Collect all hits due at this boundary against the same pre-damage snapshot. Sum damage by target, apply status changes and expiry, remove dead entities, refresh territory and wake Hearts.
3. Check final outcomes. A projectile due exactly at the buzzer counts. A later one cannot alter a terminal result. A Heart kill overrides tower count. Both Hearts destroyed on one tick draw.
4. If still live, validate both arriving orders against this new state and their original hand revisions. Resolve conflicts, spend energy, reserve, cycle, create delayed spawns or casts, and send receipts. Invalid plays cost elapsed time only. A card valid at submission may be invalid by arrival.
5. Emit the authoritative event sequence and digest. Provide fresh observations only to eligible seats. No unit spawned at this boundary gets a retroactive hit.

A surviving Spire counts as one standing outer tower. While both Hearts live, more standing Spires wins at regulation end or any overtime boundary. Equal simultaneous losses continue play. At 300 s, if still tied, compare the lowest positive HP among each side's surviving towers including the Heart. Higher wins, equality draws. Show both values. The tournament handles drawn games separately. Never invent an extra point for broadcast pacing.

**Replay test vectors.** With no spending, six energy reaches ten after 112 base ticks. Starting at zero at 119 s yields 30/28 energy by 121 s. For simultaneous examples, destroy one Spire on each side at 180 s with equal prior scores and require overtime. Let both Hearts fall at 241 s and require a draw regardless of Spires. Leave each side with one Spire at 300 s and surviving HP pairs (2100, 800) versus (900, 1500). The latter side wins by 900 to 800 even though its total is lower.

A malformed action receives a rejection code. Worker crashes, startup timeouts, sustained hangs, resource kills and host failures are separate verdicts under the published judge profile. Preserve the trace. A host failure never yields a rated win. Freeze the profile before ranking and replay the same timing trace in accelerated and wall-clock modes.

## 6. Combat and interaction rules

The [combat reference](COMBAT.md) defines the numeric roster, tower coverage, exact tie order, timing examples and side and lane reflections. Use it for boundary fixtures.

### Formation, navigation and targeting

- **Deployment.** A troop or building appears with a one-second activation ring. It occupies space, can be damaged and cannot move or attack until active. Spells have their own impact schedule. Show resource spend and slot replacement at acceptance. Never change an accepted card because the player drew another one.
- **Navigation.** Ground movement uses the shortest open path around live hard footprints and across bridge decks. Use local lane preference only to break equal paths. Replan on a blocked route, destroyed structure, new target or material target movement. Never teleport a unit to a bridge. Air travels directly over terrain and ground bodies. Units in attack range can attack across water if the target type is permitted.
- **Crowding.** Give each body a collision radius and displacement weight. Apply bounded, symmetric separation on the same movement layer. Heavy troops yield less than swarms. Towers and buildings never slide. Resolve opposing contact, ally passing, split formations, flank paths and congestion at both bridge mouths. A blocked unit must retry a valid route or engage a reachable obstacle under its normal target rules.
- **Acquisition.** Structure seekers ignore mobile threats. Other units consider legal enemies in sight, then the reachable objective with the shortest path. An in-range valid lock persists. Out-of-range pursuit can be redirected by a closer visible defender or building. A lure must be reachable, visible and targetable. Recheck on death, range loss, displacement and layer changes. Break ties by path distance, local lane and a stable spawn key independent of array reuse. Never aim at a replacement that inherited a slot.
- **Range.** Measure horizontal world distance between the attacker's center and the target's center for the current roster. Inclusive boundaries apply. Spires at (4, 7) and (16, 7) have 8.1 reach. At the home bridge lip y = 15, even the outer corner at lateral offset 1 is within reach because the distance is √65. The opposite bank at y = 17 is beyond reach. Test both sides against ground and air.
- **Tower behavior.** Spires automatically target valid threats and keep their locks. The Heart is dormant until it takes damage or either friendly Spire falls. It can acquire on the next combat tick. Destruction stops new launches, removes the hard footprint, updates the score and leaves a visual ruin without collision. Damage to a permanent tower from a spell uses 30% of base damage rounded half up. Other damage uses card stats.

### Attacks and effects

Every attack has a source, eligible layers, start tick, wind-up, release tick, recovery, range, delivery type and damage rule. These fields belong in the frozen card data. Derive animation from events. Changing camera, frame rate or playback speed must never change a hit.

| Interaction | Authoritative behavior |
| --- | --- |
| Melee | Check target identity, range and layer at release. A lost target cancels the hit. Require a fresh wind-up after reacquisition |
| Targeted ranged | Launch at a valid target, track its spawn ID and resolve on impact. A released shot survives source death. A dead target dissipates a single-target shot |
| Area projectile | Lock a world point at release and travel to it. Test occupancy at impact, even if the original target moved or died. One hit per eligible entity per blast |
| Ground spell | Pay on acceptance, telegraph the center and radius, resolve after the declared flight delay. The opening reference delay is five ticks. Empty casts still cycle. Keep multiple in-flight casts independently |
| Swarm | Spawn separate bodies and HP pools with a shared order ID. Splash can hit multiple members. Single-target attacks never spill over on death |
| Temporary defense | Lose exactly the full starting health over 30 active seconds in the absence of attacks, with integer remainder carried forward. Combat can destroy it sooner. Never spawn extra structures from a creature |
| Damage and death | Aggregate simultaneous hits before removing entities. A unit killed in the same release phase still releases. Damage cannot heal, overflow, strike an already removed spawn or trigger death twice |

**Proposed automatic effects for tactical depth.** Keep the launch roster in the table below. Add an effect only when its card declares the trigger, eligible layers, duration, radius, magnitude, stacking and immunity rules. Never add another player action. These experiments are separately switchable in unranked tests. Promote only a frozen, balance-tested set to ranked play.

| Candidate | Rule to exercise | Required counterplay and edge test |
| --- | --- | --- |
| Hailbloom frost | Short movement slow on mobile units in the impact disk. Strongest slow wins, equal strength refreshes duration | Move out before impact. A second cast cannot multiply the penalty. Towers remain unaffected |
| Roottusk charge | Build momentum after uninterrupted forward travel. Consume on the next valid melee release | A defender can redirect it. Forced displacement and a turn reset charge distance |
| Quill interruption | Interrupt a qualifying wind-up on hit, subject to a per-target immunity interval | Towers and released projectiles are immune. Two attackers cannot create a permanent lock |
| Kiln embers | A short-lived public ground zone pulses against eligible occupants at defined ticks | Walk out of the zone. No hit before creation, after expiry or twice in the same pulse |
| Puffcaps split | A death can release smaller mobile bodies under a bounded generation count | Splash can clear the follow-up. Reserve capacity before accepting the parent, prohibit recursive spawning and structure creation |
| Mossback shield | A visible, finite shield absorbs damage before HP. Excess transfers to HP | No hidden shield refresh. Simultaneous hits break it only once |

### Original roster and balance

Use `engine/roster.json` as the current numerical source. Version new fields alongside it. Define cost, count, role, HP, speed, target layers, structure preference, sight, reach, period, wind-up, projectile speed, splash, footprint, mass, deployment, lifetime and passive data. Reject incomplete definitions. The first six units below plus the two spells are the eight-card ranked pool. Other cards are available in practice.

| Card | Core role | Interaction to demonstrate |
| --- | --- | --- |
| Lumen | Airborne structure seeker | Bypasses ground congestion. Can be pulled by a building or answered with anti-air |
| Pebbles | Low-cost ground trio | Surround one slow attacker. Vulnerable to splash |
| Marble | Cheap ranged cover | Answer air behind a front line. Vulnerable when exposed |
| Thorn | Ground duelist | Intercept a single ground threat. Cannot hit flying units |
| Pollen | Flying ranged support | Shoot across water, then follow a push. Vulnerable to concentrated air defense |
| Roottusk | Heavy ground splash | Clear groups at contact. Cannot attack air |
| Sunburst | Concentrated area damage | Punish a clustered push. Compare reduced tower damage with a full troop hit |
| Hailbloom | Cheap wide area damage | Finish wounded groups or set up one-shot Spire kills over a wider area |
| Mossback | Heavy structure seeker | Draw defenders and protect supporting attackers |
| Hoppers | Fast ground siege formation | Split pressure and exploit a defender committed to the other lane |
| Puffcaps | Multi-body ground splash | Contest a crowded crossing |
| Wisp | Airborne pair | Divide ranged fire and cross away from a bridge |
| Quill | Long-range defender | Cover another unit from behind a Spire |
| Kiln | Ranged area support | Punish a packed formation without hitting friendly bodies |
| Bramble | Temporary single-target defense | Pull a siege push inward without blocking a bridge |
| Cairn | Temporary splash defense | Hold a lane against groups, then decay |

Run paired seeds with seats swapped. Report wins, draws, tower damage, energy wasted at cap, chosen cells, wasted casts, rejected plays, stalls and time to first successful push for each format and latency tier. Test saving energy against immediate spending, short cycles against heavy pushes, splitting lanes against stacking, defense against flying pushes and building pulls against direct siege. Measure before changing numbers. Freeze the ranked roster and parameters for the entire event.

## 7. Human, agent and spectator experience

| Phase | Player | Spectator and operator |
| --- | --- | --- |
| Setup | Pick a practice opponent, including one's own agent, and a format. See decks, average cost, matchup advice, connection and readiness | Show player names, entry versions, deck lists, series score and pregame slate. No future outcomes |
| Select | Hover, focus or tap the four cards below energy or the next-card preview. Show cost, role, count, health, movement, attack period, target layers, range, splash, lifetime and passives. Only the four hand slots are playable | Show released hands and energy for both sides according to the broadcast policy. No private code or command channel |
| Aim | Drag or tap a cell. Show exact cell, footprint, formation, spell radius, territory and blocked reason. Preview attack range on the ground. Keys 1–4, arrows, Enter and Escape work. Use a magnified touch reticle for dense cells | Keep projectiles, unit silhouettes, health, tower locks and impact areas readable without revealing unreleased commands |
| Submit | Release to confirm, show pending until authoritative receipt. Include insufficient energy, changed hand, occupied site, no capacity, invalid territory, stale prompt and match ended. Display the next eligible prompt and actual delay | Show inference latency and skipped prompts. Clock, score and energy rate follow the server tick |
| Finish | Show the decisive event or HP comparison. Offer private data, replay, rematch and change opponent. Preserve selected decks and reshuffle | Show the official verdict once, then the released replay, rating change or next live bracket game |

**Presentation.** Use original garden models, readable team silhouettes, ground shadows, airborne height cues and separate activation, walk, turn, wind-up, release, recovery, hurt, death and ruin states. Animate shots, spell trails, splash footprints and destruction from their tick timestamps. Keep tower HP and energy legible on a projector. Show overtime, remaining time and multiplier changes in text. Give audio independent mute and volume controls. Pair sounds with visible cues. Support reduced motion, color-independent team markers and a sprite renderer using the same hit locations. Camera movement is spectator-only during aiming. Seek and pause freeze effects and sound. Recover graphics loss without dropping a decision.

**Replay and broadcast.** Record rules and build hashes, seed commitments, event IDs, not-yet-public actions, receipts, durations, public snapshots, checkpoints and final digest in a private trace. Spectator feeds receive only released data. The accelerated ladder simulates once, publishes on the event clock and reveals the result, Elo and full replay together. Bracket play uses real-time workers. An active player cannot receive its own spectator feed. Reconnect from the latest authorized snapshot and ordered events without fast-forwarding past release. Rerunning a replay must never call a model or apply a rating twice.

## 8. Implementation and release checklist

Complete in order. Grid input and legal masks are the first delivery. Other work can proceed against the same versioned fixtures. Every item remains open until the running system passes its checks.

| Step | Work and ownership | Evidence required |
| --- | --- | --- |
| [ ] 1 · Freeze schema | Engine and SDK · `engine/model.py`, `engine/systems.py`, `orchestrator/timed_match.py` | For every slot and all 640 tiles, compare engine masks, host validation and coordinate round trips on both seats. Fixture counts match §3. No four-site snap or spell reflection |
| [ ] 2 · Replace training choices | ML · `training/policy.py`, `env.py`, `rollout.py`, `diffusion.py`, `torch_clone.py` and the notebook | Round-trip all 2,561 IDs. Mask sampling never emits an invalid cell. Train, export, reload and evaluate a grid policy. Record CPU time and memory per batch |
| [ ] 3 · Connect practice | Client and server · `league/practice.py`, `web/static/practice.js`, Python examples | Tap, drag and keyboard hit the same cell at different sizes. Compare human NPZ, Python and RL observations for a fixed trace. A dropped connection creates no phantom play |
| [ ] 4 · Resolve combat | Engine · routing, occupancy, attacks and impacts | Test crossing, split lanes, air, locks, building pulls, group edges, shot travel, simultaneous damage, expiry, territory and all enabled passives. Compare scalar and batched digests |
| [ ] 5 · Prove timing and outcomes | Judge · `engine/timed.py`, measured workers, live and accelerated clocks | Exercise 0, 80, 500, 501 and 1,240 ms responses. Test same-tick actions, invalid late orders, both Hearts falling, overtime on equal losses, final-tick impact and equal HP draw. Inject identical times into both runners |
| [ ] 6 · Verify the show | Rendering and broadcast · original assets, viewer, replay and admin | Seek across a tower loss and the 120, 180, 240 and 300 s boundaries. Compare 2D, 3D and server state under congestion. Measure frame time, dropped inputs and memory on phones, laptops and projector hardware. Confirm no result leak |
| [ ] 7 · Publish the frozen kit | Event and ML leads · reference players, replay fixtures, synthetic demonstrations, docs and submissions | Fresh install through training, submission, private challenge, scheduled ladder game, delayed reveal and live bracket. Pin hashes and prevent incompatible entrants. Confirm a second playback produces zero extra rating changes |

**Review before freeze.** The 20×32 zero-based indexing, two-by-two permanent footprints, forward rows, building clearance, group contraction and attack delivery rules are proposed AAA design decisions. The judging clock, worker limits and performance budgets require a hardware rehearsal. Numeric passive tuning needs balance data. Keep experimental effects out of the official rules until signed off. Changing any of these after dataset generation requires a new rules hash and a fresh compatibility check.
