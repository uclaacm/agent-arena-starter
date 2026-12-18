# Decks and deployment

These controls apply to grid events. See the [combat reference](COMBAT.md) for stats, tower ranges and timings.

**Ladder and finals.** Both players use Flash Current. Each independently shuffles the same eight cards, draws four and sees the next card. Playing a card replaces it in the same slot. Four more successful plays bring that card back. The league has no draft phase, deck upload or human intervention.

**Practice.** Open /practice. Adaptive and Bridge are available directly from the opponent menu. The Ranked rules option uses the competition deck and stays unranked. Matchups lets each seat take any of eight presets, including the two disjoint factions Grove and Vale. In Draft, choose one of each of eight pairs. Your opponent takes the other card in each pair. Undo or reset before starting. Rematch keeps the decks and shuffles again. The [deck catalog](../engine/decks.py) defines every preset and pair.

## Match the screen to your code

Select **Deck** in the lobby. Choose a portrait to see its targets, cost and attack stats. In 3D, drag the model or press **Rotate** to see its equipment and team colors. **Show in battle** appears when the blue player used that card in the selected recording. Choose **Other units** for practice cards outside the ranked deck.

The [display names and descriptions](../web/static/roles.js) are keyed by [engine ID](../engine/roster.json). For example, the Archer appears as `Marble` in policies, observations and replays. Use those IDs when programming an agent. The [combat reference](COMBAT.md) also uses these IDs.

## Read the field

- Hover over or focus a card below the energy bar for stats. On a phone, tap a card. Drag a playable card onto the field or select it and tap a deployment site. The smaller Next card is a preview.
- The field spans 20 by 32 tiles. The Spires and bridges share the same lane centers, 12 tiles apart. A Spire can fire on enemies at its own end of the bridge. Ground troops cross on the bridges. Drakes, Fairies and Sky Mages can fly over water. Siege troops target structures. Anti-air defenders can also hit flying enemies.
- Turrets and Mortars are stationary defenses available outside the ranked deck. Choose a clear cell at least three tiles back from the river and three tiles from either live friendly Spire. Buildings lose health over 30 seconds after deployment. Creatures cannot summon buildings.
- Spells strike any chosen cell, including bridges and your own side. Permanent towers take 30% of spell damage rounded to the nearest whole point. Troops and temporary buildings take full damage.

Toggle **Tower range** to see which tiles active towers cover. The Heart joins in when it wakes up. A pending order appears over the selected cell until the next decision. **Sound** enables short cues for plays, spells and tower hits. It starts off.

After the match, use **Previous play** or **Next play** to jump between your deployments. Drag the timeline to study a defense or replay a push at half speed. Playback reads only this match’s frames in the browser and leaves your data and Elo untouched. Download the replay and training data before leaving or starting a new match.

## Human practice and reinforcement learning

Tap or drag onto a highlighted tile. You can also use 1–4, the arrow keys and Enter. Escape cancels a selection. Slots have separate masks. Your home rows are 0–14. After an enemy Spire falls, mobile troops can deploy on rows 17–19 in that lane. Troops move and attack automatically.

Human play, `GridDuel` and grid Python agents share 2,561 choices. Wait is 0. Each of four slots has 640 cells including direct spell targets. The [grid trainer](GRID-TRAINING.md) accepts your downloads and matching synthetic games. The compact JSON policy below selects a subset of these cells. Older instant-profile servers use four sites and reflected spells.

## Train and compare

The default deck for play, evaluation, synthetic data, PPO and refinement is the ranked deck. Pass `--deck` to give both seats a different preset. For asymmetric matches in Python, pass `selection={"mode": "preset", "blue": "grove", "red": "vale"}` to `training.play_match` or `engine.load_params`.

```sh
python -m training data --combat grid --games 12 --seed 27 --out current.npz
python -m training clone current.npz --out team.json
python -m training eval team.json --combat grid --against house --deck air --games 12
```

The two timed Python examples save four energy for defense when pushing. Bridge prefers the left lane. Adaptive looks for uncovered ground and flying attackers near the river, spends its reserve to defend and aims its pushes at the weaker surviving Spire. The examples use public stats from the observation. The included synthetic demo and pretrained weights predate the eight-card rules. The workshop generates current games by default.

## Visual references

For comparison, Ocellus published [arena and tower artwork](https://ocellusart.artstation.com/projects/kNrgDy?album_id=2880956) and [Boot Camp arena renders](https://ocellusart.artstation.com/projects/n09ooe?album_id=2880956). The official 2025 competition recordings include [opening day](https://www.youtube.com/watch?v=kQ6JXJwzcGQ) and [the finals](https://www.youtube.com/watch?v=jdkC_ehZrU8). The game uses original garden art and units.
