// Stable simulation identifiers remain in replays, policies and datasets.
export const roles = {
  Mossback: ['Giant', 'Soaks up damage and walks straight to buildings.'],
  Pebbles: ['Guards', 'Three cheap defenders surround a lone ground attacker.'],
  Pollen: ['Sky Mage', 'Flies over water and fires at ground and flying units.'],
  Kiln: ['Fire Mage', 'Scorches groups of ground and flying enemies from a distance.'],
  Thorn: ['Barbarian', 'A close-range brawler who intercepts one ground enemy at a time.'],
  Lumen: ['Drake', 'Flies straight at buildings, ignoring enemy troops.'],
  Puffcaps: ['Bombers', 'Three ground fighters deal splash damage at close range.'],
  Marble: ['Archer', 'Cheap ranged support against air and ground. Protect her front.'],
  Bramble: ['Turret', 'Draws attackers and fires at one air or ground target.'],
  Cairn: ['Mortar', 'A stationary defense that hits groups from a distance.'],
  Roottusk: ['Berserker', 'A heavy frontliner whose sweeping hits clear groups on the ground.'],
  Hoppers: ['Raiders', 'Three fast raiders rush buildings and ignore enemy troops.'],
  Wisp: ['Fairies', 'Two flying scouts attack both air and ground targets.'],
  Quill: ['Ranger', 'Long-range, high-damage shots. Keep her behind a defender.'],
  Sunburst: ['Meteor', 'A heavy area strike. Towers take reduced damage.'],
  Hailbloom: ['Hailstorm', 'A wide, low-cost area strike that clears fragile groups.'],
};
export const title = name => roles[name]?.[0] ?? name;
export const explain = text => text.replace(/[A-Za-z]+/g, title);

// Stable team portraits identify each built-in agent in the lobby and during a duel.
export const rivals = {
  clone: { label: 'Imitation', portrait: 'Marble' },
  ppo: { label: 'PPO', portrait: 'Thorn' },
  diffusion: { label: 'Diffusion', portrait: 'Pollen' },
  refined: { label: 'Diffusion + RL', portrait: 'Roottusk' },
  evolution: { label: 'Evolution', portrait: 'Lumen' },
  adaptive: { label: 'Adaptive', portrait: 'Pebbles' },
  bridge: { label: 'Bridge', portrait: 'Hoppers' },
  random: { label: 'Random', portrait: 'Wisp' },
};
