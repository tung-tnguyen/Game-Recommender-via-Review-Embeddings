# Labeling Guidelines

## Review Usefulness

### Purpose

Label whether a review provides concrete information that can help represent
what a game is like to play. This is a judgment about suitability for
game-to-game similarity, rather than review helpfulness, sentiment or writing
quality.

- `useful`: The text contains an interpretable detail that could help
  distinguish the game's experience from another game's.
- `not_useful`: Relevant detail is absent, too vague, overwhelmed by unrelated
  text, or obscured by repetitive formatting.

Read the whole review and judge what it explicitly communicates. Short,
negative, informal or humorous reviews can be useful when they describe an
actual mechanic or experience. A long review, a keyword or a positive rating
alone is not enough. Record uncertain cases in `notes`; do not infer missing
details from prior knowledge.

### Useful Evidence

- **Actions and mechanics:** Explain what players do or how systems work, such
  as placing portals to solve puzzles, building a base, taming creatures or
  managing resources.
- **Difficulty and progression:** Describe what makes a game challenging or
  repetitive, such as unexplained spells, faster AI building or a specific
  grind. Unexplained words such as "hard" or "grindy" are weak signals.
- **Player interaction:** Describe an actual co-op role, raid, voting rule or
  other social mechanic. Making friends or mentioning a toxic community alone
  says little about gameplay.
- **Story and setting:** Describe a distinctive narrative structure, setting or
  meaningful choice. Generic praise for the story, characters or atmosphere is
  insufficient on its own.
- **Comparisons:** A recognizable comparison can help when it conveys an aspect
  of the experience. Flag unclear comparisons as borderline; avoid assuming a
  model understands game names, abbreviations or unstated features.

A specific complaint can be useful: a strategy game's AI receiving extra gold
and building faster describes a mechanic. Game-specific terms should have
enough context to make their meaning intelligible.

### Usually Exclude

- Generic praise, dislike, nostalgia, unexplained recommendations or friendship.
- Reviews dominated by hardware, crashes, performance, connection problems,
  availability, price, developer conduct or publisher decisions. Keep these in
  raw data for other analyses.
- Jokes, memes or roleplay that do not reliably describe play. Humor with a
  concrete gameplay detail can still qualify.
- Raw checkbox templates: unchecked options can overwhelm the selected answers.
- Non-English or mixed-language reviews in the current English-oriented
  pipeline. Flag the language issue in `notes`; use `not_useful` when the
  existing binary schema requires a decision.

Mixed reviews may still qualify if relevant details are clear and substantial
enough to survive the unrelated text. Do not treat Steam helpfulness votes or
automatic A/B/C tiers as ground-truth labels.

### Failure Reasons

For `not_useful`, use the closest existing `failure_reason`:

| Reason | Use when |
| --- | --- |
| `joke` | A joke, meme, roleplay or engagement bait dominates. |
| `template` | Repeated checkbox or rating-template text dominates. |
| `off_topic` | The review mainly discusses an unrelated subject. |
| `generic` | Praise, dislike or a recommendation lacks concrete detail. |
| `too_vague` | A relevant aspect or comparison is mentioned without enough explanation. |
| `meta_only` | Technical, availability, pricing, publisher or service issues dominate. |

Leave the reason blank for `useful` reviews. Explain uncertain cases in
`notes` instead of forcing a misleading category.

### Examples

| Review summary | Label | Reason |
| --- | --- | --- |
| New players are defeated quickly; the tutorial does not explain spells or items. | `useful` | Concrete difficulty and onboarding details. |
| Players raid bases, while PvE with friends involves taming and mods. | `useful` | Describes player interaction and activities. |
| A game recalls Halo 2 on legendary with a co-op partner. | `useful`, borderline | Suggests a recognizable experience; actual couch co-op support is unconfirmed. |
| A battle royale includes snowboarding down slopes with friends. | `useful` | Identifies a game format and distinctive activity. |
| A player made friends and has played for years. | `not_useful` | No social mechanic or gameplay is described. |
| The story and characters are great, followed by GPU specifications. | `not_useful` | Generic praise and hardware details dominate. |
| A game crashes at the end of matches. | `not_useful` | Reliability is described, with little gameplay detail. |
| A humorous recap mentions a shark and a floating object. | `not_useful`, borderline | Mechanics remain unclear despite some setting hints. |

### Labeling Hygiene

Apply the same standards across sentiments, games and automatic tiers. Keep
label provenance and review status accurate, retain raw data, and record
borderline judgments. The tier-stratified audit is not representative of the
full review population. Reserve a separate, independently reviewed evaluation
set before making final classifier claims.

## Game-Pair Gameplay Similarity

This section concerns similarity between two games, not whether an individual
review is useful. Label gameplay independently from story and theme. The goal
is to compare the games' central gameplay loops:
what players repeatedly do, how those activities fit together, and how the
resulting experience progresses. Consider what is typical of each game, not
every optional activity or unusual way to play.

Describe each loop before assigning a score. For example, Terraria's loop
combines gathering, crafting, building, exploring, fighting and progression.
Bosses are important, but sharing boss battles alone does not establish that
another game shares the overall loop.

### Score

- `2`: Strong similarity in the central loop. The games share several important
  activities and connect them in broadly similar ways, even if their controls,
  perspective or individual systems differ.
- `1`: Meaningful overlap in central activities or progression, but important
  differences in what players do repeatedly or how the loop fits together.
- `0`: The central loops are mostly different, even if the games share a
  mechanic, setting, objective, competitive format or progression ingredient.
- `?`: Not familiar enough with one or both games to make a judgment.
- `N/A`: Gameplay similarity is not meaningfully applicable. Use sparingly;
  unfamiliarity or different gameplay is not a reason to use `N/A`.

Give more weight to activities central to both games than to a shared feature
that plays a minor or different role in one. Similar settings, first-person
perspective, short competitive matches, resource collection, or fighting bosses
are not sufficient on their own for a `1` or `2`. Avoid reducing a game to a
single activity: its core loop can have several equally important components.
Where an experience depends on different modes or play styles, judge the
typical mode and note the ambiguity rather than pretending there is one
objectively correct answer. Borderline scores are acceptable.

Keep the original `0`, `1`, and `2` labels even though the current triplet
training setup combines `1` and `2` as positives and uses `0` as a negative.
The graded labels remain useful for evaluating ranking quality. An uncertain
or unavailable judgment is not a negative training example.

### Discussion Examples

These are working judgments, not automatic rules:

| Anchor | Candidate | Score | Reason |
| --- | --- | --- | --- |
| Terraria | Valheim | `2` | Gathering, crafting, building, exploration, bosses and progression form similar broad loops despite different controls and perspectives. |
| Terraria | Cuphead | `0` | Boss combat overlaps, but Cuphead lacks Terraria's broader gathering, crafting, building and exploration loop. |
| Terraria | Warframe | `0` | Gear crafting and progression overlap, but Warframe centers on action missions rather than Terraria's world-based loop. |
| Left 4 Dead 2 | Warhammer 40,000: Darktide | `2` | Teams progress through missions fighting hordes and special enemies, despite differences in combat and progression. |
| Left 4 Dead 2 | 7 Days to Die | `0` | Zombie combat overlaps, but the latter centers on crafting, base-building and long-term survival. |
| Rocket League | FIFA 23 | `1` | Team soccer objectives overlap, but vehicle controls and moment-to-moment mechanics differ substantially. |
| Rocket League | Brawlhalla | `0` | Short competitive matches overlap in format, but the core actions are car soccer versus platform fighting. |
| Red Dead Redemption 2 | GTA V | `2` | Both center on mission-driven open-world play with travel, third-person combat and optional activities. |

## Game-Pair Story and Theme Similarity

Compare the overall narrative experience: what the story is about, the themes
it explores, the roles of characters and relationships, and how the story is
told. Consider its defining qualities together, not an isolated shared plot
device or a generic theme such as survival, conflict, or loyalty. A shared
gameplay mechanic does not by itself establish a shared narrative theme.

Setting alone, such as fantasy, the historical period, or where a game takes
place, is a separate tag-based signal. Do not raise a story score solely because
games share a setting. Games in different settings can have similar stories.
Exploration here matters only when it is part of how the narrative is revealed.
When exploration is part of what players repeatedly do, consider it in the
gameplay score. The current labeling scheme does not use a separate exploration
score; broad setting is represented by tags.

### Score

- `2`: Strong similarity in the overall narrative experience, supported by
  several significant features such as themes, character relationships,
  narrative structure, choices, and storytelling style. Stories need not be
  identical or share a setting.
- `1`: Meaningful narrative overlap, but important differences in the overall
  story, themes, characters, or presentation. A specific major shared theme can
  support this score even when the rest differs; a generic premise alone does
  not.
- `0`: Both games have narratives that can be compared, but their overall
  stories and themes are mostly different. Do not use `N/A` just because the
  stories are different.
- `?`: Not familiar enough with either narrative to judge, or the evidence is
  too unclear to make a reasonable comparison.
- `N/A`: At least one game lacks enough of a meaningful narrative for this
  comparison. Missing knowledge is not `N/A`; use `?` instead.

Do not assume multiplayer means `N/A`: multiplayer games with a substantial
story can be compared normally. Conversely, a multiplayer game without a
meaningful narrative receives `N/A` for story comparisons, even when the other
game has a substantial story. Counter-Strike 2 and Rocket League are examples
of anchors treated as lacking a structured narrative in this pilot.

Treat story `N/A` as a missing story judgment, not a zero. It applies only to
the story aspect: retain the pair's gameplay label and use it for gameplay
training or evaluation when available. A game with a substantial story remains
eligible for a story score even if it is multiplayer or its story is delivered
indirectly. Verify uncertain cases rather than assigning `N/A` by genre.

The boundary between an emergent player-created story and an absent narrative
remains open. Stardew Valley versus The Sims 4 was tentatively scored `1` for
relationships, while Terraria and Project Zomboid were treated as `N/A` when
there is insufficient structured narrative to compare. Flag similar cases for
discussion instead of forcing a definitive rule.

### Discussion Examples

These are working judgments, not automatic rules:

| Anchor | Candidate | Score | Reason |
| --- | --- | --- | --- |
| Portal 2 | Portal | `2` | Escaping Aperture, AI characters, dark humor and environmental storytelling overlap. |
| Portal 2 | Mirror's Edge | `0` | Opposing an authority alone does not capture Portal 2's combined mystery, comedy and narrative experience. |
| Portal 2 | Grounded | `0` | A science-experiment premise alone is too thin; the overall narrative experience differs. |
| Portal 2 | INSIDE | `1`, borderline | Mystery and environmental discovery overlap, but tone, humor and character dialogue differ substantially; `0` is also defensible. |
| Elden Ring | Dark Souls III | `2` | Indirect lore and themes of decline, cycles and a fading order are central to both. |
| Elden Ring | Monster Hunter: World | `0` | Fighting powerful creatures is gameplay overlap, not a sufficient story or theme match. |
| Elden Ring | Dragon's Dogma: Dark Arisen | `1`, borderline | A recurring cycle tied to the world's order is a substantial shared idea, though story and presentation differ. |
| Baldur's Gate 3 | Divinity: Original Sin 2 | `2` | Both emphasize a party of developed companions, personal quests, choices and a larger struggle over power. |
| Baldur's Gate 3 | Warhammer 40,000: Rogue Trader | `2` | Party relationships, personal quests and branching decisions about power and factions overlap despite different settings. |
| Baldur's Gate 3 | Age of Empires II | `0` | Its historical campaigns have narratives, but they differ from BG3's character-driven, branching story. |
| Terraria | The Forest | `N/A` | Terraria has lore, but under the current pilot standard it lacks a sufficiently structured story for this comparison. |
