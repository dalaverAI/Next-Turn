---
name: Specialists and disagreements
description: Who each source is, how far to trust it, where specialists disagree, what could not be reached
---
# Specialists, trust and disagreements

Checked 2026-12-22. Trust tiers are my judgement from what each page itself shows, not a ranking of skiing ability.
- **A**: published by an instructor association or a school that certifies or employs instructors.
- **B**: a named elite athlete or coach, or one quoted by an association.
- **C**: article with no named author or no stated credentials. Useful, but check against A or B.
- **D**: forum posters. Credentials are self-declared badges (not verified). Used only for the disagreement map, never as a rule.

## Source profiles
| Source | Who | Tier | Used for |
|---|---|---|---|
| PSIA-AASI (Alpine Certification Standards Sept 2026; Alpine Technical Manual referenced; Rocky Mountain, Western and Northwest division documents) | US instructor association that certifies instructors | A | skill model, turn types (wedge, wedge christie, basic and dynamic parallel), "indicators of integration", exercises. Note: the national standards PDF defers all per-level detail to the Technical Manual and Performance Guides, which are not public, so level details come from division study guides |
| British Alpine Ski & Snowboard School, Val d'Isere (pole plant article, Jan 2026) | A school teaching since 1991, instructors registered with the French state; no named author; BASI not mentioned | A (school), not a certifying body | pole plant timing and positions |
| Dave Ryding via Fall-Line | British World Cup slalom racer, first British Alpine World Cup win | B | carving: patience, inside ski, angulation from outside-ski grip |
| Fogg, quoted in a PSIA magazine piece on Ted Ligety (Jan 2026) | Coach quoted by PSIA's 32 Degrees. Credentials not on the page | B (limited) | inclination vs speed, inside leg, boot cant |
| Ron LeMaster (Oslo 2012 coaches seminar slides on skiforbundet.no) | Slides on Norwegian ski federation site; no credentials on the page | B/C | edge angle and pressure physics, used only lightly |
| Carv blog | App company; authors not named | C | mistakes and drills (many named drills lack steps) |
| REI, Slope Magazine, Snowtrex, Functional Skiing, Alpine Institute, Advnture | Retail or media or school blogs; most without named authors | C | beginner mistakes, powder |
| Alpine Race Method for Adults (Medium) | No named author or credentials on the pages read; features Shiffrin, Kristoffersen, Deb Armstrong videos | C | inside leg shortening, pole touch at turn end |
| SkiTalk / EpicSki, DCSki forums | Posters with self-declared "Instructor" badges (a few state PSIA levels, e.g. "Level II Adaptive/Master Teacher") | D | disagreement map only |

## What I could not reach
- **Instagram**: blocked by the site for automated reading (robots). Nothing read.
- **X (Twitter)**: same, blocked.
- **Reddit**: blocked in this environment.
- **YouTube**: channel pages return only a name and ID, no videos or transcripts. So instructor video channels (e.g. Ski Better, Ski Magic, Ski Tips) are not covered.
- **PSIA Alpine Technical Manual and Performance Guides**, CSIA, BASI, ISIA manuals: paywalled or not public, so not read.
- To cover these: you can paste links, transcripts or screenshots of posts from specialists you trust into this project, or name the people to include. Posts I cannot open cannot be quoted.

## Where specialists agree (safe to use for judging)
1. Stable upper body, leg rotation separate from it (PSIA fundamentals; Ryding: do not start turns with the body).
2. Both skis stay in contact with the snow, matching lower-leg forward angles (PSIA indicators of integration).
3. Shins to the boot front, neutral stance, no backseat (REI, Ryding, Carv, Slope).
4. Edge angle comes from inclination plus angulation; leaning in without enough speed or grip makes the inside ski diverge (Fogg, Carv, Ryding).
5. Weight builds on the outside ski through the turn and the inside ski stays light but touching (Ryding, Carv, PSIA, Alpine Race Method).
6. Pole touch is light, a wrist action, the arm stays forward; poles are timing, not balance or steering (BASS, REI, Advnture, Carv).
7. Powder: stay forward and centred, feet closer, keep rhythm and speed (Carv, Alpine Institute, REI).

## Where specialists disagree (the app must not treat these as hard rules)
1. **Teach the wedge christie?** PSIA lists it as a milestone and exam turn. Several forum instructors say they never teach it to guests, only go wedge turn to open parallel (Josh Matta, Erik Timmerman, PTskier); others defend the wedge as training wheels (bud heishman, JESinstr); one wants direct-to-parallel (Living Proof, a non-PSIA self-described outsider). Effect: do not mark a wedge as a "mistake" for a beginner. Do mark a wedge that never closes for someone at L3 or above.
2. **Stem christie vs wedge christie.** Some forum instructors say these are different (stem = step or slide of the outside ski; wedge christie = steer inside ski to match). Others use them as the same word. PSIA's table describes the wedge christie. The user's "half snowplough, half parallel" fits both; the app should say "plough-parallel".
3. **Pole touch timing.** PSIA: pole touch matches the edge change. BASS: touch at the start of long turns, at the end of short turns; the "closed door" plant far forward is discouraged. Alpine Race Method: touch at the end of the turn as the outside ski releases. REI blocking plant: at the edge set on steeps. These are different turns and styles, not necessarily contradictions. Effect: log touch time relative to edge change and apex per turn size; do not hard-code one "correct" time yet. No source says a touch in the middle of the turn is a goal.
4. **Where edge angle comes from.** Ryding says more angle comes from balance and grip on the outside ski, not from dropping the hip toward the snow. Alpine Race Method says shorten the inside leg for more angle. Fogg says too big a long-leg/short-leg difference with too little speed makes you fall. Effect: do not score "hip close to the snow" as good by itself.
5. **Powder weight split.** Carv says weight roughly even (about 52% outside on gentle powder). REI says do not press the outside ski. Not contradictions, but no one gives a video-measurable rule.
6. **Upper-body counter in carving.** PSIA dynamic parallel: upper body points toward the apex of the next turn. US Ski and Snowboard angulation drill: "squarer stance", avoid too much counter. Effect: treat shoulder direction as a range, not a single target.

## Changes this check made to the guide
- Added this file and trust tiers.
- `04-poles.md`: timing marked as disputed with the three positions from BASS ("closed", "open", "garage door").
- Mistake IDs and exercises unchanged.
- Everything from tier C stays in the guide but is tagged by source in `sources.md`; PSIA and elite-athlete points should win when they conflict.

## How to use this later
When the app gives a tip, it should know the source tier. Tips resting on tier A or B points can be stated plainly; tier C points should say "usually" or be confirmed by an instructor first.
