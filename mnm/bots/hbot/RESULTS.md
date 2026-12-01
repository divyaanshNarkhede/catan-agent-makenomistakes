# hbot experiments

hbot = F's value function (catanatron base_fn, exact re-implementation) inside our fast 1-ply search
(chance outcomes enumerated, knight scored with its best robber move, Road Building with its two
roads, roll first unless the robber blocks us), plus fixes that are each a parameter.

All runs: `python -m mnm.tools.arena --a mnm/bots/hbot/agent.py --b examples/f_agent.py`, seeds
990000+ (paired: every variant plays the same boards and dice), kit's public dice key, CPU clock on,
2 workers, on the team machine (AMD EPYC 9R14, the scoring CPU). Win rate +- 95% CI.

| # | variant | params | games | win rate vs F | CPU/game | notes |
|---|---|---|---|---|---|---|
| 0 | baseline (F's value in our search) | `{}` | 400 | 0.533 +-0.049 | 64 ms | same as F within noise, as it should be. Discards 7.9/game, devbuy 0.89, army 4% |
| 1 | (a) spend rule: never end turn holding >7 if a dev card / road can be bought | `{"spend_above": 7}` | 400 | 0.573 +-0.049 | 66 ms | +4.0. Discards 7.9 -> 5.3, devbuy 2.9, army 23%, cities 2.1 -> 1.8 |
| 2 | (a') discard-risk penalty in the value: 30 per expected discarded card | `{"disc_w": 30}` | 400 | 0.570 +-0.049 | 67 ms | +3.8. Discards -> 4.3, devbuy 2.5, army 20% |
| 3 | (b) dev cards and knights worth 40 more each | `{"dev_w": 40, "knight_w": 40}` | 400 | 0.533 +-0.049 | 81 ms | +0. Army 57%, devbuy 5.4, but cities 2.1 -> 1.05: dev cards eat the city's wheat and ore |
| 4 | (c) hidden VP cards count as points (3e14) + win bonus 1e16 | `{"vpcard_w": 3e14, "win_w": 1e16}` | 400 | 0.588 +-0.048 | 69 ms | +5.5. Devbuy 6.3, army 67%, VP from cards 1.5 in wins; cities 0.9. Buying a card is worth 0.2 VP in expectation, so it outranks everything but a build |
| 5 | (c) production on a 2:1-port resource counts 1.5x | `{"port_w": 0.5}` | 400 | 0.528 +-0.049 | 67 ms | -0.5: no gain. Ports change few placements and F's openings already score them low |
| 6 | 4 + spend rule | `{"vpcard_w": 3e14, "win_w": 1e16, "spend_above": 7}` | 400 | 0.588 +-0.048 | 69 ms | identical to 4: with cards worth a full point the bot always spends anyway |
| 7 | VP card worth 150 (the scale of F's hand synergy, 1e2) + win bonus | `{"vpcard_w": 150, "win_w": 1e16}` | 400 | 0.613 +-0.048 | 67 ms | +8.0. A card now competes with keeping resources for a build (synergy) instead of outranking it: devbuy 5.5, cities 1.1, army 59% |
| 8 | 4 + city-progress term 1.4e14 | `{"vpcard_w": 3e14, "win_w": 1e16, "city_w": 1.4e14}` | 400 | 0.505 +-0.049 | 70 ms | -2.8 vs baseline. Hoards wheat/ore, trades for them, stops expanding: settlements 4.4 -> 2.8, roads 9.7 -> 7.4, longest road 55% -> 38% |
| 9 | 4 + city-progress term 2e14 | `{"vpcard_w": 3e14, "win_w": 1e16, "city_w": 2e14}` | 400 | 0.505 +-0.049 | 72 ms | same failure as 8 |
| 10 | 4 + discard penalty 30 | `{"vpcard_w": 3e14, "win_w": 1e16, "disc_w": 30}` | 400 | 0.573 +-0.048 | 70 ms | -1.5 vs 4 |
| 11 | 7 + spend rule | `{"vpcard_w": 150, "win_w": 1e16, "spend_above": 7}` | 400 | 0.615 +-0.048 | 67 ms | = 7 |
| 12 | VP card worth 100 | `{"vpcard_w": 100, "win_w": 1e16}` | 400 | 0.618 +-0.048 | 68 ms | = 7 within noise; cities 1.46, army 39%, devbuy 4.1 |
| 13 | VP card worth 250 | `{"vpcard_w": 250, "win_w": 1e16}` | 400 | 0.585 +-0.048 | 70 ms | past ~200 the bot buys whenever it can (= 4) |
| 14 | VP card worth 400 | `{"vpcard_w": 400, "win_w": 1e16}` | 400 | 0.590 +-0.048 | 69 ms | = 4 |
| 15 | 7 + discard penalty 30 | `{"vpcard_w": 150, "win_w": 1e16, "disc_w": 30}` | 400 | 0.583 +-0.048 | 68 ms | -3 vs 7: the penalty makes it dump cards on trades |
| 16 | VP card worth 120 + win bonus (new base) | `{"vpcard_w": 120, "win_w": 1e16}` | 400 | 0.625 +-0.047 | 67 ms | +9.2 vs baseline. In our losses F holds longest road 84% of the time (1.67 of its VP) |
| 17 | 16 + longest-road race 1e5 per segment of lead (clamped +-2, once a road is >= 4) | `{"vpcard_w": 120, "win_w": 1e16, "lr_w": 1e5}` | 400 | 0.670 +-0.046 | 68 ms | +4.5 vs 16. Longest road 56% -> 72%, our road length 5.4 -> 6.3 |
| 18 | 16 + race 1e7 | `{..., "lr_w": 1e7}` | 400 | 0.673 +-0.046 | 68 ms | same as 17: any weight above reach (1e4) gives the same choices |
| 19 | 16 + race 1e9 | `{..., "lr_w": 1e9}` | 400 | 0.673 +-0.046 | 68 ms | same |
| 20 | 18 with the race counted from length 3 | `{..., "lr_w": 1e7, "lr_min": 3}` | 400 | 0.670 +-0.046 | 68 ms | = 18 |
| 21 | 18 with the race counted from length 5 | `{..., "lr_w": 1e7, "lr_min": 5}` | 400 | 0.650 +-0.047 | 67 ms | -2.3: switching on at 5 is too late, the opponent is already there |
| 22 | race at 3e3 (between buildable nodes 1e3 and reach 1e4) | `{"vpcard_w": 120, "win_w": 1e16, "lr_w": 3e3}` | 400 | 0.673 +-0.046 | 68 ms | = 18 |
| 23 | 18 + spend rule | `{"vpcard_w": 120, "win_w": 1e16, "lr_w": 1e7, "spend_above": 7}` | 400 | 0.680 +-0.046 | 69 ms | +0.8, within noise; kept (it never hurt) |
| 24 | 18 + 2:1 ports 0.5 | `{..., "lr_w": 1e7, "port_w": 0.5}` | 400 | 0.673 +-0.046 | 71 ms | = 18: ports still do nothing |
| 25 | 23 + VP card worth a full point once at >= 8 actual points | `{..., "spend_above": 7, "vp_late_at": 8}` | 400 | 0.685 +-0.046 | 70 ms | +0.5 |
| 26 | 23 + same from 7 points | `{..., "vp_late_at": 7}` | 400 | 0.685 +-0.046 | 70 ms | +0.5 |
| 27 | 23 + race clamp +-3 | `{..., "lr_clamp": 3}` | 400 | 0.688 +-0.045 | 70 ms | +0.8 |
| 28 | 23 with VP card worth 100 | `{..., "vpcard_w": 100}` | 400 | 0.685 +-0.046 | 70 ms | = |
| 29 | 23 with VP card worth 150 | `{..., "vpcard_w": 150}` | 400 | 0.658 +-0.047 | 69 ms | -2.3 |
| 30 | **c1** = 23 + late VP cards at 8 + clamp 3 | `{"win_w": 1e16, "lr_w": 1e7, "spend_above": 7, "vpcard_w": 120, "vp_late_at": 8, "lr_clamp": 3}` | 400 | 0.688 +-0.045 | 70 ms | the plateau. Longest road 74%, army 56%, discards 3.9 (F 7.6) |
| 31 | c1 + blocking: minus the opponent's reach (1e4) and buildable nodes (1e3) | `{..., "opp_reach_w": 1e4, "opp_nbuild_w": 1e3}` | 400 | 0.673 +-0.046 | 73 ms | -1.5 |
| 32 | c1 + half that | `{..., "opp_reach_w": 5e3, "opp_nbuild_w": 5e2}` | 400 | 0.680 +-0.046 | 73 ms | -0.8 |
| 33 | c1 + double | `{..., "opp_reach_w": 2e4, "opp_nbuild_w": 2e3}` | 400 | 0.670 +-0.046 | 73 ms | -1.8: blocking does not pay |
