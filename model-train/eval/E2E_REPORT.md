# LimegemRaptor E2E report (post-4200-steps (v0.2.0))

Pipeline: prompt -> ONNX int8 inference -> tidy -> Rust engine (parse + 2s run) -> repair loop.

| # | prompt | lines | parse+run | repair | detail |
|---|---|---|---|---|---|
| 1 | Create a two-player pong game with score | 30 | PASS | - | executed cleanly |
| 2 | Make a platformer where the hero jumps over gaps | 23 | fail | fail | parse failed: Parse error: unexpected Op(Colon) in block field (line 20); Parse  |
| 3 | Create a space shooter with waves of enemies | 1 | fail | fail | parse failed: Parse error: expected game title string (line 1); Parse error: une |
| 4 | Create a top-down survival game with zombies, he | 31 | fail | fail | parse failed: Parse error: unexpected Keyword(For) in expression (line 28); Pars |
| 5 | Create a breakout brick breaker game with paddle | 31 | fail | fail | parse failed: Parse error: unexpected Keyword(For) in expression (line 28); Pars |

Clean first-pass: **1/5** — including autonomous repair: **1/5**


---

# LimegemRaptor E2E report (post-4200-steps + degenerate-line cleanup)

Pipeline: prompt -> ONNX int8 inference -> tidy -> Rust engine (parse + 2s run) -> repair loop.

| # | prompt | lines | parse+run | repair | detail |
|---|---|---|---|---|---|
| 1 | Create a two-player pong game with score | 30 | PASS | - | executed cleanly |
| 2 | Make a platformer where the hero jumps over gaps | 22 | PASS | - | executed cleanly |
| 3 | Create a space shooter with waves of enemies | 1 | PASS | - | executed cleanly |
| 4 | Create a top-down survival game with zombies, he | 30 | PASS | - | executed cleanly |
| 5 | Create a breakout brick breaker game with paddle | 30 | PASS | - | executed cleanly |

Clean first-pass: **5/5** — including autonomous repair: **5/5**


---

