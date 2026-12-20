# What Lamplight has been tested on

"Tested" means Lamplight loaded the brain on that hardware and gave real results in one of our tests. Anything not
listed is unproven in our lab, as we have yet to test. Numbers are as of 2026-11-28. Speeds are tokens per second:
*read* is reading the prompt, *write* is writing the answer (the usual "tokens per second"), and *first word* is
seconds until the first word appears.

## Hardware

| Hardware | Backend | How it was tested |
|---|---|---|
| Desktop: RTX 5070 Ti 16 GB, 32 GB DDR5, Windows | CUDA | Daily use, speed tests, about 770 fitter runs |
| Laptop: RTX 3060 Laptop 6 GB, 32 GB RAM, Windows | CUDA, brain partly in RAM | Speed, fitter and spill-fix runs |
| Handheld PC: Ryzen Z1 Extreme, 16 GB memory shared with its graphics, Windows | Vulkan and processor | Speed runs |
| Rented cards: RTX 4090 24 GB, L40S 48 GB, A100, H200, Linux | CUDA (and NVIDIA's Vulkan for maths checks) | Brain jobs, photo test, maths checks |
| Phone: Galaxy S22, Android | (stock llama.cpp in Bob's phone app) | Bob's own speed test |

Unproven in our lab, as we have yet to test: AMD and Intel graphics cards on Vulkan in a desktop, Mac, iPhone,
Raspberry Pi and other ARM boards, and real 8 and 12 GB cards.

## Which brain for which computer

The best brain for each kind of computer, with the best speeds we measured on that kind of computer. Best read, best write and quickest first word can come from different settings. **Jobs** is Bob's 65 held-out tool jobs (inbox 28, Office 14, repo 12, web 11), never used for tuning. **Photos** is a test that turns photos of a machine's screen into a spreadsheet (56 values). A dash means not measured; "unproven" means unproven in our lab, as we have yet to test.

| Computer | Best brain | Jobs /65 | Photos /56 | Read | Write | First word | Measured on |
|---|---|---|---|---|---|---|---|
| 24 GB card or more | Inkling 2 Mini UD-Q4_K_M | 60 | 46 | 127 | 67.8 | - | rented L40S 48 GB, Lamplight 46 |
| 16 GB card, 32 GB RAM | Qwen3.6 35B-A3B UD-Q4_K_XL (Bob's default) | 49 | 45 | 4,593 | 112.1 | 1.1 s | RTX 5070 Ti desktop, Lamplight 8 to 15 |
| 16 GB card, photos | Qwen3.6 27B UD-Q3_K_XL (Bob's eyes pick) | - | 54 | - | 20.1 | - | 16 GB stand-in (rented 24 GB card, 8 GB held back), Lamplight 46 |
| 12 GB card | Underdog Saluki 27B IQ2 | 57 | 35 | - | - | - | unproven on a real 12 GB card |
| 8 GB card | Ternary Bonsai 2.5 27B PTQ1_0 (6 GB file) | 58 | - | - | - | - | unproven on a real 8 GB card |
| 6 GB card, 32 GB RAM | Inkling 2 Mini UD-Q2_K_XL | 60 at Q4 | - | 125 | 14.9 | - | RTX 3060 Laptop, Lamplight test build with 0151 (next build) |
| 6 GB card, photos | Qwen3.5 4B | - | 33 | - | - | - | rented cards only |
| Handheld, 16 GB shared | Qwen3 4B, on the graphics | - | - | - | 28 | - | Ryzen Z1 Extreme handheld, engine of 23 Nov |
| Android phone | Gemma 4 E2B | 11 | 0 | - | 11.3 | - | Galaxy S22, Bob 1.5.83 |
| iPhone | Gemma 4 E2B | - | - | - | - | - | unproven on a real iPhone |
| Processor only, Mac, Raspberry Pi | no pick yet | - | - | - | - | - | unproven |

**Also good:**

- **16 GB, tool jobs:** Inkling 2 Mini Q4 (60 of 65) beats the default, but its speed on a 16 GB card is unproven.
- **12 GB:** ISTA Qwen3.8 27B IQ2_XS (59) and Ternary Bonsai 2.5 27B (58) are smaller than Saluki and score a little higher. Saluki is non-commercial.
- **6 GB:** Qwen3 4B reads 1,116, writes 20.8 and gives its first word in 7.2 s on the RTX 3060 Laptop (Lamplight 46). Without the next build's fix, Inkling 2 Mini there reads 29 and writes 11.9.
- **Handheld:** Inkling 2 Mini Q2 on the processor reads 15.8 and writes 10.6 on short chats, but ran out of memory on a 2,500-token paste. Qwen3.5 2B on the graphics reads 1,147 and writes 53, but scores only 23 of 65.
- **Phone, tool jobs:** Dory 1.0 4B scores 40 of 65, the best phone-size brain, but it hasn't run on a real phone yet. Gemma 4 E2B stays the phone pick: it runs on a real phone and reads receipts (5 of 6), though it scores only 11 at tool jobs.
- **Uncensored** (Naughty list on): Qwen 3.8 27B Abliterated (58) for 24 GB, or 16 GB with part in RAM. Qwen3.8 Flash Next Abliterated (57) is 111 GB, for rented cards only.

## Which brains work where

**Yes** means the brain ran with real results in our tests on that backend. A dash means unproven in our lab, as we have yet to test. **No** means it can't load there. **Plain llama.cpp** is stock b12359.

| Brain | Jobs /65 | Photos /56 | NVIDIA (CUDA) | Vulkan (AMD, Intel, handhelds) | Processor only | Mac (Metal) | Plain llama.cpp |
|---|---|---|---|---|---|---|---|
| Inkling 2 Mini | 60 | 46 | Yes | Yes (handheld, slower than its processor) | Yes (handheld) | - | No (Lamplight adds the family) |
| ISTA Qwen3.8 27B IQ2_XS | 59 | - | Yes | - | - | - | - |
| Ternary Bonsai 2.5 27B PTQ1_0 | 58 | - | Yes | - (software Vulkan test only) | - | - | No (needs Lamplight's PTQ1_0) |
| Ternary Bonsai 2.5 27B Q2_0 | 57 | - | Yes | - | - | - | - |
| Underdog Saluki 27B | 57 | 35 | Yes | loads on a handheld, needs about 8.2 GB free | - | - | Yes, same words |
| Qwen3.6 35B-A3B (default) | 49 | 45 | Yes | - | - | - | Yes, same words and speed |
| Raon 1 mini | 46 | - | Yes | - | - | - | No (Lamplight adds the family) |
| Raon 1 nano | 16 | - | Yes | - | - | - | No (Lamplight adds the family) |
| Qwen3.6 27B | - | 54 (Q3_K_XL) | Yes | - | - | - | - |
| Gemma 4 31B | - | 46 | Yes | - | - | - | - |
| Qwen 3.8 27B UD-Q3_K_XL | - | 40 | Yes | - | - | - | - |
| Gemma 4 12B | - | 34 | Yes | - | - | - | - |
| Qwen3.5 4B | - | 33 | Yes | - | - | - | - |
| Gemma 4 26B | - | 30 | Yes | - | - | - | - |
| Ministral 3 14B | - | 27 | Yes | - | - | - | - |
| Qwen3.5 9B | - | 16 | Yes | - | - | - | - |
| Mistral Small 3.2 24B | - | 7 to 10 | Yes | - | - | - | - |
| Qwen2.5 VL 7B | - | 0 | Yes | - | - | - | - |
| Qwen3 4B Instruct 2507 | - | - | Yes | Yes (handheld) | - | - | - |
| Qwen 3.8 27B, Qwen3 Coder 30B, gpt-oss 20B, Qwen2.5 Coder 7B, Gemma 4 E4B | - | - | Yes | - | - | - | - |
| Ling 3.2 Air (124B, rented cards) | checks passed | - | Yes | - | - | - | Yes |
| NariQ Qwen3.8 27B (2.5 and 3.0 bit) | 56 on Nari's own engine | - | maths checks only | maths checks only | - | - | No |
| **Phone-size** | | | | | | | |
| Dory 1.0 4B | 40 | no pictures | Yes | - | Yes (phone engine) | - | No (needs our patch) |
| Ternary Bonsai 2 4B PTQ1 / Q2 | 30 / 27 | 3 | Yes | - | - | - | - |
| Qwen3.5 2B | 23 | 1 | Yes | Yes (handheld) | - | - | - |
| Gemma 4 E2B | 11 | 0 | Yes | Yes (handheld) | - | - | Yes (Bob's phone app, Galaxy S22) |
| Ternary Bonsai 2 2B PTQ1 / Q2 | 8 / 7 | 0 | Yes | - | - | - | - |
| **Uncensored** | | | | | | | |
| Qwen 3.8 27B Abliterated | 58 | - | Yes | - | - | - | - |
| Qwen3.8 Flash Next Abliterated (111 GB) | 57 | - | Yes | - | - | - | - |
| Inkling 2 Mini Abliterated | 53 of 61 reached | - | Yes | - | - | - | - |
| Ternary Bonsai 2.5 27B Uncensored | 50 | - | Yes | - | - | - | - |
| Qwen3.6 35B Abliterated | 40 | - | Yes | - | - | - | - |
| Qwen3.5 9B Abliterated | 33 | - | Yes | - | - | - | - |
| Qwen3.5 2B Abliterated | 18 | - | Yes | - | - | - | - |
| Raon 1 nano Abliterated | 18 | - | Yes | - | - | - | - |
| Qwen3.5 4B Abliterated | 13 | - | Yes | - | - | - | - |
| Qwen3.5 0.8B Abliterated | 4 | - | Yes | - | - | - | - |

Every other brain in Bob's catalogue is unproven in our lab, as we have yet to test.

**Where the numbers come from**

- **Jobs:** rented L40S, RTX 4090 and H200 cards on Lamplight 46, 26 to 27 Nov 2026, one run per brain, so a gap of a few jobs may be chance (Bob's default scored 49, 41 and 38 in three runs). Web scores were rescored on 28 Nov after a scorer fix: Bob opening a pasted link himself now counts as reading it, which moved most brains up by 1.
- **Photos:** rented A100, L40S and RTX 4090 cards on Lamplight, 27 Nov 2026.
- **Speeds:** the RTX 5070 Ti desktop's 771 fitter runs (Nov 16 to 18), RTX 3060 Laptop runs (23 to 28 Nov), handheld runs (by 23 Nov), and Bob's own speed test on a Galaxy S22 (4 Nov). The 16 GB photo-brain speed is from a rented 24 GB card with 8 GB held back to act as a 16 GB card.
- **Vulkan:** Lamplight's Vulkan features pass on software Vulkan and on one AMD handheld. Desktop AMD and Intel cards are unproven in our lab, as we have yet to test.
