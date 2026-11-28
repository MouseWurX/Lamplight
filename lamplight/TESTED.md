# What Lamplight has been tested on

"Tested" means Lamplight loaded the brain on that hardware and gave real results in one of our tests. Anything not
listed is unproven in our lab, as we have yet to test. Numbers are as of 2026-11-27.

**Job scores** are Bob's held-out jobs, out of 65: inbox 28, office 14, repo 12, web 11. **Photo scores** come from a
test that turns a photo of a screen into a spreadsheet, out of 56. **Speeds** are tokens per second: *read* is reading
the prompt, *write* is writing the answer (the usual "tokens per second"), and *first word* is seconds until the first
word appears.

## Hardware

| Hardware | Backend | How it was tested |
|---|---|---|
| Desktop: Ryzen 7 9800X3D, RTX 5070 Ti 16 GB, 32 GB DDR5, Windows | CUDA | Daily use, speed tests, about 770 fitter runs |
| Laptop: RTX 3060 Laptop 6 GB, 32 GB RAM, Windows | CUDA, brain partly in RAM | Speed and fitter runs |
| Handheld PC: 16 GB memory shared with AMD graphics, Windows | Processor | Speed runs |
| Rented cards: RTX 4090 24 GB, L40S 48 GB, A100, H200, Linux | CUDA | Brain jobs, photo test, maths checks |
| Phone: Galaxy S22, Android | (stock llama.cpp in Bob's phone app) | Bob's own speed test |

Unproven in our lab, as we have yet to test: AMD and Intel graphics cards on Vulkan in a desktop, Mac, iPhone,
Raspberry Pi and other ARM boards, and 12 GB cards.

## Best pick per device class, with measured speeds

Each speed is the best measured on that device. Best read, best write and quickest first word can come from different
settings. A dash means not measured there yet.

| Device class | Pick | Jobs /65 | Best read | Best write | First word | Measured on |
|---|---|---|---|---|---|---|
| 16 GB card | Qwen3.6 35B-A3B UD-Q4_K_XL | 49 | 4,593 | 112.1 | 1.1 s | the desktop above |
| 12 GB card | Underdog Saluki 27B IQ2 | 56 | - | - | - | no real 12 GB card yet |
| 6 GB card + 32 GB RAM | Inkling 2 Mini Q2_K_XL | 59 at Q4 | 29 | 11.9 | - | the laptop above |
| 16 GB shared, processor | Inkling 2 Mini Q2_K_XL | 59 at Q4 | 15.8 | 10.6 | - | the handheld above |
| 6 GB card, quick and small | Qwen3 4B Instruct 2507 | - | 1,116 | 20.8 | 7.2 s | the laptop above |

## Brains proven on Lamplight

| Brain | Jobs /65 | Photos /56 | Notes |
|---|---|---|---|
| Inkling 2 Mini UD-Q4_K_M | 59 | 46 | Lamplight-only family (0090) |
| ISTA Qwen3.8 27B IQ2_XS | 58 | - | |
| Ternary Bonsai 2.5 27B PTQ1_0 / Q2_0 | 57 / 57 | - | needs the next build (ptq1_0 type) |
| Qwen 3.8 27B Abliterated | 57 | - | |
| Underdog Saluki 27B IQ2 | 56 | - | same words as plain llama.cpp |
| Qwen3.6 35B-A3B UD-Q4_K_XL | 49 | 45 | Bob's default brain |
| Raon 1 mini | 45 | - | Lamplight-only family (0080) |
| Dory 1.0 4B | 39 | - | phone-size |
| Qwen3.6 27B | - | 53 | photo test only |
| Gemma 4 31B | - | 46 | photo test only |
| Gemma 4 26B | - | 30 | |
| Raon 1 nano | 15 | - | Lamplight-only family (0081) |
| Gemma 4 E2B | 10 | 0 | phone pick |

Ling 3.2 Air passed its answer, tool, experts-in-RAM and MTP checks on an 80 GB card, but has no job score yet.
NariQ brains need the next build's trellis support and have not run whole on Lamplight yet.

## Where the numbers come from

- Job scores: L40S rentals on Lamplight 46 (2026-11-26), a 4090 rental and an uncensored-brains rental (2026-11-27).
  Speeds from 24 to 80 GB rented cards aren't what a home computer gets, so they are left out of the speed table.
- Photo scores: an A100 rental on Lamplight with 104 patches (2026-11-27).
- Desktop speeds: Bob's fitter results database and its speed test page. Laptop and handheld speeds: Inkling runs
  (2026-11-23) and fitter runs (2026-11-27).
- Speed tests and races, one page each: [test results](https://github.com/MouseWurX/Bob/tree/main/app/docs/test-results),
  [brain races](https://github.com/MouseWurX/Bob/blob/main/app/docs/BRAIN-RACES.md) and
  [benchmarks](https://github.com/MouseWurX/Bob/tree/main/app/docs/forge-runs/benchmarks) in Bob's repo. Each speed run
  logs the card's temperature and clocks.
