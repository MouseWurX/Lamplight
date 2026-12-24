// Lamplight 0360 test: the stand-in dispatcher's card choice ("Standin-Card:"). Loads the card block of dispatch.mjs
// alone (the dispatcher itself would start renting) and checks the names, the groups and the sub-run ids.
//   node lamplight/tests/standin-cards.mjs <checkout>
import fs from "fs"; import path from "path";
const src = fs.readFileSync(path.join(process.argv[2] || ".", "lamplight/bench/standin/dispatch.mjs"), "utf8");
const a = src.indexOf("const CARD_ALIAS"), b = src.indexOf("\n}", src.indexOf("function expandCards")) + 2;
const E = {}; const { cardName, cardId, cardCount, expandCards, CPU_FLAVORS } = new Function("E", src.slice(a, b) + "\nreturn { cardName, cardId, cardCount, expandCards, CPU_FLAVORS };")(E);
let fails = 0; const check = (n, ok, why = "") => { console.log((ok ? "PASS " : "FAIL ") + n + (ok ? "" : ` (${why})`)); fails += !ok; };
check("short names map to RunPod ids", cardName("a5000") === "NVIDIA RTX A5000" && cardName("3090") === "NVIDIA GeForce RTX 3090" && cardName("RTX 4090") === "NVIDIA GeForce RTX 4090" && cardName("A40") === "NVIDIA A40");
check("a RunPod id passes through", cardName("NVIDIA GeForce RTX 5090") === "NVIDIA GeForce RTX 5090" && cardName("NVIDIA H200") === "NVIDIA H200", cardName("NVIDIA H200"));
const subs = expandCards({ run: "777", ref: "abc", card: "a5000|3090, 4090, 5090, a40|a6000, none" });
check("one sub-run per comma group, ids <run>c1..", subs.length === 5 && subs.map((s) => s.run).join() === "777c1,777c2,777c3,777c4,777c5", subs.map((s) => s.run).join());
check("alternatives kept in order", JSON.stringify(subs[0].cards) === '["a5000","3090"]' && JSON.stringify(subs[4].cards) === '["none"]');
check("no card line: the request as it was", expandCards({ run: "5", card: "" })[0].run === "5" && !expandCards({ run: "5" })[0].cards);
const one = expandCards({ run: "9", card: "4090|5090" });
check("one group keeps the run id", one.length === 1 && one[0].run === "9" && one[0].cards.length === 2);
check("at most 9 groups", expandCards({ run: "1", card: "a,b,c,d,e,f,g,h,i,j,k" }).length === 9);
check("no-card pods try the CPU flavors", CPU_FLAVORS.length >= 1 && /^cpu\w+:\d+$/.test(CPU_FLAVORS[0]), CPU_FLAVORS.join());
const capped = expandCards({ run: "8", cap: 1.5, card: "a5000|3090@2.5, 4090@2.5, 5090@3.5, a40|a6000@2, none@0.5, l40s" });
check("@<USD> sets that pod's own cap, others keep Standin-Cap", capped.map((c) => c.cap).join() === "2.5,2.5,3.5,2,0.5,1.5" && capped[0].cap_set === true && JSON.stringify(capped[0].cards) === '["a5000","3090"]' && JSON.stringify(capped[4].cards) === '["none"]', capped.map((c) => c.cap + JSON.stringify(c.cards)).join());
// 0485
check("a5000x2 = two of that card", cardId("a5000x2") === "NVIDIA RTX A5000 x2" && cardCount(cardId("a5000x2")).name === "NVIDIA RTX A5000" && cardCount(cardId("RTX 4090 x2")).count === 2, cardId("a5000x2"));
check("one card stays one card", ["a5000", "3090", "NVIDIA RTX PRO 6000 Blackwell Server Edition", "NVIDIA A100 80GB PCIe"].every((c) => cardId(c) === cardName(c) && cardCount(cardId(c)).count === 1));
check("an older dispatcher reads a5000x2 as a name RunPod does not know, not as one A5000", cardName("a5000x2") === "a5000x2", cardName("a5000x2"));
const two = expandCards({ run: "6", card: "a5000x2|3090x2@2.5, a40" });
check("x2 works with alternatives and caps", two.length === 2 && JSON.stringify(two[0].cards) === '["a5000x2","3090x2"]' && two[0].cap === 2.5);
// 0491
const line = (k) => src.split("\n").find((l) => l.startsWith(`const ${k} =`));
const { diskOf, lifeFor } = new Function(`const DISK_H = 0.015; ${line("lifeFor")}\n${line("diskOf")}\nreturn { diskOf, lifeFor };`)();
check("Standin-Disk: 90 unless asked, 90 to 300, a CPU pod 80", [{}, { disk: 0 }, { disk: 180 }, { disk: 40 }, { disk: 900 }].map((q) => diskOf(q)).join() === "90,90,180,90,300" && diskOf({ disk: 180 }, ["cpu"]) === 80);
check("a bigger disk's price shortens the pod's life", lifeFor(1.5, 1) === Math.floor(1.5 / 1.015 * 60) && lifeFor(1.5, 1, 180) === Math.floor(1.5 / 1.03 * 60));
check("the request's disk stays with every card group", expandCards({ run: "4", card: "4090, l40s", disk: 180 }).every((q) => q.disk === 180));
console.log(fails ? `${fails} FAILED` : "ALL PASS"); process.exit(fails ? 1 : 0);
