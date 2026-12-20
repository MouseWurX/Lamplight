// Lamplight 0360 test: the stand-in dispatcher's card choice ("Standin-Card:"). Loads the card block of dispatch.mjs
// alone (the dispatcher itself would start renting) and checks the names, the groups and the sub-run ids.
//   node lamplight/tests/standin-cards.mjs <checkout>
import fs from "fs"; import path from "path";
const src = fs.readFileSync(path.join(process.argv[2] || ".", "lamplight/bench/standin/dispatch.mjs"), "utf8");
const a = src.indexOf("const CARD_ALIAS"), b = src.indexOf("\n}", src.indexOf("function expandCards")) + 2;
const E = {}; const { cardName, expandCards, CPU_FLAVORS } = new Function("E", src.slice(a, b) + "\nreturn { cardName, expandCards, CPU_FLAVORS };")(E);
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
console.log(fails ? `${fails} FAILED` : "ALL PASS"); process.exit(fails ? 1 : 0);
