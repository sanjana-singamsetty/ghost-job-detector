// node web/test_parity.js  -> checks the JS model matches sklearn's probabilities
const fs = require("fs");
const path = require("path");
const { Detector, LABELS } = require("./ghostjob.js");
const model = JSON.parse(fs.readFileSync(path.join(__dirname, "model.json")));
const fx = JSON.parse(fs.readFileSync(path.join(__dirname, "parity.json")));
const d = new Detector(model);
let maxErr = 0;
fx.texts.forEach((t, i) => {
  const p = d.modelProbs(t);
  LABELS.forEach((l, k) => { maxErr = Math.max(maxErr, Math.abs(p[l] - fx.probs[i][k])); });
});
console.log("max abs diff vs sklearn:", maxErr.toFixed(4));
for (const t of process.argv.slice(2)) console.log(JSON.stringify(d.analyze(t), null, 1));
if (maxErr > 0.01) process.exit(1);
