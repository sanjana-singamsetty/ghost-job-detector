// In-browser port of ghostjob/rules.py + detector.py, using the exported TF-IDF model.
(function (root) {
  const LABELS = ["scam", "ghost", "harvesting", "inflated"];
  const TITLES = {
    scam: "💸 Likely scam", ghost: "👻 Ghost job (probably no real vacancy)",
    harvesting: "🪤 Resume / data harvesting", inflated: "🎈 Inflated or contradictory JD",
  };
  const ADVICE = {
    scam: "Do not pay anything or share OTPs. Verify the company on its official website and the MCA registry, and report it at cybercrime.gov.in or call 1930.",
    ghost: "Don't spend time tailoring an application. Check if the company's careers page lists this role and when it was last updated.",
    harvesting: "Never send Aadhaar, PAN, bank or salary documents before a real offer from a verifiable company email.",
    inflated: "Expect a mismatch between title and real expectations. Ask the recruiter to clarify level, pay and scope before applying.",
  };
  const W = { scam: 1.0, harvesting: 0.85, ghost: 0.7, inflated: 0.5 };

  function sentences(text) {
    return text.split(/(?<=[.!?])\s+|\n+/).map(p => p.replace(/^[\s•\-*]+|[\s•\-*]+$/g, "")).filter(p => p.length > 3);
  }
  function years(s) {
    const re = /(\d{1,2})\s*(?:\+|-\s*\d{1,2})?\s*\+?\s*(?:yrs?|years?)/gi;
    let m, best = 0;
    while ((m = re.exec(s))) best = Math.max(best, parseInt(m[1], 10));
    return best;
  }

  class Detector {
    constructor(model) {
      this.m = model;
      this.index = new Map(model.vocab.map((w, i) => [w, i]));
      this.rules = model.rules.map(r => ({ ...r, rx: new RegExp(r.pattern, "i") }));
      this.fresher = new RegExp(model.fresher, "i");
    }
    modelProbs(text) {
      const toks = (text.toLowerCase().match(/[\p{L}\p{N}_]{2,}/gu) || []);
      const grams = toks.slice();
      for (let i = 0; i + 1 < toks.length; i++) grams.push(toks[i] + " " + toks[i + 1]);
      const tf = new Map();
      for (const g of grams) { const j = this.index.get(g); if (j !== undefined) tf.set(j, (tf.get(j) || 0) + 1); }
      let norm = 0; const feats = [];
      for (const [j, c] of tf) { const v = (1 + Math.log(c)) * this.m.idf[j]; feats.push([j, v]); norm += v * v; }
      norm = Math.sqrt(norm) || 1;
      const out = {};
      LABELS.forEach((l, k) => {
        let z = this.m.intercept[k];
        for (const [j, v] of feats) z += this.m.coef[k][j] * v / norm;
        out[l] = 1 / (1 + Math.exp(-z));
      });
      return out;
    }
    flags(text) {
      const flags = [], sents = sentences(text);
      for (const r of this.rules) {
        for (const s of sents) {
          if (r.rx.test(s)) {
            if (r.label === "scam" && /(never|not|no)\s+(ask|charge|take)/i.test(s)) continue;
            flags.push({ label: r.label, rule: r.rule, reason: r.reason, evidence: s, weight: r.weight });
            break;
          }
        }
      }
      // inflated checks
      const fresherS = sents.find(s => this.fresher.test(s));
      const big = sents.map(s => [s, years(s)]).filter(x => x[1] >= 3);
      if (fresherS && big.length) {
        const [s, n] = big.reduce((a, b) => (b[1] > a[1] ? b : a));
        flags.push({ label: "inflated", rule: "fresher-vs-experience", reason: `Calls itself fresher/entry-level but demands ${n}+ years of experience.`,
                     evidence: s !== fresherS ? `${fresherS} … ${s}` : s, weight: 0.9 });
      }
      for (const s of sents) {
        if ((s.match(/,/g) || []).length >= 9 && /(expert|must know|knowledge of|proficien)/i.test(s))
          flags.push({ label: "inflated", rule: "skill-laundry-list", reason: "Lists an unrealistic number of skills for one person.", evidence: s, weight: 0.6 });
        if (/(in one person|single-handedly|24x7|work-life balance not)/i.test(s))
          flags.push({ label: "inflated", rule: "unrealistic-scope", reason: "Expects one person to do several full-time jobs or be always available.", evidence: s, weight: 0.6 });
        const n = years(s);
        if (n >= 5 && /(₹|rs\.?)\s?(1[0-5],000|[5-9],000|2\.4 lpa|2\.\d lpa|3\.5 lpa)|unpaid/i.test(s))
          flags.push({ label: "inflated", rule: "pay-mismatch", reason: `Asks for ${n}+ years but the pay is entry-level or unpaid.`, evidence: s, weight: 0.6 });
        if (/phd.{0,40}(data entry|assistant|intern)|(data entry|assistant).{0,40}phd/i.test(s))
          flags.push({ label: "inflated", rule: "over-qualified", reason: "Degree requirement far above the role.", evidence: s, weight: 0.5 });
      }
      return flags;
    }
    analyze(text) {
      text = (text || "").trim();
      const mp = this.modelProbs(text), flags = this.flags(text), probs = {};
      const rp = { scam: 0, ghost: 0, harvesting: 0, inflated: 0 };
      for (const f of flags) rp[f.label] = 1 - (1 - rp[f.label]) * (1 - f.weight);
      for (const l of LABELS) probs[l] = 1 - (1 - mp[l]) * (1 - 0.8 * rp[l]);
      const sents = sentences(text), findings = [];
      for (const l of LABELS) {
        if (probs[l] < 0.5) continue;
        let ev = flags.filter(f => f.label === l).map(f => [f.evidence, f.reason]);
        if (!ev.length && sents.length) {
          const sp = sents.map(s => this.modelProbs(s)[l]);
          const i = sp.indexOf(Math.max(...sp));
          if (sp[i] > 0.3) ev = [[sents[i], "The model finds this sentence most typical of this pattern."]];
        }
        findings.push({ label: l, title: TITLES[l], probability: probs[l], evidence: ev.slice(0, 3), advice: ADVICE[l] });
      }
      let keep = 1;
      for (const l of LABELS) keep *= 1 - W[l] * Math.min(1, Math.max(0, (probs[l] - 0.25) / 0.5));
      const risk = Math.round(100 * (1 - keep));
      const danger = findings.some(f => f.label === "scam" || f.label === "harvesting");
      const verdict = risk >= 70 && danger ? "🔴 High risk: do not pay or share documents"
        : risk >= 40 && !danger ? "🟠 Likely a waste of your application"
        : risk >= 40 ? "🟠 Suspicious: verify before applying" : risk >= 20 ? "🟡 Minor concerns" : "🟢 Looks genuine";
      const low = text.toLowerCase(), green = [];
      if (["never ask", "do not charge", "never charge", "no fees", "no fee", "never asks"].some(k => low.includes(k))) green.push("States clearly that no fees are charged.");
      if (["lpa", "per month", "/month", "ctc", "stipend"].some(k => low.includes(k)) && !findings.some(f => f.label === "scam")) green.push("Discloses a salary range.");
      if (["round", "interview process", "selection process", "assessment"].some(k => low.includes(k))) green.push("Describes a concrete interview process.");
      if (low.includes("careers") || (low.includes("@") && !["gmail", "yahoo", "outlook", "rediff", "hotmail"].some(d => low.includes(d)))) green.push("Points to an official channel to apply.");
      return { risk, verdict, findings, probabilities: probs, green: risk < 70 ? green : [] };
    }
  }
  root.GhostJob = { Detector, LABELS };
  if (typeof module !== "undefined") module.exports = root.GhostJob;
})(typeof window !== "undefined" ? window : globalThis);
