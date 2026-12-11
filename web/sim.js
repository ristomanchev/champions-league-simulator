// The season simulator in the browser: the same rules and model as src/uclsim (Python), run on the
// strengths that Python exported. tests/test_web.py checks that the two agree.

const CLUBS = 36;
export const STAGES = ["top8", "top24", "last16", "quarter", "semi", "final", "winner"];

// Positions that can meet: [seeded pair, unseeded pair] per play-off section, and
// [seeded pair, play-off section] per round-of-16 section.
const PLAYOFFS = [[9, 10, 23, 24], [11, 12, 21, 22], [13, 14, 19, 20], [15, 16, 17, 18]];
const ROUND_OF_16 = [[1, 2, 3], [3, 4, 2], [5, 6, 1], [7, 8, 0]];

// Small seeded generator. Each match gets its own stream, so changing one pick leaves the other
// matches' simulated scores unchanged and differences between scenarios are not just noise.
function stream(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function poisson(rate, random) {
  const limit = Math.exp(-rate);
  let goals = 0;
  for (let p = random(); p > limit; p *= random()) goals++;
  return goals;
}

// Poisson goals with the Dixon-Coles low-score correction, by accepting or redrawing.
function score(lh, la, rho, random) {
  const bound = Math.max(1, 1 - lh * la * rho, 1 + lh * rho, 1 + la * rho, 1 - rho);
  for (;;) {
    const h = poisson(lh, random);
    const a = poisson(la, random);
    let tau = 1;
    if (h === 0 && a === 0) tau = 1 - lh * la * rho;
    else if (h === 0 && a === 1) tau = 1 + lh * rho;
    else if (h === 1 && a === 0) tau = 1 + la * rho;
    else if (h === 1 && a === 1) tau = 1 - rho;
    if (random() * bound < tau) return [h, a];
  }
}

const outcome = (h, a) => (h > a ? 0 : h === a ? 1 : 2);

// picks: { matchIndex: 0 home win | 1 draw | 2 away win } for matches not played yet.
export function simulate(data, picks = {}, sims = 10000, seed = 2026) {
  const { clubs, matches, strengths } = data;
  const S = strengths.scale;
  const { attack, defence, level, home, draws, rho } = strengths;
  const rates = (d, h, a, neutral) => {
    const base = level[d] / S;
    const edge = neutral ? 0 : home[d] / S;
    const at = (x, c) => x[d * CLUBS + c] / S;
    return [
      Math.exp(base + edge + at(attack, h) - at(defence, a)),
      Math.exp(base + at(attack, a) - at(defence, h)),
    ];
  };

  const opponents = Array.from({ length: CLUBS }, () => []);
  for (const m of matches) {
    opponents[m.home].push(m.away);
    opponents[m.away].push(m.home);
  }
  const coefficientRank = clubs
    .map((c, i) => [c.coefficient, i])
    .sort((x, y) => x[0] - y[0] || x[1] - y[1])
    .reduce((rank, [, club], position) => ((rank[club] = position), rank), []);

  const random = matches.map((_, i) => stream(seed * 7919 + i * 104729));
  let knockout;
  const reached = Object.fromEntries(STAGES.map((s) => [s, new Float64Array(CLUBS)]));
  const totalPoints = new Float64Array(CLUBS);

  const leg = (d, h, a, neutral) => {
    const [lh, la] = rates(d, h, a, neutral);
    return [...score(lh, la, rho, knockout), lh, la];
  };
  // Level after normal time: extra time at a third of the rates, then a coin flip on penalties.
  const settle = (one, two, lead, l1, l2) => {
    if (lead === 0) lead = poisson(l1 / 3, knockout) - poisson(l2 / 3, knockout);
    if (lead === 0) lead = knockout() < 0.5 ? 1 : -1;
    return lead > 0 ? one : two;
  };
  const tie = (d, seedClub, other) => {
    const [h1, a1] = leg(d, other, seedClub, false);
    const [h2, a2, l1, l2] = leg(d, seedClub, other, false);
    return settle(seedClub, other, a1 + h2 - h1 - a2, l1, l2);
  };
  const shuffle = (one, two) => (knockout() < 0.5 ? [one, two] : [two, one]);
  const order = Array.from({ length: CLUBS }, (_, i) => i);

  for (let sim = 0; sim < sims; sim++) {
    const d = sim % draws;
    // A fresh stream per season: seasons a pick doesn't affect play out exactly as before.
    knockout = stream(Math.imul(sim + 1, 2654435761) ^ (seed * 15485863));
    const pts = new Int32Array(CLUBS);
    const goals = new Int32Array(CLUBS);
    const diff = new Int32Array(CLUBS);
    const away = new Int32Array(CLUBS);
    const wins = new Int32Array(CLUBS);
    const awayWins = new Int32Array(CLUBS);
    matches.forEach((m, i) => {
      let h, a;
      if (m.score) [h, a] = m.score;
      else {
        const [lh, la] = rates(d, m.home, m.away, m.neutral);
        do [h, a] = score(lh, la, rho, random[i]);
        while (picks[i] !== undefined && outcome(h, a) !== picks[i]);
      }
      pts[m.home] += h > a ? 3 : h === a ? 1 : 0;
      pts[m.away] += a > h ? 3 : h === a ? 1 : 0;
      wins[m.home] += h > a;
      wins[m.away] += a > h;
      awayWins[m.away] += a > h;
      goals[m.home] += h;
      goals[m.away] += a;
      away[m.away] += a;
      diff[m.home] += h - a;
      diff[m.away] += a - h;
    });
    const faced = (x, c) => opponents[c].reduce((sum, o) => sum + x[o], 0);
    order.sort(
      (x, y) =>
        pts[y] - pts[x] || diff[y] - diff[x] || goals[y] - goals[x] || away[y] - away[x] ||
        wins[y] - wins[x] || awayWins[y] - awayWins[x] || faced(pts, y) - faced(pts, x) ||
        faced(diff, y) - faced(diff, x) || faced(goals, y) - faced(goals, x) ||
        coefficientRank[y] - coefficientRank[x],
    );
    const at = (position) => order[position - 1];
    for (let c = 0; c < CLUBS; c++) {
      totalPoints[c] += pts[c];
      if (c < 8) reached.top8[order[c]]++;
      if (c < 24) reached.top24[order[c]]++;
    }

    const playoff = PLAYOFFS.map(([s1, s2, u1, u2]) => {
      const [o1, o2] = shuffle(at(u1), at(u2));
      return [tie(d, at(s1), o1), tie(d, at(s2), o2)];
    });
    const last16 = ROUND_OF_16.map(([s1, s2, section]) => {
      const [o1, o2] = shuffle(...playoff[section]);
      for (const c of [at(s1), at(s2), o1, o2]) reached.last16[c]++;
      return [tie(d, at(s1), o1), tie(d, at(s2), o2)];
    });
    last16.flat().forEach((c) => reached.quarter[c]++);
    const [A, B, C, D] = last16;
    const [d1, d2] = shuffle(...D);
    const [c1, c2] = shuffle(...C);
    const upper = [tie(d, A[0], d1), tie(d, A[1], d2)];
    const lower = [tie(d, B[0], c1), tie(d, B[1], c2)];
    [...upper, ...lower].forEach((c) => reached.semi[c]++);
    const [low1, low2] = shuffle(...lower);
    const [f1, f2] = [tie(d, upper[0], low1), tie(d, upper[1], low2)];
    reached.final[f1]++;
    reached.final[f2]++;
    const [h, a, l1, l2] = leg(d, f1, f2, true);
    reached.winner[settle(f1, f2, h - a, l1, l2)]++;
  }

  return clubs.map((_, c) => ({
    points: totalPoints[c] / sims,
    ...Object.fromEntries(STAGES.map((s) => [s, reached[s][c] / sims])),
  }));
}
