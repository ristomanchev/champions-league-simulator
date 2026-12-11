import { STAGES } from "./sim.js";

const $ = (id) => document.getElementById(id);
const load = (name) => fetch(`data/${name}.json`).then((r) => {
  if (!r.ok) throw new Error(`${name}: ${r.status}`);
  return r.json();
});
const pct = (x) => (x < 0.005 ? "<1%" : x >= 0.995 ? ">99%" : `${Math.round(x * 100)}%`);
const day = (iso) => new Date(`${iso}T12:00`).toLocaleDateString("en-GB", { day: "numeric", month: "long" });
const dates = (list) => {
  const [first, last] = [list[0], list.at(-1)].map(day);
  return first === last ? first : `${first.split(" ")[0]} and ${last}`;
};
const el = (tag, props = {}, ...children) => {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
};

// ------------------------------------------------------------------ tooltip

const tip = $("tip");
function attachTip(node, text) {
  const show = (x, y) => {
    tip.textContent = text;
    tip.hidden = false;
    const { width, height } = tip.getBoundingClientRect();
    tip.style.left = `${Math.max(8, Math.min(x + 14, innerWidth - width - 8))}px`;
    tip.style.top = `${y + height + 24 > innerHeight ? y - height - 10 : y + 16}px`;
  };
  node.addEventListener("pointermove", (e) => show(e.clientX, e.clientY));
  node.addEventListener("pointerleave", () => (tip.hidden = true));
  node.addEventListener("focus", () => {
    const box = node.getBoundingClientRect();
    show(box.left + box.width / 2, box.bottom);
  });
  node.addEventListener("blur", () => (tip.hidden = true));
}

// --------------------------------------------------------------------- tabs

const tabs = [...document.querySelectorAll("[role=tab]")];
function open(tab) {
  for (const t of tabs) {
    t.setAttribute("aria-selected", t === tab);
    t.tabIndex = t === tab ? 0 : -1;
    $(t.getAttribute("aria-controls")).hidden = t !== tab;
  }
}
tabs.forEach((tab, i) => {
  tab.addEventListener("click", () => open(tab));
  tab.addEventListener("keydown", (e) => {
    const step = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
    if (!step) return;
    const next = tabs[(i + step + tabs.length) % tabs.length];
    open(next);
    next.focus();
  });
});
open(tabs[0]);

// ------------------------------------------------------- chances and what-if

const SIMS = 20000;
const COLUMNS = [
  { key: "now", label: "Points", title: "Points won so far" },
  { key: "points", label: "Final points", title: "Average points after eight matches", hide: true },
  { key: "bar", label: "" },
  { key: "top8", label: "Top 8" },
  { key: "top24", label: "Through" },
  { key: "semi", label: "Semi-final", hide: true },
  { key: "winner", label: "Winner" },
];

function chancesPage(data) {
  const base = data.clubs.map((c) => ({ ...c, now: 0 }));
  for (const m of data.matches) {
    if (!m.score) continue;
    const [h, a] = m.score;
    base[m.home].now += h > a ? 3 : h === a ? 1 : 0;
    base[m.away].now += a > h ? 3 : h === a ? 1 : 0;
  }
  const left = data.matches.map((m, i) => ({ ...m, i })).filter((m) => !m.score);
  $("asof").textContent =
    `After matchday ${data.matchdays_done} of 8, results to ${day(data.results_to)}. ` +
    `Chances from ${data.simulations.toLocaleString("en-GB")} simulated seasons.`;

  let sort = "points";
  let shown = base;
  let picks = readPicks(left);

  function table() {
    const changed = shown !== base;
    $("table").tHead.replaceChildren(
      el("tr", {}, el("th", { textContent: "Club" }), ...COLUMNS.map((c) => {
        const th = el("th", { className: c.hide ? "hide-s" : "", title: c.title ?? "" });
        if (c.label) {
          const button = el("button", { textContent: c.label });
          button.addEventListener("click", () => ((sort = c.key), table()));
          th.append(button);
          if (sort === c.key) th.setAttribute("aria-sort", "descending");
        }
        return th;
      })),
    );
    const rows = shown.map((club, i) => ({ club, was: base[i] }));
    rows.sort((x, y) => y.club[sort] - x.club[sort] || y.club.points - x.club.points);
    $("table").tBodies[0].replaceChildren(
      ...rows.map(({ club, was }) =>
        el("tr", {},
          el("td", {}, club.name, el("small", { textContent: club.country })),
          ...COLUMNS.map((c) => {
            const td = el("td", { className: `${c.hide ? "hide-s" : ""} ${c.key === "bar" ? "bar" : ""}` });
            if (c.key === "bar") td.append(bar(club));
            else if (c.key === "now") td.textContent = club.now;
            else if (c.key === "points") td.textContent = club.points.toFixed(1);
            else {
              td.textContent = pct(club[c.key]);
              const change = Math.round((club[c.key] - was[c.key]) * 100);
              if (changed && change) {
                td.append(el("span", {
                  className: `delta ${change > 0 ? "up" : "down"}`,
                  textContent: `${change > 0 ? "+" : "−"}${Math.abs(change)}`,
                }));
              }
            }
            return td;
          }),
        ),
      ),
    );
  }

  function bar(club) {
    const parts = [club.top8, club.top24 - club.top8, 1 - club.top24];
    const box = el("div", { className: "chance" });
    ["s-top8", "s-playoff", "s-out"].forEach((name, i) => {
      if (parts[i] >= 0.005) box.append(el("i", { className: name, style: `flex: ${parts[i]} 0 0` }));
    });
    attachTip(box, `${club.name}: top 8 ${pct(parts[0])}, play-offs ${pct(parts[1])}, out ${pct(parts[2])}`);
    return box;
  }

  // ---- matches
  if (!left.length) {
    $("matches-card").hidden = true;
    table();
    return;
  }
  const worker = new Worker("worker.js", { type: "module" });
  let request = 0;
  let browserBase = null;
  worker.onmessage = ({ data: { id, result } }) => {
    if (id === 0) {
      browserBase = result;
      if (Object.keys(picks).length) run();
      return;
    }
    if (id !== request) return; // a newer pick is on its way
    // Add the browser's change to the more precise published numbers.
    shown = base.map((club, i) => {
      const next = { ...club };
      for (const key of ["points", ...STAGES]) next[key] = club[key] + result[i][key] - browserBase[i][key];
      for (const s of STAGES) {
        next[s] = [0, 1].includes(result[i][s]) ? result[i][s] : Math.min(1, Math.max(0, next[s]));
      }
      return next;
    });
    status();
    table();
  };
  worker.postMessage({ id: 0, data, picks: {}, sims: SIMS });

  function run() {
    savePicks(picks);
    const count = Object.keys(picks).length;
    $("reset").disabled = !count;
    if (!count) {
      request++;
      shown = base;
      status();
      table();
    } else if (browserBase) {
      $("status").textContent = "Simulating…";
      worker.postMessage({ id: ++request, picks: { ...picks }, sims: SIMS });
    }
  }
  function status() {
    const n = Object.keys(picks).length;
    $("status").textContent = n ? `${n} ${n === 1 ? "pick" : "picks"}, ${SIMS.toLocaleString("en-GB")} seasons replayed` : "";
  }
  function matchList() {
    const days = group(left);
    $("matches").replaceChildren(
      ...[...days].flatMap(([matchday, list]) => [
        el("div", { className: "day" },
          el("b", { textContent: `Matchday ${matchday}` }),
          el("span", { textContent: dates(list.map((m) => m.date)) })),
        ...list.map((m) => {
          const names = [data.clubs[m.home].name, data.clubs[m.away].name];
          const labels = [`${names[0]} win`, "Draw", `${names[1]} win`];
          const pick = el("div", { className: "pick" });
          m.p.forEach((p, k) => {
            const button = el("button", { textContent: Math.round(p * 100), title: labels[k] });
            button.setAttribute("aria-label", `${names.join(" v ")}: ${labels[k]}, ${pct(p)}`);
            button.setAttribute("aria-pressed", picks[m.i] === k);
            button.addEventListener("click", () => {
              if (picks[m.i] === k) delete picks[m.i];
              else picks[m.i] = k;
              [...pick.children].forEach((b, j) => b.setAttribute("aria-pressed", picks[m.i] === j));
              run();
            });
            pick.append(button);
          });
          return el("div", { className: "match" },
            el("span", { textContent: names[0] }), pick, el("span", { textContent: names[1] }));
        }),
      ]),
    );
  }
  $("reset").addEventListener("click", () => {
    picks = {};
    matchList();
    run();
  });
  matchList();
  $("reset").disabled = !Object.keys(picks).length;
  table();
}

const group = (list) => list.reduce((map, m) => map.set(m.matchday, [...(map.get(m.matchday) ?? []), m]), new Map());

// Picks live in the address, so a scenario can be shared as a link: #108h.111d.120a
function readPicks(matches) {
  const valid = new Set(matches.map((m) => m.i));
  const found = [...location.hash.matchAll(/(\d+)([hda])/g)].filter(([, i]) => valid.has(+i));
  return Object.fromEntries(found.map(([, i, r]) => [i, "hda".indexOf(r)]));
}
function savePicks(picks) {
  const text = Object.entries(picks).map(([i, r]) => i + "hda"[r]).join(".");
  history.replaceState(null, "", text ? `#${text}` : location.pathname + location.search);
}

// --------------------------------------------------------- luck of the draw

function luckPage({ overall, clubs }) {
  const rows = [
    ["How strong the club is", overall.sd_strength],
    ["How its matches turn out", overall.sd_matches],
    ["Who it was drawn against", overall.sd_draw],
  ];
  const most = Math.max(...rows.map((r) => r[1]));
  $("swing").append(
    el("div", { className: "swing" }, ...rows.flatMap(([label, value]) => [
      el("span", { textContent: label }),
      el("div", { className: "track" },
        el("div", { className: "fill", style: `width: ${(value / most) * 82}%` }),
        el("span", { textContent: value.toFixed(1) })),
    ])),
  );
  const hardest = clubs.at(-1);
  const kindest = clubs[0];
  const ratio = (overall.sd_matches / overall.sd_draw).toFixed(1);
  $("swing-text").textContent =
    `The draw matters, but ordinary match luck matters about ${ratio} times as much. ` +
    `It can still hurt: ${hardest.name}'s opponents were harder than in ${Math.floor(100 * (1 - hardest.kinder_than))}% of possible draws, ` +
    `which cut their chance of a top-8 place from ${pct(hardest.top8_avg)} to ${pct(hardest.top8)}. ` +
    `${kindest.name} got the biggest help.`;
  $("n-draws").textContent = overall.n_draws.toLocaleString("en-GB");

  const LIMIT = 1.55;
  const x = (v) => `${((v + LIMIT) / (2 * LIMIT)) * 100}%`;
  const ticks = [-1, 0, 1];
  const signed = (v) => `${v > 0 ? "+" : v < 0 ? "−" : ""}${Math.abs(v).toFixed(1)}`;
  const axis = el("div", { className: "axis" }, ...ticks.map((t) =>
    el("span", { style: `left: ${x(t)}`, textContent: t ? signed(t).replace(".0", "") : "0" })));
  $("draw-plot").append(
    el("div", { className: "draw-row head" }, el("span"),
      el("div", {}, el("div", { className: "ends" }, el("span", { textContent: "← Harder" }), el("span", { textContent: "Kinder →" })), axis),
      el("span", { textContent: "Top 8: average → real" })),
    ...clubs.map((c) => {
      const plot = el("div", { className: "plot" },
        ...ticks.map((t) => el("i", { className: `grid ${t ? "" : "zero"}`, style: `left: ${x(t)}` })),
        el("i", { className: "range", style: `left: ${x(c.xpts_low - c.xpts_avg)}; right: calc(100% - ${x(c.xpts_high - c.xpts_avg)})` }),
        el("i", { className: `dot ${c.draw_gain >= 0 ? "kind" : "hard"}`, style: `left: ${x(c.draw_gain)}` }));
      const row = el("div", { className: "draw-row", tabIndex: 0 },
        el("span", { textContent: c.name }), plot,
        el("span", { textContent: `${pct(c.top8_avg)} → ${pct(c.top8)}` }));
      attachTip(row,
        `${c.name} (pot ${c.pot}): ${c.xpts.toFixed(1)} expected points from the real draw, ${c.xpts_avg.toFixed(1)} on average. ` +
        `Kinder than ${Math.round(c.kinder_than * 100)}% of possible draws.`);
      return row;
    }),
  );
}

// ------------------------------------------------------------------ quality

function qualityPage({ seasons, reliability, champions }) {
  const W = 420, H = 340, L = 46, B = 40, T = 10, R = 24;
  const px = (v) => L + v * (W - L - R);
  const py = (v) => H - B - v * (H - B - T);
  const ns = "http://www.w3.org/2000/svg";
  const svg = (tag, attrs, text) => {
    const node = document.createElementNS(ns, tag);
    for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
    if (text) node.textContent = text;
    return node;
  };
  const chart = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Forecast chance against how often it happened" });
  for (const t of [0, 0.25, 0.5, 0.75, 1]) {
    chart.append(
      svg("line", { x1: L, x2: W - R, y1: py(t), y2: py(t), stroke: "var(--grid)" }),
      svg("text", { x: L - 8, y: py(t) + 4, "text-anchor": "end" }, `${t * 100}%`),
      svg("text", { x: px(t), y: H - B + 18, "text-anchor": "middle" }, `${t * 100}%`),
    );
  }
  chart.append(
    svg("line", { x1: px(0), y1: py(0), x2: px(1), y2: py(1), stroke: "var(--axis)", "stroke-width": 2 }),
    svg("text", { x: px(0.5), y: H - 4, "text-anchor": "middle" }, "Chance given by the simulator"),
    svg("text", { x: L + 6, y: T + 12 }, "How often it happened"),
  );
  for (const r of reliability) {
    const dot = svg("circle", { cx: px(r.forecast), cy: py(r.happened), r: 6, fill: "var(--kind)", stroke: "var(--surface)", "stroke-width": 2 });
    const hit = svg("circle", { cx: px(r.forecast), cy: py(r.happened), r: 14, fill: "transparent", tabindex: 0 });
    attachTip(hit, `Forecast ${pct(r.forecast)} on average, happened ${pct(r.happened)} of the time (${r.n} forecasts)`);
    chart.append(dot, hit);
  }
  $("calibration").append(chart);

  const body = el("tbody");
  for (const [stage, label] of [["top8", "Finishing in the top 8"], ["top24", "Getting through (top 24)"]]) {
    body.append(el("tr", { className: "group" }, el("td", { colSpan: 4, textContent: label })));
    for (const s of seasons.filter((r) => r.stage === stage)) {
      body.append(el("tr", {},
        el("td", { textContent: `Before matchday ${s.matchday}` }),
        ...[s.model, s.matchday === 1 ? null : s.table_stays, s.same_for_all].map((v) =>
          el("td", { textContent: v === null ? "–" : v.toFixed(3) }))));
    }
  }
  $("skill").append(el("table", {},
    el("thead", {}, el("tr", {}, ...["", "Simulator", "Table stays as it is", "Same chance for all"].map((t) => el("th", { textContent: t })))),
    body));
  $("champions").textContent =
    champions.map((c) => `${c.club} won in ${c.season}, and the simulator gave them ${pct(c.before_matchday_1)} before the season.`).join(" ") +
    " Over these two seasons its winner forecasts were no better than giving every club the same chance, so read the Winner column as a rough guide.";
}

try {
  const [season, luck, quality] = await Promise.all(["season", "luck", "quality"].map(load));
  chancesPage(season);
  luckPage(luck);
  qualityPage(quality);
} catch (error) {
  $("asof").textContent = `The forecast could not be loaded (${error.message}). Start the page with "make web".`;
}
