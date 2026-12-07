import {renderReview} from "./review.js";
import {catalogueView} from "./catalog.js";
import {objectOverview, registryObjects} from "./objects.js";

const app = document.querySelector("main");
const site = "/perception/";
const splitNames = {train: "Training", val: "Validierung", test: "Test"};
const taskNames = {detect: "Objekterkennung", segment: "Instanzsegmentierung"};
const lights = {daylight: "Tageslicht", ceiling: "Deckenlicht", mixed: "Mischlicht", dim: "Schwachlicht"};
const titles = {
  "/index.html": "Filament · Ausgangskamera",
  "/calibrated/index.html": "Filament · YCB-V-Kalibrierung",
  "/targeted/index.html": "Filament · Szenen mit Ablenkungsobjekten",
  "/classic/index.html": "MuJoCo Classic",
  "/cycles_training/index.html": "Blender Cycles",
  "/initial-ycb/index.html": "YCB · erster Filament-Lauf",
  "/managed_collection/index.html": "YCB-Video und prozedurale Tischszenen",
};
const percentages = new Intl.NumberFormat("de-DE", {style: "percent", maximumFractionDigits: 1});
const numbers = new Intl.NumberFormat("de-DE", {maximumFractionDigits: 1});
const dates = new Intl.DateTimeFormat("de-DE", {dateStyle: "medium", timeStyle: "short"});
const percent = value => Number.isFinite(value) ? percentages.format(value) : "–";
const milliseconds = value => Number.isFinite(value) ? numbers.format(value) + " ms" : "–";
const date = value => Number.isFinite(Date.parse(value)) ? dates.format(new Date(value)) : "–";
const count = entry => Object.values(entry.splits).reduce((sum, value) => sum + value, 0);
const kind = entry => entry.detector ? "Realer Test" : entry.collection ? "Collection" : "Synthetisch";
const datasetType = entry => entry.collection ? "Collection" : "Dataset";
const originNames = {synthetic: "Synthetic", real: "Real-world", mixed: "Mixed"};
const title = entry => entry.detector ? "YCB-Video · " + entry.detector : titles[entry.path] ?? entry.dataset;
const datasetLink = entry => route("dataset", {report: entry.path});
const modelLink = (model, cohort) => route("model", {model: model.checkpoint_sha256, cohort});
const matchesDataset = (model, identity) => model.dataset === identity || model.source_versions.includes(identity);

function element(tag, className = "", ...children) {
  const node = document.createElement(tag);
  node.className = className;
  node.append(...children.filter(child => child != null && child !== false));
  return node;
}

function route(view, fields = {}) {
  const params = new URLSearchParams(view === "home" ? {} : {view});
  for (const [key, value] of Object.entries(fields)) if (value) params.set(key, value);
  return site + (params.size ? "?" + params : "");
}

function link(text, href, className = "") {
  const node = element("a", className, text);
  node.href = href;
  return node;
}

function button(text, callback) {
  const node = element("button", "", text);
  node.type = "button";
  node.addEventListener("click", callback);
  return node;
}

function image(path, alt) {
  const node = element("img");
  node.src = path;
  node.alt = alt;
  node.loading = "lazy";
  return node;
}

function asset(path, report) {
  const url = new URL(path, new URL(report, location.origin));
  return url.origin === location.origin ? url.pathname + url.search + url.hash : "#";
}

function select(label, options, value) {
  const field = element("select");
  for (const [key, name] of options) {
    const option = element("option", "", name);
    option.value = key;
    field.append(option);
  }
  if ([...field.options].some(option => option.value === value)) field.value = value;
  return {field, control: element("label", "", label, field)};
}

function updateQuery(fields) {
  const url = new URL(location.href);
  for (const [key, value] of Object.entries(fields)) {
    if (value) url.searchParams.set(key, value);
    else url.searchParams.delete(key);
  }
  history.replaceState(null, "", url);
}

function heading(label, name, text) {
  document.title = name + " · Perception Lab";
  return element("header", "heading", label && element("p", "eyebrow", label),
    element("h1", "", name), text && element("p", "muted", text));
}

function section(name, body, action = null) {
  return element("section", "section", element("div", "section-heading", element("h2", "", name), action), body);
}

function statistics(values) {
  return element("div", "metrics-grid", ...values.map(([label, value]) =>
    element("div", "stat", element("strong", "", String(value)), element("span", "", label))));
}

function table(columns, rows) {
  const header = element("tr", "", ...columns.map(text => {
    const cell = element("th", "", text);
    cell.scope = "col";
    return cell;
  }));
  const body = element("tbody", "", ...rows.map(values =>
    element("tr", "", ...values.map(value => element("td", "", value ?? "–")))));
  const wrapper = element("div", "table-wrap", element("table", "", element("thead", "", header), body));
  wrapper.tabIndex = 0;
  wrapper.setAttribute("role", "region");
  wrapper.setAttribute("aria-label", "Tabelle · " + columns.join(", "));
  return wrapper;
}

function facts(entries) {
  return element("dl", "facts", ...entries.flatMap(([label, value]) =>
    [element("dt", "", label), element("dd", "", ...(Array.isArray(value) ? value : [value ?? "–"]))]));
}

function empty(text) {
  return element("p", "empty muted", text);
}

async function fetchResource(path) {
  const response = await fetch(path);
  if (!response.ok) throw new Error("HTTP " + response.status + " · " + path);
  return response;
}

const dataCache = new Map();
async function reportData(path) {
  if (dataCache.has(path)) return dataCache.get(path);
  const response = await fetchResource(path);
  const markup = await response.text();
  const document = new DOMParser().parseFromString(markup, "text/html");
  const data = JSON.parse(document.querySelector('script#data[type="application/json"]').textContent);
  dataCache.set(path, data);
  return data;
}

const evaluationColumns = ["Testdatensatz / Split", "Ausgewertet", "Eingabe", "Box-mAP50–95", "Masken-mAP50–95", "CPU Median", "CPU P90"];

function testLabel(evaluation, model, entries = []) {
  const source = evaluation.test_dataset ?? (
    evaluation.cohort.startsWith("Collection") ?
      entries.find(entry => entry.collection && entry.dataset === model?.dataset)?.dataset :
      null
  );
  if (!source) return evaluation.cohort;
  const entry = entries.find(item => item.dataset === source || item.dataset.endsWith("/" + source));
  const split = splitNames[evaluation.test_split ?? "test"] ?? evaluation.test_split;
  return [entry ? title(entry) : source, split,
    evaluation.metrics.images && evaluation.metrics.images + " Bilder"].filter(Boolean).join(" · ");
}

function evaluationCells(evaluation, withLink = true) {
  const {metrics, cohort_sha256: hash} = evaluation;
  return [
    hash && withLink ? link(evaluation.cohort, route("benchmarks", {cohort: hash})) : evaluation.cohort,
    date(evaluation.evaluated_at), pixels(metrics.inference_resolution), percent(metrics.map50_95), percent(metrics.mask_map50_95),
    milliseconds(metrics.median_ms), milliseconds(metrics.p90_ms),
  ];
}

function datasetCard(entry, models) {
  const preview = link("", datasetLink(entry), "card-image");
  preview.append(image(asset(entry.preview, entry.path), "Aufnahme aus " + title(entry)));
  const related = models.filter(model => matchesDataset(model, entry.dataset)).length;
  return element("article", "card", preview, element("div", "card-body",
    element("div", "chips", element("span", "eyebrow", datasetType(entry)),
      element("span", "chip", originNames[entry.origin] ?? "Herkunft nicht erfasst")),
    element("h3", "", link(title(entry), datasetLink(entry))),
    element("p", "muted", count(entry) + " Aufnahmen · " + entry.width + " × " + entry.height + " px"),
    link("Objekte ansehen", route("objects", {report: entry.path})),
    related ? link(related + " trainierte Modelle", route("models", {dataset: entry.dataset})) : null));
}

function renderHome(entries, models, groups) {
  const synthetic = entries.find(entry => entry.path === "/index.html");
  const real = entries.find(entry => entry.detector);
  const collection = entries.find(entry => entry.collection);
  const photos = [synthetic, real].filter(Boolean).map(entry => {
    const preview = link("", datasetLink(entry));
    preview.append(image(asset(entry.preview, entry.path), "Beispielaufnahme aus " + title(entry)));
    return element("figure", "hero-photo", preview,
      element("figcaption", "", entry.detector ? "Reale Aufnahme · YCB-Video" : "Synthetische Aufnahme · Filament"));
  });
  document.title = "Perception Lab";
  return [
    element("section", "hero", element("div", "hero-copy",
      element("p", "eyebrow", "Semantic Digital Twin"),
      element("h1", "", "Perception Lab"),
      element("p", "", "Synthetische und reale Aufnahmen prüfen, trainierte Modelle auswählen und ihre Leistung auf gemeinsamen Testdaten vergleichen."),
      element("div", "actions", link("Datensätze ansehen", route("datasets"), "button primary"),
        link("Modelle vergleichen", route("benchmarks"), "button"))),
    element("div", "hero-photos", ...photos)),
    statistics([["Datensätze und Testgalerien", entries.length], ["Trainierte Modelle", models.length],
      ["Vergleichbare Testsets", groups.size]]),
    section("Datensätze und Testbilder", element("div", "grid", ...[synthetic, real, collection].filter(Boolean)
      .map(entry => datasetCard(entry, models))), link("Alle Datensätze", route("datasets"))),
    section("Experimente", element("div", "surface actions",
      link("Leistungsverlauf", route("benchmarks"), "button"),
      link("Reale Aufnahmen annotieren", route("review"), "button"),
      synthetic && link("Filament und Cycles", route("renderers", {report: synthetic.path}), "button"),
      synthetic && link("Kamera, Renderer und weitere Messungen", route("results", {report: synthetic.path}), "button"))),
  ];
}

function renderDatasets(entries, models, params) {
  const legacyKind = params.get("kind");
  const type = select("Typ", [["", "Alle Typen"], ["Dataset", "Datasets"],
    ["Collection", "Collections"]], params.get("type") || (legacyKind === "Collection" ? "Collection" : ""));
  const origin = select("Herkunft", [["", "Alle Herkünfte"], ...Object.entries(originNames),
    ["unknown", "Herkunft nicht erfasst"]], params.get("origin") ||
    ({Synthetisch: "synthetic", "Realer Test": "real"}[legacyKind] ?? ""));
  const search = element("input");
  search.type = "search";
  search.placeholder = "Name, Renderer oder Klasse";
  search.value = params.get("q") || "";
  const results = element("div");
  const status = element("p", "muted");
  status.setAttribute("aria-live", "polite");
  const refresh = () => {
    const term = search.value.toLowerCase().trim();
    const matching = entries.filter(entry => (!type.field.value || datasetType(entry) === type.field.value) &&
      (!origin.field.value || (entry.origin ?? "unknown") === origin.field.value) &&
      [title(entry), entry.dataset, entry.renderer, ...entry.classes].join(" ").toLowerCase().includes(term));
    status.textContent = matching.length + " von " + entries.length + " Datensätzen und Testgalerien";
    results.replaceChildren(matching.length ? element("div", "grid", ...matching.map(entry => datasetCard(entry, models))) :
      empty("Keine Datensätze für diese Filter."));
    updateQuery({q: search.value, kind: "", type: type.field.value, origin: origin.field.value});
  };
  search.addEventListener("input", refresh);
  for (const field of [type.field, origin.field]) field.addEventListener("change", refresh);
  refresh();
  return [
    heading("", "Datensätze", "Synthetische Szenen, reale YCB-Video-Aufnahmen und versionierte Collections."),
    element("div", "actions dataset-actions",
      link("Datensatz anlegen", route("create-dataset"), "button primary"),
      link("Collection anlegen", route("create-collection"), "button"),
      link("Dataset-Registry", route("registry"), "button")),
    element("div", "toolbar", element("label", "", "Suche", search), type.control, origin.control), status, results,
    section("Annotation", element("div", "surface actions",
      link("Dataset-Version zur Annotation öffnen", route("review"), "button"))),
  ];
}

function scoresFor(model, cohort) {
  return cohort ? model.evaluations.filter(score => score.cohort_sha256 === cohort) : model.evaluations;
}

function standardScore(model, scores) {
  return scores.find(score => score.metrics.inference_resolution &&
    score.metrics.inference_resolution === model.input_resolution) ?? scores[0];
}

function pixels(value) {
  return Number.isFinite(value) ? numbers.format(value) + " px" : "–";
}

function cohortGroups(models, entries) {
  const groups = new Map();
  for (const model of models) {
    for (const evaluation of model.evaluations) {
      const hash = evaluation.cohort_sha256;
      if (!hash) continue;
      if (!groups.has(hash)) groups.set(hash, {label: testLabel(evaluation, model, entries), rows: new Map()});
      const group = groups.get(hash);
      if (!group.rows.has(model.checkpoint_sha256)) group.rows.set(model.checkpoint_sha256, {
        model, evaluation: standardScore(model, scoresFor(model, hash)),
      });
    }
  }
  return new Map([...groups].sort(([, first], [, second]) => second.rows.size - first.rows.size));
}

function cohortOptions(groups) {
  const labels = [...groups.values()].map(group => group.label);
  return [...groups].map(([hash, group]) => [hash, labels.indexOf(group.label) === labels.lastIndexOf(group.label) ?
    group.label : group.label + " · Datenstand " + hash.slice(0, 7)]);
}

function trainingOptions(entries, models) {
  const identities = [...new Set(models.flatMap(model => [model.dataset, ...model.source_versions]))].sort();
  return [["", "Alle Trainingsdaten"], ...identities.map(identity => {
    const entry = entries.find(item => item.dataset === identity);
    return [identity, entry ? title(entry) : identity];
  })];
}

function weightsLink(model, className = "button") {
  if (!model.checkpoint) return null;
  const anchor = link("Gewichte", asset(model.checkpoint, "/models/index.html"), className);
  anchor.download = "";
  return anchor;
}

function modelCard(model, cohort, entries) {
  const scores = scoresFor(model, cohort);
  const preferred = cohort ? scores : scores.filter(score => score.cohort_sha256);
  const evaluation = standardScore(model, preferred) ?? scores[0];
  const metrics = evaluation?.metrics ?? {};
  const isMask = model.task === "segment" && Number.isFinite(metrics.mask_map50_95);
  const dataset = entries.find(entry => model.dataset === entry.dataset);
  return element("article", "card", element("div", "card-body",
    element("p", "eyebrow", taskNames[model.task] ?? model.task),
    element("h3", "", link(model.name, modelLink(model, cohort))),
    element("p", "muted", model.architecture + " · " + date(model.trained_at)),
    statistics([[isMask ? "Masken-mAP50–95" : "Box-mAP50–95", percent(isMask ? metrics.mask_map50_95 : metrics.map50_95)],
      ["CPU Median", milliseconds(metrics.median_ms)], ["CPU P90", milliseconds(metrics.p90_ms)]]),
    evaluation && element("p", "muted", "Test: ", evaluation.cohort_sha256 ?
      link(evaluation.cohort, route("benchmarks", {cohort: evaluation.cohort_sha256})) : evaluation.cohort),
    element("p", "", "Training: ", dataset ? link(title(dataset), datasetLink(dataset)) : model.dataset),
    element("div", "actions", link("Modelldetails", modelLink(model, cohort), "button"), weightsLink(model))));
}

function renderModels(entries, models, groups, params) {
  const search = element("input");
  search.type = "search";
  search.placeholder = "Modell, Architektur oder Klasse";
  search.value = params.get("q") || "";
  const training = select("Trainingsdaten", trainingOptions(entries, models), params.get("dataset"));
  const task = select("Aufgabe", [["", "Alle Aufgaben"], ...[...new Set(models.map(model => model.task))]
    .map(value => [value, taskNames[value] ?? value])], params.get("task"));
  const cohort = select("Testdatensatz / Split", [["", "Alle Auswertungen"], ...cohortOptions(groups)], params.get("cohort"));
  const ordering = select("Sortierung", [["recent", "Zuletzt trainiert"], ["accuracy", "Box-mAP50–95"],
    ["speed", "CPU-Median"]], params.get("order"));
  const result = element("div");
  const status = element("p", "muted");
  status.setAttribute("aria-live", "polite");
  const refresh = () => {
    const identity = training.field.value;
    const hash = cohort.field.value;
    const term = search.value.trim().toLowerCase();
    const rank = model => standardScore(model, scoresFor(model, hash))?.metrics;
    ordering.field.options[1].disabled = !hash;
    ordering.field.options[2].disabled = !hash;
    if (!hash) ordering.field.value = "recent";
    const matching = models.filter(model => (!identity || matchesDataset(model, identity)) &&
      (!task.field.value || model.task === task.field.value) && (!hash || scoresFor(model, hash).length) &&
      [model.name, model.architecture, model.dataset, ...model.classes, ...model.source_versions].join(" ").toLowerCase().includes(term));
    if (ordering.field.value === "accuracy") matching.sort((a, b) => (rank(b)?.map50_95 ?? -1) - (rank(a)?.map50_95 ?? -1));
    if (ordering.field.value === "speed") matching.sort((a, b) =>
      (rank(a)?.median_ms ?? Number.MAX_VALUE) - (rank(b)?.median_ms ?? Number.MAX_VALUE));
    status.textContent = matching.length + " von " + models.length + " Modellen" +
      (hash ? "" : " · Wähle ein Testset zum Sortieren nach AP oder Latenz.");
    result.replaceChildren(matching.length ? element("div", "grid", ...matching.map(model => modelCard(model, hash, entries))) :
      empty("Keine Modelle für diese Filter."));
    updateQuery({q: search.value, dataset: identity, task: task.field.value, cohort: hash,
      order: ordering.field.value === "recent" ? "" : ordering.field.value});
  };
  for (const field of [search, training.field, task.field, cohort.field, ordering.field]) field.addEventListener("input", refresh);
  refresh();
  return [
    heading("", "Modellkatalog", "Checkpoints nach Trainingsdaten und Aufgabe finden. Genauigkeit und Inferenzzeit auf denselben Testbildern vergleichen."),
    element("div", "toolbar", element("label", "", "Suche", search), training.control, task.control, cohort.control, ordering.control),
    status, result,
  ];
}

function reviewMatches(entry, review, models) {
  if (review.checkpoint_sha256) return models.filter(model => model.checkpoint_sha256 === review.checkpoint_sha256);
  const keys = ["images", "map50_95", "map50", "precision", "recall"];
  return models.filter(model => model.architecture.toLowerCase().includes(entry.detector.toLowerCase()) &&
    model.evaluations.some(evaluation => evaluation.cohort_sha256 &&
      keys.every(key => evaluation.metrics[key] === review.scores[key])));
}

function matchingReview(model, evaluation, reports) {
  if (!evaluation.cohort_sha256) return null;
  return reports.find(({entry, data}) =>
    (!data.real_review.cohort_sha256 || data.real_review.cohort_sha256 === evaluation.cohort_sha256) &&
    reviewMatches(entry, data.real_review, [model]).length &&
    (!evaluation.metrics.inference_resolution || !data.real_review.inference_resolution ||
      data.real_review.inference_resolution === evaluation.metrics.inference_resolution) &&
    data.real_review.scores.images === evaluation.metrics.images &&
    data.real_review.scores.map50_95 === evaluation.metrics.map50_95)?.entry;
}

function renderModel(entries, model, reports, params) {
  const sources = entries.filter(entry => model.dataset === entry.dataset);
  const versions = model.source_versions.map(identity => link(identity, route("models", {dataset: identity})));
  const scores = scoresFor(model, params.get("cohort"));
  const chosen = standardScore(model, scores.filter(score => score.cohort_sha256)) ?? scores[0] ?? model.evaluations[0];
  const metrics = chosen?.metrics ?? {};
  const history = model.evaluations.map(evaluation => {
    const gallery = matchingReview(model, evaluation, reports);
    return [...evaluationCells(evaluation), gallery && link("Testbilder", datasetLink(gallery))];
  });
  const gallery = chosen && matchingReview(model, chosen, reports);
  const hasMask = model.task === "segment" && Number.isFinite(metrics.mask_map50_95);
  return [
    link("Alle Modelle", route("models", {cohort: params.get("cohort")}), "breadcrumb"),
    heading(taskNames[model.task] ?? model.task, model.name, model.architecture + " · Trainiert am " + date(model.trained_at)),
    chosen && element("p", "muted", "Angezeigte Messung: " + chosen.cohort + " · " + date(chosen.evaluated_at)),
    statistics([[hasMask ? "Masken-mAP50–95" : "Box-mAP50–95", percent(hasMask ? metrics.mask_map50_95 : metrics.map50_95)],
      ["CPU Median", milliseconds(metrics.median_ms)], ["CPU P90", milliseconds(metrics.p90_ms)]]),
    element("div", "actions", weightsLink(model, "button primary"),
      gallery && link("Reale Vorhersagen ansehen", datasetLink(gallery), "button"),
      chosen?.cohort_sha256 && link("Auf diesem Testset vergleichen", route("benchmarks", {cohort: chosen.cohort_sha256}), "button")),
    section("Trainingsgrundlage", element("div", "surface", facts([
      ["Datensatz oder Collection", sources.length ? sources.map(entry => link(title(entry), datasetLink(entry))) : model.dataset],
      ["Zusammensetzung", model.training_data], ["Registrierte Quellversionen", versions.length ? versions : null],
      ["Eingangsgröße beim Training", pixels(model.input_resolution)],
      ["Datensatzrevision", model.dataset_revision], ["Klassen", model.classes.join(", ")],
      ["Checkpoint SHA-256", model.checkpoint_sha256],
    ]))),
    section("Auswertungsverlauf", history.length ? element("div", "surface",
      table([...evaluationColumns, "Bilder"], history)) : empty("Für diesen Checkpoint liegt noch keine Auswertung vor.")),
  ];
}

function chart(series) {
  const canvas = element("canvas", "chart");
  canvas.setAttribute("role", "img");
  canvas.setAttribute("aria-label", "Box-mAP50–95 über die Trainingszeit. Die Werte stehen in der Tabelle darunter.");
  const points = series.filter(({evaluation}) => Number.isFinite(evaluation.metrics.map50_95))
    .sort((a, b) => Date.parse(a.model.trained_at) - Date.parse(b.model.trained_at));
  if (!points.length) return empty("Für diese Kohorte liegen keine Box-mAP-Werte vor.");
  const draw = () => {
    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    if (!width || !height) return;
    const ratio = window.devicePixelRatio || 1;
    canvas.width = width * ratio;
    canvas.height = height * ratio;
    const context = canvas.getContext("2d");
    context.scale(ratio, ratio);
    const first = Date.parse(points[0].model.trained_at);
    const last = Date.parse(points.at(-1).model.trained_at);
    const x = time => 48 + (width - 63) * (last === first ? .5 : (time - first) / (last - first));
    const y = value => 12 + (height - 43) * (1 - value);
    context.font = "12px system-ui";
    for (const step of [0, .25, .5, .75, 1]) {
      context.fillStyle = "#4c636d";
      context.fillText(percent(step), 0, y(step) + 4);
      context.strokeStyle = "#d3dfe2";
      context.beginPath();
      context.moveTo(48, y(step));
      context.lineTo(width, y(step));
      context.stroke();
    }
    const shortDate = new Intl.DateTimeFormat("de-DE", {dateStyle: "short"});
    context.fillText(shortDate.format(first), 48, height - 8);
    if (last !== first) {
      context.textAlign = "right";
      context.fillText(shortDate.format(last), width, height - 8);
    }
    context.strokeStyle = "#006659";
    context.lineWidth = 2;
    context.beginPath();
    for (const [index, {model, evaluation}] of points.entries()) {
      const px = x(Date.parse(model.trained_at));
      const py = y(evaluation.metrics.map50_95);
      if (index) context.lineTo(px, py);
      else context.moveTo(px, py);
    }
    context.stroke();
    context.fillStyle = "#006659";
    for (const {model, evaluation} of points) {
      context.beginPath();
      context.arc(x(Date.parse(model.trained_at)), y(evaluation.metrics.map50_95), 5, 0, 2 * Math.PI);
      context.fill();
    }
  };
  if (chartObserver) chartObserver.disconnect();
  chartObserver = new ResizeObserver(draw);
  chartObserver.observe(canvas);
  return canvas;
}

function renderBenchmarks(entries, models, groups, reports, params) {
  const introduction = heading("", "Benchmarks",
    "Wähle einen Testdatensatz oder eine Collection und ihren Split. Der direkte Vergleich verwendet dieselben Bilder, Labels und dieselbe Auswertungsmethode. Die Trainingsdaten kannst du unabhängig filtern.");
  if (!groups.size) return [introduction, empty("Noch keine direkt vergleichbaren Messungen für ein gemeinsames Testset.")];
  const cohort = select("Getestet auf", cohortOptions(groups), params.get("cohort"));
  const training = select("Trainingsdaten", trainingOptions(entries, models), params.get("dataset"));
  const ordering = select("Tabellensortierung", [["accuracy", "Box-mAP50–95"], ["speed", "CPU-Median"],
    ["recent", "Zuletzt trainiert"]], params.get("order"));
  const results = element("div");
  const compareLink = link("Zum direkten Modellvergleich", "#modellvergleich");
  function refresh() {
    const identity = training.field.value;
    for (const option of cohort.field.options) {
      option.disabled = Boolean(identity) && ![...groups.get(option.value).rows.values()]
        .some(({model}) => matchesDataset(model, identity));
    }
    if (!cohort.field.value || cohort.field.selectedOptions[0]?.disabled) {
      cohort.field.value = [...cohort.field.options].find(option => !option.disabled)?.value ?? "";
    }
    const hash = cohort.field.value;
    updateQuery({cohort: hash, dataset: identity, order: ordering.field.value === "accuracy" ? "" : ordering.field.value});
    if (!hash) {
      if (chartObserver) chartObserver.disconnect();
      compareLink.hidden = true;
      results.replaceChildren(empty("Für diese Trainingsdaten liegt noch keine Messung auf einem gemeinsamen Testset vor."),
        link("Trainierte Modelle", route("models", {dataset: identity})));
      return;
    }
    const {rows, label} = groups.get(hash);
    const scores = [...rows.values()].filter(({model}) => !identity || matchesDataset(model, identity));
    compareLink.hidden = scores.length < 2;
    const median = item => item.evaluation.metrics.median_ms ?? Number.MAX_VALUE;
    const ap = item => item.evaluation.metrics.map50_95 ?? -1;
    if (ordering.field.value === "speed") scores.sort((a, b) => median(a) - median(b));
    else if (ordering.field.value === "recent") scores.sort((a, b) => b.model.trained_at.localeCompare(a.model.trained_at));
    else scores.sort((a, b) => ap(b) - ap(a));
    const tableRows = scores.map(({model, evaluation}) => {
      const {metrics} = evaluation;
      const gallery = matchingReview(model, evaluation, reports);
      return [link(model.name, modelLink(model, hash)), date(model.trained_at),
        percent(metrics.map50_95), percent(metrics.map50), percent(metrics.precision), percent(metrics.recall),
        milliseconds(metrics.median_ms), milliseconds(metrics.p90_ms), gallery && link("Vorhersagen", datasetLink(gallery))];
    });
    results.replaceChildren(element("div", "surface", element("h2", "", "Verlauf nach Trainingsdatum"),
      element("p", "muted", label + " · " + scores.length + " Modelle · je Modell bevorzugt die Auswertung in Trainingsgröße"),
      chart(scores)),
      section("Ergebnisse auf diesem Testset", element("div", "surface", table(
        ["Modell", "Trainiert", "Box-mAP50–95", "Box-mAP50", "Precision", "Recall", "CPU Median", "CPU P90", "Bilder"], tableRows)),
        link("Hier getestete Modelle", route("models", {cohort: hash, dataset: identity}))),
      compareModels(scores, hash, reports));
  }
  cohort.field.addEventListener("change", refresh);
  training.field.addEventListener("change", refresh);
  ordering.field.addEventListener("change", refresh);
  refresh();
  return [introduction, element("div", "toolbar", training.control, cohort.control, ordering.control),
    element("p", "section-jump", compareLink), results,
    section("Weitere Experimente", element("div", "surface actions",
      ...entries.filter(entry => entry.path === "/index.html").flatMap(entry => [
        link("Kamera, Auflösung und Renderer", route("results", {report: entry.path}), "button"),
        link("Filament und Cycles im Bildvergleich", route("renderers", {report: entry.path}), "button"),
      ])))];
}

function compareModels(scores, cohort, reports) {
  if (scores.length < 2) return null;
  const highest = [...scores].sort((a, b) => (b.evaluation.metrics.map50_95 ?? -1) - (a.evaluation.metrics.map50_95 ?? -1))[0];
  const fastest = [...scores].filter(item => item !== highest).sort((a, b) =>
    (a.evaluation.metrics.median_ms ?? Infinity) - (b.evaluation.metrics.median_ms ?? Infinity))[0];
  const available = scores.map(({model}) => [model.checkpoint_sha256, model.name]);
  const fields = ["modell1", "modell2", "modell3"];
  const params = new URLSearchParams(location.search);
  const controls = [highest.model.checkpoint_sha256, fastest.model.checkpoint_sha256, ""].map((fallback, index) =>
    select("Modell " + (index + 1), [["", "Keine Auswahl"], ...available], params.get(fields[index]) ?? fallback));
  const summaries = element("div", "comparison-grid");
  function show() {
    const selected = [...new Set(controls.map(({field}) => field.value).filter(Boolean))];
    summaries.replaceChildren(...selected.map(key => {
      const {model, evaluation} = scores.find(item => item.model.checkpoint_sha256 === key);
      const gallery = matchingReview(model, evaluation, reports);
      const {metrics} = evaluation;
      return element("article", "card card-body", element("h3", "", link(model.name, modelLink(model, cohort))),
        facts([
          ["Box-mAP50–95", percent(metrics.map50_95)], ["CPU Median", milliseconds(metrics.median_ms)],
          ["CPU P90", milliseconds(metrics.p90_ms)], ["Trainings-Eingabe", pixels(model.input_resolution)],
          ["Inferenz-Eingabe", pixels(metrics.inference_resolution ?? gallery?.inference_resolution)],
        ]),
        element("div", "actions", gallery && link("Testbilder", datasetLink(gallery), "button"), weightsLink(model)));
    }));
    if (!selected.length) summaries.append(empty("Wähle mindestens ein Modell zum Vergleich."));
  }
  for (const {field} of controls) field.addEventListener("change", () => {
    updateQuery(Object.fromEntries(controls.map(({field: item}, index) => [fields[index], item.value])));
    show();
  });
  show();
  const comparison = section("Modelle nebeneinander", element("div", "",
    element("div", "toolbar", ...controls.map(item => item.control)), summaries));
  comparison.id = "modellvergleich";
  return comparison;
}

const exportFiles = {
  experiment: ["Experimentkonfiguration", "experiment.yaml"],
  "collection-lock": ["Collection-Lock · Versionen und Splits", "collection-lock.json"],
  "error-analysis": ["Fehlalarm-Analyse", "detection-errors-development.json"],
  coco: ["COCO-Testannotation", "coco/annotations/instances_test.json"],
  bop: ["BOP-Testposen", "bop/test/000001/scene_gt.json"],
};

function galleryTabs(entry, data, related) {
  return element("nav", "actions",
    link("Aufnahmen", datasetLink(entry), "button"),
    link("Objekte ansehen", route("objects", {report: entry.path}), "button"),
    link("Ergebnisse und Dateien", route("results", {report: entry.path}), "button"),
    related.length ? link("Trainierte Modelle (" + related.length + ")", route("models", {dataset: entry.dataset}), "button") : null,
    related.some(model => model.evaluations.some(score => score.cohort_sha256)) ?
      link("Leistungsverlauf", route("benchmarks", {dataset: entry.dataset}), "button") : null,
    data.cycles?.length ? link("Filament und Cycles", route("renderers", {report: entry.path}), "button") : null);
}

function drawBox(box, prediction, width, height, manifest, palette) {
  const mark = element("div", prediction ? "box prediction" : "box",
    element("span", "", (manifest.classes[box.category] ?? String(box.category)) +
      (prediction ? " " + percent(box.confidence) : "")));
  mark.style.color = palette[box.category] ?? "#ffd16a";
  mark.style.left = 100 * box.left / width + "%";
  mark.style.top = 100 * box.top / height + "%";
  mark.style.width = 100 * (box.right - box.left) / width + "%";
  mark.style.height = 100 * (box.bottom - box.top) / height + "%";
  return mark;
}

function picture(record, entry, data, mode, overlay) {
  const {manifest, palette, predictions} = data;
  const boxes = record.boxes ?? [];
  const path = asset(mode === "rgb" ? record.image : record["preview_" + mode], entry.path);
  const description = boxes.map(box => manifest.classes[box.category]).filter(Boolean).join(", ");
  const preview = link("", path, "photo");
  preview.append(image(path, description ? "Aufnahme mit " + description : "Aufnahme aus " + title(entry)));
  preview.target = "_blank";
  preview.rel = "noopener";
  const width = record.width ?? entry.width;
  const height = record.height ?? entry.height;
  if (mode === "rgb" && ["truth", "both"].includes(overlay)) {
    preview.append(...boxes.map(box => drawBox(box, false, width, height, manifest, palette)));
  }
  if (mode === "rgb" && ["prediction", "both"].includes(overlay)) {
    preview.append(...(predictions?.[record.image] ?? []).map(box => drawBox(box, true, width, height, manifest, palette)));
  }
  return element("article", "card", preview, element("div", "caption",
    element("strong", "", record.image.split("/").at(-1)),
    record.lighting && element("small", "", lights[record.lighting] ?? record.lighting),
    record.depth && link("Tiefe (PNG)", asset(record.depth, entry.path)),
    record.mask && link("Maske (PNG)", asset(record.mask, entry.path))));
}

function renderGallery(entry, data, models, entries, params) {
  const {manifest, predictions = {}, real_review: review} = data;
  const records = manifest.records;
  const related = models.filter(model => matchesDataset(model, entry.dataset));
  const assessed = review ? reviewMatches(entry, review, models) : [];
  const paired = review ? entries.filter(item => item.detector && item.path !== entry.path &&
    (entry.cohort ? item.cohort === entry.cohort : item.renderer === entry.renderer)) : [];
  const split = select("Split", Object.entries(splitNames).filter(([key]) => entry.splits[key]).map(([key, name]) =>
    [key, name + " · " + entry.splits[key]]), params.get("split"));
  const mode = select("Bildkanal", [["rgb", "RGB"], ...[["depth", "Tiefe"], ["mask", "Instanzmaske"]]
    .filter(([key]) => records.some(record => record["preview_" + key]))], params.get("channel"));
  const light = select("Beleuchtung", [["", "Alle Profile"], ...[...new Set(records.map(record => record.lighting).filter(Boolean))]
    .map(value => [value, lights[value] ?? value])], params.get("light"));
  const category = select("Klasse", [["", "Alle Klassen"], ...manifest.classes.map((name, index) => [String(index), name])], params.get("class"));
  const overlay = select("Überlagerung", [["truth", "Referenzboxen"], ["prediction", "Vorhersageboxen"], ["both", "Referenz und Vorhersage"],
    ["none", "Keine Boxen"]], params.get("boxes") || (review ? "both" : "truth"));
  const output = element("div", "gallery");
  const amount = element("p", "muted");
  amount.setAttribute("aria-live", "polite");
  const alternates = paired.map(item => link("Dieselben Bilder mit " + item.detector, datasetLink(item), "button"));
  const pageSize = 24;
  let page = Math.max(0, Math.floor(Number(params.get("page")) || 1) - 1);
  const previous = button("Zurück", () => { page--; refresh(); });
  const next = button("Weiter", () => { page++; refresh(); });
  const pageLabel = element("span", "muted");
  function refresh() {
    const available = records.filter(record => record.split === split.field.value);
    const hasPredictions = available.some(record => (predictions[record.image] ?? []).length);
    for (const option of overlay.field.options) {
      option.disabled = !hasPredictions && ["both", "prediction"].includes(option.value);
    }
    if (overlay.field.selectedOptions[0].disabled) overlay.field.value = "truth";
    overlay.field.disabled = mode.field.value !== "rgb";
    const matching = available.filter(record =>
      (!light.field.value || record.lighting === light.field.value) &&
      (!category.field.value || (record.boxes ?? []).some(box => String(box.category) === category.field.value)) &&
      (mode.field.value === "rgb" || record["preview_" + mode.field.value]));
    const pages = Math.ceil(matching.length / pageSize);
    page = Math.max(0, Math.min(page, pages - 1));
    previous.disabled = page === 0;
    next.disabled = page + 1 >= pages;
    pageLabel.textContent = pages ? "Seite " + (page + 1) + " von " + pages : "";
    const start = page * pageSize;
    amount.textContent = matching.length ? (start + 1) + "–" + Math.min(start + pageSize, matching.length) +
      " von " + matching.length + " Aufnahmen" : "Keine Aufnahmen für diese Filter.";
    const filters = {split: split.field.value, channel: mode.field.value === "rgb" ? "" : mode.field.value,
      light: light.field.value, class: category.field.value, boxes: overlay.field.value, page: page ? page + 1 : ""};
    updateQuery(filters);
    alternates.forEach((alternate, index) => {
      alternate.href = route("dataset", {report: paired[index].path, ...filters});
    });
    output.replaceChildren(...matching.slice(start, start + pageSize)
      .map(record => picture(record, entry, data, mode.field.value, overlay.field.value)));
  }
  for (const {field} of [split, mode, light, category, overlay]) {
    field.addEventListener("change", () => { page = 0; refresh(); });
  }
  refresh();
  return [
    link("Alle Datensätze", route("datasets"), "breadcrumb"),
    heading(kind(entry), title(entry), entry.renderer + " · " + count(entry) + " Aufnahmen · " + entry.width + " × " + entry.height + " px"),
    galleryTabs(entry, data, related),
    section("Aufnahmen", element("div", "",
      review && element("p", "muted", review.model + " · Gestrichelt: Vorhersagen ab 25 % Konfidenz. Durchgezogen: YCB-Video-Referenz."),
      element("div", "chips", ...manifest.classes.map((name, index) => {
        const chip = element("span", "chip", name);
        chip.style.borderBottom = "3px solid " + (data.palette[index] ?? "#a5b8bd");
        return chip;
      })),
      element("div", "toolbar", split.control, mode.field.options.length > 1 && mode.control,
        light.field.options.length > 1 && light.control, category.control, overlay.control),
      amount, output, element("div", "pager", previous, pageLabel, next)),
      review ? element("div", "actions", ...assessed.map(model => link("Modelldetails", modelLink(model, review.cohort_sha256), "button")), ...alternates) : null),
  ];
}

const studyNames = {
  primary: "Validierung und Test",
  segmentation: "YOLO · Instanzsegmentierung",
  "mask-rcnn": "Mask R-CNN",
  pose: "6D-Pose · synthetische Bilder",
  "pose-real": "6D-Pose · reale Bilder",
  robokudo: "RoboKudo",
  classic: "MuJoCo Classic · ursprünglicher Vergleich",
  "pure-shared": "Filament · Ausgangskamera",
  "half-domain": "Filament · 120 Trainingsbilder",
  "mixed-domain": "YOLO · bisheriges gemischtes Training",
  "real-only-domain": "YOLO · nur reale Trainingsbilder",
  "optics-domain": "Filament · nur Intrinsiken angepasst",
  "targeted-domain": "Filament · Bildausschnitte und Ablenkungsobjekte",
  "targeted-mixed-domain": "YOLO · verbessertes gemischtes Training",
  "rfdetr-domain": "RF-DETR Nano · verbessertes gemischtes Training",
  "cycles-domain": "Blender Cycles · gleiche Posen und Kamera",
  "classic-shared-domain": "MuJoCo Classic · gleiche Posen und Kamera",
};

const testNames = {
  synthetic_test: "Synthetischer Test",
  real_ycbv_bop19: "YCB-Video BOP19",
  collection_test: "Collection · Test",
  synthetic_test_shared_classes: "Synthetischer Test · gemeinsame Klassen",
};

const scoreColumns = ["Test", "Bilder", "Box-mAP50–95", "Masken-mAP50–95", "Box-mAP50", "Precision", "Recall", "CPU Median", "CPU P90"];
const scoreCells = (label, score) => [
  label, score.images == null ? "–" : String(score.images), percent(score.map50_95), percent(score.mask_map50_95),
  percent(score.map50), percent(score.precision), percent(score.recall),
  milliseconds(score.inference_latency?.median_ms), milliseconds(score.inference_latency?.p90_ms),
];

function studyDetails(key, study, entry) {
  const tests = Object.entries(study.splits ?? {}).map(([split, score]) => [splitNames[split] ?? split, score]);
  for (const [source, label] of Object.entries(testNames)) if (study[source]) tests.push([label, study[source]]);
  for (const [light, score] of Object.entries(study.by_light ?? {})) tests.push([lights[light] ?? light, score]);
  const pose = Number.isFinite(study.mssd_recall) && table(["Bilder", "Ziele", "Posen", "MSSD Recall", "MSPD Recall"],
    [[String(study.images), String(study.targets), String(study.estimated), percent(study.mssd_recall), percent(study.mspd_recall)]]);
  const perClass = tests.flatMap(([label, scores]) => Object.entries(scores.by_class ?? {}).map(([category, score]) =>
    [label, category, percent(score.map50), percent(score.map50_95)]));
  const filename = key === "primary" ? "metrics.json" : "metrics-" + key + ".json";
  return element("details", "surface", element("summary", "", studyNames[key] ?? key), pose,
    tests.length ? table(scoreColumns, tests.map(([label, score]) => scoreCells(label, score))) : null,
    perClass.length ? element("details", "", element("summary", "", "Metriken pro Klasse"),
      table(["Test", "Klasse", "Box-mAP50", "Box-mAP50–95"], perClass)) : null,
    element("div", "actions", link("Messdaten (JSON)", asset(filename, entry.path)),
      study.checkpoint && link("Checkpoints", route("models", {dataset: entry.dataset}))));
}

function cameraResults(results, entries) {
  const original = results?.["pure-shared"]?.real_ycbv_bop19;
  const calibrated = results?.["optics-domain"]?.real_ycbv_bop19;
  if (!original || !calibrated) return null;
  const camera = entries.find(entry => entry.path === "/calibrated/index.html");
  const delta = 100 * (calibrated.map50_95 - original.map50_95);
  return section("Kamera und Auflösung", element("div", "surface",
    element("p", "", "Die synthetischen Filament-Varianten und YCB-Video haben dieselbe Bildgröße von 640 × 480 Pixeln. Der Versuch variiert nur die Kameraintrinsiken. Ein isolierter Effekt der Auflösung wurde in diesem Vergleich nicht gemessen."),
    statistics([["Ausgangskamera", percent(original.map50_95)], ["YCB-V-Intrinsiken", percent(calibrated.map50_95)],
      ["Unterschied in Prozentpunkten", (delta >= 0 ? "+" : "") + numbers.format(delta)]]),
    element("p", "muted", "Box-mAP50–95 auf " + calibrated.images + " realen Holdout-Bildern."),
    camera && link("Aufnahmen mit YCB-V-Intrinsiken", datasetLink(camera))));
}

function inputSizeResults(study, entry, models) {
  if (!study?.rows.length) return null;
  const [reference] = study.rows;
  const tests = study.rows.map(row => {
    const model = models.find(item => item.checkpoint_sha256 === row.checkpoint_sha256);
    const delta = 100 * (row.test.map50_95 - reference.test.map50_95);
    return [
      model ? link(pixels(row.trained_size), modelLink(model, row.test.cohort_sha256)) : pixels(row.trained_size),
      pixels(row.inference_size), percent(row.test.map50_95),
      (delta > 0 ? "+" : "") + numbers.format(delta) + " pp",
      milliseconds(row.test.inference_latency?.median_ms), milliseconds(row.test.inference_latency?.p90_ms),
    ];
  });
  return section("Modelleingangsgröße", element("div", "surface",
    element("p", "", "YOLO26n auf " + reference.test.images + " identischen realen Testbildern. Beide Trainingsläufe verwenden " +
      study.training_images + " identische Trainingsbilder und " + study.epochs + " Epochen. Die gespeicherten Bilder bleiben " +
      study.stored_width + " × " + study.stored_height + " px."),
    table(["Training", "Inferenz", "Box-mAP50–95", "Δ zu 416/416", "CPU Median", "CPU P90"], tests),
    element("p", "muted", "Vergleiche Zeilen mit gleicher Trainingsgröße für den reinen Inferenz-Effekt. Bei gleicher Inferenzgröße zeigt die Differenz den Effekt des Trainings mit größerer Eingabe."),
    link("Messdaten (JSON)", asset("metrics-input-size.json", entry.path))));
}

async function collectionSources(entry) {
  const response = await fetchResource(asset("collection-lock.json", entry.path));
  const {images} = await response.json();
  const sources = new Map();
  for (const item of images) {
    if (!sources.has(item.version)) sources.set(item.version, {splits: {}, statuses: new Set()});
    const {splits, statuses} = sources.get(item.version);
    splits[item.split] = (splits[item.split] ?? 0) + 1;
    statuses.add(item.annotation_status);
  }
  return section("Versionierte Quellen", element("div", "surface",
    table(["Version", "Training", "Validierung", "Test", "Annotationsstatus", "Annotation"], [...sources].map(([version, {splits, statuses}]) => [
      splits.train ? link(version, route("models", {dataset: version})) : version,
      ...["train", "val", "test"].map(split => String(splits[split] ?? 0)),
      [...statuses].filter(Boolean).join(", "),
      [...statuses].some(status => status !== "simulation_ground_truth") &&
        link("Aufnahmen öffnen", route("review", {dataset: version, filter: "all"})),
    ]))));
}

async function renderResults(entry, data, models, entries) {
  const related = models.filter(model => matchesDataset(model, entry.dataset));
  const {real_review: review, results = {}, metrics, exports = {}} = data;
  const studies = [...(metrics ? [["primary", metrics]] : []), ...Object.entries(results)];
  const files = Object.entries(exportFiles).filter(([key]) => exports[key]);
  const source = entry.collection ? await collectionSources(entry) : null;
  const matches = review ? reviewMatches(entry, review, models) : [];
  const latency = review?.scores.inference_latency;
  const overview = review && element("div", "surface",
    table(scoreColumns, [scoreCells(review.detector, review.scores)]),
    latency && element("p", "muted", "CPU · " + latency.threads + " Threads · " + latency.warmup_images + " Warm-up-Bilder"),
    table(["Klasse", "Box-mAP50", "Box-mAP50–95"], Object.entries(review.scores.by_class ?? {})
      .map(([category, scores]) => [category, percent(scores.map50), percent(scores.map50_95)])),
    element("div", "actions", ...matches.map(model => link("Modelldetails", modelLink(model), "button"))));
  return [
    link("Alle Datensätze", route("datasets"), "breadcrumb"),
    heading(kind(entry), title(entry), "Messungen, Quellen und Downloads"),
    galleryTabs(entry, data, related), source,
    cameraResults(results, entries),
    inputSizeResults(data.input_size_study, entry, models),
    (overview || studies.length) ? section("Auswertungen", overview ?? element("div", "",
      ...studies.map(([key, study]) => studyDetails(key, study, entry)))) : null,
    (files.length || entry.object_registry) ? section("Dateien und Objektmodelle", element("div", "surface actions",
      ...files.map(([, [label, path]]) => link(label, asset(path, entry.path), "button")),
      entry.object_registry ? link("Objektregister", asset("object_registry.json", entry.path), "button") : null)) : null,
    !overview && !studies.length && !files.length && !source ? empty("Für diesen Datensatz sind noch keine Auswertungen oder Exporte verlinkt.") : null,
  ];
}

function renderRenderers(entry, data, models, entries) {
  const pairs = data.cycles ?? [];
  const targets = entries.filter(item => ["/cycles_training/index.html", "/classic/index.html"].includes(item.path));
  const related = models.filter(model => matchesDataset(model, entry.dataset));
  const names = [["Filament", "pure-shared"], ["Classic", "classic-shared-domain"], ["Cycles", "cycles-domain"]];
  const metrics = names.flatMap(([label, key]) => {
    const score = data.results?.[key]?.real_ycbv_bop19;
    return score ? [scoreCells(label, score)] : [];
  });
  return [
    link("Alle Datensätze", route("datasets"), "breadcrumb"),
    heading("Renderer-Vergleich", "Filament und Cycles",
      "MuJoCo Filament und Blender Cycles zeigen hier dieselben Objektposen und Kameras. Beleuchtung und Materialdarstellung variieren zwischen den Renderern."),
    galleryTabs(entry, data, related),
    section("Gepaarte Aufnahmen", pairs.length ? element("div", "grid", ...pairs.map(frame =>
      element("article", "card card-body", element("h3", "", lights[frame.lighting] ?? frame.lighting ?? "Renderpaar"),
        element("div", "pair", ...[["Filament", frame.source], ["Cycles", frame.image]].map(([label, relative]) => {
          const path = asset(relative, entry.path);
          const anchor = link("", path);
          anchor.append(image(path, label + " · " + (lights[frame.lighting] ?? frame.lighting)),
            element("span", "", label));
          return anchor;
        }))))) : empty("Keine gepaarten Renderings für diesen Datensatz.")),
    metrics.length ? section("Messung auf realen Testbildern", element("div", "surface", table(scoreColumns, metrics))) : null,
    targets.length ? section("Trainingsdatensätze", element("div", "grid", ...targets.map(target => datasetCard(target, models)))) : null,
  ];
}

function readCatalogue() {
  return Promise.all([
    fetch(site + "datasets.json", {cache: "no-store"}).then(response => {
      if (!response.ok) throw new Error("HTTP " + response.status);
      return response.json();
    }).then(restoreCollectionOrigins),
    reportData("/models/index.html"),
  ]);
}
async function restoreCollectionOrigins(entries) {
  const legacy = entries.filter(entry => entry.collection && !entry.origin && entry.source_versions?.length);
  if (!legacy.length) return entries;
  try {
    const response = await fetchResource("/api/catalogue");
    const {datasets} = await response.json();
    const byVersion = new Map(datasets.map(dataset => [dataset.key, dataset.origin]));
    for (const entry of legacy) {
      const origins = new Set(entry.source_versions.map(version => byVersion.get(version)));
      if (!origins.has(undefined)) entry.origin = origins.size > 1 ? "mixed" : [...origins][0];
    }
  } catch {
    // Older reports remain accessible when their registry is offline.
  }
  return entries;
}
let dataReady = readCatalogue();
let viewNumber = 0;
let chartObserver;

async function render(focus = false) {
  const current = ++viewNumber;
  const params = new URLSearchParams(location.search);
  const view = params.get("view") || "home";
  const active = {dataset: "datasets", model: "models", results: "datasets", renderers: "benchmarks",
    registry: "datasets", objects: "datasets", "registry-objects": "datasets", "create-dataset": "datasets",
    "create-collection": "datasets"}[view] ?? view;
  for (const item of document.querySelectorAll("[data-nav]")) {
    if (item.dataset.nav === active) item.setAttribute("aria-current", "page");
    else item.removeAttribute("aria-current");
  }
  if (chartObserver) chartObserver.disconnect();
  const loading = element("p", "muted", "Ansicht wird geladen …");
  loading.setAttribute("role", "status");
  app.replaceChildren(loading);
  try {
    const [entries, models] = await dataReady;
    if (current !== viewNumber) return;
    const groups = cohortGroups(models, entries);
    const entry = entries.find(item => item.path === (params.get("report") || "/index.html"));
    const model = models.find(item => item.checkpoint_sha256 === params.get("model"));
    let nodes;
    if (view === "home") nodes = renderHome(entries, models, groups);
    else if (view === "datasets") nodes = renderDatasets(entries, models, params);
    else if (view === "models") nodes = renderModels(entries, models, groups, params);
    else if (view === "registry-objects") nodes = await registryObjects({
      key: params.get("dataset"), ui: {element, heading, section, empty, link, route, image},
    });
    else if (["registry", "create-dataset", "create-collection"].includes(view)) nodes = await catalogueView({
      view, ui: {element, select, heading, link, route, table, catalogueChanged: () => { dataReady = readCatalogue(); }},
    });
    else if (view === "review") nodes = await renderReview({
      params, ui: {element, select, button, heading, link, route, updateQuery},
    });
    else if (view === "model" && model || view === "benchmarks") {
      const reports = await Promise.all(entries.filter(item => item.detector).map(async item => {
        try {
          return {entry: item, data: await reportData(item.path)};
        } catch (error) {
          console.warn("Testgalerie konnte nicht geladen werden", item.path, error);
          return null;
        }
      }));
      if (current !== viewNumber) return;
      nodes = view === "model" ? renderModel(entries, model, reports.filter(Boolean), params) :
        renderBenchmarks(entries, models, groups, reports.filter(Boolean), params);
    } else if (entry && ["dataset", "results", "renderers", "objects"].includes(view)) {
      const data = await reportData(entry.path);
      if (current !== viewNumber) return;
      if (view === "dataset") nodes = renderGallery(entry, data, models, entries, params);
      else if (view === "results") nodes = await renderResults(entry, data, models, entries);
      else if (view === "objects") nodes = objectOverview({
        classes: data.manifest.classes, name: title(entry),
        records: data.manifest.records.map(record => ({width: entry.width, height: entry.height, ...record})),
        context: {picture: path => asset(path, entry.path)},
        actions: galleryTabs(entry, data, models.filter(model => matchesDataset(model, entry.dataset))),
        ui: {element, heading, section, empty, link, image},
      });
      else nodes = renderRenderers(entry, data, models, entries);
    } else {
      nodes = [heading("", "Ansicht fehlt", "Der Link verweist auf einen nicht verfügbaren Datensatz oder Checkpoint."),
        link("Zur Übersicht", route("home"), "button")];
    }
    if (current !== viewNumber) return;
    app.replaceChildren(...nodes.filter(Boolean));
    if (focus) {
      app.focus({preventScroll: true});
      window.scrollTo(0, 0);
    }
  } catch (error) {
    if (current !== viewNumber) return;
    console.error(error);
    app.replaceChildren(heading("", "Ansicht konnte nicht geladen werden", "Beim Laden der Projektdaten ist ein Fehler aufgetreten."),
      button("Erneut laden", () => location.reload()));
  }
}

document.addEventListener("click", event => {
  const anchor = event.target.closest("a[href]");
  if (!anchor || event.defaultPrevented || event.button || event.metaKey || event.ctrlKey ||
      event.shiftKey || event.altKey || anchor.target || anchor.hasAttribute("download")) return;
  const target = new URL(anchor.href);
  if (target.origin !== location.origin || target.pathname !== site || target.hash) return;
  event.preventDefault();
  if (target.href === location.href) return;
  history.pushState(null, "", target);
  void render(true);
});

window.addEventListener("popstate", () => { void render(); });
void render();
