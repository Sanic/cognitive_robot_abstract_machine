const limit = 8;
const splitNames = {train: "Training", val: "Validierung", test: "Test"};

function chooseExamples(records, classes) {
  const groups = new Map(classes.map(category => [category, new Map()]));
  const seen = new Map(classes.map(category => [category, new Set()]));
  for (const record of records) {
    for (const box of record.boxes ?? []) {
      const category = Number.isInteger(box.category) ? classes[box.category] : box.category;
      const buckets = groups.get(category);
      if (!buckets || box.right <= box.left || box.bottom <= box.top) continue;
      const images = seen.get(category);
      if (images.has(record.image)) continue;
      images.add(record.image);
      const sequence = record.image.split("/").at(-1).match(/^(\d{6})_/)?.[1];
      const key = [record.split, box.variant, sequence ?? record.lighting].join("/");
      if (!buckets.has(key)) buckets.set(key, []);
      buckets.get(key).push({record, box});
    }
  }
  return new Map([...groups].map(([category, buckets]) => {
    const pools = [...buckets.values()];
    return [category, {images: seen.get(category).size, examples: spread(pools)}];
  }));
}

function spread(pools) {
  if (pools.length >= limit) {
    return Array.from({length: limit}, (_, index) => {
      const pool = pools[Math.floor(index * pools.length / limit)];
      return pool[Math.floor(pool.length / 2)];
    });
  }
  const allocations = pools.map(() => 0);
  let remaining = limit;
  while (remaining && allocations.some((count, index) => count < pools[index].length)) {
    for (const [index, pool] of pools.entries()) {
      if (remaining && allocations[index] < pool.length) {
        allocations[index]++;
        remaining--;
      }
    }
  }
  return pools.flatMap((pool, index) => Array.from({length: allocations[index]}, (_, sample) =>
    pool[Math.floor((sample + .5) * pool.length / allocations[index])]));
}

function crop({record, box}, category, context, ui) {
  const {element, link, image} = ui;
  const {width: fullWidth, height: fullHeight} = record;
  const padding = .045 * Math.max(box.right - box.left, box.bottom - box.top);
  const left = Math.max(0, box.left - padding);
  const top = Math.max(0, box.top - padding);
  const width = Math.min(fullWidth, box.right + padding) - left;
  const height = Math.min(fullHeight, box.bottom + padding) - top;
  if (![width, height].every(value => Number.isFinite(value) && value > 0)) return null;
  const source = context.picture(record.image);
  const name = record.image.split("/").at(-1);
  const thumb = image(source, category + " in " + name);
  const viewport = element("span", "object-crop", thumb);
  viewport.style.width = (100 * width / Math.max(width, height)) + "%";
  viewport.style.height = (100 * height / Math.max(width, height)) + "%";
  thumb.style.width = 100 * fullWidth / width + "%";
  thumb.style.height = 100 * fullHeight / height + "%";
  thumb.style.left = -100 * left / width + "%";
  thumb.style.top = -100 * top / height + "%";
  const anchor = link("", source, "object-thumbnail");
  anchor.title = [category, splitNames[record.split], name].filter(Boolean).join(" · ");
  anchor.target = "_blank";
  anchor.rel = "noopener";
  anchor.append(viewport);
  return anchor;
}

export function objectOverview({classes, records, name, context, actions, ui}) {
  const {element, heading, section, empty} = ui;
  const examplesByClass = chooseExamples(records, classes);
  const annotated = [...examplesByClass.values()].some(item => item.images);
  return [
    heading("Objekte im Datensatz", name, "Ausschnitte aus bis zu acht verschiedenen Aufnahmen je Klasse. Ein Klick öffnet das Originalbild."),
    actions,
    !annotated && empty("Für diese Version liegen noch keine annotierten Objektbeispiele vor."),
    ...[...examplesByClass.entries()].map(([category, {images, examples}]) =>
      section(category, images ?
        element("div", "object-examples", ...examples.map(item => crop(item, category, context, ui))) :
        element("p", "muted", "Keine annotierten Beispiele für diese Klasse."),
      images ? element("span", "muted", images + (images === 1 ? " Aufnahme" : " Aufnahmen")) : null)),
  ];
}

export async function registryObjects({key, ui}) {
  const prefix = "/api/catalogue/object-examples?";
  const response = await fetch(prefix + new URLSearchParams({dataset: key}), {cache: "no-store"});
  if (!response.ok) throw new Error("Dataset-Version konnte nicht geladen werden.");
  const data = await response.json();
  const {element, link, route} = ui;
  return objectOverview({
    ...data, name: key, ui,
    context: {picture: image => prefix + new URLSearchParams({dataset: key, image})},
    actions: element("nav", "actions", link("Dataset-Registry", route("registry"), "button"),
      data.editable && link("Aufnahmen annotieren", route("review", {dataset: key}), "button")),
  });
}
