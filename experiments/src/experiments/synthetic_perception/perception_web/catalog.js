async function catalogue(endpoint = "", form) {
  const values = form && new URLSearchParams(new FormData(form));
  const response = await fetch("/api/catalogue" + endpoint, values ? {
    method: "POST",
    headers: {"X-Perception-Review": "1"},
    body: values,
  } : {});
  if (!response.headers.get("content-type")?.includes("application/json")) {
    throw new Error("Die Dataset-Verwaltung benötigt den Perception-Lab-Server.");
  }
  const result = await response.json();
  if (!response.ok) throw new Error(result.error);
  return result;
}

export async function catalogueView({view, ui}) {
  const {element, select, heading, link, route, table, catalogueChanged} = ui;
  let inventory;
  try {
    inventory = await catalogue();
  } catch (error) {
    return [heading("", "Dataset-Verwaltung", error.message)];
  }
  const {sources, datasets} = inventory;
  const label = (name, control) => element("label", "", name, control);
  function input(name, placeholder, initial = "") {
    const field = element("input");
    field.name = name;
    field.placeholder = placeholder;
    field.value = initial;
    field.required = true;
    return field;
  }
  function choice(name, caption, options, initial) {
    const {field, control} = select(caption, options, initial);
    field.name = name;
    return {field, control};
  }
  const versionRoute = (key, filter = "all") => route("review", {dataset: key, filter});
  if (view === "registry") {
    return [
      heading("", "Dataset-Registry", "Versionen aus den konfigurierten Datenquellen verwalten."),
      element("div", "actions", link("Datensatz anlegen", route("create-dataset"), "button primary"),
        link("Collection anlegen", route("create-collection"), "button")),
      element("div", "section surface", datasets.length ?
        table(["Dataset-Version", "Herkunft", "Format", "Klassen", "Objekte", "Annotation"], datasets.map(item => [
          item.key, item.origin === "real" ? "Real" : "Synthetisch", item.formats.join(", "), item.classes.join(", "),
          link("Objekte ansehen", route("registry-objects", {dataset: item.key})),
          item.origin === "real" && (item.tasks.includes("object_detection") || item.formats.includes("images")) ?
            link("Aufnahmen öffnen", versionRoute(item.key)) : "–",
        ])) : element("p", "muted", "Es sind noch keine Dataset-Versionen registriert.")),
    ];
  }

  const createDataset = view === "create-dataset";
  const name = input("name", createDataset ? "z. B. kitchen-real" : "z. B. breakfast-perception");
  const classes = input("classes", "z. B. mug, bottle");
  const status = element("p", "review-notice");
  status.setAttribute("role", "status");
  const result = element("div", "actions");
  const submit = element("button", "primary", createDataset ? "Datensatz anlegen" : "Collection erstellen");
  submit.type = "submit";
  const form = element("form", "catalog-form", label("Kennung", name), label("Klassen, durch Kommas getrennt", classes));

  if (createDataset) {
    const version = input("version", "1.0.0", "1.0.0");
    const directory = input("directory", "z. B. dataset-management-001/incoming-ycb-video");
    const origin = choice("origin", "Herkunft", [["real", "Reale Daten"], ["synthetic", "Synthetische Daten"]]);
    const format = choice("format", "Quellformat", [["images", "Bilder mit images/-Ordner"], ["yolo", "YOLO"], ["coco", "COCO"]]);
    const annotation = choice("status", "Vorhandene Annotationen", [["unannotated", "Noch nicht geprüft"],
      ["human_annotated", "Manuell annotiert"], ["human_verified", "Menschlich bestätigt"],
      ["simulation_ground_truth", "Simulations-Ground-Truth"]]);
    const source = choice("input_source", "Einlesen aus", [["workspace", "Lokaler Projekt-Workspace"], ...sources.map(key => [key, key])]);
    const saveTo = choice("source", "Speichern in", sources.map(key => [key, key]), "local");
    const syncStatus = () => {
      for (const option of annotation.field.options) {
        option.disabled = (format.field.value === "images" && option.value !== "unannotated") ||
          (origin.field.value === "real" && option.value === "simulation_ground_truth");
      }
      if (annotation.field.selectedOptions[0].disabled) annotation.field.value = "unannotated";
    };
    format.field.addEventListener("change", syncStatus);
    origin.field.addEventListener("change", syncStatus);
    syncStatus();
    form.append(source.control, label("Ordner relativ zur Quelle", directory), saveTo.control,
      label("Version", version), origin.control, format.control, annotation.control);
  } else {
    const eligible = datasets.filter(item => item.tasks.includes("object_detection") &&
      item.formats.some(value => ["coco", "yolo"].includes(value)));
    if (!eligible.length) return [
      heading("", "Collection anlegen", "Lege zuerst eine Dataset-Version mit COCO- oder YOLO-Annotationen an."),
      link("Datensatz anlegen", route("create-dataset"), "button primary"),
    ];
    const fieldset = element("fieldset", "catalog-members", element("legend", "", "Dataset-Versionen und Splits"));
    for (const item of eligible) {
      const formats = item.formats.filter(value => ["coco", "yolo"].includes(value));
      const format = select("Format", formats.map(value => [value, value.toUpperCase()]));
      const member = element("input");
      member.type = "checkbox";
      member.name = "member";
      const activate = () => { member.value = item.key + "|" + format.field.value; };
      const splits = [["train", "Training"], ["val", "Validierung"], ["test", "Test"]].map(([value, name]) => {
        const input = element("input");
        input.type = "checkbox";
        input.name = "split:" + item.key;
        input.value = value;
        input.checked = value === "train";
        return input;
      }).map((field, index) => element("label", "inline-field", field, ["Training", "Validierung", "Test"][index]));
      const row = element("div", "catalog-member",
        element("label", "inline-field", member, element("strong", "", item.key)),
        format.control, element("div", "actions", ...splits));
      const toggle = () => {
        format.field.disabled = !member.checked;
        for (const split of splits) split.firstChild.disabled = !member.checked;
        if (member.checked && !classes.value) classes.value = item.classes.join(", ");
      };
      member.addEventListener("change", toggle);
      format.field.addEventListener("change", activate);
      activate();
      toggle();
      fieldset.append(row);
    }
    form.append(fieldset);
  }
  form.append(element("div", "actions", submit), status, result);
  form.addEventListener("submit", async event => {
    event.preventDefault();
    submit.disabled = true;
    status.textContent = createDataset ? "Dataset wird geprüft und veröffentlicht …" : "Collection wird geprüft und zusammengestellt …";
    result.replaceChildren();
    try {
      const data = await catalogue(createDataset ? "/datasets" : "/collections", form);
      if (!createDataset) catalogueChanged();
      status.textContent = createDataset ? data.key + " wurde veröffentlicht." : "Die Collection ist erstellt.";
      result.append(link("Zur Dataset-Registry", route("registry"), "button"));
      if (!createDataset) result.append(link("Collection öffnen", data.path, "button primary"));
      else if (form.elements.origin.value === "real") result.append(link("Annotation öffnen", versionRoute(data.key), "button primary"));
    } catch (error) {
      status.textContent = error.message;
    } finally {
      submit.disabled = false;
    }
  });
  return [
    link("Dataset-Registry", route("registry"), "breadcrumb"),
    heading("", createDataset ? "Datensatz anlegen" : "Collection anlegen",
      createDataset ? "Importiere einen vorhandenen Ordner als feste Dataset-Version." :
        "Wähle die Dataset-Versionen und Splits. Die Collection prüft die Trennung von Training, Validierung und Test."),
    element("div", "surface", form),
  ];
}
