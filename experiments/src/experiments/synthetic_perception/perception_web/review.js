const api = "/api/review/";
const statusNames = {
  unannotated: "Offen",
  ai_proposed: "Modellvorschlag",
  auto_validated: "Automatisch geprüft",
  human_annotated: "Manuell annotiert",
  human_verified: "Bestätigt",
  rejected: "Vorschlag verworfen",
};
const isOpen = task => task.editable && !["human_verified", "rejected"].includes(task.status);

async function call(endpoint, fields = {}, submit = false) {
  const values = new URLSearchParams();
  for (const [key, value] of Object.entries(fields)) {
    if (Array.isArray(value)) value.forEach(item => values.append(key, item));
    else if (value != null) values.set(key, value);
  }
  const response = await fetch(api + endpoint + (submit ? "" : "?" + values), submit ? {
    method: "POST",
    headers: {"X-Perception-Review": "1"},
    body: values,
  } : {});
  if (!response.headers.get("content-type")?.includes("application/json")) {
    throw new Error("Die Annotations-API ist auf diesem Server nicht verfügbar.");
  }
  const data = await response.json();
  if (!response.ok) throw new Error(data.error);
  return data;
}

class BoxEditor {
  constructor(task, classes, ui) {
    this.task = task;
    this.classes = classes;
    this.ui = ui;
    this.boxes = task.frame.status === "rejected" ? [] : task.frame.instances.map(instance => ({
      ...instance.box,
      category: instance.category,
      confidence: instance.confidence,
    }));
    this.selected = this.boxes.length ? 0 : -1;
    this.drag = null;
    this.dirty = false;
    this.assisted = false;
    this.onChange = () => {};
  }

  mount({imageUrl, imageState, decisions, assistance}) {
    const {element, button} = this.ui;
    const picture = element("img");
    picture.src = imageUrl;
    picture.alt = "Aufnahme " + this.task.frame.image;
    picture.draggable = false;
    const {width, height} = this.task.frame;
    picture.width = width;
    picture.height = height;
    this.layer = element("div", "review-layer");
    this.stage = element("div", "review-stage", picture, this.layer);
    this.stage.tabIndex = 0;
    if (this.task.editable) this.stage.classList.add("review-editable");
    this.stage.addEventListener("pointerdown", event => this.startDrag(event));
    this.stage.addEventListener("pointermove", event => this.moveDrag(event));
    this.stage.addEventListener("pointerup", event => this.finishDrag(event));
    this.stage.addEventListener("pointercancel", () => this.cancelDrag());
    this.stage.addEventListener("lostpointercapture", () => this.cancelDrag());
    this.stage.addEventListener("keydown", event => {
      if (event.key === "Delete" && this.task.editable && this.selected >= 0) {
        event.preventDefault();
        this.removeBox(this.selected);
      }
    });
    this.inspector = element("div", "review-inspector");
    const add = this.task.editable && button("Box hinzufügen", () => {
      const area = this.task.frame;
      this.boxes.push({
        category: this.classes[0], left: area.width / 4, top: area.height / 4,
        width: area.width / 2, height: area.height / 2,
      });
      this.selected = this.boxes.length - 1;
      this.changed();
      this.repaint();
    });
    this.repaint();
    return element("div", "review-editor",
      element("div", "review-canvas", element("div", "review-photo", this.stage), imageState),
      element("aside", "review-sidebar",
        assistance,
        element("section", "surface review-controls",
          element("div", "section-heading", element("h2", "", "Bounding Boxes"), add),
          this.inspector, decisions)));
  }

  coordinates(event) {
    const bounds = this.stage.getBoundingClientRect();
    const {width, height} = this.task.frame;
    return {
      x: Math.max(0, Math.min(width, width * (event.clientX - bounds.left) / bounds.width)),
      y: Math.max(0, Math.min(height, height * (event.clientY - bounds.top) / bounds.height)),
    };
  }

  startDrag(event) {
    if (this.drag || event.button !== 0 || !this.task.editable) return;
    if (this.onPoint) {
      event.preventDefault();
      this.stage.focus({preventScroll: true});
      this.onPoint(this.coordinates(event));
      return;
    }
    const box = event.target.closest("[data-box-index]");
    const index = box ? Number(box.dataset.boxIndex) : this.boxes.length;
    const original = this.boxes[index];
    this.selected = index;
    this.drag = {
      pointer: event.pointerId, point: this.coordinates(event), index, original,
      operation: !box ? "draw" : event.target.dataset.resize ? "resize" : "move",
    };
    this.stage.setPointerCapture(event.pointerId);
    this.stage.focus({preventScroll: true});
    event.preventDefault();
    this.repaint();
  }

  addSuggestions(instances) {
    if (!instances.length) return;
    this.selected = this.boxes.length;
    this.boxes.push(...instances.map(instance => ({
      ...instance.box, category: instance.category, confidence: instance.confidence,
    })));
    this.assisted = true;
    this.changed();
    this.repaint();
  }

  moveDrag(event) {
    if (this.drag?.pointer !== event.pointerId) return;
    const {point, index, original, operation} = this.drag;
    const {width, height} = this.task.frame;
    const {x, y} = this.coordinates(event);
    const dx = x - point.x;
    const dy = y - point.y;
    if (operation === "draw") {
      this.boxes[index] = {
        category: this.classes[0], left: Math.min(x, point.x), top: Math.min(y, point.y),
        width: Math.abs(dx), height: Math.abs(dy),
      };
    } else if (operation === "move") {
      this.boxes[index] = {...original,
        left: Math.max(0, Math.min(width - original.width, original.left + dx)),
        top: Math.max(0, Math.min(height - original.height, original.top + dy)),
      };
    } else {
      this.boxes[index] = {...original,
        width: Math.max(1, Math.min(width - original.left, original.width + dx)),
        height: Math.max(1, Math.min(height - original.top, original.height + dy)),
      };
    }
    this.drawOverlay();
  }

  finishDrag(event) {
    if (this.drag?.pointer !== event.pointerId) return;
    const {index, original} = this.drag;
    this.drag = null;
    const current = this.boxes[index];
    if (current && (!original && Math.min(current.width, current.height) < 3)) {
      this.boxes.pop();
      this.selected = -1;
    } else if (current && current !== original) {
      this.changed();
    }
    this.repaint();
  }

  cancelDrag() {
    if (!this.drag) return;
    const {index, original} = this.drag;
    this.drag = null;
    if (original) this.boxes[index] = original;
    else if (this.boxes[index]) this.boxes.pop();
    if (!original) this.selected = -1;
    this.repaint();
  }

  changed() {
    this.dirty = true;
    this.onChange();
  }

  removeBox(index) {
    this.boxes.splice(index, 1);
    this.selected = Math.min(this.boxes.length - 1, index);
    this.changed();
    this.repaint();
  }

  repaint() {
    this.drawOverlay();
    const {element, button, select} = this.ui;
    const rows = this.boxes.map((box, index) => {
      const item = button((index + 1) + " · " + box.category, () => {
        this.selected = index;
        this.repaint();
        this.inspector.querySelector('[aria-pressed="true"]')?.focus();
      });
      item.setAttribute("aria-pressed", String(this.selected === index));
      return item;
    });
    const box = this.boxes[this.selected];
    const controls = [];
    if (box && this.task.editable) {
      const category = select("Klasse", this.classes.map(name => [name, name]), box.category);
      category.field.addEventListener("change", () => {
        box.category = category.field.value;
        delete box.confidence;
        this.changed();
        this.repaint();
        this.inspector.querySelector("select").focus();
      });
      const dimensions = element("div", "review-dimensions", ...[
        ["left", "Links"], ["top", "Oben"], ["width", "Breite"], ["height", "Höhe"],
      ].map(([key, label]) => {
        const input = element("input");
        input.type = "number";
        input.step = "any";
        input.value = Number(box[key].toFixed(2));
        input.addEventListener("change", () => {
          const value = input.valueAsNumber;
          const revised = {...box, [key]: value};
          const {width, height} = this.task.frame;
          const valid = [revised.left, revised.top, revised.width, revised.height].every(Number.isFinite) &&
            revised.left >= 0 && revised.top >= 0 && revised.width > 0 && revised.height > 0 &&
            revised.left + revised.width <= width + 0.0001 && revised.top + revised.height <= height + 0.0001;
          if (!valid) {
            input.value = Number(box[key].toFixed(2));
            this.report("Der Wert würde die Box aus dem Bild verschieben oder leeren.");
            return;
          }
          box[key] = value;
          delete box.confidence;
          this.changed();
          this.drawOverlay();
        });
        return element("label", "", label + " (px)", input);
      }));
      controls.push(category.control, dimensions, button("Box löschen", () => this.removeBox(this.selected)));
    }
    this.inspector.replaceChildren(rows.length ? element("div", "review-box-list", ...rows) :
      element("p", "muted", "Keine Boxen."), ...controls);
  }

  drawOverlay() {
    const {element} = this.ui;
    const dimensions = this.task.frame;
    this.layer.replaceChildren(...this.boxes.map((box, index) => {
      const name = element("span", "review-box-name", box.category +
        (box.confidence == null ? "" : " · " + Math.round(100 * box.confidence) + " %"));
      const node = element("div", "review-box", name);
      node.dataset.boxIndex = index;
      node.dataset.selected = String(this.selected === index);
      node.style.left = 100 * box.left / dimensions.width + "%";
      node.style.top = 100 * box.top / dimensions.height + "%";
      node.style.width = 100 * box.width / dimensions.width + "%";
      node.style.height = 100 * box.height / dimensions.height + "%";
      if (this.selected === index && this.task.editable) {
        const handle = element("span", "review-resize");
        handle.dataset.resize = "1";
        node.append(handle);
      }
      return node;
    }));
  }
}

export async function renderReview({params, ui}) {
  const {element, select, button, heading, link, route, updateQuery} = ui;
  const [datasets, models, tools] = await Promise.all([call("datasets"), call("models"), call("tools")]);
  const shell = element("section", "review-shell");
  const notice = element("p", "muted review-notice");
  notice.setAttribute("role", "status");
  const editorPane = element("div", "review-pane");
  if (!datasets.length) return [
    heading("", "Annotation", "In der konfigurierten Registry liegt noch keine reale Dataset-Version für Bounding Boxes."),
  ];
  const dataset = select("Dataset-Version", datasets.map(item => [item.key, item.key]), params.get("dataset"));
  const filter = select("Bilder anzeigen", [
    ["all", "Alle Bilder"], ["open", "Offene Bilder"], ["mine", "Mein offenes Paket"],
    ["verified", "Bestätigte Bilder"], ["rejected", "Verworfene Vorschläge"],
  ], params.get("filter") || "all");
  const reviewer = element("input");
  reviewer.autocomplete = "name";
  reviewer.maxLength = 100;
  reviewer.placeholder = "Dein Name";
  reviewer.value = sessionStorage.getItem("perception-reviewer") ?? "";
  reviewer.addEventListener("input", () => sessionStorage.setItem("perception-reviewer", reviewer.value));
  const reviewerControl = element("label", "", "Bearbeitet von", reviewer);
  const model = select("YOLO-Modell", [["", "Modell auswählen"]], "");
  const automatic = element("input");
  automatic.type = "checkbox";
  automatic.checked = sessionStorage.getItem("perception-auto-prelabel") === "1";
  const modelStatus = element("p", "muted review-model-status");
  modelStatus.setAttribute("role", "status");
  const size = element("input");
  size.type = "number";
  size.min = 1;
  size.max = 999;
  size.value = 30;
  const claimSplit = select("Split für Paket", [["", "Training und Validierung"], ["train", "Training"], ["val", "Validierung"]]);
  function modelOptions() {
    const classes = datasets.find(item => item.key === dataset.field.value).classes;
    const previous = sessionStorage.getItem("perception-prelabel") ?? "";
    model.field.replaceChildren(...[["", "Modell auswählen"], ...models.filter(item =>
      item.classes.some(category => classes.includes(category))).map(item => [item.key, item.name])].map(([value, name]) => {
      const option = element("option", "", name);
      option.value = value;
      return option;
    }));
    if ([...model.field.options].some(option => option.value === previous)) model.field.value = previous;
    modelStatus.textContent = model.field.value && automatic.checked ? "Automatisches Pre-Labeling aktiv" : "";
  }
  modelOptions();
  let selection = params.get("image");
  let rows = [];
  let activeEditor;
  let generation = 0;
  let writing = false;
  let shortcut = null;
  const openCount = element("p", "muted");
  const confirmed = button("Bestätigte Bilder (0)", () => {
    filter.field.value = filter.field.value === "verified" ? "all" : "verified";
    filter.field.dispatchEvent(new Event("change"));
  });
  confirmed.disabled = true;
  const queue = element("div", "review-navigation");
  const publication = element("div");
  const packagePrefix = "package:";
  const packageList = element("div", "review-package-list");
  packageList.setAttribute("aria-live", "polite");
  let prelabelExpanded = false;
  function report(message) { notice.textContent = message; }
  const reserve = button("Paket übernehmen", () => void reservation(false));
  const release = button("Restpaket freigeben", () => void reservation(true));
  async function reservation(free) {
    if (writing || activeEditor?.dirty) {
      report("Bestätige oder verwirf zuerst die ungespeicherten Änderungen.");
      return;
    }
    if (!reviewer.value.trim() || !size.reportValidity()) {
      report("Gib deinen Namen und eine gültige Paketgröße ein.");
      return;
    }
    writing = true;
    reserve.disabled = release.disabled = true;
    try {
      const result = await call(free ? "release" : "claim", {
        dataset: dataset.field.value, reviewer: reviewer.value.trim(), size: size.value, split: claimSplit.field.value,
      }, true);
      filter.field.value = free ? "open" : "mine";
      filterSelection = filter.field.value;
      packages.open = false;
      report(result.count + (free ? " Aufnahmen freigegeben." : " Aufnahmen übernommen."));
      writing = false;
      await loadQueue();
    } catch (error) {
      report(error.message);
    } finally {
      writing = false;
      reserve.disabled = release.disabled = false;
    }
  }

  async function loadQueue() {
    const iteration = ++generation;
    activeEditor = null;
    editorPane.replaceChildren();
    queue.replaceChildren();
    rows = [];
    try {
      const loaded = await call("queue", {dataset: dataset.field.value});
      if (iteration !== generation || !shell.isConnected && shell.dataset.mounted) return;
      rows = loaded;
      const activePackages = groupedPackages(rows);
      for (const option of [...filter.field.options]) {
        if (option.value.startsWith(packagePrefix)) option.remove();
      }
      for (const [assignee, count] of activePackages) {
        const option = element("option", "", "Paket von " + assignee + " (" + count + ")");
        option.value = packagePrefix + assignee;
        filter.field.append(option);
      }
      filter.field.value = filterSelection;
      if (!filter.field.value) filter.field.value = filterSelection = "all";
      await showSelection();
    } catch (error) {
      if (iteration === generation) report(error.message);
    }
  }

  async function showSelection() {
    const iteration = ++generation;
    const key = dataset.field.value;
    const mode = filter.field.value;
    const refocus = editorPane.contains(document.activeElement);
    const username = reviewer.value.trim();
    shortcut = null;
    const mine = rows.filter(task => task.assignee && task.assignee === username && isOpen(task));
    const free = rows.filter(task => !task.assignee && isOpen(task));
    const available = mode.startsWith(packagePrefix) ?
      rows.filter(task => task.assignee === mode.slice(packagePrefix.length) && isOpen(task)) :
      mode === "open" ? free : mode === "mine" ? mine : mode === "all" ? rows :
      rows.filter(task => task.status === (mode === "verified" ? "human_verified" : "rejected"));
    const confirmedCount = rows.filter(task => task.status === "human_verified").length;
    openCount.textContent = free.length + " offen · " + mine.length + " in meinem Paket · " + rows.length + " Bilder insgesamt";
    confirmed.textContent = mode === "verified" ? "Alle Bilder anzeigen" : "Bestätigte Bilder (" + confirmedCount + ")";
    confirmed.disabled = mode !== "verified" && !confirmedCount;
    if (!available.some(row => row.image === selection)) selection = available[0]?.image;
    updateQuery({dataset: key, filter: mode === "all" ? "" : mode, image: selection});
    activeEditor = null;
    editorPane.replaceChildren();
    if (!selection) {
      queue.replaceChildren();
      editorPane.append(element("p", "empty muted", "Keine Aufnahmen für diese Auswahl."));
      return;
    }
    const position = available.findIndex(row => row.image === selection);
    const frameLabel = (row, index) => (index + 1) + " · " + row.image.split("/").at(-1) +
      " · " + (statusNames[row.status] ?? row.status);
    const images = select("Aufnahme", available.map((row, index) => [row.image,
      frameLabel(row, index)]), selection);
    function navigate(image) {
      if (writing) return;
      if (activeEditor?.dirty && !window.confirm("Ungespeicherte Änderungen verwerfen?")) {
        images.field.value = selection;
        return;
      }
      selection = image;
      report("");
      void showSelection();
    }
    const previous = button("Vorherige", () => navigate(available[position - 1].image));
    const next = button("Nächste", () => navigate(available[position + 1].image));
    previous.disabled = position === 0;
    next.disabled = position === available.length - 1;
    images.field.addEventListener("change", () => navigate(images.field.value));
    queue.replaceChildren(previous, images.control, next);
    try {
      const activeModel = model.field.value;
      const modelName = model.field.selectedOptions[0].textContent;
      let task = await call("task", {dataset: key, image: selection});
      if (iteration !== generation || !shell.isConnected && shell.dataset.mounted) return;
      const classes = datasets.find(item => item.key === key).classes;
      const allowed = task.editable && (!task.assignee || task.assignee === username);
      task.editable = allowed;
      const query = {dataset: key, image: task.frame.image, model: activeModel, reviewer: username};
      async function prelabel() {
        const loading = element("p", "empty muted", "YOLO prüft dieses Bild …");
        loading.setAttribute("role", "status");
        editorPane.append(loading);
        modelStatus.textContent = "Pre-Labeling läuft · " + modelName;
        const completed = await call("predict", {...query, revision: task.revision}, true);
        if (iteration === generation) {
          modelStatus.textContent = "Pre-Labeling aktiv · " + modelName + " · ausgeführt, " + completed.count + " Vorschläge";
        }
        return call("task", {dataset: key, image: task.frame.image});
      }
      if (activeModel && automatic.checked && allowed && task.frame.status === "unannotated") {
        try {
          task = await prelabel();
          if (iteration !== generation || !shell.isConnected) return;
          available[position].status = task.frame.status;
          images.field.selectedOptions[0].textContent = frameLabel(available[position], position);
        } catch (error) {
          if (iteration !== generation) return;
          modelStatus.textContent = "Pre-Labeling fehlgeschlagen · " + error.message;
        }
      } else if (activeModel && automatic.checked) {
        const existing = task.author?.endsWith(activeModel.slice(0, 12)) && task.producer === "model";
        modelStatus.textContent = "Pre-Labeling aktiv · " + modelName + (existing ?
          " · ausgeführt, " + task.frame.instances.length + " Vorschläge" :
          " · auf diesem Bild noch nicht ausgeführt");
      } else {
        modelStatus.textContent = "";
      }
      const editor = new BoxEditor(task, classes, ui);
      activeEditor = editor;
      editor.report = report;
      const editable = task.editable;
      const previouslyVerified = task.frame.status === "human_verified";
      const save = button(previouslyVerified ? "Änderungen bestätigen" : "Boxen bestätigen", () => void store("confirm"));
      save.classList.add("button", "primary");
      const negative = button("Als Negativbild bestätigen", () => void store("empty"));
      const reject = button("Vorschlag verwerfen", () => void store("reject"));
      const undo = button("Neu laden", () => navigate(selection));
      const suggestionStatus = element("p", "muted");
      suggestionStatus.setAttribute("role", "status");
      const suggestionActions = element("div", "actions");
      const clickCategory = select("Klasse für Klickbox", classes.map(value => [value, value]),
        sessionStorage.getItem("perception-click-class"));
      clickCategory.field.addEventListener("change", () =>
        sessionStorage.setItem("perception-click-class", clickCategory.field.value));
      async function runAssistant(running, request, onComplete) {
        if (writing) return;
        writing = true;
        refreshActions();
        suggestionStatus.textContent = running;
        try {
          onComplete(await request());
        } catch (error) {
          suggestionStatus.textContent = error.message;
        } finally {
          writing = false;
          refreshActions();
        }
      }
      const predict = button("YOLO für dieses Bild ausführen", () => {
        suggestionActions.replaceChildren();
        void runAssistant(modelName + " läuft …",
          () => call("predict", {...query, revision: task.revision, preview: "1"}, true),
          result => {
            suggestionStatus.textContent = modelName + " ausgeführt · " + result.count + " Vorschläge";
            if (!result.count) return;
            suggestionActions.append(button("Vorschläge zum Entwurf hinzufügen", () => {
              if (writing) return;
              editor.addSuggestions(result.boxes);
              suggestionActions.replaceChildren();
              suggestionStatus.textContent = result.count + " Vorschläge zum Entwurf hinzugefügt.";
            }));
          });
      });
      function setClickMode(enabled) {
        prompt.setAttribute("aria-pressed", String(enabled));
        editor.stage.classList.toggle("review-point", enabled);
        suggestionStatus.textContent = enabled ? "Klicke auf das Objekt im Bild. Die gewählte Klasse wird der Box zugewiesen." : "";
        editor.onPoint = enabled ? ({x, y}) => {
          const category = clickCategory.field.value;
          void runAssistant("MobileSAM berechnet die Box …",
            () => call("click-box", {
              ...query, revision: task.revision, x: Math.min(task.frame.width - 1, Math.floor(x)),
              y: Math.min(task.frame.height - 1, Math.floor(y)),
            }, true),
            ({box}) => {
              if (!box) {
                suggestionStatus.textContent = "MobileSAM hat an dieser Stelle keine Box gefunden. Klicke erneut.";
                return;
              }
              editor.addSuggestions([{box, category}]);
              setClickMode(false);
              suggestionStatus.textContent = "Klickbox im Entwurf. Du kannst sie verschieben oder ihre Größe ändern.";
            });
        } : null;
      }
      const prompt = button("Klickbox mit SAM", () => setClickMode(!editor.onPoint));
      prompt.setAttribute("aria-pressed", "false");
      const buttons = [save, negative, reject, undo, predict, prompt];
      const refreshActions = () => {
        const canSave = editable && !writing && (!previouslyVerified || editor.dirty);
        save.disabled = !canSave || !editor.boxes.length;
        negative.disabled = !canSave || !!editor.boxes.length;
        reject.disabled = !task.rejectable || !editable || writing;
        undo.disabled = writing;
        predict.disabled = !activeModel || !editable || writing;
        prompt.disabled = !editable || writing;
        if (editor.dirty) report("Ungespeicherte Änderungen.");
      };
      editor.onChange = refreshActions;
      refreshActions();
      shortcut = key => {
        if (key === "Escape" && editor.onPoint && !writing) {
          setClickMode(false);
          return true;
        }
        const target = {d: previous, f: next, Enter: editor.boxes.length ? save : null, "Shift+Enter": negative}[key];
        if (!target || target.disabled) return false;
        target.click();
        return true;
      };
      async function store(decision) {
        if (!reviewer.value.trim()) {
          report("Gib zuerst deinen Namen für das Annotationsjournal ein.");
          reviewer.focus();
          return;
        }
        const image = task.frame.image;
        writing = true;
        buttons.forEach(control => { control.disabled = true; });
        try {
          const boxes = decision === "confirm" ? editor.boxes : [];
          await call("save", {
            dataset: key, image, revision: task.revision, decision, reviewer: reviewer.value.trim(),
            assisted: editor.assisted ? "1" : "",
            category: boxes.map(box => box.category),
            bounds: boxes.map(box => ["left", "top", "width", "height"].map(property => box[property].toFixed(7)).join(",")),
          }, true);
          editor.dirty = false;
          report(decision === "reject" ? "Vorschlag verworfen." : "Bestätigung im Journal gespeichert.");
          selection = available[position + 1]?.image ?? selection;
          writing = false;
          shell.focus({preventScroll: true});
          await loadQueue();
        } catch (error) {
          writing = false;
          refreshActions();
          report(error.message);
        }
      }
      const imageUrl = api + "image?" + new URLSearchParams({dataset: key, image: task.frame.image});
      const split = {train: "Training", val: "Validierung", test: "Test"}[task.frame.split];
      const imageState = element("p", "review-frame-state",
        element("strong", "", "Status: " + (statusNames[task.frame.status] ?? task.frame.status)),
        rows.some(row => row.split !== task.frame.split) && " · Datensatz-Split: " + split,
        task.assignee && " · Paket von " + task.assignee,
        task.author && " · Bearbeitet von " + task.author,
        !editable && " · Schreibgeschützt");
      const decisions = editable && element("div", "actions review-decisions",
        save, negative, task.rejectable && reject, undo);
      const assistance = editable && element("details", "surface review-image-tools",
        element("summary", "", "Pre-Labeling und Klickbox",
          activeModel && automatic.checked && element("span", "chip signal", "Automatik an")),
        element("div", "review-tool-group", model.control, predict,
          element("label", "inline-field review-auto", automatic, "YOLO automatisch bei offenen Bildern ausführen"),
          modelStatus),
        tools.click_box && element("div", "review-tool-group", clickCategory.control, prompt),
        suggestionStatus, suggestionActions);
      if (assistance) {
        assistance.open = prelabelExpanded;
        assistance.addEventListener("toggle", () => { prelabelExpanded = assistance.open; });
      }
      editorPane.replaceChildren(editor.mount({imageUrl, imageState, decisions, assistance}));
      if (refocus) editor.stage.focus({preventScroll: true});
    } catch (error) {
      if (iteration === generation) report(error.message);
    }
  }

  const version = element("input");
  version.placeholder = "z. B. 1.1.0";
  version.maxLength = 80;
  const publish = button("Neue Version veröffentlichen", async () => {
    if (writing) return;
    if (activeEditor?.dirty) {
      report("Bestätige oder verwirf zuerst die ungespeicherten Änderungen.");
      return;
    }
    publish.disabled = true;
    writing = true;
    try {
      const result = await call("publish", {dataset: dataset.field.value, version: version.value.trim()}, true);
      publication.replaceChildren(element("p", "", result.key + " ist als COCO-Version in der Registry verfügbar. "),
        link("Veröffentlichte Version öffnen", route("review", {dataset: result.key, filter: "all"})));
      report("Dataset-Version veröffentlicht.");
      version.value = "";
    } catch (error) {
      report(error.message);
    } finally {
      publish.disabled = false;
      writing = false;
    }
  });
  let datasetSelection = dataset.field.value;
  let filterSelection = params.get("filter")?.startsWith(packagePrefix) ?
    params.get("filter") : filter.field.value;
  reviewer.addEventListener("change", () => { if (!activeEditor?.dirty && !writing) void showSelection(); });
  model.field.addEventListener("change", () => {
    const previous = sessionStorage.getItem("perception-prelabel") ?? "";
    if (writing || activeEditor?.dirty) {
      model.field.value = previous;
      report("Bestätige oder verwirf zuerst die ungespeicherten Änderungen.");
      return;
    }
    sessionStorage.setItem("perception-prelabel", model.field.value);
    if (!model.field.value) modelStatus.textContent = "Pre-Labeling aus";
    void showSelection();
  });
  automatic.addEventListener("change", () => {
    if (writing || activeEditor?.dirty) {
      automatic.checked = !automatic.checked;
      report("Bestätige oder verwirf zuerst die ungespeicherten Änderungen.");
      return;
    }
    sessionStorage.setItem("perception-auto-prelabel", automatic.checked ? "1" : "0");
    void showSelection();
  });
  shell.addEventListener("keydown", event => {
    if (event.target.closest("input, select, textarea, button, a") || event.ctrlKey || event.metaKey || event.altKey) return;
    if (shortcut?.(event.shiftKey && event.key === "Enter" ? "Shift+Enter" : event.key)) event.preventDefault();
  });
  dataset.field.addEventListener("change", () => {
    if (writing || activeEditor?.dirty && !window.confirm("Ungespeicherte Änderungen verwerfen?")) {
      dataset.field.value = datasetSelection;
      return;
    }
    datasetSelection = dataset.field.value;
    if (filterSelection.startsWith(packagePrefix)) filterSelection = "all";
    modelOptions();
    selection = null;
    publication.replaceChildren();
    report("");
    void loadQueue();
  });
  filter.field.addEventListener("change", () => {
    if (writing || activeEditor?.dirty && !window.confirm("Ungespeicherte Änderungen verwerfen?")) {
      filter.field.value = filterSelection;
      return;
    }
    filterSelection = filter.field.value;
    report("");
    void showSelection();
  });
  shell.tabIndex = 0;
  const pageHeading = heading("", "Annotation");
  pageHeading.classList.add("review-page-heading");
  const packages = element("details", "review-packages",
    element("summary", "button", "Bildpakete"),
    element("div", "surface review-package-panel",
      element("label", "", "Paketgröße", size), claimSplit.control,
      element("div", "actions", reserve, release), openCount,
      element("h2", "", "Aktive Pakete"), packageList));
  function groupedPackages(tasks) {
    const byReviewer = new Map();
    for (const task of tasks) {
      if (task.assignee && isOpen(task)) {
        byReviewer.set(task.assignee, (byReviewer.get(task.assignee) ?? 0) + 1);
      }
    }
    return [...byReviewer].sort(([first], [second]) => first.localeCompare(second, "de"));
  }
  packages.addEventListener("toggle", async () => {
    if (!packages.open) return;
    const key = dataset.field.value;
    packageList.replaceChildren(element("p", "muted", "Reservierungen werden geladen …"));
    try {
      const latest = await call("queue", {dataset: key});
      if (!packages.open || key !== dataset.field.value) return;
      const groups = groupedPackages(latest);
      packageList.replaceChildren(...groups.map(([assignee, count]) => {
        const owner = assignee === reviewer.value.trim() ? assignee + " (du)" : assignee;
        const inspect = button(owner + " · " + count + (count === 1 ? " Bild" : " Bilder"), () => {
          if (writing || activeEditor?.dirty && !window.confirm("Ungespeicherte Änderungen verwerfen?")) return;
          filterSelection = packagePrefix + assignee;
          selection = null;
          packages.open = false;
          report("");
          void loadQueue();
        });
        return inspect;
      }));
      if (!groups.length) packageList.append(element("p", "muted", "Für diesen Datensatz sind keine Bilder reserviert."));
    } catch (error) {
      if (packages.open && key === dataset.field.value) {
        packageList.replaceChildren(element("p", "muted", error.message));
      }
    }
  });
  shell.addEventListener("pointerdown", event => {
    if (packages.open && !packages.contains(event.target)) packages.open = false;
  });
  packages.addEventListener("keydown", event => {
    if (event.key !== "Escape" || !packages.open) return;
    packages.open = false;
    packages.querySelector("summary").focus();
    event.stopPropagation();
  });
  shell.append(
    element("div", "review-session-bar", pageHeading, dataset.control, reviewerControl, packages),
    element("div", "review-frame-bar", queue, filter.control, confirmed),
    editorPane, notice,
    element("details", "surface", element("summary", "", "Tastatur und Bedienung"),
      element("p", "muted", "Auf dem Bild ziehen, um eine Box zu zeichnen. D und F wechseln das Bild. Enter bestätigt Boxen, Umschalt+Enter ein Negativbild.")),
    element("details", "surface", element("summary", "", "Bestätigte Annotationen veröffentlichen"),
      element("p", "muted", "Die Zielversion enthält menschlich bestätigte Aufnahmen und kann in Dataset Collections verwendet werden."),
      element("div", "toolbar", element("label", "", "Neue Versionsnummer", version), publish), publication));
  setTimeout(() => {
    shell.dataset.mounted = "1";
    if (shell.isConnected) void loadQueue();
  }, 0);
  return [shell];
}
