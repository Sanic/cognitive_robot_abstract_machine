(() => {
  if (location.protocol === "file:") return;
  const report = document.currentScript.dataset.report;
  const target = new URL("/perception/", location.origin);
  const legacyView = location.hash.slice(1);
  if (report === "models") {
    target.search = location.search;
    target.searchParams.set("view", "models");
  } else if (legacyView === "cycles") {
    target.searchParams.set("view", "renderers");
    target.searchParams.set("report", report);
  } else if (legacyView === "benchmarks" || legacyView === "evaluation") {
    target.searchParams.set("view", "results");
    target.searchParams.set("report", report);
  } else if (report !== "/index.html" || legacyView === "aufnahmen") {
    target.searchParams.set("view", "dataset");
    target.searchParams.set("report", report);
  }
  location.replace(target);
})();
