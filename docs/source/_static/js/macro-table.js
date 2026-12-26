// Keep the static catalog readable if the table library is unavailable.
document.addEventListener("DOMContentLoaded", () => {
  if (!window.DataTable) return;
  $(".sortable").DataTable({ paging: false, searching: false, info: false });

  const element = document.querySelector("#moabb-macro-table");
  if (!element) return;

  // DataTables reads column names and visibility from the generated headers.
  const table = new DataTable(element, {
    paging: false,
    layout: {
      topStart: {
        buttons: [
          { extend: "colvis", text: "Columns", columns: ":gt(0)" },
          { extend: "csv", text: "Export CSV", filename: "moabb-datasets", footer: false },
          { extend: "print", exportOptions: { columns: ":visible" } },
        ],
      },
    },
    language: {
      search: "Search datasets",
      zeroRecords: "No matching datasets. Clear filters or try a different search.",
    },
    columnDefs: [
      {
        targets: ["paradigm:name", "health_status:name"],
        render: (value, type) => type === "display" ? value : DataTable.util.stripHtml(value),
      },
    ],
  });

  const scroller = element.closest(".dt-layout-table");
  scroller.tabIndex = 0;
  scroller.setAttribute("role", "region");
  scroller.setAttribute("aria-label", "Dataset results");
  const form = document.querySelector("#mt-filters");
  const paradigm = table.column("paradigm:name");
  const legend = document.querySelectorAll(".mt-bar-legend-item");

  function toggleParadigm(value) {
    paradigm.search(paradigm.search() === value ? "" : value, { exact: true }).draw();
  }

  legend.forEach(button => {
    button.addEventListener("click", () => toggleParadigm(button.value));
  });
  element.addEventListener("click", event => {
    const tag = event.target.closest("button[data-paradigm]");
    if (tag) toggleParadigm(tag.textContent);
  });

  for (const name of ["health_status", "country", "license"]) {
    const column = table.column(name + ":name");
    const label = document.createElement("label");
    label.textContent = column.title();
    const select = document.createElement("select");
    select.add(new Option("All", ""));
    column.render("filter").unique().sort().each(value => {
      if (value) select.add(new Option(value, value));
    });
    select.addEventListener("change", () => column.search(select.value, { exact: true }).draw());
    label.append(select);
    form.insertBefore(label, form.lastElementChild);
  }
  form.addEventListener("reset", () => table.search("").columns().search("").draw());
  form.hidden = false;

  // Keep the chart totals stable so users can switch directly between paradigms.
  function updateSummary() {
    const values = name => table.column(name + ":name", { search: "applied" })
      .render("filter").toArray().filter(Boolean);
    const subjects = values("n_subjects").reduce((sum, n) => sum + Number(n), 0);
    const years = [...new Set(values("publication_year"))].sort();
    const summary = [
      table.rows({ search: "applied" }).count(),
      subjects.toLocaleString(),
      new Set(values("paradigm")).size,
      new Set(values("country")).size,
      years.length > 1 ? years[0] + "–" + years.at(-1) : years[0] || "—",
    ];
    document.querySelectorAll("#mt-cards .mt-card-value").forEach((card, i) => {
      card.textContent = summary[i];
    });
    legend.forEach(button => button.setAttribute("aria-pressed", paradigm.search() === button.value));
  }
  table.on("draw", updateSummary);
  updateSummary();
});
