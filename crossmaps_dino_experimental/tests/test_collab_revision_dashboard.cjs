const assert = require("node:assert/strict");
const { test } = require("node:test");
const { alignmentDecision, decisionHistoryContent, installDecisionHistory } = require("../collab_dashboard/app.js");

const model = (status, active, props = {}) => alignmentDecision({
  constraints: [{ kind: "loop", active }],
  alignment_revision: { status, ...props },
});

test("legacy and unknown states do not fabricate an alignment decision", () => {
  for (const state of [{}, { alignment_revision: null }, { alignment_revision: { status: "constructor" } }]) {
    assert.equal(alignmentDecision(state), null);
  }
});
test("active, challenged, switched and withdrawn are distinct from proposed geometry", () => {
  const challenged = model("challenged", true, { incumbent_support: 4, challenger_support: 2 });
  assert.match(challenged.label, /under review/);
  assert.match(challenged.map, /uses the active constraints/);
  assert.match(challenged.map, /not drawn as confirmed/);
  assert.equal(challenged.challenger, 2);
  assert.match(model("withdrawn", false).map, /No confirmed.*local rover maps are preserved/);
  assert.match(model("switched", true).label, /replaced/);
  assert.match(model("stable", true).label, /retained/);
  assert.match(model("pinned", true).label, /Operator/);
  assert.match(model("waiting", false).label, /Awaiting/);
});
test("bounded newest-first history and plain escaped reasons; no truth or private fields rendered", () => {
  const history = Array.from({length: 24}, (_, revision) => ({ action: "withdraw", revision, reason: "<img onerror=x>" }));
  const snap = { constraints: [], simulation_evaluation: { oracle: "UNPUBLISHED" },
    alignment_revision: { status: "withdrawn", reason: "contradictory_views", incumbent_support: 0,
      challenger_support: "?", untrusted: "UNPUBLISHED", history } };
  const view = alignmentDecision(snap), markup = decisionHistoryContent(view);
  assert.equal(view.history.length, 20); assert.equal(view.history[0].revision, 23);
  assert.equal(history[0].revision, 0, "do not mutate persisted order");
  assert.equal(view.incumbent, 0); assert.equal(view.challenger, null);
  assert.match(markup, /contradictory views/); assert.match(markup, /&lt;img/);
  assert.doesNotMatch(markup, /<img|UNPUBLISHED/);
});
test("independent graph path isn't called an operator pin; reviews use current-session rover names", () => {
  const state = { robots: [{robot_id:"A",source_id:"s1"},{robot_id:"B",source_id:"s2"}],
    alignment_revision:{status:"pinned",reason:"independent_graph_path_present",sessions:["s1","s2"],
      history:[{action:"switch",reason:"independent_dominant_alignment",sessions:["s2","s1"]}]} };
  const decision = alignmentDecision(state);
  assert.equal(decision.pair, "A ↔ B");
  assert.doesNotMatch(decision.label, /operator/i);
  assert.equal(decision.history[0].action, "Placement replaced");
  assert.equal(decision.history[0].pair, "B ↔ A");
  assert.match(decision.history[0].reason, /group of independent measurements/);
});
test("polling doesn't overwrite an open history snapshot; a missing/new generation clears it", () => {
  const nodes = {};
  function get(id) {
    return nodes[id] ??= { dataset:{}, hidden:true, open:false, innerHTML:"", listeners:{},
      addEventListener(event, f) { this.listeners[event] = f; }, showModal() { this.open = true; },
      close() { this.open = false; }, replaceChildren() { this.innerHTML = ""; } };
  }
  const controller = installDecisionHistory(get);
  const d = (status) => ({ constraints: [], alignment_revision: { status } });
  controller.update(d("stable")); assert.equal(get("alignment-decision").hidden, false);
  get("alignment-history-open").listeners.click();
  const body = get("alignment-history-content"), first = body.innerHTML;
  controller.update(d("withdrawn"));
  assert.equal(body.innerHTML, first); assert.match(get("alignment-decision-label").textContent, /withdrawn/);
  get("alignment-history-close").listeners.click(); get("alignment-history-open").listeners.click();
  assert.match(body.innerHTML, /withdrawn/);
  controller.reset(); assert.equal(body.innerHTML, ""); assert.equal(get("alignment-history").open, false);
  controller.update({}); assert.equal(get("alignment-decision").hidden, true);
});
