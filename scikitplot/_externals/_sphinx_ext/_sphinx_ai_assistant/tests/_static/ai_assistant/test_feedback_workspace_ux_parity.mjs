import fs from 'node:fs';
const src = fs.readFileSync(process.argv[2], 'utf8');
let passed = 0, failed = 0;
function ok(cond, name) { if (cond) passed++; else { failed++; console.error('FAIL ' + name); } }
function section(a, b, from = 0) {
  const i = src.indexOf(a, from), j = src.indexOf(b, i + 1);
  if (i < 0 || j < 0) throw new Error(`missing section ${a}`);
  return src.slice(i, j);
}

const sheet = section('    function _buildDatasetContributionSheet() {', '    function _buildKeyboardShortcutsSheet() {');
const feedback = section('        function _refreshFeedbackWorkspace() {', '        function _activityCard(kind, item, slot) {', src.indexOf('    function _buildDatasetContributionSheet() {'));
const popup = section('    function _buildFbkFloat(answerIndex, answerText, questionText) {', '    function _buildFeedbackBlock(answerIndex, answerText, questionText) {');

ok(sheet.includes("_workspacePane('feedback')"), 'Feedback remains a first-class workspace pane');
ok(sheet.includes("_workspacePane('contribution')"), 'Contribution remains a sibling workspace pane');
ok(feedback.includes("ai-assistant-panel-contribution-body ai-assistant-panel-feedback-workspace-body"), 'Feedback reuses contribution body rhythm');
ok(!src.includes('Anonymous rating telemetry') && !src.includes('data-feedback-telemetry-toggle') && !src.includes('_setFeedbackPersistMode'), 'retired telemetry control/state machine is absent');

const order = [
  feedback.indexOf("'Current Q&A'"),
  feedback.indexOf("'Maintainer review'"),
  feedback.indexOf("'Inspect payload'"),
  feedback.indexOf("'Review status'")
];
ok(order.every(i => i >= 0), 'all requested Feedback review stages exist');
ok(order.every((v, i) => i === 0 || order[i - 1] < v), 'Feedback stages follow contribution-compatible order');

ok(popup.includes("label: 'Feedback center\\u2026'") && popup.includes("new CustomEvent('ai-assistant-open-feedback-center'"), 'quick popup still provides navigation to full Feedback workspace');

// One field for the comment, below the answer. A second one here lost what was typed.
ok(!/createElement\('(?:textarea|input)'\)/.test(feedback) && !feedback.includes('.message ='), 'the workspace has no field of its own and changes no comment');
ok(feedback.includes('_commentOf(context.answerIndex)'), 'it shows the comment that stands in the form below the answer');
ok(feedback.includes("_giveKeyboard([block.querySelector('.ai-assistant-panel-feedback-text')])"), 'its button leads the keyboard into that field');
ok(!src.includes('changes local feedback immediately'), 'it does not promise what it does not do');
ok(feedback.includes("reviewTitle.textContent = 'Maintainer feedback review'") && feedback.includes("reviewToggle.setAttribute('aria-label', 'Share feedback with maintainers')"), 'Maintainer review owns the single sharing control');
ok(feedback.includes("lifecycle.className = 'ai-assistant-panel-contribution-action-group ai-assistant-panel-feedback-lifecycle'"), 'review lifecycle is folded into Review status');
ok(!feedback.includes("_contributionSection('Review lifecycle'"), 'review lifecycle is no longer a detached peer section');


console.log(`${passed} passed, ${failed} failed`);
if (failed) process.exit(1);
