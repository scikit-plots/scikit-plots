// Run 63 post-upload audit: pending FileReader work must gate Send, and
// Retry/Edit must preserve canonical attachment context without flattening it
// into the textarea/question limit.
import fs from 'node:fs';
const js = fs.readFileSync(process.argv[2], 'utf8');
const cssPath = process.argv[3] || process.argv[2].replace(/ai-assistant\.js$/, 'ai-assistant.css');
const css = fs.readFileSync(cssPath, 'utf8');
let pass=0, fail=0;
function t(name, got, want=true) {
  if (got === want) pass++;
  else { fail++; console.log(`  FAIL ${name}\n       got  ${JSON.stringify(got)}\n       want ${JSON.stringify(want)}`); }
}

t('pending counter exists', js.includes('var _attachmentStagePending = 0'));
t('queue marks staging pending before async work', /function _queueComposerFiles[\s\S]*?_attachmentStagePending\+\+[\s\S]*?_updateAttachmentStageUi\(\)/.test(js));
t('pending count clears in finally for current generation', js.includes('_attachmentStagePending = Math.max(0, _attachmentStagePending - 1)'));
t('clear invalidates pending staging state', /function _clearComposerAttachments[\s\S]*?_attachmentStagePending = 0/.test(js));
t('send refuses to race pending attachment reads', /async function _sendQuestion[\s\S]*?if \(_attachmentStagePending > 0\)[\s\S]*?Attachments are still being prepared/.test(js));
t('composer exposes accessible staging status', js.includes("attachmentStageStatus.setAttribute('role', 'status')") && js.includes("'Preparing attachments\\u2026'"));
t('send button exposes pending state', js.includes("sendBtn.toggleAttribute('data-attachment-pending', pending)"));
t('request completion respects pending staging', js.includes('sendBtn.disabled = pending && !_answerRuns()'));
t('pending status has styling', css.includes('.ai-assistant-panel-attachment-stage-status'));

t('asking again, from the question and from its answer, takes the message itself', js.split('_askAgain(question);').length === 2 && js.split('_askAgain(entry);').length === 2);
t('nothing of a former question hides in the text field', !js.includes('_composerReplayAttachmentContext'));
t('canonical attachment split helper exists', js.includes('function _splitQuestionWithAttachments(canonicalText)'));
t('submit awaits effective staged plus replay plan from one Send-time snapshot', /var attachmentPlan = await _prepareComposerEffectiveAttachmentPlan\([\s\S]*?attachmentSnapshot,[\s\S]*?replayAttachmentSnapshot[\s\S]*?\);/.test(js));
t('new staged files take priority under total cap', /function _prepareComposerEffectiveAttachmentPlan[\s\S]*?_prepareComposerAttachmentPlan[\s\S]*?_mergeAttachmentContexts\(plan\.text, sourceReplayContext\)/.test(js));

console.log(`${pass} passed, ${fail} failed`);
if (fail) process.exit(1);
