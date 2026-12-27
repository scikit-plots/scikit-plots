// A ZIP that cannot be opened is in the question once, and the message has words.
//
// *Inspect contents* put a broken ZIP into the question a second time, and told
// "ZIP browsing was blocked (ZIP_EOCD_MISSING)". The reader, the staging and the
// list of files are the shipped ones here; only the drawing is left out.
import fs from 'node:fs';
import vm from 'node:vm';
import { shipped } from './_shipped.mjs';
const src = fs.readFileSync(process.argv[2], 'utf8');
let pass = 0, fail = 0;
const t = (name, got, want = true) => { if (JSON.stringify(got) === JSON.stringify(want)) { pass++; console.log('ok   ' + name); } else { fail++; console.log(`  FAIL ${name}\n       got  ${JSON.stringify(got)}\n       want ${JSON.stringify(want)}`); } };

const SAYS = 'This ZIP cannot be opened here. It stays in your question as it is.';
const LIMITS = [...src.matchAll(/^ {4}var (_ATTACHMENT_[A-Z0-9_]+) = [^;]+;/gm)].map((found) => found[0]).join('\n');

/** An empty question, with the shipped functions from the button to the list of files. */
function question() {
  const told = [], logged = [];
  const space = shipped(src, [
    '_queueZipImport', '_inspectZipArchive', '_readAttachmentBlobSlice', '_zipU16', '_zipU32', '_zipDecodeName', '_zipEntryReject',
    '_attachmentIsZipCandidate', '_attachmentSafeName', '_attachmentSafeRelativePath', '_attachmentPathAlias', '_attachmentGuessMimeFromName',
    '_attachmentZipImportJob', '_stageComposerFiles', '_attachmentClassifyMetadata', '_attachmentIsPdfCandidate', '_attachmentIsImage',
    '_attachmentIsRasterPreview', '_attachmentIsText',
    '_attachmentImportReservationCount', '_attachmentImportOutstandingCount', '_attachmentImportQueueFullNotice', '_attachmentImportKindOutstandingCount',
    '_attachmentImportDirectoryFullNotice', '_reserveAttachmentImportInventory', '_releaseAttachmentImportReservation', '_enqueueAttachmentImportJob',
  ], {
    TextDecoder, Blob, document: { activeElement: null }, console: { warn: (text) => logged.push(text) },
    showProblem: (text) => told.push(['problem', text]), showNotification: (text) => told.push(['news', text]),
    _attachmentStageGeneration: 1, _attachmentStagePending: 0, _attachmentStageQueue: Promise.resolve(), _attachmentMutationRevision: 0,
    _attachmentImportReservationSeq: 0, _attachmentImportState: { active: null, queue: [], reservations: {} }, _composerAttachments: [],
    _updateAttachmentStageUi() {}, _renderComposerAttachments() {}, _attachmentImportAdvance() {},
    _ensureAttachmentImportLayer: () => space._attachmentImportState,
  });
  vm.runInContext(LIMITS, space);
  return Object.assign(space, {
    told, logged,
    add: (...files) => space._stageComposerFiles(files),
    inspect: (file) => space._queueZipImport(file, space._attachmentStageGeneration),
    files: () => space._composerAttachments.map((item) => [item.name, item.sourceKind]),
    // Nothing waits and no place is taken when it is over.
    rests: () => [space._attachmentStagePending, Object.keys(space._attachmentImportState.reservations).length],
  });
}

/** A ZIP with one file of five bytes. *entries* is what its last lines claim to hold. */
function zip({ name = 'a.txt', locked = false, entries = 1 } = {}) {
  const path = Buffer.from(name), local = Buffer.alloc(30), central = Buffer.alloc(46), end = Buffer.alloc(22), text = Buffer.from('hello');
  local.writeUInt32LE(0x04034b50, 0); local.writeUInt16LE(20, 4); local.writeUInt16LE(locked ? 1 : 0, 6);
  local.writeUInt32LE(0x3610a686, 14); local.writeUInt32LE(5, 18); local.writeUInt32LE(5, 22); local.writeUInt16LE(path.length, 26);
  central.writeUInt32LE(0x02014b50, 0); central.writeUInt16LE(20, 4); central.writeUInt16LE(20, 6); central.writeUInt16LE(locked ? 1 : 0, 8);
  central.writeUInt32LE(0x3610a686, 16); central.writeUInt32LE(5, 20); central.writeUInt32LE(5, 24); central.writeUInt16LE(path.length, 28);
  end.writeUInt32LE(0x06054b50, 0); end.writeUInt16LE(entries, 8); end.writeUInt16LE(entries, 10);
  end.writeUInt32LE(46 + path.length, 12); end.writeUInt32LE(35 + path.length, 16);
  return Buffer.concat([local, path, text, central, path, end]);
}
const file = (bytes, name = 'broken.zip') => new File([bytes], name, { type: 'application/zip' });
const broken = () => file(zip().subarray(0, 20));

// It is in the question, and cannot be opened: broken, empty, too many files, a kind that is not read.
for (const [what, bytes, code] of [
  ['a broken ZIP', zip().subarray(0, 20), 'ZIP_EOCD_MISSING'], ['an empty file', '', 'ZIP_EOCD_MISSING'],
  ['a ZIP with too many files', zip({ entries: 4097 }), 'ZIP_TOO_MANY_ENTRIES'], ['a ZIP64', zip({ entries: 0xffff }), 'ZIP64_UNSUPPORTED'],
]) {
  const page = question(), one = file(bytes);
  await page.add(one); await page.inspect(one);
  t(what + ' is in the question once', page.files(), [['broken.zip', '']]);
  t(what + ' is told in words', page.told, [['problem', SAYS]]);
  t(what + ' has its code in the console', page.logged, ['[ai-assistant] ZIP not opened: ' + code]);
  await page.inspect(one);
  t(what + ' is there once, also when somebody presses again', page.files().length, 1);
  t(what + ' leaves nothing behind', page.rests(), [0, 0]);
}

// It comes from an earlier question: then it is added, once.
{
  const page = question(), one = broken();
  await page.inspect(one);
  t('a broken ZIP of an earlier question is added', page.files(), [['broken.zip', 'zip-invalid']]);
  await page.inspect(one);
  t('... once', [page.files().length, page.told], [1, [['problem', SAYS], ['problem', SAYS]]]);
}

// The same name is not the same file.
{
  const page = question();
  await page.add(broken()); await page.inspect(broken());
  t('two files with one name are two files', page.files().map(([name]) => name), ['broken.zip', 'broken.zip']);
}

// A full question takes no file, so nothing "stays" in it.
{
  const page = question();
  await page.add(...Array.from({ length: page._ATTACHMENT_MAX_FILES }, (_, number) => file(zip(), `${number}.zip`)));
  page.told.length = 0;
  await page.inspect(broken());
  t('a full question does not say that the ZIP is in it', page.told.map(([kind, text]) => [kind, text.replace(/\d+/, 'N')]), [['problem', 'Remove an attachment before adding another. Maximum N files.']]);
  t('... and is as full as before', page.files().length, page._ATTACHMENT_MAX_FILES);
}

// A new chat begins while the ZIP is read: it hears nothing of the old one.
{
  const page = question(), one = broken();
  await page.add(one);
  const read = page.inspect(one);
  page._attachmentStageGeneration++; page._composerAttachments = [];
  await read;
  t('a new chat gets neither the file nor the message', [page.files(), page.told], [[], []]);
}

// What can be opened is opened as before.
for (const [what, made] of [['a good ZIP', {}], ['a ZIP with a password', { locked: true }], ['a ZIP in a ZIP', { name: 'inner.zip' }]]) {
  const page = question(), one = file(zip(made), 'files.zip');
  await page.add(one); await page.inspect(one);
  t(what + ' is shown, and is in the question once', [page.files().length, page.told.map(([kind]) => kind), page.logged], [1, ['news'], []]);
  t(what + ' has its list', (page._attachmentImportState.active || { entries: [] }).entries.length, 1);
}
console.log(`\n${pass} passed, ${fail} failed`); process.exit(fail ? 1 : 0);
