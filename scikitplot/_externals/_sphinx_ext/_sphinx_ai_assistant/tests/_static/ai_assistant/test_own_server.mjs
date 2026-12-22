// A reader who names a server of their own gets their questions there. Until
// 2026-12 a model of the site kept the address of the site's proxy: the panel
// said "active: Mine" and the questions went to the project.
//
// Usage: node <this file> <path to ai-assistant.js>   (defaults to the runtime)
import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';

const js = fs.readFileSync(process.argv[2] || new URL('../../../_static/ai-assistant.js', import.meta.url), 'utf8');
const take = (name) => {
  const from = js.indexOf(`    function ${name}(`);
  return js.slice(from, js.indexOf('\n    }\n', from) + 7);
};
const SITE = 'https://site.example.com/v1/chat/completions';
const MINE = 'https://mine.example.org/v1/chat/completions';
const OWN = 'https://model.example.net/v1/chat/completions';

function address(model, { source = 'custom', override = null, has = true, legacy = '' } = {}) {
  const context = vm.createContext({
    _EP: { hasProfiles: () => has, getActive: () => 'p', getProfile: () => ({ source }), resolveEndpoint: () => (source === 'build' ? SITE + '?profile' : MINE) },
    _MODEL_STORE: { getOverride: () => override },
  });
  vm.runInContext(take('_readerServer') + take('_modelEndpoint'), context);
  return context._modelEndpoint(model, { panelApiUrl: legacy });
}

// Who decides, from the most exact wish of the reader to the site's default.
{
  const site = { id: 'm', endpoint: SITE };
  assert.equal(address(site), MINE, 'the server of the reader');
  assert.equal(address({ id: 'm' }), MINE);
  assert.equal(address(null), MINE);
  assert.equal(address({ id: 'x', endpoint: OWN, _isCustom: true }), OWN, 'a model the reader gave an address');
  assert.equal(address({ id: 'x', _isCustom: true }), MINE);
  assert.equal(address({ id: 'm', endpoint: OWN }, { override: { endpoint: OWN } }), OWN, 'an address the reader changed');
  assert.equal(address(site, { override: { label: 'New name' } }), MINE, 'another change of the reader is no address');
}

// On a profile of the site everything is as the site says.
{
  assert.equal(address({ id: 'm', endpoint: SITE }, { source: 'build' }), SITE);
  assert.equal(address({ id: 'm' }, { source: 'build' }), SITE + '?profile');
  assert.equal(address({ id: 'm', endpoint: SITE }, { has: false }), SITE);
  assert.equal(address({ id: 'm' }, { has: false, legacy: ' https://old.example.com/chat ' }), 'https://old.example.com/chat');
  assert.equal(address(null, { has: false }), '');
}

// One function decides. A second copy of the order would disagree some day.
{
  const text = js.replace(/\/\*[\s\S]*?\*\//g, '').replace(/(^|\s)\/\/.*$/gm, '');
  const copies = [...text.matchAll(/\(?activeModel\.endpoint \|\| ''\)|String\(activeModel\.endpoint/g)];
  assert.equal(copies.length, 0, 'the address of a model is read in _modelEndpoint only');
  for (const name of ['_panelApiCall', '_zipEditChatTarget', '_whatLeaves', '_stubUsesLocalFallback', '_refreshModelCatalog']) {
    const from = js.indexOf(`function ${name}(`);
    assert.ok(js.slice(from, js.indexOf('\n    }\n', from)).includes('_modelEndpoint('), name);
  }
  assert.ok(/_EP\.onChange\(function \(\) \{\s*Promise\.resolve\(_modelCatalogPending\)/.test(js), 'another server: its models are asked for');
  assert.ok(take('_buildModelInfo').includes('!_readerServer(activeModel)'), 'the address of the reader is in no record that leaves');
}
console.log('3 passed, 0 failed');  // the three blocks above; a wrong one ends the run
