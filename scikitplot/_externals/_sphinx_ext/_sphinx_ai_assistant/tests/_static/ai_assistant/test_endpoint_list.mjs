// The services of a profile stand in a list that fits a narrow panel.
//
// They were a table of 725px in a panel with room for 292: the address and
// everything that can be done with it were out of sight at the right.
// Runs the function of the real file over a small stand-in for the page.
//
// Usage: node <this file> <path to ai-assistant.js>   (defaults to the runtime)
import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';

const js = fs.readFileSync(process.argv[2] || new URL('../../../_static/ai-assistant.js', import.meta.url), 'utf8');
const css = fs.readFileSync(new URL('../../../_static/ai-assistant.css', import.meta.url), 'utf8');
const from = js.indexOf('        function _buildEndpointList(');
const code = js.slice(from, js.indexOf('\n        }\n', from) + 11);

class El {
  constructor(tag) { this.tag = tag; this.children = []; this.attributes = {}; this.className = ''; }
  set textContent(text) { this.children = text ? [text] : []; }
  get textContent() { return this.children.map((c) => (typeof c === 'string' ? c : c.textContent)).join(''); }
  setAttribute(key, value) { this.attributes[key] = value; }
  appendChild(child) { this.children.push(child); return child; }
}
const services = { chat: 'https://chat.example.com/v1/chat/completions', share: '', learn: '/v1/learn', deep: 'http://a.b:8/x//y/' };
const context = vm.createContext({
  document: { createElement: (tag) => new El(tag), createTextNode: (text) => text },
  _FEATURE_DEFS: Object.keys(services).map((key) => ({ key, label: `Name of ${key}` })),
  _resolveFeatureEndpoint: (fd, profile) => (profile === 'mine' ? services[fd.key] : ''),
  _makeEndpointValue: (url, label, className) => Object.assign(new El('a'), { className, href: url, textContent: url }),
  _makeEndpointActionGroup: (get, label, withHealth, hooks) => Object.assign(new El('div'), { className: 'actions', get, withHealth, hooks }),
});
vm.runInContext(code, context);
const health = { makeStatus: (url) => Object.assign(new El('span'), { className: 'health', url }), makeHooks: (url) => ({ url }) };
const kinds = (item) => item.children.map((c) => c.className.replace('ai-assistant-panel-ep-', '')).join(' ');

const list = context._buildEndpointList('mine', 'Services of mine', health);
assert.equal(list.tag, 'ul');
assert.equal(list.attributes['aria-label'], 'Services of mine');
assert.equal(list.children.length, 4, 'every service, also one without an address');
const [chat, share, learn, deep] = list.children;
assert.equal(kinds(chat), 'service-name health service-url actions');
assert.equal(chat.children[0].textContent, 'Name of chat');
assert.equal(chat.children[3].get(), services.chat);
assert.equal(chat.children[3].withHealth, true);
assert.equal(chat.children[3].hooks.url, services.chat, 'a test of one service shows its result there');

// Without an address: it says so, and there is nothing to press.
assert.equal(kinds(share), 'service-name route-health');
assert.equal(share.children[1].textContent, 'Not configured');

// The address is whole, and may break after a slash.
for (const [item, url, parts] of [[chat, services.chat, 4], [learn, services.learn, 3], [deep, services.deep, 3]]) {
  const address = item.children[2];
  assert.equal(address.textContent, url);
  assert.equal(address.children.filter((c) => typeof c === 'string').length, parts, url);
  assert.ok(address.children.every((c, at) => (at % 2 ? c.tag === 'wbr' : typeof c === 'string')), url);
}

// On the card of a profile nothing is tested.
const card = context._buildEndpointList('mine', 'x', null).children[0];
assert.equal(kinds(card), 'service-name service-url actions');
assert.equal(card.children[2].withHealth, false);

assert.doesNotMatch(js, /priority: 'P\d'/, 'codes of our own planning are not for readers');
assert.equal((js.match(/_buildEndpointList\(/g) || []).length, 3, 'one function for the profile in use and for the cards');
const rule = css.slice(css.indexOf('.ai-assistant-panel-ep-service-url {\n    grid'), css.indexOf('}', css.indexOf('.ai-assistant-panel-ep-service-url {\n    grid')));
assert.match(rule, /overflow-wrap: anywhere/);
console.log('1 passed, 0 failed');  // a wrong list ends the run
