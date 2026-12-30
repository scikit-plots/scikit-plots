/* A page without a browser: enough DOM to run the scripts of AI Learn in Node, on the
 * real templates. There is no layout, no style and no network, and a selector that it
 * does not know throws. How a page looks and feels is tested in a real browser
 * (tools/maint_tools/docs_stack_ui_data/cases/learn.json).
 *
 * `new Page(html)` gives {document, Event}; `page.press(selector)` clicks as a reader does. With
 * `page.document.keyboard` on, the focus is one that shows. Nothing is near or far here, so a test says with
 * `page.near = node => ...` what an IntersectionObserver would see, and with `page.scrolled()` that it may
 * have changed. `document.place = node => ({top, bottom})` says where something stands in the window.
 *
 * Time stands still while something is left to do. `setTimeout` is the one of this file: when all promises have
 * settled, the timer that is due first fires, and no real time goes by. So `await wait(10)` comes after everything
 * that takes less than 10 ms, on a busy computer as well.
 */
'use strict';

{  // Its names are its own.
  const timers = new Map();
  let now = 0, last = 0, ticking = false;
  const tick = () => {
    const [first] = [...timers].sort(([one, a], [other, b]) => a.at - b.at || one - other);
    if (!first) { ticking = false; return; }
    timers.delete(first[0]);
    now = first[1].at;
    setImmediate(tick);  // Comes after every promise that this one settles, and also when it throws.
    first[1].act();
  };
  globalThis.setTimeout = (act, ms = 0, ...given) => {
    timers.set(++last, {at: now + Math.max(1, Number(ms) || 0), act: () => act(...given)});
    if (!ticking) { ticking = true; setImmediate(tick); }
    return last;
  };
  globalThis.clearTimeout = timer => { timers.delete(timer); };
}

const VOID = new Set(['input', 'br', 'img', 'hr', 'meta', 'link', 'source']), RAW = new Set(['script', 'style', 'textarea']);
const ENTITIES = {amp: '&', lt: '<', gt: '>', quot: '"', apos: "'", nbsp: '\u00a0'};
const decode = text => text.replace(/&(?:#(\d+)|(\w+));/g, (all, code, name) => code ? String.fromCodePoint(Number(code)) : ENTITIES[name] ?? all);
const camel = name => name.replace(/-([a-z])/g, (_, letter) => letter.toUpperCase());
const dashes = name => name.replace(/[A-Z]/g, letter => `-${letter.toLowerCase()}`);

// Selectors: lists, descendants, children, and in one part a tag, .class, #id, [attribute], :checked, :scope, :focus-visible and :not().
const PART = /^(?:([a-z][\w-]*|\*)|\.([\w-]+)|#([\w-]+)|\[([\w-]+)(?:([\^*]?=)["']?([^"'\]]*)["']?)?\]|:(checked|scope|focus-visible)|:not\(([^)]*)\))/i;
function compile(selector) {
  return selector.split(/,(?![^[(]*[\])])/).map(one => one.trim().split(/\s*(>)\s*|\s+(?![^[]*\])/).filter(Boolean).map(part => {
    if (part === '>') return part;
    const tests = [];
    for (let rest = part, found; rest; rest = rest.slice(found[0].length)) {
      found = PART.exec(rest);
      if (!found) throw new Error(`This page does not know the selector ${selector}`);
      const [, tag, name, id, attribute, how, value, state, not] = found;
      if (tag) tests.push(node => tag === '*' || node.tagName === tag.toUpperCase());
      else if (name) tests.push(node => node.className.split(/\s+/).includes(name));
      else if (id) tests.push(node => node.id === id);
      else if (attribute) {
        tests.push(node => {
          const now = node.getAttribute(attribute);
          return now !== null && (!how || (how === '=' ? now === value : how === '^=' ? now.startsWith(value) : now.includes(value)));
        });
      } else if (state === 'focus-visible') tests.push(node => Boolean(node.ownerDocument.keyboard) && node.ownerDocument.activeElement === node);
      else if (state) tests.push((node, scope) => state === 'scope' ? node === scope : node.checked);
      else { const no = compile(not); tests.push((node, scope) => !matches(node, no, scope)); }
    }
    return (node, scope) => tests.every(test => test(node, scope));
  }));
}
function matches(node, compiled, scope) {
  const fits = (at, steps) => {
    const step = steps[steps.length - 1], before = steps.slice(0, -1);
    if (!(at instanceof Element) || !step(at, scope)) return false;
    if (!before.length) return true;
    if (before[before.length - 1] === '>') return fits(at.parentNode, before.slice(0, -1));
    for (let up = at.parentNode; up; up = up.parentNode) if (fits(up, before)) return true;
    return false;
  };
  return compiled.some(steps => fits(node, steps));
}

/** Nobody sees it: it is hidden, or in a closed <details> below the summary. */
function away(node) {
  for (let at = node; at instanceof Element; at = at.parentNode) {
    if (at.hidden || (at.parentNode?.tagName === 'DETAILS' && !at.parentNode.open && at.tagName !== 'SUMMARY')) return true;
  }
  return false;
}

class Parent {
  constructor(document) { this.ownerDocument = document; this.childNodes = []; this.parentNode = null; this.listeners = {}; this.captures = {}; }
  get children() { return this.childNodes.filter(node => node instanceof Element); }
  get firstElementChild() { return this.children[0] || null; }
  get textContent() { return this.childNodes.map(node => node.textContent).join(''); }
  set textContent(text) { this.replaceChildren(...(text === '' || text == null ? [] : [String(text)])); }
  get parentElement() { return this.parentNode instanceof Element ? this.parentNode : null; }
  * walk() { for (const child of this.children) { yield child; yield* child.walk(); } }
  querySelectorAll(selector) { const compiled = compile(selector); return [...this.walk()].filter(node => matches(node, compiled, this)); }
  querySelector(selector) { return this.querySelectorAll(selector)[0] || null; }
  contains(node) { for (let at = node; at; at = at.parentNode) if (at === this) return true; return false; }
  insertBefore(node, before) {
    const nodes = node instanceof Fragment ? [...node.childNodes] : [typeof node === 'object' ? node : new Text(String(node))];
    for (const item of nodes) {
      item.remove?.();
      this.childNodes.splice(before ? this.childNodes.indexOf(before) : this.childNodes.length, 0, item);
      item.parentNode = this;
    }
    if (nodes.length) this.ownerDocument?.changed?.(this);
    return node;
  }
  append(...nodes) { for (const node of nodes) this.insertBefore(node, null); }
  replaceChildren(...nodes) { for (const node of [...this.childNodes]) node.remove(); this.append(...nodes); }
  get lastElementChild() { return this.children.pop() || null; }
  addEventListener(type, listener, how) { ((how === true || how?.capture ? this.captures : this.listeners)[type] ||= new Set()).add(listener); }
  removeEventListener(type, listener) { this.listeners[type]?.delete(listener); }
  dispatchEvent(event) {
    event.target = this;
    const down = [];
    for (let at = this; at; at = at.parentNode) down.unshift(at);
    for (const at of down) for (const listener of at.captures[event.type] || []) listener.call(at, event);
    for (let at = this; at; at = event.bubbles && !event.stopped ? at.parentNode : null) for (const listener of [...at.listeners[event.type] || [], at[`on${event.type}`] || (() => {})]) listener.call(at, event);
    return !event.defaultPrevented;
  }
}
const withPlace = Base => class extends Base {
  remove() { if (this.parentNode) this.parentNode.childNodes = this.parentNode.childNodes.filter(node => node !== this); this.parentNode = null; }
  before(...nodes) { for (const node of nodes) this.parentNode.insertBefore(node, this); }
  after(...nodes) { const next = this.nextSibling; for (const node of nodes) this.parentNode.insertBefore(node, next); }
  get nextSibling() { const all = this.parentNode.childNodes; return all[all.indexOf(this) + 1] || null; }
  replaceWith(...nodes) { this.before(...nodes); this.remove(); }
};
class Text extends withPlace(class {}) {
  constructor(text) { super(); this.textContent = text; this.parentNode = null; }
  cloneNode() { return new Text(this.textContent); }
}
class Fragment extends Parent {
  cloneNode(deep) { const copy = new Fragment(this.ownerDocument); if (deep) copy.append(...this.childNodes.map(node => node.cloneNode(true))); return copy; }
}
class Element extends withPlace(Parent) {
  constructor(document, tag) {
    super(document);
    this.tagName = tag.toUpperCase(); this.attributes = {};
    if (tag === 'template') this.content = new Fragment(document);
    // data-state <-> dataset.state
    this.dataset = new Proxy({}, {
      get: (_, name) => typeof name === 'string' ? this.attributes[`data-${dashes(name)}`] : undefined,
      set: (_, name, value) => { this.attributes[`data-${dashes(name)}`] = String(value); return true; },
      deleteProperty: (_, name) => { delete this.attributes[`data-${dashes(name)}`]; return true; },
      ownKeys: () => Object.keys(this.attributes).filter(name => name.startsWith('data-')).map(name => camel(name.slice(5))),
      getOwnPropertyDescriptor: () => ({enumerable: true, configurable: true}),
    });
    this.classList = {
      add: name => { this.className = [...new Set([...this.className.split(/\s+/), name])].filter(Boolean).join(' '); },
      remove: name => { this.className = this.className.split(/\s+/).filter(item => item !== name).join(' '); },
      contains: name => this.className.split(/\s+/).includes(name),
      toggle: (name, on = !this.classList.contains(name)) => { this.classList[on ? 'add' : 'remove'](name); return on; },
      [Symbol.iterator]: () => this.className.split(/\s+/).filter(Boolean)[Symbol.iterator](),
    };
  }
  getAttribute(name) { return this.attributes[name] ?? null; }
  hasAttribute(name) { return name in this.attributes; }
  setAttribute(name, value) { this.attributes[name] = String(value); }
  removeAttribute(name) { delete this.attributes[name]; }
  toggleAttribute(name, on = !(name in this.attributes)) { if (on) this.setAttribute(name, ''); else this.removeAttribute(name); return on; }
  matches(selector) { return matches(this, compile(selector), this); }
  closest(selector) { const compiled = compile(selector); for (let at = this; at instanceof Element; at = at.parentNode) if (matches(at, compiled, this)) return at; return null; }
  cloneNode(deep) {
    const copy = new Element(this.ownerDocument, this.tagName.toLowerCase());
    Object.assign(copy.attributes, this.attributes);
    if (this.content) copy.content = this.content.cloneNode(true);
    if (deep) copy.append(...this.childNodes.map(node => node.cloneNode(true)));
    return copy;
  }
  get nextElementSibling() { const all = this.parentNode.children; return all[all.indexOf(this) + 1] || null; }
  get previousElementSibling() { const all = this.parentNode.children; return all[all.indexOf(this) - 1] || null; }
  get type() { return this.attributes.type || (this.tagName === 'BUTTON' ? 'submit' : this.tagName === 'INPUT' ? 'text' : ''); }
  set type(value) { this.attributes.type = value; }
  get options() { return this.querySelectorAll('option'); }
  get selectedOptions() { return this.options.filter(node => node.value === this.value).slice(0, 1); }
  get selectedIndex() { return this.options.findIndex(node => node.value === this.value); }
  get text() { return this.textContent.trim(); }
  get defaultChecked() { return this.hasAttribute('checked'); }
  get checked() { return this.isChecked ?? this.defaultChecked; }
  set checked(on) {
    // Of the radio buttons of one name, one is set.
    if (on && this.type === 'radio') for (const other of (this.closest('form') || this.ownerDocument).querySelectorAll('input')) if (other.type === 'radio' && other.name === this.name) other.isChecked = false;
    this.isChecked = Boolean(on);
  }
  get value() {
    // A value that no option has leaves nothing chosen, as in a browser.
    if (this.tagName === 'SELECT') { const {options} = this; return options.length && options.every(node => node.isSelected === false) ? '' : (options.find(node => node.isSelected) || options.find(node => node.hasAttribute('selected')) || options[0])?.value ?? ''; }
    return this.typed ?? (this.tagName === 'TEXTAREA' ? this.textContent : this.attributes.value ?? (this.tagName === 'OPTION' ? this.textContent.trim() : ''));
  }
  set value(value) {
    if (this.tagName === 'SELECT') for (const node of this.options) node.isSelected = node.value === String(value);
    else this.typed = String(value);
  }
  get elements() {
    // A field also belongs to the form that it names, wherever it stands.
    const kinds = 'input, textarea, select, button', named = this.id ? this.ownerDocument.querySelectorAll(kinds).filter(node => node.getAttribute('form') === this.id) : [];
    const fields = [...this.querySelectorAll(kinds).filter(node => !node.hasAttribute('form')), ...named];
    return Object.assign(fields, Object.fromEntries(fields.filter(node => node.name).map(node => [node.name, node])));
  }
  focus() { if (!this.disabled && !away(this)) this.ownerDocument.activeElement = this; }
  scrollIntoView() {}
  getBoundingClientRect() { return this.ownerDocument.place?.(this) || {top: 0, bottom: 1}; }
  setCustomValidity(text) { this.validity = text; }
  requestSubmit() { this.dispatchEvent(new Event('submit', {bubbles: true})); }
  click() {
    if (this.disabled) return;
    if (this.tagName === 'SUMMARY') this.parentNode.open = !this.parentNode.open;
    if (this.tagName === 'INPUT' && (this.type === 'checkbox' || (this.type === 'radio' && !this.checked))) {
      this.checked = !this.checked;
      for (const type of ['input', 'change']) this.dispatchEvent(new Event(type, {bubbles: true}));
    }
    if (this.dispatchEvent(new Event('click', {bubbles: true})) && this.type === 'submit') this.closest('form')?.requestSubmit();
  }
}
for (const name of ['id', 'name', 'title', 'href', 'src', 'alt', 'className', 'max', 'start']) {
  const attribute = name === 'className' ? 'class' : name;
  Object.defineProperty(Element.prototype, name, {get() { return this.attributes[attribute] ?? ''; }, set(value) { this.attributes[attribute] = String(value); }});
}
for (const name of ['hidden', 'disabled', 'open', 'selected']) {
  Object.defineProperty(Element.prototype, name, {get() { return name in this.attributes; }, set(on) { if (on) this.attributes[name] = ''; else delete this.attributes[name]; }});
}
class Event {
  constructor(type, {bubbles = false} = {}) { this.type = type; this.bubbles = bubbles; this.defaultPrevented = false; }
  preventDefault() { this.defaultPrevented = true; }
  stopPropagation() { this.stopped = true; }
}

function parse(html, document, root) {
  const open = [root], TOKEN = /<!--[^]*?-->|<\/([a-z][\w-]*)\s*>|<([a-z][\w-]*)((?:\s+[^\s=>"']+(?:\s*=\s*(?:"[^"]*"|'[^']*'|[^\s"'>]+))?)*)\s*(\/?)>|[^<]+|</gi;
  const top = () => { const node = open[open.length - 1]; return node.content || node; };
  for (let token; (token = TOKEN.exec(html));) {
    const [all, closed, tag, attributes, self] = token;
    if (closed) {
      if (open[open.length - 1].tagName !== closed.toUpperCase()) throw new Error(`</${closed}> ends <${open[open.length - 1].tagName}> near ${html.slice(token.index - 80, token.index + 20)}`);
      open.pop();
    } else if (tag) {
      const node = new Element(document, tag.toLowerCase());
      for (const [, name, , double, single, bare] of attributes.matchAll(/([^\s=>"']+)(\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'>]+)))?/g)) node.attributes[name] = decode(double ?? single ?? bare ?? '');
      top().append(node);
      if (RAW.has(tag.toLowerCase())) {
        const end = html.toLowerCase().indexOf(`</${tag.toLowerCase()}`, TOKEN.lastIndex), text = html.slice(TOKEN.lastIndex, end);
        node.append(tag.toLowerCase() === 'textarea' ? decode(text) : text);
        TOKEN.lastIndex = html.indexOf('>', end) + 1;
      } else if (!VOID.has(tag.toLowerCase()) && !self) open.push(node);
    } else if (!all.startsWith('<!--')) top().append(decode(all));
  }
  if (open.length > 1) throw new Error(`<${open[open.length - 1].tagName}> has no end`);
}

class Page {
  constructor(html) {
    const document = new Parent(null);
    Object.assign(document, {
      createElement: tag => new Element(document, tag), createTextNode: text => new Text(text),
      createElementNS: (_, tag) => new Element(document, tag),
      getElementById: id => document.querySelectorAll('*').find(node => node.id === id) || null,
    });
    this.document = document;
    this.Event = Event;
    this.CustomEvent = class extends Event { constructor(type, more = {}) { super(type, more); this.detail = more.detail; } };
    this.near = () => false;
    const page = this, observers = new Set(), once = new Set();
    this.scrolled = () => { const acts = [...once]; once.clear(); acts.forEach(act => act()); observers.forEach(one => one.look()); };
    // The window: a script may ask to be told once when the reader scrolls.
    this.addEventListener = (type, act, options) => { if (type === 'scroll' && options?.once) once.add(act); };
    // As in a browser: it reports what it sees first, and then only what has changed.
    this.IntersectionObserver = class {
      constructor(report) { this.report = report; this.seen = new Map(); observers.add(this); }
      observe(node) { if (!this.seen.has(node)) this.seen.set(node, null); setTimeout(() => this.look()); }
      unobserve(node) { this.seen.delete(node); }
      look() {
        const entries = [...this.seen.keys()].map(target => ({target, isIntersecting: !target.closest('[hidden]') && page.near(target)}));
        const news = entries.filter(entry => this.seen.get(entry.target) !== entry.isIntersecting);
        news.forEach(entry => this.seen.set(entry.target, entry.isIntersecting));
        if (news.length) this.report(news);
      }
    };
    // Tells, once all scripts are done, that something was put into a node or below it.
    const watched = new Set();
    this.MutationObserver = class {
      constructor(report) { this.report = report; this.nodes = new Set(); watched.add(this); }
      observe(node) { this.nodes.add(node); }
      disconnect() { this.nodes.clear(); }
    };
    document.changed = where => {
      for (const one of watched) if (!one.due && [...one.nodes].some(node => node.contains(where))) { one.due = true; Promise.resolve().then(() => { one.due = false; one.report([]); }); }
    };
    const body = new Element(document, 'body');
    document.append(body);
    Object.assign(document, {body, activeElement: body});
    parse(html, document, body);
  }
  press(selector) {
    const node = this.document.querySelector(selector);
    if (!node || node.disabled || away(node)) throw new Error(`Nobody can press ${selector}`);
    node.focus();
    node.click();
  }
  /** What a reader sees of an element: hidden parts, scripts and templates are left out. */
  words(selector) {
    const read = node => !(node instanceof Element) ? node.textContent : away(node) || ['SCRIPT', 'TEMPLATE', 'STYLE'].includes(node.tagName) ? '' : ` ${node.childNodes.map(read).join('')} `;
    const node = this.document.querySelector(selector);
    return node && !away(node) ? read(node).replace(/\s+/g, ' ').trim() : null;
  }
}
