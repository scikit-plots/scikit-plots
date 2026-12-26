// The small words of the panel stand out from their ground: 4.5 to 1 (WCAG 2.2, 1.4.3).
//
// They are 10 to 13 px high, and some carry news. What a browser paints is measured in
// the cases `…small-words-can-be-read` of docs_stack_ui.py. This one needs no browser
// and tries more themes: it reads the rules, puts the colors of a theme in and paints
// the grounds over each other.
//
// Usage: node <this file> <path to ai-assistant.js> <path to ai-assistant.css>
import fs from 'node:fs';

const css = fs.readFileSync(process.argv[3], 'utf8').replace(/\/\*[\s\S]*?\*\//g, '');
let n = 0, f = 0;
const ok = (cond, msg) => cond ? n++ : (f++, console.error('FAIL ' + msg));

// ── The rules that hold on every screen ──────────────────────────────────
const rules = new Map();
let depth = 0, from = 0, head = '';
for (let i = 0; i < css.length; i++) {
  if (css[i] === '{' && depth++ === 0) { head = css.slice(from, i).trim(); from = i + 1; }
  if (css[i] !== '}' || --depth) continue;
  if (!head.startsWith('@')) {
    const own = Object.fromEntries(css.slice(from, i).split(';').map((line) => {
      const at = line.indexOf(':');
      return [line.slice(0, at).trim(), line.slice(at + 1).trim()];
    }).filter(([name]) => name));
    if (own.background) own['background-color'] = own.background;
    for (const one of parts(head)) rules.set(one, { ...rules.get(one), ...own });
  }
  from = i + 1;
}

// ── The colors ───────────────────────────────────────────────────────────
const pydata = { '--pst-color-primary-text': '#fff', '--pst-color-surface': '#f3f4f5', '--pst-color-text-base': '#222832', '--pst-color-text-muted': '#48566b',
  '--pst-color-primary': '#0a7d91', '--pst-color-success': '#00843f', '--pst-color-danger': '#d72d47', '--pst-color-link': '#0a7d91' };
const pydataDark = { '--pst-color-primary-text': '#14181e', '--pst-color-surface': '#29313d', '--pst-color-text-base': '#ced6dd', '--pst-color-text-muted': '#9ca4af',
  '--pst-color-primary': '#3fb1c5', '--pst-color-success': '#5fb488', '--pst-color-danger': '#e78894', '--pst-color-link': '#3fb1c5' };
const THEMES = {
  'PyData': pydata,
  'PyData, dark': pydataDark,
  'a site with orange': { ...pydata, '--pst-color-primary': '#c2570c', '--pst-color-link': '#c2570c' },
  'a site with violet, dark': { ...pydataDark, '--pst-color-primary': '#a78bfa', '--pst-color-link': '#a78bfa' },
  'Furo': { '--color-brand-primary': '#0a4bff', '--color-brand-content': '#2757dd', '--color-foreground-primary': '#000', '--color-foreground-secondary': '#5a5c63',
    '--color-foreground-muted': '#6b6f76', '--color-background-primary': '#fff', '--color-background-secondary': '#f8f9fb', '--color-problematic': '#b30000' },
  'Furo, dark': { '--color-brand-primary': '#3d94ff', '--color-brand-content': '#5ca5ff', '--color-foreground-primary': '#cfd0d0', '--color-foreground-secondary': '#9ca0a5',
    '--color-foreground-muted': '#81868d', '--color-background-primary': '#131416', '--color-background-secondary': '#1a1c1e', '--color-problematic': '#ee5151' },
  'a theme without variables': {},
};

/** Split at the commas that are not inside brackets. */
function parts(text) {
  const out = ['']; let open = 0;
  for (const c of text) {
    open += (c === '(') - (c === ')');
    if (c === ',' && !open) out.push(''); else out[out.length - 1] += c;
  }
  return out.map((s) => s.trim());
}
/** Return [red, green, blue, alpha] of a value of the stylesheet, with the colors of a theme. */
function color(value, theme) {
  value = value.replace(/\s+/g, ' ').trim();
  const inside = value.slice(value.indexOf('(') + 1, -1).trim();
  if (value.startsWith('var(')) {
    const [name, ...rest] = parts(inside);
    const own = theme[name] ?? rules.get('.ai-assistant-panel')[name];
    return color(own ?? rest.join(', '), theme);
  }
  if (value.startsWith('color-mix(')) {
    const [space, one, two] = parts(inside), share = parseFloat(one.match(/ ([\d.]+)%$/)[1]) / 100;
    if (space !== 'in srgb') throw new Error(value);
    const a = color(one.replace(/ [\d.]+%$/, ''), theme), b = color(two.replace(/ [\d.]+%$/, ''), theme);
    const alpha = a[3] * share + b[3] * (1 - share);
    return [...[0, 1, 2].map((i) => (a[i] * a[3] * share + b[i] * b[3] * (1 - share)) / alpha), alpha];
  }
  if (value === 'transparent' || value === 'none') return [0, 0, 0, 0];
  if (value.startsWith('rgba(')) return inside.split(',').map(Number);
  const hex = (value.match(/^#([0-9a-f]{3}|[0-9a-f]{6})$/i) || [])[1];
  if (!hex) throw new Error('not a color: ' + value);
  return [...(hex.length === 3 ? [...hex].map((c) => c + c) : hex.match(/../g)).map((c) => parseInt(c, 16)), 1];
}
const over = (top, under) => [0, 1, 2].map((i) => top[i] * top[3] + under[i] * (1 - top[3]));
const light = (rgb) => rgb.map((v) => (v /= 255) <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4).reduce((sum, v, i) => sum + v * [0.2126, 0.7152, 0.0722][i], 0);

/**
 * Return the contrast of a text.
 *
 * `boxes` leads from the panel to the text. Each box is a list of selectors, the stronger
 * one later; one that the stylesheet does not have is passed over.
 */
function contrast(boxes, theme, dark) {
  let ground = [255, 255, 255], ink = [0, 0, 0, 1], shown = 1;
  for (const box of [['.ai-assistant-panel'], ...boxes]) {
    const own = Object.assign({}, ...box.flatMap((s) => dark ? [rules.get(s), rules.get(`[data-theme="dark"] ${s}`)] : [rules.get(s)]));
    if (own['background-color']) ground = over(color(own['background-color'], theme), ground);
    if (own.color) ink = color(own.color, theme);
    if (own.opacity && box[0] !== '.ai-assistant-panel') shown *= Number(own.opacity); // the panel itself fades in
  }
  const seen = over([...over(ink, ground), shown], ground);
  const [low, high] = [light(seen), light(ground)].sort((a, b) => a - b);
  return (high + 0.05) / (low + 0.05);
}

// ── The words ────────────────────────────────────────────────────────────
const thumb = (kind) => [['.ai-assistant-fbk-quick-btn', `.ai-assistant-fbk-quick-btn[data-sentiment="${kind}"][aria-pressed="true"]`]];
const face = (value, mouse = '') => [
  ['.ai-assistant-panel-feedback-btn', '.ai-assistant-panel-feedback-btn[aria-pressed="true"]', ...['', mouse].map((m) => `.ai-assistant-panel-feedback-btn[data-value="${value}"][aria-pressed="true"]${m}`)],
  ['.ai-fbk-score', '.ai-assistant-panel-feedback-btn .ai-fbk-score']];
const chip = ['.ai-assistant-panel-filter-chip', '.ai-assistant-panel-filter-chip--active'];
const WORDS = {
  'the time below a question': [['.ai-assistant-panel-bubble-time']],
  '"Thanks for your feedback!"': [['.ai-assistant-panel-feedback-thanks']],
  '"Space"': [['.ai-assistant-panel-speak-banner'], ['.ai-assistant-mic-shortcut-kbd']],
  '"+1" beside the thumb': thumb('positive'),
  '"-1" beside the thumb': thumb('negative'),
  'a note in the share sheet': [['.ai-assistant-conv-share-session-note']],
  'the chosen format': [['.ai-assistant-conv-share-format-btn', '.ai-assistant-conv-share-format-btn[aria-selected="true"]']],
  '"Page 1 of 2"': [['.ai-assistant-panel-filter-page-info']],
  'the chosen filter': [chip],
  'the chosen filter with the mouse on it': [[...chip, '.ai-assistant-panel-filter-chip--active:hover']],
  '"Add model"': [['.ai-assistant-panel-custom-new-btn']],
  '"Add model" with the mouse on it': [['.ai-assistant-panel-custom-new-btn', '.ai-assistant-panel-custom-new-btn:hover:not(:disabled)']],
  '"Use your own API key"': [['.ai-assistant-panel-own-key-toggle']],
  'the other display with the mouse on it': [['.ai-assistant-panel-ep-mode-btn', '.ai-assistant-panel-ep-mode-btn:hover', '.ai-assistant-panel-ep-mode-btn:not(.ai-assistant-panel-ep-mode-btn--active):hover']],
};
for (let value = -5; value <= 5; value++) {
  WORDS[`the number beside the face ${value}`] = face(value);
  WORDS[`the number beside the face ${value} with the mouse on it`] = face(value, ':hover');
}
function check(words, themes) {
  for (const [theme, colors] of Object.entries(themes)) for (const [word, boxes] of Object.entries(words)) {
    const found = contrast(boxes, colors, theme.endsWith(', dark'));
    ok(found >= 4.5, `${word} (${theme}): ${found.toFixed(2)}`);
  }
}
check(WORDS, THEMES);

// The label of a format has fixed colors of its own in light mode, and the chosen display
// needs the partner of the main color. Only PyData says the mode and the partner.
const [badge, mode] = ['.ai-assistant-conv-share-fmt-', '.ai-assistant-panel-ep-mode-btn'];
check({
  ...Object.fromEntries(['json', 'html', 'txt', 'yaml', 'toml'].map((format) => [`the label ${format}`, [[badge + 'badge', badge + format]]])),
  'the chosen display': [[mode, mode + '--active']],
  'the chosen display with the mouse on it': [[mode, mode + '--active', mode + ':hover']],
}, { 'PyData': pydata, 'PyData, dark': pydataDark });

// A row of eight faces has no room for a wider number (measured in Chrome).
const { margin = '', padding = '' } = rules.get('.ai-assistant-panel-feedback-btn .ai-fbk-score') || {};
const [, right, , left] = margin.split(' ').map(parseFloat), side = parseFloat(padding.split(' ')[1]);
ok(Math.abs(right + left + 2 * side) < 0.001, `the ground of the number takes no width: margin ${margin}, padding ${padding}`);

// ── The reader of the rules reads something ──────────────────────────────
ok(Math.abs(contrast([['.ai-assistant-panel-filter-count']], pydata, false) - 6.76) < 0.02, 'the contrast is the one that a browser shows');

console.log(`${n} passed, ${f} failed`);
if (f) process.exit(1);
