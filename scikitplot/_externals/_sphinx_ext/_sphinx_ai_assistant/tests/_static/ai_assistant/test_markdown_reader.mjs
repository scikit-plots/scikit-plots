// The answer of a model as the reader sees it. Until 2026-12 a chain of regular
// expressions lost tables, the numbers of steps and characters of inline code.
import fs from 'node:fs';
import vm from 'node:vm';

const js = fs.readFileSync(process.argv[2], 'utf8');
let pass = 0, fail = 0;
function t(name, ok, got) { if (ok) { console.log('ok - ' + name); pass++; } else { console.error('not ok - ' + name + (got === undefined ? '' : '\n    ' + JSON.stringify(got))); fail++; } }
function take(name) { const from = js.indexOf('    function ' + name + '('); return js.slice(from, js.indexOf('\n    }\n', from) + 7); }
const context = vm.createContext({ URL, window: {}, location: { href: 'https://docs.example/a/guide.html', origin: 'https://docs.example' }, _pageUrl: () => 'https://docs.example/a/guide.html', document: { getElementById: (id) => id === 'options' }, _generatedArtifactSafePath: (p) => (p.includes('..') ? '' : p) });
const fences = js.slice(js.indexOf('    var _MD_FENCE_RE'), js.indexOf('\n', js.indexOf('    var _MD_FENCE_RE')) + 1);
vm.runInContext(fences + ['_escapeHtml', '_parseCodeFenceInfo', '_mdPlain', '_unescapeHtml', '_isOwnPage', '_wholeAddress', '_mdToHtml'].map(take).join('\n'), context);
const md = context._mdToHtml;
// Without our classes and what only the page needs: the form the specification uses.
// The direction has a test of its own, test_text_direction.mjs.
const plain = (text) => md(text).replace(/ class="[^"]*"| dir="(?:auto|ltr)"| scope="col"| data-lang="[^"]*"| target="_blank" rel="noopener noreferrer"/g, '')
  .replace(/<div role="region"[^>]*>|<\/div>|<span>[^<]*<\/span>/g, '').replace(/ aria-label="[^"]*"/g, '').replace(/\n(?=<(?!\/code)|$)/g, '').replace(/>\n/g, '>');
const is = (name, text, want) => { const got = plain(text); t(name, got === want, got); };

// Numbers are examples of https://github.github.com/gfm/, version 0.29.
is('table (198)', '| foo | bar |\n| --- | --- |\n| baz | bim |', '<table><thead><tr><th>foo</th><th>bar</th></tr></thead><tbody><tr><td>baz</td><td>bim</td></tr></tbody></table>');
is('table, a bar in a cell (200)', '| f\\|oo  |\n| ------ |\n| b `\\|` az |\n| b **\\|** im |', '<table><thead><tr><th>f|oo</th></tr></thead><tbody><tr><td>b <code>|</code> az</td></tr><tr><td>b <strong>|</strong> im</td></tr></tbody></table>');
is('table, ended by a quote (201)', '| abc | def |\n| --- | --- |\n| bar | baz |\n> bar', '<table><thead><tr><th>abc</th><th>def</th></tr></thead><tbody><tr><td>bar</td><td>baz</td></tr></tbody></table><blockquote><p>bar</p></blockquote>');
is('no table without the same number of cells (203)', '| abc | def |\n| --- |\n| bar |', '<p>| abc | def |<br>| --- |<br>| bar |</p>');
is('table, short and long rows (204)', '| abc | def |\n| --- | --- |\n| bar |\n| bar | baz | boo |', '<table><thead><tr><th>abc</th><th>def</th></tr></thead><tbody><tr><td>bar</td><td></td></tr><tr><td>bar</td><td>baz</td></tr></tbody></table>');
is('table without rows (205)', '| abc | def |\n| --- | --- |', '<table><thead><tr><th>abc</th><th>def</th></tr></thead></table>');
t('table, aligned (199)', /<th class="ai-md-cell--center" scope="col">abc<\/th><th class="ai-md-cell--end"/.test(md('| abc | defghi |\n:-: | -----------:\nbar | baz')));
is('table after a line of text', 'See:\n|a|b|\n|-|-|\n|1|2|', '<p>See:</p><table><thead><tr><th>a</th><th>b</th></tr></thead><tbody><tr><td>1</td><td>2</td></tr></tbody></table>');
is('a break inside a cell', '|a|\n|-|\n|1<br>2|', '<table><thead><tr><th>a</th></tr></thead><tbody><tr><td>1<br>2</td></tr></tbody></table>');

is('list with another mark (281)', '- foo\n- bar\n+ baz', '<ul><li>foo</li><li>bar</li></ul><ul><li>baz</li></ul>');
is('list in a list (294)', '- foo\n  - bar\n    - baz\n      - boo', '<ul><li>foo<ul><li>bar<ul><li>baz<ul><li>boo</li></ul></li></ul></li></ul></li></ul>');
is('one more space is no new level (295)', '- foo\n - bar\n  - baz\n   - boo', '<ul><li>foo</li><li>bar</li><li>baz</li><li>boo</li></ul>');
is('numbers keep their start (245)', '123456789. ok', '<ol start="123456789"><li>ok</li></ol>');
is('a year in a sentence is no list (284)', 'The number of windows in my house is\n14.  The number of doors is 6.', '<p>The number of windows in my house is<br>14.  The number of doors is 6.</p>');
is('a list with space between (286)', '- foo\n\n- bar\n\n\n- baz', '<ul><li><p>foo</p></li><li><p>bar</p></li><li><p>baz</p></li></ul>');
is('steps with code between them', '1. a\n\n```sh\nx\n```\n\n2. b\n\n```sh\ny\n```\n\n3. c', '<ol><li>a</li></ol><pre><code>x\n</code></pre><ol start="2"><li>b</li></ol><pre><code>y\n</code></pre><ol start="3"><li>c</li></ol>');
is('steps with code in them', '1. a\n   ```sh\n   x\n     y\n   ```\n2. b', '<ol><li>a<pre><code>x\n  y\n</code></pre></li><li>b</li></ol>');
is('two spaces under a number are a level', '1. a\n  - b\n2. c', '<ol><li>a<ul><li>b</li></ul></li><li>c</li></ol>');
is('tasks (279)', '- [ ] foo\n- [x] bar', '<ul><li><input type="checkbox" disabled>foo</li><li><input type="checkbox" disabled checked>bar</li></ul>');
is('a task with a number', '- [x] 1. foo', '<ul><li><input type="checkbox" disabled checked>1. foo</li></ul>');
is('text goes on in the next line (268)', '- foo\nbar\n\nbaz', '<ul><li>foo<br>bar</li></ul><p>baz</p>');

is('headings (32)', '# foo\n###### foo ##\n####### foo\n#foo', '<h1>foo</h1><h6>foo</h6><p>####### foo<br>#foo</p>');
is('quote (206)', '> # Foo\n> bar\n> baz', '<blockquote><h1>Foo</h1><p>bar<br>baz</p></blockquote>');
is('quote with a list and code', '> - a\n> - b\n>\n> ```\n> x\n> ```', '<blockquote><ul><li>a</li><li>b</li></ul><pre><code>x\n</code></pre></blockquote>');
is('rules (13, 17)', '***\n---\n___\n - - -', '<hr><hr><hr><hr>');
is('tilde fence (90)', '~~~py\n<\n ```\n>\n~~~\nend', '<pre><code>&lt;\n ```\n&gt;\n</code></pre><p>end</p>');
is('a fence of three in a fence of four', '````md\n```\naaa\n```\n````', '<pre><code>```\naaa\n```\n</code></pre>');

is('inline code letter by letter', '`f(*args, **kwargs)` and `x[i](http://a.b)` and `a_b_c` `~~n~~` `\\(x\\)` `\\*`', '<p><code>f(*args, **kwargs)</code> and <code>x[i](http://a.b)</code> and <code>a_b_c</code> <code>~~n~~</code> <code>\\(x\\)</code> <code>\\*</code></p>');
is('inline code with a backtick (339, 340)', '`` foo ` bar `` `  ``  `', '<p><code>foo ` bar</code> <code> `` </code></p>');
is('a stray backtick costs one line', 'a ` b\n\n**c** `d`', '<p>a ` b</p><p><strong>c</strong> <code>d</code></p>');
is('stars with space around are stars', '2 * 3 * 4 and a ** b', '<p>2 * 3 * 4 and a ** b</p>');
is('emphasis (360, 389, 418)', '*foo bar* **foo** ***strong** in em*', '<p><em>foo bar</em> <strong>foo</strong> <em><strong>strong</strong> in em</em></p>');
is('emphasis with _ (366, 403)', '_foo_ __bar__ foo_bar_baz __init__.py', '<p><em>foo</em> <strong>bar</strong> foo_bar_baz <strong>init</strong>.py</p>');
is('emphasis inside a word (357)', 'foo*bar* 5*6*78', '<p>foo<em>bar</em> 5<em>6</em>78</p>');
is('emphasis in Japanese', '**注意：**文字', '<p><strong>注意：</strong>文字</p>');
is('without a partner', '**a *b_ ~~c', '<p>**a *b_ ~~c</p>');
is('strikethrough (491)', '~~Hi~~ Hello, ~5 and 6~', '<p><del>Hi</del> Hello, ~5 and 6~</p>');
is('escaped signs (308)', '\\*not em\\* snake\\_case \\# \\`x\\` \\<b>', '<p>*not em* snake_case # `x` &lt;b&gt;</p>');

is('links', '[a **b**](https://x.y/a_b_(c)?d=1&e=2 "title") [c](//d) [e](javascript:f)', '<p><a href="https://x.y/a_b_(c)?d=1&amp;e=2">a <strong>b</strong></a> c e</p>');
is('an image is a link', '![alt](https://x.y/a.png)', '<p><a href="https://x.y/a.png">alt</a></p>');
is('bare addresses (628, 629)', 'See https://x.y/a_b_c. (https://x.y/q(a)) **https://x.y/z** <https://x.y> "https://x.y"', '<p>See <a href="https://x.y/a_b_c">https://x.y/a_b_c</a>. (<a href="https://x.y/q(a)">https://x.y/q(a)</a>) <strong><a href="https://x.y/z">https://x.y/z</a></strong> &lt;<a href="https://x.y">https://x.y</a>&gt; &quot;<a href="https://x.y">https://x.y</a>&quot;</p>');
t('formulas stay as they are', /<span class="ai-md-math ai-md-math--inline" dir="ltr">\\\(a_1 \* b_1 \* c\\\)<\/span>/.test(md('x \\(a_1 * b_1 * c\\) y')) && /--display" dir="ltr">\\\[/.test(md('\\[\nx\n\\]')));

t('no empty line between two blocks', !md('# a\n\nb\n\n- c\n  - d\n\n> e\n\n|f|\n|-|\n|g|').includes('\n'));

// What is still being written.
is('an open fence is code to the end', 'a\n```py\nx = 1\n\n# y', '<p>a</p><pre data-open="true"><code>x = 1\n\n# y</code></pre>');
is('an open fence of four with one of three in it', '````md\n```\naaa\n```\n', '<pre data-open="true"><code>```\naaa\n```\n</code></pre>');
t('an open file is not offered as a file', !md('```py file=a.py\nx = 1\n').includes('data-artifact-path') && md('```py file=a.py\nx = 1\n```').includes('data-artifact-path="a.py"'));
is('a file keeps its bytes', '- a\n  ```py file=a.py\n  x\n  ```', '<ul><li>a<pre data-artifact-path="a.py"><code>  x\n  </code></pre></li></ul>');
const long = '# T\n\n1. a `x`\n   - **b**\n\n|a|b|\n|-|-|\n|1|`c|d`|\n\n> q\n\n```py\nz\n```\n[l](https://x.y) \\(m\\)';
let broken = 0;
for (let i = 1; i <= long.length; i++) { const html = md(long.slice(0, i)); if (/\x00|undefined/.test(html)) broken++; }
t('every beginning of an answer can be shown', broken === 0, broken);

// Nothing of the text becomes a tag or an attribute.
const allowed = /^<\/?(?:p|br|hr|h[1-6]|ul|ol|li|blockquote|pre|code|span|a|em|strong|del|div|table|thead|tbody|tr|th|td|input)(?: (?:class|start|href|target|rel|type|aria-label|role|tabindex|scope|data-lang|data-open|data-artifact-path)="[^"<>]*"| dir="(?:auto|ltr)"| disabled| checked)*>$/;
const bits = ['<img src=x onerror=a>', '"', "'", '`', '``', '```', '~~~', '\n', '\n\n', '*', '**', '_', '~~', '[', ']', '(', ')', '](', 'https://x.y/', 'javascript:', '/b.html', '../', '#options', '|', '|-|-|', '- ', '1. ', '> ', '# ', '\\', '\\(', '\\)', '\\[', '\\]', '\x00', '\x00P0\x00', '\x00E60\x00', '&', '&lt;', '<br>', ' ', 'a', '    ', '[x] ', 'file="a.py" ', '!'];
let seed = 7; const rnd = (n) => { seed = (seed * 1103515245 + 12345) % 2147483648; return Math.floor(seed / 65536) % n; };
let bad = null;
for (let i = 0; i < 20000 && !bad; i++) {
  let text = ''; for (let k = rnd(14) + 2; k; k--) text += bits[rnd(bits.length)];
  const html = md(text);
  if ((html.match(/<[^>]*>?/g) || []).some((tag) => !allowed.test(tag)) || /\x00/.test(html) || /href="(?!https?:)/i.test(html)) bad = [text, html];
}
t('20,000 mixtures give only known tags and http links', !bad, bad);

// Linear: eight times the text may not take much more than eight times the time.
const time = (text) => { let best = Infinity; for (let i = 0; i < 3; i++) { const from = performance.now(); md(text); best = Math.min(best, performance.now() - from); } return best; };
for (const [name, unit] of Object.entries({ lines: '- a **b** `c` [d](https://e.f)\n', backticks: '`', stars: '*a ', 'closing stars': 'a* ', mixed: '*a_ ', brackets: '[', 'open links': '[a](', titles: '[a](b "', quotes: '>', levels: '- ', tildes: '~~~\n', fences: 'a ```', 'indented fences': ' ```\n', spaces: ' ', bars: '|', formulas: '\\(', backslashes: '\\', hashes: '# #', addresses: 'https://a)', numbers: '1', 'blank quotes': '> \n' })) {
  const small = time(unit.repeat(4000)), large = time(unit.repeat(32000));
  t('linear: ' + name, large < 60 || large < small * 24, [small, large]);
}

console.log(`${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
