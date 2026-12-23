# What is tested: learn-catalogue

Written by `docs_stack_ui.py guide` from `tools/maint_tools/docs_stack_ui_data/cases/learn-catalogue.json`. Do not edit it.
How to use it: [`UI_TESTING.md`](../UI_TESTING.md).

<details><summary><code>catalogue.viewer-by-keyboard</code> (normal) Look at whiteboards with the keyboard alone</summary>

`_sphinx_ai_learn` · sites: many · windows: desktop · effect: none

The viewer takes the keyboard, and gives it back to the picture it came from.

1. Open the page *whiteboards*
2. Press the button **Open whiteboard image viewer: Tree rings**
3. → the keyboard is in `.learn-lightbox`
4. → `.learn-lightbox-counter` says `2 / 2`
5. Press the key `ArrowLeft`
6. → `.learn-lightbox-counter` says `1 / 2`
7. Press the key `ArrowRight`
8. → `.learn-lightbox-caption` says `Tree rings`
9. Press the key `Escape`
10. → `.learn-lightbox` is not visible
11. → the keyboard is in the button **Open whiteboard image viewer: Tree rings**

</details>

<details><summary><code>catalogue.plain-words</code> (normal) A list uses the reader's words, not those of its storage</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: none · **known defect:** `scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn/a-list-does-not-say-what-it-found.md`

1. Open the page *audios*
2. → `article` does not say `No audio have been added`
3. → `article` does not say `catalog snapshot`
4. Open the page *topics*
5. → `article` does not say `loaded records`
6. → `article` does not say `signal values`

</details>

<details><summary><code>catalogue.reading-status-is-confirmed</code> (normal) Change the reading status inside a collection</summary>

`_sphinx_ai_learn` · sites: template · windows: desktop · effect: none · **known defect:** `scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn/messages-are-overwritten-by-the-count.md`

1. Open the page *completed*
2. Put `Completed` into the browser storage entry `learn-user:v1:learn-hub:reading:topic-bayesian-regression` (`name…`: into every entry that begins so; there must be one)
3. Reload the page
4. → the link **Bayesian Regression** is visible
5. Choose `Want to Read` in the field **Reading status for Bayesian Regression**
6. → `[data-user-library]` says `Bayesian Regression is now in Want to Read.`

</details>

<details><summary><code>catalogue.keyboard-after-load-more</code> (normal) The keyboard stays in the list after loading the rest</summary>

`_sphinx_ai_learn` · sites: many · windows: desktop · effect: none · **known defect:** `scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn/list-controls-lose-the-keyboard.md`

1. Open the page *topics*
2. Press `[data-display-load-more]`
3. → there are 16 of `.learn-topic-row`
4. → the keyboard is in `[data-learn-explorer]`

</details>

<details><summary><code>catalogue.keyboard-after-reset</code> (normal) The keyboard stays in the list after Reset</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: none · **known defect:** `scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn/list-controls-lose-the-keyboard.md`

1. Open the page *topics*
2. Press the button **More search options**
3. Press the button **Reset**
4. → the keyboard is in `[data-learn-explorer]`

</details>

<details><summary><code>catalogue.light-page</code> (normal) A list loads no studio and asks no AI proxy</summary>

`_sphinx_ai_learn` · sites: template · windows: desktop · effect: none · **known defect:** `scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn/pages-carry-what-they-do-not-use.md`

1. Open the page *topics*
2. → the page fetched 1 address(es) with `/_static/topic.js` since it was opened
3. → the page fetched 0 address(es) with `-generation.js` since it was opened
4. → the page fetched 0 address(es) with `:8901/` since it was opened

</details>

<details><summary><code>catalogue.no-empty-signals</code> (normal) A topic without signals shows no empty boxes</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: none · **known defect:** `scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn/topics-show-signals-that-no-topic-has.md`

1. Open the page *topics*
2. → the link **Bayesian Regression** is visible
3. → `[data-signal]` is not visible

</details>

<details><summary><code>catalogue.a-cited-source-is-used</code> (normal) A source that a topic cites is not called unrelated</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: none · **known defect:** `scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn/a-cited-source-says-related-0.md`

1. Open the page *sources*
2. → `.learn-topic-row` says `scikit-learn: Linear Models`
3. → `.learn-topic-row` says `Used by 1 topic`

</details>

<details><summary><code>catalogue.no-grid-buttons</code> (normal) The number of columns of a collection follows the window, not a button</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: none · **known defect:** `scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn/grid-buttons-do-nothing.md`

1. Open the page *completed*
2. → the link **← Back to Collections** is visible
3. → `[data-library-grid]` is not visible

</details>

<details><summary><code>catalogue.home-names</code> (normal) The AI Learn home page names each list once</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: none · **known defect:** `scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn/home-cards-say-the-name-twice.md`

1. Open the page *learn home*
2. → `article a:has-text('Open Problems')` is visible
3. → `article` does not say `open-problems`

</details>

<details><summary><code>catalogue.the-rest</code> (edge) Load the rest of a list that has two pages</summary>

`_sphinx_ai_learn` · sites: many · windows: desktop, phone · effect: none

1. Open the page *topics*
2. → there are 12 of `.learn-topic-row`
3. Press `[data-display-load-more]`
4. → there are 16 of `.learn-topic-row`
5. → `section#topics` says `Yew`
6. → `[data-display-load-more]` is not visible

</details>

<details><summary><code>catalogue.search-all</code> (edge) Find a topic that is on the second page of the list</summary>

`_sphinx_ai_learn` · sites: many · windows: desktop, phone · effect: none · **known defect:** `scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn/lists-know-only-their-first-twelve-records.md`

1. Open the page *topics*
2. Type into the searchbox **Search**: `yew`
3. Press the key `Enter`
4. → there are 1 of `.learn-topic-row`
5. → `.learn-topic-row` says `Yew`

</details>

<details><summary><code>catalogue.newest-first</code> (edge) The newest topic of all stands first</summary>

`_sphinx_ai_learn` · sites: many · windows: desktop · effect: none · **known defect:** `scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn/lists-know-only-their-first-twelve-records.md`

1. Open the page *topics*
2. → `.learn-topic-row:first-child` says `Yew`

</details>

<details><summary><code>catalogue.shared-category</code> (edge) An address with a category that only one topic of the second page has</summary>

`_sphinx_ai_learn` · sites: many · windows: desktop · effect: none · **known defect:** `scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn/lists-know-only-their-first-twelve-records.md`

1. Open the page *poisonous topics*
2. → there are 1 of `.learn-topic-row`

</details>

<details><summary><code>catalogue.words-in-any-order</code> (edge) Search with the words in another order</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: none · **known defect:** `scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn/lists-know-only-their-first-twelve-records.md`

1. Open the page *topics*
2. Type into the searchbox **Search**: `regression  bayesian`
3. Press the key `Enter`
4. → `.learn-topic-row` says `Bayesian Regression`

</details>

<details><summary><code>catalogue.labels-are-no-text</code> (edge) A search does not find the labels of a row</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: none · **known defect:** `scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn/lists-know-only-their-first-twelve-records.md`

1. Open the page *topics*
2. Type into the searchbox **Search**: `linked source`
3. Press the key `Enter`
4. → there are 0 of `.learn-topic-row`

</details>

<details><summary><code>catalogue.no-match</code> (edge) Nothing matches: the list says so and offers a way back</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop, phone · effect: none · **known defect:** `scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn/a-list-does-not-say-what-it-found.md`

1. Open the page *topics*
2. Type into the searchbox **Search**: `zzzzzz`
3. Press the key `Enter`
4. → `section#topics` says `No topic matches “zzzzzz”.`
5. Press the button **Clear search and filters**
6. → there are 2 of `.learn-topic-row`

</details>

<details><summary><code>catalogue.nothing-yet</code> (edge) A site without a record says that nothing is there yet</summary>

`_sphinx_ai_learn` · sites: empty · windows: desktop · effect: none · **known defect:** `scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn/a-list-does-not-say-what-it-found.md`

1. Open the page *topics*
2. → `section#topics` says `No topics yet.`

</details>

<details><summary><code>catalogue.chosen-filter-is-named</code> (edge) A chosen category is named after the options are closed</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: none · **known defect:** `scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn/a-list-does-not-say-what-it-found.md`

1. Open the page *topics*
2. Press the button **More search options**
3. Choose `Machine Learning` in `select[name=category]`
4. Press the button **Hide search options**
5. → `select[name=category]` is not visible
6. → `[data-explorer-status]` says `Machine Learning`

</details>

<details><summary><code>catalogue.players-stay</code> (edge) Typing in the video search loads no player again</summary>

`_sphinx_ai_learn` · sites: many · windows: desktop · effect: none · **known defect:** `scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn/videos-load-again-at-every-letter.md`

1. Open the page *videos*
2. Press the key `Tab`
3. Type into the searchbox **Search**: `t`
4. Type into the searchbox **Search**: `tree`
5. → `[data-learn-explorer]` says `Planting a tree`
6. → the page fetched 0 address(es) with `/embed/` since it was opened

</details>

<details><summary><code>catalogue.right-to-left</code> (edge) A title from right to left is set from right to left</summary>

`_sphinx_ai_learn` · sites: many · windows: desktop · effect: none · **known defect:** `scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn/right-to-left-titles-are-set-left-to-right.md`

1. Open the page *topics*
2. Press `[data-display-load-more]`
3. → `section#topics` says `شجرة الزيتون`
4. → `.learn-topic-row p:dir(rtl)` is visible

</details>

<details><summary><code>catalogue.viewer-long-word</code> (edge) A title with a word wider than the phone</summary>

`_sphinx_ai_learn` · sites: many · windows: phone · effect: none · **known defect:** `scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn/a-long-word-pushes-the-viewer-controls-out.md`

1. Open the page *whiteboards*
2. Press the button **Open whiteboard image viewer: Donaudampfschifffahrt…**
3. → `.learn-lightbox-counter` says `1 / 2`
4. → the button **Next image** is inside the window and nothing covers it

</details>

<details><summary><code>catalogue.offline</code> (failure) Load the rest without a connection, then with one</summary>

`_sphinx_ai_learn` · sites: many · windows: desktop, phone · effect: none · **known defect:** `scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn/messages-are-overwritten-by-the-count.md`

1. Open the page *topics*
2. Switch the internet connection off
3. Press `[data-display-load-more]`
4. Wait 1 s
5. → there are 12 of `.learn-topic-row`
6. → `[data-learn-explorer]` says `Try again`
7. Switch the internet connection on
8. Press the button **Try again**
9. → there are 16 of `.learn-topic-row`

</details>

<details><summary><code>catalogue.switch-not-kept</code> (failure) The browser is full: the switch of a prompt does not claim what it did not keep</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: none · **known defect:** `scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn/a-switch-says-done-when-nothing-was-stored.md`

1. Open the page *learn home*
2. Let the browser refuse to store entries that begin with `learn` from the next page on, as when it is full
3. Open the page *topic prompts*
4. Press `.learn-prompt-card label.learn-switch`
5. → `article` says `This browser does not store settings`

</details>
