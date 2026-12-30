# What is tested: learn-catalogue

Written by `docs_stack_ui.py guide` from `tools/maint_tools/docs_stack_ui_data/cases/learn-catalogue.json`. Do not edit it.
How to use it: [`UI_TESTING.md`](../UI_TESTING.md).

<details><summary><code>catalogue.the-rest</code> (normal) One press, and the rest of a long list comes while the reader scrolls</summary>

`_sphinx_ai_learn` · sites: many · windows: desktop, phone · effect: none

Nobody has to press again for every twelve records. Before the first press the end of the page can be reached.

1. Open the page *topics*
2. Press the key `End`
3. Wait 0.5 s
4. → there are 12 of `.learn-topic-row`
5. Press the button **Show 12 more**
6. Press the key `End`
7. Wait 0.5 s
8. Press the key `End`
9. Wait 0.5 s
10. Press the key `End`
11. → there are 42 of `.learn-topic-row`
12. → `.learn-display-summary` says `42 of 42 shown`
13. → `[data-display-load-more]` is not visible

</details>

<details><summary><code>catalogue.back-to-the-row</code> (normal) Back from a topic leads to the row that was left</summary>

`_sphinx_ai_learn` · sites: many · windows: desktop, phone · effect: none

1. Open the page *topics*
2. Press the button **Show 12 more**
3. Press the key `End`
4. Wait 0.5 s
5. Press the key `End`
6. Wait 0.5 s
7. Press the key `End`
8. → there are 42 of `.learn-topic-row`
9. Press `.learn-topic-link:text-is('Alder')`
10. → `h1` says `Alder`
11. Go back in the browser
12. → there are 42 of `.learn-topic-row`
13. → `.learn-topic-link:text-is('Alder')` is inside the window and nothing covers it

</details>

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

<details><summary><code>catalogue.shared-search</code> (normal) An address with a search opens what it found</summary>

`_sphinx_ai_learn` · sites: many · windows: desktop · effect: none

The search of Sphinx empties each field named q when a page opens, and runs when the address has a q.

1. Open the page *topics*
2. Type into the searchbox **Explore topics**: `yew`
3. Press the key `Enter`
4. → the address contains `find=yew`
5. Reload the page
6. → there are 1 of `.learn-topic-row`
7. → `[data-explorer-status]` says `1 topic for “yew”`
8. → the searchbox **Explore topics** holds `yew`

</details>

<details><summary><code>catalogue.who-wrote-a-topic</code> (normal) A topic that a model wrote says so below its first text, and no other topic does</summary>

`_sphinx_ai_learn` · sites: many · windows: desktop, phone · effect: none

Before, a new topic said Contributed by Ada when Ada had only sent it.

1. Open the page *topics*
2. Press the link **Walnut**
3. → `.learn-page-facts` says `Written by AI (Small-1), proposed by Ada`
4. Open the page *topics*
5. Press the link **Willow**
6. → `[data-section=summary]` says `How to know the willow`
7. → `.learn-page-facts` does not say `Written by`

</details>

<details><summary><code>catalogue.how-a-text-was-made</code> (normal) A text and a topic say how they were made, and the text before is one press away</summary>

`_sphinx_ai_learn` · sites: many · windows: desktop, phone · effect: none

1. Open the page *topics*
2. Press the link **Walnut**
3. → `.learn-page-facts .learn-how dl` is not visible
4. Press `.learn-page-facts .learn-how > summary`
5. → `.learn-page-facts .learn-how` says `Oak (topic)`
6. → `.learn-page-facts .learn-how` says `topic-gone`
7. → `.learn-page-facts .learn-how` says `General readers, to understand · some detail`
8. Press `[data-section=summary] .learn-how > summary`
9. → `[data-section=summary] .learn-how` says `Walnut (this topic, text of 2026-10-12)`
10. → `[data-section=summary] .learn-how` says `General readers and young learners`
11. → `[data-section=summary] .learn-how` says `Say how it smells. <img`
12. → every text in `[data-section=summary] .learn-how` stands out from its ground (contrast 4.5, large text 3)
13. → “Its nuts are round.” is not visible
14. Press the link **the text of 2026-10-12**
15. → “Its nuts are round.” is visible
16. Press `[data-section=summary] .learn-how dd a[href*="index.html"]`
17. → `h1` says `Oak`

</details>

<details><summary><code>catalogue.plain-words</code> (normal) A list uses the reader's words, not those of its storage</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: none

1. Open the page *audios*
2. → `article` does not say `No audio have been added`
3. → `article` does not say `catalog snapshot`
4. Open the page *topics*
5. → `article` does not say `loaded records`
6. → `article` does not say `signal values`

</details>

<details><summary><code>catalogue.reading-status-is-confirmed</code> (normal) Change the reading status inside a collection</summary>

`_sphinx_ai_learn` · sites: template · windows: desktop · effect: none

1. Open the page *completed*
2. Put `Completed` into the browser storage entry `learn-user:v1:learn-hub:reading:topic-bayesian-regression` (`name…`: into every entry that begins so; there must be one)
3. Reload the page
4. → the link **Bayesian Regression** is visible
5. Choose `Want to Read` in the field **Reading status for Bayesian Regression**
6. → `[data-user-library]` says `Bayesian Regression is now in Want to Read.`
7. → `[data-library-status]` says `0 records in Completed.`

</details>

<details><summary><code>catalogue.keyboard-after-load-more</code> (normal) The keyboard stays in the list after loading the rest</summary>

`_sphinx_ai_learn` · sites: many · windows: desktop · effect: none

1. Open the page *topics*
2. Press `[data-display-load-more]`
3. → `.learn-topic-link:text-is('Maple')` is visible
4. → the keyboard is in `[data-learn-explorer]`

</details>

<details><summary><code>catalogue.keyboard-after-clear</code> (normal) The keyboard is in the search field after everything is cleared</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: none

1. Open the page *topics*
2. Type into the searchbox **Explore topics**: `bayes`
3. → there are 1 of `.learn-topic-row`
4. Press the button **Clear search and filters**
5. → there are 2 of `.learn-topic-row`
6. → the keyboard is in the searchbox **Explore topics**

</details>

<details><summary><code>catalogue.light-page</code> (normal) A list loads no studio and asks no AI proxy</summary>

`_sphinx_ai_learn` · sites: template · windows: desktop · effect: none

1. Open the page *topics*
2. → the page fetched 1 address(es) with `/_static/topic.js` since it was opened
3. → the page fetched 0 address(es) with `-generation.js` since it was opened
4. → the page fetched 0 address(es) with `:8901/` since it was opened

</details>

<details><summary><code>catalogue.light-start</code> (normal) A page without a studio asks no AI proxy, and still offers Research</summary>

`_sphinx_ai_learn` · sites: template · windows: desktop · effect: none

1. Open the page *home*
2. → the page fetched 0 address(es) with `-generation` since it was opened
3. → the page fetched 0 address(es) with `endpoint-runtime.js` since it was opened
4. → the page fetched 0 address(es) with `:8901/` since it was opened
5. Open the page *learn home*
6. → the page fetched 0 address(es) with `-generation` since it was opened
7. → the page fetched 0 address(es) with `endpoint-runtime.js` since it was opened
8. → the page fetched 0 address(es) with `:8901/` since it was opened
9. → the field **Mode** is visible

</details>

<details><summary><code>catalogue.no-empty-signals</code> (normal) A topic without signals shows no empty boxes</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: none

1. Open the page *topics*
2. → the link **Bayesian Regression** is visible
3. → `[data-learn-explorer]` does not say `YouTube`

</details>

<details><summary><code>catalogue.a-cited-source-is-used</code> (normal) A source that a topic cites is not called unrelated</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: none

1. Open the page *sources*
2. → `.learn-topic-row` says `scikit-learn: Linear Models`
3. → `.learn-topic-row` says `Used by 1 topic`

</details>

<details><summary><code>catalogue.switch-other-page</code> (normal) A prompt that was switched off stays off when another one is switched off on its own page</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: none

1. Open the page *topic prompts*
2. Press `.learn-prompt-link[href^='eli14/']`
3. Press `label:has([data-prompt-toggle=eli14])`
4. Open the page *topic prompts*
5. Press `.learn-prompt-link[href^='knowledge-gaps/']`
6. Press `label:has([data-prompt-toggle=knowledge-gaps])`
7. Open the page *topic prompts*
8. → `label:has([data-prompt-toggle=knowledge-gaps]:not(:checked))` is visible
9. → `label:has([data-prompt-toggle=eli14]:not(:checked))` is visible

</details>

<details><summary><code>catalogue.no-grid-buttons</code> (normal) The number of columns of a collection follows the window, not a button</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: none

1. Open the page *completed*
2. → the link **← Back to Collections** is visible
3. → `[data-library-grid]` is not visible
4. Put `Completed` into the browser storage entry `learn-user:v1:learn-hub:reading:topic-bayesian-regression` (`name…`: into every entry that begins so; there must be one)
5. Put `Completed` into the browser storage entry `learn-user:v1:learn-hub:reading:topic-gaussian-processes` (`name…`: into every entry that begins so; there must be one)
6. Put `Completed` into the browser storage entry `learn-user:v1:learn-hub:reading:source-sklearn-linear-models` (`name…`: into every entry that begins so; there must be one)
7. Reload the page
8. → `.learn-library-item:nth-child(3)` stands beside css: .learn-library-item:nth-child(1), at the same height
9. Make the window 768 px wide and 900 px high
10. → `.learn-library-item:nth-child(2)` stands beside css: .learn-library-item:nth-child(1), at the same height

</details>

<details><summary><code>catalogue.home-names</code> (normal) The AI Learn home page names each list once</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: none · **known defect:** `scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn/home-cards-say-the-name-twice.md`

1. Open the page *learn home*
2. → `article a:has-text('Open Problems')` is visible
3. → `article` does not say `open-problems`

</details>

<details><summary><code>catalogue.a-short-rest</code> (edge) Thirteen prompts are all shown, without a button for the last one</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: none

1. Open the page *topic prompts*
2. → there are 13 of `.learn-prompt-card`
3. → `[data-display-load-more]` is not visible

</details>

<details><summary><code>catalogue.search-all</code> (edge) Find a topic that is on the second page of the list</summary>

`_sphinx_ai_learn` · sites: many · windows: desktop, phone · effect: none

1. Open the page *topics*
2. Type into the searchbox **Explore topics**: `yew`
3. Press the key `Enter`
4. → there are 1 of `.learn-topic-row`
5. → `.learn-topic-row` says `Yew`

</details>

<details><summary><code>catalogue.newest-first</code> (edge) The newest topic of all stands first</summary>

`_sphinx_ai_learn` · sites: many · windows: desktop · effect: none

1. Open the page *topics*
2. → `.learn-topic-row:first-child` says `Yew`

</details>

<details><summary><code>catalogue.shared-category</code> (edge) An address with a category that only one topic of the second page has</summary>

`_sphinx_ai_learn` · sites: many · windows: desktop · effect: none

1. Open the page *poisonous topics*
2. → there are 1 of `.learn-topic-row`

</details>

<details><summary><code>catalogue.words-in-any-order</code> (edge) Search with the words in another order</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: none

1. Open the page *topics*
2. Type into the searchbox **Explore topics**: `regression  bayesian`
3. Press the key `Enter`
4. → `.learn-topic-row` says `Bayesian Regression`

</details>

<details><summary><code>catalogue.labels-are-no-text</code> (edge) A search does not find the labels of a row</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: none

1. Open the page *sources*
2. Type into the searchbox **Explore sources**: `format`
3. Press the key `Enter`
4. → there are 0 of `.learn-topic-row`

</details>

<details><summary><code>catalogue.no-match</code> (edge) Nothing matches: the list says so and offers a way back</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop, phone · effect: none

1. Open the page *topics*
2. Type into the searchbox **Explore topics**: `zzzzzz`
3. Press the key `Enter`
4. → `section#topics` says `No topic is about “zzzzzz” yet.`
5. Press the button **Clear search and filters**
6. → there are 2 of `.learn-topic-row`

</details>

<details><summary><code>catalogue.nothing-yet</code> (edge) A site without a record says that nothing is there yet</summary>

`_sphinx_ai_learn` · sites: empty · windows: desktop · effect: none

1. Open the page *topics*
2. → `section#topics` says `No topics yet.`

</details>

<details><summary><code>catalogue.first-question</code> (edge) The first reader of a new site asks, and starts the first topic</summary>

`_sphinx_ai_learn` · sites: empty · windows: desktop, phone · effect: none

1. Open the page *topics*
2. → the button **Filter and sort** is not visible
3. Type into the searchbox **Explore topics**: `Which owl lives here?`
4. → `[data-explorer-status]` says `No topic is about “Which owl lives here?” yet.`
5. Press the link **Create a topic**
6. → `[data-form-wish]` holds `Which owl lives here?`

</details>

<details><summary><code>catalogue.a-filter-hides-it</code> (edge) A filter hides the only match: the list says so and takes it away</summary>

`_sphinx_ai_learn` · sites: many · windows: desktop, phone · effect: none

1. Open the page *poisonous topics*
2. Type into the searchbox **Explore topics**: `bayesian`
3. → `[data-explorer-next]` says `2 topics without the filters`
4. Press the button **Clear the filters**
5. → `.learn-topic-row` says `Bayesian Regression`
6. → the keyboard is in the searchbox **Explore topics**

</details>

<details><summary><code>catalogue.chosen-filter-is-named</code> (edge) A chosen category is named after the filters are closed</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: none

1. Open the page *topics*
2. Press the button **Filter and sort**
3. Choose `Machine Learning` in `select[name=category]`
4. Press the button **Filter and sort**
5. → `select[name=category]` is not visible
6. → `[data-explorer-status]` says `Machine Learning`

</details>

<details><summary><code>catalogue.players-stay</code> (edge) Typing in the video search loads no player again</summary>

`_sphinx_ai_learn` · sites: many · windows: desktop · effect: none

1. Open the page *videos*
2. Press the key `Tab`
3. Type into the searchbox **Explore videos**: `t`
4. Type into the searchbox **Explore videos**: `tree`
5. → `[data-learn-explorer]` says `Planting a tree`
6. → the page fetched 2 address(es) with `/embed/` since it was opened

</details>

<details><summary><code>catalogue.switch-other-tab</code> (edge) The switches of two tabs show the same, and none undoes the other</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: none

1. Open the page *topic prompts*
2. Open topic prompts in another tab and go on there
3. Press `label:has([data-prompt-toggle=eli14])`
4. Go to the tab that was in front before
5. → `label:has([data-prompt-toggle=eli14]:not(:checked))` is visible
6. Press `label:has([data-prompt-toggle=knowledge-gaps])`
7. Reload the page
8. → `label:has([data-prompt-toggle=knowledge-gaps]:not(:checked))` is visible
9. → `label:has([data-prompt-toggle=eli14]:not(:checked))` is visible

</details>

<details><summary><code>catalogue.right-to-left</code> (edge) A title from right to left is set from right to left</summary>

`_sphinx_ai_learn` · sites: many · windows: desktop · effect: none

1. Open the page *topics*
2. Press `[data-display-load-more]`
3. → `section#topics` says `شجرة الزيتون`
4. → `.learn-topic-row p:dir(rtl)` is visible

</details>

<details><summary><code>catalogue.right-to-left-form</code> (edge) A form about a record with a title from right to left, found by its name among forty-two</summary>

`_sphinx_ai_learn` · sites: many · windows: desktop · effect: none

1. Open the page *new video*
2. Press `[data-form-line=about] > summary`
3. Type into `[data-generation-context-filter=topic]`: `زيتون`
4. → there are 1 of `[data-generation-context-list=topic] label:not([hidden])`
5. Press the radio **شجرة الزيتون…**
6. → `[data-form-line=about] [data-form-said]` says `شجرة الزيتون`
7. Type into `[data-generation-context-filter=topic]`: `no such tree`
8. → `[data-generation-context-empty=topic]` is visible
9. → `[data-form-line=about] [data-form-said]` says `شجرة الزيتون`

</details>

<details><summary><code>catalogue.right-to-left-page</code> (edge) The page of a record with a title from right to left</summary>

`_sphinx_ai_learn` · sites: many · windows: desktop · effect: none

1. Open the page *topics*
2. Press the link **شجرة الزيتون**
3. → `[data-section=summary]` says `شجرة دائمة الخضرة`
4. → the text of `[data-section=summary] .learn-section-content > p` begins at its right side (left or right)

</details>

<details><summary><code>catalogue.viewer-long-word</code> (edge) A title with a word wider than the phone</summary>

`_sphinx_ai_learn` · sites: many · windows: phone · effect: none · **known defect:** `scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn/a-long-word-pushes-the-viewer-controls-out.md`

1. Open the page *whiteboards*
2. Press the button **Open whiteboard image viewer: Donaudampfschifffahrt…**
3. → `.learn-lightbox-counter` says `1 / 2`
4. → the button **Next image** is inside the window and nothing covers it

</details>

<details><summary><code>catalogue.offline</code> (failure) Load the rest without a connection, then with one</summary>

`_sphinx_ai_learn` · sites: many · windows: desktop, phone · effect: none

1. Open the page *topics*
2. Switch the internet connection off
3. Press `[data-display-load-more]`
4. Wait 1 s
5. → there are 12 of `.learn-topic-row`
6. → “The list of all 42 topics could not be loaded…” is inside the window and nothing covers it
7. Switch the internet connection on
8. Press the button **Try again**
9. → `[data-explorer-problem]` is not visible
10. → `.learn-topic-link:text-is('Maple')` is visible

</details>

<details><summary><code>catalogue.switch-not-kept</code> (failure) The browser is full: the switch of a prompt does not claim what it did not keep</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: none

1. Open the page *learn home*
2. Let the browser refuse to store entries that begin with `learn` from the next page on, as when it is full
3. Open the page *topic prompts*
4. Press `.learn-prompt-card label.learn-switch`
5. → `article` says `This browser does not store settings`
6. → `.learn-prompt-card .learn-said.learn-problem` is inside the window and nothing covers it

</details>
