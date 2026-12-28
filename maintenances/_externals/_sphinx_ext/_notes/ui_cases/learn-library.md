# What is tested: learn-library

Written by `docs_stack_ui.py guide` from `tools/maint_tools/docs_stack_ui_data/cases/learn-library.json`. Do not edit it.
How to use it: [`UI_TESTING.md`](../UI_TESTING.md).

<details><summary><code>library.saved-everywhere</code> (normal) What a reader marked is counted and found, also after a reload</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop, phone · effect: none

1. Open the page *a topic*
2. Press the button **Bookmark**
3. Choose `Completed` in `[data-reading]`
4. Open the page *collections*
5. → `[data-collection-link="Completed"]` says `1`
6. → `[data-collection-link="Bookmarks"]` says `1`
7. → `[data-collection-link="Want to Read"]` says `0`
8. Press `[data-collection-link="Completed"]`
9. → the link **Bayesian Regression** is visible
10. Reload the page
11. → the link **Bayesian Regression** is visible

</details>

<details><summary><code>library.undo</code> (normal) A bookmark that was removed by mistake is named, and one press brings it back</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop, phone · effect: none

1. Open the page *bookmarks*
2. Put `true` into the browser storage entry `learn-user:v1:learn-hub:bookmark:topic-bayesian-regression` (`name…`: into every entry that begins so; there must be one)
3. Put `true` into the browser storage entry `learn-user:v1:learn-hub:bookmark:topic-gaussian-processes` (`name…`: into every entry that begins so; there must be one)
4. Put `true` into the browser storage entry `learn-user:v1:learn-hub:bookmark:source-sklearn-linear-models` (`name…`: into every entry that begins so; there must be one)
5. Reload the page
6. → there are 3 of `.learn-library-item`
7. Press `.learn-library-item:has(a:text-is('Bayesian Regression')) button`
8. → `[data-library-said]` says `Bayesian Regression is no longer in your bookmarks.`
9. → `[data-library-status]` says `2 bookmarks in this browser.`
10. → `[data-library-said]` is inside the window and nothing covers it
11. → the button **Undo** is inside the window and nothing covers it
12. Press the button **Undo**
13. → the link **Bayesian Regression** is visible
14. → `[data-library-said]` says `Bayesian Regression is in your bookmarks.`
15. → the keyboard is in `.learn-library-told`
16. Reload the page
17. → the link **Bayesian Regression** is visible
18. → the button **Undo** is not visible

</details>

<details><summary><code>library.archive-and-back</code> (normal) A draft goes to the archive of a studio and comes back, also after a reload</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: model

1. Open the page *new topic*
2. Type into the field **Creation brief…**: `Explain gradient descent to a beginner`
3. Press the button **Generate Now**
4. → `[data-record-result]` says `Gradient descent, draft`
5. Press `[data-generation-library] summary`
6. Press the button **Archive**
7. Press `[role=group][aria-label^='Archive this'] button:not(:has-text('Cancel'))`
8. Reload the page
9. → `[data-generation-library-status]` says `0 topic drafts`
10. Choose `All` in `[data-generation-library-filter]`
11. → `[data-generation-library]` says `Gradient descent, draft`
12. Press `[data-generation-library] summary`
13. Press the button **Restore**
14. Choose `Active` in `[data-generation-library-filter]`
15. → `[data-generation-library-status]` says `1 topic draft shown`

</details>

<details><summary><code>library.newest-first</code> (normal) The bookmark of today stands above that of yesterday</summary>

`_sphinx_ai_learn` · sites: many · windows: desktop · effect: none

1. Open the page *topics*
2. Press `[data-display-load-more]`
3. Press the link **Alder**
4. Press the button **Bookmark**
5. Open the page *a topic with videos*
6. Press the button **Bookmark**
7. Open the page *bookmarks*
8. → there are 2 of `.learn-library-item`
9. → `.learn-library-item:first-child` says `Yew`

</details>

<details><summary><code>library.keyboard-stays</code> (normal) The keyboard stays in a collection after a bookmark is removed</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: none · **known defect:** `scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn/list-controls-lose-the-keyboard.md`

1. Open the page *completed*
2. Put `true` into the browser storage entry `learn-user:v1:learn-hub:bookmark:topic-bayesian-regression` (`name…`: into every entry that begins so; there must be one)
3. Put `Completed` into the browser storage entry `learn-user:v1:learn-hub:reading:topic-bayesian-regression` (`name…`: into every entry that begins so; there must be one)
4. Reload the page
5. Press the button **Remove bookmark**
6. → the keyboard is in `[data-user-library]`

</details>

<details><summary><code>library.message-in-sight</code> (edge) In a list that is longer than the window, the message and Undo stay in sight, and no button covers them</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop, phone · effect: none

1. Open the page *bookmarks*
2. Put `true` into the browser storage entry `learn-user:v1:learn-hub:bookmark:problem-regression-uncertainty-choice` (`name…`: into every entry that begins so; there must be one)
3. Put `true` into the browser storage entry `learn-user:v1:learn-hub:bookmark:skill-audit-evaluation` (`name…`: into every entry that begins so; there must be one)
4. Put `true` into the browser storage entry `learn-user:v1:learn-hub:bookmark:skill-check-reference` (`name…`: into every entry that begins so; there must be one)
5. Put `true` into the browser storage entry `learn-user:v1:learn-hub:bookmark:skill-compare-model-assumptions` (`name…`: into every entry that begins so; there must be one)
6. Put `true` into the browser storage entry `learn-user:v1:learn-hub:bookmark:skill-trace-model-choice` (`name…`: into every entry that begins so; there must be one)
7. Put `true` into the browser storage entry `learn-user:v1:learn-hub:bookmark:skill-validate-probabilities` (`name…`: into every entry that begins so; there must be one)
8. Put `true` into the browser storage entry `learn-user:v1:learn-hub:bookmark:source-sklearn-gaussian-processes` (`name…`: into every entry that begins so; there must be one)
9. Put `true` into the browser storage entry `learn-user:v1:learn-hub:bookmark:source-sklearn-linear-models` (`name…`: into every entry that begins so; there must be one)
10. Reload the page
11. → there are 8 of `.learn-library-item`
12. Press `.learn-library-item:first-child button`
13. → `[data-library-said]` says `is no longer in your bookmarks.`
14. → `[data-library-said]` is inside the window and nothing covers it
15. → the button **Undo** is inside the window and nothing covers it
16. Press the button **Undo**
17. → there are 8 of `.learn-library-item`

</details>

<details><summary><code>library.gone</code> (edge) A saved record that the site no longer has is named</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: none

1. Open the page *bookmarks*
2. Put `true` into the browser storage entry `learn-user:v1:learn-hub:bookmark:topic-gone` (`name…`: into every entry that begins so; there must be one)
3. Reload the page
4. → `[data-user-library]` says `No longer on this site`

</details>

<details><summary><code>library.gone-and-back</code> (edge) A saved record that is gone keeps its name and its day, and Undo brings both back</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop, phone · effect: none

1. Open the page *bookmarks*
2. Put `true` into the browser storage entry `learn-user:v1:learn-hub:bookmark:topic-bayesian-regression` (`name…`: into every entry that begins so; there must be one)
3. Put `true` into the browser storage entry `learn-user:v1:learn-hub:bookmark:topic-ash` (`name…`: into every entry that begins so; there must be one)
4. Put `{"at":"2026-12-23T12:00:00.000Z","title":"Ash"}` into the browser storage entry `learn-user:v1:learn-hub:about-bookmark:topic-ash` (`name…`: into every entry that begins so; there must be one)
5. Put `Completed` into the browser storage entry `learn-user:v1:learn-hub:reading:topic-ash` (`name…`: into every entry that begins so; there must be one)
6. Put `{"at":"2026-12-24T12:00:00.000Z","title":"Ash"}` into the browser storage entry `learn-user:v1:learn-hub:about-reading:topic-ash` (`name…`: into every entry that begins so; there must be one)
7. Reload the page
8. → `.learn-library-item:first-child` says `Ash. No longer on this site`
9. → `.learn-library-item:first-child time` says `December 23, 2026`
10. → the text of `.learn-library-gone` is not cut off
11. → `[data-library-status]` says `2 bookmarks in this browser, 1 of them is no longer on this site.`
12. Press the button **Remove Ash**
13. → `[data-library-said]` says `Ash is no longer in your bookmarks.`
14. → `[data-library-status]` says `1 bookmark in this browser.`
15. Press the button **Undo**
16. → `.learn-library-gone time` says `December 23, 2026`
17. Open the page *collections*
18. → `[data-collection-link="Completed"]` says `1`
19. Open the page *completed*
20. → `.learn-library-gone` says `Since December 24, 2026`
21. → `[data-library-status]` says `1 record in Completed, and it is no longer on this site.`

</details>

<details><summary><code>library.old-day-in-two-tabs</code> (edge) What is saved in one tab stands first in the other, and Undo there brings the old day back</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: none

1. Open the page *bookmarks*
2. Put `true` into the browser storage entry `learn-user:v1:learn-hub:bookmark:topic-gaussian-processes` (`name…`: into every entry that begins so; there must be one)
3. Put `{"at":"2026-12-01T12:00:00.000Z","title":"Gaussian Processes"}` into the browser storage entry `learn-user:v1:learn-hub:about-bookmark:topic-gaussian-processes` (`name…`: into every entry that begins so; there must be one)
4. Reload the page
5. Open a topic in another tab and go on there
6. Press the button **Bookmark**
7. Go to the tab that was in front before
8. → there are 2 of `.learn-library-item`
9. → `.learn-library-item:first-child` says `Bayesian Regression`
10. → `.learn-library-item:first-child time` is visible
11. Press `.learn-library-item:has(a:text-is('Gaussian Processes')) button`
12. → there are 1 of `.learn-library-item`
13. Press the button **Undo**
14. → `.learn-library-item:has(a:text-is('Gaussian Processes')) time` says `December 1, 2026`

</details>

<details><summary><code>library.other-tab</code> (edge) A bookmark that is removed in another tab is removed here, and one press sets it again</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: none

1. Open the page *a topic*
2. Press the button **Bookmark**
3. → the button **Bookmarked** is visible
4. Open bookmarks in another tab and go on there
5. Choose `Completed` in `.learn-library-item select`
6. Press the button **Remove bookmark**
7. Go to the tab that was in front before
8. → the button **Bookmark** is visible
9. → `[data-reading]:has(option:checked:text-is('Completed'))` is visible
10. Press the button **Bookmark**
11. → the button **Bookmarked** is visible
12. Go to the tab that was in front before
13. → there are 1 of `.learn-library-item`

</details>

<details><summary><code>library.answer-other-tab</code> (edge) The bookmark of an answer that is removed in another tab is removed here, and one press sets it again</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: model

1. Open the page *a topic*
2. Press `[data-section=continue-learning] :nth-match(.learn-question, 2)`
3. → `.learn-answer h1` is visible
4. Press `.learn-answer >> text=Bookmark`
5. → `.learn-answer-says` says `It is in your bookmarks`
6. Open bookmarks in another tab and go on there
7. Press the button **Remove bookmark**
8. Go to the tab that was in front before
9. → `.learn-answer-says` says `It is no bookmark any more.`
10. Press `.learn-answer >> text=Bookmark`
11. → `.learn-answer-says` says `It is in your bookmarks`
12. Go to the tab that was in front before
13. → there are 1 of `.learn-library-item`

</details>

<details><summary><code>library.right-to-left</code> (edge) A bookmark with a title from right to left is set from right to left</summary>

`_sphinx_ai_learn` · sites: many · windows: desktop · effect: none

1. Open the page *topics*
2. Press the link **شجرة الزيتون**
3. Press the button **Bookmark**
4. Open the page *bookmarks*
5. → `.learn-library-title:dir(rtl)` says `شجرة الزيتون`
6. → `.learn-library-summary:dir(rtl)` says `شجرة دائمة الخضرة`

</details>

<details><summary><code>library.not-kept</code> (failure) The browser is full: a reading status that was not kept is not shown as chosen</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: none

1. Open the page *learn home*
2. Let the browser refuse to store entries that begin with `learn` from the next page on, as when it is full
3. Open the page *a topic*
4. Choose `Completed` in `[data-reading]`
5. → `[data-reading]` holds `Unread`
6. → `.learn-overview-actions .learn-said.learn-problem` is inside the window and nothing covers it

</details>

<details><summary><code>library.strange-storage</code> (hostile) Broken and hostile values in the storage are no records and run no script</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: none

1. Open the page *bookmarks*
2. Put `true` into the browser storage entry `learn-user:v1:learn-hub:bookmark:` (`name…`: into every entry that begins so; there must be one)
3. Put `<img src=x onerror=window.__canary=1>` into the browser storage entry `learn-user:v1:learn-hub:bookmark:topic-bayesian-regression` (`name…`: into every entry that begins so; there must be one)
4. Put `<img src=x onerror=window.__canary=1>` into the browser storage entry `learn-user:v1:learn-hub:reading:topic-gaussian-processes` (`name…`: into every entry that begins so; there must be one)
5. Reload the page
6. → `[data-user-library]` says `You do not have any bookmarks yet.`
7. Open the page *completed*
8. → `.learn-library-item` is not visible
9. Open the page *bookmarks*
10. Put `true` into the browser storage entry `learn-user:v1:learn-hub:bookmark:topic-gone` (`name…`: into every entry that begins so; there must be one)
11. Put `{"at":"<b>","title":"<img src=x onerror=window.__canary=1>"}` into the browser storage entry `learn-user:v1:learn-hub:about-bookmark:topic-gone` (`name…`: into every entry that begins so; there must be one)
12. Reload the page
13. → `.learn-library-gone` says `<img src=x onerror=window.__canary=1>. No longer on this site`

</details>
