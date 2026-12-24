# What is tested: galleries

Written by `docs_stack_ui.py guide` from `tools/maint_tools/docs_stack_ui_data/cases/galleries.json`. Do not edit it.
How to use it: [`UI_TESTING.md`](../UI_TESTING.md).

<details><summary><code>gallery.search</code> (normal) Filter the videos</summary>

`_sphinx_youtube_gallery` · sites: main · windows: desktop, phone · effect: none

1. Open the page *media*
2. → “Principal Component Analysis in Python” is visible
3. Type into the searchbox **Filter this gallery**: `second`
4. Press the key `Enter`
5. → “A second video” is visible
6. → “Principal Component Analysis in Python” is not visible

</details>

<details><summary><code>gallery.sort</code> (normal) Sort by title and back</summary>

`_sphinx_youtube_gallery` · sites: main · windows: desktop · effect: none

1. Open the page *media*
2. → `.sk-collection .sd-card-title` says `Principal Component Analysis in Python A second video`
3. Press the button **Sort: Title A–Z**
4. → `.sk-collection .sd-card-title` says `A second video Principal Component Analysis in Python`
5. Press the button **Clear Title A–Z**
6. → `.sk-collection .sd-card-title` says `Principal Component Analysis in Python A second video`

</details>

<details><summary><code>gallery.clear</code> (normal) Take one filter back</summary>

`_sphinx_youtube_gallery` · sites: main · windows: desktop · effect: none

1. Open the page *media*
2. Type into the searchbox **Filter this gallery**: `second`
3. Press the key `Enter`
4. Press the button **Clear Search: second**
5. → “Principal Component Analysis in Python” is visible
6. → `.sk-collection-status` says `2 cards`

</details>

<details><summary><code>gallery.options</code> (normal) The options of the gallery open and close</summary>

`_sphinx_youtube_gallery` · sites: main · windows: desktop · effect: none

1. Open the page *media*
2. Press the button **More gallery options**
3. → the button **Reset view** is visible
4. Press the button **More gallery options**
5. → the button **Reset view** is not visible

</details>

<details><summary><code>gallery.goes-on-after-one-press</code> (normal) One press, and the rest of a long gallery comes while the reader scrolls</summary>

`_sphinx_youtube_gallery` · sites: main · windows: desktop, phone · effect: none

1. Open the page *long gallery*
2. → `.sk-collection-status` says `40 cards`
3. Press the key `End`
4. Wait 0.5 s
5. → there are 12 of `.sd-card`
6. Press the button **Show 12 more**
7. Press the key `End`
8. Wait 0.5 s
9. Press the key `End`
10. → there are 40 of `.sd-card`
11. → `.sk-collection-pager` says `40 of 40 shown`
12. Reload the page
13. → there are 40 of `.sd-card`

</details>

<details><summary><code>gallery.with-a-button</code> (normal) A gallery whose author wants a press for every twelve cards</summary>

`_sphinx_youtube_gallery` · sites: main · windows: desktop, phone · effect: none

1. Open the page *gallery with a button*
2. Press the button **Show 12 more**
3. Press the key `End`
4. Wait 0.5 s
5. → there are 24 of `.sd-card`
6. Press the button **Show 16 more**
7. → there are 40 of `.sd-card`

</details>

<details><summary><code>gallery.endless</code> (normal) A gallery that goes on by itself to its end</summary>

`_sphinx_youtube_gallery` · sites: main · windows: desktop, phone · effect: none

1. Open the page *endless gallery*
2. Press the key `End`
3. Wait 0.5 s
4. Press the key `End`
5. Wait 0.5 s
6. Press the key `End`
7. → there are 40 of `.sd-card`
8. → `.sk-collection-load-more` is not visible
9. Press the key `End`
10. Wait 0.5 s
11. → “This stands below the gallery.” is inside the window and nothing covers it

</details>

<details><summary><code>gallery.nothing</code> (edge) A filter without a result says so</summary>

`_sphinx_youtube_gallery` · sites: main · windows: desktop · effect: none

1. Open the page *media*
2. Type into the searchbox **Filter this gallery**: `zzzz`
3. Press the key `Enter`
4. → “A second video” is not visible
5. → `.sk-collection-status` says `0`

</details>

<details><summary><code>gallery.search-begins-anew</code> (edge) A search in a gallery that went on shows its first twelve cards again</summary>

`_sphinx_youtube_gallery` · sites: main · windows: desktop · effect: none

1. Open the page *gallery with a button*
2. Press the button **Show 12 more**
3. → there are 24 of `.sd-card`
4. Type into the searchbox **Filter this gallery**: `broad`
5. → `.sk-collection-status` says `32 of 40 cards`
6. → there are 12 of `.sd-card`
7. Type into the searchbox **Filter this gallery**: `needles`
8. → there are 8 of `.sd-card`
9. → `.sk-collection-load-more` is not visible

</details>

<details><summary><code>gallery.hostile-filter</code> (hostile) A script in the filter is only text</summary>

`_sphinx_youtube_gallery` · sites: main · windows: desktop · effect: none

1. Open the page *media*
2. Type into the searchbox **Filter this gallery**: `<img src=x onerror=window.__canary=1>`
3. Press the key `Enter`
4. Wait 0.5 s
5. → “A second video” is not visible

</details>
