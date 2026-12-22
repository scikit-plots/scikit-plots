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
6. → `.sk-collection-status` says `2 of 2`

</details>

<details><summary><code>gallery.options</code> (normal) The options of the gallery open and close</summary>

`_sphinx_youtube_gallery` · sites: main · windows: desktop · effect: none

1. Open the page *media*
2. Press the button **More gallery options**
3. → the button **Reset view** is visible
4. Press the button **More gallery options**
5. → the button **Reset view** is not visible

</details>

<details><summary><code>gallery.nothing</code> (edge) A filter without a result says so</summary>

`_sphinx_youtube_gallery` · sites: main · windows: desktop · effect: none

1. Open the page *media*
2. Type into the searchbox **Filter this gallery**: `zzzz`
3. Press the key `Enter`
4. → “A second video” is not visible
5. → `.sk-collection-status` says `0`

</details>

<details><summary><code>gallery.hostile-filter</code> (hostile) A script in the filter is only text</summary>

`_sphinx_youtube_gallery` · sites: main · windows: desktop · effect: none

1. Open the page *media*
2. Type into the searchbox **Filter this gallery**: `<img src=x onerror=window.__canary=1>`
3. Press the key `Enter`
4. Wait 0.5 s
5. → “A second video” is not visible

</details>
