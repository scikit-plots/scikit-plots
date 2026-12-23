# What is tested: videos

Written by `docs_stack_ui.py guide` from `tools/maint_tools/docs_stack_ui_data/cases/videos.json`. Do not edit it.
How to use it: [`UI_TESTING.md`](../UI_TESTING.md).

<details><summary><code>video.waits-for-a-press</code> (normal) A page with videos asks nobody for them before a press</summary>

`_sphinxcontrib_youtube` · sites: main · windows: desktop, phone · effect: none

1. Open the page *videos*
2. → the page fetched 0 address(es) with `youtu` since it was opened
3. → the page fetched 0 address(es) with `vimeo` since it was opened
4. → the page fetched 0 address(es) with `video.example.org` since it was opened
5. Press the link **Play Principal Component Analysis in Python Plays from YouTube**
6. → the page fetched 1 address(es) with `https://www.youtube.com/embed/JXtISpdDPNY?start=42&autoplay=1` since it was opened
7. → the keyboard is in `iframe`
8. → there are 1 of `iframe`
9. → the link **Play Principal Component Analysis in Python Plays from YouTube** is not visible

</details>

<details><summary><code>video.one-at-a-time</code> (normal) The next video ends the one before</summary>

`_sphinxcontrib_youtube` · sites: main · windows: desktop, phone · effect: none

1. Open the page *videos*
2. Press the link **Play Principal Component Analysis in Python Plays from YouTube**
3. Press the link **Play A film Plays from Vimeo**
4. → the link **Play Principal Component Analysis in Python Plays from YouTube** is visible
5. Press the link **Play A lecture Plays from video.example.org**
6. → the link **Play A film Plays from Vimeo** is visible
7. → there are 1 of `iframe`
8. → the page fetched 1 address(es) with `https://video.example.org/videos/embed/327a21b3-374e-4373-8b2c-494c9f5e1f19?autoplay=1` since it was opened

</details>

<details><summary><code>video.on-paper</code> (normal) The Markdown of a page has the name and the address of its videos</summary>

`_sphinxcontrib_youtube` · sites: main · windows: desktop · effect: none

1. Open the page *videos*
2. Press the button **Copy page as Markdown**
3. → the clipboard holds `[Principal Component Analysis in Python (YouTube video)](https://youtu.be/JXtISpdDPNY?t=42)`
4. → the clipboard holds `[A lecture (PeerTube video)](https://video.example.org/w/327a21b3-374e-4373-8b2c-494c9f5e1f19)`

</details>

<details><summary><code>video.behind-a-tab</code> (edge) A video that is behind another tab does not play on</summary>

`_sphinxcontrib_youtube` · sites: main · windows: desktop · effect: none

1. Open the page *videos*
2. Press the link **Play A video in a tab Plays from YouTube**
3. → `iframe` is visible
4. Press “Read it”
5. → “The text of the video.” is visible
6. Press “Watch it”
7. → the link **Play A video in a tab Plays from YouTube** is visible
8. → `iframe` is not visible

</details>

<details><summary><code>video.in-a-closed-box</code> (edge) A video in a box that is closed does not play on</summary>

`_sphinxcontrib_youtube` · sites: main · windows: desktop · effect: none

1. Open the page *videos*
2. Press “A box”
3. Press the link **Play A video in a box Plays from YouTube**
4. → `iframe` is visible
5. Press “A box”
6. Wait 0.5 s
7. Press “A box”
8. → the link **Play A video in a box Plays from YouTube** is visible
9. → `iframe` is not visible

</details>

<details><summary><code>video.in-a-card</code> (edge) A video without a title has the name of its card</summary>

`_sphinxcontrib_youtube` · sites: main · windows: desktop · effect: none

1. Open the page *videos*
2. → “A video in a card” is visible
3. Press the link **Play A video in a card Plays from YouTube**
4. → there are 1 of `iframe[title='A video in a card']`

</details>
