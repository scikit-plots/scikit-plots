# What is tested: learn-media

Written by `docs_stack_ui.py guide` from `tools/maint_tools/docs_stack_ui_data/cases/learn-media.json`. Do not edit it.
How to use it: [`UI_TESTING.md`](../UI_TESTING.md).

<details><summary><code>media.film-as-file</code> (normal) A film that is a file plays on the page</summary>

`_sphinx_ai_learn` · sites: stores · windows: desktop, phone · effect: none

1. Open the page *a topic with files*
2. → the page fetched 0 address(es) with `/media/video/` since it was opened
3. Press play on `.learn-topic-media video`
4. → `.learn-topic-media video` plays or is shown, and comes from an address with `/_static/media/video/`

</details>

<details><summary><code>media.inventory</code> (normal) An inventory is a table and a list of check boxes, also on a phone</summary>

`_sphinx_ai_learn` · sites: stores · windows: desktop, phone · effect: none

1. Open the page *a topic with files*
2. → `.learn-section[data-section=stock] .learn-prose` says `Everything on Shelf A.`
3. → there are 18 of `.learn-section[data-section=stock] .learn-prose .learn-table td`
4. → `.learn-section[data-section=stock] .learn-prose .learn-table` says `<img src=x`
5. → there are 2 of `.learn-section[data-section=stock] .learn-prose .learn-task`
6. → there are 1 of `.learn-section[data-section=stock] .learn-prose [aria-label=Done]`
7. → `.learn-section[data-section=stock] .learn-prose .rubric` says `To order`
8. → `.learn-section[data-section=stock] .learn-prose pre` says `# a comment, no heading`
9. → `.learn-section[data-section=stock] .learn-prose` does not say `**`
10. → `.learn-section[data-section=stock] .learn-prose` does not say `|--`
11. → every text in `.learn-section[data-section=stock] .learn-prose` stands out from its ground (contrast 4.5, large text 3)
12. Turn the wheel over `.learn-section[data-section=stock] .learn-prose .learn-table td >> nth=1` by 200 px (less than 0: up)
13. → `.learn-section[data-section=stock] .learn-prose .learn-task >> nth=1` is visible

</details>

<details><summary><code>media.lists</code> (normal) The lists show films and pictures of stores, also in rows that the browser makes</summary>

`_sphinx_ai_learn` · sites: stores · windows: desktop, phone · effect: none

1. Open the page *videos*
2. → there are 1 of `.learn-explorer video`
3. Type into the searchbox **Explore videos**: `saw`
4. → `[data-learn-explorer]` says `1 video for “saw”`
5. Press play on `.learn-explorer video`
6. → `.learn-explorer video` plays or is shown, and comes from an address with `/_static/media/video/`
7. Open the page *whiteboards*
8. → `.learn-explorer img` plays or is shown, and comes from an address with `/_static/media/image/`

</details>

<details><summary><code>media.document</code> (normal) A document of a store opens in a new tab</summary>

`_sphinx_ai_learn` · sites: stores · windows: desktop, phone · effect: none

1. Open the page *a topic with files*
2. → `.learn-section[data-section=document]` says `MD · 37 bytes`
3. Press the link **Open document**
4. → a new tab opened at `/media/document/`

</details>

<details><summary><code>media.recording-from-a-copy</code> (edge) A recording plays from its copy when the main place is away, and nothing is fetched before</summary>

`_sphinx_ai_learn` · sites: stores · windows: desktop, phone · effect: none

1. Open the page *a topic with files*
2. → `.learn-section[data-section=audio]` says `WAV · 3 s · 24 KB`
3. → `.learn-section[data-section=audio]` says `Made with AI: lab/model-1`
4. → the page fetched 0 address(es) with `/audio/` since it was opened
5. Press play on `.learn-topic-media audio`
6. → `.learn-topic-media audio` plays or is shown, and comes from an address with `/_static/media/audio/`
7. → `.learn-section[data-section=audio]` does not say `could not be loaded`

</details>

<details><summary><code>media.lost-file</code> (edge) A recording that no place has says so</summary>

`_sphinx_ai_learn` · sites: stores · windows: desktop, phone · effect: none

1. Open the page *a lost recording*
2. → `h1` says `A lost recording`
3. Press play on `.learn-audio-player audio`
4. → `.learn-audio-player` says `This file could not be loaded. Check your connection.`
5. → the button **Try again** is visible

</details>

<details><summary><code>media.offline</code> (edge) A reader without a network is told why nothing plays, and can try again</summary>

`_sphinx_ai_learn` · sites: stores · windows: desktop · effect: none

1. Open the page *a topic with files*
2. Switch the internet connection off
3. Press play on `.learn-topic-media video`
4. → `.learn-section[data-section=video]` says `You are offline, and this file is not on this device.`
5. Switch the internet connection on
6. Press the button **Try again**
7. → `.learn-topic-media video` plays or is shown, and comes from an address with `/_static/media/video/`
8. → `.learn-section[data-section=video]` does not say `You are offline`

</details>

<details><summary><code>media.picture-from-a-copy</code> (edge) A picture comes from its copy, also in the viewer</summary>

`_sphinx_ai_learn` · sites: stores · windows: desktop, phone · effect: none

1. Open the page *a topic with files*
2. → `.learn-section[data-section=whiteboard] img` plays or is shown, and comes from an address with `/_static/media/image/`
3. Press `.learn-section[data-section=whiteboard] img`
4. → `.learn-lightbox-stage img` plays or is shown, and comes from an address with `/_static/media/image/`
5. Press the key `Escape`
6. → `.learn-lightbox` is not visible

</details>
