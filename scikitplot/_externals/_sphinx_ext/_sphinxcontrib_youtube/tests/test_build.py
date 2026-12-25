"""Test sphinxcontrib.video extension."""

import pytest
from bs4 import BeautifulSoup, formatter

fmt = formatter.HTMLFormatter(indent=2, void_element_close_prefix=" /")


# -- HTML related tests --------------------------------------------------------


@pytest.mark.sphinx(testroot="video")
def test_youtube_html(app, status, warning, file_regression):
    """Test a youtube video in html build."""
    app.builder.build_all()

    html = (app.outdir / "youtube.html").read_text(encoding="utf8")
    html = BeautifulSoup(html, "html.parser")
    video = html.select(".video_wrapper")[0].prettify(formatter=fmt)
    file_regression.check(video, basename="youtube", extension=".html")


@pytest.mark.sphinx(testroot="video")
def test_vimeo_html(app, status, warning, file_regression):
    """Test a vimeo video in html build."""
    app.builder.build_all()

    html = (app.outdir / "vimeo.html").read_text(encoding="utf8")
    html = BeautifulSoup(html, "html.parser")
    video = html.select(".video_wrapper")[0].prettify(formatter=fmt)
    file_regression.check(video, basename="vimeo", extension=".html")


@pytest.mark.sphinx(testroot="video")
def test_peertube_html(app, status, warning, file_regression):
    """Test a peertube video in html build."""
    app.builder.build_all()

    html = (app.outdir / "peertube.html").read_text(encoding="utf8")
    html = BeautifulSoup(html, "html.parser")
    video = html.select(".video_wrapper")[0].prettify(formatter=fmt)
    file_regression.check(video, basename="peertube", extension=".html")


def _labelled(app, page, video):
    """Build the labelled videos; return the page and each video of it."""
    app.builder.build_all()
    html = BeautifulSoup((app.outdir / page).read_text(encoding="utf8"), "html.parser")
    return html, html.select(video)


@pytest.mark.sphinx(testroot="video")
def test_a_label_stands_once_in_the_page_and_belongs_to_the_wrapper(app, status, warning):
    """The player inside the wrapper has no id, whatever the platform and however many labels."""
    html, videos = _labelled(app, "labels.html", ".video_wrapper")
    ids = [tag["id"] for tag in html.select("[id]")]
    assert sorted(set(ids)) == sorted(ids)
    assert [video.get("id") for video in videos[:3]] == ["one-label", "second-label", "with-a-class"]
    # The other label of the same video is the empty tag that docutils writes for it.
    assert videos[1].find(id="first-label").name == "span"
    assert "id" not in videos[3].attrs
    for video in videos:
        assert "id" not in video.iframe.attrs
        assert not video.iframe.select("[id]")


@pytest.mark.sphinx(testroot="video")
def test_a_link_to_a_label_leads_to_its_video(app, status, warning):
    """Every reference of the page finds a wrapper."""
    html, videos = _labelled(app, "labels.html", ".video_wrapper")
    targets = [link["href"][1:] for link in html.select("a.reference.internal[href^='#']")]
    assert targets == ["one-label", "second-label", "with-a-class"]
    assert [html.find(id=target) for target in targets] == videos[:3]


@pytest.mark.sphinx(testroot="video")
def test_a_labelled_player_keeps_its_other_attributes(app, status, warning):
    """Only the id is taken from the player: all else is as in the same video without a label."""
    _, (first, _, third, plain) = _labelled(app, "labels.html", ".video_wrapper")
    assert first.iframe.attrs == {**plain.iframe.attrs, "title": "A labelled video"}
    assert third.iframe["class"] == ["wide"]
    assert third.iframe["lang"] == "tr"


# -- Latex related tests -------------------------------------------------------


@pytest.mark.sphinx("latex", testroot="video")
def test_latex(app, status, warning):
    """Test a youtube video in latex build."""
    app.builder.build_all()
    result = (app.outdir / "test-video.tex").read_text(encoding="utf8")

    assert r"\newcommand{\sphinxcontribyoutube}" in result
    assert r"\newcommand{\sphinxcontribvimeo}" in result
    assert r"\newcommand{\sphinxcontribpeertube}" in result

    assert r"\sphinxcontribyoutube{https://youtu.be/}{dQw4w9WgXcQ}{}" in result
    assert (
        r"\sphinxcontribvimeo{https://player.vimeo.com/video/}{148751763}{}" in result
    )
    assert (
        r"\sphinxcontribpeertube{https://peertube.tv/w/}{327a21b3-374e-4373-8b2c-494c9f5e1f19}{}"
        in result
    )


# -- Epub related tests --------------------------------------------------------


@pytest.mark.sphinx("epub", testroot="video")
def test_youtube_epub(app, status, warning, file_regression):
    """Test a youtube video in epub build."""
    app.builder.build_all()

    xhtml = (app.outdir / "youtube.xhtml").read_text(encoding="utf8")
    xhtml = BeautifulSoup(xhtml, "html.parser")
    video = xhtml.select(".video_link_url")[0].prettify(formatter=fmt)
    file_regression.check(video, basename="youtube", extension=".xhtml")


@pytest.mark.sphinx("epub", testroot="video")
def test_vimeo_epub(app, status, warning, file_regression):
    """Test a vimeo video in epub build."""
    app.builder.build_all()

    xhtml = (app.outdir / "vimeo.xhtml").read_text(encoding="utf8")
    xhtml = BeautifulSoup(xhtml, "html.parser")
    video = xhtml.select(".video_link_url")[0].prettify(formatter=fmt)
    file_regression.check(video, basename="vimeo", extension=".xhtml")


@pytest.mark.sphinx("epub", testroot="video")
def test_peertube_epub(app, status, warning, file_regression):
    """Test a peertube video in epub build."""
    app.builder.build_all()

    xhtml = (app.outdir / "peertube.xhtml").read_text(encoding="utf8")
    xhtml = BeautifulSoup(xhtml, "html.parser")
    video = xhtml.select(".video_link_url")[0].prettify(formatter=fmt)
    file_regression.check(video, basename="peertube", extension=".xhtml")


# -- Unsupported builders -------------------------------------------------------


@pytest.mark.sphinx("text", testroot="video")
def test_youtube_unsupported(app, status, warning):
    """Test a youtube video in unsupported build."""
    app.builder.build_all()

    assert "unsupported output format (node skipped)" in warning.getvalue()


@pytest.mark.sphinx("epub", testroot="video")
def test_a_labelled_link_in_an_epub_has_its_id_once(app, status, warning):
    """An e-book has only the link, and the link has the id."""
    html, links = _labelled(app, "labels.xhtml", ".video_link_url")
    ids = [tag["id"] for tag in html.select("[id]")]
    assert sorted(set(ids)) == sorted(ids)
    assert [link.get("id") for link in links] == ["one-label", "second-label", "with-a-class", None]
