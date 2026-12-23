"""Where files are kept: names, defaults and copies (``_stores.py``)."""

from __future__ import annotations

import pytest

from .._stores import (
    KINDS,
    PLATFORMS,
    StoreError,
    file_path,
    media_stores,
    site_repository,
    split_path,
    stores,
)

SITE = "https://github.com/lab/course"
SHA = "ab" * 32


def labels(kind, places=None, site=SITE):
    return [(store.role, store.label) for store in stores(kind, places, site=site)]


def test_the_name_of_a_repository_follows_from_the_site():
    # The names that the maintainer asked for: one repository for each kind, a copy ends in "-backup".
    assert labels("image", ["github", "github", "huggingface"]) == [
        ("main", "GitHub: lab/course-image"),
        ("copy", "GitHub: lab/course-image-backup"),
        ("copy", "Hugging Face: lab/course-image-backup"),
    ]


def test_every_further_copy_on_one_platform_has_a_number():
    assert [label for _role, label in labels("audio", ["github"] * 4)] == [
        "GitHub: lab/course-audio", "GitHub: lab/course-audio-backup",
        "GitHub: lab/course-audio-backup-2", "GitHub: lab/course-audio-backup-3"]


def test_a_place_can_name_its_owner_its_repository_and_its_branch():
    main, copy, other = stores("audio", ["github:lab/sounds@files/v2", "github", "huggingface:people"], site=SITE)
    assert main.address("a") == "https://raw.githubusercontent.com/lab/sounds/files/v2/a"
    # The first repository on the platform is still a copy, so its name says so.
    assert (copy.repository, other.repository) == ("lab/course-audio-backup", "people/course-audio-backup")


def test_a_film_has_a_player_and_a_store():
    # YouTube gives no file back. The place after it is the main one, not a copy.
    assert labels("video") == [("player", "YouTube"), ("main", "Hugging Face: lab/course-video")]
    assert labels("video", ["huggingface", "youtube", "github"]) == [
        ("main", "Hugging Face: lab/course-video"), ("player", "YouTube"), ("copy", "GitHub: lab/course-video-backup")]


@pytest.mark.parametrize(("site", "audio", "image"), [
    ("https://github.com/lab/course", "GitHub", "GitHub"),
    ("https://gitlab.com/lab/course", "GitLab", "GitLab"),
    # One free workspace or account has room for about an hour of sound there.
    ("https://bitbucket.org/lab/course", "Hugging Face", "Bitbucket"),
    ("https://codeberg.org/lab/course", "Hugging Face", "Codeberg"),
    ("https://huggingface.co/spaces/lab/course", "Hugging Face", "Hugging Face"),
])
def test_by_default_everything_stays_where_the_site_is_if_there_is_room(site, audio, image):
    assert labels("audio", site=site) == [("main", f"{audio}: lab/course-audio")]
    assert labels("image", site=site) == [("main", f"{image}: lab/course-image")]


@pytest.mark.parametrize(("place", "address"), [
    ("github", "https://raw.githubusercontent.com/lab/course-audio/main/P"),
    ("gitlab", "https://gitlab.com/lab/course-audio/-/raw/main/P"),
    ("codeberg", "https://codeberg.org/lab/course-audio/raw/branch/main/P"),
    ("bitbucket", "https://bitbucket.org/lab/course-audio/raw/main/P"),
    ("huggingface", "https://huggingface.co/datasets/lab/course-audio/resolve/main/P"),
    ("https://media.example.org/x/{path}?a=1", "https://media.example.org/x/P?a=1"),
    ("http://localhost:9000/bucket/{path}", "http://localhost:9000/bucket/P"),
    ("http://192.168.1.20/{path}", "http://192.168.1.20/P"),
    ("/_static/media", "/_static/media/P"),
    ("../media/", "../media/P"),
])
def test_the_address_of_a_file(place, address):
    (store,) = stores("audio", place, site=SITE)
    assert store.address("P") == address
    assert bool(store.web) == (store.platform in PLATFORMS)


@pytest.mark.parametrize(("places", "message"), [
    ([], "at least one"),
    ([""], "a place is a text"),
    ([None], "a place is a text"),
    ("youtube", "films only"),
    ("youtube:lab/course", "is not a place"),
    ("githup", "is not a place"),
    ("GitHub", "is not a place"),
    ("~/media", "is not a place"),
    ("../../etc/{path}", "is not a place"),
    ("github:lab/a/b", "is not the name of a repository"),
    ("github:lab/a--b", "is not the name of a repository"),
    ("github:lab/" + "a" * 97, "is not the name of a repository"),
    ("github:../a", "is not the name of a repository"),
    ("github@-x", "is not the name of a branch"),
    ("github@a..b", "is not the name of a branch"),
    ("https://media.example.org/", "write an https:// address"),
    ("https://media.example.org/{path}/{path}", "write an https:// address"),
    ("https://media.example.org/{file}/{path}", "write an https:// address"),
    ("https://me:secret@media.example.org/{path}", "must not hold a name or a password"),
    ("gitlab:https://me:secret@git.example.org/lab/a", "must not hold a name or a password"),
    ("gitlab:http://git.example.org/lab/a", "the page of the repository"),
    ("gitlab:https://git.example.org/lab/a?x=1", "the page of the repository"),
    ("gitlab:https://git.example.org/lab", "is not the name of a repository"),
    ("huggingface:https://hub.example.org/lab/a", "there is one Hugging Face"),
    ("github@main:/a", "is not a folder"),
    ("github@main:a/", "is not a folder"),
    ("github@main:a/../b", "is not a folder"),
    ("github@main:../b", "is not a folder"),
    ("https://media.example.org/{path}#a", "write an https:// address"),
    ("https://media.example.org:x/{path}", "write an https:// address"),
    ('https://media.example.org/"onerror="/{path}', "write an https:// address"),
    ("http://media.example.org/{path}", "write an https:// address"),
    ("javascript://x/{path}", "write an https:// address"),
    (["github", "github:lab/course-audio"], "is there twice"),
    (["../media", "../media/"], "is there twice"),
])
def test_a_place_that_cannot_be_used_says_what_to_write(places, message):
    with pytest.raises(StoreError, match=message) as caught:
        stores("audio", places, site=SITE)
    assert str(caught.value).startswith("audio: ")


@pytest.mark.parametrize("place", ["https://me:secret@media.example.org/{path}", "gitlab:https://me:secret@git.example.org/lab/a"])
def test_a_password_in_an_address_does_not_reach_a_log(place):
    with pytest.raises(StoreError) as caught:
        stores("audio", place, site=SITE)
    assert "secret" not in str(caught.value) and "example.org" not in str(caught.value)


def test_a_place_can_be_a_folder_in_the_repository_of_the_site():
    (store,) = stores("feedback", "site@main:docs/_feedback/{channel}", site=SITE)
    assert (store.repository, store.branch, store.folder) == ("lab/course", "main", "docs/_feedback/{channel}")
    assert store.address("a.json") == "https://raw.githubusercontent.com/lab/course/main/docs/_feedback/{channel}/a.json"
    with pytest.raises(StoreError, match="give its address as 'site'"):
        stores("feedback", "site@main:docs/_feedback")
    with pytest.raises(StoreError, match="give its address as 'site'"):
        stores("feedback", "site@main:docs/_feedback", site="https://git.lab.example/lab/course")


def test_a_repository_can_be_on_a_server_of_ones_own():
    lab, hub, usual = stores("audio", [
        "gitlab:https://git.example.org:8443/lab/group/sounds@files", "github:https://ghe.example/lab/sounds",
        "github:https://github.com/lab/sounds"], site=SITE)
    assert lab.address("a") == "https://git.example.org:8443/lab/group/sounds/-/raw/files/a"
    assert lab.web == lab.label == "https://git.example.org:8443/lab/group/sounds"
    assert hub.address("a") == "https://ghe.example/lab/sounds/raw/main/a"
    assert usual.server == "" and usual.label == "GitHub: lab/sounds"
    # The same name on a second server is another place.
    assert len(stores("audio", ["gitlab:https://a.example/lab/x", "gitlab:https://b.example/lab/x"])) == 2


def test_a_name_needs_a_site_and_an_address_does_not():
    with pytest.raises(StoreError, match="give its address as 'site'"):
        stores("audio", "github")
    assert stores("audio", "https://media.example.org/{path}")[0].role == "main"
    assert stores("audio", "github:lab/sounds")[0].repository == "lab/sounds"


@pytest.mark.parametrize(("site", "expected"), [
    ("https://github.com/lab/course.git", ("github", "lab/course")),
    ("https://gitlab.com/lab/group/course/", ("gitlab", "lab/group/course")),
    ("https://huggingface.co/datasets/lab/course", ("huggingface", "lab/course")),
    ("https://git.lab.example/team/group/course", ("", "team/group/course")),
    ("lab/course", ("", "lab/course")),
])
def test_the_address_of_a_site(site, expected):
    assert site_repository(site) == expected


@pytest.mark.parametrize("site", ["course", "https://github.com/lab", "https://github.com/a/b/c", "https://lab.github.io", "a b/c"])
def test_a_site_without_a_repository_is_refused(site):
    with pytest.raises(StoreError, match="site: write the address"):
        site_repository(site)


def test_groups_in_groups_exist_on_one_platform():
    site = "https://gitlab.com/lab/group/course"
    assert stores("image", "gitlab", site=site)[0].repository == "lab/group/course-image"
    with pytest.raises(StoreError, match="write github:<owner>"):
        stores("image", ["gitlab", "github"], site=site)
    assert stores("image", ["gitlab", "github:lab"], site=site)[1].repository == "lab/course-image-backup"


def test_the_setting():
    assert media_stores({}) == {}
    assert set(media_stores({"site": SITE})) == set(KINDS)
    # Without a site only what is named has a store; with one, the rest has its defaults.
    assert set(media_stores({"audio": "../media/"})) == {"audio"}
    found = media_stores({"site": SITE, "audio": ["huggingface", "github"]})
    assert [store.platform for store in found["audio"]] == ["huggingface", "github"]
    assert [store.platform for store in found["document"]] == ["github"]
    # An own server has no short name, so nothing is assumed for it.
    assert set(media_stores({"site": "https://git.lab.example/lab/course", "image": "github"})) == {"image"}


@pytest.mark.parametrize(("setting", "message"), [
    ([], "write a dictionary"),
    ({"sound": "github"}, "sound: write site, or one of document"),
    ({"site": "course"}, "site: write the address"),
    ({"site": SITE, "audio": "youtube"}, "audio: YouTube"),
    ({"site": SITE, "audio": ""}, "audio: a place"),
])
def test_a_wrong_setting_is_named(setting, message):
    with pytest.raises(StoreError, match=message):
        media_stores(setting)


def test_a_path_is_made_from_the_content():
    path = file_path("audio", SHA, "mp3")
    assert path == f"audio/ab/{SHA}.mp3"
    assert split_path(path) == ("audio", SHA, "mp3")


@pytest.mark.parametrize(("kind", "digest", "ending"), [
    ("audio", SHA[:-1], "mp3"), ("audio", SHA, "exe"), ("sound", SHA, "mp3"), ("audio", SHA + "\n", "mp3"), ("audio", "../" + SHA, "mp3")])
def test_nothing_else_becomes_a_path(kind, digest, ending):
    with pytest.raises(StoreError, match="sha256"):
        file_path(kind, digest, ending)
