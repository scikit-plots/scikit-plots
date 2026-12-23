"""One word says where answers are kept (``_places.py``)."""

from __future__ import annotations

import pytest

from .._places import read_places
from .._service._config import FeedbackServiceConfigError, load_service_config
from .._stores import StoreError

SITE = "https://github.com/lab/course"


def config(storage="", site=SITE, **more):
    """Return what the service makes of the settings, for the channel ``dev``."""
    env = {"FEEDBACK_STORAGE": storage, "FEEDBACK_SITE": site, **more}
    return load_service_config(env).targets_for("docs", "dev")[1]


def test_the_address_of_the_site_is_enough():
    (target,) = config()
    assert (target.provider, target.role, target.repo, target.branch, target.feedback_path) == (
        "github", "primary", "lab/course-feedback", "main", "dev")
    # A review is a page of the platform; a word never shows it to readers.
    assert not target.expose_links


@pytest.mark.parametrize(("word", "provider", "repo", "branch", "folder", "api"), [
    ("gitlab", "gitlab", "lab/course-feedback", "main", "dev", "https://gitlab.com/api/v4"),
    ("bitbucket", "bitbucket", "lab/course-feedback", "main", "dev", "https://api.bitbucket.org/2.0"),
    ("github:people", "github", "people/course-feedback", "main", "dev", "https://api.github.com"),
    ("github:lab/answers@files", "github", "lab/answers", "files", "dev", "https://api.github.com"),
    ("github:lab/answers@main:all/{site_id}/{channel}", "github", "lab/answers", "main", "all/docs/dev", "https://api.github.com"),
    ("site@main:docs/_feedback/{channel}", "github", "lab/course", "main", "docs/_feedback/dev", "https://api.github.com"),
    ("gitlab:https://git.example.org/lab/group/answers", "gitlab", "lab/group/answers", "main", "dev", "https://git.example.org/api/v4"),
    ("github:https://ghe.example/lab/answers", "github", "lab/answers", "main", "dev", "https://ghe.example/api/v3"),
])
def test_a_repository_in_one_word(word, provider, repo, branch, folder, api):
    (target,) = config(word)
    assert (target.provider, target.repo, target.branch, target.feedback_path, target.api_url) == (
        provider, repo, branch, folder, api)


def test_other_places_in_one_word(tmp_path):
    (database,) = config("sqlite", site="")
    assert (database.provider, database.database) == ("sqlite", "feedback.sqlite3")
    (database,) = config(f"sqlite:{tmp_path}/a b.sqlite3", site="")
    assert database.database == f"{tmp_path}/a b.sqlite3"
    (folder,) = config(str(tmp_path), site="")
    assert (folder.provider, folder.repository_path, folder.feedback_path) == ("git", str(tmp_path), "dev")
    (hook,) = config("https://ingest.example.org/v1/events", site="")
    assert (hook.provider, hook.url, hook.allow_http) == ("webhook", "https://ingest.example.org/v1/events", False)
    (hook,) = config("http://ingest.internal/v1/events", site="")
    assert hook.allow_http
    with pytest.raises(FeedbackServiceConfigError, match="must use HTTPS"):
        config("http://ingest.example.org/v1/events", site="")


def test_a_copy_on_a_git_platform_is_named_and_not_written_to():
    places = read_places("github, github, huggingface, codeberg:people", site=SITE)
    assert [store.label for store in places.repositories] == [
        "GitHub: lab/course-feedback",
        "GitHub: lab/course-feedback-backup",
        "Hugging Face: lab/course-feedback-backup",
        "Codeberg: people/course-feedback-backup",
    ]
    assert [target["repo"] for target in places.targets] == ["lab/course-feedback"]


def test_a_database_or_a_service_gets_each_answer_along_with_the_main_place(tmp_path):
    targets = config(f"gitlab, sqlite:{tmp_path}/a, github, sqlite:{tmp_path}/b, https://ingest.example.org/x")
    assert [(target.id, target.role) for target in targets] == [
        ("gitlab", "primary"), ("sqlite", "mirror"), ("sqlite-2", "mirror"), ("webhook", "mirror")]


@pytest.mark.parametrize(("places", "message"), [
    ("huggingface", "answers cannot be proposed on Hugging Face"),
    ("codeberg", "answers cannot be proposed on Codeberg"),
    ("sqlite, github", "GitHub: lab/course-feedback is a copy that the main place fills with Git"),
    ("/srv/feedback, github", "no repository on a Git platform"),
    ("site@main:docs/_feedback, github", "feedback needs a repository of its own"),
    ("github, github:lab/course-feedback", "is there twice"),
    ("github,", "'' is not a place"),
    ("githup", "'githup' is not a place; write one of bitbucket, github, gitlab, site@main:<folder>"),
    ("feedback.sqlite3", "is not a place"),
    ("youtube", "is not a place"),
    ([], "at least one place"),
    ([7], "7 is not a place"),
    (7, "at least one place"),
])
def test_a_place_that_cannot_work_says_why(places, message):
    with pytest.raises(StoreError, match=message):
        read_places(places, site=SITE)


def test_words_and_written_out_targets_can_stand_together():
    own = {"id": "own", "provider": "custom", "role": "mirror", "factory": "pkg.mod:make"}
    places = read_places(["github", own], site=SITE)
    assert places.targets[1] is own and places.targets[0]["role"] == "primary"


@pytest.mark.parametrize("places", ["site", "github@main:_feedback/{version}", "github@main:{channel"])
def test_a_folder_holds_only_known_placeholders(places):
    if places == "site":
        # The top of the repository of the site would mix answers with its files.
        with pytest.raises(FeedbackServiceConfigError, match="say in which folder"):
            config(places)
        return
    with pytest.raises(FeedbackServiceConfigError, match="placeholder|unbalanced"):
        config(places)
