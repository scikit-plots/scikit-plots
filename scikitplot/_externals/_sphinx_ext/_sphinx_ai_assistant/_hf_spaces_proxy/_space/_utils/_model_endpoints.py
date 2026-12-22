# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause
"""
Model endpoints: which provider answers a chat request, for which site.

One proxy serves several documentation sites, and the sites need not share a
provider: one may generate with Nebius Token Factory, another with Hugging
Face, a third with both. A :class:`ModelEndpoint` is one place the proxy can
send a chat request: its address, its credential and the models it accepts. A
site uses an ordered tuple of them, and :func:`select_endpoint` returns the
first one that accepts the requested model.

Notes
-----
**User note** -- Three endpoints are built in and configured by environment
variables (:data:`~._site_profiles.BUILTIN_ENDPOINT_IDS`): ``backend``
(``BACKEND_URL``), ``model-space`` (``HF_SPACES_MODEL_URL``) and
``huggingface`` (``HF_TOKEN``). More are declared under ``endpoints`` in the
site-profile registry. A site profile lists the ones it uses, in order of
preference. A site without a list, and any origin that has no profile, uses
the deployment default: ``backend`` when ``BACKEND_URL`` is set, otherwise
``model-space`` and ``huggingface``.

**Developer note** -- The order decides, never the model's name: the same
model id is often served by several providers. Selection happens before the
request is sent; there is no failover to the next endpoint when a provider
answers with an error, because that would bill a second account for a request
the reader made once. The *next* request does skip a provider that has just
refused (see :mod:`._availability`). A declared endpoint whose credential variable is unset
is not *ready* and accepts nothing, so a registry can name a provider before
its key exists. The built-in ``huggingface`` endpoint without ``HF_TOKEN``
still accepts its models, after every ready endpoint: the provider then
answers with its own authentication error.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from ._backend_model_catalog import BackendModelCatalog, models_url
from ._shared_logic import _validate_credential_destination

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence

    from ._site_profiles import EndpointSpec

__all__ = [
    "ModelEndpoint",
    "accepted_models",
    "accepted_namespaces",
    "build_endpoint",
    "select_endpoint",
]


@dataclass(frozen=True)
class ModelEndpoint:
    """
    One upstream that answers chat requests.

    Parameters
    ----------
    id : str
        Stable endpoint id, as site profiles name it.
    provider : str
        Resource adapter name, shown to readers as the provider.
    url : str
        The exact address requests are posted to.
    timeout_s : float
        Read timeout for this upstream.
    token : str
        Bearer credential, or an empty string for none. Never in ``repr``.
    static_models : tuple of str
        Accepted model ids. With a ``catalog`` too, those of them the provider
        lists now; all of them while its list is empty or unread.
    catalog : BackendModelCatalog or None
        Live model list. Alone, it is what the endpoint accepts.
    namespaces : tuple of str
        Model owners accepted as a whole (``owner/anything``).
    executor : str or None
        Name of the provider-native resource executor that may act for this
        endpoint, or None when files can only travel as text context.
    relays_contract : bool
        Whether the upstream is another proxy that takes the browser's own
        contract instead of a provider request.
    ready : bool
        False when a credential it needs is not configured.
    """

    id: str
    provider: str
    url: str
    timeout_s: float
    token: str = field(default="", repr=False)
    static_models: tuple[str, ...] = ()
    catalog: BackendModelCatalog | None = field(default=None, repr=False)
    namespaces: tuple[str, ...] = ()
    executor: str | None = None
    relays_contract: bool = False
    ready: bool = True

    def models(self) -> tuple[str, ...]:
        """
        Return the model ids accepted now, in the provider's order.

        Returns
        -------
        tuple of str
            ``static_models`` in their own order, without the ones a live
            list no longer has. With a live list alone, that list: empty
            until it has been read (fail closed).
        """
        if self.catalog is None:
            return self.static_models
        if not self.static_models:
            return self.catalog.models()
        listed = set(self.catalog.models())
        if not listed:
            # Not read yet, or an empty answer: no reason to drop a model.
            return self.static_models
        # "owner/name:provider" pins one provider of a listed model.
        return tuple(m for m in self.static_models if m.split(":", 1)[0] in listed)

    def accepts(self, model: str) -> bool:
        """
        Return whether this endpoint serves *model*.

        Parameters
        ----------
        model : str
            A model id, ``owner/name``.

        Returns
        -------
        bool
        """
        if model in self.models():
            return True
        owner, slash, name = model.partition("/")
        return bool(slash and name and owner in self.namespaces)

    def headers(self) -> dict[str, str]:
        """
        Return the request headers, with this endpoint's credential only.

        Returns
        -------
        dict of str to str
            No ``Authorization`` header when there is no credential: an empty
            bearer value is refused by some servers before it is read.
        """
        headers = {"Content-Type": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        return headers


def build_endpoint(
    spec: EndpointSpec,
    environ: Mapping[str, str],
    *,
    timeout_s: float,
    catalog_ttl_s: float,
) -> ModelEndpoint:
    """
    Turn a declared endpoint into one the proxy can use.

    Parameters
    ----------
    spec : EndpointSpec
        The validated registry entry.
    environ : mapping of str to str
        Where the credential variable is read.
    timeout_s : float
        Read timeout.
    catalog_ttl_s : float
        Seconds between refreshes of a live model list.

    Returns
    -------
    ModelEndpoint
        Not ready when ``spec.token_env`` names a variable that is unset.

    Raises
    ------
    RuntimeError
        If the credential would be sent to an unsafe address.
    """
    token = environ.get(spec.token_env, "").strip() if spec.token_env else ""
    ready = bool(token) or spec.token_env is None
    if token:
        _validate_credential_destination(
            spec.url, credential_kind=spec.token_env, allow_local_http=True
        )
    catalog = None
    if spec.catalog == "live" and ready:
        catalog = BackendModelCatalog(
            url=models_url(spec.url),
            token=token,
            ttl_s=catalog_ttl_s,
            restrict=spec.models or None,
        )
    return ModelEndpoint(
        id=spec.id,
        provider=spec.provider,
        url=spec.url,
        timeout_s=timeout_s,
        token=token,
        static_models=spec.models if ready and spec.catalog == "static" else (),
        catalog=catalog,
        ready=ready,
    )


def select_endpoint(
    endpoints: Sequence[ModelEndpoint],
    model: str,
    *,
    refused: Callable[[ModelEndpoint, str], bool] | None = None,
) -> ModelEndpoint | None:
    """
    Return the endpoint that answers for *model*: the first usable one.

    Parameters
    ----------
    endpoints : sequence of ModelEndpoint
        One site's endpoints, in order of preference.
    model : str
        The requested model id.
    refused : callable, optional
        ``refused(endpoint, model)`` is true when the provider turned this
        down a moment ago.

    Returns
    -------
    ModelEndpoint or None
        None when no endpoint of this site serves the model. One that is not
        ready, or refused recently, is returned only when there is no better
        one: the provider then gives its own, current answer.
    """
    accepting = [e for e in endpoints if e.accepts(model)]
    ready = [e for e in accepting if e.ready]
    usable = [e for e in ready if refused is None or not refused(e, model)]
    return next(iter(usable or ready or accepting), None)


def accepted_models(endpoints: Iterable[ModelEndpoint]) -> tuple[str, ...]:
    """
    Return every model id the endpoints accept, without repeats.

    Parameters
    ----------
    endpoints : iterable of ModelEndpoint
        One site's endpoints, in order of preference.

    Returns
    -------
    tuple of str
        In endpoint order, then in each provider's own order.
    """
    return tuple(dict.fromkeys(m for e in endpoints for m in e.models()))


def accepted_namespaces(endpoints: Iterable[ModelEndpoint]) -> tuple[str, ...]:
    """
    Return every model owner the endpoints accept as a whole.

    Parameters
    ----------
    endpoints : iterable of ModelEndpoint
        One site's endpoints, in order of preference.

    Returns
    -------
    tuple of str
    """
    return tuple(dict.fromkeys(n for e in endpoints for n in e.namespaces))
