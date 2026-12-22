"""The judge's clients, one subpackage per kind of outside call:

- ``models``: the model clients (``valar:`` Valar, ``bedrock:`` Bedrock, anything else LiteLLM), ``models.refs``,
  which picks one for a model id, and ``models.calls``, which retries, sizes and meters every call;
- ``evidence``: the evidence providers' web tools (search through WebRouter, page reads direct).

``common`` holds what both kinds share: the transient HTTP statuses, backoff, hosts and per-thread sessions.
"""
