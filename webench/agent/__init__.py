"""The agent that validates a router release: one model, one ``web`` tool backed by WebRouter, a budget per question.

Everything here imports the standard library only at module level, and nothing else from webench: the loop runs in a
worker process inside each agent config's own environment, where webench isn't installed.
"""
