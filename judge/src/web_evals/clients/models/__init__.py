"""Model clients: Valar (``valar_client``), LiteLLM (``litellm_client``) and Bedrock (``bedrock_client``), all
speaking Bedrock Converse shapes (``shapes``) and built on ``base.ModelClient``. ``refs`` picks a client for a model id,
``calls`` makes every call, and ``usage`` meters their tokens."""
