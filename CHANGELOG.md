# Changelog

## [0.0.12](https://github.com/AlexsJones/llmserve/compare/v0.0.11...v0.0.12) (2026-12-28)


### Bug Fixes

* don't label a Rapid-MLX server on port 8000 as vLLM ([#88](https://github.com/AlexsJones/llmserve/issues/88)) ([373997f](https://github.com/AlexsJones/llmserve/commit/373997ffb8238d29a8567997ded1ff9d191044ca))

## [0.0.11](https://github.com/AlexsJones/llmserve/compare/v0.0.10...v0.0.11) (2026-12-15)


### Bug Fixes

* bind to 127.0.0.1 by default and pass --host to MLX ([#74](https://github.com/AlexsJones/llmserve/issues/74)) ([6548188](https://github.com/AlexsJones/llmserve/commit/65481889411e6623702c86e5b1c542d488e61f51))
* look for MLX models in $HF_HOME/hub ([#61](https://github.com/AlexsJones/llmserve/issues/61)) ([0bc9f04](https://github.com/AlexsJones/llmserve/commit/0bc9f04fed0ac68eceb02d7749d97a979a2ad2a0))
* only offer backends that can launch the selected entry ([#73](https://github.com/AlexsJones/llmserve/issues/73)) ([9e0cd8f](https://github.com/AlexsJones/llmserve/commit/9e0cd8feab1c2f5084d406a1aeceadcdd2ebf698))
* refuse to load or overwrite a config file that does not parse ([#72](https://github.com/AlexsJones/llmserve/issues/72)) ([d17084f](https://github.com/AlexsJones/llmserve/commit/d17084fedd1ea333479368ba90d611ddf4131c54))

## [0.0.10](https://github.com/AlexsJones/llmserve/compare/v0.0.9...v0.0.10) (2026-07-10)


### Features

* faster startup, crash restart, readiness states, and robustness improvements ([74a5b21](https://github.com/AlexsJones/llmserve/commit/74a5b2126f7095859c0e6bc239b80649a0ac94b2))
* faster startup, crash restart, readiness states, and robustness improvements ([a6b2fe5](https://github.com/AlexsJones/llmserve/commit/a6b2fe5d981a01e52382f6daf6015fd48cdc05f4))

## [0.0.9](https://github.com/AlexsJones/llmserve/compare/v0.0.8...v0.0.9) (2026-07-10)


### Features

* server exit popup, editable serve config, old flash-attn compat ([5909016](https://github.com/AlexsJones/llmserve/commit/59090164a735219fc4ccf57cf98bcda63b9c7e18))
* server exit popup, editable serve config, old flash-attn compat ([ece5250](https://github.com/AlexsJones/llmserve/commit/ece52504b4d17439ff2320f001509fbb6baba8ca))

## [0.0.8](https://github.com/AlexsJones/llmserve/compare/v0.0.7...v0.0.8) (2026-04-20)


### Features

* implement release-please automation ([fdefdb8](https://github.com/AlexsJones/llmserve/commit/fdefdb8616124f2db9f4ec550f2cc900ec3ba1a4))
