# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

- `Judge.evidence_sha256`: a digest of what decides a version's evidence, to tell whether two versions judge the same.
- A version file whose `version` key doesn't say its own name is refused with that reason (`MisnamedJudgeVersion`).
- A fatal provider error ends an answer's scoring at once instead of after its slower dimensions.
- A model reply with a raw control character inside a string is read instead of failing the answer.
- Initial version.
