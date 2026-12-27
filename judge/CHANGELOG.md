# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

- A finding that rests on a blocked page is also withheld when its evidence field holds no link (`n/a`) or its links have escaped slashes (`https:\/\/`), and so is a summary naming such a link; scores can change by it, so the release number is now 1.0.1.
- A fatal provider error ends an answer's scoring at once instead of after its slower dimensions.
- A model reply with a raw control character inside a string is read instead of failing the answer.
- Initial version.
