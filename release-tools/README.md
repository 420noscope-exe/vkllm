# License tooling

vkllm is AGPL-3.0-or-later. Every Rust crate it links must be under a license
that can be combined into an AGPL-3.0 work, and binary releases must carry the
crates' license notices. Two tools do this from `Cargo.lock`; run them from the
repository root.

Install once:

    cargo install --locked cargo-deny
    cargo install --locked cargo-about --features cli

Check the dependency licenses (after adding or updating a dependency):

    cargo deny --config release-tools/deny.toml check licenses

It prints `licenses ok`, or names the crate whose license is not in the allow
list of `deny.toml` (GPL-2.0-only, non-commercial or proprietary licenses, for
example). Don't add a license to the list without checking that it is
AGPL-compatible.

Write the license list that goes with each binary release:

    cargo about generate -c release-tools/about.toml --workspace --locked --fail \
        -o THIRD-PARTY-LICENSES.md release-tools/about.hbs

`THIRD-PARTY-LICENSES.md` lists each crate built into `vkllm` and `vkllm-ui`
for Linux and Windows (build- and test-only dependencies left out) under the
license text it is used under; for a crate with a choice of licenses, the
first one in `about.toml`'s `accepted` list. It is generated, so it is not
kept in the repository; ship it next to the binaries together with `LICENSE`
and `THIRD_PARTY_NOTICES.md`.

Files:

* `deny.toml`: cargo-deny's allowed licenses and target platforms.
* `about.toml`: cargo-about's accepted licenses, in order of preference, and
  target platforms.
* `about.hbs`: the Markdown template for `THIRD-PARTY-LICENSES.md` (leaves out
  vkllm's own crates).

`THIRD_PARTY_NOTICES.md` in the repository root is kept by hand: it credits
code, test data and fonts that come from other projects rather than through
Cargo. Add an entry there whenever code is ported or copied from another
project.
