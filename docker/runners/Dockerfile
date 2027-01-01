# GitHub Actions self-hosted runner image for OmniNode CI
# Ticket: OMN-3275 / Epic: OMN-3273
# Versioned image contract + prebuilt env + bound identity: OMN-12567
#
# NOT pre-baked: ruff, mypy — repos pin via pyproject.toml; workflows call `uv run ruff`.
# Pre-baking the *tools* causes tool drift. The repo dependency *environment*,
# by contrast, is pinned by uv.lock and baked as a prebuilt shared CI env so the
# happy path resolves zero `uv sync` (OMN-12564 canary, OMN-12567 image
# contract). Build args MUST match docker/runners/runner-image.lock.json — CI
# verifies the bound identity via scripts/ci/runner_image_identity.py.

ARG RUNNER_VERSION=2.338.2
ARG GH_VERSION=2.67.0
ARG KUBECTL_VERSION=1.32.1
ARG AWSCLI_VERSION=2.36.29
ARG TRIVY_VERSION=0.74.0
# uv pinned to the shared CI env (canary) version so the image binding is truthful.
ARG UV_VERSION=0.6.14
# Bound runner image identity (binding, not a human label). Pass via:
#   --build-arg OMNI_RUNNER_IMAGE_IDENTITY=$(jq -r .identity_digest docker/runners/runner-image.lock.json)
#   --build-arg OMNI_RUNNER_IMAGE_VERSION=$(jq -r .image_version docker/runners/runner-image.lock.json)
ARG OMNI_RUNNER_IMAGE_IDENTITY=unbound
ARG OMNI_RUNNER_IMAGE_VERSION=0
# Prebuilt shared CI env root baked into the image (matches ensure_ci_env.sh).
ARG OMNI_CI_ENV_ROOT=/home/runner/.cache/omni/ci-envs
# OMN-19998: CPython minor versions baked into the image as an Actions tool
# cache (see the tool-cache block below) and the directory it lives in. A pool
# opts in by pointing AGENT_TOOLSDIRECTORY at the directory in its compose
# file; tests/ci/test_runner_python_toolcache_omn19998.py keeps the versions
# equal to what the workflows ask for.
ARG OMNI_TOOLCACHE_PYTHON_VERSIONS="3.12 3.13"
ARG OMNI_TOOLCACHE_DIR=/opt/hostedtoolcache
# OMN-24139: the published omnibase-infra release that carries `onex ledger query`,
# the client the operator repository's freeze step reads the live work ledger with.
# Exact version, never a range: a roll must give every runner the same reader.
ARG ONEX_LEDGER_CLIENT_VERSION=0.38.82

# Pinned digest for reproducible builds — update via: docker pull ubuntu:22.04
FROM ubuntu:22.04@sha256:3ba65aa20f86a0fad9df2b2c259c613df006b2e6d0bfcc8a146afb8c525a9751 AS toolchain

ARG RUNNER_VERSION
ARG GH_VERSION
ARG KUBECTL_VERSION
ARG AWSCLI_VERSION
ARG TRIVY_VERSION
ARG UV_VERSION
ARG OMNI_RUNNER_IMAGE_IDENTITY
ARG OMNI_RUNNER_IMAGE_VERSION
ARG OMNI_CI_ENV_ROOT
ARG OMNI_TOOLCACHE_PYTHON_VERSIONS
ARG OMNI_TOOLCACHE_DIR
# OMN-17477 -- multi-arch. Docker predeclares TARGETARCH as a global build arg
# (`amd64` or `arm64`), but a build STAGE does not see a global ARG until it
# redeclares it: without this line every `${TARGETARCH}` below expands to the
# empty string and the download URLs 404 with no hint at the cause. Every
# external binary this image fetches resolves its architecture from here, so
# adding a tool with a literal `amd64` in its URL breaks the arm64 lab hosts --
# tests/ci/test_runner_image_multiarch.py refuses that literal.
ARG TARGETARCH

# Per-tool architecture name maps. Four upstreams, four different spellings for
# the same two CPUs, which is exactly why this is a table and not an inline
# conditional repeated six times.
#   Rust target triples (uv):        x86_64-unknown-linux-gnu / aarch64-...
#   Go release assets (gh, gosu):    amd64 / arm64   == TARGETARCH verbatim
#   Kubernetes release path:         amd64 / arm64   == TARGETARCH verbatim
#   AWS CLI v2 bundle:               x86_64 / aarch64
#   actions/runner release asset:    x64 / arm64
ARG UV_ARCH_amd64=x86_64-unknown-linux-gnu
ARG UV_ARCH_arm64=aarch64-unknown-linux-gnu
ARG AWS_ARCH_amd64=x86_64
ARG AWS_ARCH_arm64=aarch64
ARG TRIVY_ARCH_amd64=Linux-64bit
ARG TRIVY_ARCH_arm64=Linux-ARM64
ARG TRIVY_SHA256_amd64=2ae6fe3ee734b7fdf11335663e18c75ea12dccc76062f09f164a3b0f8be4371a
ARG TRIVY_SHA256_arm64=b94ce1976bbf3c15b514b605ee88be7c6d94a29be2302847ff01cb794d47aad5
ARG RUNNER_ARCH_amd64=x64
ARG RUNNER_ARCH_arm64=arm64

# Version labels — read by runner-status skill. These remain human-facing
# labels; the *authoritative* version is the bound identity below, which CI
# verifies against docker/runners/runner-image.lock.json.
LABEL org.omninode.runner.version="${RUNNER_VERSION}"
LABEL org.omninode.gh.version="${GH_VERSION}"
LABEL org.omninode.kubectl.version="${KUBECTL_VERSION}"
LABEL org.omninode.awscli.version="${AWSCLI_VERSION}"
LABEL org.omninode.uv.version="${UV_VERSION}"
# Bound identity (binding, not a label-by-convention): the digest folds base
# image + manifest + python + uv + shared-env + image version (OMN-12567).
LABEL org.omninode.runner.image.identity="${OMNI_RUNNER_IMAGE_IDENTITY}"
LABEL org.omninode.runner.image.version="${OMNI_RUNNER_IMAGE_VERSION}"

ENV DEBIAN_FRONTEND=noninteractive
ENV RUNNER_HOME=/home/runner/actions-runner
# Persist the bound identity into the runtime env so every job can emit it as
# startup evidence (scripts/ci/runner_image_identity.py --mode emit reads the
# committed lock; these vars let workloads cross-check the running image).
ENV OMNI_RUNNER_IMAGE_IDENTITY=${OMNI_RUNNER_IMAGE_IDENTITY}
ENV OMNI_RUNNER_IMAGE_VERSION=${OMNI_RUNNER_IMAGE_VERSION}
ENV OMNI_CI_ENV_ROOT=${OMNI_CI_ENV_ROOT}

# Install system dependencies
# libatomic1 (OMN-13946): the GitHub Actions bundled node runtime (used by
# node-based actions, e.g. pyright) dlopens libatomic.so.1 at load time.
# Ubuntu 22.04 does not pull it in transitively; without it every node-based
# action fails with "node: libatomic.so.1: cannot open shared object file".
# rsync (OMN-15103): the omnibase-deploy runner (omninode-deploy-runner,
# see docker-compose.runners.yml) invokes onex-runtime-deploy's
# BUILD_SOURCE=workspace path, whose sync_files() stages the deploy target
# via ~10 `rsync -a --delete` calls. The shared omnibase-ci fleet's jobs
# (build/test) never exercise that path, so the gap went unnoticed until
# the first live release-train-lab deploy run reached it and died at
# "Validate Prerequisites" with 'rsync is required but not found in PATH'.
# sudo (OMN-15134): the workspace-reset hook (runner-job-started.sh) runs as
# the unprivileged `runner` user (matching every job step's execution
# identity) and normally suffices for `rm -rf` on its own workspace tree. It
# needs a narrowly scoped escalation ONLY as a fail-loud-then-clean fallback
# for root-owned debris left by an out-of-band root-privileged mutation of
# this container (e.g. a manual `docker exec` without `-u runner` -- this
# image's own ENTRYPOINT legitimately starts as root for the docker-socket
# GID fix / OMNI_HOME chown, so the container's default exec identity IS
# root, and any ad hoc bare `docker exec` inherits it). See the sudoers rule
# below: NOPASSWD, one command, one argument pattern, confined under this
# runner's own `_work` tree -- never a general root shell.
# tzdata (OMN-19998): the ubuntu:22.04 base ships no IANA zoneinfo database, so
# python's zoneinfo.ZoneInfo("America/New_York") raises ZoneInfoNotFoundError on
# every runner built without it (a merge group for a private repository failed
# on exactly that on two runners). A job has no passwordless package manager
# here, so the database has to be in the image.
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    git \
    jq \
    tar \
    unzip \
    rsync \
    sudo \
    tzdata \
    libatomic1 \
    libicu-dev \
    libkrb5-3 \
    zlib1g \
    libssl3 \
    lsb-release \
    gnupg \
    apt-transport-https \
    software-properties-common \
    && rm -rf /var/lib/apt/lists/*

# Playwright chromium system libraries (OMN-19206): a private repository's
# Playwright smoke tests run on this fleet, and without these every one dies at
# browserType.launch with "libnspr4.so: cannot open shared object file". A job
# cannot install them itself: `playwright install --with-deps` needs apt as
# root, and the sudoers rule below grants one confined `rm -rf` and nothing
# else. The list is the library half of `playwright install-deps --dry-run
# chromium` on 22.04; the fonts and xvfb half is the next block (OMN-19659).
# runner-image-build-smoke resolves every soname inside the
# built image, and tests/ci/test_runner_image_playwright_chromium_libs_omn19206.py
# pins the package list.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libasound2 \
    libatk-bridge2.0-0 \
    libatk1.0-0 \
    libatspi2.0-0 \
    libcairo2 \
    libcups2 \
    libdbus-1-3 \
    libdrm2 \
    libgbm1 \
    libglib2.0-0 \
    libnspr4 \
    libnss3 \
    libpango-1.0-0 \
    libwayland-client0 \
    libx11-6 \
    libxcb1 \
    libxcomposite1 \
    libxdamage1 \
    libxext6 \
    libxfixes3 \
    libxkbcommon0 \
    libxrandr2 \
    && rm -rf /var/lib/apt/lists/*

# Playwright's fonts and virtual display (OMN-19659): the other half of the same
# `install-deps chromium` command, `nativeDeps['ubuntu22.04-x64'].tools` in
# playwright-core 1.63.0 (the version omniweb dev pins). The block above left
# these out on the theory that libpango/libcairo pull a default font in. They
# pull DejaVu and nothing else: emoji, CJK and Thai render as tofu, and omniweb
# stages fonts-liberation per job by hand because Chromium aborted on SIGTRAP
# shaping a web font with no usable font set (OMN-18165). xvfb gives a headed
# launch a display without a job installing one. The package list is pinned in
# tests/ci/test_runner_image_playwright_chromium_libs_omn19206.py, and
# docker/runners/playwright-smoke.sh launches Chromium inside the built
# image and requires every font family by name.
RUN apt-get update && apt-get install -y --no-install-recommends \
    fonts-freefont-ttf \
    fonts-ipafont-gothic \
    fonts-liberation \
    fonts-noto-color-emoji \
    fonts-tlwg-loma-otf \
    fonts-unifont \
    fonts-wqy-zenhei \
    libfontconfig1 \
    libfreetype6 \
    xfonts-cyrillic \
    xfonts-scalable \
    xvfb \
    && rm -rf /var/lib/apt/lists/*

# OMN-15134: scoped NOPASSWD sudo rule -- `runner` may run exactly
# `rm -rf -- <path under RUNNER_HOME>/_work/...>` as root, nothing else. This
# is the fallback path runner-job-started.sh uses ONLY after a plain `rm -rf`
# fails with root-owned debris in the way; it never grants a shell, another
# binary, or an unbounded path. `visudo -c` validates the file at build time
# so a syntax error fails the image build, not a live job.
# OMN-28167: the post-job trim also removes under the baked tool cache (OMNI_TOOLCACHE_DIR, /opt/hostedtoolcache), so
# the second entry allows `rm -rf -- <one path under it>`: a second path argument and a path holding `..` are refused.
RUN printf '%s\n' \
        'runner ALL=(root) NOPASSWD: /bin/rm -rf -- /home/runner/actions-runner/_work/*' \
        'runner ALL=(root) NOPASSWD: /bin/rm -rf -- /opt/hostedtoolcache/*, !/bin/rm -rf -- /opt/hostedtoolcache/* *, !/bin/rm -rf -- /opt/hostedtoolcache/*..*' \
        > /etc/sudoers.d/runner-workspace-reset \
    && chmod 0440 /etc/sudoers.d/runner-workspace-reset \
    && visudo -c

# Bounded external binary downloads. The runner image build-smoke runs in CI,
# so one-shot curl calls make the image contract depend on transient CDN/TLS
# behavior. Force HTTP/1.1 and retry connection/protocol resets with a cap.
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
COPY omni-curl /usr/local/bin/omni-curl
RUN chmod +x /usr/local/bin/omni-curl

# PostgreSQL 16 server tools (OMN-27697): the receipt gate's pg_tools step
# needs initdb, pg_ctl and psql, and a fleet job cannot install them (no sudo;
# the rootless PGDG download in that step fails here). It sits after the
# COPY of omni-curl because it calls it. postgresql-16 brings the
# server tools; pg_dump and pg_restore 16 come from postgresql-client-16. The
# PGDG archive key is fetched through omni-curl's bounded retries and verified
# against a pinned sha256 (the value receipt-gate.yml pins). No server may start
# at build time: create_main_cluster=false is written before the install and
# dpkg keeps it. tests/ci/test_runner_image_postgresql16_tools_omn27697.py pins
# this layer and runner-image-build-smoke runs every tool inside the built image.
RUN install -m 0755 -d /etc/apt/keyrings /etc/postgresql-common \
    && omni-curl -o /etc/apt/keyrings/pgdg.asc https://apt.postgresql.org/pub/repos/apt/ACCC4CF8.asc \
    && echo "0144068502a1eddd2a0280ede10ef607d1ec592ce819940991203941564e8e76  /etc/apt/keyrings/pgdg.asc" | sha256sum -c - \
    && chmod a+r /etc/apt/keyrings/pgdg.asc \
    && echo "deb [signed-by=/etc/apt/keyrings/pgdg.asc] https://apt.postgresql.org/pub/repos/apt $(. /etc/os-release && echo $VERSION_CODENAME)-pgdg main" \
        > /etc/apt/sources.list.d/pgdg.list \
    && echo "create_main_cluster = false" > /etc/postgresql-common/createcluster.conf \
    && apt-get update \
    && apt-get install -y --no-install-recommends -o Dpkg::Options::=--force-confold postgresql-16 postgresql-client-16 \
    && rm -rf /var/lib/apt/lists/*

# Install uv
RUN tmp_dir="$(mktemp -d)" \
    && uv_triple_var="UV_ARCH_${TARGETARCH}" && uv_triple="${!uv_triple_var}" \
    && [ -n "${uv_triple}" ] || { echo "unsupported TARGETARCH=${TARGETARCH}" >&2; exit 1; } \
    && omni-curl -o "${tmp_dir}/uv.tar.gz" \
        "https://github.com/astral-sh/uv/releases/download/${UV_VERSION}/uv-${uv_triple}.tar.gz" \
    && tar -xzf "${tmp_dir}/uv.tar.gz" -C /usr/local/bin --strip-components=1 "uv-${uv_triple}/uv" \
    && rm -rf "${tmp_dir}" \
    && chmod +x /usr/local/bin/uv

# Install Python 3.12 as a uv-managed CPython (python-build-standalone, from
# GitHub releases like the uv binary above) (OMN-17427). It replaces the
# deadsnakes Launchpad PPA, which answered 503 to every runner-image-build-smoke
# and runner-image-multiarch-smoke from 19:46Z to 20:27Z on 2026-10-21. That
# reds every PR that re-binds the image, the virtualenv CVE fix among them.
# GitHub is already a hard dependency of this build; Launchpad no longer is.
# The interpreter lives under /opt/uv-python (root-owned, world-readable), and
# /usr/local/bin/python3.12 is what `uv sync` in the bake below discovers.
#
# OMN-23342: the deadsnakes package this replaced also put libpython3.12.so.1.0
# on the system loader path, and the Actions tool-cache CPython 3.12
# (actions/python-versions, _work/_tool/Python/3.12.x/x64) relied on that: its
# python3.12 links a shared libpython and has no RPATH. With the package gone,
# ldd of the tool-cache python3.12 read "libpython3.12.so.1.0 => not found" on
# hp053-ci-runner-1 to -5 (2026-11-09) and any step that ran it, or a venv
# built from it, without setup-python's LD_LIBRARY_PATH died with "error while
# loading shared libraries". The uv-managed build ships the same shared library
# in its lib directory, so that directory is registered with the loader here.
RUN export UV_PYTHON_INSTALL_DIR=/opt/uv-python \
    && uv python install 3.12 \
    && py="$(uv python find --managed-python 3.12)" \
    && py_bin="$(dirname "${py}")" \
    && { "${py}" -m pip --version >/dev/null 2>&1 || "${py}" -m ensurepip; } \
    && ln -sf "${py}" /usr/local/bin/python3.12 \
    && ln -sf /usr/local/bin/python3.12 /usr/local/bin/python3 \
    && ln -sf /usr/local/bin/python3.12 /usr/local/bin/python \
    && ln -sf "${py_bin}/pip3.12" /usr/local/bin/pip3.12 \
    && echo "$(dirname "${py_bin}")/lib" > /etc/ld.so.conf.d/onex-uv-python-libpython.conf \
    && ldconfig \
    && ln -sf /usr/local/bin/pip3.12 /usr/local/bin/pip3 \
    && ln -sf /usr/local/bin/pip3.12 /usr/local/bin/pip \
    && python3.12 -c 'import sys, ssl, sqlite3, venv; assert sys.version_info[:2] == (3, 12), sys.version' \
    && pip3 --version

# Install Docker CLI + Compose v2 + Buildx plugins (no daemon — socket mounted at runtime)
# OMN-14966: docker-compose-plugin provides `docker compose` v2 (installed at
# /usr/libexec/docker/cli-plugins/docker-compose). Without it, `docker compose`
# resolves to nothing inside this runner and every compose-based recreate path
# dies with `docker: unknown command: docker compose` (exit 125) -- the exact
# failure that broke both the deploy targeted-recreate AND the rollback
# targeted-recreate in refresh_stability_lane.sh / refresh_dev_lane.sh from
# inside the omninode-deploy-runner (deploy run 29977968728).
# OMN-15141: docker-buildx-plugin provides the BuildKit backend `docker compose
# build` / `docker build` route through. Without it, `docker compose build`
# falls back to the legacy builder, which cannot execute BuildKit-only syntax
# like `RUN --mount=type=cache,...` (used by docker/Dockerfile.runtime) and
# dies with "the --mount option requires BuildKit" -- the failure that broke
# the release-train stability deploy hop at iteration N+4 (deploy run
# 30178195370). Both plugins ship from the same Docker apt repo configured
# just above, so this is a package add only.
RUN install -m 0755 -d /etc/apt/keyrings \
    && omni-curl https://download.docker.com/linux/ubuntu/gpg \
        | gpg --dearmor -o /etc/apt/keyrings/docker.gpg \
    && chmod a+r /etc/apt/keyrings/docker.gpg \
    && echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.gpg] \
        https://download.docker.com/linux/ubuntu $(. /etc/os-release && echo $VERSION_CODENAME) stable" \
        > /etc/apt/sources.list.d/docker.list \
    && apt-get update \
    && apt-get install -y --no-install-recommends docker-ce-cli docker-compose-plugin docker-buildx-plugin \
    && rm -rf /var/lib/apt/lists/*

# Install gh CLI
RUN tmp_dir="$(mktemp -d)" \
    && omni-curl -o "${tmp_dir}/gh.tar.gz" \
        "https://github.com/cli/cli/releases/download/v${GH_VERSION}/gh_${GH_VERSION}_linux_${TARGETARCH}.tar.gz" \
    && tar -xzf "${tmp_dir}/gh.tar.gz" -C /usr/local/bin --strip-components=2 "gh_${GH_VERSION}_linux_${TARGETARCH}/bin/gh" \
    && rm -rf "${tmp_dir}" \
    && chmod +x /usr/local/bin/gh

# Install kubectl
RUN omni-curl -o /usr/local/bin/kubectl \
    "https://dl.k8s.io/release/v${KUBECTL_VERSION}/bin/linux/${TARGETARCH}/kubectl" \
    && chmod +x /usr/local/bin/kubectl

# Install AWS CLI v2
# OMN-16444: ECR-publishing workflows that land on this fleet (e.g. omniclaude
# build-and-push-migrate-image.yml) run `aws sts get-caller-identity` after
# configure-aws-credentials. Some hosts had the CLI out-of-band and some did
# not, so job outcomes depended on runner placement — the image must carry it
# so the fleet is uniform. `aws --version` at the end fails the build (not a
# live job) if the installed binary does not execute.
RUN tmp_dir="$(mktemp -d)" \
    && aws_arch_var="AWS_ARCH_${TARGETARCH}" && aws_arch="${!aws_arch_var}" \
    && [ -n "${aws_arch}" ] || { echo "unsupported TARGETARCH=${TARGETARCH}" >&2; exit 1; } \
    && omni-curl -o "${tmp_dir}/awscliv2.zip" \
        "https://awscli.amazonaws.com/awscli-exe-linux-${aws_arch}-${AWSCLI_VERSION}.zip" \
    && unzip -q "${tmp_dir}/awscliv2.zip" -d "${tmp_dir}" \
    && "${tmp_dir}/aws/install" --bin-dir /usr/local/bin \
    && rm -rf "${tmp_dir}" \
    && aws --version

# Install Trivy (OMN-18476)
#
# WHY IN THE IMAGE, when install-yq, install-kustomize and
# install-session-manager-plugin are all composite actions instead. Those four
# siblings chose a job-time download because baking a tool in costs a fleet
# recreate, measured at about three hours, for a download that takes a second.
# That trade does not apply here. The only consumer is
# omninode_infra deploy-onex-prod.yml::promote-to-prod, which runs on
# `omnibase-prod-deploy` -- a class whose containers do not exist yet, so they
# are built from this image rather than recreated onto it. Existing
# `omninode-runner-N` containers keep the image they booted with and are
# untouched until they are recreated for some other reason.
#
# WHY IT MATTERS AT ALL. That job installed Trivy with `sudo apt-get`, `wget`,
# `sudo gpg` and `sudo tee`. This image ships no wget and grants the runner
# user a sudoers entry covering exactly one `rm -rf`, so that single step was
# the only thing in the job's forty-seven that the fleet refused
# (OMN-18452 measured it: one test red out of 191). Installing here deletes the
# step instead of rewriting it.
#
# The checksum is verified per architecture from the release's own
# checksums.txt, not taken from `latest/`, and `trivy --version` fails the
# BUILD rather than a production deploy if the binary does not execute.
RUN tmp_dir="$(mktemp -d)" \
    && trivy_arch_var="TRIVY_ARCH_${TARGETARCH}" && trivy_arch="${!trivy_arch_var}" \
    && trivy_sha_var="TRIVY_SHA256_${TARGETARCH}" && trivy_sha="${!trivy_sha_var}" \
    && [ -n "${trivy_arch}" ] && [ -n "${trivy_sha}" ] \
        || { echo "unsupported TARGETARCH=${TARGETARCH}" >&2; exit 1; } \
    && omni-curl -o "${tmp_dir}/trivy.tar.gz" \
        "https://github.com/aquasecurity/trivy/releases/download/v${TRIVY_VERSION}/trivy_${TRIVY_VERSION}_${trivy_arch}.tar.gz" \
    && echo "${trivy_sha}  ${tmp_dir}/trivy.tar.gz" | sha256sum -c - \
    && tar -xzf "${tmp_dir}/trivy.tar.gz" -C "${tmp_dir}" trivy \
    && install -m 0755 "${tmp_dir}/trivy" /usr/local/bin/trivy \
    && rm -rf "${tmp_dir}" \
    && trivy --version

# Create non-root runner user and add to docker group for socket access
RUN groupadd --gid 1001 runner \
    && useradd --uid 1001 --gid runner --shell /bin/bash --create-home runner \
    && groupadd --force docker \
    && usermod -aG docker runner

# OMN-19998 -- Actions tool cache preloaded with CPython. setup-python looks
# for <tool cache>/Python/<x.y.z>/<arch> beside an `<arch>.complete` marker
# and downloads CPython from GitHub when it finds none, which is what times
# out on a runner that cannot reach GitHub quickly. This builds that layout
# from the uv-managed builds (the same ones installed above), once, at image
# build time, so a new runner starts with it on disk.
#
# WHY NOT UNDER _work/_tool, the default tool cache. Every pool's compose file
# bind-mounts or tmpfs-mounts _work, and a mount hides whatever the image holds
# at that path. The directory here is plain image content no mount covers. A
# pool opts in with AGENT_TOOLSDIRECTORY=<this directory> plus a NAMED volume at
# the same path: Docker fills an empty named volume from the image on its first
# start, so the cache is preloaded and survives a recreate. The image's own
# EXTERNALLY-MANAGED marker is removed from the copy: Actions tool-cache
# Pythons do not carry it and a job may `pip install` into them.
# `|| exit 1` per version: this shell has no -e, so a failed step inside the
# loop would otherwise leave a silently incomplete cache.
RUN export UV_PYTHON_INSTALL_DIR=/opt/uv-python \
    && tc_arch_var="RUNNER_ARCH_${TARGETARCH}" && tc_arch="${!tc_arch_var}" \
    && [ -n "${tc_arch}" ] || { echo "unsupported TARGETARCH=${TARGETARCH}" >&2; exit 1; } \
    && for v in ${OMNI_TOOLCACHE_PYTHON_VERSIONS}; do \
         { uv python install "${v}" \
           && py="$(uv python find --managed-python "${v}")" \
           && { "${py}" -m pip --version >/dev/null 2>&1 || "${py}" -m ensurepip; } \
           && full="$("${py}" -c 'import platform; print(platform.python_version())')" \
           && dest="${OMNI_TOOLCACHE_DIR}/Python/${full}" \
           && mkdir -p "${dest}" \
           && cp -a "$(dirname "$(dirname "${py}")")" "${dest}/${tc_arch}" \
           && find "${dest}/${tc_arch}" -path '*/lib/python*/EXTERNALLY-MANAGED' -type f -delete \
           && touch "${dest}/${tc_arch}.complete" \
           && "${dest}/${tc_arch}/bin/python3" -c 'import sys; print(sys.version)'; \
         } || exit 1; \
       done \
    && chown -R runner:runner "${OMNI_TOOLCACHE_DIR}"

# Download and SHA256-verify the GitHub Actions runner binary.
#
# OMN-17477: one digest per architecture, and BOTH are still verified. The
# tempting shortcut when going multi-arch is to drop the checksum on the second
# leg because a second digest is a second thing to bump on a version change --
# that would delete the supply-chain verification this pin exists for, on
# exactly the hosts that have no other proof. tests/ci/
# test_runner_image_multiarch.py fails if either digest goes missing.
# SHA256 for actions-runner-linux-x64-2.338.2.tar.gz
ENV RUNNER_SHA256_AMD64=baebf204307bac6193480852732f0aba2ae97b6c5597c244f4d5558390147c40
# SHA256 for actions-runner-linux-arm64-2.338.2.tar.gz
ENV RUNNER_SHA256_ARM64=670adb2f268fe21dcbb58b3db0e0aa9d5b3bddfe2c651481336e561ff86de945

RUN mkdir -p "${RUNNER_HOME}" \
    && cd "${RUNNER_HOME}" \
    && runner_arch_var="RUNNER_ARCH_${TARGETARCH}" && runner_arch="${!runner_arch_var}" \
    && runner_sha_var="RUNNER_SHA256_$(echo "${TARGETARCH}" | tr '[:lower:]' '[:upper:]')" \
    && runner_sha="${!runner_sha_var}" \
    && [ -n "${runner_arch}" ] && [ -n "${runner_sha}" ] \
        || { echo "unsupported TARGETARCH=${TARGETARCH}" >&2; exit 1; } \
    && omni-curl -o runner.tar.gz \
        "https://github.com/actions/runner/releases/download/v${RUNNER_VERSION}/actions-runner-linux-${runner_arch}-${RUNNER_VERSION}.tar.gz" \
    && echo "${runner_sha}  runner.tar.gz" | sha256sum --check --strict \
    && tar xzf runner.tar.gz \
    && rm runner.tar.gz \
    && ./bin/installdependencies.sh \
    && chown -R runner:runner "${RUNNER_HOME}"

# Credential cache directory (for entrypoint.sh re-registration cache)
RUN mkdir -p /home/runner/.runner-creds && chown runner:runner /home/runner/.runner-creds

# Install gosu for privilege de-escalation in entrypoint.
# The entrypoint starts as root to fix Docker socket GID, then drops to runner.
RUN omni-curl -o /usr/local/bin/gosu "https://github.com/tianon/gosu/releases/download/1.17/gosu-${TARGETARCH}" \
    && chmod +x /usr/local/bin/gosu \
    && gosu nobody true

# --- end of the architecture-sensitive toolchain ---------------------------
#
# OMN-17477. Everything ABOVE this line fetches a per-architecture binary or an
# architecture-specific apt package; everything BELOW is the repo's own Python
# dependency bake, which is arch-neutral in what it can break. The split exists
# so CI can prove BOTH architectures affordably: the multi-arch job cross-builds
# `--target toolchain` for linux/amd64 and linux/arm64 under QEMU, while the
# native-arch job keeps building the whole image including the bake.
#
# The boundary is a claim about coverage, so state its limit rather than imply
# none: a cross-build of this stage proves every download URL, apt source and
# checksum resolves on both CPUs. It does NOT prove the dependency bake, the
# baked identity, or node24 execution on arm64 -- those are proven natively, on
# the host being provisioned, by the same build-smoke assertions.
#
# `FROM toolchain AS runner` continues the same layer chain, so the image an
# un-targeted `docker build` produces is byte-identical to the pre-split one.
FROM toolchain AS runner

# A new stage inherits ENV but NOT ARG, and it resets SHELL. Both are
# redeclared here so the layers below behave exactly as they did before the
# OMN-17477 stage split: without `ARG UV_VERSION` the bake below would pass an
# EMPTY uv version to ensure_ci_env.sh, and without SHELL it would run under
# `/bin/sh` with no pipefail.
ARG UV_VERSION
ARG ONEX_LEDGER_CLIENT_VERSION
SHELL ["/bin/bash", "-o", "pipefail", "-c"]

# --- The onex ledger query client (OMN-24139) -------------------------------
# The operator repository's freeze step runs `onex ledger query --stdin --bus-lane
# dev` to read the live work ledger and died with FileNotFoundError because this
# image held no `onex`. The client is the published omnibase-infra package at an
# exact version, in its own virtual environment so nothing a job installs can
# change it. /opt/onex-ledger-client/shim/onex is a shim (onex-ledger-reader.sh): for
# `onex ledger query` it loads the read-only login mounted at
# /home/runner/.lab-credentials/ci-ledger-read.env and refuses with exit 2 when
# that file is absent; every other command passes through untouched. The build
# fails here, not in a live job, if the installed client does not run. Core 0.47.85
# declares no `onex` launcher, so a two-line launcher runs core's CLI module.
RUN uv venv --python /usr/local/bin/python3.12 /opt/onex-ledger-client \
    && uv pip install --no-cache --python /opt/onex-ledger-client/bin/python \
        "omnibase-infra==${ONEX_LEDGER_CLIENT_VERSION}" \
    && printf '%s\n' '#!/bin/sh' \
        'exec /opt/onex-ledger-client/bin/python -m omnibase_core.cli.cli_commands "$@"' \
        > /opt/onex-ledger-client/bin/onex \
    && chmod 0755 /opt/onex-ledger-client/bin/onex \
    && /opt/onex-ledger-client/bin/onex --version
# The shim is a heredoc, not a file beside this one: a new code file outside a canonical
# location is refused by the canonical-file-shape ratchet (OMN-20304), and the test
# tests/ci/test_runner_image_onex_ledger_reader_omn24139.py runs this exact text.
COPY --chmod=0755 <<'ONEX_LEDGER_SHIM' /opt/onex-ledger-client/shim/onex
#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
#
# onex -- the runner image's `onex` on the PATH (OMN-24139).
#
# WHY. The operator repository's freeze step reads the live work ledger with
# `onex ledger query --stdin --bus-lane dev` and died with FileNotFoundError on
# the build runners, which carried no `onex`. The client is the published
# omnibase-infra package, installed at a pinned version into
# /opt/onex-ledger-client (see the Dockerfile). This shim is installed as
# /opt/onex-ledger-client/shim/onex in front of it (OMN-24562: off the default PATH).
#
# WHAT IT DOES. For `onex ledger query ...` and nothing else it loads the
# read-only ledger login mounted at /home/runner/.lab-credentials/ci-ledger-read.env
# and exports KAFKA_SASL_USERNAME and KAFKA_SASL_PASSWORD for that one exec, which
# is where the client's own resolver (cli/delegate_lane_credentials.py) looks on a
# CI runner. Every other invocation (`onex --version`, `onex ledger read ...`)
# passes straight through with the caller's environment untouched.
#
# WHAT IT NEVER DOES.
#   * run the credential file: it is parsed line by line as data, so a hostile or
#     malformed file cannot execute anything;
#   * print a value: no echo of a value, no xtrace, and the values travel in the
#     exec's environment, never on its command line;
#   * fall back: a missing, unreadable or half-filled file is a refusal with
#     exit 2, before the client runs. A read that cannot authenticate must fail
#     the step, never look like an empty ledger.
#
# The lane declaration (config/lab/ci_bus_lanes.yaml) is the repository's own. The
# client reads it under OMNIBASE_PATH (the workspace root) and ONEX_WORKSPACE_CONFIG_ROOT (the
# config root); both default to the job's checkout.
set -euo pipefail
set +o xtrace

real="${ONEX_LEDGER_CLIENT_BIN:-/opt/onex-ledger-client/bin/onex}"
credential_file="${ONEX_LEDGER_READ_CREDENTIAL_FILE:-/home/runner/.lab-credentials/ci-ledger-read.env}"

refuse() {
    echo "onex: refusing 'ledger query': $1" >&2
    exit 2
}

if [[ "${1-}" == "ledger" && "${2-}" == "query" ]]; then
    [[ -f "${credential_file}" && -r "${credential_file}" ]] \
        || refuse "the read-only ledger credential file ${credential_file} is absent or unreadable"

    username=""
    password=""
    while IFS= read -r line || [[ -n "${line}" ]]; do
        line="${line%$'\r'}"
        case "${line}" in
            KAFKA_SASL_USERNAME=*) username="${line#*=}" ;;
            KAFKA_SASL_PASSWORD=*) password="${line#*=}" ;;
            *) ;;
        esac
    done < "${credential_file}"

    # One pair of matching quotes around a value is the only decoration removed.
    for name in username password; do
        value="${!name}"
        if [[ ${#value} -ge 2 && ( "${value:0:1}" == '"' || "${value:0:1}" == "'" ) \
              && "${value: -1}" == "${value:0:1}" ]]; then
            printf -v "${name}" '%s' "${value:1:${#value}-2}"
        fi
    done

    [[ -n "${username}" && -n "${password}" ]] \
        || refuse "${credential_file} does not hold both KAFKA_SASL_USERNAME and KAFKA_SASL_PASSWORD"

    export OMNIBASE_PATH="${OMNIBASE_PATH:-${GITHUB_WORKSPACE:-${PWD}}}"
    export ONEX_WORKSPACE_CONFIG_ROOT="${ONEX_WORKSPACE_CONFIG_ROOT:-${GITHUB_WORKSPACE:-${PWD}}}"
    export KAFKA_SASL_USERNAME="${username}"
    export KAFKA_SASL_PASSWORD="${password}"
fi

exec "${real}" "$@"
ONEX_LEDGER_SHIM
# OMN-24562: the shim FILE lives off every default PATH directory, and the image sets no
# PATH to its directory. Only /usr/local/bin/onex is a symlink to it, which is what every
# pool but omnibase-verify keeps (the freeze step on omnibase-ci calls `onex` by bare name).
RUN ln -s /opt/onex-ledger-client/shim/onex /usr/local/bin/onex \
    && /opt/onex-ledger-client/shim/onex --version
# C13, C14 and C29 run on the omnibase-verify pool and fail a job whose PATH finds `onex`
# after the run. Every pool runs this one image and every entrypoint, including a mounted
# one, starts as root and hands over with `gosu`, so gosu is the one place that sees each
# container start: a runner whose RUNNER_LABELS carries omnibase-verify drops the link
# before the runner process starts, every other pool leaves it. The wrapper is a heredoc,
# not a file beside this one, for the same canonical-file-shape reason as the shim.
RUN mkdir -p /usr/local/libexec \
    && mv /usr/local/bin/gosu /usr/local/libexec/gosu-real
COPY --chmod=0755 <<'GOSU_POOL_WRAPPER' /usr/local/bin/gosu
#!/bin/bash
# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
#
# gosu -- OMN-24562: the verify pool runs with no onex on its PATH.
set -eu
case ",${RUNNER_LABELS:-}," in
    *,omnibase-verify,*) rm -f "${ONEX_PATH_LINK:-/usr/local/bin/onex}" ;;
esac
exec "${GOSU_REAL:-/usr/local/libexec/gosu-real}" "$@"
GOSU_POOL_WRAPPER
RUN gosu nobody true

# --- Bound identity contract + prebuilt shared CI env (OMN-12567) ----------
# The bound identity lock is the authority for "runner image vN". It is copied
# into the image at a stable path so runner-side tooling and CI startup
# evidence can read it without a checkout.
COPY runner-image.lock.json /etc/omni/runner-image.lock.json
RUN chmod 0444 /etc/omni/runner-image.lock.json
#
# Prebuilt env build context (root-relative): the dependency manifest + the
# canary env scripts are copied so the image can bake the repo-specific .venv
# as part of the image contract. The shared env is materialised by the same
# ensure_ci_env.sh the canary uses (OMN-12564), so a baked env and a runtime
# env are byte-identical at a given lock digest. Built under the runner user so
# the env directory ownership matches the runtime user.
COPY prebuilt-env-context/pyproject.toml /opt/omni/prebuilt/pyproject.toml
COPY prebuilt-env-context/uv.lock /opt/omni/prebuilt/uv.lock
COPY prebuilt-env-context/.github/actions/setup-python-uv/action.yml /opt/omni/prebuilt/.github/actions/setup-python-uv/action.yml
COPY prebuilt-env-context/ci/ /opt/omni/prebuilt/scripts/ci/
# OMN-12584: chown the *whole* runner cache dir, not only the ci-envs subtree.
# `mkdir -p "${OMNI_CI_ENV_ROOT}/omnibase_infra"` runs as root and creates the
# parent /home/runner/.cache owned by root:root. The bake step below runs the
# shared-env build as USER runner, and uv writes its cache to its default
# ~/.cache/uv = /home/runner/.cache/uv. If only the ci-envs subtree is
# runner-owned, that uv-cache mkdir fails with EACCES and the prebuilt-env bake
# (the core of the OMN-12567 image contract) never completes. Widening the chown
# to /home/runner/.cache fixes the bake. This is identity-neutral: the Dockerfile
# is not part of the runner_image_identity binding, so runner-image.lock.json's
# identity_digest is unchanged.
RUN mkdir -p "${OMNI_CI_ENV_ROOT}/omnibase_infra" /home/runner/.cache \
    && chown -R runner:runner /opt/omni/prebuilt /home/runner/.cache
USER runner
RUN cd /opt/omni/prebuilt \
    && OMNI_CI_ENV_ROOT="${OMNI_CI_ENV_ROOT}" \
       OMNI_CI_REPO=omnibase_infra \
       PYTHON_VERSION="3.12" \
       UV_VERSION="${UV_VERSION}" \
       GITHUB_ENV=/dev/null \
       bash scripts/ci/ensure_ci_env.sh \
    && echo "prebuilt shared CI env baked under ${OMNI_CI_ENV_ROOT}/omnibase_infra"
USER root

COPY entrypoint.sh /usr/local/bin/entrypoint.sh
COPY runner-job-started.sh /usr/local/bin/runner-job-started.sh
COPY healthcheck.sh /usr/local/bin/healthcheck.sh
# OMN-19960: sourced by entrypoint.sh to export the cgroup CPU count to jobs.
COPY cgroup-cpu-env.sh /usr/local/bin/cgroup-cpu-env.sh
RUN chmod +x /usr/local/bin/entrypoint.sh /usr/local/bin/runner-job-started.sh /usr/local/bin/healthcheck.sh

# Run as root — entrypoint fixes Docker socket GID then drops to runner via gosu
WORKDIR ${RUNNER_HOME}

ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
