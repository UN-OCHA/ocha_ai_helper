# Variables. Yes.
DOCKER=docker
# ?= so CI env / `make IMAGE_TAG=test` can override (plain = would ignore env).
IMAGE_NAME ?= ocha-ai-helper
IMAGE_TAG ?= local

# So `docker build | tee` fails the recipe when the build fails (default /bin/sh
# often lacks pipefail, which would make CI green on a broken image).
SHELL := /usr/bin/env bash
.SHELLFLAGS := -o pipefail -c

# The main build recipe. Model tarballs are downloaded inside the Dockerfile
# from pins in docker/model-assets.env (no local artifacts/ required).
build: clean
	$(DOCKER) build \
				--build-arg VCS_REF=`git rev-parse --short HEAD` \
				--build-arg VCS_URL=`git config --get remote.origin.url | sed 's#git@github.com:#https://github.com/#'` \
				--build-arg BUILD_DATE=`date -u +"%Y-%m-%dT%H:%M:%SZ"` \
				--build-arg GITHUB_ACTOR=`whoami` \
				--build-arg GITHUB_REPOSITORY=`git config --get remote.origin.url` \
				--build-arg GITHUB_SHA=`git rev-parse --short HEAD` \
		. --file docker/Dockerfile --tag public.ecr.aws/unocha/$(IMAGE_NAME):$(IMAGE_TAG) \
		2>&1 | tee buildlog.txt

# Optional: fetch release tarballs into artifacts/ (local inspection / offline).
assets:
	./scripts/ensure_model_assets.sh

clean:
	rm -rf ./buildlog.txt

.PHONY: build assets
