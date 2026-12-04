# Variables. Yes.
DOCKER=docker
IMAGE_NAME=ocha-ai-helper
IMAGE_TAG=local

# So `docker build | tee` fails the recipe when the build fails (default /bin/sh
# often lacks pipefail, which would make CI green on a broken image).
SHELL := /usr/bin/env bash
.SHELLFLAGS := -o pipefail -c

# Model asset pins (URLs used by ensure_model_assets.sh; SHAs passed into the image).
-include docker/model-assets.env
-include local/.env
DEDUP_MODEL_SHA256 ?=
CONTENT_FORMAT_ENCODER_SHA256 ?=

# The main build recipe.
build: clean
	./scripts/ensure_model_assets.sh
	$(DOCKER) build \
				--build-arg VCS_REF=`git rev-parse --short HEAD` \
				--build-arg VCS_URL=`git config --get remote.origin.url | sed 's#git@github.com:#https://github.com/#'` \
				--build-arg BUILD_DATE=`date -u +"%Y-%m-%dT%H:%M:%SZ"` \
				--build-arg GITHUB_ACTOR=`whoami` \
				--build-arg GITHUB_REPOSITORY=`git config --get remote.origin.url` \
				--build-arg GITHUB_SHA=`git rev-parse --short HEAD` \
				--build-arg DEDUP_MODEL_SHA256=$(DEDUP_MODEL_SHA256) \
				--build-arg CONTENT_FORMAT_ENCODER_SHA256=$(CONTENT_FORMAT_ENCODER_SHA256) \
		. --file docker/Dockerfile --tag public.ecr.aws/unocha/$(IMAGE_NAME):$(IMAGE_TAG) \
		2>&1 | tee buildlog.txt

clean:
	rm -rf ./buildlog.txt

# Always build, never claim cache.
.PHONY: build
