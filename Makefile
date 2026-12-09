.PHONY: install test eval eval-baseline eval-chunked build deploy

install:
	pip install -e ".[dev]"

test:
	pytest -q

eval:            ## agent on the 12 labelled meetings
	python evals/run_eval.py

eval-baseline:   ## agent vs the single-prompt baseline
	python evals/run_eval.py --baseline

eval-chunked:    ## force the map-merge path on the long meeting
	python evals/run_eval.py --max-chars 3000 --only quarterly

build:           ## package the Lambda (arm64, Python 3.13)
	rm -rf aws/build && mkdir -p aws/build
	pip install --target aws/build --platform manylinux2014_aarch64 --only-binary=:all: --python-version 3.13 "anthropic>=2.18" "pydantic>=2.7"
	cp -r src/meeting_agent aws/build/ && cp aws/lambda_function.py aws/build/

deploy: build
	cd aws && sam deploy --guided
