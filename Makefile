.PHONY: all test
all:
	python src/download.py
	python src/build.py
	python src/analyse.py
	python src/figures.py
test:
	python -m pytest -q tests
