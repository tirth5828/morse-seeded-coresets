.PHONY: quick poster compression all test clean

quick:
	python -m morse_coresets.cli --suite quick --out outputs/quick

poster:
	python -m morse_coresets.cli --suite poster --out outputs/poster_suite

compression:
	python -m morse_coresets.cli --suite compression --out outputs/compression_sweep

all: poster compression

test:
	python -m pytest tests

clean:
	rm -rf outputs .pytest_cache .mplconfig
