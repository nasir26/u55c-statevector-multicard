# Changelog

All notable changes to this repository. Versions follow [Semantic Versioning](https://semver.org/).

## [1.0.0] - 2026-11-09

First release, assembled from the revision of the four card paper (under review at The Journal of Supercomputing).

- complex128 pass engine and exchange kernel; host compiler (fusion, routing, wide gate placement, pass tiling,
  remap scheduling), NumPy golden model, XRT runtime for one, two and four cards.
- The submitted design as baseline (`baseline/`), and the earlier working tree (`history/qsim_multifpga/`).
- Hardware-free tests: compiler and model against Qiskit, wide multi controlled gates, mocked runtime, exchange
  arithmetic; C simulation of the engine with the Vitis HLS headers.
- Build configurations, bitstream hashes and reports; bitstreams as release assets.
- Raw measurements of every campaign, analysis scripts, generated tables and figures, manuscript sources.
- `make setup`, `make test`, `make reproduce`, `make csim`, `make paper`; CI on every push.
