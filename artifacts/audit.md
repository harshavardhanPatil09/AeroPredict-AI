# FD001 data audit

All three files match the recorded mirror hashes.
Development and test rows passed schema, finite value, ID and cycle checks.
100 test labels passed structural checks. No test examples were exported.

Training lifetimes range from 128 to 362 cycles.
Constant training channels: S1, S5, S10, S16, S18, S19
The proposal's 14 candidates vary on training data. Predictive value remains untested.

## Saved arrays
- train  (14407, 30, 14)
- validation  (3160, 30, 14)
- calibration  (3064, 30, 14)

## Training sensor checks
| Sensor | Missing | Standard deviation | Selected |
|---|---:|---:|---|
| S1 | 0 | 0 | False |
| S2 | 0 | 0.499282 | True |
| S3 | 0 | 6.13462 | True |
| S4 | 0 | 8.93141 | True |
| S5 | 0 | 1.77636e-15 | False |
| S6 | 0 | 0.00133872 | False |
| S7 | 0 | 0.875506 | True |
| S8 | 0 | 0.0702355 | True |
| S9 | 0 | 22.7134 | True |
| S10 | 0 | 4.44089e-16 | False |
| S11 | 0 | 0.264573 | True |
| S12 | 0 | 0.727968 | True |
| S13 | 0 | 0.0709137 | True |
| S14 | 0 | 19.5712 | True |
| S15 | 0 | 0.0374329 | True |
| S16 | 0 | 1.04083e-17 | False |
| S17 | 0 | 1.54138 | True |
| S18 | 0 | 0 | False |
| S19 | 0 | 0 | False |
| S20 | 0 | 0.179744 | True |
| S21 | 0 | 0.10786 | True |