# Warstwa splotowa int8 w HLS (ESL, temat 3)

Druga warstwa splotowa modelu ONNX MNIST-12-int8 (8 → 16 kanałów, kernel 5×5, mapa 14×14, padding 2)
zaimplementowana w AMD Vitis HLS 2026.2 na Zynq-7020 (`xc7z020clg400-1`, zegar 10 ns).
Wyniki sprzętu są porównywane bit w bit z modelem całkowitoliczbowym w Pythonie.

## Struktura

```
plikipliki/   model ONNX i zbiór testowy MNIST
python/       model bitowy, generowanie wag i wektorów testowych
data/         wektory testowe tv_in_XX.txt / tv_out_XX.txt
hls/common/   typy, wagi, requantyzacja, wspólny testbench
hls/v0..v2/   warianty sprzętu
```

## Warianty

| | opis | takty na obraz | DSP | BRAM_18K |
|---|---|---:|---:|---:|
| V0 | pętle wprost, 1 MAC na takt | 627 212 | 5 | 2 |
| V1 | bufor linii i okno 5×5 | 32 782 | 19 | 25 |
| V2 | V1 + 8 kanałów wejściowych równolegle | 4 110 | 129 | 0 |

Wszystkie warianty przechodzą C-sim i co-sim bez błędów.

## Uruchomienie

```
py python/run_all.py
```

HLS, z katalogu `hls/v0`, `hls/v1` lub `hls/v2`:

```
vitis-run --mode hls --csim  --config hls_config.cfg --work_dir work
v++ -c    --mode hls         --config hls_config.cfg --work_dir work
vitis-run --mode hls --cosim --config hls_config.cfg --work_dir work
```

Workspace Vitis IDE ze wszystkimi wariantami: w katalogu `hls` uruchomić `vitis -s create_workspace.py`, potem `vitis -w vitis_ws`.

## Autorzy

Dariusz Mos, Artur Dębski

## Wsparcie AI

Projekt wykonano przy wsparciu narzędzia AI Claude Code (Anthropic), wykorzystanego przy pisaniu i weryfikacji kodu oraz dokumentacji.
