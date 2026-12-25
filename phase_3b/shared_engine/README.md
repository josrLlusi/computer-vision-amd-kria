# Shared INT8 convolution contract

[Controller and buffers](../../rtl/shared/shared_conv.sv) · [MAC](../../rtl/shared/int8_mac8.sv) · [Vector packer](../../tb/shared/vectors.py) · [Testbench](../../tb/shared/tb_shared.sv)

## Datapath

The Head's [lane multipliers and reduction](../../rtl/conv_engine.v#L224) and [packed bias, multiplier and shift](../../rtl/conv_engine.v#L292) informed the new datapath. Its fixed RAM timing, zero padding and separate box path remain in the Head. Jose's [asymmetric padding](../../rtl/int8/conv_kxk_int8.sv#L26) and [bias, rounding and LUT sequence](../../rtl/int8/conv_kxk_int8.sv#L308) define the arithmetic. The new engine has one runtime descriptor and one MAC tree. It loads coefficients through a memory port. Neither legacy module is instantiated or edited.

- A command describes batch one, H and W from 1 to 256, input and output channels from 1 to 512. The row limit is `W * ceil(Cin/8) <= 896` words. K is 1 or 3 and S is 1 or 2, selected by `cfg_k3` and `cfg_stride2`. Input centers start at (0,0). Output dimensions are ceil(H/S) and ceil(W/S), including odd dimensions. Depthwise requires Cin = Cout and one filter per channel. Other grouped convolutions are outside this interface.
- INT8 data and weights use two's complement. Initialize INT32 with the exported folded bias. Add the signed dot products without subtracting zero again. Off-image samples use the input zero code. A dense cycle reduces eight channels. Depthwise uses one selected product per tap and serializes output lanes to share exactly the same tree and requantizer. The 19-bit reduction covers eight products of −128 × −128.
- The 49-bit signed product uses unsigned M extended with a leading zero. Round by adding 2^(shift−1) and using an arithmetic right shift. Exact halves round toward positive infinity. Clamp to [−128,127] before indexing the layer LUT at pre + 128. Both SiLU and linear layers use their exported tables. A linear table can rescale. Output scale and zero point are encoded by the table and exported parameters.
- Each output group covers eight channels. One input stripe feeds every group before advancing up to four output rows. For each group, load parameters and weights, traverse raster positions, and write one packed word per position. The final stripe and group can be partial. The controller reloads the group weights for each stripe. This bounds memory at the expense of traffic. There is no full-frame requirement or model ROM.

## Interface

Commands are sampled on a rising edge with cfg_valid and cfg_ready. All config pins may change immediately afterward. Completion holds done_valid and error until done_ready. The engine accepts the next command on the following cycle. It does not queue commands. Reset is synchronous active low. Reset also has to flush the endpoint's in-flight response. Completed writes are not rolled back. Treat a partially written output as invalid after errors or reset.

Each of the five base addresses is a 32-bit byte address aligned to eight bytes. The host supplies disjoint output storage, valid sizes and no address wrap. Each request transfers one full 64-bit beat, with low byte first. The producer holds valid, address, direction and write data until ready. One response follows each accepted transaction, including a write acknowledgement. Hold rsp_valid, data and error until rsp_ready. The earliest response handshake is one cycle after the request. The next request waits for that response. A future bridge can coalesce sequential fetches. This port has no AXI protocol or burst logic.

| Region | Layout from low to high address |
|---|---|
| Input / output | H, W, channel word. Channel 8g+i occupies byte i of word g. Outputs are addressed in HWC even though groups complete out of raster order. Tail output bytes are zero. |
| Dense filters | Output group, output lane, ky, kx, input word, input lane. Zero-fill missing input and output weights. |
| Depthwise filters | Output group, ky, kx, channel lane. Zero-fill missing weights. |
| Parameters | One 64-bit word per output channel, padded to eight. Bits 31:0 signed bias, 47:32 unsigned M, 53:48 shift 1–40. Supply a legal shift even for padded lanes. |
| Activation | 256 signed bytes in order from pre −128 to +127, eight per word. |

Status 0 indicates success. Status 1 rejects invalid shape, row length, depthwise grouping or alignment. Status 2 indicates a memory error. Status 3 rejects an invalid shift. Status 4 indicates signed accumulator overflow at a dot-product boundary. The memory endpoint must provide forward progress. No internal watchdog is imposed.

## Storage and transactions

| Local array | 64-bit words | Bytes |
|---|---:|---:|
| Input stripe | 8,192 | 65,536 |
| Eight dense filters or depthwise group | 4,608 | 36,864 |
| Channel parameters | 8 | 64 |
| Activation table | 32 | 256 |
| Total allocated | 12,840 | 102,720 |

The stripe holds up to nine rows including both halos, at most 8,064 live words. The largest supported dense block occupies 8 × 9 × 64 words. Only one additional packed output register is required, plus datapath and control registers. A planning estimate for the two large memories is 16 + 9 RAMB36 blocks assuming 512 × 72 simple dual-port packing. This excludes the small arrays and any mapping overhead. The [previous K26 resource table](../../PHASE_3B_ARCHITECTURE_AUDIT.md#L480) lists 144 available BRAM tiles. The estimate is for a standalone engine. Co-residency with other hardware has not been measured.

For Ci = ceil(Cin/8), G = ceil(Cout/8), T = ceil(Hout/4), N = Hout × Wout, and A = K² × (depthwise ? 1 : Ci), the testbench expects the following counts.

- Read 32 LUT words once, then T × G × 8 parameter words and T × G × K² × (depthwise ? 1 : 8Ci) weight words.
- For stripe starting at output row r, read input rows from max(0, rS − floor(K/2)) up to min(H, (r+3)S + 1 + floor(K/2)) exclusive. Multiply by W × Ci for words. This includes intervening rows for stride two.
- Write N × G words. Each write has one response. Output words for consecutive pixels within a group are G words apart.
- Cycles from command acceptance to first done_valid are 1 + T(1 + 3G) + 2(reads + writes) + N × Cout × (10 + A) plus stalled request and response cycles. The 10 cycles are one initialization, four pipeline drain and five requantization/packing cycles. Completion backpressure is excluded. [runs.csv](runs.csv) holds measured counts. [vectors.json](vectors.json) lists geometry, golden paths, ideal cycles and predicted reads by region.

## Reproduce

Use the existing Python environment, with assertions enabled. Run from the repository root. The simulator uses a temporary work directory for vectors and the library. Saved logs and metrics are written only to this phase.

```bash
export PATH="$HOME/altera_lite/25.1std/questa_fse/bin:$PATH"
export SALT_LICENSE_SERVER="$HOME/.altera.quartus/questa_lic.dat"
bash tb/shared/run.sh
# Optional independent local synthesis smoke test
PATH="$HOME/altera_lite/25.1std/quartus/bin:$PATH" bash tb/shared/map_local.sh
```

The packer loads frozen parameters with Phase 3B.4D and checks a separate NumPy int64 window calculation against saved output tensors and available accumulator and preactivation taps. L0 has a saved output and independently calculated taps. Synthetic fixtures use seed 35. The testbench checks every packed word, including unused lanes, request stability, address ranges, transaction counts, status and cycles. L17 reuses the address written by L16 without loading an input file. All accepted application commands run on one instance with no intervening reset after the fault tests.

The [K26 script](synth_ooc.tcl) reads the [10 ns XDC](clock.xdc) before synthesis, checks the resulting clock and writes utilization, hierarchy, clocks, timing and a checkpoint under vivado_ooc. With Vivado installed the command is `vivado -mode batch -source phase_3b/shared_engine/synth_ooc.tcl`. It performs out-of-context synthesis only. Post-synthesis timing is preliminary.
