`timescale 1ns / 1ps
// ============================================================================
// conv_kxk_int8.sv - Blok "Conv" YOLO26 versi INT8 (Conv2d + BN-folded + SiLU)
//
// Arsitektur sama dengan rtl/conv_kxk.sv (Q16.16) supaya keduanya bisa
// dibandingkan langsung: line buffer KxK, MAC time-multiplexed
// PAR_OC x PAR_IC x KERNEL^2, (OUT/PAR_OC)*(IN/PAR_IC) siklus per piksel.
// Mode: K1S1, K3S1, K3S2 (padding = KERNEL/2).
//
// Aritmetika (kuantisasi simetris, zero point 0):
//   acc   = bias_i32[oc] + sum(x_i8 * w_i8)                      (32-bit)
//   pre   = clamp_i8( (acc * M[oc] + 2^(SH[oc]-1)) >>> SH[oc] )   (requant per saluran)
//   y     = ACT_LUT[pre + 128]                                    (SiLU + skala keluar, int8)
//   M: 16-bit tak bertanda, SH: 1..63. ACT_LUT berisi 256 nilai int8 per layer.
//   Dengan USE_SILU=0, isi ACT_LUT dengan identitas (y = pre).
//
// Pipeline (sama dengan conv_kxk.sv): 10 tahap dari langkah terakhir ke
// pixel_out; piksel berikutnya boleh mulai selama piksel sebelumnya masih di
// pipeline, berhenti hanya bila pixel_out belum diambil.
//
// Packing: pixel_in[c*8 +: 8] = saluran c, pixel_out[oc*8 +: 8] = saluran oc
// Bobot  : file berurutan ((oc*IN_CHANNELS + ic)*K*K) + (ky*K + kx)
//          (= weight.flatten()), disusun ulang saat elaborasi menjadi ROM
//          ber-word lebar: satu word = semua bobot satu langkah (g_oc, g_ic).
// File   : WEIGHT_FILE (int8), BIAS_FILE (int32), MULT_FILE (u16), SHIFT_FILE (u6),
//          ACT_LUT_FILE (256 x int8), PAD_FILE (1 x int8). Semua hex, satu nilai per baris.
// Zero point: masukan boleh asimetris, x_f = (x_q - zp) * s. Padding (tepi atas/kiri dan
//          kolom/baris fantom) diisi zp, sehingga koreksi -zp*sum(w) cukup dilipat ke bias.
//          Simetris = file berisi 00.
// ============================================================================
module conv_kxk_int8 #(
    parameter int IMAGE_WIDTH  = 160,
    parameter int IMAGE_HEIGHT = 160,
    parameter int IN_CHANNELS  = 16,
    parameter int OUT_CHANNELS = 16,
    parameter int KERNEL       = 3,
    parameter int STRIDE       = 1,
    parameter int PAR_IC       = 1,
    parameter int PAR_OC       = 1,
    parameter     WEIGHT_FILE  = "i8_w.hex",
    parameter     BIAS_FILE    = "i8_b.hex",
    parameter     MULT_FILE    = "i8_m.hex",
    parameter     SHIFT_FILE   = "i8_s.hex",
    parameter     ACT_LUT_FILE = "i8_lut.hex",
    parameter     PAD_FILE     = "i8_pad.hex"     // 1 x int8: nilai padding = zero point masukan
)(
    input  logic clk,
    input  logic rst_n,

    input  logic [(IN_CHANNELS*8)-1:0]  pixel_in,
    input  logic                        valid_in,
    output logic                        ready_in,

    output logic [(OUT_CHANNELS*8)-1:0] pixel_out,
    output logic                        valid_out,
    input  logic                        ready_out
);

    // ------------------------------------------------------------------
    // Konstanta
    // ------------------------------------------------------------------
    localparam int EXT   = (KERNEL == 3 && STRIDE == 1) ? 1 : 0;  // kolom/baris fantom
    localparam int GW    = IMAGE_WIDTH  + EXT;
    localparam int GH    = IMAGE_HEIGHT + EXT;
    localparam int XW    = (GW > 1) ? $clog2(GW) : 1;
    localparam int YW    = (GH > 1) ? $clog2(GH) : 1;
    localparam int KK    = KERNEL * KERNEL;
    localparam int N_ICG = IN_CHANNELS  / PAR_IC;
    localparam int N_OCG = OUT_CHANNELS / PAR_OC;
    localparam int ICGW  = (N_ICG > 1) ? $clog2(N_ICG) : 1;
    localparam int OCGW  = (N_OCG > 1) ? $clog2(N_OCG) : 1;
    localparam int NW    = OUT_CHANNELS * IN_CHANNELS * KK;
    localparam int NE    = PAR_OC * PAR_IC * KK;     // bobot per langkah
    localparam int WD    = N_OCG * N_ICG;            // kedalaman ROM bobot
    localparam int WAW   = (WD > 1) ? $clog2(WD) : 1;

    initial begin
        if (!((KERNEL == 1 && STRIDE == 1) || (KERNEL == 3 && (STRIDE == 1 || STRIDE == 2))))
            $fatal(1, "conv_kxk_int8: hanya mendukung K1S1, K3S1, K3S2");
        if (STRIDE == 2 && (IMAGE_WIDTH % 2 || IMAGE_HEIGHT % 2))
            $fatal(1, "conv_kxk_int8: stride 2 butuh lebar/tinggi genap");
        if (IN_CHANNELS % PAR_IC || OUT_CHANNELS % PAR_OC)
            $fatal(1, "conv_kxk_int8: PAR_IC/PAR_OC harus membagi habis IN/OUT_CHANNELS");
    end

    // ------------------------------------------------------------------
    // ROM
    // ------------------------------------------------------------------
    logic        [7:0]  w_flat  [0:NW-1];
    logic [(NE*8)-1:0]  w_rom   [0:WD-1];
    logic signed [31:0] biases  [0:OUT_CHANNELS-1];
    logic        [15:0] rq_mult [0:OUT_CHANNELS-1];
    logic        [5:0]  rq_sh   [0:OUT_CHANNELS-1];
    logic signed [7:0]  act_lut [0:255];
    logic        [7:0]  pad_mem [0:0];
    logic signed [7:0]  pad;
    assign pad = pad_mem[0];

    initial begin
        $readmemh(WEIGHT_FILE,  w_flat);
        $readmemh(BIAS_FILE,    biases);
        $readmemh(MULT_FILE,    rq_mult);
        $readmemh(SHIFT_FILE,   rq_sh);
        $readmemh(ACT_LUT_FILE, act_lut);
        $readmemh(PAD_FILE,     pad_mem);
        for (int a = 0; a < WD; a++) begin
            logic [(NE*8)-1:0] wd;
            wd = '0;
            for (int p = 0; p < PAR_OC; p++)
                for (int q = 0; q < PAR_IC; q++)
                    for (int k = 0; k < KK; k++)
                        wd[((p * PAR_IC + q) * KK + k) * 8 +: 8] =
                            w_flat[((((a / N_ICG) * PAR_OC + p) * IN_CHANNELS + (a % N_ICG) * PAR_IC + q) * KK) + k];
            w_rom[a] = wd;
        end
    end

    // ------------------------------------------------------------------
    // Handshake, grid, trigger (sama dengan conv_kxk.sv)
    // ------------------------------------------------------------------
    typedef enum logic {S_STREAM, S_COMPUTE} state_t;
    state_t state;

    logic [XW-1:0] gx;
    logic [YW-1:0] gy;
    logic phantom, step, trigger;

    assign phantom     = (EXT == 1) && ((gx == XW'(IMAGE_WIDTH)) || (gy == YW'(IMAGE_HEIGHT)));
    assign ready_in    = (state == S_STREAM) && !phantom;
    assign step        = (state == S_STREAM) && (phantom || valid_in);

    always_comb begin
        if (KERNEL == 1)      trigger = step;
        else if (STRIDE == 2) trigger = step && gx[0] && gy[0];
        else                  trigger = step && (gx != '0) && (gy != '0);
    end

    logic [(IN_CHANNELS*8)-1:0] pix_eff;
    assign pix_eff = phantom ? {IN_CHANNELS{pad}} : pixel_in;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            gx <= '0;
            gy <= '0;
        end else if (step) begin
            if (gx == XW'(GW - 1)) begin
                gx <= '0;
                gy <= (gy == YW'(GH - 1)) ? '0 : gy + 1'b1;
            end else begin
                gx <= gx + 1'b1;
            end
        end
    end

    // ------------------------------------------------------------------
    // Window KxK per saluran
    // ------------------------------------------------------------------
    logic signed [7:0] win [0:IN_CHANNELS-1][0:KERNEL-1][0:KERNEL-1];

    generate
        if (KERNEL == 3) begin : g_k3
            logic [(IN_CHANNELS*8)-1:0] line_buf_0 [0:GW-1];
            logic [(IN_CHANNELS*8)-1:0] line_buf_1 [0:GW-1];
            logic [(IN_CHANNELS*8)-1:0] lb0_rd, lb1_rd;
            assign lb0_rd = line_buf_0[gx];
            assign lb1_rd = line_buf_1[gx];

            always_ff @(posedge clk) begin
                if (step) begin
                    line_buf_0[gx] <= pix_eff;
                    line_buf_1[gx] <= lb0_rd;
                end
            end

            always_ff @(posedge clk) begin
                if (!rst_n) begin
                    for (int c = 0; c < IN_CHANNELS; c++)
                        for (int i = 0; i < 3; i++)
                            for (int j = 0; j < 3; j++)
                                win[c][i][j] <= '0;
                end else if (step) begin
                    for (int c = 0; c < IN_CHANNELS; c++) begin
                        win[c][0][2] <= win[c][0][1];
                        win[c][0][1] <= win[c][0][0];
                        win[c][0][0] <= lb1_rd[c*8 +: 8];
                        win[c][1][2] <= win[c][1][1];
                        win[c][1][1] <= win[c][1][0];
                        win[c][1][0] <= lb0_rd[c*8 +: 8];
                        win[c][2][2] <= win[c][2][1];
                        win[c][2][1] <= win[c][2][0];
                        win[c][2][0] <= pix_eff[c*8 +: 8];
                    end
                end
            end
        end else begin : g_k1
            always_ff @(posedge clk) begin
                if (!rst_n) begin
                    for (int c = 0; c < IN_CHANNELS; c++) win[c][0][0] <= '0;
                end else if (step) begin
                    for (int c = 0; c < IN_CHANNELS; c++) win[c][0][0] <= pix_eff[c*8 +: 8];
                end
            end
        end
    endgenerate

    // ------------------------------------------------------------------
    // Pipeline MAC + requant + LUT aktivasi (tag[k] menyertai data tahap k)
    //   1      baca ROM bobot (alamat waddr) + operand jendela
    //   2      register keluaran ROM
    //   3      hasil kali 8x8
    //   4      jumlah KK suku per saluran masuk
    //   5      jumlah PAR_IC suku
    //   6      akumulasi + bias (32 bit)
    //   7,8    acc * M (dua register untuk DSP)
    //   9      pembulatan, geser SH, saturasi int8
    //   10     LUT aktivasi, tulis ke obuf / pixel_out
    // ------------------------------------------------------------------
    localparam int NP = PAR_IC * KK;
    localparam int NT = 10;

    typedef struct packed {
        logic            v;
        logic [OCGW-1:0] ocg;
        logic            first;
        logic            last;
        logic            fin;
    } tag_t;

    tag_t tg [1:NT];

    logic [ICGW-1:0] g_ic;
    logic [OCGW-1:0] g_oc;
    logic [WAW-1:0]  waddr;
    logic            mask_top, mask_left;
    logic            issue, adv;

    logic        [(NE*8)-1:0] wv1, wv2;
    logic signed [7:0]  x1 [0:NP-1];
    logic signed [7:0]  x2 [0:NP-1];
    logic signed [15:0] m3 [0:PAR_OC-1][0:NP-1];
    logic signed [31:0] s4 [0:PAR_OC-1][0:PAR_IC-1];
    logic signed [31:0] s5 [0:PAR_OC-1];
    logic signed [31:0] acc [0:PAR_OC-1];
    logic signed [31:0] r6 [0:PAR_OC-1];
    logic signed [48:0] pr7 [0:PAR_OC-1], pr8 [0:PAR_OC-1];
    logic        [5:0]  sh7 [0:PAR_OC-1], sh8 [0:PAR_OC-1];
    logic signed [7:0]  pre9 [0:PAR_OC-1];
    logic signed [7:0]  y10 [0:PAR_OC-1];

    logic [(OUT_CHANNELS*8)-1:0] obuf;

    assign issue = (state == S_COMPUTE);
    assign adv   = !(tg[NT].v && tg[NT].fin && valid_out && !ready_out);

    // ---------------- tag ----------------
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            for (int k = 1; k <= NT; k++) tg[k] <= '0;
        end else if (adv) begin
            tg[1].v     <= issue;
            tg[1].ocg   <= g_oc;
            tg[1].first <= (g_ic == '0);
            tg[1].last  <= (g_ic == ICGW'(N_ICG - 1));
            tg[1].fin   <= (g_ic == ICGW'(N_ICG - 1)) && (g_oc == OCGW'(N_OCG - 1));
            for (int k = 2; k <= NT; k++) tg[k] <= tg[k-1];
            tg[6].v <= tg[5].v && tg[5].last;
        end
    end

    // ---------------- data (tanpa reset) ----------------
    always_ff @(posedge clk) begin
        if (adv) begin
            // 1
            wv1 <= w_rom[waddr];
            for (int q = 0; q < PAR_IC; q++) begin
                for (int ky = 0; ky < KERNEL; ky++) begin
                    for (int kx = 0; kx < KERNEL; kx++) begin
                        logic signed [7:0] xv;
                        xv = win[int'(g_ic) * PAR_IC + q][ky][KERNEL-1-kx];
                        if (KERNEL == 3 && ((mask_top && ky == 0) || (mask_left && kx == 0))) xv = pad;
                        x1[q * KK + ky * KERNEL + kx] <= xv;
                    end
                end
            end
            // 2
            wv2 <= wv1;
            for (int n = 0; n < NP; n++) x2[n] <= x1[n];

            for (int p = 0; p < PAR_OC; p++) begin
                // 3
                for (int n = 0; n < NP; n++)
                    m3[p][n] <= x2[n] * $signed(wv2[(p * NP + n) * 8 +: 8]);
                // 4
                for (int q = 0; q < PAR_IC; q++) begin
                    logic signed [31:0] a;
                    a = '0;
                    for (int k = 0; k < KK; k++) a = a + m3[p][q * KK + k];
                    s4[p][q] <= a;
                end
                // 5
                begin
                    logic signed [31:0] a;
                    a = '0;
                    for (int q = 0; q < PAR_IC; q++) a = a + s4[p][q];
                    s5[p] <= a;
                end
                // 6
                if (tg[5].v) begin
                    logic signed [31:0] a;
                    a = (tg[5].first ? biases[int'(tg[5].ocg) * PAR_OC + p] : acc[p]) + s5[p];
                    acc[p] <= a;
                    r6[p]  <= a;
                end
                // 7, 8
                pr7[p] <= $signed(r6[p]) * $signed({1'b0, rq_mult[int'(tg[6].ocg) * PAR_OC + p]});
                sh7[p] <= rq_sh[int'(tg[6].ocg) * PAR_OC + p];
                pr8[p] <= pr7[p];
                sh8[p] <= sh7[p];
                // 9
                begin
                    logic signed [48:0] r;
                    r = (pr8[p] + (49'sd1 <<< (sh8[p] - 1))) >>> sh8[p];
                    if (r > 49'sd127)       pre9[p] <= 8'sd127;
                    else if (r < -49'sd128) pre9[p] <= -8'sd128;
                    else                    pre9[p] <= r[7:0];
                end
                // 10
                y10[p] <= act_lut[8'(pre9[p]) ^ 8'h80];   // indeks = pre + 128
            end
        end
    end

    // ---------------- kendali & keluaran ----------------
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            state     <= S_STREAM;
            g_ic      <= '0;
            g_oc      <= '0;
            waddr     <= '0;
            mask_top  <= 1'b0;
            mask_left <= 1'b0;
            valid_out <= 1'b0;
            pixel_out <= '0;
            obuf      <= '0;
        end else begin
            if (valid_out && ready_out) valid_out <= 1'b0;

            if (adv && tg[NT].v) begin
                logic [(OUT_CHANNELS*8)-1:0] ob;
                ob = obuf;
                for (int p = 0; p < PAR_OC; p++)
                    ob[(int'(tg[NT].ocg) * PAR_OC + p) * 8 +: 8] = y10[p];
                obuf <= ob;
                if (tg[NT].fin) begin
                    pixel_out <= ob;
                    valid_out <= 1'b1;
                end
            end

            case (state)
                S_STREAM: begin
                    if (trigger) begin
                        state     <= S_COMPUTE;
                        g_ic      <= '0;
                        g_oc      <= '0;
                        waddr     <= '0;
                        mask_top  <= (gy == YW'(1));
                        mask_left <= (gx == XW'(1));
                    end
                end

                S_COMPUTE: begin
                    if (adv) begin
                        waddr <= waddr + 1'b1;
                        if (g_ic == ICGW'(N_ICG - 1)) begin
                            g_ic <= '0;
                            if (g_oc == OCGW'(N_OCG - 1)) begin
                                g_oc  <= '0;
                                state <= S_STREAM;
                            end else begin
                                g_oc <= g_oc + 1'b1;
                            end
                        end else begin
                            g_ic <= g_ic + 1'b1;
                        end
                    end
                end
            endcase
        end
    end

endmodule
