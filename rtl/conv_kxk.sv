`timescale 1ns / 1ps
// ============================================================================
// conv_kxk.sv - Blok "Conv" YOLO26 GENERIK (Conv2d + BN-folded bias + SiLU)
//
// Mode yang didukung (padding = KERNEL/2, sama dengan Ultralytics autopad):
//   KERNEL=1, STRIDE=1 : Conv 1x1   (cv1 / cv2 di C3k2, SPPF)
//   KERNEL=3, STRIDE=1 : Conv 3x3   (Bottleneck di C3k2)
//   KERNEL=3, STRIDE=2 : Conv 3x3/2 (blok biru backbone; identik dengan conv3x3_s2.sv)
//
// Aritmetika Q16.16, akumulator 64-bit, hasil acc[47:16], SiLU via LUT (lihat
// conv3x3_s2.sv). MAC time-multiplexed: PAR_OC x PAR_IC x KERNEL^2 pengali,
// (OUT/PAR_OC)*(IN/PAR_IC) siklus per piksel keluaran.
//
// MAC dan SiLU dipipeline (13 tahap dari langkah terakhir ke pixel_out)
// supaya jalur terpanjang muat di 100 MHz. Piksel berikutnya boleh mulai
// dihitung selama piksel sebelumnya masih di pipeline; pipeline berhenti
// (stall) hanya bila hasil baru selesai sementara pixel_out belum diambil.
// Aritmetika 48 bit cukup karena keluaran = acc[47:16] (bit di atas 47 tidak
// memengaruhi bit 47:0), jadi hasil identik dengan versi tanpa pipeline.
//
// Padding kanan/bawah untuk 3x3 stride 1 (streaming, tanpa frame buffer):
//   modul berjalan pada grid (W+1) x (H+1). Kolom x=W dan baris y=H adalah
//   piksel "fantom" bernilai 0 yang disisipkan sendiri oleh modul (tidak
//   mengambil data dari hulu, ready_in = 0 pada posisi tersebut).
//
// Packing: pixel_in[c*32 +: 32] = saluran c, pixel_out[oc*32 +: 32] = saluran oc
// Bobot  : file WEIGHT_FILE berurutan ((oc*IN_CHANNELS + ic)*K*K) + (ky*K + kx)
//          (= weight.flatten()). Saat elaborasi disusun ulang menjadi ROM
//          ber-word lebar: satu word = semua bobot satu langkah (g_oc, g_ic),
//          jadi cukup SATU pembacaan per siklus (bisa dipetakan ke BRAM/URAM).
// Sigmoid: file 2049 nilai; karena sigmoid(-x) = 1 - sigmoid(x) (dicek bit-exact
//          untuk tabel Q16.16), hanya paruh bawah yang disimpan: 1024 word
//          {L[j+1], L[j]} 16 bit, satu pembacaan memberi pasangan interpolasi.
// ============================================================================
module conv_kxk #(
    parameter int IMAGE_WIDTH  = 160,
    parameter int IMAGE_HEIGHT = 160,
    parameter int IN_CHANNELS  = 16,
    parameter int OUT_CHANNELS = 16,
    parameter int KERNEL       = 3,
    parameter int STRIDE       = 1,
    parameter int PAR_IC       = 1,
    parameter int PAR_OC       = 1,
    parameter bit USE_SILU     = 1'b1,
    parameter     WEIGHT_FILE  = "w.hex",
    parameter     BIAS_FILE    = "b.hex",
    parameter     SIGMOID_FILE = "sigmoid_lut.hex"
)(
    input  logic clk,
    input  logic rst_n,

    input  logic [(IN_CHANNELS*32)-1:0]  pixel_in,
    input  logic                         valid_in,
    output logic                         ready_in,

    output logic [(OUT_CHANNELS*32)-1:0] pixel_out,
    output logic                         valid_out,
    input  logic                         ready_out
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
            $fatal(1, "conv_kxk: hanya mendukung K1S1, K3S1, K3S2");
        if (STRIDE == 2 && (IMAGE_WIDTH % 2 || IMAGE_HEIGHT % 2))
            $fatal(1, "conv_kxk: stride 2 butuh lebar/tinggi genap");
        if (IN_CHANNELS % PAR_IC || OUT_CHANNELS % PAR_OC)
            $fatal(1, "conv_kxk: PAR_IC/PAR_OC harus membagi habis IN/OUT_CHANNELS");
    end

    // ------------------------------------------------------------------
    // ROM
    // ------------------------------------------------------------------
    logic        [31:0]   w_flat   [0:NW-1];
    logic        [31:0]   sig_flat [0:2048];
    logic [(NE*32)-1:0]   w_rom    [0:WD-1];
    logic        [31:0]   sig_rom  [0:1023];
    logic signed [31:0]   biases   [0:OUT_CHANNELS-1];

    initial begin
        $readmemh(WEIGHT_FILE,  w_flat);
        $readmemh(BIAS_FILE,    biases);
        $readmemh(SIGMOID_FILE, sig_flat);
        for (int a = 0; a < WD; a++) begin
            logic [(NE*32)-1:0] wd;
            wd = '0;
            for (int p = 0; p < PAR_OC; p++)
                for (int q = 0; q < PAR_IC; q++)
                    for (int k = 0; k < KK; k++)
                        wd[((p * PAR_IC + q) * KK + k) * 32 +: 32] =
                            w_flat[((((a / N_ICG) * PAR_OC + p) * IN_CHANNELS + (a % N_ICG) * PAR_IC + q) * KK) + k];
            w_rom[a] = wd;
        end
        for (int j = 0; j < 1024; j++)
            sig_rom[j] = {sig_flat[j + 1][15:0], sig_flat[j][15:0]};
    end

    // ------------------------------------------------------------------
    // Handshake, grid, trigger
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
        if (KERNEL == 1)      trigger = step;                              // tiap piksel
        else if (STRIDE == 2) trigger = step && gx[0] && gy[0];            // (ganjil, ganjil)
        else                  trigger = step && (gx != '0) && (gy != '0);  // grid diperluas
    end

    // Piksel efektif yang masuk window (0 untuk fantom)
    logic [(IN_CHANNELS*32)-1:0] pix_eff;
    assign pix_eff = phantom ? '0 : pixel_in;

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
    // Window KxK per saluran: win[ic][baris][kolom], baris 0 = teratas,
    // kolom 0 = piksel terbaru (kanan). Untuk K=1: win[ic][0][0] = piksel.
    // ------------------------------------------------------------------
    logic signed [31:0] win [0:IN_CHANNELS-1][0:KERNEL-1][0:KERNEL-1];

    generate
        if (KERNEL == 3) begin : g_k3
            logic [(IN_CHANNELS*32)-1:0] line_buf_0 [0:GW-1];   // baris y-1
            logic [(IN_CHANNELS*32)-1:0] line_buf_1 [0:GW-1];   // baris y-2
            logic [(IN_CHANNELS*32)-1:0] lb0_rd, lb1_rd;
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
                        win[c][0][0] <= lb1_rd[c*32 +: 32];
                        win[c][1][2] <= win[c][1][1];
                        win[c][1][1] <= win[c][1][0];
                        win[c][1][0] <= lb0_rd[c*32 +: 32];
                        win[c][2][2] <= win[c][2][1];
                        win[c][2][1] <= win[c][2][0];
                        win[c][2][0] <= pix_eff[c*32 +: 32];
                    end
                end
            end
        end else begin : g_k1
            always_ff @(posedge clk) begin
                if (!rst_n) begin
                    for (int c = 0; c < IN_CHANNELS; c++) win[c][0][0] <= '0;
                end else if (step) begin
                    for (int c = 0; c < IN_CHANNELS; c++) win[c][0][0] <= pix_eff[c*32 +: 32];
                end
            end
        end
    endgenerate

    // ------------------------------------------------------------------
    // Aritmetika
    // ------------------------------------------------------------------
    function automatic logic signed [63:0] mul_q16(input logic signed [31:0] a,
                                                   input logic signed [31:0] b);
        logic signed [63:0] a64, b64;
        a64 = a;
        b64 = b;
        return a64 * b64;
    endfunction


    // ------------------------------------------------------------------
    // Pipeline MAC + SiLU (tag[k] menyertai data tahap k)
    //   issue  S_COMPUTE, satu langkah (g_oc, g_ic) per siklus
    //   1      baca ROM bobot (alamat waddr) + operand jendela
    //   2      register keluaran ROM
    //   3,4    hasil kali 32x32 (48 bit bawah), dua register untuk DSP
    //   5      jumlah KK suku per saluran masuk
    //   6      jumlah PAR_IC suku
    //   7      akumulasi + bias, r = acc[47:16] pada g_ic terakhir
    //   8      baca ROM sigmoid (alamat dari r)
    //   9      register keluaran ROM sigmoid
    //   10     pasangan (lo, hi), cermin untuk paruh atas
    //   11     sig = lo + ((hi-lo)*frac >> 10)
    //   12,13  x * sig (48 bit bawah), dua register untuk DSP
    //   akhir  pilih x / 0 / (x*sig)[47:16], tulis ke obuf / pixel_out
    // Semua tahap maju bersama (adv); berhenti bila hasil akhir piksel siap
    // tetapi pixel_out masih menunggu diambil.
    // ------------------------------------------------------------------
    localparam int NP = PAR_IC * KK;
    localparam int NT = 13;

    typedef struct packed {
        logic            v;      // langkah sah
        logic [OCGW-1:0] ocg;    // grup saluran keluaran
        logic            first;  // g_ic == 0
        logic            last;   // g_ic terakhir
        logic            fin;    // langkah terakhir piksel ini
    } tag_t;

    tag_t tg [1:NT];

    logic [ICGW-1:0] g_ic;
    logic [OCGW-1:0] g_oc;
    logic [WAW-1:0]  waddr;
    logic            mask_top, mask_left;
    logic            issue, adv;

    logic        [(NE*32)-1:0] wv1, wv2;
    logic signed [31:0] x1 [0:NP-1];
    logic signed [31:0] x2 [0:NP-1];
    logic signed [47:0] m3 [0:PAR_OC-1][0:NP-1];
    logic signed [47:0] m4 [0:PAR_OC-1][0:NP-1];
    logic signed [47:0] s5 [0:PAR_OC-1][0:PAR_IC-1];
    logic signed [47:0] s6 [0:PAR_OC-1];
    logic signed [47:0] acc [0:PAR_OC-1];
    logic signed [31:0] r7 [0:PAR_OC-1];

    logic signed [31:0] x8 [0:PAR_OC-1], x9 [0:PAR_OC-1], x10 [0:PAR_OC-1];
    logic signed [31:0] x11 [0:PAR_OC-1], x12 [0:PAR_OC-1], x13 [0:PAR_OC-1];
    logic        [1:0]  c8 [0:PAR_OC-1], c9 [0:PAR_OC-1], c10 [0:PAR_OC-1];
    logic        [1:0]  c11 [0:PAR_OC-1], c12 [0:PAR_OC-1], c13 [0:PAR_OC-1];
    logic        [9:0]  f8 [0:PAR_OC-1], f9 [0:PAR_OC-1], f10 [0:PAR_OC-1];
    logic               u8 [0:PAR_OC-1], u9 [0:PAR_OC-1];
    logic        [31:0] sw8 [0:PAR_OC-1], sw9 [0:PAR_OC-1];
    logic        [31:0] lo10 [0:PAR_OC-1], hi10 [0:PAR_OC-1];
    logic signed [31:0] sig11 [0:PAR_OC-1];
    logic signed [47:0] pm12 [0:PAR_OC-1], pm13 [0:PAR_OC-1];

    logic [(OUT_CHANNELS*32)-1:0] obuf;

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
            tg[7].v <= tg[6].v && tg[6].last;
        end
    end

    // ---------------- data (tanpa reset) ----------------
    always_ff @(posedge clk) begin
        if (adv) begin
            // 1: ROM bobot + operand
            wv1 <= w_rom[waddr];
            for (int q = 0; q < PAR_IC; q++) begin
                for (int ky = 0; ky < KERNEL; ky++) begin
                    for (int kx = 0; kx < KERNEL; kx++) begin
                        logic signed [31:0] xv;
                        xv = win[int'(g_ic) * PAR_IC + q][ky][KERNEL-1-kx];
                        if (KERNEL == 3 && ((mask_top && ky == 0) || (mask_left && kx == 0))) xv = '0;
                        x1[q * KK + ky * KERNEL + kx] <= xv;
                    end
                end
            end
            // 2
            wv2 <= wv1;
            for (int n = 0; n < NP; n++) x2[n] <= x1[n];

            for (int p = 0; p < PAR_OC; p++) begin
                // 3, 4
                for (int n = 0; n < NP; n++) begin
                    m3[p][n] <= 48'(mul_q16(x2[n], wv2[(p * NP + n) * 32 +: 32]));
                    m4[p][n] <= m3[p][n];
                end
                // 5
                for (int q = 0; q < PAR_IC; q++) begin
                    logic signed [47:0] a;
                    a = '0;
                    for (int k = 0; k < KK; k++) a = a + m4[p][q * KK + k];
                    s5[p][q] <= a;
                end
                // 6
                begin
                    logic signed [47:0] a;
                    a = '0;
                    for (int q = 0; q < PAR_IC; q++) a = a + s5[p][q];
                    s6[p] <= a;
                end
                // 7
                if (tg[6].v) begin
                    logic signed [47:0] a;
                    a = (tg[6].first ? {biases[int'(tg[6].ocg) * PAR_OC + p], 16'h0000} : acc[p]) + s6[p];
                    acc[p] <= a;
                    r7[p]  <= a[47:16];
                end
                // 8: alamat sigmoid; paruh atas dicerminkan ke j = 2047 - idx
                begin
                    logic [21:0] xo;
                    logic [10:0] idx;
                    xo     = 22'(r7[p] + 32'sh0010_0000);
                    idx    = xo[20:10];
                    sw8[p] <= sig_rom[idx[10] ? 10'(2047 - int'(idx)) : idx[9:0]];
                    u8[p]  <= idx[10];
                    f8[p]  <= xo[9:0];
                    x8[p]  <= r7[p];
                    c8[p]  <= (r7[p] >= 32'sh0010_0000) ? 2'd2 : (r7[p] < -32'sh0010_0000) ? 2'd0 : 2'd1;
                end
                // 9
                sw9[p] <= sw8[p];
                u9[p]  <= u8[p];
                f9[p]  <= f8[p];
                x9[p]  <= x8[p];
                c9[p]  <= c8[p];
                // 10: L[idx] dan L[idx+1]
                if (u9[p]) begin
                    lo10[p] <= 32'd65536 - 32'(sw9[p][31:16]);
                    hi10[p] <= 32'd65536 - 32'(sw9[p][15:0]);
                end else begin
                    lo10[p] <= 32'(sw9[p][15:0]);
                    hi10[p] <= 32'(sw9[p][31:16]);
                end
                f10[p] <= f9[p];
                x10[p] <= x9[p];
                c10[p] <= c9[p];
                // 11
                begin
                    logic [31:0] d;
                    d = (hi10[p] - lo10[p]) * f10[p];
                    sig11[p] <= lo10[p] + (d >> 10);
                    x11[p]   <= x10[p];
                    c11[p]   <= c10[p];
                end
                // 12, 13
                pm12[p] <= 48'(mul_q16(x11[p], sig11[p]));
                x12[p]  <= x11[p];
                c12[p]  <= c11[p];
                pm13[p] <= pm12[p];
                x13[p]  <= x12[p];
                c13[p]  <= c12[p];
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

            // Hasil akhir satu grup saluran keluaran
            if (adv && tg[NT].v) begin
                logic [(OUT_CHANNELS*32)-1:0] ob;
                ob = obuf;
                for (int p = 0; p < PAR_OC; p++) begin
                    logic signed [31:0] y;
                    if (!USE_SILU)           y = x13[p];
                    else if (c13[p] == 2'd2) y = x13[p];
                    else if (c13[p] == 2'd0) y = '0;
                    else                     y = pm13[p][47:16];
                    ob[(int'(tg[NT].ocg) * PAR_OC + p) * 32 +: 32] = y;
                end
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
