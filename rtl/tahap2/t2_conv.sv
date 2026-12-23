// ============================================================================
// t2_conv - inti CONV mesin tahap 2 (layer 6-22 INT8), bit-exact dengan scripts/int8/prog_neck.py
//
// Satu instruksi CONV (32 word, format prog_neck.py) dijalankan per ubin 16 saluran keluaran:
//   acc[oc] = sum_{ky,kx,ci,l} w[oc][ci*16+l][ky][kx] * x[ci*16+l][iy][ix]   (padding = zero point)
//   pre = clip(((acc + bias) * M + 2^(SH-1)) >>> SH, -128, 127);  y = LUT[pre + 128]
// Mendukung k = 1/3, stride 1/2, padat (1-4 segmen masukan = concat, split = coff, upsample 2x = up) dan
// depthwise (bobot dimuat sebagai matriks diagonal, jalur data sama).
//
// Memori aktivasi (di luar modul): word 128 bit = 16 saluran int8, baca berlatensi RD_LAT siklus.
// Blob parameter masuk lewat stream 128 bit (urutan = blob CONV prog_neck.py):
//   LUT 16 beat, lalu per ubin: par 8 beat, bobot (padat: k*k*nci*16 beat, beat j -> bank lajur j;
//   depthwise: k*k beat).
//
// Larik MAC: per saluran keluaran o, rantai sistolik 16 tahap p[o][j] = p[o][j-1] + a[j]*w[o][j]
// (cocok dengan rantai DSP48E2 lewat PCIN). Lajur j ditunda j siklus. Requant 4 unit, satu piksel
// paling cepat tiap 4 siklus (piksel dengan k*k*nci < 4 diberi gelembung).
// ============================================================================
`timescale 1ns / 1ps

module t2_conv #(
    parameter int AW     = 15,    // lebar alamat memori aktivasi (word)
    parameter int RD_LAT = 2,     // latensi baca memori aktivasi
    parameter int WDEP   = 128    // kedalaman bank bobot (>= k*k*nci maks = 72)
)(
    input  logic         clk,
    input  logic         rst_n,
    input  logic         start,
    input  logic [31:0]  inst [0:31],
    output logic         busy,
    output logic         done,
    // memori aktivasi
    output logic          rd_en,
    output logic [AW-1:0] rd_addr,
    input  logic [127:0]  rd_data,
    output logic          wr_en,
    output logic [AW-1:0] wr_addr,
    output logic [127:0]  wr_data,
    // stream blob parameter
    input  logic [127:0]  s_data,
    input  logic          s_valid,
    output logic          s_ready,
    // statistik
    output logic [31:0]   n_siklus
);
    localparam int L = 16;
    localparam int WAW = $clog2(WDEP);

    // ------------------------------------------------------------------ dekode instruksi
    logic [3:0]  k, st;
    logic        dw;
    logic [2:0]  nseg;
    logic [31:0] obase;
    logic [7:0]  ocw, ntile;
    logic [15:0] Ho, Wo;
    logic signed [7:0] padv;
    logic [31:0] sb [0:3];
    logic [7:0]  scw [0:3], scoff [0:3], snch [0:3];
    logic        sup [0:3];
    logic [15:0] sWs [0:3];
    always_comb begin
        k     = inst[0][7:4];
        st    = inst[0][11:8];
        dw    = inst[0][12];
        nseg  = inst[0][18:16];
        obase = inst[1];
        ocw   = inst[2][7:0];
        Ho    = inst[3][31:16];
        Wo    = inst[3][15:0];
        padv  = inst[16][7:0];
        ntile = inst[16][15:8];
        for (int j = 0; j < 4; j++) begin
            sb[j]    = inst[4 + 3*j];
            scw[j]   = inst[5 + 3*j][7:0];
            scoff[j] = inst[5 + 3*j][15:8];
            snch[j]  = inst[5 + 3*j][23:16];
            sup[j]   = inst[5 + 3*j][24];
            sWs[j]   = inst[6 + 3*j][15:0];
        end
    end
    logic [7:0]  nci;           // chunk masukan per (ky,kx)
    logic [9:0]  depth;         // langkah per piksel = k*k*nci
    always_comb begin
        nci = 0;
        for (int j = 0; j < 4; j++) if (j < nseg) nci = nci + snch[j];
        if (dw) nci = 1;
        depth = k * k * nci;
    end
    logic [15:0] Hin, Win;
    assign Hin = Ho * st;
    assign Win = Wo * st;

    // ------------------------------------------------------------------ memori parameter
    logic signed [7:0] lutb [0:3][0:15][0:15];    // 4 salinan (unit requant), bank = indeks[3:0]
    logic signed [31:0] bias [0:15];
    logic [15:0] mul [0:15];
    logic [5:0]  shf [0:15];

    // bank bobot: bank j = lajur masukan j, word = 16 byte saluran keluaran
    logic          wb_we;
    logic [WAW-1:0] wb_waddr;
    logic [15:0]   wb_wmask;
    logic [127:0]  wb_wdata [0:15];

    // ------------------------------------------------------------------ FSM
    typedef enum logic [2:0] {S_IDLE, S_LUT, S_PAR, S_WGT, S_RUN, S_DRAIN, S_DONE} st_t;
    st_t fsm;
    logic [15:0] beat;          // penghitung beat dalam fase
    logic [15:0] nbeat_w;
    logic [7:0]  tile;
    logic [31:0] n_tulis;       // word keluaran yang sudah ditulis dalam ubin ini
    logic [31:0] npix;
    assign npix    = Ho * Wo;
    assign nbeat_w = dw ? (k * k) : (depth * 16);
    assign busy    = (fsm != S_IDLE);
    assign s_ready = (fsm == S_LUT) || (fsm == S_PAR) || (fsm == S_WGT);
    wire s_fire = s_valid && s_ready;

    // penghitung issue
    logic [15:0] oy, ox;
    logic [3:0]  ky, kx;
    logic [2:0]  sg;
    logic [7:0]  cc;
    logic [WAW-1:0] wa;
    logic [2:0]  gel;           // gelembung tersisa setelah langkah terakhir piksel
    logic        iss_aktif;
    logic        semua_issue;

    // ------------------------------------------------------------------ tahap issue (A)
    typedef struct packed {
        logic        v;         // token berisi langkah MAC (bukan gelembung)
        logic        pad;
        logic        first, last;
        logic [WAW-1:0] wa;
        logic [2:0]  sg;
        logic [7:0]  cc;
        logic signed [16:0] iy, ix;
    } tokA_t;
    tokA_t A, B;
    logic [AW-1:0] B_pix;       // ys*Ws + xs (tahap B)
    logic [AW-1:0] C_addr;
    logic          C_v, C_pad, C_first, C_last;
    logic [WAW-1:0] C_wa;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            fsm <= S_IDLE; done <= 1'b0; beat <= 0; tile <= 0;
            A <= '0; iss_aktif <= 1'b0; semua_issue <= 1'b0;
            oy <= 0; ox <= 0; ky <= 0; kx <= 0; sg <= 0; cc <= 0; wa <= 0; gel <= 0;
            n_siklus <= 0;
        end else begin
            done <= 1'b0;
            A.v <= 1'b0; A.first <= 1'b0; A.last <= 1'b0;
            if (fsm != S_IDLE && fsm != S_DONE) n_siklus <= n_siklus + 1;
            case (fsm)
            S_IDLE: if (start) begin fsm <= S_LUT; beat <= 0; tile <= 0; n_siklus <= 0; end
            S_LUT:  if (s_fire) begin
                        beat <= beat + 1;
                        if (beat == 15) begin fsm <= S_PAR; beat <= 0; end
                    end
            S_PAR:  if (s_fire) begin
                        beat <= beat + 1;
                        if (beat == 7) begin fsm <= S_WGT; beat <= 0; end
                    end
            S_WGT:  if (s_fire) begin
                        beat <= beat + 1;
                        if (beat == nbeat_w - 1) begin
                            fsm <= S_RUN; beat <= 0;
                            oy <= 0; ox <= 0; ky <= 0; kx <= 0; sg <= 0; cc <= 0; wa <= 0; gel <= 0;
                            iss_aktif <= 1'b1; semua_issue <= 1'b0;
                        end
                    end
            S_RUN: begin
                if (iss_aktif) begin
                    if (gel != 0) begin
                        gel <= gel - 1;          // gelembung: token kosong
                    end else begin
                        // satu langkah MAC
                        logic last_step;
                        logic signed [16:0] iy, ix;
                        last_step = (ky == k - 1) && (kx == k - 1) &&
                                    (dw ? 1'b1 : ((sg == nseg - 1) && (cc == snch[sg] - 1)));
                        iy = $signed({1'b0, oy}) * $signed({13'd0, st}) + $signed({13'd0, ky}) - $signed({14'd0, k[3:1]});
                        ix = $signed({1'b0, ox}) * $signed({13'd0, st}) + $signed({13'd0, kx}) - $signed({14'd0, k[3:1]});
                        A.v     <= 1'b1;
                        A.first <= (wa == 0);
                        A.last  <= last_step;
                        A.wa    <= wa;
                        A.sg    <= dw ? 3'd0 : sg;
                        A.cc    <= dw ? tile : cc;
                        A.iy    <= iy;
                        A.ix    <= ix;
                        A.pad   <= (iy < 0) || (iy >= $signed({1'b0, Hin})) || (ix < 0) || (ix >= $signed({1'b0, Win}));
                        if (last_step) begin
                            wa <= 0; ky <= 0; kx <= 0; sg <= 0; cc <= 0;
                            gel <= (depth < 4) ? (4 - depth) : 0;
                            if (ox == Wo - 1) begin
                                ox <= 0;
                                if (oy == Ho - 1) begin iss_aktif <= 1'b0; semua_issue <= 1'b1; end
                                else oy <= oy + 1;
                            end else ox <= ox + 1;
                        end else begin
                            wa <= wa + 1;
                            if (!dw && !((sg == nseg - 1) && (cc == snch[sg] - 1))) begin
                                if (cc == snch[sg] - 1) begin cc <= 0; sg <= sg + 1; end
                                else cc <= cc + 1;
                            end else begin
                                cc <= 0; sg <= 0;
                                if (kx == k - 1) begin kx <= 0; ky <= ky + 1; end
                                else kx <= kx + 1;
                            end
                        end
                    end
                end else if (semua_issue) begin
                    fsm <= S_DRAIN;
                end
            end
            S_DRAIN: if (n_tulis == npix) begin
                        if (tile == ntile - 1) begin fsm <= S_DONE; end
                        else begin tile <= tile + 1; fsm <= S_PAR; beat <= 0; end
                     end
            S_DONE: begin done <= 1'b1; fsm <= S_IDLE; end
            default: fsm <= S_IDLE;
            endcase
        end
    end

    // ------------------------------------------------------------------ muat LUT / par / bobot
    always_ff @(posedge clk) begin
        if (fsm == S_LUT && s_fire)
            for (int r = 0; r < 4; r++)
                for (int i = 0; i < 16; i++) lutb[r][i][beat[3:0]] <= s_data[8*i +: 8];
        if (fsm == S_PAR && s_fire)
            for (int h = 0; h < 2; h++) begin
                bias[2*beat[2:0] + h] <= s_data[64*h +: 32];
                mul [2*beat[2:0] + h] <= s_data[64*h + 32 +: 16];
                shf [2*beat[2:0] + h] <= s_data[64*h + 48 +: 6];
            end
    end
    always_comb begin
        wb_we = (fsm == S_WGT) && s_fire;
        wb_waddr = dw ? beat[WAW-1:0] : beat[WAW+3:4];
        wb_wmask = '0;
        for (int j = 0; j < 16; j++) begin
            wb_wdata[j] = '0;
            if (dw) begin
                wb_wmask[j] = 1'b1;
                wb_wdata[j][8*j +: 8] = s_data[8*j +: 8];      // diagonal: saluran keluaran j <- lajur j
            end else begin
                wb_wmask[j] = (beat[3:0] == j);
                wb_wdata[j] = s_data;
            end
        end
    end

    // ------------------------------------------------------------------ tahap B, C: alamat
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            B <= '0; B_pix <= 0; C_v <= 0; C_pad <= 0; C_first <= 0; C_last <= 0; C_wa <= 0; C_addr <= 0;
        end else begin
            logic [15:0] ys, xs;
            B <= A;
            ys = sup[A.sg] ? (A.iy[15:0] >> 1) : A.iy[15:0];
            xs = sup[A.sg] ? (A.ix[15:0] >> 1) : A.ix[15:0];
            B_pix  <= ys * sWs[A.sg] + xs;
            C_v    <= B.v; C_pad <= B.pad; C_first <= B.first; C_last <= B.last; C_wa <= B.wa;
            C_addr <= sb[B.sg][AW-1:0] + B_pix * scw[B.sg] + scoff[B.sg] + B.cc;
        end
    end
    assign rd_en   = C_v && !C_pad;
    assign rd_addr = C_addr;

    // token ditunda RD_LAT siklus -> tahap D (data tiba); indeks 1..RD_LAT
    logic          D_v [1:RD_LAT];
    logic          D_pad [1:RD_LAT];
    logic          D_first [1:RD_LAT];
    logic          D_last [1:RD_LAT];
    logic [WAW-1:0] D_wa [1:RD_LAT];
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (int i = 1; i <= RD_LAT; i++) begin D_v[i] <= 0; D_pad[i] <= 0; D_first[i] <= 0; D_last[i] <= 0; D_wa[i] <= 0; end
        end else begin
            D_v[1] <= C_v; D_pad[1] <= C_pad; D_first[1] <= C_first; D_last[1] <= C_last; D_wa[1] <= C_wa;
            for (int i = 2; i <= RD_LAT; i++) begin
                D_v[i] <= D_v[i-1]; D_pad[i] <= D_pad[i-1]; D_first[i] <= D_first[i-1];
                D_last[i] <= D_last[i-1]; D_wa[i] <= D_wa[i-1];
            end
        end
    end
    logic [127:0] Dact;
    assign Dact = D_pad[RD_LAT] ? {16{padv}} : rd_data;

    // ------------------------------------------------------------------ larik MAC sistolik
    // lajur j: aktivasi dan alamat bank ditunda j siklus; bank dibaca terdaftar (+1); produk terdaftar (+1)
    logic signed [7:0]  a0    [0:15];
    logic signed [7:0]  a_sk  [0:15][1:16];   // a_sk[j][d] = byte j tertunda d siklus
    logic [WAW-1:0]     wa0;
    logic [WAW-1:0]     wa_sk [1:16];
    logic [127:0]       wrd   [0:15];         // keluaran bank j (16 byte saluran keluaran)
    (* use_dsp = "yes" *) logic signed [15:0] prd [0:15][0:15];   // prd[o][j]
    (* use_dsp = "yes" *) logic signed [20:0] p   [0:15][0:15];   // p[o][j] rantai (kaskade DSP)

    always_comb begin
        for (int j = 0; j < 16; j++) a0[j] = Dact[8*j +: 8];
        wa0 = D_wa[RD_LAT];
    end
    always_ff @(posedge clk) begin
        for (int j = 0; j < 16; j++) begin
            a_sk[j][1] <= a0[j];
            for (int d = 2; d <= 16; d++) a_sk[j][d] <= a_sk[j][d-1];
        end
        wa_sk[1] <= wa0;
        for (int d = 2; d <= 16; d++) wa_sk[d] <= wa_sk[d-1];
    end

    genvar gj;
    generate for (gj = 0; gj < 16; gj++) begin : g_bank
        logic [127:0] mem [0:WDEP-1];
        always_ff @(posedge clk) begin
            if (wb_we && wb_wmask[gj]) mem[wb_waddr] <= wb_wdata[gj];
            wrd[gj] <= mem[(gj == 0) ? wa0 : wa_sk[(gj == 0) ? 1 : gj]];   // alamat tertunda j siklus -> data di D+j+1
        end
    end endgenerate

    always_ff @(posedge clk) begin
        for (int o = 0; o < 16; o++) begin
            for (int j = 0; j < 16; j++)
                prd[o][j] <= a_sk[j][j+1] * $signed(wrd[j][8*o +: 8]);     // di D+j+2
            p[o][0] <= prd[o][0];                                          // di D+3
            for (int j = 1; j < 16; j++) p[o][j] <= p[o][j-1] + prd[o][j];  // di D+j+3
        end
    end

    // flag token ditunda 18 siklus (D -> D+18, saat p[o][15] valid); indeks 1..FL
    localparam int FL = 18;
    logic f_v [1:FL], f_first [1:FL], f_last [1:FL];
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) for (int i = 1; i <= FL; i++) begin f_v[i] <= 0; f_first[i] <= 0; f_last[i] <= 0; end
        else begin
            f_v[1] <= D_v[RD_LAT]; f_first[1] <= D_first[RD_LAT]; f_last[1] <= D_last[RD_LAT];
            for (int i = 2; i <= FL; i++) begin f_v[i] <= f_v[i-1]; f_first[i] <= f_first[i-1]; f_last[i] <= f_last[i-1]; end
        end
    end

    // ------------------------------------------------------------------ akumulasi
    logic signed [31:0] acc  [0:15];
    logic signed [31:0] hold [0:15];
    logic               hold_v;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) hold_v <= 1'b0;
        else begin
            hold_v <= 1'b0;
            if (f_v[FL]) begin
                for (int o = 0; o < 16; o++) begin
                    logic signed [31:0] nx;
                    nx = (f_first[FL] ? 32'sd0 : acc[o]) + p[o][15];
                    acc[o] <= nx;
                    if (f_last[FL]) hold[o] <= nx;
                end
                if (f_last[FL]) hold_v <= 1'b1;
            end
        end
    end

    // ------------------------------------------------------------------ requant (4 unit x 4 siklus)
    // q = 0..3: unit r mengolah saluran 4q + r
    logic [2:0] rq_q;                 // 0..3 aktif, 4 = diam
    logic signed [33:0] r1 [0:3];
    logic [3:0]  r1_o [0:3];
    logic signed [50:0] r2 [0:3];
    logic [5:0]  r2_sh [0:3];
    logic [3:0]  r2_o [0:3];
    logic signed [50:0] r3 [0:3];
    logic [3:0]  r3_o [0:3];
    logic [7:0]  r4_idx [0:3];
    logic [3:0]  r4_o [0:3];
    logic signed [7:0] r5 [0:3];
    logic [3:0]  r5_o [0:3];
    logic        r1_v, r2_v, r3_v, r4_v, r5_v;
    logic        r1_l, r2_l, r3_l, r4_l, r5_l;    // q terakhir (word lengkap setelah ini)
    logic [127:0] owrd;
    logic signed [31:0] rq_buf [0:15];    // salinan hold saat requant mulai (piksel berikut boleh menimpa hold)
    logic [AW-1:0] oaddr;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            rq_q <= 3'd4; r1_v <= 0; r2_v <= 0; r3_v <= 0; r4_v <= 0; r5_v <= 0;
            r1_l <= 0; r2_l <= 0; r3_l <= 0; r4_l <= 0; r5_l <= 0;
            wr_en <= 1'b0; n_tulis <= 0; oaddr <= 0;
        end else begin
            wr_en <= 1'b0;
            if (fsm == S_WGT) begin n_tulis <= 0; oaddr <= obase[AW-1:0] + tile; end
            // R1: ambil dari hold
            if (hold_v) begin
                rq_q <= 3'd0;
                for (int o = 0; o < 16; o++) rq_buf[o] <= hold[o];
            end else if (rq_q < 4) rq_q <= rq_q + 1;
            r1_v <= (rq_q < 4);
            r1_l <= (rq_q == 3);
            for (int r = 0; r < 4; r++) begin
                logic [3:0] o;
                o = {rq_q[1:0], 2'(r)};
                r1[r]   <= $signed({{2{rq_buf[o][31]}}, rq_buf[o]}) + $signed({{2{bias[o][31]}}, bias[o]});
                r1_o[r] <= o;
            end
            // R2: kali M
            r2_v <= r1_v; r2_l <= r1_l;
            for (int r = 0; r < 4; r++) begin
                r2[r]    <= r1[r] * $signed({1'b0, mul[r1_o[r]]});
                r2_sh[r] <= shf[r1_o[r]];
                r2_o[r]  <= r1_o[r];
            end
            // R3: bulatkan + geser
            r3_v <= r2_v; r3_l <= r2_l;
            for (int r = 0; r < 4; r++) begin
                r3[r]   <= (r2[r] + (51'sd1 <<< (r2_sh[r] - 1))) >>> r2_sh[r];
                r3_o[r] <= r2_o[r];
            end
            // R4: potong -> indeks LUT
            r4_v <= r3_v; r4_l <= r3_l;
            for (int r = 0; r < 4; r++) begin
                logic signed [50:0] c;
                c = (r3[r] > 51'sd127) ? 51'sd127 : ((r3[r] < -51'sd128) ? -51'sd128 : r3[r]);
                r4_idx[r] <= c[7:0] + 8'd128;
                r4_o[r]   <= r3_o[r];
            end
            // R5: LUT
            r5_v <= r4_v; r5_l <= r4_l;
            for (int r = 0; r < 4; r++) begin
                r5[r]   <= lutb[r][r4_idx[r][3:0]][r4_idx[r][7:4]];
                r5_o[r] <= r4_o[r];
            end
            // rakit word
            if (r5_v) begin
                logic [127:0] w;
                w = owrd;
                for (int r = 0; r < 4; r++) w[8*r5_o[r] +: 8] = r5[r];
                owrd <= w;
                if (r5_l) begin
                    wr_en   <= 1'b1;
                    wr_data <= w;
                    wr_addr <= oaddr;
                    oaddr   <= oaddr + ocw;
                    n_tulis <= n_tulis + 1;
                end
            end
        end
    end
endmodule
