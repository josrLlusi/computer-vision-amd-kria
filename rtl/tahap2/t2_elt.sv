// ============================================================================
// t2_elt - unit elemen mesin tahap 2: ADD dan MAXPOOL5, bit-exact dengan scripts/int8/prog_neck.py
//
// ADD (opcode 2), masukan ref 0 = a, ref 1 = b:
//   y = clip(((a - za) * ma + (b - zb) * mb + 2^(sh-1)) >>> sh + zo, -128, 127)
// MAXPOOL5 (opcode 3), masukan ref 0, jendela 5x5 stride 1, padding -128:
//   y = max_{dy,dx} x[y+dy-2][x+dx-2]
// Upsample (up) dan split saluran (coff) ditangani lewat alamat ref, sama seperti t2_conv. Concat tidak
// perlu operasi (CONV membaca beberapa ref).
//
// Antarmuka memori aktivasi sama dengan t2_conv (word 128 bit = 16 saluran, baca berlatensi RD_LAT).
// ADD: 2 baca per word keluaran (a, b); requant 8 lajur per siklus (2 siklus per word, cocok dengan laju
// baca), jadi hanya 8 pengali ganda dan 8 penggeser. MAXPOOL5: 25 baca per word keluaran (tanpa buffer
// baris), pembanding max 16 lajur.
// ============================================================================
`timescale 1ns / 1ps

module t2_elt #(
    parameter int AW     = 15,
    parameter int RD_LAT = 2
)(
    input  logic         clk,
    input  logic         rst_n,
    input  logic         start,
    input  logic [31:0]  inst [0:31],
    output logic         busy,
    output logic         done,
    output logic          rd_en,
    output logic [AW-1:0] rd_addr,
    input  logic [127:0]  rd_data,
    output logic          wr_en,
    output logic [AW-1:0] wr_addr,
    output logic [127:0]  wr_data,
    output logic [31:0]   n_siklus
);
    localparam logic [3:0] OP_ADD = 4'd2, OP_MP = 4'd3;

    // ------------------------------------------------------------------ dekode instruksi
    logic        is_add;
    logic [31:0] obase;
    logic [7:0]  ocw;
    logic [15:0] Ho, Wo;
    logic [31:0] sb [0:1];
    logic [7:0]  scw [0:1], scoff [0:1];
    logic        sup [0:1];
    logic [15:0] sWs [0:1];
    logic signed [7:0] za, zb, zo;
    logic [5:0]  sh;
    logic [16:0] ma, mb;
    always_comb begin
        is_add = (inst[0][3:0] == OP_ADD);
        obase  = inst[1];
        ocw    = inst[2][7:0];
        Ho     = inst[3][31:16];
        Wo     = inst[3][15:0];
        for (int j = 0; j < 2; j++) begin
            sb[j]    = inst[4 + 3*j];
            scw[j]   = inst[5 + 3*j][7:0];
            scoff[j] = inst[5 + 3*j][15:8];
            sup[j]   = inst[5 + 3*j][24];
            sWs[j]   = inst[6 + 3*j][15:0];
        end
        za = inst[16][7:0];
        zb = inst[16][15:8];
        zo = inst[16][23:16];
        sh = inst[16][29:24];
        ma = inst[17][16:0];
        mb = inst[18][16:0];
    end
    logic [31:0] ntotal;                // word keluaran
    assign ntotal = Ho * Wo * ocw;

    // ------------------------------------------------------------------ FSM + issue (tahap A)
    typedef enum logic [1:0] {S_IDLE, S_RUN, S_DONE} st_t;
    st_t fsm;
    assign busy = (fsm != S_IDLE);

    logic [15:0] y, x;
    logic [7:0]  c;
    logic        ph;                    // ADD: 0 = a, 1 = b
    logic [2:0]  dy, dx;                // MAXPOOL5
    logic        iss_aktif, semua_issue;
    logic [31:0] n_tulis;

    typedef struct packed {
        logic        v, pad, first, last, sg;
        logic [7:0]  c;
        logic signed [16:0] iy, ix;
    } tok_t;
    tok_t A, B;
    logic [AW-1:0] B_pix;
    logic          C_v, C_pad, C_first, C_last;
    logic [AW-1:0] C_addr;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            fsm <= S_IDLE; done <= 1'b0; A <= '0;
            y <= 0; x <= 0; c <= 0; ph <= 0; dy <= 0; dx <= 0;
            iss_aktif <= 1'b0; semua_issue <= 1'b0; n_siklus <= 0;
        end else begin
            done <= 1'b0;
            A.v <= 1'b0;
            if (fsm == S_RUN) n_siklus <= n_siklus + 1;
            case (fsm)
            S_IDLE: if (start) begin
                        fsm <= S_RUN; n_siklus <= 0;
                        y <= 0; x <= 0; c <= 0; ph <= 0; dy <= 0; dx <= 0;
                        iss_aktif <= 1'b1; semua_issue <= 1'b0;
                    end
            S_RUN: begin
                if (iss_aktif) begin
                    logic last_step, akhir_word;
                    logic signed [16:0] iy, ix;
                    if (is_add) begin
                        iy = $signed({1'b0, y});
                        ix = $signed({1'b0, x});
                        last_step = ph;
                    end else begin
                        iy = $signed({1'b0, y}) + $signed({14'd0, dy}) - 17'sd2;
                        ix = $signed({1'b0, x}) + $signed({14'd0, dx}) - 17'sd2;
                        last_step = (dy == 3'd4) && (dx == 3'd4);
                    end
                    A.v     <= 1'b1;
                    A.sg    <= is_add ? ph : 1'b0;
                    A.c     <= c;
                    A.iy    <= iy;
                    A.ix    <= ix;
                    A.first <= is_add ? !ph : ((dy == 0) && (dx == 0));
                    A.last  <= last_step;
                    A.pad   <= (iy < 0) || (iy >= $signed({1'b0, Ho})) || (ix < 0) || (ix >= $signed({1'b0, Wo}));
                    // maju
                    akhir_word = last_step;
                    if (is_add) ph <= !ph;
                    else if (!last_step) begin
                        if (dx == 3'd4) begin dx <= 0; dy <= dy + 1; end
                        else dx <= dx + 1;
                    end else begin dx <= 0; dy <= 0; end
                    if (akhir_word) begin
                        if (c == ocw - 1) begin
                            c <= 0;
                            if (x == Wo - 1) begin
                                x <= 0;
                                if (y == Ho - 1) begin iss_aktif <= 1'b0; semua_issue <= 1'b1; end
                                else y <= y + 1;
                            end else x <= x + 1;
                        end else c <= c + 1;
                    end
                end else if (semua_issue && n_tulis == ntotal) begin
                    fsm <= S_DONE;
                end
            end
            S_DONE: begin done <= 1'b1; fsm <= S_IDLE; end
            default: fsm <= S_IDLE;
            endcase
        end
    end

    // ------------------------------------------------------------------ tahap B, C: alamat
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            B <= '0; B_pix <= 0; C_v <= 0; C_pad <= 0; C_first <= 0; C_last <= 0; C_addr <= 0;
        end else begin
            logic [16:0] ys, xs;
            ys = sup[A.sg] ? (A.iy[16:0] >> 1) : A.iy[16:0];
            xs = sup[A.sg] ? (A.ix[16:0] >> 1) : A.ix[16:0];
            B     <= A;
            B_pix <= AW'(ys * sWs[A.sg] + xs);
            C_v     <= B.v;
            C_pad   <= B.pad;
            C_first <= B.first;
            C_last  <= B.last;
            C_addr  <= AW'(sb[B.sg] + B_pix * scw[B.sg] + scoff[B.sg] + B.c);
        end
    end
    assign rd_en   = C_v && !C_pad;
    assign rd_addr = C_addr;

    // ------------------------------------------------------------------ tunda token sampai data tiba
    logic D_v [1:RD_LAT], D_pad [1:RD_LAT], D_first [1:RD_LAT], D_last [1:RD_LAT];
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (int i = 1; i <= RD_LAT; i++) begin D_v[i] <= 0; D_pad[i] <= 0; D_first[i] <= 0; D_last[i] <= 0; end
        end else begin
            D_v[1] <= C_v; D_pad[1] <= C_pad; D_first[1] <= C_first; D_last[1] <= C_last;
            for (int i = 2; i <= RD_LAT; i++) begin
                D_v[i] <= D_v[i-1]; D_pad[i] <= D_pad[i-1]; D_first[i] <= D_first[i-1]; D_last[i] <= D_last[i-1];
            end
        end
    end
    wire dv = D_v[RD_LAT], dpad = D_pad[RD_LAT], dfirst = D_first[RD_LAT], dlast = D_last[RD_LAT];

    // ------------------------------------------------------------------ MAXPOOL5
    logic [127:0] mreg;
    logic         mp_we;
    logic [127:0] mp_wd;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            mreg <= '0; mp_we <= 1'b0; mp_wd <= '0;
        end else begin
            mp_we <= 1'b0;
            if (dv && !is_add) begin
                logic [127:0] m;
                for (int l = 0; l < 16; l++) begin
                    logic signed [7:0] val, cur;
                    val = dpad ? -8'sd128 : $signed(rd_data[8*l +: 8]);
                    cur = dfirst ? -8'sd128 : $signed(mreg[8*l +: 8]);
                    m[8*l +: 8] = (val > cur) ? val : cur;
                end
                mreg <= m;
                if (dlast) begin mp_we <= 1'b1; mp_wd <= m; end
            end
        end
    end

    // ------------------------------------------------------------------ ADD
    // D: simpan a; saat b tiba, {a,b} ke hold lalu dua siklus berikutnya separuh 0 (lajur 0-7) dan 1.
    logic [127:0] areg, hold_a, hold_b;
    logic         hv, hc;
    logic         F_v, F_hi;
    logic [63:0]  F_a, F_b;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            areg <= '0; hold_a <= '0; hold_b <= '0; hv <= 1'b0; hc <= 1'b0;
            F_v <= 1'b0; F_hi <= 1'b0; F_a <= '0; F_b <= '0;
        end else begin
            F_v <= 1'b0;
            if (hv) begin
                F_v  <= 1'b1;
                F_hi <= hc;
                F_a  <= hc ? hold_a[127:64] : hold_a[63:0];
                F_b  <= hc ? hold_b[127:64] : hold_b[63:0];
                hc   <= !hc;
                if (hc) hv <= 1'b0;
            end
            if (dv && is_add) begin
                if (dfirst) areg <= rd_data;
                if (dlast) begin hold_a <= areg; hold_b <= rd_data; hv <= 1'b1; hc <= 1'b0; end
            end
        end
    end

    // E1: perkalian (DSP), E2: jumlah + pembulatan, E3: geser, E4: + zo, klip
    (* use_dsp = "yes" *) logic signed [26:0] pa [0:7], pb [0:7];
    logic signed [31:0] s2 [0:7];
    logic signed [31:0] r3 [0:7];
    logic        E1_v, E2_v, E3_v, E1_hi, E2_hi, E3_hi;
    logic [31:0] rnd;
    logic        sh_besar;
    assign rnd      = (sh == 0) ? 32'd0 : (32'd1 << (sh - 1));
    assign sh_besar = (sh >= 6'd29);    // |v| < 2^27 -> hasil pembulatan pasti 0
    always_ff @(posedge clk) begin
        for (int l = 0; l < 8; l++) begin
            logic signed [8:0] da, db;
            da = $signed({F_a[8*l+7], F_a[8*l +: 8]}) - $signed({za[7], za});
            db = $signed({F_b[8*l+7], F_b[8*l +: 8]}) - $signed({zb[7], zb});
            pa[l] <= da * $signed({1'b0, ma});
            pb[l] <= db * $signed({1'b0, mb});
            s2[l] <= 32'(pa[l]) + 32'(pb[l]) + $signed(rnd);
            r3[l] <= sh_besar ? 32'sd0 : (s2[l] >>> sh);
        end
    end
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            E1_v <= 0; E2_v <= 0; E3_v <= 0; E1_hi <= 0; E2_hi <= 0; E3_hi <= 0;
        end else begin
            E1_v <= F_v;  E1_hi <= F_hi;
            E2_v <= E1_v; E2_hi <= E1_hi;
            E3_v <= E2_v; E3_hi <= E2_hi;
        end
    end
    logic [63:0]  lo_buf;
    logic         add_we;
    logic [127:0] add_wd;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            lo_buf <= '0; add_we <= 1'b0; add_wd <= '0;
        end else begin
            logic [63:0] q;
            add_we <= 1'b0;
            for (int l = 0; l < 8; l++) begin
                logic signed [32:0] t;
                t = $signed({r3[l][31], r3[l]}) + zo;
                q[8*l +: 8] = (t > 127) ? 8'h7f : (t < -128) ? 8'h80 : t[7:0];
            end
            if (E3_v) begin
                if (!E3_hi) lo_buf <= q;
                else begin add_we <= 1'b1; add_wd <= {q, lo_buf}; end
            end
        end
    end

    // ------------------------------------------------------------------ tulis keluaran (berurutan)
    assign wr_en   = add_we || mp_we;
    assign wr_data = add_we ? add_wd : mp_wd;
    assign wr_addr = AW'(obase + n_tulis);
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) n_tulis <= 0;
        else if (fsm == S_IDLE && start) n_tulis <= 0;
        else if (wr_en) n_tulis <= n_tulis + 1;
    end
endmodule
